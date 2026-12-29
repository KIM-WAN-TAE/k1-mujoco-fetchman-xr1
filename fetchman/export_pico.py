"""Export only independently qualified Pico MCAPs to the FetchMan LeRobot v3 schema."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ikea import pico_mcap_capture as pico
from export_formats import EpisodeMCAP, put_json, read, sha, write_lerobot
from lerobot_fields import FPS, LABELS, SPLIT
from mcap_frames import ACT, CAM, LABEL, STATE, TASK
from train_k1_native_waypoint import local, to_yaw, wrap
from train_k1_rolling_waypoints import DOCK_ENTER_M, DOCK_VIS_M, SAMPLE_METERS

HERE = Path(__file__).resolve().parents[1]
REFERENCE = HERE/"datasets/training/fetchman100/original_50/dataset.json"
REPO_ID = "local/k1_fetchman_pico"


def labels_from_walk(qpos, native_stage, dock_tick):
    """Use measured navigation and the independently checked final approach pose.

    The raw Pico operator commanded velocity/heading, not discrete waypoints. We
    derive targets offline without presenting them as commands sent by Pico.
    """
    n=len(qpos)
    assert 20 <= dock_tick < n and np.all(native_stage[:dock_tick]==0)
    xy=qpos[:,:2]
    yaw=to_yaw(qpos)
    goal=xy[dock_tick]
    dock_yaw=wrap(yaw[dock_tick]-yaw)
    dock=local(goal,xy,yaw)
    gap=np.linalg.norm(dock,axis=1)
    phase=np.where(native_stage==0,0,np.where(native_stage==1,2,np.where(native_stage==2,3,5))).astype(np.int64)
    align=np.arange(n)>=dock_tick-20
    phase[align&(native_stage==0)]=1
    labels={"phase":phase.reshape(n,1), "xy":np.zeros((n,3,2),np.float32),"angle":np.zeros((n,3),np.float32),
            "dock":dock.astype(np.float32),"dock_yaw":dock_yaw.reshape(n,1).astype(np.float32),
            "dock_valid":(((phase==0)&(gap<DOCK_VIS_M))|(phase==1)).reshape(n,1).astype(np.int64),
            "dock_enter":(((phase==0)&(gap<DOCK_ENTER_M))|(phase==1)).reshape(n,1).astype(np.int64)}
    for i in range(dock_tick):
        if phase[i]==1:
            labels["xy"][i]=dock[i]*np.minimum(1.,SAMPLE_METERS/gap[i].clip(1e-8))[:,None]
            labels["angle"][i]=dock_yaw[i]
            continue
        future=xy[i:dock_tick+1]
        dist=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(future,axis=0),axis=1))]
        unique=np.r_[True,np.diff(dist)>1e-10]
        desired=np.minimum(SAMPLE_METERS,dist[-1])
        point=np.column_stack([np.interp(desired,dist[unique],future[unique,col]) for col in range(2)])
        angles=np.searchsorted(dist,desired,side="left").clip(0,len(future)-1)
        labels["xy"][i]=local(point,xy[i],yaw[i])
        labels["angle"][i]=wrap(yaw[i+angles]-yaw[i])
    assert np.max(np.linalg.norm(labels["xy"],axis=-1)-SAMPLE_METERS)<1e-5
    # Pico's final gate combines some late carry/placement/return states. Do not train
    # the FetchMan phase classifier with a made-up distinction between those states.
    return labels, native_stage<=2


def verified(campaign):
    results=[]
    for report in sorted((campaign/"validation").glob("*.json")):
        r=read(report)
        if not (r.get("accepted") and r.get("state_match") and r.get("source") in pico.pico.LIVE_INPUT_SOURCES):
            continue
        tape=campaign/"candidates"/f"{report.stem}.npz"
        raw=campaign/"raw_mcap"/f"episode_{report.stem}.mcap"
        if not raw.is_file():
            # Older Pico NPZ captures have no synchronized RGB sidecar.
            continue
        if sha(tape)!=r["tape_sha256"]:
            raise ValueError(f"{tape.name}: tape differs from physical validation")
        results.append((report,tape,raw,r))
    return sorted(results,key=lambda x:hashlib.sha256(x[0].stem.encode()).digest())


def exp_episode(out, meta, i, group, split):
    report,tape,raw,proof=group
    if not proof["gate"]["passed"]:
        raise ValueError("Pico gate did not pass")
    events={ev["event"]:ev["tick"] for ev in proof["gate"]["events"]}
    cutoff=events["placed_and_released"]
    records=list(pico.samples(raw))
    if len(records)!=proof["ticks"]:
        raise ValueError("Paired Pico MCAP does not cover the verified tape")
    with np.load(tape,allow_pickle=False) as z:
        tape_meta=json.loads(z["metadata"].item())
        joints=tape_meta["joints"]
        i_nav=[joints.index(x) for x in meta["navigation_joint_order"]]
        i_cmd=[joints.index(x) for x in meta["xr1_joint_order"]]
        for i_tick,(ns,seq,g) in enumerate(records):
            assert seq==i_tick and ns==round((z["time"][i_tick]-pico.pico.DT)*1e9)
            np.testing.assert_array_equal(g[ACT]["joint_target_rad"],z["target_rad"][i_tick])
            if i_tick:
                np.testing.assert_array_equal(g[STATE]["qpos"],z["qpos"][i_tick-1])
                np.testing.assert_array_equal(g[STATE]["qvel"],z["qvel"][i_tick-1])
    n=cutoff
    pos=np.array([g[STATE]["qpos"] for _,_,g in records[:n]])
    stages=np.array([g[TASK]["stage"] for _,_,g in records[:n]])
    labels,valid=labels_from_walk(pos,stages,events["approach_stable"])
    path=out/"raw_mcap"/f"episode_{i:06d}.mcap"
    with path.open("xb") as f:
        w=EpisodeMCAP(f,{"provenance":"Human-operated simulator MCAP; time-aligned and independently physics-verified",
                         "input_source":proof["source"], "task_instruction":proof.get("task_instruction", ""),
                         "source_mcap_sha256":sha(raw),"validation_report_sha256":sha(report),"capture_motion_after_release_in_source":True})
        size=0
        for t,idx,g in records[:n:2]:
            st,cmd=g[STATE],g[ACT]
            prop=np.asarray(st["proprioception"],np.float32)[i_nav+list(range(23,28))]
            target=np.asarray(cmd["joint_target_rad"],np.float32)[i_cmd]
            w.write(t,size,{STATE:{**st,"source_tick":idx,"proprioception":prop.tolist()},
                      ACT:{**cmd,"joint_target_rad":target.tolist(),"joint_target_valid":True},
                      TASK:{"stage":int(stages[idx]),"split":split,"region":"pico"},
                      LABEL:{"valid":bool(valid[idx]),**{k:arr[idx].tolist() for k,arr in labels.items()}},CAM:g[CAM]})
            size+=1
        w.finish()
    return dict(id=i,source_episode=report.stem,input_source=proof["source"],task_instruction=proof.get("task_instruction", ""),
                split=split,region="pico",mcap=f"raw_mcap/{path.name}",
                mcap_sha256=sha(path),frames=size,first_ns=records[0][0],
                source_mcap_sha256=sha(raw),validation_report_sha256=sha(report))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows=verified(a.campaign)
    if not rows:
        p.error("No physically verified operator episodes with matching RGB MCAP")
    n=len(rows)
    held=max(1,n//10) if n>=3 else 0
    splits=["fit"]*(n-2*held)+["validation"]*held+["test"]*held
    meta=read(REFERENCE)
    from lerobot_samples import FetchManLeRobot

    if a.out.exists() or a.out.is_symlink():
        p.error(f"Output already exists: {a.out}. Choose a new --out for this export.")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{a.out.name}-", dir=a.out.parent) as temporary:
        stage = Path(temporary) / "export"
        (stage / "raw_mcap").mkdir(parents=True)
        results = [exp_episode(stage, meta, 200+i, row, split)
                   for i, (row, split) in enumerate(zip(rows, splits, strict=True))]
        count = write_lerobot(stage, results, meta, repo_id=REPO_ID)
        put_json(stage / "manifest.json", dict(schema=1, version="pico", fps=FPS, repo_id=REPO_ID,
                 frame_count=count, episode_count=n, episodes=results, full_motion_no_rgb=[],
                 provenance="qualified live VR or keyboard teleoperation only"))
        reader = FetchManLeRobot(stage)
        for row in results:
            eid = row["id"]
            assert reader.rgb(eid, [0, row["frames"]-1]).shape == (2, 240, 320, 3)
            assert len(reader.valid_frames(eid))
        put_json(stage / "verification.json", dict(episodes=n, frames=count, reader="official LeRobot",
                 source="Operator MCAP joint commands and states match the independently accepted NPZ",
                 split_membership={part: [r["id"] for r in results if r["split"] == part] for part in SPLIT}))
        stage.rename(a.out)
    print(f"Exported {n} operator episodes to {a.out / 'lerobot_v3'}", flush=True)


if __name__=="__main__":
    main()
