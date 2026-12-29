"""Publish existing verified K1 observations as timestamped MCAP and LeRobot v3."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from datasets import disable_progress_bar
from lerobot.datasets.lerobot_dataset import LeRobotDataset

import prepare_near_table_ab as native
from train_k1_rolling_waypoints import build_labels
from mcap_frames import EpisodeMCAP, frames, CAM, STATE as MSTATE, ACT, TASK as MTASK, LABEL
from lerobot_fields import (ACTION, FPS, INTEGERS, LABELS, PERIOD_NS, REGION, REPO_ID, RGB, SPLIT, STATE, TASK)

PACKAGE = Path(__file__).resolve().parents[1]
FULL = PACKAGE / "datasets/raw/center_right_50_full_motion"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def put_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def legacy_action(meta, row, raw):
    source = Path(meta["source"])
    scene = Path(meta["scene"])
    config = next(p / native.SONIC_CONFIG for p in scene.parents if (p / native.SONIC_CONFIG).is_file())
    _, order = native.motor_column_order(config, meta["xr1_joint_order"])
    src_row = next(e for e in read(source / "manifest.json")["episodes"] if e["id"] == row["id"])
    _, _, _, _, target = native.extract(source, src_row)
    cold = source / f"episode_{row['id']:03d}" / "independent_replay"
    with np.load(next(cold.glob("replayed-predicted-approach-*.npz")), allow_pickle=False) as z:
        first = len(z["state"])
    valid = np.minimum(raw["source_tick"] + 1, len(target) - 1) >= first
    return target[raw["source_tick"]][:, order], valid


def canonical_labels(meta, source, row, raw):
    n = row["frames"]
    if row["region"] == "original":
        old = build_labels(Path(meta["source"]), source.parent, row["id"])
        valid = np.arange(n) % 2 == 0
        assert np.array_equal(old["time"], raw["time"][valid])
        data = {}
        for key, (_, shape, dtype) in LABELS.items():
            value = np.zeros((n, *shape), dtype=np.dtype(dtype))
            value[valid] = old[key].reshape(-1, *shape)
            data[key] = value
    else:
        valid = np.ones(n, dtype=bool)
        with np.load(source / "labels.npz", allow_pickle=False) as labels:
            data = {k: labels[k].astype(dt).reshape(n, *shape) for k, (_, shape, dt) in LABELS.items()}
    return data, valid


def source_episode(source, row):
    original = row["region"] == "original"
    folder = source / ("original_50" if original else "center_right_50")
    eid = row["id"] if original else row["source_episode"]
    ep = folder / f"episode_{eid:03d}"
    meta = read(folder / "dataset.json")
    with np.load(ep / "supervision.npz", allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}
    labels, label_valid = canonical_labels(meta, ep, row, raw)
    action, action_valid = (legacy_action(meta, row, raw) if original else
                            (raw["target"], np.ones(len(raw["time"]), dtype=bool)))
    return ep, meta, raw, labels, label_valid, action, action_valid


def write_episode(job):
    dataset, out, row = job
    ep, meta, raw, labels, label_valid, action, action_valid = source_episode(dataset, row)
    n = row["frames"]
    ticks = np.rint(raw["time"] * 1e9).astype(np.int64)
    assert len(ticks) == n and np.all(np.diff(ticks) == PERIOD_NS), (ep, ticks[:4])
    assert raw["offsets"][-1] == (ep / "head.jpgpack").stat().st_size
    path = out / f"episode_{row['id']:06d}.mcap"
    provenance = {
        "dataset_id": row["id"], "source_episode": row["source_episode"], "region": row["region"],
        "source_files": {k: sha(ep / k) for k in ("supervision.npz", "head.jpgpack")},
        "provenance": row.get("capture_origin", "repackaged captured RGB/state; no newly captured frames"),
        "camera": meta["camera"], "fps": FPS, "navigation_joint_order": meta["navigation_joint_order"],
        "command_joint_order": meta["xr1_joint_order"],
        "command_timing": "command for next physics step from observation; action.valid=0 when original raw motor target is unavailable",
        "waypoint_source": "recorded reference, distinct from FetchMan training labels",
    }
    with path.open("wb") as stream, (ep / "head.jpgpack").open("rb") as jpg:
        writer = EpisodeMCAP(stream, provenance)
        for i, stamp in enumerate(ticks):
            valid = bool(raw["waypoint_valid"][i]) if "waypoint_valid" in raw else int(raw["phase"][i]) in (0, 1, 3, 4)
            command = {"joint_target_rad": action[i].tolist(), "joint_target_valid": bool(action_valid[i]),
                       "waypoint_local_xy_yaw": raw["waypoint"][i].tolist() if valid else None,
                       "waypoint_world_xy_yaw": raw["waypoint_world"][i].tolist() if valid and "waypoint_world" in raw else None}
            state = {"proprioception": raw["proprio"][i].tolist(), "qpos": raw["reference_qpos"][i].tolist(),
                     "source_tick": int(raw["source_tick"][i])}
            if "measured_physics_state" in raw:
                state["qvel"] = raw["measured_physics_state"][i, 37:].tolist()
            writer.write(int(stamp), i, {MSTATE:state, ACT:command, MTASK:{"stage":int(raw["phase"][i]),
                         "split":row["split"], "region":row["region"]},
                        LABEL:{"valid":bool(label_valid[i]), **{k:v[i].tolist() for k,v in labels.items()}},
                        CAM:jpg.read(int(raw["offsets"][i+1] - raw["offsets"][i]))})
        writer.finish()
    return {**row, "mcap":f"raw_mcap/{path.name}", "mcap_sha256":sha(path),
            "first_ns":int(ticks[0]), "last_ns":int(ticks[-1]),
            "action_available_frames":int(action_valid.sum()), "supervised_frames":int(label_valid.sum())}


def feature_schema(meta):
    feature = {RGB:{"dtype":"image", "shape":(240,320,3), "names":["height","width","channels"]},
               STATE:{"dtype":"float32", "shape":(28,),
                      "names":[*meta["navigation_joint_order"],"base_wx","base_wy","base_wz","left_support","right_support"]},
               ACTION:{"dtype":"float32", "shape":(23,), "names":meta["xr1_joint_order"]}}
    feature.update({name:{"dtype":dtype,"shape":shape,"names":None} for name,shape,dtype in LABELS.values()})
    feature.update({key:{"dtype":"int64","shape":(1,),"names":None} for key in INTEGERS})
    for k in ("record.waypoint_local_xy_yaw", "record.waypoint_world_xy_yaw"):
        feature[k] = {"dtype":"float32","shape":(3,),"names":["x_m","y_m","yaw_rad"]}
        feature[k+".valid"]={"dtype":"int64","shape":(1,),"names":None}
    return feature


def convert_frame(row, t, group):
    st, ac, task, lab = (group[k] for k in (MSTATE, ACT, MTASK, LABEL))
    instruction = row.get("task_instruction")
    p = {STATE:np.array(st["proprioception"],np.float32), ACTION:np.array(ac["joint_target_rad"],np.float32),
         "task":TASK if instruction is None else instruction}
    for key, (name, shape, dtype) in LABELS.items():
        p[name] = np.array(lab[key],dtype).reshape(shape)
    ints = (t, st["source_tick"], row["id"], SPLIT[task["split"]], REGION[task["region"]], task["stage"],
            ac["joint_target_valid"], lab["valid"])
    p.update({key:np.array([val],np.int64) for key,val in zip(INTEGERS,ints,strict=True)})
    for short in ("waypoint_local_xy_yaw","waypoint_world_xy_yaw"):
        value = ac[short]
        p["record."+short] = np.array(value if value is not None else [0.,0.,0.],np.float32)
        p["record."+short+".valid"] = np.array([value is not None],np.int64)
    return p


def write_lerobot(out, rows, meta, repo_id=REPO_ID):
    canonical=out/"lerobot_v3"
    image_stage=out/".lerobot_v3_images.building"
    video_stage=out/".lerobot_v3_video.building"
    if canonical.exists():
        raise FileExistsError(canonical)
    writer = LeRobotDataset.create(repo_id, fps=FPS, root=image_stage, features=feature_schema(meta),
                                    robot_type="k1_mujoco", use_videos=False, image_writer_threads=6,
                                    data_files_size_in_mb=80)
    index = 0
    disable_progress_bar()
    for i, row in enumerate(rows):
        row.update(episode_index=i, start_index=index)
        for j,(t,frame,g) in enumerate(frames(out/row["mcap"])):
            assert frame == j and t == row["first_ns"] + PERIOD_NS*j
            fields = convert_frame(row,t,g)
            with Image.open(io.BytesIO(g[CAM])) as im:
                rgb = np.asarray(im.convert("RGB"))
            assert rgb.shape == (240,320,3)
            writer.add_frame({**fields, RGB:rgb})
        assert j+1 == row["frames"]
        writer.save_episode()
        index += row["frames"]
        print(f"LeRobot v3 {i+1}/{len(rows)}: {row['id']} · {index} frames",flush=True)
    writer.finalize()
    info_path = image_stage/"meta/info.json"
    info = read(info_path)
    info["splits"] = {}
    start = 0
    for split, key in (("fit","train"),("validation","validation"),("test","test")):
        n=sum(row["split"]==split for row in rows)
        if n:
            info["splits"][key]=f"{start}:{start+n}"
        start+=n
    assert start==len(rows)
    put_json(info_path,info)
    from video_layout import build
    build(out,image_stage,video_stage,repo_id,rows)
    video_stage.rename(canonical)
    shutil.rmtree(image_stage)
    return index


def write_full_motion(out):
    dest = out/"raw_mcap_full_motion"
    dest.mkdir()
    rows=[]
    for ep in read(FULL/"dataset.json")["episodes"]:
        src = FULL/ep["raw"]
        path = dest/f"episode_{ep['id']+100:06d}.mcap"
        with np.load(src,allow_pickle=False) as z:
            state,target,world,local,stage,joints=(z[k] for k in
                        ("state","target","command_world","command_local","stage_segment","policy_joints"))
            ticks=np.rint(z["time"]*1e9).astype(np.int64)
        assert len(state) == len(ticks)+1 and np.all(np.diff(ticks)==20_000_000)
        temporary=path.with_suffix(".part")
        with temporary.open("xb") as stream:
            writer=EpisodeMCAP(stream,{"provenance":"verified full-motion physics, no synchronized RGB published",
                          "command_joint_order":joints.tolist(),"source_file_sha256":sha(src)},
                          topics=(MSTATE,ACT,MTASK))
            for i,t in enumerate(ticks):
                writer.write(int(t),i,{MSTATE:{"physics_state":state[i].tolist(),"next_physics_state":state[i+1].tolist()},
                    ACT:{"joint_target_rad":target[i].tolist(),"waypoint_world_xy_yaw":world[i].tolist(),
                         "waypoint_local_xy_yaw":local[i].tolist()},
                    MTASK:{"stage":int(stage[i,0]),"segment":int(stage[i,1])}})
            writer.finish()
        temporary.replace(path)
        rows.append({"id":ep["id"]+100,"mcap":f"raw_mcap_full_motion/{path.name}","mcap_sha256":sha(path),
                     "frames":len(ticks),"first_ns":int(ticks[0]),"last_ns":int(ticks[-1])})
    return rows



def recover_vision(out,dataset,rows):
    """Recover a completed vision export if the separate physics archive was interrupted."""
    meta=read(out/"lerobot_v3/meta/info.json")
    assert meta["codebase_version"]=="v3.0" and meta["total_episodes"]==len(rows)
    rows.sort(key=lambda r:(SPLIT[r["split"]],r["id"]))
    start=0
    for i,row in enumerate(rows):
        folder=dataset/("original_50" if row["region"]=="original" else "center_right_50")
        e=row["id"] if row["region"]=="original" else row["source_episode"]
        rawfile=folder/f"episode_{e:03d}"/"supervision.npz"
        with np.load(rawfile,allow_pickle=False) as z:
            time=z["time"]; ticks=z["source_tick"]
        n=row["frames"]; a=out/"raw_mcap"/f"episode_{row['id']:06d}.mcap"
        manifest_meta=read(folder/"dataset.json")
        if row["region"]=="original":
            _,valid=legacy_action(manifest_meta,row,{"source_tick":ticks})
        else:
            valid=np.ones(n,dtype=bool)
        row.update(episode_index=i,start_index=start,mcap=f"raw_mcap/{a.name}",mcap_sha256=sha(a),
                   first_ns=int(round(time[0]*1e9)),last_ns=int(round(time[-1]*1e9)),
                   action_available_frames=int(valid.sum()),supervised_frames=(n+1)//2 if row["region"]=="original" else n)
        start+=n
    assert start==meta["total_frames"]
    return rows,start

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--limit",type=int,help="Export a prefix for a short smoke test")
    p.add_argument("--skip-full-motion",action="store_true")
    p.add_argument("--resume-existing-vision",action="store_true",help="Resume a completed vision export whose separate physics export was interrupted")
    args=p.parse_args()
    args.dataset=args.dataset.resolve()
    prepared=read(args.dataset/"manifest.json")
    known=prepared["episodes"][:args.limit]
    repo_id=REPO_ID if prepared["version"]==100 else "local/k1_fetchman_50"
    assert known and args.workers>0
    if args.resume_existing_vision:
        if (args.out/"manifest.json").exists() or (args.out/"raw_mcap_full_motion").exists():
            p.error("for recovery, leave only the completed raw_mcap and lerobot_v3 folders active")
        rows,count=recover_vision(args.out,args.dataset,known)
    else:
        args.out.mkdir(parents=True,exist_ok=False)
        (args.out/"raw_mcap").mkdir()
        with ProcessPoolExecutor(args.workers) as pool:
            rows=list(pool.map(write_episode,((args.dataset,args.out/"raw_mcap",row) for row in known)))
        print(f"MCAP {len(rows)} episodes complete",flush=True)
        rows.sort(key=lambda r:(SPLIT[r["split"]],r["id"]))
        count=write_lerobot(args.out,rows,read(args.dataset/"original_50/dataset.json"),repo_id=repo_id)
    full=[] if args.skip_full_motion or args.limit or prepared["version"]!=100 else write_full_motion(args.out)
    put_json(args.out/"manifest.json", {"schema":1,"fps":FPS,"version":prepared["version"],"repo_id":repo_id,
             "prepared_manifest_sha256":sha(args.dataset/"manifest.json"),"rgb_storage":"lossless H.264 RGB MP4, canonical LeRobot v3 video layout",
             "episode_count":len(rows),"frame_count":count,"episodes":rows,"full_motion_no_rgb":full})
    print(f"Export complete: {args.out}",flush=True)


if __name__=="__main__":
    main()
