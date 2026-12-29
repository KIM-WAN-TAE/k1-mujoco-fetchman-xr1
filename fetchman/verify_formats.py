"""Check every synchronized state/command/label and sample decoded RGB through LeRobot."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from export_formats import FULL, convert_frame, read, sha, source_episode, put_json
from lerobot_fields import FPS, PERIOD_NS, RGB, SPLIT
from lerobot_samples import FetchManLeRobot
from mcap_frames import ACT, CAM, LABEL, STATE, TASK, frames


def verify(out, prepared):
    dataset = FetchManLeRobot(out)
    manifest = dataset.manifest
    source = read(prepared/"manifest.json")
    assert sha(prepared/"manifest.json") == manifest["prepared_manifest_sha256"]
    expected = {e["id"]:e for e in source["episodes"]}
    assert set(dataset.rows) <= set(expected)
    meta = read(out/"lerobot_v3/meta/info.json")
    assert meta["fps"]==FPS and meta["codebase_version"]=="v3.0"
    count_by_split = Counter(row["split"] for row in manifest["episodes"])
    ranges={}; start=0
    for split, key in (("fit","train"),("validation","validation"),("test","test")):
        n=count_by_split[split]
        if n:ranges[key]=f"{start}:{start+n}"
        start+=n
    assert meta["splits"]==ranges
    tallies=Counter()
    for row in manifest["episodes"]:
        assert all(row[k]==v for k,v in expected[row["id"]].items())
        assert dataset.reader.meta.episodes[row["episode_index"]]["length"]==row["frames"]
        mcap=out/row["mcap"]
        assert sha(mcap)==row["mcap_sha256"]
        ep, original, raw, labels, label_valid, action, action_valid = source_episode(prepared,row)
        sample=sorted({0,row["frames"]//2,row["frames"]-1})
        rgb=dict(zip(sample,dataset.rgb(row["id"],sample),strict=True))
        wanted_t=np.rint(raw["time"]*1e9).astype(np.int64)
        rgb_digest=hashlib.sha256()
        expected_frames={}
        for j,(t,i,g) in enumerate(frames(mcap)):
            assert j==i and t==wanted_t[i]==row["first_ns"]+PERIOD_NS*i
            numeric=convert_frame(row,t,g)
            numeric.pop("task")
            if not expected_frames:
                expected_frames={key:np.empty((row["frames"],*val.shape),dtype=val.dtype) for key,val in numeric.items()}
            for key,value in numeric.items():expected_frames[key][i]=value
            assert (g[STATE]["proprioception"]==raw["proprio"][i].tolist()
                and g[STATE]["qpos"]==raw["reference_qpos"][i].tolist()
                and g[STATE]["source_tick"]==raw["source_tick"][i])
            assert (g[ACT]["joint_target_rad"]==action[i].tolist()
                and g[ACT]["joint_target_valid"]==action_valid[i])
            wvalid=bool(raw["waypoint_valid"][i]) if "waypoint_valid" in raw else int(raw["phase"][i]) in (0,1,3,4)
            assert g[ACT]["waypoint_local_xy_yaw"]==(raw["waypoint"][i].tolist() if wvalid else None)
            world=raw["waypoint_world"][i].tolist() if wvalid and "waypoint_world" in raw else None
            assert g[ACT]["waypoint_world_xy_yaw"]==world
            if "measured_physics_state" in raw:
                assert g[STATE]["qvel"]==raw["measured_physics_state"][i,37:].tolist()
            assert g[TASK]==dict(stage=int(raw["phase"][i]),split=row["split"],region=row["region"])
            assert g[LABEL]["valid"]==label_valid[i]
            for key,value in labels.items():assert g[LABEL][key]==value[i].tolist(), (row["id"],i,key)
            rgb_digest.update(g[CAM])
            if i in rgb:
                with Image.open(io.BytesIO(g[CAM])) as img: np.testing.assert_array_equal(rgb[i],np.asarray(img.convert("RGB")))
                tallies["official_reader_rgb_samples"]+=1
        assert j+1==row["frames"] and rgb_digest.hexdigest()==sha(ep/"head.jpgpack")
        if row["region"]=="original":
            from train_k1_rolling_waypoints import build_labels
            # Trainer's legacy reset augmentation is always applied at segment zero.
            assert build_labels(Path(original["source"]),ep.parent,row["id"])["segment"][0]==0
        index = list(range(row["start_index"],row["start_index"]+row["frames"]))
        tab=dataset.reader.hf_dataset.select_columns([*expected_frames,"frame_index","episode_index","timestamp"]).with_format("numpy")[index]
        for key,value in expected_frames.items():
            np.testing.assert_array_equal(tab[key].reshape(value.shape),value,err_msg=f"episode={row['id']} {key}")
        np.testing.assert_array_equal(tab["frame_index"],np.arange(row["frames"]))
        np.testing.assert_array_equal(tab["episode_index"],np.full(row["frames"],row["episode_index"]))
        np.testing.assert_allclose(tab["timestamp"],np.arange(row["frames"])/FPS,rtol=0,atol=1e-5)
        tallies["frames"]+=row["frames"]
        tallies["episodes"]+=1
        print(f"checked episode {row['id']:03d} ({j+1} frames)",flush=True)
    assert tallies["frames"]==manifest["frame_count"]
    full = {ep["id"]+100:ep for ep in read(FULL/"dataset.json")["episodes"]}
    for row in manifest["full_motion_no_rgb"]:
        ep=full[row["id"]];path=out/row["mcap"]
        assert sha(path)==row["mcap_sha256"]
        with np.load(FULL/ep["raw"],allow_pickle=False) as z:
            raw={key:z[key] for key in ("time","state","target","command_world","command_local","stage_segment")}
        for j,(t,i,g) in enumerate(frames(path,topics=(STATE,ACT,TASK))):
            assert t==round(raw["time"][i]*1e9) and i==j
            assert (g[STATE]["physics_state"]==raw["state"][i].tolist()
                and g[STATE]["next_physics_state"]==raw["state"][i+1].tolist()
                and g[ACT]["joint_target_rad"]==raw["target"][i].tolist()
                and g[ACT]["waypoint_world_xy_yaw"]==raw["command_world"][i].tolist()
                and g[ACT]["waypoint_local_xy_yaw"]==raw["command_local"][i].tolist()
                and (g[TASK]["stage"],g[TASK]["segment"])==tuple(raw["stage_segment"][i]))
        assert j+1==row["frames"]
        tallies["full_motion_no_rgb_episodes"]+=1
        tallies["full_motion_50hz_frames"]+=row["frames"]
    result=dict(tallies, splits=dict(count_by_split), rgb="All MCAP JPEG bytes checked; 3 exact decoded LeRobot RGB samples per episode",
                provenance="Only recorded RGB; complete 50 Hz physics is verified separately from LeRobot vision samples")
    result["source_world_waypoints_and_qvel_samples"]=sum(e["frames"] for e in manifest["episodes"] if e["region"]!="original")
    camera_audit=out/"lerobot_v3/head_rgb_video_verification.json"
    if dataset.is_video:
        evidence=read(camera_audit)
        assert evidence["video_files"]==tallies["episodes"] and evidence["frames"]==tallies["frames"]
        for row in evidence["videos"]: assert (out/"lerobot_v3"/row["file"]).is_file()
        result.update(camera_storage="videos/observation.images.head_rgb/<chunk>/<file>.mp4",
                      camera_mp4_files=evidence["video_files"],camera_all_decoded_frames_rgb_exact=evidence["all_decoded_frames_rgb_exact"])
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export",type=Path,required=True)
    p.add_argument("--dataset",type=Path,required=True)
    args=p.parse_args()
    result=verify(args.export,args.dataset)
    put_json(args.export/"verification.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
