"""Publish K1's standard LeRobot v3 head-camera MP4 layout without changing RGB."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from mcap.reader import make_reader
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.video_utils import get_video_info
import numpy as np

from lerobot_fields import FPS, PERIOD_NS, RGB
from mcap_frames import CAM

VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
CHUNK_SIZE = 1000


def video_file(root, episode):
    return root / VIDEO_PATH.format(video_key=RGB,chunk_index=episode//CHUNK_SIZE,file_index=episode%CHUNK_SIZE)


def encode(job):
    export, dest, row = job
    ep=row["episode_index"]
    target=video_file(dest,ep)
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_suffix(".part.mp4")
    cmd=["ffmpeg","-nostdin","-hide_banner","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24",
         "-s","320x240","-framerate",str(FPS),"-i","pipe:0","-an","-c:v","libx264rgb","-crf","0",
         "-preset","ultrafast","-g",str(FPS),"-threads","1","-pix_fmt","rgb24","-movflags","+faststart","-y",str(temporary)]
    digest=hashlib.sha256()
    with (export/row["mcap"]).open("rb") as stream, subprocess.Popen(cmd,stdin=subprocess.PIPE) as writer:
        n=0
        try:
            for _,channel,msg in make_reader(stream,validate_crcs=True).iter_messages(topics=[CAM]):
                assert msg.sequence==n and msg.log_time==msg.publish_time==row["first_ns"]+PERIOD_NS*n
                with Image.open(io.BytesIO(msg.data)) as im:
                    im=im.convert("RGB")
                    assert im.size==(320,240)
                    rgb=im.tobytes()
                digest.update(rgb)
                writer.stdin.write(rgb)
                n+=1
        finally:
            writer.stdin.close()
        if writer.wait()!=0:raise RuntimeError(f"FFmpeg encode failed for episode {ep}")
    assert n==row["frames"], (ep,n)
    with subprocess.Popen(["ffmpeg","-nostdin","-hide_banner","-loglevel","error","-threads","1","-i",str(temporary),
                           "-an","-threads","1","-f","rawvideo","-pix_fmt","rgb24","pipe:1"],
                           stdout=subprocess.PIPE) as read:
        decoded=hashlib.file_digest(read.stdout,"sha256").hexdigest()
        if read.wait()!=0:raise RuntimeError(f"FFmpeg decode failed for episode {ep}")
    if decoded!=digest.hexdigest():
        raise ValueError(f"Decoded MP4 RGB differs from MCAP in episode {ep}")
    temporary.replace(target)
    return {"episode_index":ep,"legacy_episode_id":row["id"],"frames":n,"file":str(target.relative_to(dest)),
            "decoded_rgb_sha256":decoded}


def rewrite_tables(source,dest,rows):
    shutil.copytree(source/"meta",dest/"meta")
    for f in sorted((source/"data").rglob("*.parquet")):
        file=pq.ParquetFile(f)
        if RGB in file.schema_arrow.names:
            tab=file.read(columns=[k for k in file.schema_arrow.names if k!=RGB])
            metadata=dict(tab.schema.metadata or {})
            if b"huggingface" in metadata:
                hfmeta=json.loads(metadata[b"huggingface"])
                hfmeta.get("info",{}).get("features",{}).pop(RGB,None)
                metadata[b"huggingface"]=json.dumps(hfmeta).encode()
                tab=tab.replace_schema_metadata(metadata)
        else:
            tab=file.read()
        target=dest/f.relative_to(source)
        target.parent.mkdir(parents=True,exist_ok=True)
        pq.write_table(tab,target)
    prefix=f"videos/{RGB}/"
    for f in sorted((dest/"meta/episodes").rglob("*.parquet")):
        tab=pq.read_table(f)
        indices=tab["episode_index"].to_pylist()
        lengths=tab["length"].to_pylist()
        assert all(rows[i]["frames"]==n for i,n in zip(indices,lengths,strict=True))
        for field, values, dtype in (
            ("chunk_index",[i//CHUNK_SIZE for i in indices],pa.int64()),
            ("file_index",[i%CHUNK_SIZE for i in indices],pa.int64()),
            ("from_timestamp",[0.]*len(indices),pa.float64()),
            ("to_timestamp",[n/FPS for n in lengths],pa.float64()),
        ):
            name=prefix+field
            arr=pa.array(values,type=dtype)
            if name in tab.column_names:
                tab=tab.set_column(tab.column_names.index(name),name,arr)
            else:
                tab=tab.append_column(name,arr)
        pq.write_table(tab,f)


def reader_check(root,repo_id,rows,export):
    ds=LeRobotDataset(repo_id,root=root,download_videos=False,video_backend="pyav",return_uint8=True)
    assert ds.num_episodes==len(rows) and ds.num_frames==sum(e["frames"] for e in rows)
    assert ds.meta.video_keys==[RGB]
    n=0
    for e in rows:
        picks={0,e["frames"]//2,e["frames"]-1}
        with (export/e["mcap"]).open("rb") as f:
            for _,_,msg in make_reader(f,validate_crcs=True).iter_messages(topics=[CAM]):
                if msg.sequence not in picks:
                    continue
                x=ds[e["start_index"]+msg.sequence]
                assert int(x["episode_index"])==e["episode_index"] and int(x["frame_index"])==msg.sequence
                assert abs(float(x["timestamp"])-msg.sequence/FPS)<1e-5
                with Image.open(io.BytesIO(msg.data)) as im:
                    np.testing.assert_array_equal(x[RGB].permute(1,2,0).numpy(),np.asarray(im.convert("RGB")))
                n+=1
    return n


def build(export, source, dest, repo_id, rows, workers=8, verify_reader=True):
    dest.mkdir(exist_ok=False)
    rows={r["episode_index"]:r for r in rows}
    rewrite_tables(source,dest,rows)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        videos=[]
        for result in pool.map(encode,((export,dest,r) for r in rows.values())):
            videos.append(result)
            if len(videos)%10==0 or len(videos)==len(rows):
                print(f"Head RGB MP4 {len(videos)}/{len(rows)} — lossless RGB checked",flush=True)
    info_path=dest/"meta/info.json"
    info=json.loads(info_path.read_text())
    info["video_path"]=VIDEO_PATH
    info["features"][RGB].update(dtype="video",info=get_video_info(video_file(dest,0)))
    info_path.write_text(json.dumps(info,indent=2)+"\n")
    n=reader_check(dest,repo_id,list(rows.values()),export) if verify_reader else 0
    audit={"episodes":len(videos),"video_files":len(videos),"all_decoded_frames_rgb_exact":True,
           "frames":sum(v["frames"] for v in videos),"camera":RGB,"fps":FPS,"video_path_template":VIDEO_PATH,
           "encoding":info["features"][RGB]["info"],"official_reader_exact_samples":n,"videos":videos}
    (dest/"head_rgb_video_verification.json").write_text(json.dumps(audit,indent=2)+"\n")
    return audit


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export",type=Path,required=True)
    p.add_argument("--source",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    manifest=json.loads((a.export/"manifest.json").read_text())
    build(a.export,a.source or a.export/"lerobot_v3",a.out,manifest["repo_id"],manifest["episodes"],a.workers)


if __name__=="__main__":
    main()
