"""Use the official LeRobot reader without changing FetchMan's label semantics."""
import json

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.video_utils import decode_video_frames

from lerobot_fields import LABELS, RGB, STATE


class FetchManLeRobot:
    def __init__(self, path):
        self.path = path
        self.manifest = json.loads((path/"manifest.json").read_text())
        self.reader = LeRobotDataset(self.manifest["repo_id"], root=path/"lerobot_v3", download_videos=False,
                                     video_backend="pyav",return_uint8=True)
        if self.reader.meta.info.codebase_version != "v3.0":
            raise ValueError("Expected LeRobot v3")
        self.rows = {row["id"]:row for row in self.manifest["episodes"]}
        if len(self.rows) != self.reader.num_episodes or self.reader.num_frames != self.manifest["frame_count"]:
            raise ValueError("LeRobot counts do not match the export manifest")
        self.is_video=RGB in self.reader.meta.video_keys
        self.rgb_view=None if self.is_video else self.reader.hf_dataset.select_columns([RGB])
        keys=[STATE,"record.source_tick","fetchman.supervision_valid",*[v[0] for v in LABELS.values()]]
        self.label_view=self.reader.hf_dataset.select_columns(keys).with_format("numpy")

    def indexes(self, eid, local):
        row=self.rows[eid]
        local=np.asarray(local,dtype=np.int64)
        if np.any((local < 0) | (local >= row["frames"])):
            raise IndexError(f"Read outside episode {eid}")
        return (row["start_index"]+local).tolist()

    def rgb(self, eid, local):
        indices=self.indexes(eid,local)
        if self.is_video:
            entry=self.rows[eid]
            ep=entry["episode_index"]
            base=self.reader.meta.episodes[ep][f"videos/{RGB}/from_timestamp"]
            path=self.reader.root/self.reader.meta.get_video_file_path(ep,RGB)
            timestamps=[base+(i-entry["start_index"])/self.reader.meta.fps for i in indices]
            th=decode_video_frames(path,timestamps,1e-4,backend="pyav",return_uint8=True)
        else:
            channels=self.rgb_view[indices][RGB]
            th=torch.stack(channels)
        if th.dtype != torch.uint8:
            th=th.mul(255).round().clamp(0,255).to(torch.uint8)
        return th.permute(0,2,3,1).numpy()

    def valid_frames(self, eid):
        ep=self.rows[eid]
        view=self.label_view.select_columns(["fetchman.supervision_valid"])
        return np.flatnonzero(view[self.indexes(eid,np.arange(ep["frames"]))]["fetchman.supervision_valid"])

    def supervision(self, eid, local):
        values=self.label_view[self.indexes(eid,local)]
        if not np.asarray(values["fetchman.supervision_valid"]).all():
            raise ValueError(f"Requested unavailable FetchMan labels in episode {eid}")
        labels={key:np.asarray(values[name],dtype=bool if key in ("dock_valid","dock_enter") else dtype)
                for key,(name,_,dtype) in LABELS.items()}
        return values[STATE].copy(), labels, values["record.source_tick"].copy()
