"""Rerender one verified MuJoCo replay, export it, and compare all representations."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))

import numpy as np
import prepare_near_table_ab as capture

from cyclo_data.sim_export import publish_split
from cyclo_data.workflow import slug
from export_formats import put_json, read, sha, write_episode, write_lerobot
from verify_formats import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=PACKAGE / "docker/workspace")
    parser.add_argument("--name", required=True)
    parser.add_argument("--episode", type=int, default=0)
    args = parser.parse_args()
    name = slug(args.name)
    workspace = args.workspace.resolve()
    check = workspace / "checks/sim" / name
    acquired = check / "capture"
    bundle = check / "mcap"
    out = check / "lerobot_v3"
    for path in (acquired, bundle, out):
        if path.exists() or path.is_symlink():
            parser.error(f"Output already exists: {path}")

    reference = read(PACKAGE / "datasets/training/fetchman100/original_50/dataset.json")
    source, scene = Path(reference["source"]), Path(reference["scene"])
    entries = {row["id"]: row for row in read(source / "manifest.json")["episodes"]}
    row = entries.get(args.episode)
    if not row or not row["independent_replay_exact"] or not row["stable_release_passed"]:
        parser.error("Choose an independently verified original episode with stable placement")
    if sha(scene) != reference["scene_sha256"]:
        parser.error("Scene differs from the verified original replay")
    sonic_config = next(path / capture.SONIC_CONFIG for path in scene.parents
                        if (path / capture.SONIC_CONFIG).is_file())
    _, motor_order = capture.motor_column_order(sonic_config, reference["xr1_joint_order"])
    pack = acquired / "original_50"
    pack.mkdir(parents=True)
    episode = pack / f"episode_{args.episode:03d}"
    capture.init_worker(scene)
    try:
        print(f"Rerendering verified MuJoCo replay {args.episode:03d} at 25 Hz", flush=True)
        packed = capture.pack_episode((source, episode, row, "fit", motor_order))
    finally:
        capture._worker[-1].close()
    put_json(pack / "dataset.json", {**reference, "episodes": [packed],
                                    "split": {str(args.episode): "fit"}})
    prepared = {key: packed[key] for key in ("id", "source_episode", "split", "frames")}
    prepared.update(region="original", capture_origin="fresh 25 Hz RGB render from verified MuJoCo replay states")
    put_json(acquired / "manifest.json", {"version": 50, "episodes": [prepared]})

    with np.load(episode / "supervision.npz", allow_pickle=False) as raw:
        assert raw["offsets"][-1] == (episode / "head.jpgpack").stat().st_size
        assert np.allclose(np.diff(raw["time"]), .04, rtol=0, atol=1e-7)
    out.parent.mkdir(parents=True, exist_ok=True)
    bundle.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sim-chain-", dir=bundle.parent) as temporary:
        staged = Path(temporary) / "export"
        mcap = staged / "raw_mcap"
        mcap.mkdir(parents=True)
        exported = write_episode((acquired, mcap, prepared))
        repo_id = "local/k1_sim_replay_check"
        count = write_lerobot(staged, [exported], reference, repo_id=repo_id)
        put_json(staged / "manifest.json", {
            "schema": 1, "fps": 25, "version": 50, "repo_id": repo_id, "episode_count": 1,
            "prepared_manifest_sha256": sha(acquired / "manifest.json"),
            "frame_count": count, "episodes": [exported], "full_motion_no_rgb": [],
        })
        result = verify(staged, acquired)
        result.update(capture_mode="fresh_camera_render_of_verified_simulation_replay",
                      source_episode=row["source_episode"], source_replay_report=str(
                          source / episode.name / "independent_replay/report.json"),
                      source_physics_replay_passed=True, fresh_capture=str(acquired), lerobot=str(out),
                      duration_s=count / 25, live_pico=False)
        put_json(staged / "verification.json", result)
        publish_split(staged, out, bundle)
    print(f"Verified {count} fresh RGB/state samples through LeRobot v3")
    print(f"Report: {bundle / 'verification.json'}")


if __name__ == "__main__":
    main()
