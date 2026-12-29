"""Create a versioned FetchMan training input bundle from recorded RGB/state packs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
from supervision import FIELDS, labels_for, preflight

PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parent
RUNS = PROJECT / "runs"
REFERENCE = RUNS / "k1_near_table_native_waypoint_20261208"
ORIGINAL = PROJECT / "tech_report/training_data/baseline_20261209/fetchman_approach_50"
CENTER_RIGHT = RUNS / "k1_center_right_grasp50_20261210/dataset"
AUX = {
    "mask_data": REFERENCE / "fetchman_mask_precision_20261209/data",
    "pre_step_resets.npz": REFERENCE / "box_mask_experiment_20261209/data/pre_step_resets.npz",
    "shifted_pairs.npz": REFERENCE / "fetchman_mask_precision_20261209/data/shifted_pairs.npz",
    "recovery_render_fit.npz": REFERENCE / "fresh_mask_policy_20261209/recovery_render_fit.npz",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def put(src, dst, copy):
    src = src.resolve(strict=True)
    if copy:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    else:
        dst.symlink_to(src, target_is_directory=src.is_dir())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", type=int, choices=(50, 100), required=True)
    p.add_argument("--original", type=Path, default=ORIGINAL)
    p.add_argument("--center-right", type=Path, default=CENTER_RIGHT)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--copy", action="store_true", help="materialize the source packs instead of linking to them")
    a = p.parse_args()
    original = read(a.original / "dataset.json")
    extra = []
    if a.version == 100:
        original, extra = preflight(SimpleNamespace(dataset=a.original, new_dataset=a.center_right))
    assert len(original["episodes"]) == 50
    for e in original["episodes"]:
        ep = a.original / f"episode_{e['id']:03d}"
        with np.load(ep / "supervision.npz", allow_pickle=False) as z:
            assert z["proprio"].shape == (e["frames"], 28)
            assert z["offsets"][-1] == (ep / "head.jpgpack").stat().st_size
    a.out.mkdir(parents=True, exist_ok=False)
    aux = a.out / "aux"
    aux.mkdir()
    for name, src in AUX.items():
        put(src, aux / name, a.copy)
    put(a.original, a.out / "original_50", a.copy)
    source_hashes = {"original_50": digest(a.original / "dataset.json")}
    hashes = []
    if extra:
        new_root = a.out / "center_right_50"
        new_root.mkdir()
        put(a.center_right / "dataset.json", new_root / "dataset.json", a.copy)
        source_hashes["center_right_50"] = digest(new_root / "dataset.json")
        for e in extra:
            name = f"episode_{e['source_episode']:03d}"
            new = new_root / name
            new.mkdir()
            for f in ("verification.json", "head.jpgpack", "supervision.npz"):
                put(a.center_right / name / f, new / f, a.copy)
            with np.load(new / "supervision.npz", allow_pickle=False) as raw:
                label = labels_for(raw, read(new / "verification.json"), np.arange(e["frames"]))
            assert set(label) == set(FIELDS)
            np.savez_compressed(new / "labels.npz", **label)
            hashes.append(digest(new / "labels.npz"))
    rows = [dict(id=e["id"], source_episode=e["source_episode"], split=e["split"],
                 frames=e["frames"], region="original") for e in original["episodes"]] + extra
    assert len(rows) == len({e["id"] for e in rows}) == a.version
    assert len(hashes) == 0 or [e["source_episode"] for e in extra] == list(range(50))
    index = {
        "schema_version": 1,
        "version": a.version,
        "camera": original["camera"],
        "fps": original["fps"],
        "scene_sha256": original["scene_sha256"],
        "phase_names": original["phase_names"],
        "splits": dict(Counter(e["split"] for e in rows)),
        "regions": dict(Counter(e["region"] for e in rows)),
        "source_manifests": source_hashes,
        "labels_sha256": hashes,
        "episodes": rows,
    }
    tmp = a.out / "manifest.json.part"
    tmp.write_text(json.dumps(index, indent=2, allow_nan=False) + "\n")
    tmp.replace(a.out / "manifest.json")
    print(json.dumps({"out": str(a.out), "episodes": len(rows), "splits": index["splits"], "regions": index["regions"]}))


if __name__ == "__main__":
    main()
