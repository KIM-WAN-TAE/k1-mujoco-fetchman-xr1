"""Render the latest inference pose in its own MuJoCo process."""

import argparse
import json
from pathlib import Path
import time

from ikea.pico_web_viewer import render_latest_pose


def serve(manifest, directory):
    finished = directory / ".done"
    while not manifest.is_file():
        if finished.is_file():
            return
        time.sleep(.1)
    scene = json.loads(manifest.read_text())["scene"]
    render_latest_pose(scene, directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    serve(args.manifest, args.directory)
