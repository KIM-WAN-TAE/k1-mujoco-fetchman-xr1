"""On-disk LeRobot schema shared by export, training, and verification."""
RGB = "observation.images.head_rgb"
STATE = "observation.state"
ACTION = "action"
TASK = "Walk to the carton, grasp it with both hands, and carry it to the table."
FPS = 25
PERIOD_NS = 40_000_000
REPO_ID = "local/k1_fetchman_100"
SPLIT = {"fit": 0, "validation": 1, "test": 2}
REGION = {"original": 0, "center": 1, "right": 2, "pico": 3}
LABELS = {
    "xy": ("fetchman.waypoint_xy_m", (3, 2), "float32"),
    "angle": ("fetchman.waypoint_yaw_rad", (3,), "float32"),
    "dock": ("fetchman.dock_xy_m", (2,), "float32"),
    "dock_yaw": ("fetchman.dock_yaw_rad", (1,), "float32"),
    "phase": ("fetchman.stage", (1,), "int64"),
    "dock_valid": ("fetchman.dock_valid", (1,), "int64"),
    "dock_enter": ("fetchman.dock_enter", (1,), "int64"),
}
INTEGERS = ("record.timestamp_ns", "record.source_tick", "record.legacy_episode_id", "record.split",
            "record.region", "record.stage", "action.valid", "fetchman.supervision_valid")
