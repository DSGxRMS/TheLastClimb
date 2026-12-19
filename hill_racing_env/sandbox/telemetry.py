"""Record student simulation ticks in the column-oriented run JSON format."""

import hashlib
import json
import os
import tempfile
import uuid
from copy import deepcopy
from pathlib import Path


RUN_FIELDS = (
    "tick",
    "time_s",
    "distance_m",
    "goal_m",
    "elevation_m",
    "velocity_x_mps",
    "velocity_y_mps",
    "pitch_deg",
    "pitch_rate_dps",
    "throttle_command",
    "brake_command",
    "fuel_remaining",
    "track_ahead_xy_m",
    "track_ahead_valid",
    "fuel_pickup_visible",
    "fuel_pickup_offset_m",
)


class RunRecorder:
    def __init__(self, env, *, seed=None):
        self.env = env
        self.seed = seed
        self.run = None

    def append(self, frame, mode):
        if self.run is None:
            elevations = self.env.current_track.elevations_m
            self.run = {
                "run_id": uuid.uuid4().hex,
                "track_id": hashlib.sha256(json.dumps(elevations).encode()).hexdigest(),
                "episode_seed": self.seed,
                "control_mode": mode,
                "outcome": frame["outcome"],
                "fields": RUN_FIELDS,
                "rows": [],
            }
        elif self.run["control_mode"] != mode:
            self.run["control_mode"] = "mixed"
        self.run["rows"].append(deepcopy([frame[field] for field in RUN_FIELDS]))


def save_run(run, path: Path):
    """Publish a complete JSON file without replacing an existing recording."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=".run-", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(run, handle, allow_nan=False, separators=(",", ":"))
            handle.close()
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
