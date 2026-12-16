"""Usage: python examples/export_timed_npz.py sweep.spdl fitted.json output.npz"""
import argparse
from pathlib import Path

import numpy as np
from spindle_lidar import api

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("sweep", type=Path)
parser.add_argument("config", help="Fitted JSON for this sweep")
parser.add_argument("output", type=Path, help="New .npz archive")
args = parser.parse_args()

config = api.load_config(args.config)
decoded = api.decode(args.sweep.read_bytes(), config)
if "time" not in decoded["extra"]:
    parser.error("This sweep has no per-point time channel.")

points = decoded["points"]
ticks = np.asarray(decoded["extra"]["time"])
seconds_per_tick = config["extra"]["time"]["unit"]
if ticks.shape != (len(points),) or ticks.dtype.kind not in "iu":
    parser.error("Expected one integer tick per decoded point.")
if not np.isfinite(seconds_per_tick) or seconds_per_tick <= 0:
    parser.error("Expected a positive, finite seconds-per-tick unit.")

# Keep ticks in decoded order so ticks[i] belongs to points[i].
with args.output.open("xb") as archive:
    np.savez(archive, points=points, time_ticks=ticks, seconds_per_tick=seconds_per_tick)

with np.load(args.output, allow_pickle=False) as saved:
    np.testing.assert_array_equal(saved["points"], points)
    np.testing.assert_array_equal(saved["time_ticks"], ticks)
    np.testing.assert_equal(saved["time_ticks"].dtype, ticks.dtype)
    np.testing.assert_equal(saved["seconds_per_tick"].item(), seconds_per_tick)

print(f"Verified {len(points):,} point rows and {len(ticks):,} ticks at {seconds_per_tick:g} s/tick.")
