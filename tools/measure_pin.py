"""Try a free selector pin with commanded height, lateral and angular errors."""

import argparse
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import mujoco as mj

from sports_bench.gym.build import scene_xml
from sports_bench.gym.machines import PIN_X, PLATE_FRONT
from tools.measure_equipment import Trial, move_pin, pull_and_return


def insertion(env, height_mm=0.0, lateral_mm=0.0, pitch_deg=0.0):
    t = Trial(env, {"stack_kg": {"left": 20, "right": 30}})
    t.settle(0.3)
    stages = move_pin(
        t,
        "left",
        40,
        vertical_error=height_mm / 1000,
        lateral_error=lateral_mm / 1000,
        pitch_deg=pitch_deg,
    )
    row = t.d.body("cable_left_plate_8").xpos
    pin = t.d.body("cable_left_pin")
    residual = pin.xpos - (row + [PIN_X, PLATE_FRONT, 0])
    seated = t.info["stack_kg"]["left"] == 40
    trial = {
        "command_height_mm": height_mm,
        "command_lateral_mm": lateral_mm,
        "command_pitch_deg": pitch_deg,
        "withdrawal_mm": 1000 * stages[0]["out_m"],
        "insertion_end_depth_shortfall_mm": 1000 * stages[-1]["out_m"],
        "seated_after_release": seated,
        "residual_xyz_mm": (1000 * residual).tolist(),
        "opposite_kg": t.info["stack_kg"]["right"],
    }
    if seated and height_mm == lateral_mm == pitch_deg == 0:
        trial["pull"] = pull_and_return(t, "left")
    return trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    probes = [{}] + [
        {key: value}
        for key, magnitudes in (
            ("height_mm", (0.5, 1.0, 2.0)),
            ("lateral_mm", (0.5, 1.0, 2.0)),
            ("pitch_deg", (0.25, 1.0, 3.0)),
        )
        for magnitude in magnitudes
        for value in (-magnitude, magnitude)
    ]
    with gym.make("sports_bench:EmbodiedGym-v0", selector_guidance="free") as env:
        readings = [insertion(env, **args_) for args_ in probes]
    result = {
        "mujoco": mj.__version__,
        "seed": 0,
        "entry_point": "EmbodiedGym-v0",
        "selector_guidance": "free",
        "scene_sha256": hashlib.sha256(scene_xml("free").encode()).hexdigest(),
        "fixture_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "motion_script_sha256": hashlib.sha256(
            Path(move_pin.__code__.co_filename).read_bytes()
        ).hexdigest(),
        "trials": readings,
    }
    data = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(data)
    print(data, end="")


if __name__ == "__main__":
    main()
