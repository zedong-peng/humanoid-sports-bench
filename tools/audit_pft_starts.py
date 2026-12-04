"""Measure the Marine station preparations before applying any dynamics."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import mujoco
import numpy as np

from sports_bench.gym.build import SCENE
from sports_bench.gym.contact import starting_geometry
from sports_bench.gym.dex3 import posture
from sports_bench.gym.pft import ALT_BAR, MarinePFT, NATIVE_STARTS, load_starts
from tools.pft_pushup_witness import cycle


def measure(env):
    model, data = env.model, env.data
    mujoco.mj_forward(model, data)
    form = env.sensor.sample(data)
    return dict(geometry=starting_geometry(model, data, set(env.sensor.groups)),
                floor=sorted(form.floor), toes=form.toe_contacts, bilateral_bar_grip=form.both_grips,
                pushup_start=form.push_start, plank_start=form.valid_plank,
                min_elbow_degrees=form.elbow_degrees, external_support=form.other_support)


def audit():
    legacy = load_starts()
    rows = {}
    for event, bar in (("pullup", "rack"), ("pullup", "freestanding"), ("pushup", "rack"), ("plank", "rack")):
        with MarinePFT(upper="pullup" if event == "pullup" else "pushup", bar=bar) as env:
            env.reset(seed=0)
            env._station_pose(event)
            name = "pullup_" + bar if event == "pullup" else event
            rows[name] = {"native": measure(env)}
            robot, data = env.robot, env.data
            root = data.joint("c1/floating_base_joint").qpos
            old = legacy["stations"][event]
            root[:] = old["root"]
            if bar == "freestanding":
                root[:3] += np.array(ALT_BAR) - data.geom("pullup_bar").xpos
            joints = posture(robot.joint_names, old["joint_pos"], legacy["joint_names"], closed=event == "pullup")
            data.qpos[robot.qpos] = data.ctrl[robot.motors] = joints
            rows[name]["legacy_mapping"] = measure(env)
            if event == "pushup":
                motion = cycle()
                root[:] = motion["initial_root"]
                joints = posture(robot.joint_names, motion["knots"][0]["joint_pos"], legacy["joint_names"])
                data.qpos[robot.qpos] = data.ctrl[robot.motors] = joints
                rows["legacy_pushup_cycle"] = measure(env)
    sources = (NATIVE_STARTS, NATIVE_STARTS.with_name("pft-starts.json"),
               NATIVE_STARTS.with_name("pft-pushup-cycle.json"), SCENE)
    return {"mujoco": mujoco.__version__, "setups": rows,
            "inputs": {p.name: sha256(p.read_bytes()).hexdigest() for p in sources}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(audit(), indent=2, allow_nan=False) + "\n")
