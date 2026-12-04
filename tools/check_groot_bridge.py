"""Compare the gym's G1 bridge to Arena's published HOMIE implementation."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np

from tools import evaluate_groot as groot
from tools.evaluate_pickup import TASK
from tools.pickup_policies import sha256


def check(arena, weights):
    sys.path.insert(0, str(arena.resolve()))
    # The reference constructor asks Isaac Lab to retrieve the two ONNX files.
    # Resolve those to our verified downloads and run its original policy methods.
    assets_name = "isaaclab.utils.assets"
    previous = sys.modules.get(assets_name)
    sys.modules[assets_name] = SimpleNamespace(
        retrieve_file_path=lambda path, **kw: path
    )
    try:
        from isaaclab_arena_g1.g1_env.g1_supplemental_info import G1SupplementalInfo
        from isaaclab_arena_g1.g1_whole_body_controller.wbc_policy.policy.g1_homie_policy import (
            G1HomiePolicyV2,
        )
    finally:
        if previous is None:
            del sys.modules[assets_name]
        else:
            sys.modules[assets_name] = previous

    body_names = G1SupplementalInfo().body_actuated_joints
    if len(body_names) != 29:
        raise ValueError("Unexpected upstream body ordering")
    config = (
        arena
        / "isaaclab_arena_g1/g1_whole_body_controller/wbc_policy/config/g1_homie_v2.yaml"
    )
    paths = ",".join(str((weights / f"{x}.onnx").resolve()) for x in ("stand", "walk"))
    # The upstream body observations are already in WBC order here.
    body = SimpleNamespace(
        get_joint_group_indices=lambda group: (
            list(range(29)) if group == "body" else list(range(15))
        )
    )
    controls = []
    for speed in (0.0, 0.35):
        with gym.make(TASK) as env:
            obs, info = env.reset(seed=0)
            room = env.unwrapped
            bridge = groot.ArenaG1(info["joint_names"], weights)
            ref = G1HomiePolicyV2(body, str(config.resolve()), paths)
            body_ids = [info["joint_names"].index(n) for n in body_names]
            origin = room.data.xpos[room.robot.pelvis].copy()
            min_z, error = float(origin[2]), 0.0
            row = {k: np.zeros(n, np.float32) for k, n in groot.WIDTHS.items()}
            row["navigate_command"][0] = speed
            row["base_height_command"][0] = 0.74
            state = bridge.state(obs)
            for side in groot.SIDES:
                row[side + "_arm"][:] = state[side + "_arm"]
            for _ in range(150):
                ref.set_goal(
                    {
                        "navigate_cmd": row["navigate_command"][None],
                        "base_height_command": row["base_height_command"],
                        "torso_orientation_rpy_cmd": np.zeros((1, 3)),
                    }
                )
                ref.set_observation(
                    {
                        "q": obs["joint_pos"][body_ids][None],
                        "dq": obs["joint_vel"][body_ids][None],
                        "floating_base_pose": np.r_[
                            room.data.xpos[room.robot.pelvis],
                            room.data.xquat[room.robot.pelvis],
                        ][None],
                        "floating_base_vel": np.r_[
                            np.zeros(3), obs["base_angular_vel"]
                        ][None],
                    }
                )
                expected = ref.get_action()["body_action"][0]
                targets = bridge.motors(obs, row)
                error = max(
                    error, float(np.max(np.abs(targets[body_ids[:15]] - expected)))
                )
                obs, _, done, trunc, info = env.step(
                    np.clip(targets, env.action_space.low, env.action_space.high)
                )
                min_z = min(min_z, float(room.data.xpos[room.robot.pelvis, 2]))
                if done or trunc:
                    break
            if error > 1e-4:
                raise AssertionError(f"HOMIE lower-body motor error {error}")
            controls.append(
                {
                    "navigation_x_m_s": speed,
                    "control_steps": room.steps,
                    "outcome": info["outcome"],
                    "pelvis_displacement_m": (
                        room.data.xpos[room.robot.pelvis] - origin
                    ).tolist(),
                    "min_pelvis_z_m": min_z,
                    "max_lower_body_target_error_rad": error,
                }
            )
    return {
        "arena_revision": groot.ARENA_REV,
        "wbc_sha256": groot.WBC_DIGESTS,
        "adapter_sha256": sha256(groot.__file__),
        "check_sha256": sha256(__file__),
        "controls": controls,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arena", required=True, type=Path)
    parser.add_argument("--wbc", type=Path, default=Path("runs/groot17/wbc"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(check(args.arena, args.wbc), indent=2, allow_nan=False) + "\n"
    )
