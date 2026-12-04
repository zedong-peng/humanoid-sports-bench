"""Run frozen public controllers on complete registered pickup-and-return episodes."""

import argparse
import hashlib
import io
import json
import platform
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import numpy as np

from sports_bench.gym import pickup
from sports_bench.gym.build import SCENE
from sports_bench.gym.env import CONTROL_HZ
from tools import pickup_policies as policies

TASK = "sports_bench:EmbodiedGym-PickupReturn-v0"


def save_motor_replay(prefix, actions, room):
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer, actions=np.stack(actions), joint_names=np.asarray(room.robot.joint_names)
    )
    content = buffer.getvalue()
    sha = hashlib.sha256(content).hexdigest()
    path = prefix.with_name(f"{prefix.stem}-{sha[:12]}.npz")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(content)
    Path(tmp.name).replace(path)
    return {
        "file": path.name,
        "sha256": sha,
        "control_hz": CONTROL_HZ,
        "end_qpos_sha256": hashlib.sha256(room.data.qpos.tobytes()).hexdigest(),
    }


def load_motor_replay(record_path, trace, room, steps):
    path = record_path.parent / trace["file"]
    if policies.sha256(path) != trace["sha256"]:
        raise ValueError("Pickup motor tape digest differs from the recorded digest")
    with np.load(path, allow_pickle=False) as tape:
        actions = tape["actions"]
        if (
            tape["joint_names"].tolist() != list(room.robot.joint_names)
            or actions.shape != (steps, *room.action_space.shape)
            or trace["control_hz"] != CONTROL_HZ
        ):
            raise ValueError("Pickup motor names, command count or control rate differ from the episode")
    return actions


def score_episode(env, obs, seed, policy_step, *, sample_every=0, record_at=None):
    """Step the registered task through its referee termination or time limit."""
    room = env.unwrapped
    origin = room.data.xpos[room.robot.pelvis, :2].copy()
    start_range = float(np.linalg.norm(origin - room.home[:2]))
    trace = []
    if sample_every:
        trace.append([0.0, *origin.tolist(), start_range])
    nearest = start_range
    nearest_step = 0
    path_length = 0.0
    previous_xy = origin.copy()
    peak_lift = 0.0
    jaw_contact = False
    phases = ["approach"]
    timings = []
    clipped = 0
    actions = []
    grip_steps = 0
    while True:
        start = time.perf_counter()
        raw = policy_step(obs)
        timings.append(time.perf_counter() - start)
        targets = np.clip(raw, env.action_space.low, env.action_space.high).astype(
            np.float32
        )
        clipped += int(np.count_nonzero(raw != targets))
        if record_at is not None:
            actions.append(targets)
        obs, reward, done, truncated, info = env.step(targets)
        base_xy = room.data.xpos[room.robot.pelvis, :2]
        target = room.data.xpos[room.body]
        path_length += float(np.linalg.norm(base_xy - previous_xy))
        previous_xy[:] = base_xy
        target_range = float(np.linalg.norm(base_xy - target[:2]))
        if target_range < nearest:
            nearest, nearest_step = target_range, room.steps
        peak_lift = max(peak_lift, float(target[2] - room.home[2]))
        grip, touched, _, _ = room._contacts()
        jaw_contact |= touched
        grip_steps += int(grip)
        if info["phase"] != phases[-1]:
            phases.append(info["phase"])
        if sample_every and (room.steps % sample_every == 0 or done or truncated):
            trace.append([info["sim_seconds"], *base_xy.tolist(), target_range])
        if done or truncated:
            break
    result = {
        "target": info["target_dumbbell"],
        "seed": seed,
        "outcome": info["outcome"],
        "reward": reward,
        "phases": phases,
        "terminated": done,
        "truncated": truncated,
        "control_steps": room.steps,
        "simulation_s": info["sim_seconds"],
        "start_pelvis_target_xy_m": start_range,
        "closest_pelvis_target_xy_m": nearest,
        "closest_at_simulation_s": nearest_step / CONTROL_HZ,
        "final_pelvis_target_xy_m": target_range,
        "pelvis_xy_path_length_m": path_length,
        "final_pelvis_displacement_xy_m": (base_xy - origin).tolist(),
        "target_jaw_contact": jaw_contact,
        "correct_grip_steps": grip_steps,
        "peak_target_lift_m": peak_lift,
        "held_s": info["held_s"],
        "settled_s": info["settled_s"],
        "clipped_motor_targets": clipped,
        "median_controller_cpu_wall_ms": float(1000 * np.median(timings)),
    }
    if record_at is not None:
        result["replay"] = save_motor_replay(record_at, actions, room)
    if sample_every:
        result["trajectory_columns"] = [
            "simulation_s",
            "pelvis_x_m",
            "pelvis_y_m",
            "target_distance_xy_m",
        ]
        result["trajectory"] = trace
    return result


def replay_record(path, sides):
    report = json.loads(path.read_bytes())
    if (
        report["entry_point"] != TASK
        or report["scene_sha256"] != policies.sha256(SCENE)
        or report["referee_sha256"] != policies.sha256(pickup.__file__)
    ):
        raise ValueError("Pickup task, room or referee differs from the recorded version")
    verified = []
    for side in sides:
        matches = [
            row for row in report["episodes"]
            if row.get("setup", {}).get("side") == side and "replay" in row
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one {side} pickup episode with a native motor tape")
        episode = matches[0]
        with gym.make(TASK, **episode["setup"]) as env:
            obs, _ = env.reset(seed=episode["seed"])
            room = env.unwrapped
            tape = episode["replay"]
            actions = iter(load_motor_replay(path, tape, room, episode["control_steps"]))
            try:
                replayed = score_episode(env, obs, episode["seed"], lambda _: next(actions))
            except StopIteration as error:
                raise ValueError("Pickup motor tape ended before the replayed episode") from error
            state_hash = hashlib.sha256(room.data.qpos.tobytes()).hexdigest()
        fields = (
            "target", "phases", "outcome", "control_steps", "target_jaw_contact",
            "correct_grip_steps", "peak_target_lift_m", "held_s", "settled_s",
        )
        if state_hash != tape["end_qpos_sha256"] or any(replayed[k] != episode[k] for k in fields):
            raise ValueError("Pickup motor replay diverged from the recorded state or referee result")
        verified.append({
            **{key: replayed[key] for key in fields},
            "end_qpos_sha256": state_hash,
            "motor_tape_sha256": tape["sha256"],
        })
    return verified


def episode(family, directory, side, seed, match_gains=False):
    with gym.make(TASK, mass_kg=2.5, side=side, vision=family == "viral") as env:
        obs, info = env.reset(seed=seed)
        room = env.unwrapped
        names = info["joint_names"]
        if family == "viral":
            controller = policies.Viral(directory, names)
        else:
            controller = policies.Lucky(directory, names, room)
        policy_step = (
            policies.match_lucky_gains(directory, controller, room)
            if match_gains
            else controller
        )
        result = score_episode(env, obs, seed, policy_step)
        if family == "viral":
            result["homie_walk_steps"] = controller.walk_steps
            result["homie_stand_steps"] = room.steps - controller.walk_steps
        else:
            result["waypoints_reached"] = 4 - len(controller.waypoints)
            result["right_reacher_steps"] = controller.reach_steps
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--policy", choices=policies.FILES)
    source.add_argument("--verify", type=Path, help="Verify archived motor replays for the requested slot sides")
    parser.add_argument(
        "--weights", type=Path, help="Directory for the pinned public files"
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing files from their publishers",
    )
    parser.add_argument(
        "--sides", nargs="+", choices=("left", "right"), default=["left", "right"]
    )
    parser.add_argument(
        "--match-lucky-gains",
        action="store_true",
        help="Match the upstream motor impedance at each observation",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.verify is not None:
        blob = json.dumps(replay_record(args.verify, args.sides), indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(blob)
        print(blob, end="")
        return
    if args.match_lucky_gains and args.policy != "lucky":
        parser.error(
            "--match-lucky-gains applies to the Lucky Robots walker and reacher"
        )
    folder = args.weights or Path("runs") / args.policy
    policies.verify_assets(args.policy, folder, args.fetch)
    packages = ["mujoco", "gymnasium", "numpy", "onnxruntime"]
    if args.policy == "viral":
        packages.extend(["torch", "pillow", "pyyaml"])
    report = {
        "policy": args.policy,
        "upstream_revision": policies.VIRAL_REV
        if args.policy == "viral"
        else policies.LUCKY_REV,
        "weights_sha256": {
            name: digest for name, (_, digest) in policies.FILES[args.policy].items()
        },
        "inputs": "head RGB and joint/IMU observation"
        if args.policy == "viral"
        else "privileged ground-truth navigation, base velocity and scripted target, grip and release",
        "platform": [platform.system(), platform.machine()],
        "python": platform.python_version(),
        "versions": {pkg: version(pkg) for pkg in packages},
        "entry_point": TASK,
        "control_hz": CONTROL_HZ,
        "motor_targets": "50 Hz source impedance compensation"
        if args.match_lucky_gains
        else "published joint-angle targets",
        "scene_sha256": policies.sha256(SCENE),
        "referee_sha256": policies.sha256(pickup.__file__),
        "adapter_sha256": policies.sha256(policies.__file__),
        "runner_sha256": policies.sha256(__file__),
        "episodes": [],
    }
    for side in args.sides:
        run = episode(args.policy, folder, side, args.seed, args.match_lucky_gains)
        report["episodes"].append(run)
        print(
            f"{args.policy} {side} {run['outcome']} at {run['simulation_s']:.2f} s",
            file=sys.stderr,
            flush=True,
        )
    blob = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(blob)
    print(blob, end="")


if __name__ == "__main__":
    main()
