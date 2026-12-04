"""Replay a recorded station trial and export its contact forces and joint motion."""

import argparse
import csv
import hashlib
import json
import time
from contextlib import ExitStack
from pathlib import Path

import gymnasium as gym
import numpy as np

from sports_bench.gym import strength
from sports_bench.gym.build import SCENE
from sports_bench.gym.env import CONTROL_HZ


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flexion(first, middle, last):
    upper, lower = middle - first, last - middle
    cosine = (upper @ lower) / (np.linalg.norm(upper) * np.linalg.norm(lower))
    return float(np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0))))


def observations(room):
    d = room.data
    row = room.evidence()
    row["load_intact"] = room.load_intact()
    row["implement_z_m"] = d.xpos[room.body, 2]
    row["implement_speed_m_s"] = np.linalg.norm(d.joint(room.name).qvel[:3])
    torso = d.body("c1/torso_link").xmat.reshape(3, 3)
    row["torso_up_z"], row["chest_forward_z"] = torso[2, 2], torso[2, 0]
    for side in ("left", "right"):
        arm_links = ("shoulder_pitch", "elbow", "wrist_yaw")
        leg_links = ("hip_pitch", "knee", "ankle_roll")
        shoulder, elbow, wrist = (d.body(f"c1/{side}_{j}_link").xpos for j in arm_links)
        hip, knee, ankle = (d.body(f"c1/{side}_{j}_link").xpos for j in leg_links)
        row[side + "_elbow_flexion_deg"] = flexion(shoulder, elbow, wrist)
        row[side + "_knee_flexion_deg"] = flexion(hip, knee, ankle)
        row[side + "_hip_minus_knee_z_m"] = hip[2] - knee[2]
        arm = elbow - shoulder
        row[side + "_upper_arm_down_cosine"] = -arm[2] / np.linalg.norm(arm)
    return row


def replay(path, report, episode, csv_path=None, view=False, interval=None):
    trace = episode["replay"]
    trace_path = path.parent / trace["file"]
    if (
        digest(trace_path) != trace["sha256"]
        or digest(SCENE) != report["scene_sha256"]
        or digest(strength.__file__) != report["station_sha256"]
    ):
        raise ValueError(
            "Replay, room or station source differs from the recorded version"
        )
    with np.load(trace_path, allow_pickle=False) as archive:
        actions = archive["actions"]
    with ExitStack() as stack:
        env = stack.enter_context(
            gym.make(
                report["entry_point"],
                exercise=episode["exercise"],
                max_steps=episode["steps"],
                **episode["setup"],
            )
        )
        env.reset(seed=episode["seed"])
        room = env.unwrapped
        if actions.shape != (episode["steps"], *env.action_space.shape):
            raise ValueError(
                "The replay must contain one motor target for every control tick"
            )
        if not np.isclose(room.mass, episode["opening_mass_kg"]):
            raise ValueError("Replay implement mass differs from the trial")
        if view:
            from mujoco import viewer

            window = stack.enter_context(viewer.launch_passive(room.model, room.data))
            window.cam.lookat[:] = room.home
            window.cam.distance = 3.0
            window.cam.elevation = -16.0
        if csv_path is not None:
            stream = stack.enter_context(csv_path.open("w", newline=""))
            writer = csv.DictWriter(stream, fieldnames=["time_s", *observations(room)])
            writer.writeheader()
        grip_steps = supported_in_interval = 0
        intact = True
        first, last = interval or (1, len(actions))
        begin = time.monotonic()
        for idx, action in enumerate(actions, 1):
            env.step(action)
            if csv_path is not None:
                sample = observations(room)
                writer.writerow({"time_s": idx / CONTROL_HZ, **sample})
            else:
                sample = room.evidence()
            grip_steps += int(sample["gripped"])
            if first <= idx <= last:
                intact &= room.load_intact()
                supported_in_interval += int(
                    sample["gripped"]
                    and sample["support_N"]
                    >= 0.8 * room.mass * -room.model.opt.gravity[2]
                )
            if view and window.is_running():
                window.sync()
                time.sleep(max(0.0, begin + idx / CONTROL_HZ - time.monotonic()))
        end = hashlib.sha256(room.data.qpos.tobytes()).hexdigest()
    if end != trace["end_qpos_sha256"] or grip_steps != episode["correct_grip_steps"]:
        raise ValueError("Replay diverged from the recorded joint state or grip count")
    return {
        "exercise": episode["exercise"],
        "steps": len(actions),
        "load_intact_in_interval": intact,
        "supported_steps_in_interval": supported_in_interval,
        "correct_grip_steps": grip_steps,
        "end_qpos_sha256": end,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("exercise", choices=strength.STATIONS)
    parser.add_argument("--view", action="store_true")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    report = json.loads(args.record.read_text())
    episodes = [e for e in report["episodes"] if e["exercise"] == args.exercise]
    if len(episodes) != 1 or "replay" not in episodes[0]:
        parser.error("Choose an exercise with one motor replay in this record")
    print(json.dumps(replay(args.record, report, episodes[0], args.csv, args.view)))


if __name__ == "__main__":
    main()
