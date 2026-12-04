"""Measure GR00T's opening attempts at five free-weight stations."""

import argparse
import hashlib
import io
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import numpy as np

from sports_bench.gym import strength
from sports_bench.gym.build import SCENE
from sports_bench.gym.env import CONTROL_HZ
from tools import evaluate_groot as groot
from tools.pickup_policies import sha256

TASK = "sports_bench:EmbodiedGym-StrengthStation-v0"
PROMPTS = {
    "bench_press": "Lie back on the flat bench, unrack the 20 kg bar with both hands, bench press one full repetition, and rack it.",
    "back_squat": "Get under the 20 kg bar in the squat rack, support it on your upper back, squat below parallel, stand back up, and rack it.",
    "deadlift": "Grip the 20 kg bar on the platform with both hands, deadlift it to a standing lockout, and lower it under control.",
    "curl_left": "Pick up the 2.5 kg dumbbell in the left slot with your left hand. Do one standing strict dumbbell curl, lower it, and return it to its slot.",
    "curl_right": "Pick up the 2.5 kg dumbbell in the right slot with your right hand. Do one standing strict dumbbell curl, lower it, and return it to its slot.",
}


def station(
    worker, weights, exercise, seed, seconds, dumbbell_kg, plates, output, record_all
):
    steps = seconds * CONTROL_HZ
    curl = exercise.startswith("curl_")
    setup = {"mass_kg": dumbbell_kg} if curl else {"plates_per_side": plates}
    with gym.make(TASK, exercise=exercise, max_steps=steps, **setup) as env:
        obs, info = env.reset(seed=seed)
        room = env.unwrapped
        instruction = PROMPTS[exercise].replace(
            "2.5 kg" if curl else "20 kg", f"{room.mass:g} kg"
        )
        bridge = groot.ArenaG1(info["joint_names"], weights)
        controller = groot.GrootController(
            worker,
            bridge,
            lambda: room.image("c1/head_camera", 640, 480),
            instruction,
            seed,
        )
        start = room.data.xpos[room.robot.pelvis].copy()
        initial = room.evidence()
        summary = {
            "exercise": exercise,
            "instruction": instruction,
            "seed": seed,
            "implement": room.name,
            "opening_mass_kg": room.mass,
            "setup": setup,
            "body_mass_kg": float(room.model.body_subtreemass[room.robot.pelvis]),
            "contact_mu": info["contact_mu"],
            "start_pelvis_xyz_m": start.tolist(),
            "start_implement_xyz_m": room.home.tolist(),
            "start_grip_site_to_centre_m": initial["grip_site_to_implement_centre_m"],
            "closest_grip_site_to_centre_m": initial["grip_site_to_implement_centre_m"],
            "target_contact_steps": 0,
            "correct_grip_steps": 0,
            "peak_upward_robot_support_N": 0.0,
            "peak_implement_rise_m": 0.0,
            "peak_implement_rise_while_gripped_m": 0.0,
            "max_consecutive_supported_steps": 0,
            "first_contact_s": None,
        }
        consecutive = 0
        recorded = []
        detached = False
        for step in range(1, steps + 1):
            action = np.clip(
                controller(obs), env.action_space.low, env.action_space.high
            )
            recorded.append(action.astype(np.float32, copy=True))
            obs, _, done, truncated, info = env.step(action)
            detached |= not room.load_intact()
            sample = room.evidence()
            if sample["robot_contact"] and summary["first_contact_s"] is None:
                summary["first_contact_s"] = info["sim_seconds"]
            summary["target_contact_steps"] += int(sample["robot_contact"])
            summary["correct_grip_steps"] += int(sample["gripped"])
            summary["closest_grip_site_to_centre_m"] = min(
                summary["closest_grip_site_to_centre_m"],
                sample["grip_site_to_implement_centre_m"],
            )
            summary["peak_upward_robot_support_N"] = max(
                summary["peak_upward_robot_support_N"], sample["support_N"]
            )
            summary["peak_implement_rise_m"] = max(
                summary["peak_implement_rise_m"], sample["height_change_m"]
            )
            if sample["gripped"]:
                summary["peak_implement_rise_while_gripped_m"] = max(
                    summary["peak_implement_rise_while_gripped_m"],
                    sample["height_change_m"],
                )
            supported = (
                sample["gripped"]
                and sample["support_N"] >= 0.8 * room.mass * -room.model.opt.gravity[2]
            )
            consecutive = consecutive + 1 if supported else 0
            summary["max_consecutive_supported_steps"] = max(
                consecutive, summary["max_consecutive_supported_steps"]
            )
            if done or truncated:
                break
        if summary["correct_grip_steps"] == 0:
            status = "no_qualifying_grip"
        elif summary["max_consecutive_supported_steps"] == 0:
            status = "grip_without_weight_support"
        else:
            status = "requires_rep_adjudication"
        if detached:
            status = "load_displaced"
        if record_all or status == "requires_rep_adjudication":
            # Keep the entire 50 Hz episode so a reviewer can replay the lift and return.
            end_state = hashlib.sha256(room.data.qpos.tobytes()).hexdigest()
            data = io.BytesIO()
            np.savez_compressed(data, actions=np.stack(recorded))
            content = data.getvalue()
            digest = hashlib.sha256(content).hexdigest()
            directory = output.with_name(output.stem + "-replays")
            directory.mkdir(exist_ok=True)
            trace = directory / f"{exercise}-{digest[:12]}.npz"
            trace.write_bytes(content)
            summary["replay"] = {
                "file": str(trace.relative_to(output.parent)),
                "sha256": digest,
                "end_qpos_sha256": end_state,
            }
        summary.update(
            {
                "status": status,
                "best_validated_kg": None,
                "simulation_s": info["sim_seconds"],
                "steps": step,
                "upright_at_end": info["upright"],
                "homie_walk_steps": bridge.walk_steps,
                "chunks": controller.chunks,
            }
        )
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wbc", type=Path, default=Path("runs/groot17/wbc"))
    parser.add_argument(
        "--exercises", nargs="+", choices=strength.STATIONS, default=strength.STATIONS
    )
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--dumbbell-kg", type=float, choices=strength.DUMBBELL_KG, default=2.5
    )
    parser.add_argument(
        "--plates-per-side",
        type=float,
        nargs="+",
        choices=strength.PLATE_SIZES,
        default=(),
        help="Place each listed matched pair on the bar, largest first",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--record-all",
        action="store_true",
        help="Also save the motor replay of failed trials",
    )
    parser.add_argument("--worker", nargs=argparse.REMAINDER, required=True)
    args = parser.parse_args()
    if args.seconds < 1 or not args.worker:
        parser.error("Supply a positive duration and a worker command")
    worker = subprocess.Popen(
        args.worker, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        report = {
            "worker": groot.read_reply(worker),
            "entry_point": TASK,
            "control_hz": CONTROL_HZ,
            "simulation_versions": {
                k: version(k)
                for k in ("gymnasium", "mujoco", "numpy", "pillow", "onnxruntime")
            },
            "scene_sha256": sha256(SCENE),
            "station_sha256": sha256(strength.__file__),
            "adapter_sha256": sha256(groot.__file__),
            "runner_sha256": sha256(__file__),
            "homie_sha256": groot.WBC_DIGESTS,
            "start": "standing at each station, implement at rest",
            "episodes": [],
        }
        for exercise in args.exercises:
            row = station(
                worker,
                args.wbc,
                exercise,
                args.seed,
                args.seconds,
                args.dumbbell_kg,
                sorted(args.plates_per_side, reverse=True),
                args.output,
                args.record_all,
            )
            report["episodes"].append(row)
            tmp = args.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            tmp.replace(args.output)
            print(exercise, row["status"], row["target_contact_steps"], flush=True)
    finally:
        worker.stdin.close()
        if sys.exc_info()[0] is not None:
            worker.terminate()
        status = worker.wait()
    if status:
        raise RuntimeError(f"GR00T worker exited with status {status}")


if __name__ == "__main__":
    main()
