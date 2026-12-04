"""Score NVIDIA G1 Factory N1.7 and Arena HOMIE in the registered pickup task."""

import argparse
import base64
import hashlib
import io
import json
import subprocess
import sys
from collections import deque
from importlib.metadata import version
from pathlib import Path

import gymnasium as gym
import numpy as np
from PIL import Image

from sports_bench.gym import pickup
from sports_bench.gym.build import SCENE
from sports_bench.gym.env import CONTROL_HZ
from tools import evaluate_pickup
from tools.pickup_policies import session, sha256

ARENA_REV = "c5826c87aa181442328c2c74c49f9e551b5c3d8c"
FACTORY_REV = "81cf7909b13fe1a961aae9a4e457a5e786e4df8c"
WBC_DIGESTS = {
    "walk": "7c82255b6905ffcc4468fa7f8ddcf7b70db168cf1042107ccab887cb6a8e5407",
    "stand": "f645da599d4ca3d29ed273c8f4712620bb680d34977469ca3aeabe5bb9631c18",
}
SIDES = ("left", "right")
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARM = (
    "shoulder_pitch",
    "shoulder_roll",
    "shoulder_yaw",
    "elbow",
    "wrist_roll",
    "wrist_pitch",
    "wrist_yaw",
)
WAIST = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
# Arena's hand-close primitive in checkpoint order (index, middle, thumb).
CLOSED = np.array([-0.6, -1.2, -0.6, -1.2, 0.0, 0.7, 0.7], np.float32)
WIDTHS = {
    "left_arm": 7,
    "right_arm": 7,
    "left_hand": 7,
    "right_hand": 7,
    "waist": 3,
    "base_height_command": 1,
    "navigate_command": 3,
}
INSTRUCTION = (
    "Walk from the gym entrance to the dumbbell rack. Pick up the 2.5 kg "
    "dumbbell from the {side} slot of the 2.5 kg pair, lift it at least "
    "10 cm, hold it for one second, and put it back in the same slot."
)


def named(side, joints):
    return [f"{side}_{j}_joint" for j in joints]


class ArenaG1:
    def __init__(self, names, weights):
        def indices(group):
            return [names.index(n) for n in group]

        self.arms = {s: indices(named(s, ARM)) for s in SIDES}
        hand_order = ("index_0","index_1","middle_0","middle_1","thumb_0","thumb_1","thumb_2")
        self.fingers = {s: indices([f"{s}_hand_{j}_joint" for j in hand_order]) for s in SIDES}
        self.waist = indices(WAIST)
        lower = [n for s in SIDES for n in named(s, LEG)] + list(WAIST)
        self.lower = indices(lower)
        self.body = self.lower + self.arms["left"] + self.arms["right"]
        self.defaults = np.zeros(29, np.float32)
        self.defaults[:12] = [-0.1, 0, 0, 0.3, -0.2, 0] * 2
        self.previous = np.zeros(15, np.float32)
        self.history = deque([np.zeros(86, np.float32) for _ in range(5)], maxlen=6)
        self.models = {}
        for name, expected in WBC_DIGESTS.items():
            path = weights / (name + ".onnx")
            if sha256(path) != expected:
                raise ValueError(f"Unexpected Arena HOMIE weights for {name}")
            self.models[name] = session(path)
        self.walk_steps = 0

    def state(self, obs):
        positions = obs["joint_pos"]
        state = {"waist": positions[self.waist].tolist()}
        for side, primitive in (("left", CLOSED), ("right", -CLOSED)):
            state[side + "_hand"] = positions[self.fingers[side]].tolist()
            state[side + "_arm"] = positions[self.arms[side]].tolist()
        return state

    def motors(self, obs, row):
        nav = row["navigate_command"]
        frame = np.concatenate(
            (
                nav * [2, 2, 0.5],
                row["base_height_command"],
                np.zeros(3),
                obs["base_angular_vel"] * 0.5,
                obs["gravity"],
                obs["joint_pos"][self.body] - self.defaults,
                obs["joint_vel"][self.body] * 0.05,
                self.previous,
            )
        ).astype(np.float32)
        self.history.append(frame)
        walking = np.linalg.norm(nav) >= 0.05
        model = self.models["walk" if walking else "stand"]
        self.walk_steps += int(walking)
        self.previous = model.run(
            None, {model.get_inputs()[0].name: np.concatenate(self.history)[None]}
        )[0][0]
        targets = obs["target"].copy()
        # Arena's HOMIE action owns all 12 leg and three waist targets.
        targets[self.lower] = self.defaults[:15] + 0.25 * self.previous
        for side, primitive in (("left", CLOSED), ("right", -CLOSED)):
            targets[self.arms[side]] = row[side + "_arm"]
            targets[self.fingers[side]] = row[side + "_hand"]
        return targets


def read_reply(worker):
    line = worker.stdout.readline()
    if not line:
        raise RuntimeError(
            f"GR00T worker closed the pipe (exit {worker.poll()}); see worker stderr"
        )
    return json.loads(line)


class GrootController:
    def __init__(self, worker, bridge, camera, instruction, seed):
        self.worker, self.bridge, self.camera = worker, bridge, camera
        self.instruction, self.seed = instruction, seed
        self.buffer = deque()
        self.chunks = []

    def __call__(self, obs):
        if not self.buffer:
            image = self.camera()
            png = io.BytesIO()
            Image.fromarray(image).save(png, format="PNG", compress_level=2)
            packet = {
                "png": base64.b64encode(png.getvalue()).decode("ascii"),
                "instruction": self.instruction,
                "state": self.bridge.state(obs),
            }
            if not self.chunks:
                packet["seed"] = self.seed
            self.worker.stdin.write(json.dumps(packet, allow_nan=False) + "\n")
            self.worker.stdin.flush()
            reply = read_reply(self.worker)
            action = {k: np.asarray(v, np.float32) for k, v in reply["action"].items()}
            if set(action) != set(WIDTHS) or any(
                v.shape != (40, WIDTHS[k]) or not np.isfinite(v).all()
                for k, v in action.items()
            ):
                raise ValueError("Invalid GR00T action chunk")
            self.chunks.append(
                {
                    "step": len(self.chunks) * 40,
                    "image_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
                    "action_sha256": hashlib.sha256(
                        b"".join(action[k].tobytes() for k in WIDTHS)
                    ).hexdigest(),
                    "first_navigation_m_s_m_s_rad_s": action["navigate_command"][
                        0
                    ].tolist(),
                    "first_height_m": float(action["base_height_command"][0, 0]),
                    "inference_wall_s": reply["inference_wall_s"],
                }
            )
            if len(self.chunks) == 1 or len(self.chunks) % 25 == 0:
                print(
                    f"Chunk {len(self.chunks)} at {(len(self.chunks) - 1) * 40 / CONTROL_HZ:g} s "
                    f"(inference {reply['inference_wall_s']:.2f} s)",
                    file=sys.stderr,
                    flush=True,
                )
            self.buffer.extend({k: v[i] for k, v in action.items()} for i in range(40))
        return self.bridge.motors(obs, self.buffer.popleft())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wbc", type=Path, default=Path("runs/groot17/wbc"))
    parser.add_argument("--sides", nargs="+", choices=SIDES, default=SIDES)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", nargs=argparse.REMAINDER, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    worker = subprocess.Popen(
        args.worker, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        report = {
            "worker": read_reply(worker),
            "factory_revision": FACTORY_REV,
            "arena_revision": ARENA_REV,
            "homie_sha256": WBC_DIGESTS,
            "entry_point": evaluate_pickup.TASK,
            "control_hz": CONTROL_HZ,
            "scene_sha256": sha256(SCENE),
            "referee_sha256": sha256(pickup.__file__),
            "scoring_loop_sha256": sha256(evaluate_pickup.__file__),
            "adapter_sha256": sha256(__file__),
            "simulation_versions": {
                k: version(k)
                for k in ("gymnasium", "mujoco", "numpy", "pillow", "onnxruntime")
            },
            "episodes": [],
        }
        for side in args.sides:
            with gym.make(evaluate_pickup.TASK, mass_kg=2.5, side=side) as env:
                obs, info = env.reset(seed=args.seed)
                bridge = ArenaG1(info["joint_names"], args.wbc)
                controller = GrootController(
                    worker,
                    bridge,
                    lambda: env.unwrapped.image("c1/head_camera", 640, 480),
                    INSTRUCTION.format(side=side),
                    args.seed,
                )
                result = evaluate_pickup.score_episode(
                    env, obs, args.seed, controller, sample_every=40,
                    record_at=args.output.with_name(f"{args.output.stem}-{side}"),
                )
                result.update(
                    {
                        "setup": {"mass_kg": 2.5, "side": side},
                        "end_effector": info["end_effector"],
                        "instruction": controller.instruction,
                        "chunks": controller.chunks,
                        "homie_walk_steps": bridge.walk_steps,
                        "homie_stand_steps": result["control_steps"]
                        - bridge.walk_steps,
                    }
                )
                report["episodes"].append(result)
                temporary = args.output.with_suffix(".tmp")
                temporary.write_text(
                    json.dumps(report, indent=2, allow_nan=False) + "\n"
                )
                temporary.replace(args.output)
                print(
                    f"{side}: {result['outcome']} at {result['simulation_s']:.2f}s with {len(controller.chunks)} chunks",
                    flush=True,
                )
    finally:
        worker.stdin.close()
        if sys.exc_info()[0] is not None:
            worker.terminate()
        status = worker.wait()
    if status:
        raise RuntimeError(f"GR00T worker exited with status {status}")


if __name__ == "__main__":
    main()
