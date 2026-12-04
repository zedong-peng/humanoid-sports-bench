"""Frozen public G1 policies used by the pickup evaluation (optional CPU dependencies)."""

import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort

VIRAL_REV = "92bf0863d4a9b6ee29849736152b7769bd45c49c"
LUCKY_REV = "0e9d1f9b61772905c9f7997b527f221dc7800fc9"
STUDENT = (
    "logs_rl/wsdpt_student_for_teacher_bfv7.t.2.a1.qben_resnet_resume_rgb_delay_"
    "test_project_name-wsdpt_student_rgb_delay_rgb_image_delay_step-3_"
    "rgb_image_delay_random-False-20251103_011035"
)
VIRAL_URL = f"NVlabs/GR00T-VisualSim2Real/{VIRAL_REV}/"
LUCKY_URL = f"luckyrobots/g1-manipulation-challenge/{LUCKY_REV}/"
RAW = "https://raw.githubusercontent.com/"
LFS = "https://media.githubusercontent.com/media/"
FILES = {
    "viral": {
        "config.yaml": (
            RAW + VIRAL_URL + STUDENT + "/config.yaml",
            "8c0bb4de24c024bc6507acaf7e9fa6d8760fd5a0872fbc338bb64abd728411df",
        ),
        "student.onnx": (
            LFS + VIRAL_URL + STUDENT + "/exported/model_step_023000.onnx",
            "ac5bc7a52db39e6d78a125e72e45468ca634924da1afc6490c525b8604a7d5c1",
        ),
        "model_walk.pt": (
            LFS + VIRAL_URL + "models/model_walk.pt",
            "2efa9d39c6ace247d6d68b43452f591cd5b22fb2f5e58dcfd3b6c5d1b30df77e",
        ),
        "model_stand.pt": (
            LFS + VIRAL_URL + "models/model_stand.pt",
            "ceb976d2745bdaa99e51ba7141e441dc7a140638ff8e2b0efaf50efd20290054",
        ),
    },
    "lucky": {
        name: (RAW + LUCKY_URL + name, digest)
        for name, digest in {
            "g1.xml": "f2fed7e512b12f9817b37e95885b14ee182788bcf1eb4491e12aef382dcc5eab",
            "model_config.json": "32f6ab3da720f5d906a556c2317d442ef0df4de54d1424400fbcc1d2374ce9bf",
            "walker.onnx": "bdcbe1a754502d1a31f3d4cdcddfc95f9fe7ab3586f3ad08f154f3a2ce502fa8",
            "walker.onnx.data": "490486facd6b5429ba57b98e7ef586749019080fa94840303884046bd51b8271",
            "right_reacher.onnx": "f7f5db4de51ee26336ad33fa05578e1ca78a65c2301a273290ccba311a62e83e",
            "right_reacher.onnx.data": "e6205079f8526f0b56d6582ba44877686f9a765133267132717da8670313872b",
        }.items()
    },
}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_assets(family, directory, fetch):
    for name, (url, expected) in FILES[family].items():
        path = directory / name
        if path.exists() and sha256(path) == expected:
            continue
        if not fetch:
            raise ValueError(
                f"Missing or incorrect {path}. Use --fetch to obtain the pinned model."
            )
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as temp:
            staged = Path(temp) / name
            subprocess.run(
                ["curl", "-fsSL", "--retry", "2", "-o", str(staged), url], check=True
            )
            if sha256(staged) != expected:
                raise ValueError(f"Downloaded file hash mismatch for {name}")
            staged.replace(path)


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class Homie:
    """Deterministic HoMI estimator and actor from the official state dictionary."""

    def __init__(self, path):
        import torch

        self.torch = torch
        weights = torch.load(path, weights_only=True, map_location="cpu")[
            "model_state_dict"
        ]
        self.encoder = self.layers(weights, "estimator.encoder", (0, 2, 4))
        self.actor = self.layers(weights, "actor", (0, 2, 4, 6))

    @staticmethod
    def layers(weights, prefix, indices):
        return [
            (weights[f"{prefix}.{i}.weight"], weights[f"{prefix}.{i}.bias"])
            for i in indices
        ]

    def mlp(self, x, layers):
        f = self.torch.nn.functional
        for weight, bias in layers[:-1]:
            x = f.elu(f.linear(x, weight, bias))
        return f.linear(x, *layers[-1])

    def __call__(self, frames):
        torch = self.torch
        x = torch.from_numpy(np.concatenate(frames).astype(np.float32)).unsqueeze(0)
        with torch.inference_mode():
            encoded = self.mlp(x, self.encoder)
            latent = torch.nn.functional.normalize(encoded[:, 3:], dim=-1)
            features = torch.cat([x[:, -86:], encoded[:, :3], latent], dim=-1)
            return self.mlp(features, self.actor)[0].numpy()


class Viral:
    """Only receives head RGB and the robot's published proprioceptive observation."""

    def __init__(self, folder, names):
        import torch
        import yaml
        from PIL import Image

        self.image = Image
        torch.set_num_threads(1)
        config = yaml.safe_load((folder / "config.yaml").read_bytes())
        robot = config["robot"]
        camera = config["simulator"]["config"]["cameras"]
        self.mean = np.array(camera["image_mean"], np.float32)
        self.std = np.array(camera["image_std"], np.float32)
        self.ids = [names.index(n) for n in robot["dof_names"][:29]]
        self.default = np.array(
            [robot["init_state"]["default_joint_angles"][names[i]] for i in self.ids],
            np.float32,
        )
        self.hand_primitives = []
        for side in ("left", "right"):
            primitive = robot["finger_primitive"]["primitive_action_map"][side]
            if primitive["mode"] != "discrete":
                raise ValueError(f"Unexpected VIRAL finger mode for {side}")
            indices = [names.index(name) for name in primitive["dof_names"]]
            self.hand_primitives.append((indices, primitive["pos_0"], primitive["pos_1"]))
        self.student = session(folder / "student.onnx")
        self.walk = Homie(folder / "model_walk.pt")
        self.stand = Homie(folder / "model_stand.pt")
        self.history = deque([np.zeros(86, np.float32) for _ in range(5)], maxlen=5)
        self.frames = deque(
            [np.zeros((108, 192, 3), np.float32) for _ in range(3)], maxlen=3
        )
        self.cmd = np.zeros(7, np.float32)
        self.body_action = np.zeros(31, np.float32)
        self.last_delta = np.zeros(11, np.float32)
        self.accum = self.last_delta.copy()
        self.walk_steps = 0

    def __call__(self, obs):
        q = obs["joint_pos"][self.ids] - self.default
        dq = obs["joint_vel"][self.ids] * 0.05
        ang, grav = obs["base_angular_vel"], obs["gravity"]
        # legged_robot_base concatenates actor observation keys in alphabetical order.
        state = np.concatenate(
            [self.body_action, self.cmd, ang, self.last_delta, q, dq, grav]
        )
        delta = self.student.run(
            ["action"], {"actor_obs": state[None], "vision_obs": self.frames[0][None]}
        )[0][0]
        current = np.concatenate(
            [self.cmd, 0.5 * ang, grav, q, dq, self.body_action[:15]]
        )
        walking = np.linalg.norm(self.cmd[:3]) > 0.5
        lower = (self.walk if walking else self.stand)([*self.history, current])
        self.walk_steps += int(walking)
        self.history.append(current)
        # During training the image buffer is updated after computing delayed observations.
        img = (
            self.image.fromarray(obs["rgb"])
            .crop((0, 15, 160, 105))
            .resize((192, 108), self.image.Resampling.BILINEAR)
        )
        self.frames.append((np.asarray(img, np.float32) / 255 - self.mean) / self.std)
        self.last_delta = delta
        self.accum = np.clip(self.accum + 0.1 * delta, -100, 100)
        self.cmd[:3] = np.clip(self.accum[:3], [-0.5, -0.5, -1], [0.5, 0.5, 1]) * [
            2,
            2,
            0.5,
        ]
        if np.linalg.norm(self.cmd[:3]) < 0.1:
            self.cmd[:3] = 0
        self.cmd[3] = 0.74
        self.body_action[:15] = lower
        self.body_action[22:29] = self.accum[3:10]
        self.body_action[30] = self.accum[10]
        np.clip(self.body_action, -100, 100, out=self.body_action)
        targets = obs["target"].copy()
        targets[self.ids] = self.default + 0.25 * self.body_action[:29]
        for i, (indices, opened, closed) in enumerate(self.hand_primitives):
            targets[indices] = closed if self.body_action[29 + i] >= 0 else opened
        return targets


class Lucky:
    """A privileged waypoint driver for the published walker and right-arm reacher."""

    def __init__(self, folder, names, env):
        cfg = json.loads((folder / "model_config.json").read_bytes())
        self.walker = session(folder / "walker.onnx")
        self.reacher = session(folder / "right_reacher.onnx")
        self.ids = [names.index(n) for n in cfg["joint_names"]]
        self.default = np.array(
            [cfg["default_joint_pos"][n] for n in cfg["joint_names"]]
        )
        self.scale = np.array([cfg["action_scales"][n] for n in cfg["joint_names"]])
        self.arm = [
            i
            for i, n in enumerate(cfg["joint_names"])
            if n.startswith("right_") and i >= 15
        ]
        self.old = np.zeros(29)
        self.arm_action = np.zeros(7)
        self.arm_target = None
        from sports_bench.gym.dex3 import DIGITS
        self.fingers = [names.index(f"right_hand_{digit}_joint") for digit in DIGITS]
        self.env = env
        self.waypoints = deque(
            [
                (0, 1.55),
                (-5.12, 1.55),
                (-5.12, env.home[1] - 0.18),
                (env.home[0] + 0.37, env.home[1] - 0.18),
            ]
        )
        self.reach_steps = self.closed_steps = 0

    @staticmethod
    def infer(net, features):
        x = np.concatenate(features).astype(np.float32)[None]
        return net.run(None, {net.get_inputs()[0].name: x})[0][0]

    def __call__(self, obs):
        env = self.env
        base = env.data.xpos[env.robot.pelvis]
        rot = env.data.xmat[env.robot.pelvis].reshape(3, 3)
        yaw = np.arctan2(rot[1, 0], rot[0, 0])
        diff = (self.waypoints[0] - base[:2]) if self.waypoints else np.zeros(2)
        if self.waypoints and np.linalg.norm(diff) < 0.10:
            self.waypoints.popleft()
        heading = np.arctan2(diff[1], diff[0]) if self.waypoints else np.pi
        error = np.arctan2(np.sin(heading - yaw), np.cos(heading - yaw))
        cmd = [
            min(0.40, np.linalg.norm(diff)) * max(0, np.cos(error)),
            0,
            np.clip(1.4 * error, -0.65, 0.65),
        ]
        q = obs["joint_pos"][self.ids] - self.default
        dq = obs["joint_vel"][self.ids]
        root = env.robot.root_dof
        vel = rot.T @ env.data.qvel[root : root + 3]
        self.old = self.infer(
            self.walker,
            [vel, obs["base_angular_vel"], obs["gravity"], q, dq, self.old, cmd],
        )
        body = self.default + self.scale * self.old
        body[15:] = self.default[15:]  # Upstream freezes both arms while walking.
        targets = obs["target"].copy()
        targets[self.fingers] = 0.
        if not self.waypoints:
            self.reach_steps += 1
            palm = env.data.site("c1/right_palm")
            goal = env.data.xpos[env.body].copy()
            grip = env.data.site("c1/right_grip").xpos
            close = self.closed_steps > 0 or np.linalg.norm(grip - goal) < 0.025
            if close:
                self.closed_steps += 1
                goal = env.home + [0, 0, 0.14 if self.closed_steps <= 100 else 0]
                from sports_bench.gym.dex3 import CLOSE
                targets[self.fingers] = -CLOSE if env.phase != "release" else 0.
            goal -= grip - palm.xpos
            orient = rot.T @ palm.xmat.reshape(3, 3)
            rpy = [
                np.arctan2(orient[2, 1], orient[2, 2]),
                np.arcsin(np.clip(-orient[2, 0], -1, 1)),
                np.arctan2(orient[1, 0], orient[0, 0]),
            ]
            self.arm_action = self.infer(
                self.reacher,
                [
                    rot.T @ (goal - base),
                    np.zeros(3),
                    rot.T @ (palm.xpos - base),
                    rpy,
                    q[self.arm],
                    dq[self.arm],
                    self.arm_action,
                    obs["gravity"],
                ],
            )
            arm = self.default[self.arm] + self.scale[self.arm] * self.arm_action
            if self.arm_target is not None:
                arm = self.arm_target + np.clip(arm - self.arm_target, -0.012, 0.012)
            self.arm_target = arm
            body[self.arm] = arm
        targets[self.ids] = body
        return targets


def match_lucky_gains(folder, controller, room):
    """Match nominal joint torque at each 50 Hz observation using position targets."""
    actuators = ET.parse(folder / "g1.xml").getroot().find("actuator")
    ids = controller.ids
    joints = [room.robot.joint_names[i] for i in ids]
    motors = [actuators.find(f"position[@name='{name}']") for name in joints]
    kp = np.array([float(m.get("kp")) for m in motors])
    kd = np.array([float(m.get("kv")) for m in motors])
    bench = room.robot.motors[ids]
    native_kp = room.model.actuator_gainprm[bench, 0]
    native_kd = -room.model.actuator_biasprm[bench, 2]

    def position_targets(obs):
        target = controller(obs)
        q = obs["joint_pos"][ids]
        v = obs["joint_vel"][ids]
        target[ids] = q + (kp * (target[ids] - q) + (native_kd - kd) * v) / native_kp
        return target

    return position_targets
