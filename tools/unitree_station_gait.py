"""Unitree's frozen 29-DOF velocity controller for full-state, unranked station witnesses."""
from collections import deque
from pathlib import Path

import numpy as np
import yaml

from tools.evaluate_groot import ARM, LEG, WAIST, named
from tools.pickup_policies import session, sha256

RELEASE = "4960b84732b0c2ec593dccbfe963fda1bcd7b1e3"
DIGESTS = {"policy.onnx": "610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f",
           "deploy.yaml": "64b04c0596a7010f39f8ac6e9ec46dc750141063cdcf2d42c83ecc444e57bc63"}


class UnitreeStationGait:
    def __init__(self, arena, weights):
        for name, checksum in DIGESTS.items():
            if sha256(Path(weights)/name) != checksum:
                raise ValueError(f"Unitree velocity release digest mismatch for {name}")
        cfg = yaml.safe_load((Path(weights)/"deploy.yaml").read_text())
        sdk = named("left",LEG)+named("right",LEG)+list(WAIST)+named("left",ARM)+named("right",ARM)
        order = cfg["joint_ids_map"]
        robot = arena.robot
        self.ids = np.array([robot.joint_names.index(sdk[k]) for k in order])
        self.qpos = robot.qpos[self.ids]
        self.dofs = robot.dofs[self.ids]
        self.motors = robot.motors[self.ids]
        self.bias = -arena.model.actuator_biasprm[self.motors,2]
        self.gain = arena.model.actuator_gainprm[self.motors,0]
        self.low, self.high = arena.action_space.low[self.ids], arena.action_space.high[self.ids]
        self.kp, self.kd = (np.asarray(cfg[key])[order] for key in ("stiffness","damping"))
        self.neutral = np.asarray(cfg["default_joint_pos"],np.float32)
        self.last = np.zeros(len(self.ids),np.float32)
        self.target = self.neutral.copy()
        self.history = None
        self.actor = session(Path(weights)/"policy.onnx")

    def command(self, arena, velocity):
        d,r = arena.data,arena.robot
        rotation = d.xmat[r.pelvis].reshape(3,3)
        terms = (.2*d.qvel[r.root_dof+3:r.root_dof+6], -rotation[2], velocity,
                 d.qpos[self.qpos]-self.neutral, .05*d.qvel[self.dofs], self.last)
        if self.history is None:
            self.history = [deque((np.array(x) for _ in range(5)),maxlen=5) for x in terms]
        for history, term in zip(self.history,terms):
            history.append(np.array(term))
        inputs = np.concatenate([np.concatenate(history) for history in self.history]).astype(np.float32)[None]
        self.last = self.actor.run(None,{"obs":inputs})[0][0]
        self.target = self.neutral+.25*self.last

    def apply(self, data):
        # Invert the native position servo to request the vendor PD torque. Joint targets
        # are clipped to the same limits and motor effort is clipped by MuJoCo itself.
        q = data.qpos[self.qpos]
        delta = self.kp*(self.target-q)+(self.bias-self.kd)*data.qvel[self.dofs]
        data.ctrl[self.motors] = np.clip(q+delta/self.gain,self.low,self.high)
