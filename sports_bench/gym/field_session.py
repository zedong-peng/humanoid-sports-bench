"""Continuous native G1 field sessions with a factory-only policy observation."""
import hashlib
import xml.etree.ElementTree as ET

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from ..handling import MotorBody
from .build import DATA, SCENE
from .factory_sensors import FactorySensors, observation_space


class FieldSession(gym.Env):
    metadata = {"render_modes":[]}

    def __init__(self, xml, channels, max_seconds, instruction, entrance):
        super().__init__()
        if not np.isfinite(max_seconds) or max_seconds<=0:
            raise ValueError("Choose a positive simulation time limit")
        self.max_seconds,self.instruction,self.entrance = float(max_seconds),instruction,entrance
        self.channels = tuple(channels)
        self.scene_sha256 = hashlib.sha256(xml.encode()).hexdigest()
        spec = mujoco.MjSpec.from_string(xml)
        spec.modelfiledir = str(DATA)+"/"
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.robot = MotorBody(self.model,1)
        self.factory = FactorySensors(self.model,self.robot,self.channels)
        limits = self.model.jnt_range[self.robot.joints].astype(np.float32)
        self.action_space = spaces.Box(limits[:,0],limits[:,1],dtype=np.float32)
        self.observation_space = observation_space(self.channels,len(self.robot.motors),instruction)
        key = ET.parse(SCENE).find(".//key[@name='entrance']")
        self.start_pose = np.fromstring(key.get("qpos"),sep=" ")[-(7+len(self.robot.joints)):]
        self.start_targets = np.fromstring(key.get("ctrl"),sep=" ")
        self.finished = None

    def reset(self, *, seed=None, options=None):
        if options:
            raise ValueError("A ranked physical session starts at the common entrance")
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model,self.data)
        adr = self.model.joint("c1/floating_base_joint").qposadr[0]
        self.data.qpos[adr:adr+len(self.start_pose)] = self.start_pose
        self.data.qpos[adr:adr+2] = self.entrance
        self.data.ctrl[self.robot.motors] = self.start_targets
        mujoco.mj_forward(self.model,self.data)
        self.factory.reset(self.data)
        self.returned,self.finished,self.reason = False,False,None
        self._begin_session()
        return self.factory.read(self.instruction),{}

    def step(self, action):
        if self.finished is None or self.finished:
            raise gym.error.ResetNeeded("Reset this field session before stepping")
        target = np.asarray(action,np.float32)
        if not self.action_space.contains(target) or not np.all(np.isfinite(target)):
            raise ValueError("Expected finite in-range G1 motor targets")
        self.data.ctrl[self.robot.motors] = target
        for _ in range(10):
            mujoco.mj_step(self.model,self.data,nstep=2)
            self.factory.tick(self.data)
            self._referee()
            if self.finished:
                break
        truncated = self.data.time+1e-8>=self.max_seconds and not self.returned
        if truncated:
            self.finished,self.reason = True,"session_time_limit"
        return self.factory.read(self.instruction),0.,self.returned,bool(truncated),{}

    def close(self):
        self.factory.close()
