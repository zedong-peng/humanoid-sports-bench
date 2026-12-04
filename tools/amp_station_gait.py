"""CPU replay of the released G1 walking, running and recovery policy at a witness station."""
from collections import deque
import math
from pathlib import Path

import numpy as np

from tools.evaluate_groot import ARM, LEG, WAIST, named
from tools.pickup_policies import session, sha256

RELEASE = "4b9afa27ad4eeab8e95584c67c91275b9831fc4d"
CHECKSUM = "36cfc5d2a4ad8e07621a02f925d47f6a7cca4aa4e8da36d8116d07217b55f0d6"


class AmpStationGait:
    def __init__(self, arena, weights):
        path = Path(weights) / "policy.onnx"
        if sha256(path) != CHECKSUM:
            raise ValueError("The MJAmp checkpoint differs from the published release")
        self.actor = session(path)
        names = named("left",LEG)+named("right",LEG)+list(WAIST)+named("left",ARM)+named("right",ARM)
        ids = np.array([arena.robot.joint_names.index(name) for name in names])
        self.qpos = arena.robot.qpos[ids]
        self.dofs = arena.robot.dofs[ids]
        self.motors = arena.robot.motors[ids]
        self.low, self.high = arena.action_space.low[ids], arena.action_space.high[ids]
        self.native_gain = arena.model.actuator_gainprm[self.motors,0]
        self.native_damping = -arena.model.actuator_biasprm[self.motors,2]

        self.neutral = np.r_[[-.312,0.,0.,.669,-.363,0.]*2,[0.]*3,
                             [.2,.2,0.,.6,0.,0.,0.],[.2,-.2,0.,.6,0.,0.,0.]]
        # Constants and SDK ordering from the authors' State_MJAmp.h and mathTypes.h.
        a,b,c,w = .025101925,.010177520,.003609725,.0021812
        armature = np.r_[[a,a,b,a,2*c,2*c]*2,[b,2*c,2*c],[c]*5+[w]*2,[c]*5+[w]*2]
        effort = np.r_[[139.,139.,88.,139.,50.,50.]*2,[88.,50.,50.],
                       [25.]*5+[10.]*2,[25.]*5+[10.]*2]
        natural_frequency = 20.*math.pi
        self.kp = armature*natural_frequency**2
        self.kd = 4.*armature*natural_frequency
        self.action_scale = .25*effort/self.kp
        self.last = np.zeros(len(ids),np.float32)
        self.target = self.neutral.copy()
        self.history = deque(maxlen=4)

    def command(self, arena, velocity):
        data,robot = arena.data,arena.robot
        state = np.r_[data.qvel[robot.root_dof+3:robot.root_dof+6],-data.xmat[robot.pelvis].reshape(3,3)[2],
                      velocity,data.qpos[self.qpos]-self.neutral,data.qvel[self.dofs],self.last]
        if not self.history:
            self.history.extend([state]*3)
        self.history.append(state)
        history = np.clip(np.concatenate(self.history),-100.,100.).astype(np.float32)[None]
        self.last = np.clip(self.actor.run(["actions"],{"obs":history})[0][0],-100.,100.)
        self.target = self.neutral + self.action_scale*self.last

    def apply(self,data):
        joint = data.qpos[self.qpos]
        torque = self.kp*(self.target-joint) + (self.native_damping-self.kd)*data.qvel[self.dofs]
        data.ctrl[self.motors] = np.clip(joint+torque/self.native_gain,self.low,self.high)
