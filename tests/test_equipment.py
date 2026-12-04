"""Drive only the fixture fingers. The freely integrated paddles determine the result."""

from types import SimpleNamespace
import unittest

import mujoco
import numpy as np

from sports_bench.handling import Equipment, Grip, PADDLES


class EquipmentFixture(unittest.TestCase):
    def test_controlled_set_down_and_slip_at_same_home_position(self):
        spec = mujoco.MjSpec()
        spec.option.timestep = .001
        spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, .1],
                                contype=1, conaffinity=2)
        for robot, (name, x) in enumerate(zip(PADDLES, (-.4, .4)), 1):
            paddle = spec.worldbody.add_body(name=name, pos=[x, 0, .012])
            paddle.add_freejoint()
            for geom, y, size, mass in ((name, 0., [.07, .07, .012], .14),
                                         (name+"_1", .12, [.02, .05, .012], .03)):
                paddle.add_geom(name=geom, type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0., y, 0.], size=size,
                                mass=mass, contype=2, conaffinity=5)
            for side, sign in (("left", 1), ("right", -1)):
                finger = spec.worldbody.add_body(name=f"c{robot}/{side}", pos=[x + sign*.04, .12, .012])
                for dim, axis in (("close", [-sign, 0, 0]), ("lift", [0, 0, 1])):
                    joint = finger.add_joint(name=f"c{robot}/{side}_{dim}", type=mujoco.mjtJoint.mjJNT_SLIDE,
                                             axis=axis, damping=.2, armature=.05)
                    actuator = spec.add_actuator(name=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                                                 target=joint.name)
                    actuator.set_to_position(kp=5000, kv=35)
                finger.add_geom(name=f"c{robot}/racket_jaw_{side}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                size=[.006, .033, .009], contype=4, conaffinity=2,
                                mass=.1, friction=[1.2, .01, .001], solref=[.005, 1])
        model = spec.compile()
        data = mujoco.MjData(model)
        robots = {i: SimpleNamespace(handle=i, pads=[], pickup=Grip(model, f"c{i}/")) for i in (1, 2)}
        gear = Equipment(model, robots)
        for tick in range(5800):
            t = tick * model.opt.timestep
            close = np.clip((t-.25)/.5, 0., 1.)
            up = np.clip((t-1.)/.90, 0., 1.)
            down = np.clip((t-2.6)/.90, 0., 1.)
            for i in range(2):
                # On the right the fingers open at the top. On the left they open after the load passes to the floor.
                release = np.clip((t-(3.85 if i == 0 else 2.2))/.30, 0., 1.)
                for finger in range(2):
                    actuator = 4*i + 2*finger
                    data.ctrl[actuator] = .018*(close-release)
                    data.ctrl[actuator+1] = .26*(up-down) - (.002*down if i == 0 else 0.)
            mujoco.mj_step(model, data)
            if tick % 20 == 19:
                gear.observe(data)
        self.assertEqual(gear.picked, [True, True])
        self.assertEqual(gear.home, [True, False])
