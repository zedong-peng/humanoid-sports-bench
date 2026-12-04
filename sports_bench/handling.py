"""Measure paddle ownership and controlled returns independently of either controller."""

import mujoco
import numpy as np

from .referees.rackets import RacketPickups


PADDLES = ("paddle", "paddle_opponent")


class Grip:
    def __init__(self, model, prefix):
        self.model = model
        self.jaw_geoms = [model.geom(prefix + "racket_jaw_" + side).id for side in ("left", "right")]
        self.handles = {name: model.geom(name + "_1").id for name in PADDLES}
        self.held = None
        self.loads = np.zeros(2)
        self.force = np.empty(6)

    def grip_contacts(self, data, name):
        handle = self.handles[name]
        self.loads.fill(0)
        for index in np.flatnonzero((data.contact.geom == handle).any(axis=1)):
            contact = data.contact[index]
            if contact.efc_address < 0:
                continue
            a, b = contact.geom
            other = b if a == handle else a
            if other in self.jaw_geoms:
                mujoco.mj_contactForce(self.model, data, index, self.force)
                self.loads[self.jaw_geoms.index(other)] += self.force[0]
        return bool(np.all(self.loads > .7))


class MotorBody:
    def __init__(self, model, handle):
        self.handle = handle
        self.prefix = f"c{handle}/"
        self.pelvis = model.body(self.prefix + "pelvis").id
        self.torso = model.body(self.prefix + "torso_link").id
        self.pads = [model.geom(self.prefix + side + "_hand_collision").id for side in ("left", "right")]
        self.motors = np.array([i for i in range(model.nu) if model.actuator(i).name.startswith(self.prefix)])
        self.joint_names = tuple(model.actuator(i).name.removeprefix(self.prefix) for i in self.motors)
        self.jaw_indices = tuple(i for i, name in enumerate(self.joint_names) if "_jaw_" in name)
        self.finger_indices = tuple(i for i, n in enumerate(self.joint_names) if "_hand_" in n)
        self.joints = model.actuator_trnid[self.motors, 0]
        self.qpos = model.jnt_qposadr[self.joints]
        self.dofs = model.jnt_dofadr[self.joints]
        self.root_dof = int(model.joint(self.prefix + "floating_base_joint").dofadr[0])

    def upright(self, data):
        return bool(data.xmat[self.pelvis, 8] > .57 and data.xpos[self.pelvis, 2] > .50)


class Robot(MotorBody):
    def __init__(self, model, handle):
        super().__init__(model, handle)
        self.pickup = Grip(model, self.prefix)


class Equipment:
    def __init__(self, model, robots):
        self.model, self.robots = model, robots
        self.lifts = RacketPickups(PADDLES)
        self.lifts.bind(model, robots.values())
        self.floor = model.geom("floor").id
        self.picked = [False, False]
        self.home = [False, False]
        self.had_support_at_home = [False, False]
        self.home_since = [None, None]
        self.grasping = [False, False]
        self.last_grip = [-1., -1.]
        self.released_on_floor = [False, False]
        self.force = np.empty(6)
        self.paddle_ids = [(model.body(name).id, model.geom(name).id, model.geom(name + "_1").id) for name in PADDLES]

    def observe(self, data):
        self.lifts.observe(self.model, data)
        for i, name in enumerate(PADDLES):
            body_id, blade, handle = self.paddle_ids[i]
            robot, owner = self.robots[i + 1], i + 1
            grip = robot.pickup.grip_contacts(data, name)
            if grip:
                self.last_grip[i] = data.time
            if self.lifts.pickups.get((owner, name), 0) and self.lifts.held.get(name) == owner and grip:
                self.picked[i] = True
            if not self.picked[i]:
                continue
            robot.pickup.held = name if data.time - self.last_grip[i] < .08 else None
            at_home = np.linalg.norm(data.xpos[body_id, :2] - self.model.body_pos[body_id, :2]) <= .35
            floor_load = 0.
            for index in np.flatnonzero((data.contact.geom == self.floor).any(axis=1)):
                contact = data.contact[index]
                if contact.efc_address < 0 or not (blade in contact.geom or handle in contact.geom):
                    continue
                mujoco.mj_contactForce(self.model, data, index, self.force)
                floor_load += abs(contact.frame[2::3] @ self.force[:3])
            supported = at_home and floor_load >= .5 * self.model.body_mass[body_id] * abs(self.model.opt.gravity[2])
            if grip:
                self.had_support_at_home[i] = bool(supported)
                self.released_on_floor[i] = False
            elif self.grasping[i]:
                self.released_on_floor[i] = bool(supported and self.had_support_at_home[i])
            self.grasping[i] = grip
            joint = self.model.body_jntadr[body_id]
            dof = self.model.jnt_dofadr[joint]
            resting = (self.released_on_floor[i] and supported and np.linalg.norm(data.qvel[dof:dof+3]) < .07
                       and np.linalg.norm(data.qvel[dof+3:dof+6]) < .35)
            if not resting:
                self.home_since[i] = None
            elif self.home_since[i] is None:
                self.home_since[i] = data.time
            self.home[i] = bool(self.home_since[i] is not None and data.time - self.home_since[i] >= 1.)
