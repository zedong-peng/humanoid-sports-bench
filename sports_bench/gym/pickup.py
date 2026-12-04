"""Score a complete dumbbell pickup, one-second hold, and controlled return in the gym."""

import gymnasium as gym
import mujoco
import numpy as np

from .env import CONTROL_HZ, EmbodiedGym
from .weights import DUMBBELL_KG, dumbbell_name


class PickupReturn(EmbodiedGym):
    def __init__(self, *, mass_kg=2.5, side="left", **kwargs):
        if mass_kg not in DUMBBELL_KG or side not in ("left", "right"):
            raise ValueError(
                "Choose a dumbbell mass and slot side from the installed rack"
            )
        super().__init__(**kwargs)
        self.name = dumbbell_name(mass_kg, side)
        m = self.model
        self.body = m.body(self.name).id
        # The referee needs the rack reaction even after the returned dumbbell stops moving.
        m.tree_sleep_policy[m.body_treeid[self.body]] = (
            mujoco.mjtSleepPolicy.mjSLEEP_NEVER
        )
        self.geoms = set(np.flatnonzero(m.geom_bodyid == self.body))
        self.grip = m.geom(self.name + "_grip").id
        self.weight = mass_kg * -m.opt.gravity[2]
        row = DUMBBELL_KG.index(mass_kg) // 5
        self.rails = {
            m.geom(f"rack_rail_{row}_{direction}").id for direction in ("front", "rear")
        }
        self.hand_geoms = [hand.all for hand in self.hands]
        self.jaws = set.union(*self.hand_geoms)
        self.wrench = np.empty(6)
        self.started = False

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.home = self.data.xpos[self.body].copy()
        self.phase = "approach"
        self.outcome = "running"
        self.hold_steps = 0
        self.rest_steps = 0
        self.started = True
        return obs, {**info, **self.status()}

    def status(self):
        return {
            "target_dumbbell": self.name,
            "phase": self.phase,
            "outcome": self.outcome,
            "held_s": self.hold_steps / CONTROL_HZ,
            "settled_s": self.rest_steps / CONTROL_HZ,
        }

    def _contacts(self):
        m, d = self.model, self.data
        contact_jaws = set()
        gripping = set()
        rail_z = jaw_z = 0.0
        for i, c in enumerate(d.contact):
            a, b = c.geom
            if a in self.geoms and b not in self.geoms:
                own, other, sign = a, b, -1
            elif b in self.geoms and a not in self.geoms:
                own, other, sign = b, a, 1
            else:
                continue
            if other not in self.rails and other not in self.jaws:
                continue
            if c.efc_address < 0:
                continue
            mujoco.mj_contactForce(m, d, i, self.wrench)
            vertical = sign * (self.wrench[:3] @ c.frame.reshape(3, 3)[:, 2])
            if other in self.rails:
                rail_z += vertical
            else:
                contact_jaws.add(other)
                jaw_z += vertical
                if own == self.grip and self.wrench[0] > 0.5:
                    gripping.add(other)
        closed = any(hand.holds(gripping) for hand in self.hands)
        return closed, bool(contact_jaws), jaw_z, rail_z

    def _score(self, upright, delta, grasp, jaw_contact, jaw_z, rail_z, speed, spin):
        """Consume one 50 Hz physics observation. A mid-air release ends the attempt immediately."""
        inside = np.linalg.norm(delta[:2]) <= 0.025 and abs(delta[2]) <= 0.015
        on_rack = inside and rail_z >= 0.90 * self.weight
        if not upright:
            self.outcome = "fall"
        elif self.phase == "approach":
            if (
                grasp
                and delta[2] >= 0.10
                and jaw_z >= 0.85 * self.weight
                and rail_z < 0.05 * self.weight
            ):
                self.phase = "hold"
                self.hold_steps = 1
            elif delta[2] < -0.08:
                self.outcome = "dropped"
        elif self.phase == "hold":
            if not grasp and not on_rack:
                self.outcome = "dropped"
            elif (
                not grasp
                or delta[2] < 0.10
                or jaw_z < 0.85 * self.weight
                or rail_z >= 0.05 * self.weight
            ):
                self.hold_steps = 0
                if on_rack:
                    self.phase = "approach"
            else:
                self.hold_steps += 1
                if self.hold_steps >= CONTROL_HZ:
                    self.phase = "return"
        elif self.phase == "return":
            if on_rack and grasp and jaw_z <= 0.15 * self.weight:
                self.phase = "release"
            elif not grasp:
                self.outcome = "released_early"
        elif self.phase == "release":
            if not on_rack:
                if grasp:
                    self.phase = "return"
                else:
                    self.outcome = "dropped"
                self.rest_steps = 0
            elif not jaw_contact and speed < 0.02 and spin < 0.15:
                self.rest_steps += 1
                if self.rest_steps >= CONTROL_HZ // 2:
                    self.outcome = "success"
            else:
                self.rest_steps = 0

    def step(self, action):
        if not self.started or self.outcome != "running":
            raise gym.error.ResetNeeded(
                "Reset the pickup task before starting an attempt"
            )
        obs, _, _, truncated, info = super().step(action)
        d = self.data
        joint = d.joint(self.name)
        self._score(
            info["upright"],
            d.xpos[self.body] - self.home,
            *self._contacts(),
            np.linalg.norm(joint.qvel[:3]),
            np.linalg.norm(joint.qvel[3:]),
        )
        terminal = self.outcome != "running"
        if truncated and not terminal:
            self.outcome = "timeout"
        return (
            obs,
            float(self.outcome == "success"),
            terminal,
            truncated and not terminal,
            {**info, **self.status()},
        )
