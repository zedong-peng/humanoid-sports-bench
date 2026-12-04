"""Station starts and physical observations for free-weight strength attempts."""

import mujoco
import numpy as np

from .env import EmbodiedGym
from .weights import (
    COLLAR_CLOSED,
    COLLAR_WIDTH,
    DUMBBELL_KG,
    PLATE_SIZES,
    dumbbell_name,
    kg_id,
)

STATIONS = ("bench_press", "back_squat", "deadlift", "curl_left", "curl_right")
BARS = {
    "bench_press": "bench_bar",
    "back_squat": "squat_bar",
    "deadlift": "deadlift_bar",
}
# Horizontal offset from the implement, yaw, step-up from the floor (metres/radians).
START = {
    "bench_press": (0.36, -0.3, np.pi, 0.0),
    "back_squat": (-0.48, 0.0, 0.0, 0.0),
    "deadlift": (0.0, -0.32, np.pi / 2, 0.066),
    "curl_left": (0.90, 0.20, np.pi, 0.0),
    "curl_right": (0.90, -0.20, np.pi, 0.0),
}


class StrengthStation(EmbodiedGym):
    """Separate local station protocol. Positive repetitions require form adjudication."""

    def __init__(self, *, exercise, mass_kg=None, plates_per_side=(), **kwargs):
        if exercise not in STATIONS:
            raise ValueError(f"Unknown strength exercise {exercise!r}")
        self.exercise = exercise
        self.hand = (
            exercise.removeprefix("curl_") if exercise.startswith("curl_") else None
        )
        self.plates = tuple(plates_per_side)
        if len(set(self.plates)) != len(self.plates) or any(
            kg not in PLATE_SIZES for kg in self.plates
        ):
            raise ValueError("Choose distinct plate pairs present on the two trees")
        if self.hand:
            if self.plates:
                raise ValueError("Select a single dumbbell by mass_kg")
            mass_kg = 2.5 if mass_kg is None else mass_kg
            if mass_kg not in DUMBBELL_KG:
                raise ValueError("Select a dumbbell present on the rack")
            name = dumbbell_name(mass_kg, self.hand)
        else:
            if mass_kg is not None and (mass_kg != 20 or self.plates):
                raise ValueError("Choose barbell loading with plates_per_side")
            name = BARS[exercise]
        super().__init__(**kwargs)
        m = self.model
        self.body = m.body(name).id
        self.name = name
        self.offsets = {}
        if self.plates:
            for sign, side in ((-1, "left"), (1, "right")):
                edge = 0.655
                for kg in self.plates:
                    thickness = PLATE_SIZES[kg][1]
                    self.offsets[f"plate_{kg_id(kg)}kg_{side}"] = sign * (
                        edge + thickness / 2
                    )
                    edge += thickness
                self.offsets["collar_" + side] = sign * (edge + COLLAR_WIDTH / 2)
        self.mass = float(
            m.body_mass[self.body]
            + sum(m.body_subtreemass[m.body(piece).id] for piece in self.offsets)
        )
        self.handle = m.geom(name + ("_grip" if self.hand else "_shaft")).id
        self.implement_geoms = set(np.flatnonzero(m.geom_bodyid == self.body))
        self.hand_geoms = [hand.all for hand in self.hands]
        self.jaw_ids = set.union(*self.hand_geoms)
        robot_geoms = {n for n in range(m.ngeom) if m.geom(n).name.startswith("c1/")}
        self.back = {m.geom(f"c1/torso_collision{i}").id for i in range(1, 4)}
        self.back |= {
            m.geom(f"c1/{s}_shoulder_yaw_collision").id for s in ("left", "right")
        }
        self.robot_geoms = robot_geoms
        m.tree_sleep_policy[m.body_treeid[self.body]] = (
            mujoco.mjtSleepPolicy.mjSLEEP_NEVER
        )
        self.force = np.empty(6)

    def _load_bar(self):
        """Place the actual loose plate pairs on their sleeves once at reset."""
        d = self.data
        bar = d.joint(self.name)
        if self.exercise == "deadlift":
            # Loaded plates stand on the platform, clear of the bare bar's blocks.
            bar.qpos[1] += 0.34
            radius = max(PLATE_SIZES[kg][0] for kg in self.plates)
            bar.qpos[2] = 0.066 + radius + 0.001
        mujoco.mj_forward(self.model, d)
        axis = d.xmat[self.body].reshape(3, 3)[:, 0]
        for piece, offset in self.offsets.items():
            pos = d.joint(piece).qpos
            pos[:3] = bar.qpos[:3] + offset * axis
            pos[3:] = bar.qpos[3:]
        for side in ("left", "right"):
            d.joint(f"collar_{side}_angle").qpos[0] = COLLAR_CLOSED
            d.joint(f"collar_{side}_compression").qpos[0] = 0.003
        mujoco.mj_forward(self.model, d)

    def load_intact(self):
        """Check that every selected piece stays coaxial on its original sleeve."""
        d = self.data
        rotation = d.xmat[self.body].reshape(3, 3)
        for piece, offset in self.offsets.items():
            body = d.body(piece)
            axial, lateral, vertical = (body.xpos - d.xpos[self.body]) @ rotation
            alignment = body.xmat.reshape(3, 3)[:, 0] @ rotation[:, 0]
            if (
                abs(axial - offset) > 0.025
                or np.hypot(lateral, vertical) > 0.008
                or abs(alignment) < 0.99
            ):
                return False
            if piece.startswith("collar_") and d.joint(piece + "_angle").qpos[0] < 2.2:
                return False
        return True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        m, d = self.model, self.data
        if self.offsets:
            self._load_bar()
        self.home = d.xpos[self.body].copy()
        dx, dy, yaw, step = START[self.exercise]
        root = d.joint("c1/floating_base_joint").qpos
        root[:2] = self.home[:2] + [dx, dy]
        if self.hand:
            # Stand in front of the lower row, including for targets on the rear tier.
            root[0] = -5.42
        root[2] += step
        root[3:] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(m, d)
        return self._observe(), self._info()

    def _info(self):
        return {
            **super()._info(),
            "exercise": self.exercise,
            "implement": self.name,
            "attempt_kg": self.mass,
            "plates_per_side_kg": self.plates,
        }

    def evidence(self):
        """Read active target contacts, signed upward support and movement at 50 Hz."""
        d = self.data
        grip_jaws = set()
        jaw_z = np.zeros(2)
        back_z = 0.0
        touch = False
        for i, c in enumerate(d.contact):
            a, b = c.geom
            if a in self.implement_geoms and b in self.robot_geoms:
                own, other, sign = a, b, -1
            elif b in self.implement_geoms and a in self.robot_geoms:
                own, other, sign = b, a, 1
            else:
                continue
            if c.efc_address < 0:
                continue
            mujoco.mj_contactForce(self.model, d, i, self.force)
            if self.force[0] <= 0.0:
                continue
            touch = True
            vertical = sign * (self.force[:3] @ c.frame.reshape(3, 3)[:, 2])
            if other in self.jaw_ids:
                jaw_z[int(other in self.hand_geoms[1])] += vertical
                if own == self.handle and self.force[0] > 0.5:
                    grip_jaws.add(other)
            if other in self.back:
                back_z += vertical
        grips = [hand.holds(grip_jaws) for hand in self.hands]
        if self.hand:
            index = int(self.hand == "right")
            engaged = grips[index]
            support = jaw_z[index]
        else:
            engaged = all(grips)
            support = sum(jaw_z) + (back_z if self.exercise == "back_squat" else 0)
        gap = min(
            np.linalg.norm(d.site(f"c1/{s}_grip").xpos - d.xpos[self.body])
            for s in ((self.hand,) if self.hand else ("left", "right"))
        )
        return {
            "robot_contact": touch,
            "gripped": bool(engaged),
            "support_N": float(support),
            "height_change_m": float(d.xpos[self.body, 2] - self.home[2]),
            "grip_site_to_implement_centre_m": float(gap),
        }
