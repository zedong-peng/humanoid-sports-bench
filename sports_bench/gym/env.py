"""Single-G1 training space in a fully equipped MuJoCo strength gym."""

from collections.abc import Mapping
from numbers import Real
from typing import ClassVar

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from ..handling import MotorBody
from .build import DATA, SCENE, scene_xml
from .contact import contact_settings
from .dex3 import HandContacts, PROFILE as HAND_PROFILE
from .machines import (
    PIN_LENGTH,
    PIN_RADIUS,
    PIN_SLOT,
    PIN_X,
    PLATE_FRONT,
    PLATE_KG,
    PLATES,
    PULLEY_HEIGHT,
    STACK_KG,
    STEM_DEPTH,
    plate_height,
)
from .weights import BENCH_REST, COLLAR_STIFFNESS

SIDES = ("left", "right")
CONTROL_HZ = 50


def pair_config(options, name, default, low, high, increment=None):
    value = options.get(name, {})
    if not isinstance(value, Mapping) or set(value) - set(SIDES):
        raise ValueError(f"{name} accepts left and right settings")
    settings = {}
    for side in SIDES:
        number = value.get(side, default)
        if (
            isinstance(number, bool)
            or not isinstance(number, Real)
            or not np.isfinite(number)
            or not low <= number <= high
            or (increment and number % increment != 0)
        ):
            raise ValueError(f"Invalid {name} for {side}: {number}")
        settings[side] = float(number)
    return settings


class EmbodiedGym(gym.Env):
    """A free-training room. Wrap this environment to add a task reward or termination criterion."""

    metadata: ClassVar[dict] = {"render_modes": ["rgb_array"], "render_fps": CONTROL_HZ}

    def __init__(
        self,
        *,
        vision=False,
        render_mode=None,
        camera="overview",
        max_steps=9000,
        selector_guidance="two_axis",
    ):
        super().__init__()
        if render_mode not in (None, "rgb_array"):
            raise ValueError("Use rgb_array for offscreen rendering")
        if (
            isinstance(max_steps, bool)
            or not isinstance(max_steps, int)
            or max_steps < 1
        ):
            raise ValueError("max_steps must be a positive integer")
        self.selector_guidance = selector_guidance
        self.model = self._make_model(selector_guidance)
        self.data = mujoco.MjData(self.model)
        self.robot = MotorBody(self.model, 1)
        self._stack_bodies = {
            side: [
                self.model.body(f"cable_{side}_plate_{i}").id
                for i in range(1, PLATES + 1)
            ]
            for side in SIDES
        }
        self._floor_pairs = [
            i
            for i in range(self.model.npair)
            if self.model.pair(i).name.startswith("floor_dumbbell_")
        ]
        self._sleeves = [
            i
            for i in range(self.model.ngeom)
            if "_bar_sleeve_" in self.model.geom(i).name
        ]
        self.vision = vision
        self.render_mode = render_mode
        if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera) < 0:
            raise ValueError(f"Unknown camera {camera}")
        self.camera = camera
        self.max_steps = max_steps
        self.steps = None
        self._renderers = {}
        self._substeps = round(1 / (CONTROL_HZ * self.model.opt.timestep))
        self.hands = [HandContacts(self.model, side) for side in SIDES]
        self.fingers = np.array(sorted(set.union(*(hand.all for hand in self.hands))))
        limits = self.model.jnt_range[self.robot.joints].astype(np.float32)
        self.action_space = spaces.Box(limits[:, 0], limits[:, 1], dtype=np.float32)
        n = len(self.robot.motors)
        fields = {
            key: spaces.Box(-np.inf, np.inf, (count,), dtype=np.float32)
            for key, count in (
                ("joint_pos", n),
                ("joint_vel", n),
                ("target", n),
                ("gravity", 3),
                ("base_angular_vel", 3),
            )
        }
        if vision:
            fields["rgb"] = spaces.Box(0, 255, (120, 160, 3), dtype=np.uint8)
        self.observation_space = spaces.Dict(fields)

    def _make_model(self, selector_guidance):
        if selector_guidance == "two_axis":
            return mujoco.MjModel.from_xml_path(str(SCENE))
        spec = mujoco.MjSpec.from_string(scene_xml(selector_guidance))
        spec.modelfiledir = str(DATA) + "/"
        return spec.compile()

    def _advance_physics(self):
        mujoco.mj_step(self.model, self.data, nstep=self._substeps)

    def reset(self, *, seed=None, options=None):
        options = {} if options is None else options
        if not isinstance(options, Mapping) or set(options) - {
            "stack_kg",
            "pulley_height_m",
            "bench_angle_deg",
            "bench_rest_m",
            "contact_mu",
            "collar_stiffness_N_per_m",
        }:
            raise ValueError("Unknown gym reset option")
        kg = pair_config(
            options, "stack_kg", STACK_KG, PLATE_KG, PLATES * PLATE_KG, PLATE_KG
        )
        height = pair_config(options, "pulley_height_m", PULLEY_HEIGHT, 0.40, 1.95)
        mu = contact_settings(options.get("contact_mu", {}))
        stiffness = options.get("collar_stiffness_N_per_m", COLLAR_STIFFNESS)
        if (
            isinstance(stiffness, bool)
            or not isinstance(stiffness, Real)
            or not np.isfinite(stiffness)
            or not 20000 <= stiffness <= 120000
        ):
            raise ValueError("collar_stiffness_N_per_m accepts 20000 through 120000")
        rest = options.get("bench_rest_m", BENCH_REST)
        if (
            isinstance(rest, bool)
            or not isinstance(rest, Real)
            or round(float(rest), 6)
            not in (0.75, 0.80, 0.85, 0.90, 0.95, 1.0, 1.05, 1.10)
        ):
            raise ValueError("bench_rest_m accepts 0.75 to 1.10 m in 0.05 m steps")
        deg = options.get("bench_angle_deg", 30.0)
        if (
            isinstance(deg, bool)
            or not isinstance(deg, Real)
            or not np.isfinite(deg)
            or not 0 <= deg <= 75
        ):
            raise ValueError("bench_angle_deg must be between 0 and 75")
        super().reset(seed=seed)
        if seed is not None:
            self.action_space.seed(seed)
        m, d = self.model, self.data
        mujoco.mj_resetDataKeyframe(m, d, m.key("entrance").id)
        self.heights = height
        self.bench_angle = float(deg)
        self.bench_rest = float(rest)
        self.contact_mu = mu
        self.collar_stiffness = float(stiffness)
        m.pair_friction[self._floor_pairs, :2] = mu["dumbbell_floor"]
        m.geom_friction[self.fingers, 0] = mu["finger_pad"]
        m.geom_friction[self._sleeves, 0] = mu["bar_sleeve"]
        lift = self.bench_rest - BENCH_REST
        d.qpos[m.joint("bench_bar").qposadr[0] + 2] += lift
        rads = np.deg2rad(deg)
        m.eq_data[m.equality("incline_lock").id, 0] = rads
        d.qpos[m.joint("incline_angle").qposadr[0]] = rads
        for side in SIDES:
            m.joint(f"collar_{side}_compression").stiffness[0] = self.collar_stiffness
            m.geom(f"collar_{side}_cam").friction[0] = mu["collar_cam"]
            mast = "bench_height_" + side
            d.qpos[m.joint(mast).qposadr[0]] = lift
            m.eq_data[m.equality(mast + "_lock").id, 0] = lift
            p = "cable_" + side
            pin_offset = plate_height(kg[side] / PLATE_KG) - plate_height(
                STACK_KG // PLATE_KG
            )
            if self.selector_guidance == "two_axis":
                d.joint(p + "_pin_z").qpos[0] += pin_offset
            else:
                d.joint(p + "_pin").qpos[2] += pin_offset
            offset = height[side] - PULLEY_HEIGHT
            m.eq_data[m.equality(p + "_height_lock").id, 0] = offset
            d.qpos[m.joint(p + "_height").qposadr[0]] = offset
            d.qpos[m.joint(p + "_handle").qposadr[0] + 2] += offset
        # Reset the cable take-up at the chosen outlet height. During the episode length is fixed.
        mujoco.mj_forward(m, d)
        for side in SIDES:
            tendon = m.tendon("cable_" + side).id
            m.tendon_range[tendon, 1] = d.ten_length[tendon]
        mujoco.mj_forward(m, d)
        self.steps = 0
        return self._observe(), self._info()

    def _observe(self):
        d, r = self.data, self.robot
        vals = {
            "joint_pos": d.qpos[r.qpos],
            "joint_vel": d.qvel[r.dofs],
            "target": np.clip(d.ctrl[r.motors],self.action_space.low,self.action_space.high),
            "gravity": -d.xmat[r.pelvis].reshape(3, 3)[2],
            "base_angular_vel": d.qvel[r.root_dof + 3 : r.root_dof + 6],
        }
        obs = {key: value.astype(np.float32) for key, value in vals.items()}
        if self.vision:
            obs["rgb"] = self.image("c1/head_camera", 160, 120)
        return obs

    @property
    def stack_kg(self):
        """Read the fully seated row from the mechanism. A withdrawn pin has no selection."""
        d = self.data
        selected = {}
        for side, bodies in self._stack_bodies.items():
            p = "cable_" + side
            pin = d.body(p + "_pin")
            rows = np.abs(d.xpos[bodies, 2] - pin.xpos[2])
            row = int(rows.argmin())
            mouth = d.xpos[bodies[row]] + [PIN_X, PLATE_FRONT, 0.0]
            base = pin.xpos - mouth
            tip = base + PIN_LENGTH * pin.xmat.reshape(3, 3)[:, 1]
            # Shoulder at the row face and shank through the bore in the
            # moving stem. Allow 1 mm for soft contact deflection at each bore.
            # Only contacts determine which weights actually rise.
            stem_dz = (
                d.xpos[bodies[0], 2]
                - d.xpos[bodies[row], 2]
                + plate_height(row + 1)
                - plate_height(1)
            )
            seated = (
                abs(base[1]) < 0.003
                and tip[1] >= STEM_DEPTH - 0.001
                and max(abs(base[0]), abs(base[2]), abs(tip[0]), abs(tip[2] - stem_dz))
                < PIN_SLOT / 2 - PIN_RADIUS + 0.001
            )
            selected[side] = (row + 1) * PLATE_KG if seated else None
        return selected

    def _info(self):
        return {
            "sim_seconds": self.steps / CONTROL_HZ,
            "upright": self.robot.upright(self.data),
            "joint_names": self.robot.joint_names,
            "finger_indices": self.robot.finger_indices,
            "end_effector": HAND_PROFILE,
            "stack_kg": self.stack_kg,
            "selector_guidance": self.selector_guidance,
            "pulley_height_m": dict(self.heights),
            "bench_angle_deg": self.bench_angle,
            "bench_rest_m": self.bench_rest,
            "contact_mu": self.contact_mu.copy(),
            "collar_stiffness_N_per_m": self.collar_stiffness,
        }

    def step(self, action):
        if self.steps is None or self.steps >= self.max_steps:
            raise gym.error.ResetNeeded("Reset the gym before starting a new episode")
        targets = np.asarray(action, np.float32)
        if not self.action_space.contains(targets) or not np.all(np.isfinite(targets)):
            raise ValueError(
                "Supply one finite, in-range target per motor in joint_names order"
            )
        self.data.ctrl[self.robot.motors] = targets
        self._advance_physics()
        self.steps += 1
        return self._observe(), 0.0, False, self.steps >= self.max_steps, self._info()

    def image(self, camera, width=960, height=600):
        size = (width, height)
        if size not in self._renderers:
            self._renderers[size] = mujoco.Renderer(
                self.model, width=width, height=height, max_geom=3072
            )
        renderer = self._renderers[size]
        opt = mujoco.MjvOption()
        # The roof and entrance wall come off for the architectural overview.
        opt.geomgroup[3] = int(camera != "overview")
        renderer.update_scene(self.data, camera=camera, scene_option=opt)
        return renderer.render().copy()

    def render(self):
        if self.render_mode == "rgb_array":
            return self.image(self.camera)

    def close(self):
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()
