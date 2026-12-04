"""PettingZoo parallel environment. A joint action advances both robots and the same park clock."""

from pathlib import Path

from gymnasium import spaces
import mujoco
import numpy as np
from pettingzoo import ParallelEnv

from .handling import Equipment, PADDLES, Robot
from .referees.sprint import Sprint100
from .referees.table_rally import TableRally


MODEL = Path(__file__).with_name("data") / "park.xml"
CONTROL_HZ = 50
TASKS = {
    "racket_check": (180, "Both athletes take their own table-tennis paddle from the floor and return it under control."),
    "table_tennis": (180, "Collect both paddles and the match ball, self-serve, rally ten full rounds, and return both paddles."),
    "sprint_100m": (360, "Athlete 1 approaches lane one, waits for the starter, and runs the 100 m straight."),
}
SEATS = ("athlete_1", "athlete_2")


class SportsPark(ParallelEnv):
    metadata = {"name": "humanoid_sports_park_v0", "render_modes": ["rgb_array"], "render_fps": CONTROL_HZ}
    possible_agents = list(SEATS)

    def __init__(self, task="table_tennis", *, vision=False, render_mode=None):
        if task not in TASKS:
            raise ValueError(f"Unknown task {task}")
        if render_mode not in (None, "rgb_array"):
            raise ValueError(f"Unsupported render mode {render_mode}")
        self.task, self.vision, self.render_mode = task, vision, render_mode
        self.model = mujoco.MjModel.from_xml_path(str(MODEL))
        self.data = mujoco.MjData(self.model)
        self.robots = {i: Robot(self.model, i) for i in (1, 2)}
        self.agents = []
        self._renderer = None
        self._substeps = round(1 / (CONTROL_HZ * self.model.opt.timestep))
        self.action_spaces, self.observation_spaces = {}, {}
        self._feet = {}
        self._athlete_geom = np.array([self.model.geom(i).name.startswith("c1/") for i in range(self.model.ngeom)])
        for seat, robot in zip(SEATS, self.robots.values()):
            limits = self.model.jnt_range[robot.joints].astype(np.float32)
            self.action_spaces[seat] = spaces.Box(limits[:, 0], limits[:, 1], dtype=np.float32)
            channels = {k: spaces.Box(-np.inf, np.inf, shape=(n,), dtype=np.float32)
                        for k, n in (("joint_pos", 31), ("joint_vel", 31), ("target", 31), ("gravity", 3),
                                     ("base_angular_vel", 3), ("jaw_load_N", 2))}
            if vision:
                channels["rgb"] = spaces.Box(0, 255, (120, 160, 3), dtype=np.uint8)
            self.observation_spaces[seat] = spaces.Dict(channels)
            self._feet[robot.handle] = np.array([i for i in range(self.model.ngeom)
                                                 if self.model.geom(i).name.startswith(robot.prefix)
                                                 and "_foot" in self.model.geom(i).name
                                                 and self.model.geom_contype[i]], dtype=int)
        self.floor = self.model.geom("floor").id

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def reset(self, seed=None, options=None):
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("entrance").id)
        mujoco.mj_forward(self.model, self.data)
        self.agents = list(SEATS)
        self.steps = 0
        for i, seat in enumerate(SEATS, 1):
            if seed is not None:
                self.action_spaces[seat].seed(seed + i)
            pickup = self.robots[i].pickup
            pickup.held = None
            pickup.loads.fill(0)
        self.equipment = Equipment(self.model, self.robots)
        self.rally = TableRally(PADDLES)
        self.rally.bind(self.model, self.robots)
        self.sprint = Sprint100()
        self._at_entrance = all(robot.upright(self.data) for robot in self.robots.values())
        return self._observe(), self._infos()

    def _image(self, robot):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=120, width=160)
        self._renderer.update_scene(self.data, camera=robot.prefix + "head_camera")
        return self._renderer.render().copy()

    def render(self):
        if self.render_mode == "rgb_array":
            return self._image(self.robots[1])

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def _observe(self):
        result = {}
        for seat, robot in zip(SEATS, self.robots.values()):
            d = self.data
            channels = {"joint_pos": d.qpos[robot.qpos], "joint_vel": d.qvel[robot.dofs],
                        "target": d.ctrl[robot.motors], "gravity": -d.xmat[robot.pelvis].reshape(3, 3)[2, :],
                        "base_angular_vel": d.qvel[robot.root_dof + 3:robot.root_dof + 6],
                        "jaw_load_N": robot.pickup.loads}
            obs = {name: values.astype(np.float32) for name, values in channels.items()}
            if self.vision:
                obs["rgb"] = self._image(robot)
            result[seat] = obs
        return result

    def _infos(self):
        report = self.report()
        return {seat: {"task": self.task, "instruction": TASKS[self.task][1], "seat": seat,
                       "sim_seconds": report["sim_seconds"], "starter": self.sprint.phase,
                       "joint_names": robot.joint_names, "jaw_indices": robot.jaw_indices}
                for seat, robot in zip(SEATS, self.robots.values())}

    def _observe_sprint(self):
        robot = self.robots[1]
        d = self.data
        x, y = d.xpos[robot.torso, :2]
        grounded, lane_fault, outside_help = False, False, False
        feet = self._feet[1]
        for index in np.flatnonzero(self._athlete_geom[d.contact.geom].any(axis=1)):
            contact = d.contact[index]
            if contact.efc_address < 0:
                continue
            a, b = contact.geom
            if self._athlete_geom[a] and self._athlete_geom[b]:
                continue
            runner, other = (a, b) if self._athlete_geom[a] else (b, a)
            if other == self.floor and runner in feet:
                grounded = True
                foot_y = contact.pos[1]
                lane_fault |= not (self.sprint.INNER_Y - self.sprint.LANE_WIDTH <= foot_y <= self.sprint.INNER_Y)
            else:
                outside_help = True
        speed = np.linalg.norm(d.qvel[robot.root_dof:robot.root_dof + 2])
        self.sprint.observe(d.time, x, y, speed, robot.upright(d), grounded, lane_fault, outside_help)

    def report(self):
        result = {"task": self.task, "sim_seconds": self.steps / CONTROL_HZ, "entrance": self._at_entrance}
        if self.task == "sprint_100m":
            result.update(self.sprint.status())
            result["physical_complete"] = self._at_entrance and self.sprint.phase == "finished"
        else:
            result.update(picked_up=self.equipment.picked.copy(), returned=self.equipment.home.copy())
            play = self.task == "racket_check"
            if not play:
                result["rally"] = self.rally.status()
                play = self.rally.state == "complete"
            result["physical_complete"] = bool(self._at_entrance and play and all(self.equipment.home)
                                               and all(r.upright(self.data) for r in self.robots.values()))
        return result

    def step(self, actions):
        if not self.agents:
            raise RuntimeError("Call reset before stepping a new episode")
        if set(actions) != set(self.agents):
            raise ValueError("Supply an action for each live athlete")
        # Validate both actions before applying either motor command.
        checked = {}
        for seat, values in actions.items():
            target = np.asarray(values, dtype=np.float32)
            if not np.all(np.isfinite(target)) or not self.action_spaces[seat].contains(target):
                raise ValueError(f"Invalid joint targets for {seat}")
            checked[seat] = target
        for seat, robot in zip(SEATS, self.robots.values()):
            self.data.ctrl[robot.motors] = checked[seat]
        for substep in range(self._substeps):
            mujoco.mj_step(self.model, self.data)
            if self.task == "sprint_100m":
                self._observe_sprint()
            else:
                if substep == self._substeps - 1:
                    self.equipment.observe(self.data)
                if self.task == "table_tennis":
                    self.rally.observe(self.model, self.data)
        self.steps += 1
        complete = self.report()["physical_complete"]
        ended = complete or self.sprint.phase in ("false_start", "left_lane", "fell", "outside_support")
        limited = not ended and self.steps >= TASKS[self.task][0] * CONTROL_HZ
        rewards = dict.fromkeys(SEATS, float(complete))
        term = dict.fromkeys(SEATS, ended)
        trunc = dict.fromkeys(SEATS, limited)
        obs, infos = self._observe(), self._infos()
        if ended or limited:
            self.agents = []
        return obs, rewards, term, trunc, infos
