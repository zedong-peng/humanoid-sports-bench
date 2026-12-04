"""Contact and landmark measurements for the Marine PFT in the native strength gym."""
import mujoco
import numpy as np

from .contact import starting_geometry
from .dex3 import HandContacts

from ..referees.pft import Form
from .env import SIDES


def angles(first, second):
    dot = np.sum(first * second, axis=-1)
    divisor = np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1)
    return np.rad2deg(np.arccos(np.clip(dot / np.maximum(divisor, 1e-9), -1, 1)))


class FormObserver:
    def __init__(self, model, robot):
        self.model, self.robot = model, robot
        self.floor = model.geom("floor").id
        self.bar = model.geom("pullup_bar").id
        self.head = model.geom("c1/head_collision").id
        self.groups, self.hand_geoms = {}, {}
        self.hands = [HandContacts(model,s) for s in SIDES]
        for g in range(model.ngeom):
            if model.body_rootid[model.geom_bodyid[g]] != robot.pelvis:
                continue
            name = model.geom(g).name.removeprefix("c1/")
            group = "chest" if name.startswith("torso_collision") else "other"
            for side in SIDES:
                if name.startswith(side+"_foot"):
                    group = side+"_foot"
                if name == side+"_elbow_yaw_collision":
                    group = side+"_forearm"
                if g in self.hands[SIDES.index(side)].all:
                    group = side+"_hand"
                    self.hand_geoms[g] = g
            self.groups[g] = group
        self.belongs = np.isin(np.arange(model.ngeom), list(self.groups))
        self.bodies = {key: [model.body("c1/"+s+"_"+key+"_link").id for s in SIDES]
                       for key in ("ankle_roll","hip_pitch","knee","shoulder_pitch","elbow","wrist_roll")}
        self.force = np.empty(6)

    def sample(self, data):
        floor = set()
        toes = set()
        bar_jaws = set()
        other_support = chin_contact = False
        leg_force = total_force = 0.
        contacts = data.contact
        for i in np.flatnonzero(self.belongs[contacts.geom].sum(axis=1) == 1):
            c = contacts[i]
            if c.efc_address < 0:
                continue
            a,b = c.geom
            gid, support = (a,b) if self.belongs[a] else (b,a)
            mujoco.mj_contactForce(self.model, data, i, self.force)
            if self.force[0] < .02:
                continue
            group = self.groups[gid]
            if support == self.floor:
                fz = abs(float(c.frame[2::3] @ self.force[:3]))
                floor.add(group)
                total_force += fz
                if group.endswith("_foot"):
                    bid = self.model.geom_bodyid[gid]
                    longitudinal = (c.pos - data.xpos[bid]) @ data.xmat[bid].reshape(3,3)[:,0]
                    if longitudinal >= .045:
                        toes.add(group)
                    leg_force += fz
            elif support == self.bar and gid in self.hand_geoms:
                bar_jaws.add(self.hand_geoms[gid])
            elif support == self.bar and gid == self.head:
                chin_contact = True
            else:
                other_support = True

        ankle, hip, knee, shoulder, elbow, wrist = (
            data.xpos[self.bodies[k]] for k in ("ankle_roll","hip_pitch","knee","shoulder_pitch","elbow","wrist_roll"))
        head = data.geom_xpos[self.head]
        base = data.xpos[self.robot.pelvis]
        torso = data.xmat[self.robot.torso].reshape(3,3)
        axis = shoulder.mean(axis=0)-ankle.mean(axis=0)
        axis /= max(np.linalg.norm(axis), 1e-9)
        rel = np.array([hip.mean(axis=0), knee.mean(axis=0), head])-ankle.mean(axis=0)
        deviation = np.linalg.norm(rel - (rel@axis)[:,None]*axis,axis=1)
        foot_width = np.linalg.norm(ankle[0,:2]-ankle[1,:2])
        fore = wrist - elbow
        longitudinal = np.broadcast_to(axis[:2],(2,2))
        forearm_ok = (np.linalg.norm((shoulder-elbow)[:,:2],axis=1).max() <= .09
                      and angles(fore[:,:2],longitudinal).max() <= 32.
                      and abs(fore[:,2]).max() <= .035)
        bar_center = data.geom_xpos[self.bar]
        bar_top = bar_center[2]+self.model.geom_size[self.bar,0]
        # Chin is the inferior end of the head collision capsule in the robot frame.
        chin_z = (head - .073*torso[:,2])[2]
        motion = data.qvel[self.robot.root_dof:self.robot.root_dof+6]
        still = np.linalg.norm(motion[:3]) <= .07 and np.linalg.norm(motion[3:]) <= .25
        knee_dofs = [self.model.joint("c1/"+s+"_knee_joint").dofadr[0] for s in SIDES]
        swing = (np.linalg.norm(motion[:2]) > .65 or max(abs(data.qvel[knee_dofs])) > 2.5)
        return Form(float(data.time),frozenset(floor),len(toes),other_support,
                    float(angles(shoulder-elbow,wrist-elbow).min()),float((shoulder-elbow)[:,2].max()),
                    float(deviation.max()),bool(torso[2,0] < -.65),float(max(0.,foot_width-.068)),
                    leg_force/max(total_force,1e-9),bool(forearm_ok),bool(.12 <= foot_width <= .32),
                    all(h.holds(bar_jaws) for h in self.hands),bool(still),float(chin_z-bar_top),chin_contact,
                    bool(knee[:,2].max()>base[2]),bool(swing))


from importlib.resources import files
import json
import xml.etree.ElementTree as ET

from ..referees.pft import FloorOrBar, ThreeMileRun, HALFWAY_M, START_Y, session_score
from .build import DATA, SCENE
from .env import EmbodiedGym, CONTROL_HZ

ALT_BAR = (2.5, -8.5, 2.18)
REST_S = 300.
SESSION_S = 7200.


def load_starts():
    return json.loads(files("sports_bench").joinpath("data/pft-starts.json").read_text())


NATIVE_STARTS = DATA / "pft-dex3-starts.json"


class MarinePFT(EmbodiedGym):
    """One preselected upper-body choice, plank, and a surveyed three-mile course."""
    def __init__(self, *, upper="pullup", bar="rack", sex="M", age=30, **kwargs):
        if upper not in ("pullup","pushup") or bar not in ("rack","freestanding"):
            raise ValueError("Choose pullup or pushup and a registered bar")
        self.upper, self.bar_name, self.sex, self.age = upper, bar, sex, age
        self.starts = json.loads(NATIVE_STARTS.read_text())
        self.events = (upper,"plank","run3mi")
        self.phase = None
        kwargs.setdefault("max_steps",int(SESSION_S*CONTROL_HZ))
        super().__init__(**kwargs)
        self.sensor = FormObserver(self.model,self.robot)
        if bar == "freestanding":
            self.sensor.bar = self.model.geom("pft_free_bar").id
        if tuple(self.starts["joint_names"]) != tuple(self.robot.joint_names):
            raise ValueError("PFT setup uses the versioned native G1 motor order")
        # Reject an invalid scoring profile before any physical event.
        session_score(upper,None,None,None,sex=sex,age=age)

    def _make_model(self, selector_guidance):
        if selector_guidance != "two_axis":
            raise ValueError("PFT uses the native two-axis gym scene")
        root = ET.parse(SCENE).getroot()
        world = root.find("worldbody")
        for name,x in (("pft_start_finish",0.),("pft_turn",HALFWAY_M)):
            ET.SubElement(world,"geom",name=name,type="box",pos=f"{x} {START_Y} .001",
                          size=".018 3 .001",rgba=".92 .88 .16 1",contype="0",conaffinity="0")
        if self.bar_name == "freestanding":
            x,y,z = ALT_BAR
            for sign in (-1,1):
                cy = y+sign*.655
                ET.SubElement(world,"geom",name=f"pft_post_{sign}",type="cylinder",
                              fromto=f"{x} {cy} 0 {x} {cy} {z}",size=".03",material="steel")
            ET.SubElement(world,"geom",name="pft_free_bar",type="cylinder",
                          fromto=f"{x} {y-.655} {z} {x} {y+.655} {z}",
                          size=".022225",material="knurl")
        spec = mujoco.MjSpec.from_string(ET.tostring(root,encoding="unicode"))
        spec.modelfiledir = str(DATA)+"/"
        return spec.compile()

    def station_pose(self, station):
        key = "pullup_" + self.bar_name if station == "pullup" else station
        return self.starts["stations"][key]

    def _station_pose(self, station):
        pose = self.station_pose(station)
        d,r = self.data,self.robot
        d.joint("c1/floating_base_joint").qpos[:] = pose["root"]
        d.qpos[r.qpos] = pose["joint_pos"]
        d.ctrl[r.motors] = d.qpos[r.qpos]
        mujoco.mj_forward(self.model,d)
        self.initial_geometry = starting_geometry(self.model, d, set(self.sensor.groups))
        if not self.initial_geometry["admitted"]:
            raise ValueError(f"Marine {station} preparation exceeds the contact tolerance: {self.initial_geometry}")

    def reset(self, *, seed=None, options=None):
        self.phase = None
        super().reset(seed=seed,options=options)
        self.records = {}
        self.retests = []
        self.clock = {}
        self.race = ThreeMileRun()
        self.stage = 0
        self.deadline = None
        self._station_pose(self.upper)
        self._begin()
        return self._observe(),self._info()

    def _begin(self):
        name = self.events[self.stage]
        self.phase = name
        self.clock[name] = float(self.data.time)
        if name != "run3mi":
            self.judge = FloorOrBar(name)

    def _record_stage(self, reason=None):
        now = float(self.data.time)
        if self.phase == "run3mi":
            self.records["run3mi"] = dict(event="run3mi",raw=self.race.finish_seconds,
                reason=reason or self.race.phase,start_s=self.race.signal,end_s=now,
                distance_m=self.race.distance_m)
        else:
            if reason:
                self.judge.finish(now,reason)
            self.records[self.phase] = self.judge.record()
        self.stage += 1
        if self.stage == len(self.events):
            self.phase = "finished"
        else:
            self.phase = "recovery"
            self.deadline = now+REST_S

    def withdraw_event(self):
        """An adapter may declare it cannot perform this event. Preserve that decision."""
        if self.phase not in self.events:
            raise ValueError("No active event to withdraw from")
        self._record_stage("controller_withdrew")

    def _advance_physics(self):
        m,d = self.model,self.data
        if self.phase in ("pushup","pullup","plank"):
            for _ in range(0,self._substeps,5):
                mujoco.mj_step(m,d,nstep=5)
                if self.phase not in ("pushup","pullup","plank"):
                    continue
                self.judge.observe(self.sensor.sample(d))
                if self.judge.reason == "first_ten_retest":
                    self.retests.append(self.judge.record())
                    self.judge = FloorOrBar("pushup")
                elif self.judge.ended is not None:
                    self._record_stage()
        else:
            super()._advance_physics()
            if self.phase == "recovery" and d.time + 1e-7 >= self.deadline:
                self._begin()
            if self.phase == "run3mi":
                x,y,_ = d.xpos[self.robot.pelvis]
                if self.race.phase == "ready":
                    if -1 <= x <= 0 and abs(y-START_Y) <= 3 and self.robot.upright(d):
                        self.race.start(d.time,x,y)
                else:
                    self.race.observe(d.time,x,y,external_support=self.sensor.sample(d).other_support)
                    if self.race.phase in ("finished","outside_support"):
                        self._record_stage()

    def _info(self):
        info = super()._info()
        if self.phase is not None:
            info.update(pft_phase=self.phase,upper_choice=self.upper,station_start=self.clock.copy())
        return info

    def step(self, action):
        if self.phase == "finished":
            import gymnasium
            raise gymnasium.error.ResetNeeded("The PFT session is over")
        obs,_,_,truncated,info = super().step(action)
        if self.data.time >= SESSION_S-1e-7 and self.phase != "finished":
            if self.phase in self.events:
                self._record_stage("session_time_limit")
            self.phase = "finished"
        return obs,0.,self.phase=="finished",truncated,self._info() if self.phase=="finished" else info

    def scorecard(self):
        raw = [self.records.get(n,{}).get("raw") for n in self.events]
        return dict(session_score(self.upper,*raw,sex=self.sex,age=self.age), records=self.records.copy(),
                    first_ten_retests=self.retests.copy(),phase=self.phase,bar=self.bar_name,
                    setup_profile=self.starts["profile"], initial_geometry=self.initial_geometry,
                    elapsed_s=float(self.data.time))
