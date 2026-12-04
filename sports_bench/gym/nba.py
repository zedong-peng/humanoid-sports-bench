"""One entrance-to-return NBA Draft Combine on the native G1 court."""
import math
from dataclasses import replace

import numpy as np

from ..referees.fitness import NBA_INDEX_YEAR, nba_percentile
from ..referees.nba import APPROACH, CourtRun, MaxJump, NoStepJump, ORDER
from .factory_sensors import CHANNELS, PROFILE
from .field_session import FieldSession
from .nba_venue import DARK, ENTRANCE, ORIGINS, VANES, VANE_BASE, WARMUP, venue_xml
from .nfl import Instrumentation

RULES_REVISION = "nba-2026.4-dex3-1"
INSTRUCTION = ("Complete the NBA Draft Combine. From the court entrance walk to the yellow warm-up area and "
               "warm up dynamically for ten minutes. At the yellow vane rack on the adjacent practice key measure your flat-footed standing reach "
               "with both arms up. Do a standing vertical jump without stepping, then a maximum jump with an "
               "approach inside the marked fifteen-foot arc. At the left free-throw corner run the lane agility drill "
               "around all four cones and reverse, facing the near baseline throughout. Sprint from the baseline to "
               "the far free-throw line. At the opposite key straddle the center gate, wait for a red light, touch "
               "the lit sideline with a foot, then the other side and run through the middle. Do three shuttle trials. "
               "Recover for two minutes between different drills, leave the fixtures in place and return to the entrance.")


class NBACombine(FieldSession):
    def __init__(self, *, channels=CHANNELS, max_seconds=7200.):
        super().__init__(venue_xml(),channels,max_seconds,INSTRUCTION,ENTRANCE)
        self.instruments = Instrumentation(self.model,self.robot,origins=ORIGINS,vane_base=VANE_BASE,vanes=VANES,bench=False)
        self.lamps = {s:self.model.geom(f"nba_cue_{s}").id for s in (-1,1)}
        self.to_check = [self.robot.joint_names.index(s+"_"+j+"_joint") for s in ("left","right")
                         for j in ("shoulder_pitch","hip_pitch","knee")]

    def _begin_session(self):
        self.stage = "warmup"
        self.judge = None
        self.reference_m = None
        self.warmup_started = None
        self.movement_s,self.deadline = 0.,0.
        self.warmup_bins = np.zeros(10)
        self.warmup_residence_s = 0.
        self.arrivals,self.results = {},{}
        self.attempts = {e:[] for e in ORDER}
        self.closest,self.max_displacement = math.dist(ENTRANCE,WARMUP),0.
        self.equipment_returned = None
        self._light(0)

    def _light(self,side):
        for s,g in self.lamps.items():
            self.model.geom_rgba[g] = (1.,.015,.015,1.) if s==side else DARK

    def _move(self,stage,xy):
        self.stage = stage
        target = ENTRANCE if stage=="return" else ORIGINS[stage]
        self.closest = math.dist(xy,target)
        if stage==ORDER[0]:
            self.judge = NoStepJump()
        elif stage==ORDER[1]:
            self.judge = MaxJump(self.reference_m)
        elif stage in ORDER:
            self.judge = CourtRun(stage,cue_side=int(self.np_random.choice((-1,1))),
                                  cue_delay=float(self.np_random.uniform(.8,1.6)))
        else:
            self.judge = None
        self._light(0)

    def _record(self,xy,now):
        event = self.stage
        j = self.judge
        valid = j.state=="complete"
        record = {"status":j.state,"reason":j.reason,"raw":j.raw,
                  "percentile":nba_percentile(event,j.raw) if valid else 0.,"end_s":now}
        if isinstance(j,CourtRun):
            record.update(start_s=j.started,gates_s=list(j.gates))
            if event==ORDER[-1]:
                record.update(cue_direction=j.side,light_on_s=j.cue_at)
        self.attempts[event].append(record)
        current = self.results.get(event)
        if current is None or (valid and (current["raw"] is None or j.raw<current["raw"])):
            self.results[event] = record
        if event==ORDER[0]:
            self.reference_m = j.standing_m
        if event==ORDER[-1] and len(self.attempts[event])<3:
            self._move(event,xy)
            return
        index = ORDER.index(event)+1
        self.deadline = now+120.
        self._move(ORDER[index] if index<len(ORDER) else "return",xy)

    def _referee(self):
        d = self.data
        xy = d.xpos[self.robot.pelvis,:2]
        now = float(d.time)
        self.max_displacement = max(self.max_displacement,math.dist(xy,ENTRANCE))
        target = WARMUP if self.stage=="warmup" else ENTRANCE if self.stage=="return" else ORIGINS[self.stage]
        distance = math.dist(xy,target)
        self.closest = min(self.closest,distance)
        if self.stage=="return":
            if distance<=.55 and self.robot.upright(d):
                # The measuring marks retain their readings. All station supports are mounted.
                equipment_contact = any(c.efc_address>=0 and self.instruments.floor not in c.geom
                                        and ((int(c.geom[0]) in self.instruments.robot_geoms)
                                             !=(int(c.geom[1]) in self.instruments.robot_geoms)) for c in d.contact)
                self.equipment_returned,self.returned,self.finished = not equipment_contact,True,True
                self.reason = "returned" if self.equipment_returned else "equipment_contact_at_exit"
            return
        if self.stage=="warmup":
            if distance<=1.2:
                self.arrivals.setdefault("warmup",now)
                joints = self.robot.dofs[self.to_check]
                moving = self.robot.upright(d) and max(abs(d.qvel[joints]))>.35
                if moving and self.warmup_started is None:
                    self.warmup_started = now
                if self.warmup_started is not None:
                    minute = int(self.warmup_residence_s/60.) % len(self.warmup_bins)
                    if moving:
                        self.movement_s += .002
                        self.warmup_bins[minute] += .002
                    self.warmup_residence_s += .002
                    if self.warmup_residence_s>=600.-1e-8 and min(self.warmup_bins)>=1.-1e-8:
                        self._move(ORDER[0],xy)
            return
        if now<self.deadline-1e-8:
            return
        if distance<=(APPROACH+.08 if self.stage==ORDER[1] else 1.2):
            self.arrivals.setdefault(self.stage,now)
        if self.stage not in self.arrivals:
            return
        f = self.instruments.sample(d,self.stage)
        j = self.judge
        if f.other_fixture_contact or isinstance(j,CourtRun) and any(f.vane):
            f = replace(f,fall=True)
        if isinstance(j,CourtRun):
            axes = d.xmat[self.robot.torso].reshape(3,3)
            feet = np.asarray(f.feet)
            j.observe(f,axes[:2,0],(feet[0]-feet[1])@axes[:2,1]>.025)
            if self.stage==ORDER[-1]:
                self._light(j.side if j.cue_at is not None and now>=j.cue_at else 0)
        else:
            j.observe(f)
        if j.state in ("dnf","complete"):
            self._record(xy,now)

    def scorecard(self):
        events = {}
        for event in ORDER:
            current = event==self.stage and self.judge is not None
            started = current and self.judge.state not in ("setup","set")
            fallback = "dnf" if started and self.finished else "in_progress" if started else (
                "setup_incomplete" if event in self.arrivals else "unreached")
            row = self.results.get(event,{"status":fallback,"raw":None,"percentile":0. if fallback=="dnf" else None})
            events[event] = {**row,"unit":"in" if event in ORDER[:2] else "s","attempts":list(self.attempts[event])}
        complete = bool(self.returned and self.equipment_returned and all(e["percentile"] is not None for e in events.values()))
        return {"evaluation":"instruction","rules_revision":RULES_REVISION,"sensor_profile":PROFILE,
                "cohort_year":NBA_INDEX_YEAR,"returned":self.returned,"equipment_returned":self.equipment_returned,
                "complete":complete,"normalized":sum(e["percentile"] for e in events.values())/5 if complete else None,
                "elapsed_s":float(self.data.time),"ended":self.reason,"arrivals_s":dict(self.arrivals),
                "current_stage":self.stage,"stage_state":self.judge.state if self.judge else self.stage,
                "standing_reach_m":self.reference_m,"warmup_started_s":self.warmup_started,
                "warmup_residence_s":self.warmup_residence_s,"warmup_observed_motion_s":self.movement_s,"closest_to_current_station_m":self.closest,
                "max_displacement_from_entrance_m":self.max_displacement,"events":events}
