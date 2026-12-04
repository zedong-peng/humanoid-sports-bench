"""Single-reset Army Fitness Test. Only the referee receives course coordinates and contacts."""
import math

import numpy as np

from ..referees.aft import ORDER, TwoMileRun, administration_on_time, scorecard
from ..referees.aft_events import Deadlift, HandRelease, Plank, SprintDragCarry
from .aft_observer import ArmyObserver
from .aft_venue import ENTRANCE, ORIGINS, PREPARATION, load_lanes, venue_xml
from .factory_sensors import CHANNELS, PROFILE
from .field_session import FieldSession

RULES_REVISION = "aft-2026.7-dex3-1"
DRILLS = ("bend_reach","rear_lunge","high_jumper","rower","squat_bender","windmill",
          "forward_lunge","prone_row","bent_leg_twist","pushup")
INSTRUCTION = ("Complete the individual Army Fitness Test. Walk from the entrance to the yellow preparation area. "
               "Do the Army preparation drill in order: Bend and Reach, Rear Lunge, High Jumper, Rower, Squat Bender, "
               "Windmill, Forward Lunge, Prone Row, Bent-Leg Body Twist, Push-Up. Do five four-count repetitions each. "
               "Warm up at the marked hex bars for ten minutes. Choose your weight in pounds and deadlift three "
               "continuous repetitions. You may make a second attempt. On the blue area do as many hand-release "
               "T push-ups as you can in two minutes. On the white 25-meter lines complete the sprint, backward sled "
               "drag, lateral, two-kettlebell carry and sprint. Plank in the orange area. Rest five minutes after "
               "each of the first three events and ten minutes after the plank. At the road start, run out to the "
               "one-mile turn and back. Leave the equipment in place and return to the entrance.")


class ArmyAFT(FieldSession):
    def __init__(self, *, channels=CHANNELS, max_seconds=4*3600, age=30, sex="M", standard="general"):
        self.profile = {"age":age,"sex":sex,"standard":standard}
        scorecard({},**self.profile)
        super().__init__(venue_xml(),channels,max_seconds,INSTRUCTION,ENTRANCE)
        self.observer = ArmyObserver(self.model,self.robot)
        self.lanes = np.asarray(list(load_lanes().values()))

    def _begin_session(self):
        self.stage = "preparation"
        self.arrivals,self.records,self.starts = {},{},{}
        self.prep_started,self.warmup_started,self.deadline = None,None,None
        self.run_signal = None
        self.prep_exercise,self.prep_reps,self.prep_count = 0,0,0
        self.drill_log,self.transitions = [],[]
        self.judges = {"mdl":Deadlift(),"hrp":HandRelease(),"sdc":SprintDragCarry(),"plk":Plank(),"run":TwoMileRun()}
        self.bells_placed = False
        self.was_holding_bells = False
        self.last_gripped_bell_speed = 0.
        self.max_displacement = 0.
        self.closest = math.dist(ENTRANCE,PREPARATION)
        self.equipment_returned = None

    def _distance(self,xy,stage):
        if stage in ("mdl","deadlift_warmup"):
            return float(np.min(np.linalg.norm(self.lanes-xy,axis=1)))
        destination = PREPARATION if stage=="preparation" else ENTRANCE if stage=="return" else ORIGINS[stage]
        return math.dist(xy,destination)

    def _move(self,stage,now):
        self.stage = stage
        self.transitions.append({"stage":stage,"time_s":now})
        self.closest = self._distance(self.data.xpos[self.robot.pelvis,:2],stage)

    def _finish_event(self,event,raw,now,reason):
        self.records[event] = {"raw":raw,"reason":reason,"end_s":now}
        self.deadline = now + (600. if event=="plk" else 300.)
        following = ORDER.index(event)+1
        self._move(ORDER[following] if following<len(ORDER) else "return",now)

    def _prepare(self,now,distance):
        if distance>1.35:
            return
        self.arrivals.setdefault("preparation",now)
        pose = self.observer.preparation_poses(self.data,DRILLS[self.prep_exercise])
        sequence = (0,1,0,2,0)
        if not pose[sequence[self.prep_count]]:
            return
        if self.prep_count==0 and self.prep_exercise==0 and self.prep_started is None:
            self.prep_started = now
        self.prep_count += 1
        if self.prep_count==len(sequence):
            self.prep_count = 1
            self.prep_reps += 1
            if self.prep_reps==5:
                self.drill_log.append({"exercise":DRILLS[self.prep_exercise],"end_s":now,"four_count_reps":5})
                self.prep_count,self.prep_reps = 0,0
                self.prep_exercise += 1
                if self.prep_exercise==len(DRILLS):
                    self._move("deadlift_warmup",now)

    def _referee(self):
        d,o = self.data,self.observer
        now = float(d.time)
        xy = d.xpos[self.robot.pelvis,:2]
        self.max_displacement = max(self.max_displacement,math.dist(xy,ENTRANCE))
        distance = self._distance(xy,self.stage)
        self.closest = min(self.closest,distance)
        if self.stage=="preparation":
            self._prepare(now,distance)
            return
        if self.stage=="deadlift_warmup":
            if self.warmup_started is None and distance<=1.05:
                self.warmup_started = now
                self.arrivals[self.stage] = now
            if self.warmup_started is not None and now-self.warmup_started>=600.-1e-8:
                self._move("mdl",now)
            return
        if self.stage=="return":
            if distance<=.55 and self.robot.upright(d):
                self.equipment_returned = o.equipment_home(d)
                self.returned,self.finished = True,True
                self.reason = "returned" if self.equipment_returned else "equipment_out_of_place"
            return
        if self.deadline is not None and now < self.deadline-1e-8:
            return
        event = self.stage
        judge = self.judges[event]
        if event=="run" and self.run_signal is None:
            # The official clock runs from the common signal even if the athlete stages late.
            self.run_signal = self.deadline
        if distance<=1.2:
            self.arrivals.setdefault(event,now)
        if event not in self.arrivals:
            return
        if event=="mdl" and judge.attempts and self._distance(xy,"hrp")<.8:
            judge.decline_second()
        if event!="run" and judge.phase=="setup" and distance>1.2:
            return
        contacts = o.contacts(d)
        if event=="mdl":
            judge.observe(o.lift_frame(d,contacts,judge.active_lb))
        elif event in ("hrp","plk"):
            judge.observe(o.floor_frame(d,contacts))
        elif event=="sdc":
            f = o.shuttle_frame(d,contacts,self.bells_placed)
            if f.bells_home and self.was_holding_bells and f.two_bells and self.last_gripped_bell_speed<=.35:
                self.bells_placed = True
            if f.two_bells and not f.bells_home:
                self.bells_placed = False
            self.was_holding_bells = f.two_bells
            self.last_gripped_bell_speed = max(abs(d.joint("aft_bell_"+s+"_free").qvel[2]) for s in ("left","right"))
            judge.observe(f)
        else:
            rx,ry = d.xpos[self.robot.torso,:2]-ORIGINS["run"]
            if judge.phase=="ready":
                if self.robot.upright(d) and -1.<=rx<=0. and abs(ry)<=judge.half_width:
                    judge.start(self.run_signal,float(rx),float(ry))
                    self.starts[event] = now
                    if now>self.run_signal:
                        judge.observe(now,float(rx),float(ry),external_support=bool(contacts[3]))
            else:
                judge.observe(now,float(rx),float(ry),external_support=bool(contacts[3]))
                if judge.phase not in ("outbound","return"):
                    self._finish_event(event,judge.finish_seconds,now,judge.phase)
            return
        if judge.phase not in ("setup","complete"):
            self.starts.setdefault(event,now)
        if judge.phase=="complete":
            reason = "attempts_closed" if event=="mdl" else judge.reason
            self._finish_event(event,judge.raw,now,reason)

    def event_state(self):
        if self.stage=="preparation":
            return DRILLS[self.prep_exercise]
        return self.judges[self.stage].phase if self.stage in self.judges else self.stage

    def scorecard(self):
        result = scorecard({e:row["raw"] for e,row in self.records.items()},**self.profile)
        for event,row in result["events"].items():
            row["status"] = ("finished" if row["raw"] is not None else "dnf") if event in self.records else (
                "in_progress" if event in self.starts else "setup_incomplete" if event in self.arrivals else "unreached")
            row.update(self.records.get(event,{}))
        result["events"]["mdl"].update(attempts=list(self.judges["mdl"].attempts),safety_stops=list(self.judges["mdl"].safety_stops))
        result["events"]["sdc"]["legs"] = list(self.judges["sdc"].visited)
        result["events"]["plk"]["warning_s"] = self.judges["plk"].warning
        result["events"]["run"]["progress_m"] = self.judges["run"].distance_m
        on_time = administration_on_time(self.prep_started,self.run_signal)
        eligible = self.returned and self.equipment_returned and result["total"] is not None and on_time is True
        result.update(evaluation="instruction",rules_revision=RULES_REVISION,sensor_profile=PROFILE,
                      returned=self.returned,complete=bool(eligible),equipment_returned=self.equipment_returned,
                      normalized=result["normalized"] if eligible else None,
                      current_stage=self.stage,stage_state=self.event_state(),ended=self.reason,elapsed_s=float(self.data.time),
                      arrivals_s=self.arrivals.copy(),event_starts_s=self.starts.copy(),transition_log=list(self.transitions),
                      prep_started_s=self.prep_started,prep_completed=list(self.drill_log),
                      deadlift_warmup_started_s=self.warmup_started,run_signal_s=self.run_signal,administration_on_time=on_time,
                      closest_to_current_station_m=self.closest,max_displacement_from_entrance_m=self.max_displacement)
        return result
