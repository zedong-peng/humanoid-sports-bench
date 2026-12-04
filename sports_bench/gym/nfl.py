"""Instruction-only, single-reset NFL Combine with a private instrumented referee."""
import math

import mujoco
import numpy as np

from ..referees.fitness import nfl_percentile
from ..referees.nfl import ORDER, Sample, judge_for
from .field_session import FieldSession
from .dex3 import HandContacts
from .factory_sensors import CHANNELS, PROFILE
from .nfl_venue import ENTRANCE, ORIGINS, VANES, VANE_BASE, venue_xml
from ..referees.nfl import INCH

INSTRUCTION = ("Complete the NFL Combine from the entrance: measure your standing reach and vertical jump at the yellow "
               "vanes, do a standing broad jump at the orange line, run the white 40-yard lane, complete the orange "
               "three-cone L drill and blue 5-10-5 shuttle, then bench the 225-pound bar for repetitions on the "
               "second day, rack it and return to the entrance.")
# Start day one at Indianapolis 13:00. The published workload places bench on the following day.
NEXT_DAY_S = 11*3600
RULES_REVISION = "nfl-2026.9-dex3-1"
STATION_RADIUS = 1.2
UNITS = {"vertical":"in", "broad_jump":"in", "forty":"s", "cone":"s", "shuttle":"s", "bench":"reps"}


class Instrumentation:
    def __init__(self, model, robot, *, origins=ORIGINS, vane_base=VANE_BASE, vanes=VANES, bench=True):
        self.robot, self.model, self.origins = robot, model, origins
        self.feet = []
        self.hands = [HandContacts(model,s) for s in ("left","right")]
        self.jaws = [sorted(h.all) for h in self.hands]
        self.jaw_geoms = {g:i for i,h in enumerate(self.hands) for g in h.all}
        self.tip_geoms = {g:i for i,h in enumerate(self.hands) for g in h.tips}
        self.grip_sites = [model.site(f"c1/{side}_grip").id for side in ("left","right")]
        for side in ("left", "right"):
            self.feet.append([model.geom(f"c1/{side}_foot{i}_collision").id for i in range(1,8)])
        self.robot_geoms = {i for i in range(model.ngeom) if model.body(model.geom_bodyid[i]).name.startswith("c1/")}
        self.vanes = {model.geom(f"vane_mark_{i}").id: vane_base+i*.5*INCH for i in range(vanes)}
        self.floor = model.geom("floor").id
        self.pad = model.geom("nfl_bench_pad").id if bench else None
        self.upper_back = {model.geom("c1/torso_collision"+str(n)).id for n in (1,2)}
        self.seat = model.geom("c1/pelvis_collision").id
        self.hooks = {model.geom(f"nfl_hook_{s}").id for s in (-1,1)} if bench else set()
        self.shaft = model.geom("nfl_shaft").id if bench else None
        self.bar = model.body("nfl_bar").id if bench else None
        self.force = np.zeros(6)
        self.shoulders, self.elbows, self.wrists = (
            [model.body(f"c1/{s}_{part}_link").id for s in ("left","right")]
            for part in ("shoulder_pitch","elbow","wrist_yaw"))
        self.knees = [model.joint(f"c1/{s}_knee_joint").qposadr[0] for s in ("left","right")]

    def sample(self, data, event):
        origin = np.array((*self.origins[event], 0.))
        # Use the capsule support extent along the directed course instead of the ankle origin.
        feet, toes, heels, clearance = [], [], [], []
        for group in self.feet:
            centers = data.geom_xpos[group]
            radius, half = self.model.geom_size[group,:2].T
            extent = radius + half*abs(data.geom_xmat[group,2])
            bottom = centers[:,2] - radius - half * np.abs(data.geom_xmat[group,8])
            clearance.append(float(bottom.min()))
            feet.append(tuple(centers[:,:2].mean(axis=0)-origin[:2]))
            toes.append(float((centers[:,0]+extent).max()-origin[0]))
            heels.append(float((centers[:,0]-extent).min()-origin[0]))
        palms = [tuple(p-origin) for p in data.site_xpos[self.grip_sites]]
        tips = [hand.top(data) for hand in self.hands] if event in ("vertical", "standing_vertical_leap","max_vertical_leap") else [0.,0.]
        level_feet = all(data.xmat[self.model.geom_bodyid[group[0]],8] >= math.cos(math.radians(8.))
                         for group in self.feet)
        soles, hand_floor, vane_hits = [False]*2, [False]*2, [None]*2
        grasp, bench_parts = set(), set()
        loaded_hooks = set()
        chest = fall = other_fixture_contact = False
        for k, contact in enumerate(data.contact):
            if contact.efc_address < 0:
                continue
            mujoco.mj_contactForce(self.model,data,k,self.force)
            if self.force[0] <= .02:
                continue
            a,b = map(int,contact.geom)
            if self.shaft in (a,b):
                loaded_hooks.update(self.hooks.intersection((a,b)))
            if (a in self.robot_geoms) == (b in self.robot_geoms):
                continue
            body, surface = (a,b) if a in self.robot_geoms else (b,a)
            if surface!=self.floor and not (surface in self.vanes and body in self.tip_geoms):
                other_fixture_contact = True
            if surface == self.floor:
                if body in self.feet[0] or body in self.feet[1]:
                    soles[int(body in self.feet[1])] = True
                elif body in self.jaw_geoms or "hand" in self.model.geom(body).name:
                    side = int("right_" in self.model.geom(body).name.removeprefix("c1/").split("jaw")[0])
                    hand_floor[side] = True
                else:
                    fall = True
            elif surface in self.vanes and body in self.tip_geoms:
                side = self.tip_geoms[body]
                vane_hits[side] = max(vane_hits[side] or 0.,self.vanes[surface])
            elif surface == self.shaft:
                if body in self.jaw_geoms:
                    grasp.add(body)
                if self.model.geom_bodyid[body] == self.robot.torso and "torso_collision" in self.model.geom(body).name:
                    chest = True
            elif surface == self.pad:
                bench_parts.add(body)
        shoulders,elbows,wrists = (data.xpos[ids] for ids in (self.shoulders,self.elbows,self.wrists))
        upper, lower = elbows-shoulders, wrists-elbows
        up_n = np.maximum(np.linalg.norm(upper,axis=1),1e-8)
        lo_n = np.maximum(np.linalg.norm(lower,axis=1),1e-8)
        straight = np.sum(upper*lower,axis=1)/(up_n*lo_n) >= math.cos(math.radians(16))
        ready = (straight & level_feet & (upper[:,2]/up_n >= .91) & (lower[:,2]/lo_n >= .91)
                 & (max(abs(data.qpos[self.knees])) <= .22)
                 & (data.xmat[self.robot.pelvis,8] >= .94))
        supine = data.xmat[self.robot.torso,6] >= .65
        supported = self.supported_on_bench(bench_parts,soles,supine)
        locked = all(straight) and min(wrists[:,2]-shoulders[:,2]) > .2
        return Sample(float(data.time),tuple(data.xpos[self.robot.torso]-origin),tuple(feet),tuple(toes),
                      tuple(heels),tuple(soles),tuple(palms),tuple(hand_floor),fall,
                      tuple(ready),tuple(vane_hits),bool(supported),all(h.holds(grasp) for h in self.hands),bool(self.hooks) and loaded_hooks==self.hooks,chest,
                      bool(locked),float(self.model.body_subtreemass[self.bar]) if self.bar is not None else 0.,tuple(tips),tuple(clearance),
                      bar_on_one_hook=len(loaded_hooks)==1,other_fixture_contact=other_fixture_contact)

    def supported_on_bench(self, pad_contacts, soles, supine):
        return bool(supine and all(soles) and self.seat in pad_contacts and self.upper_back & pad_contacts)


class NFLCombine(FieldSession):
    def __init__(self, *, channels=CHANNELS, max_seconds=36*3600):
        super().__init__(venue_xml(),channels,max_seconds,INSTRUCTION,ENTRANCE)
        self.instruments = Instrumentation(self.model,self.robot)

    def _begin_session(self):
        self.stage = 0
        self.judge = judge_for(ORDER[0])
        self.results, self.arrivals = {}, {}
        self.attempts = {event: [] for event in ORDER}
        self.bar_returned = None
        self.returned, self.finished, self.reason = False,False,None
        self.closest = math.dist(ENTRANCE,ORIGINS[ORDER[0]])
        self.max_displacement = 0.

    def _next_event(self, xy):
        self.stage += 1
        if self.stage < len(ORDER):
            event = ORDER[self.stage]
            self.judge = judge_for(event)
            self.closest = math.dist(xy, ORIGINS[event])
        else:
            self.closest = math.dist(xy, ENTRANCE)

    def _record_attempt(self, event):
        valid = self.judge.state == "complete"
        raw = self.judge.raw
        attempt = {"status": self.judge.state, "raw": raw, "unit": UNITS[event],
                   "percentile": nfl_percentile(event, raw) if valid else 0.,
                   "reason": self.judge.reason, "end_s": float(self.data.time)}
        self.attempts[event].append(attempt)
        # The 40 is timed twice. A legal finish always outranks an abandoned attempt.
        if event != "forty" or event not in self.results:
            self.results[event] = attempt
        elif valid and (self.results[event]["status"] != "complete" or raw < self.results[event]["raw"]):
            self.results[event] = attempt

    def _referee(self):
        xy = self.data.xpos[self.robot.pelvis,:2]
        self.max_displacement = max(self.max_displacement, math.dist(xy, ENTRANCE))
        if self.stage == len(ORDER):
            distance = math.dist(xy, ENTRANCE)
            self.closest = min(self.closest, distance)
            if distance < .55 and self.robot.upright(self.data):
                self.bar_returned = self.instruments.sample(self.data, "bench").bar_racked
                self.returned, self.finished = True, True
                self.reason = "returned" if self.bar_returned else "bar_off_rack_at_exit"
            return
        event = ORDER[self.stage]
        distance = math.dist(xy, ORIGINS[event])
        self.closest = min(self.closest, distance)
        if event == "bench" and self.data.time < NEXT_DAY_S:
            return
        if distance <= STATION_RADIUS:
            self.arrivals.setdefault(event, float(self.data.time))
        if event not in self.arrivals:
            return
        # Walking to the following station can scratch a setup or decline the optional second dash.
        destination = ORIGINS[ORDER[self.stage+1]] if self.stage+1 < len(ORDER) else ENTRANCE
        if (self.judge.state in ("setup", "set") and distance > STATION_RADIUS
                and math.dist(xy, destination) < .55):
            self.results.setdefault(event, {"status": "scratched", "raw": None, "unit": UNITS[event],
                                           "percentile": None, "reason": "left_for_next_station",
                                           "end_s": float(self.data.time)})
            self._next_event(xy)
            return
        self.judge.observe(self.instruments.sample(self.data, event))
        if self.judge.state in ("dnf", "complete"):
            self._record_attempt(event)
            if event == "forty" and len(self.attempts[event]) == 1:
                self.judge = judge_for(event)
            else:
                self._next_event(xy)

    def scorecard(self):
        events = {}
        for e in ORDER:
            if e in self.results:
                events[e] = self.results[e].copy()
            else:
                started = (self.stage < len(ORDER) and e == ORDER[self.stage] and e in self.arrivals
                           and self.judge.state not in ("set","setup"))
                status = "dnf" if started and self.finished else "setup_incomplete" if e in self.arrivals else "unreached"
                events[e] = {"status":status, "raw":None,"unit":UNITS[e],"percentile":0. if status=="dnf" else None}
            events[e]["attempts"] = [a.copy() for a in self.attempts[e]]
        complete = bool(self.returned and self.bar_returned and all(e["percentile"] is not None for e in events.values()))
        return {"evaluation":"instruction","rules_revision":RULES_REVISION,"sensor_profile":PROFILE,"returned":self.returned,
                "bar_returned_on_both_hooks":self.bar_returned,
                "complete":complete,"normalized":sum(e["percentile"] for e in events.values())/len(ORDER) if complete else None,
                "elapsed_s":float(self.data.time),"ended":self.reason,"arrivals_s":self.arrivals.copy(),"events":events,
                "current_stage":ORDER[self.stage] if self.stage < len(ORDER) else "return",
                "closest_to_current_station_m":self.closest,"max_displacement_from_entrance_m":self.max_displacement}
