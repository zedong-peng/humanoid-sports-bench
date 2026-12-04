"""Army event rulings. Frames contain independent physical observations and elapsed seconds."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class LiftFrame:
    t: float
    lb: int
    ready: bool
    grasp: bool
    grounded: bool
    locked: bool
    height: float
    descent_speed: float
    feet: tuple
    safety: str | None = None


class Deadlift:
    def __init__(self):
        self.phase = "setup"
        self.reps = 0
        self.attempts = []
        self.safety_stops = []
        self.active_lb = self.last_ground = self.highest = None
        self.previous_descent = 0.
        self.foot_anchor = None
        self.release_required = False
        self.moving = False
        self.raw = None

    def _end(self, f, reason, successful=False):
        self.attempts.append({"lb":self.active_lb,"reps":self.reps,"success":successful,
                              "reason":reason,"end_s":f.t})
        self.raw = max(self.raw or 0, self.active_lb if successful else 0)
        self.phase = "complete" if len(self.attempts)==2 else "setup"
        self.release_required = True
        self.active_lb = None

    def observe(self, f):
        if self.phase == "complete":
            return
        if self.release_required:
            self.release_required = f.grasp
            return
        if self.phase == "setup":
            if not (f.ready and f.grounded and f.grasp and f.safety is None):
                return
            if self.attempts:
                first = self.attempts[0]
                if first["success"] and f.lb <= first["lb"] or not first["success"] and f.lb > first["lb"]:
                    return
            self.active_lb, self.foot_anchor = f.lb, f.feet
            self.reps, self.moving, self.phase = 0,False,"lift"
            self.last_ground,self.highest,self.previous_descent = f.t,f.height,0.
            return
        if f.lb != self.active_lb or not f.grasp:
            self._end(f,"released_or_changed_bar")
            return
        safety = f.safety
        if max(math.dist(a,b) for a,b in zip(f.feet,self.foot_anchor))>.06:
            safety = "foot_step"
        if safety:
            if self.reps==0:
                self.safety_stops.append({"lb":f.lb,"reason":safety,"time_s":f.t})
                self.phase,self.active_lb,self.release_required = "setup",None,True
            else:
                self._end(f,safety)
            return
        if self.phase == "lift":
            self.moving |= not f.grounded
            self.highest = max(self.highest,f.height)
            if not f.grounded and f.locked:
                self.phase = "lower"
            elif self.moving and (f.grounded or self.highest-f.height > .06):
                self._end(f,"lowered_before_lockout")
            elif self.reps and not self.moving and f.t-self.last_ground>1.:
                self._end(f,"rest_on_ground")
        elif f.grounded:
            if max(f.descent_speed, self.previous_descent) > .55:
                self._end(f,"dropped_bar")
            else:
                self.reps += 1
                if self.reps == 3:
                    self._end(f,"three_repetitions",True)
                else:
                    self.phase,self.moving,self.last_ground,self.highest = "lift",False,f.t,f.height
        self.previous_descent = f.descent_speed

    def decline_second(self):
        if self.phase == "setup" and self.attempts:
            self.phase = "complete"


@dataclass(frozen=True)
class FloorFrame:
    t: float
    toes: bool
    feet_width_ok: bool
    hands: bool
    hands_under_shoulders: bool
    bottom: bool                # Chest, front of hips and both thighs on ground, face down.
    aligned: bool
    extended: bool
    arms_t: bool
    forehead_down: bool         # Face points toward the floor.
    knee_ground: bool
    forearms: bool
    plank_shape: bool           # Hand gap, triangle and elbows under shoulders.
    forbidden_plank: bool
    hands_feet: tuple           # Four ground landmarks for detecting sliding.
    trunk: tuple
    bottom_contacts: frozenset = frozenset()
    outside_support: bool = False
    shoe_support: tuple | None = None
    shoe_clearance: tuple | None = None
    prone_clearance: tuple | None = None
    flat_hands_inside_shoulders: bool = False

    @property
    def hrp_bottom(self):
        return (self.bottom and self.hands and self.hands_under_shoulders and self.toes
                and self.feet_width_ok and self.flat_hands_inside_shoulders)

    @property
    def supported_plank(self):
        return self.toes and self.hands and self.forearms and not self.forbidden_plank and not self.outside_support


class HandRelease:
    def __init__(self):
        self.phase = "setup"
        self.started = self.ended = self.reason = None
        self.raw = None
        self.bad = False
        self.ground_since = self.first_bottom = self.last_motion = self.bottom_anchor = None
        self.ground_release_seen = self.arms_out = False
        self.first_departure = None
        self.last_foot_contact = [None, None]

    def finish(self,t,reason):
        self.phase,self.ended,self.reason = "complete",t,reason

    def feet_on_ground(self,f):
        if f.shoe_support is None or f.shoe_clearance is None:
            return f.toes
        for i,(loaded,clearance) in enumerate(zip(f.shoe_support,f.shoe_clearance)):
            if loaded:
                self.last_foot_contact[i] = f.t
            elif clearance > .0005 or f.t-self.last_foot_contact[i] > .010+1e-9:
                return False
        return True

    def observe(self,f):
        if self.phase=="complete":
            return
        if self.phase=="setup":
            if f.hrp_bottom and f.forehead_down and not f.outside_support:
                self.phase,self.started,self.ground_since,self.raw = "push",f.t,f.t,0
                self.last_foot_contact = [f.t, f.t]
            return
        if f.t-self.started > 120.+1e-9:
            self.finish(self.started+120.,"two_minutes")
            return
        if not self.feet_on_ground(f) or f.outside_support:
            self.finish(f.t,"lost_foot_or_external_support")
            return
        self.bad |= not f.feet_width_ok or not f.forehead_down
        if self.phase=="push":
            if f.bottom:
                self.first_departure = None
                if self.last_motion=="rising":
                    # A partial ascent earns nothing. Start a fresh cycle from a legal bottom.
                    self.bad,self.ground_since,self.last_motion = False,f.t,None
                if f.t-self.ground_since>1.:
                    self.finish(f.t,"rested_on_ground")
                elif f.arms_t and not self.arms_out:
                    if self.ground_release_seen:
                        self.finish(f.t,"repeated_arm_release")
                    self.ground_release_seen = True
                self.arms_out = f.arms_t
                return
            self.ground_release_seen = self.arms_out = False
            self.bad |= not f.aligned or not f.hands
            if f.bottom_contacts:
                if f.prone_clearance is None:
                    self.bad |= self.last_motion=="rising"
                elif max(f.prone_clearance)>.0005:
                    if self.first_departure is None:
                        self.first_departure = f.t
                    self.bad |= f.t-self.first_departure>.15
            if f.extended and f.aligned and f.hands:
                self.phase = "front_rest"
            self.last_motion = "rising"
        elif self.phase=="front_rest":
            if not f.hands or (f.knee_ground and not f.bottom) or (f.extended and not f.aligned):
                self.finish(f.t,"lost_front_rest")
                return
            self.bad |= not f.aligned
            if not f.extended or f.bottom:
                self.phase = "lower"
        if self.phase=="lower":
            if f.bottom_contacts and self.first_bottom is None:
                self.first_bottom = f.t
            if not f.bottom:
                self.bad |= not f.aligned
                if f.extended:
                    self.phase,self.bad,self.first_bottom = "front_rest",False,None
                return
            if self.first_bottom is not None and f.t-self.first_bottom > .15:
                self.bad = True
            self.phase,self.ground_since,self.bottom_anchor = "release",f.t,f.trunk
        if self.phase in ("release","return"):
            if not f.bottom:
                # A partial arm release earns no repetition. A new ascent can start immediately.
                self.phase,self.bad,self.first_bottom = "push",not f.aligned,None
                return
            self.bad |= math.dist(f.trunk,self.bottom_anchor)>.04
            if f.t-self.ground_since>2.:
                self.finish(f.t,"rested_during_release")
            elif self.phase=="release" and f.arms_t:
                self.phase = "return"
            elif self.phase=="return" and f.hrp_bottom and not f.arms_t:
                self.raw += int(not self.bad)
                self.ground_release_seen,self.arms_out = True,False
                self.phase,self.bad,self.ground_since = "push",False,f.t
                self.first_bottom,self.last_motion = None,None
        if f.t-self.started >= 120.-1e-9 and self.phase!="complete":
            self.finish(self.started+120.,"two_minutes")


class Plank:
    def __init__(self):
        self.phase = "setup"
        self.started = self.ended = self.raw = self.reason = None
        self.anchor = self.warning = None
        self.recovered = False

    def observe(self,f):
        if self.phase == "complete":
            return
        good = f.aligned and f.feet_width_ok and f.plank_shape and f.forehead_down
        if self.phase=="setup":
            if f.supported_plank and good:
                self.phase,self.started,self.anchor = "holding",f.t,f.hands_feet
            return
        if not f.supported_plank:
            self.ended,self.reason = f.t,"lost_support"
        else:
            slipped = max(math.dist(a,b) for a,b in zip(f.hands_feet,self.anchor))>.04
            if not good or slipped:
                if self.warning is None:
                    self.warning = f.t
                elif self.recovered or f.t-self.warning>=1.:
                    self.ended,self.reason = f.t,"uncorrected_or_repeated_form_error"
            elif self.warning is not None:
                self.recovered = True
        if self.ended is not None:
            self.phase,self.raw = "complete",self.ended-self.started


@dataclass(frozen=True)
class ShuttleFrame:
    t: float
    x: float                    # Torso in the course frame, metres from the start.
    in_lane: bool
    prone_start: bool
    foot_touch: bool
    hand_touch: bool
    sled_min_x: float
    sled_max_x: float
    two_handles: bool
    facing_x: float
    lateral_form: bool
    facing_y: float
    two_bells: bool
    bells_upright_at_sides: bool
    bells_home: bool
    placed_bells: bool


class SprintDragCarry:
    legs = ("sprint_out","sprint_back","drag_out","drag_back","lateral_out","lateral_back",
            "carry_out","carry_back","replace_bells","last_sprint_out","last_sprint_back")

    def __init__(self):
        self.phase = "setup"
        self.started = self.raw = self.reason = self.ended = None
        self.leg = 0
        self.direction = 0
        self.illegal_leg = False
        self.progress = self.unsupported_distance = 0.
        self.far_hand = self.far_foot = False
        self.previous = None
        self.visited = []

    def _valid_leg(self,position,form_ok,at_start):
        # Count new course distance travelled out of form, independent of sampling speed.
        progress = min(25.,max(0.,position if self.phase.endswith("_out") else 25.-position))
        if progress>self.progress:
            if not form_ok:
                self.unsupported_distance += progress-self.progress
            self.progress = progress
        if self.unsupported_distance>.02:
            self.illegal_leg = True
        if self.illegal_leg and at_start:
            self.illegal_leg = False
            self.progress = self.unsupported_distance = 0.
        return not self.illegal_leg

    def observe(self,f):
        if self.phase=="complete":
            return
        if self.phase=="setup":
            if f.prone_start and f.in_lane and f.x<=0:
                self.phase,self.started,self.previous = self.legs[0],f.t,f
            return
        prev,self.previous = self.previous,f
        crossed_home = prev.x>=0 and f.x<=0 and f.x<prev.x
        if not f.in_lane:
            self.phase,self.reason,self.ended = "complete","left_lane",f.t
            return
        if f.x<23.5:
            self.far_hand = self.far_foot = False
        else:
            self.far_hand |= f.hand_touch
            self.far_foot |= f.foot_touch
        if self.phase in ("sprint_out","last_sprint_out"):
            passed = self.far_foot and self.far_hand
        elif self.phase in ("sprint_back","last_sprint_back"):
            passed = crossed_home
        elif self.phase in ("drag_out","drag_back"):
            outward = self.phase=="drag_out"
            direction = 1 if outward else -1
            backed = f.facing_x*direction < -.5
            at_start = f.sled_max_x<=0 if outward else f.sled_min_x>=25.
            center = (f.sled_min_x+f.sled_max_x)/2
            if not self._valid_leg(center,f.two_handles and backed,at_start):
                return
            passed = f.two_handles and backed and (f.sled_min_x>=25. if outward else f.sled_max_x<=0)
        elif self.phase in ("lateral_out","lateral_back"):
            if self.direction==0 and f.lateral_form:
                self.direction = 1 if f.facing_y>0 else -1
            at_start = f.x<=0 if self.phase=="lateral_out" else f.x>=25.
            if not self._valid_leg(f.x,f.lateral_form and f.facing_y*self.direction>=.7,at_start):
                return
            passed = (self.far_foot and self.far_hand) if self.phase=="lateral_out" else crossed_home
            passed &= f.lateral_form and self.direction*f.facing_y>=.7
        elif self.phase in ("carry_out","carry_back"):
            at_start = f.x<=0 if self.phase=="carry_out" else f.x>=25.
            if not self._valid_leg(f.x,f.two_bells and f.bells_upright_at_sides,at_start):
                return
            passed = f.two_bells and f.bells_upright_at_sides and (f.foot_touch if self.phase=="carry_out" else crossed_home)
        else:
            passed = f.bells_home and f.placed_bells
        if passed:
            self.visited.append({"leg":self.phase,"time_s":f.t})
            self.progress = self.unsupported_distance = 0.
            self.far_hand = self.far_foot = False
            self.leg += 1
            if self.leg == len(self.legs):
                at = prev.t + (f.t-prev.t)*prev.x/(prev.x-f.x)
                self.phase,self.raw,self.ended,self.reason = "complete",at-self.started,at,"finished"
            else:
                self.phase = self.legs[self.leg]
