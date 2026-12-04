"""Judges for the NBA Draft Combine's five published athletic performances."""
from dataclasses import replace
import math

from .nfl import INCH, JumpDrill

FT = 12 * INCH
LANE = 16 * FT
KEY = 19 * FT
SPRINT = 75 * FT
APPROACH = 15 * FT
ORDER = ("standing_vertical_leap", "max_vertical_leap", "lane_agility_time",
         "three_quarter_sprint", "modified_lane_agility_time")
CORNERS = ((0.,0.),(-KEY,0.),(-KEY,LANE),(0.,LANE),(0.,0.),
           (0.,LANE),(-KEY,LANE),(-KEY,0.),(0.,0.))


def measured_reach(f):
    if (all(f.soles) and all(f.standing_reach) and not f.fall and not f.other_fixture_contact
            and not any(f.hand_floor) and all(v is not None for v in f.standing_tip_z)):
        return max(f.standing_tip_z)
    return None


class NoStepJump(JumpDrill):
    def __init__(self):
        super().__init__("vertical")
        self.standing_m = None

    def observe(self, f):
        if self.state in ("setup","set"):
            height = measured_reach(f)
            if height is not None and abs(f.torso[1])<=.65 and -.95<=f.torso[0]<=.35:
                self.standing_m = max(height,self.standing_m or 0.)
            if self.standing_m is None:
                return
            # Both hands are compared with the same highest flat-footed fingertip.
            f = replace(f,standing_reach=(True,True),standing_tip_z=(self.standing_m,)*2)
        super().observe(f)


class MaxJump:
    def __init__(self,standing_m):
        self.standing_m = standing_m
        self.state = "setup"
        self.peak = self.raw = self.reason = None
        self.anchor = None
        self.raised = [False,False]
        self.stepped = False

    def observe(self,f):
        if self.state in ("complete","dnf"):
            return
        x,y = f.torso[:2]
        if self.standing_m is None:
            self.standing_m = measured_reach(f)
            return
        in_arc = x>=-.15 and math.hypot(x,y)<=APPROACH+.08
        if self.state=="setup":
            if in_arc and all(f.soles) and not f.fall and not f.other_fixture_contact and not any(f.hand_floor):
                self.state,self.anchor = "approach",list(f.feet)
            return
        if f.other_fixture_contact:
            self.state,self.reason = "dnf","fixture_support"
            return
        if f.fall or any(f.hand_floor):
            self.state,self.reason = "dnf","extra_support"
            return
        if self.state=="approach":
            if not in_arc:
                self.state,self.reason = "dnf","outside_15_ft_approach"
                return
            for i,on in enumerate(f.soles):
                if not on:
                    self.raised[i] |= f.sole_clearance is None or f.sole_clearance[i]>.005
                elif self.raised[i]:
                    self.stepped |= math.dist(self.anchor[i],f.feet[i])>.07
                    self.anchor[i],self.raised[i] = f.feet[i],False
        airborne = not any(f.soles) and (f.sole_clearance is None or min(f.sole_clearance)>.005)
        if airborne and self.stepped:
            hits = [v for v in f.vane if v is not None]
            if hits:
                self.peak = max([self.peak or 0.,*hits])
            # A running stride near the rack can be airborne with both hands below standing reach.
            reaching = any(z is not None and z>=self.standing_m for z in f.standing_tip_z)
            if hits or (math.hypot(x,y)<.72 and reaching):
                self.state = "jump"
        if self.state=="jump" and any(f.soles):
            gain = (self.peak or 0.)-self.standing_m
            if gain<=0:
                self.state,self.reason = "dnf","no_gain_over_standing_reach"
            else:
                self.state,self.raw = "complete",round(gain/INCH*2)/2


def gate_time(previous,current,axis,line):
    a,b = previous.torso[axis],current.torso[axis]
    return previous.t+(current.t-previous.t)*(line-a)/(b-a)


class CourtRun:
    """Local court coordinates and timing. The reactive cue is rendered by the arena."""
    def __init__(self,event, *, cue_side=1, cue_delay=1.):
        self.event,self.side,self.delay = event,cue_side,cue_delay
        self.state = "setup"
        self.raw = self.reason = self.previous = self.anchor = None
        self.armed = self.started = self.cue_at = None
        self.leg = 0
        self.gates = []

    def end(self,state,reason,at):
        self.state,self.reason = state,reason
        if state=="complete":
            self.raw = at-self.started

    def observe(self,f,facing,feet_uncrossed=True):
        if self.state in ("dnf","complete"):
            return
        prev,self.previous = self.previous,f
        x,y = f.torso[:2]
        sprint = self.event=="three_quarter_sprint"
        shuttle = self.event=="modified_lane_agility_time"
        if self.state=="setup":
            if shuttle:
                sides = sorted(foot[1] for foot in f.feet)
                ready = abs(x)<.65 and abs(y)<.25 and sides[0]<0<sides[1]
            elif sprint:
                ready = -.65<=x<0 and abs(y)<LANE/2 and -1.<=max(f.toes)<=.035
            else:
                ready = 0<=x<.57 and abs(y)<.50 and facing[0]<-.65
            if not ready or not all(f.soles) or f.fall or any(f.hand_floor):
                self.armed = None
            elif self.armed is None or math.dist((x,y),self.anchor)>.025:
                self.armed,self.anchor = f.t,(x,y)
            elif f.t-self.armed>=.20:
                self.state = "set"
                if shuttle:
                    self.cue_at = f.t+self.delay
            return
        if f.fall or any(f.hand_floor):
            self.end("dnf","extra_ground_support",f.t)
            return
        if self.state=="set":
            if shuttle:
                if f.t<self.cue_at:
                    if math.dist((x,y),self.anchor)>.10:
                        self.end("dnf","moved_before_light",f.t)
                    return
                self.state,self.started = "running",self.cue_at
            else:
                direction = 1 if sprint else -1
                if direction*x<0 or direction*prev.torso[0]>0 or x==prev.torso[0]:
                    return
                self.state,self.started = "running",gate_time(prev,f,0,0.)
        if sprint:
            if abs(y)>LANE/2+.1:
                self.end("dnf","outside_sprint_strip",f.t)
            elif prev.torso[0]<SPRINT<=x:
                self.end("complete","finished",gate_time(prev,f,0,SPRINT))
        elif shuttle:
            if abs(x)>1.25:
                self.end("dnf","outside_shuttle_strip",f.t)
                return
            if self.leg<2:
                side = self.side if self.leg==0 else -self.side
                positions = [foot[1] for foot,on in zip(f.feet,f.soles) if on]
                if self.leg==0 and any(-side*u>=LANE/2 for u in positions):
                    self.end("dnf","wrong_first_light",f.t)
                elif any(side*u>=LANE/2 for u in positions):
                    self.leg += 1
                    self.gates.append(f.t)
            elif self.side*prev.torso[1]<0<=self.side*y:
                self.end("complete","finished",gate_time(prev,f,1,0.))
        else:
            self._lane(f,prev,facing,feet_uncrossed)

    def _lane(self,f,prev,facing,uncrossed):
        a,b = CORNERS[self.leg:self.leg+2]
        axis = int(a[0]==b[0])
        cross = 1-axis
        direction = 1 if b[axis]>a[axis] else -1
        pos = f.torso
        if abs(pos[cross]-b[cross])>.70:
            self.end("dnf","cut_or_left_lane_interval",f.t)
            return
        length = abs(b[axis]-a[axis])
        progress = (pos[axis]-a[axis])*direction
        if .35<progress<length-.35 and (facing[0]>-.65 or (axis==1 and not uncrossed)):
            self.end("dnf","wrong_facing_or_crossover",f.t)
            return
        if (prev.torso[axis]-b[axis])*direction<0<=(pos[axis]-b[axis])*direction:
            at = gate_time(prev,f,axis,b[axis])
            self.gates.append(at)
            self.leg += 1
            if self.leg==len(CORNERS)-1:
                self.end("complete","finished",at)
