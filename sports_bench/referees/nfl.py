"""Event-local NFL measurements. Coordinates are in metres along the marked course."""
from dataclasses import dataclass
import math

YARD = .9144
INCH = .0254
LB = .45359237
LOAD_KG = 225 * LB
FIVE = 5 * YARD
ORDER = ("vertical", "broad_jump", "forty", "cone", "shuttle", "bench")


@dataclass(frozen=True)
class Sample:
    t: float
    torso: tuple                       # Forward, lateral, height in the station frame
    feet: tuple                        # Left and right ankle xy
    toes: tuple                        # Front x of each shoe
    heels: tuple                       # Rear x of each shoe
    soles: tuple                       # Left and right floor support
    hands: tuple                       # Left and right fingertip xyz
    hand_floor: tuple                  # Loaded palm/jaw contacts on the floor
    fall: bool = False                 # Non-hand, non-shoe floor contact
    standing_reach: tuple = (False, False)
    vane: tuple = (None, None)          # Highest touched instrument vane per hand, metres
    bench_support: bool = False        # Butt, upper back and both feet supported
    grips: bool = False                # Two opposed jaw pads on each side of the shaft
    bar_racked: bool = True
    bar_on_chest: bool = False
    locked: bool = False
    load_kg: float = 0.
    standing_tip_z: tuple = (None, None)  # Flat-footed pre-jump observation in metres
    sole_clearance: tuple | None = None  # Lowest collision surface above the floor on each shoe, metres
    bar_on_one_hook: bool = False      # One loaded rack hook can support part of the 225 lb load
    other_fixture_contact: bool = False


def crossed(a, b, x):
    return (a < x <= b) or (a > x >= b)


def crossing_time(prev, curr, x):
    p, q = prev.torso[0], curr.torso[0]
    return prev.t + (curr.t - prev.t) * (x - p) / (q - p)


def touched(f, x, y=0., radius=.42, *, hand=None):
    sides = (0, 1) if hand is None else (hand,)
    return any(f.hand_floor[i] and abs(f.hands[i][0]-x) <= .13 and abs(f.hands[i][1]-y) <= radius
               for i in sides)


class RunningDrill:
    def __init__(self, event):
        self.event, self.state = event, "setup"
        self.previous = self.started = self.anchor = None
        self.raw = self.reason = None
        self.leg = 0
        self.side = 0
        self.start_hand = None
        self.armed = None

    def observe(self, f):
        if self.state in ("complete", "dnf"):
            return
        prev = self.previous
        self.previous = f
        x, y, _ = f.torso
        if self.state == "setup":
            # A still three-point start. The shuttle straddles the middle yard line.
            if self.event == "shuttle":
                feet = sorted(a[0] for a in f.feet)
                valid = feet[0] < 0 < feet[1] and abs(x) <= .45
            else:
                valid = max(f.toes) <= .05 and -.8 <= x <= .15
            ready = (valid and abs(y) <= .7 and all(f.soles) and sum(f.hand_floor) == 1
                     and touched(f, 0., radius=.75) and not f.fall)
            if not ready:
                self.armed = None
            elif self.armed is None or math.dist(f.torso, self.anchor) > .025:
                self.armed, self.anchor = f.t, f.torso
            elif f.t-self.armed >= .20:
                self.state, self.anchor = "set", f.torso
                if self.event == "shuttle":
                    self.start_hand = f.hand_floor.index(True)
                    self.side = 1 if f.feet[self.start_hand][0] > 0 else -1
            return
        if f.fall:
            self.state, self.reason = "dnf", "fallen"
            return
        if self.state == "set":
            # Placing the other hand before departure requires setting up again.
            if all(f.hand_floor):
                self.state, self.armed = "setup", None
                return
            # Departure starts the event timer. It is independent of the entrance clock.
            if self.event != "shuttle" and abs(y) > .8:
                self.state, self.reason = "dnf", "left_start"
                return
            if not any(f.hand_floor) or math.dist(f.torso, self.anchor) > .035:
                self.started, self.state = prev.t, "running"
            return
        if self.event == "forty":
            if abs(y) > 1.22:
                self.state, self.reason = "dnf", "left_lane"
            elif prev.torso[0] < 40*YARD <= x:
                self.raw, self.state = crossing_time(prev, f, 40*YARD) - self.started, "complete"
        elif self.event == "shuttle":
            if abs(y) > 1.22:
                self.state, self.reason = "dnf", "left_lane"
            elif self.leg == 0 and touched(f, self.side*FIVE, hand=self.start_hand):
                self.leg = 1
            elif self.leg == 1 and touched(f, -self.side*FIVE, hand=1-self.start_hand):
                self.leg = 2
            elif self.leg == 2 and self.side*prev.torso[0] < 0 <= self.side*x:
                self.raw, self.state = crossing_time(prev, f, 0.) - self.started, "complete"
        else:
            self._cone(prev, f)

    def _cone(self, prev, f):
        x, y, _ = f.torso
        px, py = prev.torso[:2]
        if x < -1.3 or x > FIVE+1.5 or y < -1.5 or y > FIVE+1.5:
            self.state, self.reason = "dnf", "outside_course"
            return
        # Each directed gate includes the correct side of the cone. Checking the
        # touch-only outward leg would allow a runner to skip the far-cone weave.
        if self.leg == 0 and touched(f, FIVE):
            self.leg = 1
        elif self.leg == 1 and touched(f, 0.):
            self.leg = 2
        elif self.leg == 2 and px < FIVE <= x and -.95 <= y <= -.08:
            self.leg = 3
        elif self.leg == 3 and py < .65 <= y and FIVE+.08 <= x <= FIVE+1.2:
            self.leg = 4
        elif self.leg == 4 and py < FIVE <= y and FIVE-1.2 <= x <= FIVE-.08:
            self.leg = 5
        elif self.leg == 5 and px < FIVE <= x and FIVE+.08 <= y <= FIVE+1.2:
            self.leg = 6
        elif self.leg == 6 and py > FIVE >= y and FIVE+.08 <= x <= FIVE+1.2:
            self.leg = 7
        elif self.leg == 7 and py > 0 >= y and FIVE+.08 <= x <= FIVE+1.2:
            self.leg = 8
        elif self.leg == 8 and px > 0 >= x and -1.1 <= y <= .2:
            self.raw, self.state = crossing_time(prev, f, 0.) - self.started, "complete"


class JumpDrill:
    def __init__(self, event):
        self.event, self.state = event, "setup"
        self.raw = self.reason = self.anchor = self.first_release = None
        self.reach = [None, None]
        self.peak = [None, None]
        self.landed_at = self.landing_feet = None
        self.heels = None
        self.last_sole_support = [None, None]

    def fail(self, reason):
        self.state, self.reason = "dnf", reason

    def observe(self, f):
        if self.state in ("dnf", "complete"):
            return
        # A brief loss of solver normal force can occur while a sole remains on turf.
        # Require geometric clearance as well as no loaded floor contact to declare liftoff.
        lifted = tuple(not contact and (f.sole_clearance is None or f.sole_clearance[i] > .005)
                       for i, contact in enumerate(f.soles))
        inside = abs(f.torso[1]) <= .65 and -.95 <= f.torso[0] <= .35
        if self.state == "setup":
            if not (inside and all(f.soles) and not f.fall and not f.other_fixture_contact and not any(f.hand_floor)):
                return
            if self.event == "vertical":
                for i in range(2):
                    if f.standing_reach[i] and f.standing_tip_z[i] is not None:
                        self.reach[i] = max(self.reach[i] or 0., f.standing_tip_z[i])
                if not any(v is not None for v in self.reach):
                    return
            elif max(f.toes) > .015 or max(f.toes) < -.18:
                return
            self.state, self.anchor = "set", f.feet
            return
        if f.other_fixture_contact:
            self.fail("fixture_support")
            return
        if f.fall or any(f.hand_floor):
            self.fail("extra_ground_support")
            return
        if self.state == "set":
            if all(f.soles) and max(math.dist(a,b) for a,b in zip(self.anchor,f.feet)) > .07:
                self.fail("approach_step")
                return
            if self.event == "vertical" and all(f.soles):
                for i, tip in enumerate(f.standing_tip_z):
                    if f.standing_reach[i] and tip is not None:
                        self.reach[i] = max(self.reach[i] or 0., tip)
            if any(lifted):
                if self.first_release is None:
                    self.first_release = f.t
                if f.t-self.first_release > .06:
                    self.fail("staggered_takeoff")
                    return
                if all(lifted):
                    self.state = "airborne"
            elif self.first_release is not None and all(f.soles):
                self.fail("approach_step")
            return
        if self.state == "airborne":
            if not any(f.soles):
                for i, vane in enumerate(f.vane):
                    if vane is not None and self.reach[i] is not None:
                        self.peak[i] = max(self.peak[i] or vane, vane)
                return
            self.landed_at = f.t
            self.landing_feet = list(f.feet)
            self.heels = [heel for heel, on in zip(f.heels, f.soles) if on]
            self.state = "landed"
        if self.state == "landed":
            if self.event == "vertical":
                gains = [v-r for v,r in zip(self.peak,self.reach) if v is not None and r is not None and v>r]
                if gains:
                    self.raw, self.state = round(max(gains)/INCH*2)/2, "complete"
                else:
                    self.fail("no_vane_above_standing_reach")
                return
            if any(math.dist(a,b) > .09 for a,b in zip(self.landing_feet,f.feet)) or abs(f.torso[1]) > .8:
                self.fail("landing_step")
                return
            self.heels.extend(heel for heel,on in zip(f.heels,f.soles) if on)
            for i, on in enumerate(f.soles):
                if on:
                    self.last_sole_support[i] = f.t
            # Near-zero normal force on one MuJoCo step can occur with the shoe still on turf.
            unsupported = any(not on and (lifted[i] or self.last_sole_support[i] is None
                              or f.t-self.last_sole_support[i] > .020) for i,on in enumerate(f.soles))
            if f.t-self.landed_at > .06 and unsupported:
                self.fail("unstable_landing")
            elif f.t-self.landed_at >= .50 and all(f.soles):
                if min(self.heels) <= 0:
                    self.fail("behind_line")
                else:
                    self.raw, self.state = math.floor(min(self.heels)/INCH + 1e-7), "complete"


class BenchDrill:
    def __init__(self):
        self.state = "setup"
        self.raw = self.reason = None
        self.down = False

    def observe(self, f):
        if self.state in ("complete", "dnf"):
            return
        correct_load = math.isclose(f.load_kg, LOAD_KG, abs_tol=.002)
        if self.state == "setup":
            if (correct_load and f.bench_support and f.grips and f.locked
                    and not (f.bar_racked or f.bar_on_one_hook)):
                self.state, self.raw = "pressing", 0
            return
        if f.bar_racked:
            self.state = "complete"
        elif not (f.bench_support and f.grips and correct_load):
            self.state, self.reason = "dnf", "lost_support_or_grip"
        elif f.bar_on_one_hook:
            self.down = False
        elif f.bar_on_chest:
            self.down = True
        elif self.down and f.locked:
            self.raw += 1
            self.down = False


def judge_for(event):
    if event in ("forty", "shuttle", "cone"):
        return RunningDrill(event)
    if event in ("vertical", "broad_jump"):
        return JumpDrill(event)
    if event == "bench":
        return BenchDrill()
    raise ValueError(event)
