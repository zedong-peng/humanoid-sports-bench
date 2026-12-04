"""Marine PFT raw outcomes and score lookup, independent of policy and simulator."""
import csv
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
import math
from pathlib import Path
from .run_course import OutAndBack

COURSE_M = 3 * 1609.344
HALFWAY_M = COURSE_M / 2
START_Y = -7.0
GATE_HALF_WIDTH_M = 3.0
AGE_STARTS = (17, 21, 26, 31, 36, 41, 46, 51)


@cache
def score_table():
    packaged = files("sports_bench").joinpath("data/usmc_pft.csv")
    source = Path(__file__).resolve().parents[2] / "standards/tables/usmc_pft.csv"
    table = {}
    with (packaged if packaged.is_file() else source).open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = row["event"], row["sex"], row["age_group"]
            table.setdefault(key, []).append((int(row["raw"]), int(row["points"]),
                                              row["table"], int(row["pdf_page"])))
    return table


def event_score(event, raw, sex="M", age=30):
    """Best published threshold achieved, retaining the source cell and missing data."""
    if sex not in ("M", "F") or type(age) is not int or age < 17:
        raise ValueError("PFT requires a published sex and age profile")
    lower = max(a for a in AGE_STARTS if a <= age)
    group = f"{lower}-{lower+4}" if lower != 17 else "17-20"
    if lower == 51:
        group = "51+"
    rows = score_table()[event, "all" if event == "plank" else sex,
                         "all" if event == "plank" else group]
    if raw is None:
        return dict(raw=None, points=None, met_minimum=None, threshold=None,
                    table=rows[0][2], pdf_page=None)
    if isinstance(raw, bool) or not math.isfinite(raw) or raw < 0:
        raise ValueError("Raw performance must be finite and nonnegative")
    if event in ("pushup", "pullup") and int(raw) != raw:
        raise ValueError("Repetition counts must be integers")
    faster = event.startswith(("run", "row"))
    if faster and raw == 0:
        raise ValueError("A completed route needs a positive finish time")
    measured = math.floor(raw + .5) if event == "plank" else raw
    eligible = [row for row in rows if (measured <= row[0] if faster else measured >= row[0])]
    if eligible:
        # Among equal points, preserve the closest threshold actually achieved.
        threshold, pts, table, page = max(eligible, key=lambda r: (r[1], -abs(measured-r[0])))
        return dict(raw=raw, points=pts, met_minimum=True, threshold=threshold,
                    table=table, pdf_page=page)
    minimum = max(rows) if faster else min(rows)
    return dict(raw=raw, points=0, met_minimum=False, threshold=None,
                table=minimum[2], pdf_page=minimum[3])


def session_score(upper, reps, plank_seconds, run_seconds, *, sex="M", age=30):
    if upper not in ("pullup", "pushup"):
        raise ValueError("Declare the upper-body event before the session")
    events = {name: event_score(name, raw, sex, age) for name, raw in
              ((upper, reps), ("plank", plank_seconds), ("run3mi", run_seconds))}
    points = [row["points"] for row in events.values()]
    total = None if None in points else sum(points)
    failed_event = any(row["met_minimum"] is False for row in events.values())
    grade = "incomplete"
    if total is not None:
        grade = "failed"
        if not failed_event and total >= 150:
            grade = "first" if total >= 235 else "second" if total >= 200 else "third"
    return dict(upper=upper, events=events, total=total, classification=grade,
                normalized=None if total is None else total / 3,
                failed_observed_event=failed_event)


def select_sessions(pull, push):
    """Select one predeclared session without borrowing core or run outcomes."""
    if (pull["upper"], push["upper"]) != ("pullup", "pushup"):
        raise ValueError("Supply one session of each declared upper-body choice")
    candidates = [item for item in (pull,push) if item["events"][item["upper"]]["points"] is not None]
    if len(candidates) != 2:
        return None
    def rank(item):
        total = item["total"]
        return item["events"][item["upper"]]["points"], -1 if total is None else total
    return max(candidates, key=rank)


class ThreeMileRun(OutAndBack):
    """Marine course with the three-mile turning point and gate placement."""
    def __init__(self):
        super().__init__(COURSE_M, START_Y, GATE_HALF_WIDTH_M)


@dataclass(frozen=True)
class Form:
    """An independent observer supplies physical measurements for one instant."""
    time: float
    floor: frozenset[str]
    toe_contacts: int
    other_support: bool
    elbow_degrees: float       # Lesser anatomical angle of the two arms.
    shoulder_above_elbow: float  # Larger vertical difference, both sides (m).
    body_error: float          # Greatest lateral departure of hip/knees from the shoulder–ankle line.
    face_down: bool
    foot_gap: float            # Distance between medial foot surfaces (m).
    leg_load_fraction: float
    forearm_position: bool
    plank_width: bool
    both_grips: bool
    still: bool
    chin_clearance: float
    chin_contact: bool
    knees_above_waist: bool
    swinging: bool

    @property
    def straight(self):
        return self.face_down and self.body_error <= .075

    @property
    def extended(self):
        return self.elbow_degrees >= 165.

    @property
    def valid_plank(self):
        return (self.floor == PLANK_SUPPORT and self.toe_contacts == 2
                and self.straight and self.plank_width and self.forearm_position
                and not self.other_support)

    @property
    def push_start(self):
        return (self.floor == PUSH_SUPPORT and not self.other_support and self.extended
                and self.straight and self.foot_gap <= .3048)


PUSH_SUPPORT = frozenset(("left_hand", "right_hand", "left_foot", "right_foot"))
PLANK_SUPPORT = PUSH_SUPPORT | {"left_forearm", "right_forearm"}


class FloorOrBar:
    """One untimed pull-up set, two-minute push-up set, or uninterrupted plank."""
    def __init__(self, event):
        if event not in ("pullup", "pushup", "plank"):
            raise ValueError("Unsupported station")
        self.event = event
        self.raw = 0
        self.started = self.ended = self.last_time = None
        self.reason = None
        self.deep = self.bent = self.bad = self.rest = False
        self.chest_since = self.quiet_since = None

    def finish(self, now, reason):
        self.ended, self.reason = now, reason

    def _pull(self, f):
        if not f.both_grips or f.floor or f.other_support:
            self.finish(f.time, "lost_grip_or_external_support")
            return
        if f.elbow_degrees < 155 or f.chin_clearance > 0:
            self.bent = True
        if self.bent:
            self.deep |= f.chin_clearance > 0
            self.bad |= f.knees_above_waist or f.swinging or f.chin_contact
            if f.extended and f.chin_clearance <= 0:
                if self.deep and not self.bad:
                    self.raw += 1
                self.bent = self.bad = self.deep = False

    def _push(self, f):
        if f.time - self.started > 120. + 1e-8:
            self.finish(self.started+120., "time_limit")
            return
        if (f.other_support or not PUSH_SUPPORT <= f.floor or f.floor - PUSH_SUPPORT - {"chest"}
                or f.foot_gap > .3048):
            self.finish(f.time, "lost_support_or_rest_on_floor")
            return
        deep = f.shoulder_above_elbow <= .005
        if "chest" in f.floor:
            if self.chest_since is None:
                self.chest_since = f.time
            if not deep or f.time-self.chest_since > .30:
                self.finish(f.time, "rest_on_chest")
                return
        else:
            self.chest_since = None

        if f.extended and not f.straight and not self.bent:
            self.rest = True
            if f.leg_load_fraction > .5:
                self.finish(f.time, "leg_supported_rest")
            self.quiet_since = None
            return
        if self.rest:
            if f.push_start:
                if self.quiet_since is None:
                    self.quiet_since = f.time
                if f.time-self.quiet_since >= .1:
                    self.rest = False
            else:
                self.quiet_since = None
            return
        if f.elbow_degrees < 155 or deep:
            self.bent = True
        if self.bent:
            self.deep |= deep
            self.bad |= not f.straight
            if f.extended:
                if self.deep and not self.bad:
                    self.raw += 1
                elif self.raw < 10:
                    self.finish(f.time, "first_ten_retest")
                self.bent = self.deep = self.bad = False
        if f.time >= self.started + 120. and self.ended is None:
            self.finish(self.started+120., "time_limit")

    def observe(self, f):
        if self.ended is not None:
            return
        if self.last_time is not None and f.time <= self.last_time:
            raise ValueError("Station samples must advance the clock")
        self.last_time = f.time
        if self.started is None:
            if self.event == "pullup":
                ready = (f.both_grips and f.extended and not f.floor and not f.other_support
                         and f.still and not f.knees_above_waist and not f.chin_contact
                         and f.chin_clearance < 0)
                if not ready:
                    self.quiet_since = None
                    return
                if self.quiet_since is None:
                    self.quiet_since = f.time
                ready = f.time-self.quiet_since >= .2
            elif self.event == "plank":
                ready = f.valid_plank
            else:
                ready = f.push_start
            if ready:
                self.started = f.time
            return
        if self.event == "pullup":
            self._pull(f)
        elif self.event == "pushup":
            self._push(f)
        elif not f.valid_plank:
            self.raw = min(225., f.time-self.started)
            self.finish(f.time, "lost_plank_form")
        else:
            self.raw = min(225., f.time-self.started)
            if self.raw >= 225.:
                self.finish(f.time, "maximum")

    def record(self):
        return dict(event=self.event, raw=self.raw, start_s=self.started,
                    end_s=self.ended, reason=self.reason)
