"""Official five-event AFT score-table lookup for the June 2025 scoring edition."""
import csv
from functools import cache
from importlib.resources import files
import math
from numbers import Real
from pathlib import Path
from .run_course import OutAndBack

ORDER = ("mdl", "hrp", "sdc", "plk", "run")
UNITS = {"mdl":"lb", "hrp":"reps", "sdc":"s", "plk":"s", "run":"s"}
AGE_STARTS = (17,22,27,32,37,42,47,52,57,62)
RUN_M = 2 * 1609.344
RUN_HALF_WIDTH_M = 3.


class TwoMileRun(OutAndBack):
    """ATP §2-78 allows walking and pauses and terminates a departure from the course."""
    def __init__(self):
        super().__init__(RUN_M, 0., RUN_HALF_WIDTH_M, stay_on_course=True)


def administration_on_time(preparation_started, run_started):
    """ATP §2-34 measures first Bend and Reach to the start command of the run."""
    if preparation_started is None or run_started is None:
        return None
    if not all(map(math.isfinite, (preparation_started, run_started))) or run_started < preparation_started:
        raise ValueError("Expected finite ordered preparation and run start times")
    return run_started - preparation_started <= 7200.


@cache
def thresholds():
    table = files("sports_bench").joinpath("data").joinpath("aft_scores.csv")
    if not table.is_file():
        table = Path(__file__).resolve().parents[2] / "standards/tables/aft_scores.csv"
    groups = {}
    with table.open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f):
            for age in AGE_STARTS:
                printed = row[str(age)]
                if not printed:
                    continue
                if ":" in printed:
                    minutes, seconds = map(int,printed.split(":"))
                    value = 60*minutes + seconds
                else:
                    value = int(printed)
                group = groups.setdefault((row["event"],row["sex"],age), [])
                group.append((int(row["points"]),value,int(row["pdf_page"])))
    return groups


def event_score(event, raw, *, age, sex, standard="general"):
    """Return the strongest achieved published threshold, with its PDF page and raw units."""
    if event not in ORDER or standard not in ("general","combat") or sex not in ("M","F"):
        raise ValueError("Unknown Army event, scoring standard or sex column")
    if type(age) is not int or age < AGE_STARTS[0]:
        raise ValueError("The Army table begins at age 17")
    band = max(lower for lower in AGE_STARTS if lower <= age)
    scale = "M" if standard=="combat" else sex
    group = thresholds()[event,scale,band]
    card = {"event":event,"raw":raw,"unit":UNITS[event],"age_column":band,
            "scale_column":"M|C" if scale=="M" else "F","standard":standard,
            "points":None,"meets_minimum":None,"threshold":None,"pdf_page":None}
    if raw is None:
        return card
    if isinstance(raw,bool) or not isinstance(raw,Real) or not math.isfinite(raw) or raw < 0:
        raise ValueError("A measured Army result must be finite and nonnegative")
    if event=="hrp" and raw!=int(raw):
        raise ValueError("Hand-release push-up counts must be integers")
    if event in ("sdc","run") and raw==0:
        raise ValueError("A finished course needs a positive time")
    faster = event in ("sdc","run")
    # The chart has blanks, uneven time increments, and sub-60 scores. A
    # between-cell performance earns the highest threshold it actually meets.
    achieved = [cell for cell in group if (raw <= cell[1] if faster else raw >= cell[1])]
    if achieved:
        points,threshold,page = max(achieved,key=lambda cell:cell[0])
    else:
        points,threshold,page = 0,None,min(group,key=lambda cell:cell[0])[2]
    card.update(points=points,meets_minimum=points>=60,threshold=threshold,pdf_page=page)
    return card


def scorecard(measurements, *, age, sex, standard="general"):
    """Score final raw observations. An absent measurement cannot yield an official total."""
    if set(measurements)-set(ORDER):
        raise ValueError("Unknown event in the AFT card")
    events = {name:event_score(name,measurements.get(name),age=age,sex=sex,standard=standard) for name in ORDER}
    points = [card["points"] for card in events.values()]
    complete = all(value is not None for value in points)
    total = sum(points) if complete else None
    passing_total = 350 if standard=="combat" else 300
    return {"edition":"2025-06-01","age":age,"sex":sex,"standard":standard,"events":events,
            "minimum_event_points":60,"minimum_total":passing_total,"total":total,
            "pass":(min(points)>=60 and total>=passing_total) if complete else None,
            "points_out_of":500,"normalized":total/5 if complete else None}
