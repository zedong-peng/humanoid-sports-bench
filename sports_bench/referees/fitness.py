"""Frozen human distributions and the three-suite instruction index."""
from bisect import bisect_left, bisect_right
import csv
from functools import cache
from importlib.resources import files
from itertools import accumulate
import math
from pathlib import Path

MAIN_SUITES = ("nfl", "aft", "nba")
NBA_INDEX_YEAR = 2026
NBA_EVENTS = ("standing_vertical_leap","max_vertical_leap","lane_agility_time",
              "modified_lane_agility_time","three_quarter_sprint")


def _histograms(filename, draft_year=None):
    path = files("sports_bench").joinpath("data").joinpath(filename)
    if not path.is_file():
        path = Path(__file__).resolve().parents[2] / "standards/tables" / filename
    rows = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if draft_year is not None and int(row["draft_year"]) != draft_year:
                continue
            values, counts, _ = rows.setdefault(row["event"], ([], [], row["better"]))
            values.append(float(row["raw"]))
            counts.append(int(row["count"]))
    return {event: (values, [0, *accumulate(counts)], better) for event, (values, counts, better) in rows.items()}


@cache
def nfl_histograms():
    return _histograms("nfl_combine.csv")


@cache
def nba_histograms(draft_year=NBA_INDEX_YEAR):
    if type(draft_year) is not int or not 2000 <= draft_year <= NBA_INDEX_YEAR:
        raise ValueError("Select a published NBA draft year from 2000 through 2026")
    return _histograms("nba_combine.csv",draft_year)


def _midrank(event, raw, histogram):
    if isinstance(raw, bool) or not math.isfinite(raw) or raw < 0:
        raise ValueError("A measured combine result must be finite and nonnegative")
    values, cumulative, better = histogram
    if (event == "bench" and not float(raw).is_integer()) or (better == "lower" and raw == 0):
        raise ValueError("Invalid repetition count or elapsed time")
    left = cumulative[bisect_left(values, raw)]
    right = cumulative[bisect_right(values, raw)]
    total = cumulative[-1]
    worse = left if better == "higher" else total - right
    return 100.0 * (worse + (right - left) / 2) / total


def nfl_percentile(event, raw):
    """Mid-rank of a valid raw measurement in the event's native units."""
    return _midrank(event,raw,nfl_histograms()[event])


def nba_percentile(event, raw, *, draft_year=NBA_INDEX_YEAR):
    """Mid-rank within one NBA draft year. A missing drill has no comparison population."""
    if event not in NBA_EVENTS:
        raise ValueError("Unknown NBA athletic drill")
    group = nba_histograms(draft_year).get(event)
    return None if group is None else _midrank(event,raw,group)


def main_index(results):
    """Combine only complete entrance-to-return results for one policy and sensor configuration."""
    accepted = {}
    identity = None
    for suite in MAIN_SUITES:
        result = results.get(suite)
        if result is None:
            continue
        if (result.get("evaluation") != "instruction" or result.get("returned") is not True
                or result.get("complete") is not True):
            continue
        version = tuple(result.get(key) for key in ("robot", "controller", "sensor_profile"))
        if not all(isinstance(field, str) and field for field in version):
            raise ValueError("Eligible results need robot, controller and sensor profile revisions")
        if identity is not None and version != identity:
            raise ValueError("The main index requires the same robot, controller and sensor profile")
        value = result["normalized"]
        if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 100:
            raise ValueError("Invalid normalized suite score")
        accepted[suite], identity = value, version
    n = len(accepted)
    return {"coverage": n, "required": len(MAIN_SUITES), "suites": accepted,
            "index": sum(accepted.values()) / len(MAIN_SUITES) if n == len(MAIN_SUITES) else None}
