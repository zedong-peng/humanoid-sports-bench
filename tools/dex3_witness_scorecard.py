"""Rebuild the unranked stock-hand witness tables from versioned station records."""
import argparse
import hashlib
import json
from pathlib import Path

from sports_bench.gym.dex3 import PROFILE
from sports_bench.referees.aft import event_score
from sports_bench.referees.fitness import NBA_INDEX_YEAR, nba_histograms, nba_percentile, nfl_percentile
from sports_bench.referees.nba import ORDER as NBA_EVENTS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECORDS = ROOT / "notes/2026-12-02-dex3"
STATIONS = (
    ("nfl", "forty", "forty.json", "raw_s", "s"),
    ("nfl", "bench", "bench-hook.json", "raw_reps", "reps"),
    ("nfl", "vertical", "vertical.json", "raw_in", "in"),
    ("nfl", "broad_jump", "broad.json", "raw_in", "in"),
    ("nfl", "cone", "cone.json", "raw_s", "s"),
    ("nfl", "shuttle", "shuttle.json", "raw_s", "s"),
    ("aft", "mdl", "mdl-neutral.json", "raw_lb", "lb"),
    ("aft", "hrp", "hrp-full-cycle.json", "raw", "reps"),
    ("aft", "sdc", "sdc-course.json", "raw_s", "s"),
    ("aft", "plk", "plank.json", "raw_s", "s"),
    ("aft", "run", "two-mile.json", "raw_s", "s"),
)


def summarize(folder):
    scenes = {}
    rows = []
    for suite, event, filename, key, unit in STATIONS:
        path = folder / "stations" / filename
        record = json.loads(path.read_bytes())
        if not record["evaluation"].startswith("unranked_station"):
            raise ValueError(f"Expected an unranked physical station trial at {path}")
        scene = record["scene_sha256"]
        if scene != scenes.setdefault(suite, scene) or not record["rules_revision"].endswith("dex3-1"):
            raise ValueError(f"Inconsistent hardware or venue at {path}")
        raw = record[key]
        if suite == "aft":
            score = event_score(event, raw, age=30, sex="M")["points"]
            credit = raw is not None and raw > 0
            if event == "hrp" and credit:
                credit = record["initial_geometry"]["admitted"]
        else:
            credit = record["state"] == "complete" and raw is not None
            score = nfl_percentile(event, raw) if credit else None
        rows.append(dict(suite=suite, event=event, raw=raw, unit=unit,
                         reference_score=score, score_unit="points" if suite=="aft" else "percentile",
                         reachability="reachable" if credit else "undetermined",
                         record=f"stations/{filename}", record_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         referee_revision=record["rules_revision"]))
    return dict(robot=PROFILE, evaluation="unranked_station_witnesses", age=30, sex="M",
                aft_standard="general", scenes=scenes, demonstrated=sum(row["reachability"]=="reachable" for row in rows),
                total=len(rows), stations=rows)


def summarize_nba(folder):
    records = (("standing-verified.json", "raw_in", "in"),
               ("approach-verified.json", "raw_in", "in"),
               ("lane-centered.json", "raw_s", "s"),
               ("sprint-amp.json", "raw_s", "s"),
               ("shuttle-three.json", "raw_s", "s"))
    rows = []
    scene = reference = None
    for event, (name, key, unit) in zip(NBA_EVENTS, records, strict=True):
        path = folder / "nba" / name
        payload = path.read_bytes()
        record = json.loads(payload)
        checksum = hashlib.sha256(payload).hexdigest()
        if (not record["evaluation"].startswith("unranked_station") or record.get("event", record.get("task")) != event
                or (scene is not None and record["scene_sha256"] != scene)
                or not record["rules_revision"].endswith("dex3-1")):
            raise ValueError(f"Mismatched event, venue or robot in {path}")
        scene = record["scene_sha256"]
        if event in NBA_EVENTS[:2]:
            admitted = record["initial_geometry"]["admitted"] and not record["disallowed_fixture_contacts"]
            if event == NBA_EVENTS[0]:
                reference = checksum
            elif record["standing_trial_sha256"] != reference or record["single_foot_step"] is None:
                raise ValueError("Maximum vertical needs an observed approach and the same standing-reach trial")
        elif event == NBA_EVENTS[2]:
            admitted = len(record["measured_gates"]) == 8
        elif event == NBA_EVENTS[3]:
            admitted = bool(record["flight_starts_s"])
        else:
            trials = record["trials"]
            times = [trial["raw"] for trial in trials if trial["status"] == "complete"]
            admitted = (record["reset_count"] == 1 and len(trials) == 3 and bool(times)
                        and record[key] == min(times))
        raw = record[key]
        if raw is None or not admitted or (event != NBA_EVENTS[-1] and record["state"] != "complete"):
            raise ValueError(f"Incomplete physical witness in {path}")
        values, cumulative, _ = nba_histograms()[event]
        rows.append(dict(event=event, raw=raw, unit=unit, percentile=nba_percentile(event, raw),
                         player_count=cumulative[-1], player_min=values[0], player_max=values[-1],
                         record="nba/" + name, record_sha256=checksum, referee_revision=record["rules_revision"]))
    return dict(evaluation="unranked_station_witnesses", robot=PROFILE, suite="nba", cohort_year=NBA_INDEX_YEAR,
                scene_sha256=scene, demonstrated=len(rows), total=len(NBA_EVENTS), stations=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    parser.add_argument("--nba", action="store_true", help="Rebuild the five-station NBA table")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    table = summarize_nba(args.records) if args.nba else summarize(args.records)
    args.output.write_text(json.dumps(table, indent=2, allow_nan=False) + "\n")
