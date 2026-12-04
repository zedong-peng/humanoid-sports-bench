"""Collect field instruction results from archived entrance evaluator outputs."""
import argparse
import hashlib
import json
import math
from pathlib import Path

CONTROLLERS = ("groot17", "pi05", "pd")
SUITES = {
    "nfl": ("forty", "bench", "vertical", "broad_jump", "cone", "shuttle"),
    "aft": ("mdl", "hrp", "sdc", "plk", "run"),
    "nba": ("standing_vertical_leap", "max_vertical_leap", "lane_agility_time",
            "three_quarter_sprint", "modified_lane_agility_time"),
}
ENVIRONMENTS = {"nfl": "EmbodiedGym-NFLCombine-v0", "aft": "EmbodiedGym-ArmyAFT-v0",
                "nba": "EmbodiedGym-NBADraftCombine-v0"}
RECORDS = {
    ("nfl", "groot17"): "nfl-groot30.json",
    ("nfl", "pi05"): "nfl-pi05.json",
    ("nfl", "pd"): "nfl-pd.json",
    ("aft", "groot17"): "aft-groot.json",
    ("aft", "pi05"): "aft-pi05.json",
    ("aft", "pd"): "aft-pd.json",
    ("nba", "groot17"): "nba-groot30.json",
    ("nba", "pi05"): "nba-pi05.json",
    ("nba", "pd"): "nba-pd.json",
}


def collect(folder, suites=("nfl", "aft")):
    rows = []
    sessions = {}
    for suite in suites:
        events = SUITES[suite]
        suite_sessions = {}
        event_rows = {event: {} for event in events}
        comparison = None
        for controller in CONTROLLERS:
            path = folder / RECORDS[suite, controller]
            payload = path.read_bytes()
            episode = json.loads(payload)
            card = episode["scorecard"]
            kind = episode["record_type"]
            if (episode["gymnasium_id"] != ENVIRONMENTS[suite] or card["controller"] != controller
                    or episode["reset_count"] != 1 or card["evaluation"] != "instruction"
                    or set(card["events"]) != set(events)
                    or kind not in {"finished_evaluation", "observation_window"}):
                raise ValueError(f"Unexpected episode or event set in {path}")
            scene = episode["scene_sha256"]
            profile = (scene, card["robot"], card["sensor_profile"], episode["seed"])
            if comparison is not None and profile != comparison:
                raise ValueError(f"Inconsistent {suite} profile, seed or venue in {path}")
            comparison = profile
            censored = kind == "observation_window"
            if censored and (card["ended"] is not None or episode["observation_limit_s"] is None
                             or not math.isclose(card["elapsed_s"], episode["observation_limit_s"], abs_tol=.021)):
                raise ValueError(f"Invalid observation window in {path}")
            suite_sessions[controller] = {
                "record": path.name, "record_sha256": hashlib.sha256(payload).hexdigest(),
                "scene_sha256": scene, "rules": card["rules_revision"], "controller": controller,
                "robot": card["robot"], "sensor_profile": card["sensor_profile"],
                "sensor_streams": episode["controller"]["streams_actually_read"],
                "elapsed_s": card["elapsed_s"], "outcome": kind, "termination": card["ended"],
                "observation_limit_s": episode["observation_limit_s"], "arrivals_s": card["arrivals_s"],
                "suite_normalized": card["normalized"], "raw_total": card.get("total"),
            }
            if suite == "nba":
                suite_sessions[controller].update(warmup_started_s=card["warmup_started_s"],
                                                  warmup_residence_s=card["warmup_residence_s"],
                                                  closest_to_current_station_m=card["closest_to_current_station_m"],
                                                  max_displacement_from_entrance_m=card["max_displacement_from_entrance_m"])
            for event, result in card["events"].items():
                score = result["points" if suite == "aft" else "percentile"]
                if result["status"] == "unreached" and (result["raw"] is not None or score is not None):
                    raise ValueError(f"Found a result before arriving at {event} in {path}")
                event_rows[event][controller] = {
                    "status": result["status"], "raw": result["raw"], "unit": result["unit"],
                    "score": score,
                    "observation_cutoff": censored and result["status"] in
                        {"unreached", "setup_incomplete", "in_progress"},
                    "arrival_s": card["arrivals_s"].get(event),
                }
        sessions[suite] = suite_sessions
        rows.extend({"suite": suite, "event": event, "controllers": scores}
                    for event, scores in event_rows.items())
    return {
        "evaluation": "instruction", "sessions": sessions, "events": rows,
        "not_applicable": {
            "viral": "The released ball-task policy accepts images and robot state, with no task-instruction input.",
            "lucky": "The released walker accepts a velocity command. Its gym adapter supplies a waypoint.",
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=Path("notes/2026-12-02-dex3/baselines"))
    parser.add_argument("--suite", choices=SUITES, action="append", help="Repeat to combine suites. Defaults to NFL and Army.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(collect(args.records, args.suite or ("nfl", "aft")), indent=2, allow_nan=False) + "\n")
