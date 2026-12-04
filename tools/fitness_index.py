"""Report original event outcomes and the fixed three-suite index from archived entrance records."""
import argparse
import hashlib
import json
from pathlib import Path

from sports_bench.referees.aft import ORDER as AFT_EVENTS
from sports_bench.referees.fitness import MAIN_SUITES, main_index
from sports_bench.referees.nba import ORDER as NBA_EVENTS
from sports_bench.referees.nfl import ORDER as NFL_EVENTS


FIELDS = {"nfl": ("EmbodiedGym-NFLCombine-v0", NFL_EVENTS),
          "aft": ("EmbodiedGym-ArmyAFT-v0", AFT_EVENTS),
          "nba": ("EmbodiedGym-NBADraftCombine-v0", NBA_EVENTS)}

CONTROLLERS = ("groot17", "pi05", "pd")
DEFAULT_RECORDS = {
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
NOT_APPLICABLE = {
    "viral": "The released ball-task policy accepts images and robot state, with no task-instruction input.",
    "lucky": "The released walker accepts a velocity command. Its gym adapter supplies a waypoint.",
}


def report(paths):
    cards, origins = {}, {}
    profile = None
    for suite, path in paths.items():
        payload = path.read_bytes()
        record = json.loads(payload)
        card = record["scorecard"]
        gym_id, order = FIELDS[suite]
        # NFL archives before multi-suite registration had a rules revision but no Gymnasium ID.
        registered = record.get("gymnasium_id") == gym_id
        legacy = suite == "nfl" and "gymnasium_id" not in record and card["rules_revision"].startswith("nfl-")
        if not (registered or legacy) or set(card["events"]) != set(order):
            raise ValueError(f"{path}: event card belongs to a different suite")
        if card["evaluation"] != "instruction" or record["reset_count"] != 1:
            raise ValueError(f"{path}: expected an instruction-only single-reset session")
        details = record["controller"]
        worker = details.get("worker", {})
        identity = {"robot": card["robot"], "controller": card["controller"], "sensor_profile": card["sensor_profile"],
                    "streams": details["streams_actually_read"], "worker_sha256": details.get("worker_source_sha256"),
                    "checkpoint_sha256": worker.get(
                        "checkpoint_sha256", worker.get("weights_manifest_sha256", details.get("weights"))
                    ),
                    "lower_body_sha256": details.get("homie")}
        if profile is not None and profile != identity:
            raise ValueError(f"{path}: robot, policy weights, worker or sensor configuration differs")
        profile = identity
        kind = record.get("record_type", "finished_evaluation")
        if kind not in {"finished_evaluation", "observation_window"}:
            raise ValueError(f"{path}: unknown record_type {kind!r}")
        if kind == "observation_window" and card["complete"]:
            raise ValueError(f"{path}: an observation window cannot provide a final suite score")
        cards[suite] = card
        origins[suite] = {"record": path.name, "sha256": hashlib.sha256(payload).hexdigest(),
                          "scene_sha256": record.get("scene_sha256"),
                          "rules_revision": card["rules_revision"], "seed": record["seed"],
                          "record_type": kind, "elapsed_s": card["elapsed_s"], "end": card["ended"],
                          "arrivals_s": card["arrivals_s"],
                          "events": {key: {k: card["events"][key][k] for k in ("status", "raw", "unit")}
                                     for key in order},
                          "returned": card["returned"], "normalized": card["normalized"]}
        if suite == "aft":
            origins[suite].update(total=card["total"], out_of=card["points_out_of"], passed=card["pass"])
    return {"controller_profile": profile, "records": origins, **main_index(cards)}


def report_directory(folder, controllers=CONTROLLERS):
    """Aggregate the unified three-suite main index across archived controllers on one embodiment."""
    folder = Path(folder)
    entries, scenes = {}, {}
    embodiment = None
    for name in controllers:
        paths = {suite: folder / DEFAULT_RECORDS[suite, name] for suite in MAIN_SUITES}
        entry = report(paths)
        profile = entry["controller_profile"]
        pair = (profile["robot"], profile["sensor_profile"])
        if embodiment is not None and pair != embodiment:
            raise ValueError(f"{name}: robot or sensor_profile differs from other controllers")
        embodiment = pair
        for suite in MAIN_SUITES:
            scene = entry["records"][suite]["scene_sha256"]
            if suite in scenes and scenes[suite] != scene:
                raise ValueError(f"{name}: {suite} scene_sha256 differs from other controllers")
            scenes[suite] = scene
        entries[name] = entry
    return {
        "index_definition": "(nfl + aft + nba) / 3",
        "suites": list(MAIN_SUITES),
        "robot": embodiment[0] if embodiment else None,
        "sensor_profile": embodiment[1] if embodiment else None,
        "scenes": scenes,
        "controllers": entries,
        "not_applicable": NOT_APPLICABLE,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path,
                        help="Directory containing all archived entrance JSONs for the three main suites")
    for name in MAIN_SUITES:
        parser.add_argument("--" + name, type=Path, help="Archived entrance evaluation JSON")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = {name: getattr(args, name) for name in MAIN_SUITES if getattr(args, name)}
    if args.records and paths:
        parser.error("Use either --records or individual suite paths, not both")
    if args.records:
        result = report_directory(args.records)
    elif paths:
        result = report(paths)
    else:
        parser.error("Supply --records or at least one entrance record")
    output = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")
