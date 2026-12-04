"""Tabulate the highest reviewed single repetition for each free-weight exercise."""

import argparse
import json
from pathlib import Path

from sports_bench.gym.strength import STATIONS
from tools.replay_strength import replay


def scorecard(paths, reviews=()):
    decisions = {}
    for item in reviews:
        key = (item["exercise"], item["replay_sha256"])
        if (
            key in decisions
            or item["verdict"] not in ("valid", "invalid")
            or not item["rationale"].strip()
        ):
            raise ValueError("Each form review needs one verdict and a rationale")
        decisions[key] = item
    rows = {name: {"attempts": [], "best_validated_kg": None} for name in STATIONS}
    protocol = None
    used = set()
    seen = set()
    for path in paths:
        report = json.loads(path.read_text())
        worker = report["worker"]
        identity = {
            key: report[key]
            for key in (
                "entry_point",
                "scene_sha256",
                "station_sha256",
                "adapter_sha256",
                "control_hz",
                "homie_sha256",
                "runner_sha256",
                "simulation_versions",
            )
        }
        identity.update(
            {
                key: worker[key]
                for key in (
                    "model",
                    "checkpoint_revision",
                    "device",
                    "dtype",
                    "worker_sha256",
                    "versions",
                )
            }
        )
        identity["accelerator"] = worker.get("accelerator")
        if protocol is not None and protocol != identity:
            raise ValueError(
                "Use separate scorecards for different policy, environment or numerical configurations"
            )
        protocol = identity
        for episode in report["episodes"]:
            exercise, status = episode["exercise"], episode["status"]
            row = rows[exercise]
            mass = episode["opening_mass_kg"]
            trial = {"mass_kg": mass, "seed": episode["seed"], "status": status}
            key = (exercise, episode.get("replay", {}).get("sha256"))
            signature = (
                exercise,
                mass,
                episode["seed"],
                episode["steps"],
                episode["chunks"][0]["action_sha256"],
            )
            if signature in seen:
                raise ValueError("A repeated trial was supplied twice")
            seen.add(signature)
            if key in decisions:
                if status != "requires_rep_adjudication":
                    raise ValueError(
                        "A trial without correct grip, intact load and measured support cannot be reviewed as a lift"
                    )
                verdict = decisions[key]
                start, end = verdict["rep_start_step"], verdict["rep_end_step"]
                if not 1 <= start < end <= episode["steps"]:
                    raise ValueError("Review interval lies outside the episode")
                verified = replay(path, report, episode, interval=(start, end))
                if verdict["verdict"] == "valid" and (
                    not verified["load_intact_in_interval"]
                    or not verified["supported_steps_in_interval"]
                ):
                    raise ValueError(
                        "Replay shows no supported lift of the intact load in the reviewed interval"
                    )
                used.add(key)
                trial.update(
                    status=verdict["verdict"],
                    rep_steps=[start, end],
                    rationale=verdict["rationale"],
                )
                if verdict["verdict"] == "valid":
                    row["best_validated_kg"] = max(row["best_validated_kg"] or 0, mass)
            row["attempts"].append(trial)
    if decisions.keys() - used:
        raise ValueError("A submitted review has no corresponding trial")
    return {"protocol": protocol, "exercises": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, nargs="+")
    parser.add_argument(
        "--reviews",
        type=Path,
        help="JSON array of timed form decisions on archived replays",
    )
    args = parser.parse_args()
    reviews = json.loads(args.reviews.read_text()) if args.reviews else []
    print(json.dumps(scorecard(args.records, reviews), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
