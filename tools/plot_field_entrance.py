"""Verify and plot the first 30 seconds of a matched pair of AFT or NBA entrance runs."""
import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt


SUITES = {
    "aft": ("EmbodiedGym-ArmyAFT-v0", "Army Fitness Test", "preparation"),
    "nba": ("EmbodiedGym-NBADraftCombine-v0", "NBA Draft Combine", "warmup"),
}


def read_trial(folder, policy, gym_id, stage):
    result = json.loads((folder / f"{policy}.json").read_text())
    start, *samples = [json.loads(line) for line in (folder / f"{policy}.jsonl").read_text().splitlines()]
    card = result["scorecard"]
    if (result["gymnasium_id"] != gym_id or result["reset_count"] != 1 or
            (start["kind"], start["controller"], start["seed"]) != ("start", policy, result["seed"]) or
            card["controller"] != policy or card["sensor_profile"] != start["sensor_profile"] or
            any(start[key] != result[key] for key in ("scene_sha256", "instruction"))):
        raise ValueError(f"{policy}: mismatched entrance, sensor profile or journal header")
    if (len(samples) != 31 or not math.isclose(card["elapsed_s"], 30., abs_tol=1e-6) or
            any(sample["t"] != (second or .02) or sample["stage"] != stage
                for second, sample in enumerate(samples))):
        raise ValueError(f"{policy}: expected 30 seconds at {stage}")
    trajectory = [{key: row[key] for key in ("t", "pelvis_xyz", "stage")} for row in samples]
    chunks = []
    for row in samples:
        chunks.extend(row["new_chunks"])
        if row["chunk_count"] != len(chunks):
            raise ValueError(f"{policy}: missing inference chunks at {row['t']} s")
    if (trajectory != result["sampled_trajectory"] or chunks != result["controller"].get("chunks", []) or
            result["motor_action_sha256"] != samples[-1]["motor_action_sha256"] or
            samples[-1]["scorecard"]["events"] != card["events"]):
        raise ValueError(f"{policy}: final trajectory, action digests or outcomes differ from journal")
    return result, samples


def plot(suite, folder, output):
    gym_id, title, stage = SUITES[suite]
    trials = [read_trial(folder, name, gym_id, stage) for name in ("pd", "groot17")]
    left, right = (result for result, _ in trials)
    if any(left[k] != right[k] for k in ("scene_sha256", "file_sha256", "seed", "instruction")):
        raise ValueError("The two runs used different code, scene, seed or task instruction")
    fig, (distance, height) = plt.subplots(2, sharex=True, figsize=(7.2, 4.8))
    for (_, rows), label, color in zip(trials, ("Direct PD", "GR00T N1.7"), ("#62646f", "#176c78")):
        times = [row["t"] for row in rows]
        distance.plot(times, [row["scorecard"]["closest_to_current_station_m"] for row in rows],
                      label=label, color=color, lw=2)
        height.plot(times, [row["pelvis_xyz"][2] for row in rows], color=color, lw=2)
    distance.set_title(f"{title} entrance", loc="left")
    distance.set_ylabel(f"Closest distance to\n{stage} center (m)")
    distance.legend(frameon=False, loc="best")
    height.set_ylabel("Pelvis height (m)")
    height.set_xlabel("Simulation time (s)")
    height.set_xlim(0, 30)
    for axis in (distance, height):
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.suite, args.folder, args.output)
