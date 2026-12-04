"""Plot the first 30 seconds of the three archived NFL entrance trials."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot(records, output):
    names = {"PD": "pd", "π0.5": "pi05", "GR00T N1.7": "groot17-at30"}
    runs = {name: json.loads((records / (stem + ".json")).read_text()) for name, stem in names.items()}
    if len({r["scene_sha256"] for r in runs.values()}) != 1 or any(
        abs(r["scorecard"]["elapsed_s"] - 30.) > 1e-6 or r["scorecard"]["current_stage"] != "vertical"
        for r in runs.values()
    ):
        raise ValueError("Expected 30 s records at the vertical station on one venue")
    fig, (distance, height) = plt.subplots(2, 1, figsize=(7.9, 5.1),
                                           gridspec_kw={"height_ratios": [1., 1.25]})
    colors = ("#656873", "#b15618", "#14697a")
    distances = [r["scorecard"]["closest_to_current_station_m"] for r in runs.values()]
    bars = distance.barh(list(names), distances, color=colors, height=.45)
    distance.bar_label(bars, fmt="%.3f m", padding=6, fontsize=9)
    distance.invert_yaxis()
    distance.set_xlim(0.,3.8)
    distance.set_xlabel("Closest horizontal distance to the first station (m)")
    groot = runs["GR00T N1.7"]
    trace = groot["sampled_trajectory"]
    height.plot([r["t"] for r in trace], [r["pelvis_xyz"][2] for r in trace],
                ".-", color=colors[-1], markersize=4, lw=1.8)
    arrival = groot["scorecard"]["arrivals_s"]["vertical"]
    height.axvline(arrival, color="#83898c", ls="--", lw=1)
    height.text(arrival+.5, .88, f"Entered station at {arrival:.2f} s", fontsize=9)
    height.set_ylabel("GR00T pelvis height (m)")
    height.set_ylim(0., 1.)
    height.set_xlabel("Simulation time (s)")
    height.set_xlim(0., 30.)
    for ax, axis in ((distance,"x"), (height,"y")):
        ax.set_axisbelow(True)
        ax.grid(axis=axis, alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(direction="out", length=3)
    fig.tight_layout()
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.records, args.output)
