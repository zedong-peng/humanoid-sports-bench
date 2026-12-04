"""Plot measured G1 station results alongside the five NBA player distributions."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

LABELS = {"standing_vertical_leap": "Standing vertical", "max_vertical_leap": "Maximum vertical",
          "lane_agility_time": "Pro lane agility", "three_quarter_sprint": "75-foot sprint",
          "modified_lane_agility_time": "Reactive shuttle"}


def plot(card, cohort, output):
    results = json.loads(card.read_text())
    players = {event: [] for event in LABELS}
    with cohort.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            if int(row["draft_year"]) == results["cohort_year"]:
                players[row["event"]].extend([float(row["raw"])] * int(row["count"]))
    fig, axes = plt.subplots(5, 1, figsize=(8.4, 6.7))
    fig.subplots_adjust(top=.89, left=.27, right=.95, bottom=.09, hspace=1.25)
    fig.text(.035, .965, "G1 station trials and the 2026 NBA Draft Combine", fontsize=16, weight="bold")
    fig.text(.035, .925, "Orange diamond   G1 EDU with Dex3-1 hands       Blue range   NBA players, with median", fontsize=10)
    for ax, result in zip(axes, results["stations"], strict=True):
        values = np.asarray(players[result["event"]])
        if len(values) != result["player_count"]:
            raise ValueError("Player count differs from the archived cohort")
        robot = result["raw"]
        unit = result["unit"]
        ax.hlines(0., min(values), max(values), color="#739bb3", linewidth=7, alpha=.85)
        ax.vlines(np.median(values), -.24, .24, color="#194b70", linewidth=2.4)
        ax.scatter(robot, 0., s=66, color="#bf541c", marker="D", zorder=3)
        ax.set_xlim(0, 1.07 * max(robot, max(values)))
        ax.set_ylim(-.44, .58)
        ax.set_yticks([])
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color("#b6c2c6")
        ax.tick_params(axis="x", colors="#42525e", labelsize=8, length=3)
        ax.text(-.045, .55, LABELS[result["event"]], transform=ax.transAxes,
                ha="right", va="center", weight="bold", fontsize=10)
        ax.text(-.045, -.07, f"{robot:g} in" if unit == "in" else f"{robot:.3f} s",
                transform=ax.transAxes, ha="right", va="center", color="#a64515", fontsize=10)
        ax.set_xlabel("Height above standing reach (in)" if unit == "in" else "Elapsed time (s)", fontsize=8)
    fig.text(.035, .018, f"Each panel uses its own raw scale.  {results['stations'][0]['player_count']} published players per drill.",
             color="#42525e", fontsize=9)
    fig.savefig(output, dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card", type=Path)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.card, args.cohort, args.output)
