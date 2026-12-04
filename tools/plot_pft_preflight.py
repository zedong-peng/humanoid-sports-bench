"""Plot the four measured Marine road preflights against their qualifying pace."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator


POLICIES = {
    "lucky": "Lucky Robots",
    "groot17": "GR00T N1.7",
    "viral": "VIRAL",
    "pd": "Direct PD",
}


def plot(directory, output):
    measurements = []
    profiles = set()
    for policy, label in POLICIES.items():
        trial = json.loads((directory / f"run-{policy}.json").read_bytes())
        if trial["policy"] != policy:
            raise ValueError(f"Expected the {policy} road preflight")
        profiles.add((trial["hand_model"], trial["target_distance_m"], trial["passing_speed_mps"]))
        measurements.append((label, trial["max_forward_mps_1s"]))
    if len(profiles) != 1:
        raise ValueError("The four road preflights must share the same hardware, course and pace")
    _, distance, qualifying_speed = profiles.pop()

    fig, ax = plt.subplots(figsize=(7.8, 3.75))
    fig.subplots_adjust(left=.22, right=.90, top=.74, bottom=.21)
    fig.text(.045, .90, "How fast did the G1 move in the Marine running preflight?",
             fontsize=15, weight="bold")
    fig.text(.045, .82, "Best upright one-second forward speed for each controller", fontsize=10)
    ax.set_xscale("log")
    ax.set_xlim(.0008, max(4, 1.45 * qualifying_speed))
    ax.set_xticks([.001, .01, .1, 1], ["0.001", "0.01", "0.1", "1"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(len(measurements) - .5, -.8)
    ax.set_yticks(range(len(measurements)), [label for label, _ in measurements])
    ax.grid(axis="x", color="#dde3e5", linewidth=.8)
    ax.axvline(qualifying_speed, color="#a44e28", linestyle="--", linewidth=1.5)
    ax.text(qualifying_speed, -.48, f"{qualifying_speed:.3f} m/s",
            ha="right", va="bottom", fontsize=9, color="#93421e")
    for row, (_, speed) in enumerate(measurements):
        if speed is None or speed <= 0:
            label = "No upright 1 s window" if speed is None else f"{speed:.5f} m/s"
            ax.text(.01, row, label, transform=ax.get_yaxis_transform(), va="center")
            continue
        ax.scatter(speed, row, s=55, color="#205878", zorder=3)
        ax.annotate(f"{speed:.5f}", (speed, row), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=10)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color("#9aabb2")
    ax.tick_params(axis="y", length=0, pad=8)
    ax.set_xlabel("Forward speed (m/s, logarithmic scale)")
    fig.text(.045, .025, f"Dashed line = mean speed required over {distance:g} m to start the three-mile event.",
             fontsize=9, color="#43535b")
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.directory, args.output)
