"""Plot the actual cone route and the alternating hand contacts from the short shuttle."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot(source, output):
    fig, axes = plt.subplots(1,2,figsize=(10.6,4.7),layout="constrained")
    for ax,event in zip(axes,("cone","shuttle")):
        card = json.loads((source / f"{event}-start.json").read_text())
        if card["state"]!="complete" or card["first_nonfloor_fixture_contact_s"] is not None:
            raise ValueError(f"{event} needs a contact-free finish")
        samples = card["samples"]
        times = [s["t"] for s in samples]
        xs,ys,_ = zip(*(s["xyz"] for s in samples))
        turns = [r for r in card["transitions"] if r["state"]=="running" and r["leg"] in (1,2)]
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(alpha=.17)
        if event=="cone":
            ax.plot(xs,ys,color="#275c84",lw=2,label="torso, sampled each second")
            ax.scatter([0,4.572,4.572],[0,0,4.572],marker="^",s=80,c="#bf5b17",label="cone")
            for turn in turns:
                hand = turn["hands_xyz"][turn["hands"].index(True)]
                ax.scatter(*hand[:2],s=45,edgecolors="#275c84",facecolors="white",zorder=4)
            ax.scatter([],[],s=45,edgecolors="#275c84",facecolors="white",label="recorded hand touch")
            ax.set(xlabel="Along start line normal (m)",ylabel="Across course (m)",aspect="equal",
                   title=f"Three-cone course   {card['raw_s']:.3f} s")
        else:
            for x in (-4.572,0,4.572):
                ax.axhline(x,color="#73828d",lw=.8,ls=":")
            ax.plot(times,xs,color="#275c84",lw=2,label="torso position")
            for turn in turns:
                hand_index = turn["hands"].index(True)
                hand_x = turn["hands_xyz"][hand_index][0]
                ax.scatter(turn["t"],hand_x,color="#bf5b17",s=35,zorder=4)
                label = ("Left" if hand_index==0 else "Right")+" hand"
                ax.annotate(label,(turn["t"],hand_x),xytext=(0,10 if hand_x<0 else -16),
                            textcoords="offset points",ha="center",fontsize=9)
            ax.set(xlabel="Time from initial placement (s)",ylabel="Position relative to center line (m)",
                   ylim=(-5.6,5.6),title=f"20-yard shuttle   {card['raw_s']:.3f} s")
        ax.legend(loc="upper left",fontsize=8,framealpha=.88)
    fig.savefig(output,dpi=165)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    plot(args.source,args.output)
