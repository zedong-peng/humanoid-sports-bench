"""Replay one scripted push-up cycle under the native G1 effort, contact and joint limits."""
import argparse
from importlib.resources import files
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from sports_bench.gym.dex3 import posture
from sports_bench.gym.pft import load_starts

from sports_bench.gym.pft import MarinePFT
from sports_bench.referees.pft import FloorOrBar, event_score
from tools.evaluate_pft import provenance


def cycle():
    return json.loads(files("sports_bench").joinpath("data/pft-pushup-cycle.json").read_text())


def phase_indices(seconds, count, period):
    phase = 2*math.pi*max(0.,seconds-.7)/period
    coordinate = .5*(1-math.cos(phase))*(count-1)
    index = min(int(coordinate),count-2)
    return index,coordinate-index


def evaluate(period):
    env=MarinePFT(upper="pushup")
    try:
        env.reset(seed=0)
        m,d,r=env.model,env.data,env.robot
        motion=cycle()
        source_names=load_starts()["joint_names"]
        targets=np.array([posture(r.joint_names,p["motor_target"],source_names) for p in motion["knots"]])
        original=posture(r.joint_names,motion["knots"][0]["joint_pos"],source_names)
        targets += d.qpos[r.qpos] - original
        judge=FloorOrBar("pushup")
        samples=[]
        feet=[[m.geom(f"c1/{side}_foot{i}_collision").id for i in range(1,8)] for side in ("left","right")]
        for step in range(6100):
            i,mix=phase_indices(step/50,len(targets),period)
            d.ctrl[r.motors]=np.clip((1-mix)*targets[i]+mix*targets[i+1],env.action_space.low,env.action_space.high)
            for tick in range(4):
                mujoco.mj_step(m,d,nstep=5)
                f=env.sensor.sample(d)
                previous=judge.raw
                judge.observe(f)
                if previous != judge.raw or judge.ended is not None or tick==0 and step%10==0:
                    clearance=[min(d.geom_xpos[gs,2]-m.geom_size[gs,0]-m.geom_size[gs,1]*abs(d.geom_xmat[gs,8])) for gs in feet]
                    samples.append(dict(time_s=f.time,raw=judge.raw,elbow_deg=round(f.elbow_degrees,4),
                        shoulder_above_elbow_m=round(f.shoulder_above_elbow,5),floor=sorted(f.floor),
                        foot_clearance_m=clearance))
                if judge.ended is not None:
                    break
            if judge.ended is not None:
                break
        return dict(provenance=provenance(),event="pushup",evaluation="unranked_station_witness",
                    setup_profile=env.starts["profile"],initial_geometry=env.initial_geometry,
                    period_s=period,unactuated_root=True,judge=judge.record(),score=event_score("pushup",judge.raw),
                    samples=samples)
    finally:
        env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--period",type=float,default=3.)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    a.output.write_text(json.dumps(evaluate(a.period),indent=2)+"\n")
