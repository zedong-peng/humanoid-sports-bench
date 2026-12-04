"""Station-start motor probes using the released HOMIE walker and a private course observer."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from sports_bench.gym.aft import ArmyAFT
from sports_bench.gym.aft_venue import ORIGINS as ARMY
from sports_bench.gym.nba import NBACombine, ORDER
from sports_bench.gym.nba_venue import ORIGINS as COURT
from sports_bench.referees.aft import RUN_M, TwoMileRun
from sports_bench.referees.nba import CORNERS, CourtRun, LANE, SPRINT
from tools.evaluate_groot import ArenaG1, WBC_DIGESTS

ROOT = Path(__file__).resolve().parents[1]
COURSES = {"sprint":ORDER[3],"lane":ORDER[2],"shuttle":ORDER[4],"army":"run"}


def evaluate(route,cap):
    army = route=="army"
    event = COURSES[route]
    origin = np.array(ARMY[event] if army else COURT[event])
    with (ArmyAFT if army else NBACombine)(channels=()) as arena:
        arena.reset(seed=0)
        d,m,r = arena.data,arena.model,arena.robot
        root = d.joint("c1/floating_base_joint").qpos
        yaw = math.pi if route=="lane" else 0.
        start_x = {"lane":.28,"shuttle":0.,"sprint":-.28,"army":-.28}[route]
        root[:2] = origin+(start_x,0.)
        root[3:] = (math.cos(yaw/2),0.,0.,math.sin(yaw/2))
        mujoco.mj_forward(m,d)
        target = d.ctrl[r.motors].copy()
        bridge = ArenaG1(r.joint_names,ROOT/"runs/groot17/wbc")
        nav = np.zeros(3,np.float32)
        command = {"navigate_command":nav,"base_height_command":np.array([.74],np.float32)}
        for side in ("left","right"):
            command[side+"_arm"] = target[bridge.arms[side]].copy()
            command[side+"_hand"] = np.zeros(7,np.float32)
        judge = TwoMileRun() if army else CourtRun(event,cue_side=1,cue_delay=1.)
        if army:
            p = d.xpos[r.torso,:2]-origin
            judge.start(0.,*p)
        maximum_effort = maximum_external = progress_m = 0.
        force_limit = np.max(abs(m.actuator_forcerange[r.motors]),axis=1)
        snapshots = []
        stop = "observation_limit"
        best_1s,positions = None,[]
        no_support_ticks = 0

        for frame in range(round(cap*50)):
            p = d.xpos[r.torso,:2]-origin
            rot = d.xmat[r.pelvis].reshape(3,3)
            if route=="lane":
                goal = np.asarray(CORNERS[judge.leg+1])
                previous = np.asarray(CORNERS[judge.leg])
                heading = goal-previous
                goal = goal+.15*heading/np.linalg.norm(heading)
            elif route=="shuttle":
                side = (1.,-1.,1.)[judge.leg]
                goal = np.array((0., side*(LANE/2+.18) if judge.leg<2 else .5))
            else:
                goal = np.array((61. if army else SPRINT+.9,0.))
            velocity = (goal-p)*.9
            scale = np.linalg.norm(velocity)
            if scale>.5:
                velocity *= .5/scale
            # Wait until stable or until the scheduled light. World coordinates belong only to this witness.
            go = (frame>65 if army else judge.state!="setup")
            if route=="shuttle":
                go = judge.cue_at is not None and d.time>=judge.cue_at
            nav[:] = 0.
            if go:
                nav[:2] = rot[:2,:2].T@velocity
                current_yaw = math.atan2(rot[1,0],rot[0,0])
                error = math.atan2(math.sin(yaw-current_yaw),math.cos(yaw-current_yaw))
                nav[2] = np.clip(2*error,-.6,.6)
            low = dict(joint_pos=d.qpos[r.qpos],joint_vel=d.qvel[r.dofs],target=target,
                       gravity=-rot[2],base_angular_vel=d.qvel[r.root_dof+3:r.root_dof+6])
            target = np.clip(bridge.motors(low,command),arena.action_space.low,arena.action_space.high)
            d.ctrl[r.motors] = target
            for _ in range(10):
                mujoco.mj_step(m,d,nstep=2)
                p = d.xpos[r.torso,:2]-origin
                if army:
                    judge.observe(float(d.time),*p,external_support=arena.observer.contacts(d)[3])
                else:
                    f = arena.instruments.sample(d,event)
                    axes = d.xmat[r.torso].reshape(3,3)
                    stance = (np.array(f.feet[0])-f.feet[1])@axes[:2,1]>.025
                    if f.other_fixture_contact:
                        from dataclasses import replace
                        f=replace(f,fall=True)
                    judge.observe(f,axes[:2,0],stance)
                    no_support_ticks += int(not any(f.soles) and min(f.sole_clearance)>.005)
                    if judge.state in ("complete","dnf"):
                        stop = judge.reason
                        break
            maximum_effort = max(maximum_effort,float(np.max(abs(d.actuator_force[r.motors])/force_limit)))
            maximum_external = max(maximum_external,float(np.max(abs(d.qfrc_applied))),float(np.max(abs(d.xfrc_applied))))
            positions.append(float(p[0]))
            if len(positions)>50:
                speed = positions[-1]-positions[-51]
                best_1s = speed if best_1s is None else max(best_1s,speed)
            progress_m = max(progress_m,float(p[0]))
            if frame%250==0 or stop!="observation_limit":
                snapshots.append([float(d.time),*p.tolist(),float(d.xpos[r.torso,2])])
            if stop!="observation_limit":
                break
            if not r.upright(d):
                stop="fell"
                break
            if army and (judge.phase not in ("outbound","return") or p[0]>=50.):
                stop=judge.phase if p[0]<50. else "short_gate"
                break
        return {"evaluation":"unranked_station_probe","event":event,"limit_s":cap,"elapsed_s":float(d.time),
                "end":stop,"state":judge.phase if army else judge.state,"raw_s":judge.finish_seconds if army else judge.raw,
                "gates_s":[] if army else judge.gates,"max_forward_m":progress_m,"best_one_second_forward_mps":best_1s,
                "two_mile_passing_pace_mps":RUN_M/1185 if army else None,"airborne_samples_500hz":None if army else no_support_ticks,
                "peak_motor_force_fraction":maximum_effort,"max_external_applied_input":maximum_external,
                "scene_sha256":arena.scene_sha256,"script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "released_homie":WBC_DIGESTS,"trace_txyz_m":snapshots}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--route",choices=COURSES,required=True)
    p.add_argument("--seconds",type=float,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    a.output.write_text(json.dumps(evaluate(a.route,a.seconds),indent=2,allow_nan=False)+"\n")
