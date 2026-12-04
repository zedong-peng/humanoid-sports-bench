"""Time the level two-mile out-and-back using one free-root, motor-driven G1."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import mujoco
import numpy as np

from sports_bench.gym.aft import ArmyAFT, RULES_REVISION
from sports_bench.gym.aft_venue import ORIGINS
from sports_bench.referees.aft import TwoMileRun, scorecard
from tools.unitree_station_gait import DIGESTS, RELEASE, UnitreeStationGait


def evaluate(weights, limit, speed, log):
    with ArmyAFT(channels=()) as a:
        a.reset(seed=0)
        m,d,r = a.model,a.data,a.robot
        w = UnitreeStationGait(a,weights)
        center = np.array(ORIGINS["run"])
        root = d.joint("c1/floating_base_joint").qpos
        root[:] = [center[0]-.30,center[1],.79,1.,0.,0.,0.]
        d.qpos[w.qpos],d.ctrl[w.motors] = w.neutral,w.neutral
        mujoco.mj_forward(m,d)
        judge = TwoMileRun()
        p = d.xpos[r.torso,:2]-center
        judge.start(0.,*p)
        mask = a.observer.robot_mask
        floor = a.observer.floor
        limits = np.abs(m.actuator_forcerange[r.motors]).max(axis=1)
        force = np.zeros(6)
        max_effort = max_external = max_lateral = 0.
        trace, transitions = [],[]
        action_hash = hashlib.sha256()
        wall = time.monotonic()
        for step in range(math.ceil(limit*50)):
            p = d.xpos[r.torso,:2]-center
            rot = d.xmat[r.pelvis].reshape(3,3)
            yaw = math.atan2(rot[1,0],rot[0,0])
            heading = 0. if judge.phase=="outbound" else math.pi
            error = math.atan2(math.sin(heading-yaw),math.cos(heading-yaw))
            # Stop at the end before pivoting. Only private witness steering sees the road.
            remaining = judge.turn_x-p[0] if judge.phase=="outbound" else p[0]
            pace = min(speed,max(.32,1.2*remaining))
            pace *= float(np.clip((d.time-.6)/1.5,0.,1.))*max(0.,math.cos(error))**4
            vy = float(np.clip(-.9*p[1],-.25,.25))
            vel = rot[:2,:2].T @ np.array((math.cos(heading)*pace,vy))
            yaw_rate = np.clip(2.0*error,-.40,.40)
            if judge.phase == "return" and math.cos(error) < .82:
                # Follow a forward arc inside the three-metre half-width at the far gate.
                # At exactly 180 degrees a shortest-angle pivot may alternate direction.
                vel = [.32, 0.]
                yaw_rate = .65
            w.command(a,[*vel,yaw_rate])
            for _ in range(10):
                w.apply(d)
                action_hash.update(d.ctrl[r.motors].astype(np.float32).tobytes())
                mujoco.mj_step(m,d,nstep=2)
                # Same external-support predicate as the full observer, skipping every
                # foot/floor and equipment/floor pair before querying contact forces.
                pairs = d.contact.geom
                candidates = ((mask[pairs[:,0]] != mask[pairs[:,1]]) & (pairs[:,0]!=floor) &
                              (pairs[:,1]!=floor) & (d.contact.efc_address>=0))
                outside = False
                for i in np.flatnonzero(candidates):
                    mujoco.mj_contactForce(m,d,int(i),force)
                    outside |= force[0]>.02
                p = d.xpos[r.torso,:2]-center
                phase = judge.phase
                judge.observe(float(d.time),*p,external_support=outside)
                max_lateral = max(max_lateral,abs(float(p[1])))
                max_effort = max(max_effort,float(np.max(abs(d.actuator_force[r.motors])/limits)))
                max_external = max(max_external,float(np.max(abs(d.qfrc_applied))),float(np.max(abs(d.xfrc_applied))))
                if phase!=judge.phase:
                    transitions.append({"at_s":float(d.time),"phase":judge.phase,"x_m":float(p[0]),"y_m":float(p[1])})
                if judge.phase not in ("outbound","return"):
                    break
            if step%1500==0 or judge.phase not in ("outbound","return"):
                row={"t":round(float(d.time),4),"xy_m":p.tolist(),"phase":judge.phase,"progress_m":judge.distance_m,
                     "motor_sha256":action_hash.hexdigest()}
                trace.append(row)
                print(json.dumps(row),file=log,flush=True)
            if judge.phase not in ("outbound","return") or not r.upright(d):
                break
        raw = judge.finish_seconds
        return {"evaluation":"unranked_station_witness","task":"run","rules_revision":RULES_REVISION,
                "state":judge.phase,"reason":judge.phase if raw is not None or judge.phase not in ("outbound","return")
                else "fell" if not r.upright(d) else "observation_limit","raw_s":raw,
                "event_score":scorecard({"run":raw},age=30,sex="M")["events"]["run"],"transitions":transitions,
                "distance_m":judge.distance_m,"elapsed_s":float(d.time),"wall_s":time.monotonic()-wall,
                "start_root_offset_m":[-.30,0.,.79],"velocity_command_m_s":speed,"max_time_s":limit,
                "max_lateral_m":max_lateral,"max_fraction_of_actuator_force_limit":max_effort,
                "max_external_applied_force":max_external,"scene_sha256":a.scene_sha256,"reset_count":1,"seed":0,
                "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"mujoco":mujoco.__version__,
                "unitree_release":RELEASE,"weight_and_config_sha256":DIGESTS,"samples":trace}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights",type=Path,default=Path("runs/station-feasibility/unitree"))
    parser.add_argument("--seconds",type=float,default=3300.)
    parser.add_argument("--speed",type=float,default=1.4)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    with args.output.with_suffix(".jsonl").open("x") as journal:
        result=evaluate(args.weights,args.seconds,args.speed,journal)
    part=args.output.with_suffix(".tmp")
    part.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    part.replace(args.output)
