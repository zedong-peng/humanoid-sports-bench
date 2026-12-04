"""Fit one station-start Army plank posture and replay it under native G1 motor limits."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

from sports_bench.gym.aft import ArmyAFT, ORIGINS, RULES_REVISION
from sports_bench.gym.pft import load_starts
from sports_bench.gym.dex3 import posture
from sports_bench.referees.aft import event_score
from sports_bench.referees.aft_events import Plank

JOINTS = ("hip_roll","ankle_roll","shoulder_pitch","shoulder_roll","shoulder_yaw","elbow",
          "wrist_roll","wrist_pitch","wrist_yaw")
MIRROR = np.array((-1.,-1.,1.,-1.,-1.,1.,-1.,1.,-1.))


def fit(arena):
    m,d,r = arena.model,arena.data,arena.robot
    o = arena.observer
    initial = load_starts()["stations"]["plank"]
    root = d.joint("c1/floating_base_joint").qpos
    root[:] = initial["root"]
    root[:2] = ORIGINS["plk"]
    q = posture(r.joint_names,initial["joint_pos"],load_starts()["joint_names"])
    left,right = ([r.joint_names.index(s+"_"+j+"_joint") for j in JOINTS] for s in ("left","right"))
    feet = [m.geom(f"c1/left_foot{i}_collision").id for i in range(1,8)]
    pads = o.hands[0].tips
    fore = m.geom("c1/left_elbow_yaw_collision").id
    hand = m.geom("c1/left_hand_collision").id
    def pose(v):
        p = q.copy()
        p[left],p[right] = v,MIRROR*v
        d.qpos[r.qpos] = p
        mujoco.mj_kinematics(m,d)
        return p
    def bottom(g):
        if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_MESH:
            return mujoco.mj_geomDistance(m,d,g,o.floor,1.,None)
        if m.geom_type[g]==mujoco.mjtGeom.mjGEOM_BOX:
            extent = abs(d.geom_xmat[g].reshape(3,3)[2]) @ m.geom_size[g]
        else:
            extent = m.geom_size[g,0]+abs(d.geom_xmat[g,8])*m.geom_size[g,1]
        return d.geom_xpos[g,2]-extent
    def residual(v):
        pose(v)
        shoulder,elbow,wrist,ankle = (d.xpos[o.bodies[j][0]] for j in ("shoulder_pitch","elbow","wrist_yaw","ankle_roll"))
        palm = d.site_xpos[o.grip_sites[0]]
        y = ORIGINS["plk"][1]
        return np.r_[80*bottom(fore),80*min(map(bottom,[hand,*pads])),80*min(map(bottom,feet)),
                     5*(elbow[0]-shoulder[0]),5*(elbow[1]-y-.13),7*(palm[1]-y-.060),
                     7*(ankle[1]-y-.075),5*(wrist[2]-elbow[2]+.012),
                     1.5*(palm[0]-elbow[0]-.25),.014*(v-q[left])]
    lo=np.maximum(arena.action_space.low[left],np.minimum(MIRROR*arena.action_space.low[right],MIRROR*arena.action_space.high[right]))
    hi=np.minimum(arena.action_space.high[left],np.maximum(MIRROR*arena.action_space.low[right],MIRROR*arena.action_space.high[right]))
    res = least_squares(residual,np.clip(q[left],lo+1e-6,hi-1e-6),bounds=(lo,hi),max_nfev=380)
    reference=pose(res.x)
    mujoco.mj_forward(m,d)
    return reference, posture(r.joint_names,initial["witness_target"],load_starts()["joint_names"])-q


def witness(seconds,release_after):
    with ArmyAFT(channels=()) as a:
        a.reset(seed=0)
        m,d,r=a.model,a.data,a.robot
        reference,feedforward=fit(a)
        judge=Plank()
        rows,peak=[],0.
        limits=np.max(abs(m.actuator_forcerange[r.motors]),axis=1)
        max_external = 0.
        for tick in range(round(seconds/.002)+1):
            ground=a.observer.contacts(d)
            f=a.observer.floor_frame(d,ground)
            judge.observe(f)
            peak=max(peak,float(np.max(abs(d.actuator_force[r.motors])/limits)))
            max_external=max(max_external,float(np.max(abs(d.qfrc_applied))),float(np.max(abs(d.xfrc_applied))))
            if tick in (0,1,5,25,100) or tick%500==0 or judge.ended is not None:
                rows.append({"t":round(f.t,5),"phase":judge.phase,"ground":sorted(ground[0]),"toes":f.toes,
                             "feet_width_ok":bool(f.feet_width_ok),"aligned":f.aligned,"plank_shape":f.plank_shape,
                             "hands_gap_m":float(np.linalg.norm(d.site_xpos[a.observer.grip_sites[0],:2]-d.site_xpos[a.observer.grip_sites[1],:2])-.048)})
            if judge.ended is not None or tick==round(seconds/.002):
                break
            if tick%10==0:
                q=reference+.3*feedforward+1.5*(reference-d.qpos[r.qpos])
                if d.time>=release_after:
                    # Kneel voluntarily to end the timed hold through a real loss of support.
                    for side in ("left","right"):
                        q[r.joint_names.index(side+"_knee_joint")] = 2.15
                        q[r.joint_names.index(side+"_hip_pitch_joint")] = -1.
                d.ctrl[r.motors]=np.clip(q,a.action_space.low,a.action_space.high)
            mujoco.mj_step(m,d,nstep=2)
        held=0. if judge.started is None else (d.time if judge.ended is None else judge.ended)-judge.started
        return {"evaluation":"unranked_station_witness","scene_sha256":a.scene_sha256,"rules_revision":RULES_REVISION,
                "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "initial_q":reference.tolist(),"release_command_s":release_after,
                "started_s":judge.started,"ended_s":judge.ended,"reason":judge.reason,
                "observed_hold_s":held,"raw_s":judge.raw,"score":event_score("plk",judge.raw,age=30,sex="M"),
                "peak_motor_force_fraction":peak,"max_external_applied_input":max_external,"trace":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds",type=float,default=212.)
    parser.add_argument("--release-after",type=float,default=210.25)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps(witness(args.seconds,args.release_after),indent=2,allow_nan=False)+"\n")
