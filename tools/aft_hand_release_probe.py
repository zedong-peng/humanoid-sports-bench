"""Replay a symmetric hand-release push-up attempt with independent toe-contact measurements."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

from sports_bench.gym.aft import ArmyAFT, RULES_REVISION
from sports_bench.gym.aft_venue import ORIGINS
from sports_bench.gym.pft import load_starts
from sports_bench.gym.dex3 import posture
from sports_bench.referees.aft_events import HandRelease

LIMBS = ("hip_pitch","hip_roll","knee","ankle_pitch","ankle_roll","shoulder_pitch","shoulder_roll",
         "shoulder_yaw","elbow","wrist_roll","wrist_pitch","wrist_yaw")
MIRROR = np.array((1,-1,1,1,-1,1,-1,-1,1,-1,1,-1))


def fit(arena):
    m,d,r,o = arena.model,arena.data,arena.robot,arena.observer
    start = load_starts()["stations"]["pushup"]
    root = d.joint("c1/floating_base_joint").qpos
    q = posture(r.joint_names,start["joint_pos"],load_starts()["joint_names"])
    sides = [[r.joint_names.index(s+"_"+j+"_joint") for j in LIMBS] for s in ("left","right")]
    waist = r.joint_names.index("waist_pitch_joint")
    ids = np.array([i for i in np.flatnonzero(o.robot_mask) if m.geom_contype[i]!=0])
    sizes,shape = m.geom_size[ids],m.geom_type[ids]
    groups = {s:np.array([k for k,i in enumerate(ids) if o.groups[i]==s]) for s in
              ("left_hand","left_foot","chest","hips","left_thigh")}
    floor_groups = (groups["chest"],groups["hips"],groups["left_thigh"],groups["left_hand"],groups["left_foot"])
    def pose(v):
        root[:] = (*ORIGINS["hrp"],v[0],math.cos(v[1]/2),0.,math.sin(v[1]/2),0.)
        dest = q.copy()
        dest[sides[0]],dest[sides[1]],dest[waist] = v[3:],v[3:]*MIRROR,v[2]
        d.qpos[r.qpos] = dest
        mujoco.mj_kinematics(m,d)
        return dest
    def residual(v,extended):
        pose(v)
        up = abs(d.geom_xmat[ids].reshape(-1,3,3)[:,2])
        extent = np.where(shape==mujoco.mjtGeom.mjGEOM_BOX,(up*sizes).sum(axis=1),
                          sizes[:,0]+np.where(shape==mujoco.mjtGeom.mjGEOM_CAPSULE,sizes[:,1]*up[:,2],0.))
        bottoms = d.geom_xpos[ids,2]-extent
        for k in groups["left_hand"]:
            if shape[k] == mujoco.mjtGeom.mjGEOM_MESH:
                bottoms[k]=mujoco.mj_geomDistance(m,d,ids[k],o.floor,1.,None)
        ankles,hips,knees,shoulders = (d.xpos[o.bodies[j]] for j in ("ankle_roll","hip_pitch","knee","shoulder_pitch"))
        wrist = d.site_xpos[o.grip_sites[0]]
        shoulder = shoulders[0]
        axis = shoulders.mean(axis=0)-ankles.mean(axis=0)
        axis /= np.linalg.norm(axis)
        offsets = np.array([hips.mean(axis=0),knees.mean(axis=0),d.geom_xpos[o.head]])-ankles.mean(axis=0)
        aligned = offsets-(offsets@axis)[:,None]*axis
        target_hand = (shoulder[0],shoulder[1]+.37,shoulder[2]-.01) if extended else (
                       shoulder[0]-.01,ORIGINS["hrp"][1]+.105,.055)
        # The hand can lift during the T. Its opposed pads must support the starting bottom.
        ground = [bottoms[g].min() for g in floor_groups if not extended or g is not groups["left_hand"]]
        return np.r_[70*np.array(ground),100*np.minimum(bottoms+.0005,0.),3*aligned.ravel(),
                     7*(wrist-target_hand),5*(ankles[0,1]-ORIGINS["hrp"][1]-.07),
                     .17*(v[3:]-q[sides[0]]),.12*v[2]]
    low = np.maximum(arena.action_space.low[sides[0]],np.minimum(MIRROR*arena.action_space.low[sides[1]],MIRROR*arena.action_space.high[sides[1]]))
    high = np.minimum(arena.action_space.high[sides[0]],np.maximum(MIRROR*arena.action_space.low[sides[1]],MIRROR*arena.action_space.high[sides[1]]))
    bounds = (np.r_[.04,1.25,arena.action_space.low[waist],low],np.r_[.20,1.93,arena.action_space.high[waist],high])
    initial = np.r_[.09,1.55,0.,q[sides[0]]]
    initial[3+LIMBS.index("elbow")] = 1.55
    bottom = least_squares(residual,np.clip(initial,*bounds),bounds=bounds,args=(False,),max_nfev=350)
    home = pose(bottom.x)
    init_root = root.copy()
    t = least_squares(residual,bottom.x,bounds=bounds,args=(True,),max_nfev=350)
    release = pose(t.x)
    top = posture(r.joint_names,start["witness_target"],load_starts()["joint_names"])
    top[sides[0][:5]],top[sides[1][:5]] = home[sides[0][:5]],home[sides[1][:5]]
    return init_root,home,top,release


def evaluate():
    with ArmyAFT(channels=()) as a:
        a.reset(seed=0)
        m,d,r,o = a.model,a.data,a.robot,a.observer
        root,bottom,top,release = fit(a)
        d.joint("c1/floating_base_joint").qpos[:] = root
        d.qpos[r.qpos] = bottom
        d.ctrl[r.motors] = bottom
        mujoco.mj_forward(m,d)
        j=HandRelease()
        times = (0.,.28,.90,1.05,1.65,1.92,2.20,2.55,3.0)
        targets = (bottom,bottom,top,top,bottom,bottom,release,bottom,bottom)
        trace,phases,peak,external=[],[],0.,0.
        toe_capsules = [m.geom("c1/"+side+"_foot4_collision").id for side in ("left","right")]
        missing_contact_since = None
        max_toe_gap = np.zeros(2)
        digest = hashlib.sha256()
        limits=np.max(abs(m.actuator_forcerange[r.motors]),axis=1)
        for tick in range(1501):
            ground=o.contacts(d)
            f=o.floor_frame(d,ground)
            old=j.phase
            j.observe(f)
            if j.phase!=old:
                phases.append([f.t,j.phase])
            toe_floor_gap = []
            for i, g in enumerate(toe_capsules):
                axis = d.geom_xmat[g].reshape(3,3)[:,2]
                forward = d.xmat[o.bodies["ankle_roll"][i]].reshape(3,3)[:,0]
                toe_floor_gap.append(float(d.geom_xpos[g,2]+np.sign(axis@forward)
                                           *axis[2]*m.geom_size[g,1]-m.geom_size[g,0]))
            if j.started is not None and not f.toes:
                if missing_contact_since is None:
                    missing_contact_since = f.t
                max_toe_gap = np.maximum(max_toe_gap,toe_floor_gap)
            if tick%10==0 or old!=j.phase:
                trace.append(dict(t=f.t,phase=j.phase,ground=sorted(ground[0]),prone=f.bottom,
                                  feet=f.toes,tucked=f.hands_under_shoulders,aligned=f.aligned,
                                  bilateral_t=f.arms_t,extended=f.extended,central_toe_floor_gap_m=toe_floor_gap))
            # The referee stays terminal. The unscored tail measures whether unloading grows into lift-off.
            if tick==1500:
                break
            k=min(len(times)-2,np.searchsorted(times,f.t,side="right")-1)
            mix=np.clip((f.t-times[k])/(times[k+1]-times[k]),0.,1.)
            mix=mix*mix*(3.-2.*mix)
            target=(1-mix)*targets[k]+mix*targets[k+1]
            d.ctrl[r.motors]=np.clip(target,a.action_space.low,a.action_space.high)
            digest.update(d.ctrl[r.motors].astype(np.float32).tobytes())
            mujoco.mj_step(m,d,nstep=2)
            peak=max(peak,float(np.max(abs(d.actuator_force[r.motors])/limits)))
            external=max(external,float(np.max(abs(d.qfrc_applied))),float(np.max(abs(d.xfrc_applied))))
        return dict(evaluation="unranked_station_probe",event="hrp",rules_revision=RULES_REVISION,
                    state=j.phase,reason=j.reason,raw=j.raw,elapsed_s=float(d.time),transitions=phases,
                    official_start_s=j.started,official_end_s=j.ended,first_missing_toes_s=missing_contact_since,
                    maximum_central_toe_floor_gap_m=max_toe_gap.tolist(),motor_sha256=digest.hexdigest(),
                    max_external_applied_input=external,peak_motor_force_fraction=peak,
                    scene_sha256=a.scene_sha256,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),trace=trace)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps(evaluate(),indent=2,allow_nan=False)+"\n")
