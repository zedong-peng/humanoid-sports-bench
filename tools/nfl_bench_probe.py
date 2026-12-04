"""Try to unrack the regulation 225 lb bar from a physically seated G1 bench setup."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from sports_bench.gym.dex3 import close_targets
from scipy.spatial.transform import Rotation

from sports_bench.gym.nfl import NFLCombine, RULES_REVISION
from sports_bench.gym.nfl_venue import ORIGINS
from sports_bench.referees.nfl import BenchDrill
from tools.aft_hex_probe import JOINTS, MIRROR


def fitted_setup(a,*,socket_angle=0.,clear_pad=False,grip_twist=0.,hand_offset_z=0.,phase=None):
    m,d,r = a.model,a.data,a.robot
    origin=np.asarray(ORIGINS["bench"])
    bar=d.geom_xpos[a.instruments.shaft].copy()
    bar[2]+=hand_offset_z
    top=m.geom_pos[a.instruments.pad,2]+m.geom_size[a.instruments.pad,2]
    sides=("left","right")
    idx=np.array([[r.joint_names.index(s+"_"+j+"_joint") for j in JOINTS] for s in sides])
    waist=r.joint_names.index("waist_pitch_joint")
    hand_site=a.instruments.grip_sites[0]
    torso=[m.geom("c1/torso_collision"+str(i)).id for i in (1,2,3)]
    feet=a.instruments.feet[0]
    hips=m.geom("c1/pelvis_collision").id
    non_support = [m.geom("c1/"+n).id for n in ("head_collision","left_thigh","left_shin")]
    base=a.start_targets.copy()
    root=d.joint("c1/floating_base_joint").qpos
    def pose(v):
        rot=Rotation.from_euler("ZY",[-math.pi/2,v[2]]).as_quat()
        root[:]=[origin[0],origin[1]+v[0],v[1],rot[3],*rot[:3]]
        q=base.copy()
        q[idx[0]],q[idx[1]],q[waist]=v[4:],MIRROR*v[4:],v[3]
        d.qpos[r.qpos]=q
        mujoco.mj_kinematics(m,d)
        return q
    def bottom(g):
        return d.geom_xpos[g,2]-m.geom_size[g,0]-m.geom_size[g,1]*abs(d.geom_xmat[g,8])
    angle=math.radians(socket_angle)
    forward=np.array([0.,math.sin(angle),math.cos(angle)])
    twist=math.radians(grip_twist)
    closing=np.array([math.sin(twist),math.cos(twist)*math.cos(angle),-math.cos(twist)*math.sin(angle)])
    def errors(v):
        pose(v)
        hand=d.site_xpos[hand_site]
        axes=d.site_xmat[hand_site].reshape(3,3)
        foot=d.geom_xpos[feet].mean(0)
        vec=hand-bar
        clearance = []
        if clear_pad:
            clearance = [140*min(0.,mujoco.mj_geomDistance(m,d,g,a.instruments.pad,.10,None)-.002)
                         for g in non_support]
        phase_constraint=[]
        if phase=="lock":
            sh,el,wr=(d.xpos[int(ids[0])] for ids in (a.instruments.shoulders,a.instruments.elbows,a.instruments.wrists))
            upper,lower=el-sh,wr-el
            phase_constraint=[25*max(0.,.98-upper@lower/(np.linalg.norm(upper)*np.linalg.norm(lower))),
                              15*max(0.,.22-(wr[2]-sh[2]))]
        elif phase=="chest":
            distance=min(mujoco.mj_geomDistance(m,d,a.instruments.shaft,g,.8,None) for g in torso)
            phase_constraint=[65.*(distance+.0004)]
        return np.r_[phase_constraint,100*vec[1:],30*(vec[0]-.25),95*(bottom(hips)-top),95*(min(map(bottom,torso))-top),
                     clearance,105*min(map(bottom,feet)),20*max(0.,origin[0]+.195-foot[0]),2.5*(foot[0]-origin[0]-.24),
                     8*(axes[:,0]-forward),6*(axes[:,1]-closing),.09*(v[4:]-base[idx[0]])]
    low,high=a.action_space.low,a.action_space.high
    left,right=idx
    lo=np.r_[-.60,.38,-1.9,low[waist],np.maximum(low[left],np.minimum(MIRROR*low[right],MIRROR*high[right]))]
    hi=np.r_[.01,.66,-1.1,high[waist],np.minimum(high[left],np.maximum(MIRROR*low[right],MIRROR*high[right]))]
    seeds=[[-.18,.5,-1.57,0.,-.8,.23,1.40,-.45,-.12,-1.55,.23,0.,.7,0.,0.,0.],
           [-.25,.51,-1.57,0.,-1.3,.16,1.45,-.35,-.11,-1.4,.7,.1,.4,0.,0.,0.]]
    fits=[least_squares(errors,np.clip(seed,lo+.0001,hi-.0001),bounds=(lo,hi),max_nfev=280) for seed in seeds]
    best=min(fits,key=lambda f:f.cost)
    q=pose(best.x);mujoco.mj_forward(m,d)
    return q,root.copy(),float(best.cost),errors(best.x).tolist()


def evaluate(*,socket_angle=0.,clear_pad=False,capacity=False,on_grasp=None):
    with NFLCombine(channels=()) as a:
        a.reset(seed=0)
        m,d,r=a.model,a.data,a.robot
        q,root,cost,residual=fitted_setup(a,socket_angle=socket_angle,clear_pad=clear_pad)
        d.qvel[:]=0.;d.ctrl[r.motors]=q
        mujoco.mj_forward(m,d)
        force=np.zeros(6)
        bar=a.instruments.bar;shaft=a.instruments.shaft;hooks=a.instruments.hooks
        start=float(d.xpos[bar,2]);highest=start
        first_free=first_grip=first_support=None
        seen_racked=False
        largest_fraction=max_external=0.
        limits=np.abs(m.actuator_forcerange[r.motors]).max(axis=1)
        gains=m.actuator_gainprm[r.motors,0]
        judge=BenchDrill();events=[];trace=[];jac=np.zeros((3,m.nv));fingers=list(r.finger_indices)
        closed=close_targets(r)[fingers]
        static=[]
        for tick in range(2001):
            f=a.instruments.sample(d,"bench")
            previous=judge.state
            judge.observe(f)
            if on_grasp is not None and tick%25==0 and f.grips and f.bench_support:
                on_grasp(a,tick)
            if capacity and f.grips and f.bench_support and tick%25==0:
                from tools.static_grasp_capacity import supported_load
                static.append(supported_load(a,{shaft},bar,set(a.instruments.jaw_geoms),source_time=f.t))
            if f.grips and first_grip is None:first_grip=f.t
            if f.bench_support and first_support is None:first_support=f.t
            seen_racked |= f.bar_racked
            if seen_racked and not (f.bar_racked or f.bar_on_one_hook) and first_free is None:first_free=f.t
            highest=max(highest,float(d.xpos[bar,2]))
            if previous!=judge.state:events.append([f.t,judge.state])
            if tick%100==0 or previous!=judge.state:
                hook_up=0.
                pad_contacts=set()
                for k,c in enumerate(d.contact):
                    aa,bb=map(int,c.geom)
                    if c.efc_address<0:
                        continue
                    if a.instruments.pad in (aa,bb):
                        other=bb if aa==a.instruments.pad else aa
                        mujoco.mj_contactForce(m,d,k,force)
                        if other in a.instruments.robot_geoms and force[0]>.02:
                            pad_contacts.add(m.geom(other).name)
                    if shaft not in (aa,bb) or not hooks.intersection((aa,bb)):
                        continue
                    mujoco.mj_contactForce(m,d,k,force)
                    hook_up+=float((force[:3]@c.frame.reshape(3,3))[2])*(1 if bb==shaft else -1)
                trace.append(dict(t=f.t,z_m=float(d.xpos[bar,2]),on_both_hooks=f.bar_racked,on_any_hook=f.bar_racked or f.bar_on_one_hook,
                                  hook_support_N=hook_up,grips=f.grips,bench_support=f.bench_support,elbows_locked=f.locked,
                                  sole_ground=f.soles,pad_contacts=sorted(pad_contacts),supine=float(d.xmat[r.torso,6])))
            if tick==2000 or judge.state in ("dnf","complete"):break
            t=d.time
            closure=np.clip((t-.2)/.30,0.,1.)
            press=float(np.clip((t-.75)/.65,0.,1.))
            torque=np.zeros(len(r.motors))
            for group in a.instruments.jaws:
                point=d.geom_xpos[group].mean(0)
                mujoco.mj_jac(m,d,jac,None,point,int(m.geom_bodyid[group[0]]))
                torque+=(jac[2,r.dofs]+.07*jac[1,r.dofs])*.59*press*m.body_subtreemass[bar]*9.81
            target=q+torque/gains
            target[fingers]=closed*closure
            d.ctrl[r.motors]=np.clip(target,a.action_space.low,a.action_space.high)
            mujoco.mj_step(m,d,nstep=2)
            largest_fraction=max(largest_fraction,float(np.max(abs(d.actuator_force[r.motors])/limits)))
            max_external=max(max_external,float(np.max(abs(d.qfrc_applied))),float(np.max(abs(d.xfrc_applied))))
        return dict(evaluation="unranked_station_probe",event="bench",state=judge.state,reason=judge.reason,
                    raw_reps=judge.raw,elapsed_s=float(d.time),gripper_rotation_deg=socket_angle,
                    fit_pad_clearance=clear_pad,bar_mass_kg=float(m.body_subtreemass[bar]),
                    fit_cost=cost,fit_weighted_residuals=residual,starting_root=root.tolist(),bilateral_grasp_s=first_grip,
                    legal_bench_support_s=first_support,first_off_both_hooks_s=first_free,max_bar_lift_m=highest-start,
                    max_actuator_fraction=largest_fraction,max_external_force=max_external,events=events,trace=trace,
                    static_load_at_supported_grips=static,
                    rules_revision=RULES_REVISION,scene_sha256=a.scene_sha256,
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--grip-angle",type=float,default=0.,help="Rotate grippers about the shaft in degrees")
    parser.add_argument("--clear-pad",action="store_true",help="Fit the head, shins and thighs clear of the bench pad")
    parser.add_argument("--capacity",action="store_true",help="Compute the static support bound at measured legal grips")
    args=parser.parse_args()
    args.output.write_text(json.dumps(evaluate(socket_angle=args.grip_angle,clear_pad=args.clear_pad,capacity=args.capacity),
                                      indent=2,allow_nan=False)+"\n")
