"""Test bilateral grasp and a scripted three-repetition hex-bar lift at a specified real load."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from sports_bench.gym.dex3 import close_targets

from sports_bench.gym.aft import ArmyAFT, RULES_REVISION
from sports_bench.gym.aft_venue import load_lanes
from sports_bench.referees.aft_events import Deadlift

JOINTS = ("hip_pitch","hip_roll","knee","ankle_pitch","ankle_roll","shoulder_pitch","shoulder_roll",
          "shoulder_yaw","elbow","wrist_roll","wrist_pitch","wrist_yaw")
MIRROR = np.array((1,-1,1,1,-1,1,-1,-1,1,-1,1,-1))


def fitted_grasp(a,center,target, *, knee_target=None,grip_angle=0.,grip_twist=0.,upright=False):
    m,d,r,o = a.model,a.data,a.robot,a.observer
    indices = [[r.joint_names.index(s+"_"+j+"_joint") for j in JOINTS] for s in ("left","right")]
    sole = [m.geom(f"c1/left_foot{i}_collision").id for i in range(1,8)]
    hand_site = o.grip_sites[0]
    pitch = math.radians(grip_angle)
    approach = (0.,math.sin(pitch),-math.cos(pitch))
    twist = math.radians(grip_twist)
    closing = (math.sin(twist),math.cos(twist)*math.cos(pitch),math.cos(twist)*math.sin(pitch))
    root = d.joint("c1/floating_base_joint").qpos
    home = a.start_targets.copy()
    def put(v):
        p = home.copy()
        root[:] = (center[0]+v[0],center[1],v[1],math.cos(v[2]/2),0.,math.sin(v[2]/2),0.)
        p[indices[0]],p[indices[1]] = v[3:],v[3:]*MIRROR
        d.qpos[r.qpos] = p
        mujoco.mj_kinematics(m,d)
        mujoco.mj_comPos(m,d)
        return p
    def residual(v):
        put(v)
        ankle = d.xpos[o.bodies["ankle_roll"][0]]
        shoe = d.xmat[o.bodies["ankle_roll"][0]].reshape(3,3)
        fingers = d.site_xmat[hand_site].reshape(3,3)
        jaw_center = d.site_xpos[hand_site]
        bottom = min(d.geom_xpos[sole,2]-m.geom_size[sole,0]-m.geom_size[sole,1]*abs(d.geom_xmat[sole,8]))
        sh,el,wr = (d.xpos[o.bodies[j][0]] for j in ("shoulder_pitch","elbow","wrist_yaw"))
        upper,lower = el-sh,wr-el
        knee = d.xpos[o.bodies["knee"][0]]
        stance = [] if knee_target is None else [18*(knee[1]-center[1]-knee_target)]
        lock=[]
        if upright:
            hip=d.xpos[o.bodies["hip_pitch"][0]]
            thigh=hip-knee
            shin=knee-ankle
            lock=[8.*max(0.,.98-d.xmat[r.pelvis,8]),8.*max(0.,.98-d.xmat[r.torso,8]),
                  8.*max(0.,.985-thigh@shin/(np.linalg.norm(thigh)*np.linalg.norm(shin)))]
        return np.r_[lock,stance,70*(jaw_center-target),70*bottom,12*shoe[2,:2],8*(ankle[0]-center[0]),
                     6*(ankle[1]-center[1]-.095),4*(d.subtree_com[r.pelvis,0]-ankle[0]-.012),
                     2.5*(fingers[:,0]-approach),2.*(fingers[:,1]-closing),
                     2*(upper/np.linalg.norm(upper)-lower/np.linalg.norm(lower)),
                     .06*(v[3:]-home[indices[0]])]
    lo,hi = a.action_space.low,a.action_space.high
    i,j = indices
    low=np.r_[-.32,.28,-.12,np.maximum(lo[i],np.minimum(MIRROR*lo[j],MIRROR*hi[j]))]
    high=np.r_[.28,.83,1.08,np.minimum(hi[i],np.maximum(MIRROR*lo[j],MIRROR*hi[j]))]
    initial=np.r_[-.11,.50,.48,[-1.8,.06,2.1,-.78,-.06,-.2,.45,-.1,.3,0.,0.,0.]]
    solution=least_squares(residual,np.clip(initial,low+.00001,high-.00001),bounds=(low,high),max_nfev=300)
    crouch = put(solution.x)
    mujoco.mj_forward(m,d)
    return crouch,home,np.linalg.norm(d.site_xpos[hand_site]-target)


def evaluate(weight, *, knee_target=None,grip_angle=0.,rise_at=1.3,capacity=False,on_grasp=None):
    with ArmyAFT(channels=()) as a:
        a.reset(seed=0)
        m,d,r,o=a.model,a.data,a.robot,a.observer
        center = d.xpos[o.bar_bodies[weight]].copy()
        handle = m.geom(f"aft_hex_{weight}_left_handle").id
        crouch,home,fit_error = fitted_grasp(a,center,d.geom_xpos[handle].copy(),knee_target=knee_target,
                                            grip_angle=grip_angle)
        fingers=list(r.finger_indices)
        closure=close_targets(r)[fingers]
        stand=crouch.copy()
        for i,j in enumerate(r.joint_names):
            if any(name in j for name in ("hip_","knee_","ankle_","waist_")):
                stand[i] = home[i]
        judge=Deadlift()
        start_z=float(d.xpos[o.bar_bodies[weight],2])
        max_z=start_z
        bilateral_s=0.
        max_external=max_effort=0.
        limits=np.max(abs(m.actuator_forcerange[r.motors]),axis=1)
        phases,trace=[],[]
        static=[]
        for tick in range(4001):
            observed=o.lift_frame(d,o.contacts(d),weight)
            old=judge.phase
            judge.observe(observed)
            if on_grasp is not None and observed.grasp and observed.ready and observed.safety is None:
                on_grasp(a,tick)
            if capacity and observed.grasp and observed.ready and observed.safety is None:
                from tools.static_grasp_capacity import supported_load
                static.append(supported_load(a,set.union(*o.handles[weight]),o.bar_bodies[weight],
                                             set.union(*o.jaws),source_time=observed.t))
            max_z=max(max_z,observed.height)
            bilateral_s+=.002*bool(observed.grasp)
            if old!=judge.phase:
                phases.append([observed.t,judge.phase])
            if tick%200==0 or old!=judge.phase:
                trace.append({"time_s":observed.t,"height_m":observed.height,
                              "both_grips":bool(observed.grasp),"setup_geometry":bool(observed.ready),
                              "locked_out":bool(observed.locked),"plates_on_floor":bool(observed.grounded),
                              "safety":observed.safety})
            if tick==4000 or judge.phase=="complete":
                break
            if tick%10==0:
                phase=max(0.,min(3.,(d.time-rise_at)/2.1))
                up=.5-.5*math.cos(2*math.pi*phase)
                dest=crouch*(1-up)+stand*up
                dest[fingers]=closure*np.clip((d.time-.08)/.25,0.,1.)
                d.ctrl[r.motors]=np.clip(dest,a.action_space.low,a.action_space.high)
            mujoco.mj_step(m,d,nstep=2)
            max_effort=max(max_effort,float(np.max(abs(d.actuator_force[r.motors])/limits)))
            max_external=max(max_external,float(np.max(abs(d.qfrc_applied))),float(np.max(abs(d.xfrc_applied))))
        return {"evaluation":"unranked_station_probe","event":"mdl","fitted_knee_offset_m":knee_target,"load_lb":weight,
                "approach_angle_deg":grip_angle,"commanded_rise_s":rise_at,
                "rules_revision":RULES_REVISION,"scene_sha256":a.scene_sha256,
                "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "initial_center_error_m":float(fit_error),"observed_two_handle_grip_s":bilateral_s,
                "maximum_bar_center_rise_m":max_z-start_z,"raw_lb":judge.raw,"attempts":judge.attempts,
                "safety_stops":judge.safety_stops,"phases":phases,"peak_motor_force_fraction":max_effort,
                "static_load_at_supported_grips":static,
                "max_external_applied_input":max_external,"trace":trace}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--load",type=int,choices=tuple(load_lanes()),default=150)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--knee-offset",type=float)
    p.add_argument("--grip-angle",type=float,default=0.,help="Approach rotation about the handle, in degrees")
    p.add_argument("--rise-at",type=float,default=1.3,help="Time to start the first upward motor command")
    p.add_argument("--capacity",action="store_true",help="Compute the static support bound at measured legal grips")
    args=p.parse_args()
    args.output.write_text(json.dumps(evaluate(args.load,knee_target=args.knee_offset,grip_angle=args.grip_angle,
                                              rise_at=args.rise_at,capacity=args.capacity),indent=2,allow_nan=False)+"\n")
