"""Probe the official sprint-drag-carry from a physical prone start on the Army field."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from sports_bench.gym.aft import ArmyAFT, RULES_REVISION
from sports_bench.gym.aft_venue import ORIGINS
from sports_bench.referees.aft_events import SprintDragCarry
from tools.aft_hand_release_probe import fit
from tools.aft_hex_probe import fitted_grasp
from sports_bench.gym.dex3 import close_targets
from tools.unitree_station_gait import DIGESTS, UnitreeStationGait


def evaluate(amp_recovery=False):
    with ArmyAFT(channels=()) as arena:
        arena.reset(seed=0)
        model,data,robot,observer=arena.model,arena.data,arena.robot,arena.observer
        root,bottom,_,_=fit(arena)
        origin=np.asarray(ORIGINS["sdc"])
        root[:2]=origin+[-.64,0.]
        data.joint("c1/floating_base_joint").qpos[:]=root
        data.qpos[robot.qpos]=bottom
        data.qvel[:]=0
        data.ctrl[robot.motors]=bottom
        mujoco.mj_forward(model,data)
        if amp_recovery:
            from tools.amp_station_gait import AmpStationGait, CHECKSUM
            walker=AmpStationGait(arena,Path("runs/station-feasibility/mjamp"))
        else:
            walker=UnitreeStationGait(arena,Path("runs/station-feasibility/unitree"))
        stand=arena.start_targets.copy()
        kneel=stand.copy()
        crouch=stand.copy()
        for side in ("left","right"):
            for joint,a,b in (("hip_pitch",-.75,-1.6),("knee",2.18,1.75),("ankle_pitch",-.38,-.63),
                              ("shoulder_pitch",.52,-.42),("shoulder_yaw",.14,.10),("elbow",.5,.46)):
                sign=-1. if side=="right" and joint.endswith("yaw") else 1.
                index=robot.joint_names.index(side+"_"+joint+"_joint")
                kneel[index],crouch[index]=sign*a,sign*b
        joint=robot.joint_names.index("waist_pitch_joint")
        kneel[joint],crouch[joint]=-.46,.30
        times=(0.,.22,.85,1.5,2.7,3.2)
        poses=(bottom,bottom,kneel,crouch,stand,stand)
        judge=SprintDragCarry()
        trace,changes=[],[]
        walked=0.
        limits=abs(model.actuator_forcerange[robot.motors]).max(axis=1)
        max_effort=max_external=0.
        action_hash=hashlib.sha256()
        for k in range(12000):
            ground=observer.contacts(data)
            frame=observer.shuttle_frame(data,ground,False)
            previous=judge.phase
            judge.observe(frame)
            if judge.phase!=previous:
                changes.append({"t":frame.t,"phase":judge.phase,"x_m":frame.x,"floor":sorted(ground[0])})
            walked=max(walked,frame.x)
            if k%125==0 or judge.phase!=previous:
                trace.append({"t":round(frame.t,4),"x_m":frame.x,"phase":judge.phase,
                              "feet_and_body_contacts":sorted(ground[0]),"upright":robot.upright(data),
                              "line_hand":frame.hand_touch,"line_foot":frame.foot_touch})
            if judge.phase=="complete" or frame.t>(10. if amp_recovery else 5.) and not robot.upright(data):
                break
            if frame.t<(.22 if amp_recovery else times[-1]):
                i=min(len(times)-2,np.searchsorted(times,frame.t,side="right")-1)
                mix=.5-.5*math.cos(math.pi*(frame.t-times[i])/(times[i+1]-times[i]))
                command=(1-mix)*poses[i]+mix*poses[i+1]
                data.ctrl[robot.motors]=np.clip(command,arena.action_space.low,arena.action_space.high)
            else:
                rot=data.xmat[robot.pelvis].reshape(3,3)
                path_error=float(data.xpos[robot.pelvis,1]-origin[1])
                yaw=math.atan2(rot[1,0],rot[0,0])
                if k%10==0:
                    walker.command(arena,[min(1.2,max(0.,frame.t-times[-1])*.45),
                                          np.clip(-path_error,-.22,.22),np.clip(-2*yaw,-.35,.35)])
                walker.apply(data)
            action_hash.update(data.ctrl[robot.motors].astype(np.float32).tobytes())
            mujoco.mj_step(model,data,nstep=2)
            max_effort=max(max_effort,float((abs(data.actuator_force[robot.motors])/limits).max()))
            max_external=max(max_external,float(abs(data.qfrc_applied).max()),float(abs(data.xfrc_applied).max()))
        return {"evaluation":"unranked_station_probe","event":"sdc","rules_revision":RULES_REVISION,
                "phase":judge.phase,"raw_s":judge.raw,"reason":judge.reason,"clock_started_s":judge.started,
                "events":changes,"elapsed_s":float(data.time),"max_progress_from_start_line_m":walked,
                "sled_displacement_m":float(data.geom_xpos[observer.sled,0]-model.body_pos[model.geom_bodyid[observer.sled],0]),
                "max_actuator_fraction":max_effort,"max_external_force":max_external,"samples":trace,
                "scene_sha256":arena.scene_sha256,"motor_sha256":action_hash.hexdigest(),
                "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "unitree_weights":None if amp_recovery else DIGESTS,"amp_weights":CHECKSUM if amp_recovery else None}


def carry_probe(grip_angle,*,on_grasp=None):
    """Measure the two actual bells at their regulation start position, independently of the run clock."""
    with ArmyAFT(channels=()) as a:
        a.reset(seed=0)
        m,d,r,o=a.model,a.data,a.robot,a.observer
        handles=[next(iter(group)) for group in o.bell_grips]
        original=d.xpos[o.bell_bodies].copy()
        placed,standing,error=fitted_grasp(a,original.mean(0),d.geom_xpos[handles[0]].copy(),
                                           knee_target=.071,grip_angle=grip_angle)
        raised=placed.copy()
        for i,name in enumerate(r.joint_names):
            if any(part in name for part in ("hip_","knee_","ankle_","waist_")):
                raised[i]=standing[i]
        fingers=list(r.finger_indices)
        closure=close_targets(r)[fingers]
        max_rise=np.zeros(2)
        grip_s=0.
        unloaded_s=0.
        max_force=max_external=0.
        trace=[]
        digest=hashlib.sha256()
        limits=abs(m.actuator_forcerange[r.motors]).max(axis=1)
        for k in range(2501):
            t=float(d.time)
            contacts=o.contacts(d)
            frame=o.shuttle_frame(d,contacts,False)
            if on_grasp is not None and frame.two_bells and k%20==0:
                on_grasp(a,k)
            rise=d.xpos[o.bell_bodies,2]-original[:,2]
            max_rise=np.maximum(max_rise,rise)
            airborne=all(g not in contacts[2] for g in o.bell_bases) and min(rise)>.005
            if k>0:
                grip_s+=.002*frame.two_bells
                unloaded_s+=.002*(frame.two_bells and frame.bells_upright_at_sides and airborne)
            if k%50==0:
                trace.append(dict(t=t,rise_m=rise.tolist(),bilateral_grasp=frame.two_bells,
                                  bells_at_sides=frame.bells_upright_at_sides,clear=bool(airborne),
                                  support=sorted(contacts[0])))
            if k==2500:
                break
            blend=np.clip((t-.36)/1.5,0.,1.)
            blend=blend*blend*(3.-2.*blend)
            target=(1-blend)*placed+blend*raised
            target[fingers]=closure*np.clip((t-.08)/.24,0.,1.)
            d.ctrl[r.motors]=np.clip(target,a.action_space.low,a.action_space.high)
            digest.update(d.ctrl[r.motors].astype(np.float32).tobytes())
            mujoco.mj_step(m,d,nstep=2)
            max_force=max(max_force,float((abs(d.actuator_force[r.motors])/limits).max()))
            max_external=max(max_external,float(abs(d.qfrc_applied).max()),float(abs(d.xfrc_applied).max()))
        return dict(evaluation="unranked_carry_segment_probe",event="sdc",raw_course_s=None,
                    mass_kg_each=m.body_mass[o.bell_bodies].tolist(),grip_rotation_deg=grip_angle,
                    initial_handle_center_fit_error_m=float(error),bilateral_grip_s=grip_s,
                    gripped_upright_and_clear_s=unloaded_s,maximum_base_rise_m=max_rise.tolist(),
                    max_external_force=max_external,max_actuator_fraction=max_force,trace=trace,
                    rules_revision=RULES_REVISION,motor_sha256=digest.hexdigest(),scene_sha256=a.scene_sha256,
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--amp-recovery",action="store_true")
    group.add_argument("--carry-grip-angle",type=float,help="Isolate pickup of the two issue-weight kettlebells")
    args=parser.parse_args()
    result=carry_probe(args.carry_grip_angle) if args.carry_grip_angle is not None else evaluate(args.amp_recovery)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
