"""Replay an unranked G1 three-point start and a full 40-yard route under motor limits."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import brentq

from sports_bench.gym.nfl import NFLCombine, RULES_REVISION
from sports_bench.gym.nfl_venue import ORIGINS
from sports_bench.referees.nfl import RunningDrill, YARD
from tools.evaluate_groot import ArenaG1, WBC_DIGESTS

SIDES = ("left","right")
ROOT = Path(__file__).resolve().parents[1]
# A standing-start witness may seed a physical three-point pose once. Values
# below are the joint-space fit placing both shoes and the left jaw at the line.
START_RX = -.20851167322501618
START_Z = .34526084836493404
START_PITCH = .7615478874178655
START_HIP = -2.3499999999999996
START_KNEE = 2.3146477134557224


def starting_postures(arena):
    model, data, robot = arena.model, arena.data, arena.robot
    home = data.ctrl[robot.motors].copy()
    placed = home.copy()
    def pair(joint):
        return [robot.joint_names.index(f"{s}_{joint}_joint") for s in SIDES]
    hip,knee,ankle = map(pair,("hip_pitch","knee","ankle_pitch"))
    placed[hip],placed[knee],placed[ankle] = START_HIP,START_KNEE,-START_PITCH-START_HIP-START_KNEE
    for joint,angle in (("shoulder_pitch",-.3485896527684402),("shoulder_roll",.2195348007394637),
                        ("elbow",.9895561530959122)):
        placed[robot.joint_names.index("left_"+joint+"_joint")] = angle
    x,y = ORIGINS["forty"]
    root = data.joint("c1/floating_base_joint")
    start = [x+START_RX,y,START_Z,math.cos(START_PITCH/2),0,math.sin(START_PITCH/2),0]
    root.qpos[:] = start
    feet = [model.geom_bodyid[group[0]] for group in arena.instruments.feet]
    postures = []
    for fraction in np.linspace(0.,1.,81):
        pitch = (1-fraction)*START_PITCH
        root.qpos[3:] = [math.cos(pitch/2),0,math.sin(pitch/2),0]
        pose = (1-fraction)*placed+fraction*home
        knee_angle = (1-fraction)*START_KNEE+fraction*.3
        def balance(hip_angle):
            pose[hip],pose[knee],pose[ankle] = hip_angle,knee_angle,-pitch-hip_angle-knee_angle
            data.qpos[robot.qpos] = pose
            mujoco.mj_kinematics(model,data)
            mujoco.mj_comPos(model,data)
            return data.subtree_com[robot.pelvis,0]-data.xpos[feet,0].mean()-(.018+.02*fraction)
        try:
            hip_angle = brentq(balance,-2.53,.75)
        except ValueError:
            hip_angle = (1-fraction)*START_HIP-.1*fraction
        balance(hip_angle)
        postures.append(np.clip(pose,arena.action_space.low,arena.action_space.high))
    root.qpos[:],data.qpos[robot.qpos],data.ctrl[robot.motors] = start,placed,placed
    mujoco.mj_forward(model,data)
    return start,home,placed,postures


def evaluate(*, unitree_speed=None, amp_speed=None):
    if amp_speed is not None:
        from tools.amp_station_gait import AmpStationGait, CHECKSUM
    elif unitree_speed is not None:
        from tools.unitree_station_gait import DIGESTS, UnitreeStationGait
    with NFLCombine(channels=()) as arena:
        arena.reset(seed=0)
        model,data,robot = arena.model,arena.data,arena.robot
        start,home,placed,postures = starting_postures(arena)
        support = list(arena.instruments.feet)+[arena.instruments.jaws[0]]
        gains = model.actuator_gainprm[robot.motors,0]
        limits = np.max(abs(model.actuator_forcerange[robot.motors]),axis=1)
        judge = RunningDrill("forty")
        released_at = None
        maximum_effort = maximum_external = max_lane_offset = 0.
        airborne_frames = total_frames = 0
        flight_starts = []
        airborne = False
        schedule,trace = [],[]

        def observe():
            nonlocal maximum_effort,maximum_external,max_lane_offset,airborne_frames,total_frames,airborne
            frame = arena.instruments.sample(data,"forty")
            previous = judge.state
            judge.observe(frame)
            total_frames += 1
            clear = not any(frame.soles) and min(frame.sole_clearance)>.005
            if clear and not airborne:
                flight_starts.append({"time_s":frame.t,"torso_x_m":frame.torso[0]})
            airborne = clear
            airborne_frames += int(clear)
            maximum_effort = max(maximum_effort,float(np.max(np.abs(data.actuator_force[robot.motors])/limits)))
            maximum_external = max(maximum_external,float(np.max(np.abs(data.qfrc_applied))),
                                   float(np.max(np.abs(data.xfrc_applied))))
            max_lane_offset = max(max_lane_offset,abs(frame.torso[1]))
            if judge.state!=previous or total_frames==1:
                schedule.append({"time_s":frame.t,"state":judge.state,"torso":frame.torso,"feet":frame.soles,
                                 "hands":frame.hand_floor,"toes_x_m":frame.toes})
            if total_frames%2500==1 or judge.state in ("complete","dnf"):
                trace.append([frame.t,*frame.torso])
            return frame

        for frame_index in range(1500):
            t = data.time
            fraction = 0. if released_at is None else min(1.,(t-released_at)/2.5)
            smooth = fraction*fraction*(3.-2.*fraction)
            posture = placed if released_at is None else postures[min(80,round(smooth*80))]
            if frame_index%2==0:
                points = np.array([data.geom_xpos[group].mean(axis=0) for group in support])
                points[:2,0] -= .015
                com = data.subtree_com[robot.pelvis]
                if released_at is None:
                    loads = np.linalg.solve(np.vstack((np.ones(3),points[:,0],points[:,1])),[1.,*com[:2]])
                else:
                    loads = np.array([.5,.5,0.])
                    points[:2,0] = com[0]
                torque = data.qfrc_bias[robot.dofs].copy()
                for group,point,load in zip(support,points,loads):
                    jac = np.zeros((3,model.nv))
                    mujoco.mj_jac(model,data,jac,None,point,int(model.geom_bodyid[group[0]]))
                    torque -= jac[2,robot.dofs]*load*model.body_subtreemass[robot.pelvis]*9.81
                offset = torque/gains
            target = np.clip(posture+offset,arena.action_space.low,arena.action_space.high)
            data.ctrl[robot.motors] = target
            mujoco.mj_step(model,data,nstep=2)
            frame = observe()
            if judge.state=="set" and released_at is None:
                released_at = t
            if frame.fall or judge.state=="dnf":
                break

        speed = amp_speed if amp_speed is not None else unitree_speed
        if judge.state=="running" and not frame.fall and speed is not None:
            gait = (AmpStationGait(arena,ROOT/"runs/station-feasibility/mjamp") if amp_speed is not None
                    else UnitreeStationGait(arena,ROOT/"runs/station-feasibility/unitree"))
            for step in range(50*90):
                rotation = data.xmat[robot.pelvis].reshape(3,3)
                lateral = data.xpos[robot.pelvis,1]-ORIGINS["forty"][1]
                yaw = math.atan2(rotation[1,0],rotation[0,0])
                pace = min(speed,max(0.,(step/50-1.)*.40))
                if amp_speed is not None:
                    # Aim down the strip. Project the speed into the current body frame.
                    cross_track = lateral + .35*data.qvel[robot.root_dof+1]
                    heading = math.atan2(-cross_track,1.2)
                    change = math.atan2(math.sin(heading-yaw),math.cos(heading-yaw))
                    local_speed = rotation[:2,:2].T @ [pace,np.clip(-1.5*cross_track,-.8,.8)]
                    cmd = [np.clip(local_speed[0],-.8,2.5),np.clip(local_speed[1],-1.,1.),
                           np.clip(3.*change,-2.,2.)]
                else:
                    cmd = [pace,np.clip(-1.2*lateral,-.30,.30),np.clip(-2*yaw,-.55,.55)]
                gait.command(arena,cmd)
                for _ in range(10):
                    gait.apply(data)
                    mujoco.mj_step(model,data,nstep=2)
                    observe()
                    if judge.state in ("dnf","complete"):
                        break
                if judge.state in ("dnf","complete"):
                    break
        elif judge.state=="running" and not frame.fall:
            walk = ArenaG1(robot.joint_names,ROOT/"runs/groot17/wbc")
            nav = np.zeros(3,np.float32)
            command = {"navigate_command":nav,"base_height_command":np.array([.74],np.float32)}
            for side in SIDES:
                command[side+"_arm"] = home[walk.arms[side]].copy()
                command[side+"_hand"] = np.zeros(7,np.float32)
            for step in range(26000):
                rotation = data.xmat[robot.pelvis].reshape(3,3)
                lateral = data.xpos[robot.pelvis,1]-ORIGINS["forty"][1]
                if step>80:
                    yaw = math.atan2(rotation[1,0],rotation[0,0])
                    nav[:] = [.5,np.clip(-.9*lateral,-.3,.3),np.clip(-2*yaw,-.6,.6)]
                # World orientation and lane error belong to this full-state feasibility script.
                low = dict(joint_pos=data.qpos[robot.qpos],joint_vel=data.qvel[robot.dofs],target=target,
                           gravity=-rotation[2],base_angular_vel=data.qvel[robot.root_dof+3:robot.root_dof+6])
                target = np.clip(walk.motors(low,command),arena.action_space.low,arena.action_space.high)
                data.ctrl[robot.motors] = target
                for _ in range(10):
                    mujoco.mj_step(model,data,nstep=2)
                    observe()
                    if judge.state in ("dnf","complete"):
                        break
                if judge.state in ("dnf","complete"):
                    break
        return {"evaluation":"unranked_station_course_witness","event":"forty","rules_revision":RULES_REVISION,
                "state":judge.state,"reason":judge.reason,"raw_s":judge.raw,"phase_events":schedule,
                "duration_s":data.time,"distance_m":40*YARD,"sampled_torso_txyz_m":trace,
                "max_lane_offset_m":max_lane_offset,"observed_frames_500hz":total_frames,
                "frames_both_soles_clear_by_5mm":airborne_frames,"max_actuator_effort_fraction":maximum_effort,
                "max_external_applied_input":maximum_external,"starting_root":start,"flight_starts":flight_starts,
                "homie_weights":WBC_DIGESTS if speed is None else None,
                "amp_weights":CHECKSUM if amp_speed is not None else None,"amp_speed":amp_speed,
                "unitree_weights":DIGESTS if unitree_speed is not None else None,"unitree_speed":unitree_speed,
                "mujoco":mujoco.__version__,"scene_sha256":arena.scene_sha256,
                "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    gait = parser.add_mutually_exclusive_group()
    gait.add_argument("--unitree-speed",type=float)
    gait.add_argument("--amp-speed",type=float)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(unitree_speed=args.unitree_speed,amp_speed=args.amp_speed),
                                      indent=2,allow_nan=False)+"\n")
