"""Replay a station-start G1 broad jump using only the native position actuators."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from sports_bench.gym.nfl import NFLCombine, RULES_REVISION
from sports_bench.gym.nfl_venue import ORIGINS
from sports_bench.referees.nfl import JumpDrill


def evaluate():
    with NFLCombine(channels=()) as arena:
        arena.reset(seed=0)
        robot, model, data = arena.robot, arena.model, arena.data
        event = "broad_jump"
        origin = ORIGINS[event]
        root = data.joint("c1/floating_base_joint")
        initial_pitch = .27
        root.qpos[:] = [*origin,.8,math.cos(initial_pitch/2),0.,math.sin(initial_pitch/2),0.]
        sides = ("left","right")

        def indices(joint):
            return [robot.joint_names.index(f"{side}_{joint}_joint") for side in sides]

        hip, knee, ankle, shoulder = map(indices, ("hip_pitch","knee","ankle_pitch","shoulder_pitch"))
        stance = data.ctrl[robot.motors].copy()
        stance[hip], stance[knee], stance[ankle], stance[shoulder] = -1.12+.8-initial_pitch,1.12,-.8,-.4
        data.qpos[robot.qpos] = stance
        data.ctrl[robot.motors] = stance
        mujoco.mj_forward(model,data)
        initial = arena.instruments.sample(data,event)
        root.qpos[0] -= max(initial.toes)+.002
        root.qpos[2] -= min(initial.sole_clearance)-1e-5
        mujoco.mj_forward(model,data)
        starting_root = root.qpos.tolist()
        mass = model.body_subtreemass[robot.pelvis]
        initial_com_z = data.subtree_com[robot.pelvis,2]
        feet = [model.geom_bodyid[group[0]] for group in arena.instruments.feet]
        # These are the twelve leg motors in the native robot's control order.
        legs = [robot.joint_names.index(f"{side}_{joint}_joint") for side in sides for joint in
                ("hip_pitch","hip_roll","hip_yaw","knee","ankle_pitch","ankle_roll")]
        dofs = robot.dofs[legs]
        gains = model.actuator_gainprm[robot.motors[legs],0]
        damping = -model.actuator_biasprm[robot.motors[legs],2]
        stiffness = np.tile([15.,30.,15.,14.,3.,30.],2)
        limits = np.max(np.abs(model.actuator_forcerange[robot.motors]),axis=1)
        jac = np.zeros((3,model.nv))
        judge = JumpDrill(event)
        airborne = landed = False
        peak_effort = peak_external = 0.
        max_landing_motion = max_unloaded_s = 0.
        max_unloaded_clearance = max_sole_height_in_flight = 0.
        first_dropout = None
        phases = []
        for _ in range(800):
            pos = data.qpos[robot.qpos]
            vel = data.qvel[robot.dofs]
            pitch = math.asin(np.clip(-data.xmat[robot.pelvis,6],-1,1))
            pitch_rate = data.qvel[robot.root_dof+4]
            base_velocity = data.qvel[robot.root_dof:robot.root_dof+3]
            com = data.subtree_com[robot.pelvis]
            ankle_center = data.xpos[feet].mean(axis=0)
            target = stance.copy()
            if (not airborne and data.time < .22) or landed:
                # Convert the intended ground reaction to leg motor torques. The
                # simulator applies only the clipped position targets below.
                acceleration_x, acceleration_z = 3.,17.
                if landed:
                    acceleration_x = np.clip(40*(ankle_center[0]+.04-com[0])-11*base_velocity[0],-8.,8.)
                    acceleration_z = np.clip(9.81+150*(initial_com_z-com[2])-15*base_velocity[2],1.,34.)
                height = com[2]-ankle_center[2]+.025
                cop = com[0]-height*acceleration_x/acceleration_z + .24*(pitch-initial_pitch)+.07*pitch_rate
                cop = np.clip(cop,ankle_center[0]-.055,ankle_center[0]+.115)
                desired = np.zeros(len(legs))
                for foot in feet:
                    point = np.array([cop,data.xpos[foot,1],.002])
                    mujoco.mj_jac(model,data,jac,None,point,foot)
                    desired -= jac[:,dofs].T @ (mass*.5*np.array([acceleration_x,0.,acceleration_z]))
                desired += stiffness*(stance[legs]-pos[legs])-1.5*vel[legs]
                target[legs] = pos[legs]+(desired+damping*vel[legs])/gains
                target[shoulder] = -.5 if landed else -.9
            else:
                target[hip], target[knee], target[ankle] = -.56-pitch-.32,1.12,-.56+.32
                target[shoulder] = -.7
            data.ctrl[robot.motors] = np.clip(target,arena.action_space.low,arena.action_space.high)
            mujoco.mj_step(model,data,nstep=2)
            peak_effort = max(peak_effort,float(np.max(np.abs(data.actuator_force[robot.motors])/limits)))
            peak_external = max(peak_external,float(np.max(np.abs(data.qfrc_applied))),
                                float(np.max(np.abs(data.xfrc_applied))))
            before = judge.state
            frame = arena.instruments.sample(data,event)
            judge.observe(frame)
            if judge.state != before:
                phases.append({"t":frame.t,"state":judge.state,"loaded":frame.soles,
                               "torso_xyz_m":frame.torso,"heel_x_m":frame.heels,
                               "sole_clearance_m":frame.sole_clearance})
                airborne |= judge.state=="airborne"
                landed |= judge.state=="landed"
            if judge.state=="airborne":
                max_sole_height_in_flight = max(max_sole_height_in_flight,min(frame.sole_clearance))
            if landed:
                motion = max(math.dist(a,b) for a,b in zip(judge.landing_feet,frame.feet))
                max_landing_motion = max(max_landing_motion,motion)
                for i,on in enumerate(frame.soles):
                    if not on and judge.last_sole_support[i] is not None:
                        gap = frame.t-judge.last_sole_support[i]
                        max_unloaded_s = max(max_unloaded_s,gap)
                        max_unloaded_clearance = max(max_unloaded_clearance,frame.sole_clearance[i])
                        if first_dropout is None and frame.t-judge.landed_at > .06:
                            first_dropout = {"t":frame.t,"side":sides[i],"sole_clearance_m":frame.sole_clearance[i],
                                             "time_since_last_load_s":gap}
            if judge.state in ("complete","dnf"):
                break
        return {"evaluation":"unranked_station_witness","task":event,"rules_revision":RULES_REVISION,
                "mujoco":mujoco.__version__,"scene_sha256":arena.scene_sha256,
                "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "starting_root":starting_root,"state":judge.state,"reason":judge.reason,"raw_in":judge.raw,
                "duration_s":data.time,"max_external_applied_input":peak_external,
                "max_actuator_effort_fraction":peak_effort,"phases":phases,
                "max_two_foot_flight_clearance_m":max_sole_height_in_flight,
                "nearest_loaded_heel_x_m":min(judge.heels) if judge.heels else None,
                "max_landing_foot_displacement_m":max_landing_motion,"max_landing_force_dropout_s":max_unloaded_s,
                "max_unloaded_landing_sole_clearance_m":max_unloaded_clearance,
                "first_force_dropout_after_landing_grace":first_dropout}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(),indent=2,allow_nan=False)+"\n")
