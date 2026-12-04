"""Replay a free-root G1 vertical jump at the NFL vanes with the published effort limits."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from sports_bench.gym.contact import starting_geometry
from sports_bench.gym.nfl import NFLCombine, RULES_REVISION as NFL_RULES
from sports_bench.gym.nfl_venue import ORIGINS
from sports_bench.referees.nfl import JumpDrill

LEFT_REACH = {
    "shoulder_pitch": -3.08920, "shoulder_roll": .26777, "shoulder_yaw": 1.28409,
    "elbow": 1.21070, "wrist_roll": .88772, "wrist_pitch": .06935, "wrist_yaw": -.03085
}


def evaluate(suite="nfl",offset=None, wrist_spread=0.):
    if suite=="nba":
        from sports_bench.gym.nba import NBACombine, RULES_REVISION
        from sports_bench.gym.nba_venue import ORIGINS as nba_origins
        from sports_bench.referees.nba import NoStepJump
        arena_type,event,origin = NBACombine,"standing_vertical_leap",nba_origins["standing_vertical_leap"]
        judge = NoStepJump()
    else:
        arena_type,event,origin,RULES_REVISION = NFLCombine,"vertical",ORIGINS["vertical"],NFL_RULES
        judge = JumpDrill("vertical")
    if offset is None:
        offset = (-.02,.38) if suite=="nba" else (-.08,.38)
    with arena_type(channels=()) as arena:
        arena.reset(seed=0)
        data, model, robot = arena.data, arena.model, arena.robot
        root = data.joint("c1/floating_base_joint")
        root.qpos[:] = [origin[0]+offset[0], origin[1]+offset[1], .795, 1., 0., 0., 0.]
        base = data.ctrl[robot.motors].copy()
        for joint, angle in LEFT_REACH.items():
            base[robot.joint_names.index("left_"+joint+"_joint")] = angle
            if suite=="nba":
                sign = -1 if joint.endswith(("roll","yaw")) else 1
                base[robot.joint_names.index("right_"+joint+"_joint")] = sign*angle
        if suite == "nba":
            for side, sign in (("left", 1.), ("right", -1.)):
                base[robot.joint_names.index(side + "_wrist_yaw_joint")] += sign * wrist_spread

        def pose(knee, hip, ankle):
            target = base.copy()
            for side in ("left", "right"):
                for joint, value in (("hip_pitch",hip),("knee",knee),("ankle_pitch",ankle)):
                    target[robot.joint_names.index(side+"_"+joint+"_joint")] = value
            return np.clip(target, arena.action_space.low, arena.action_space.high)

        tall = pose(.07,-.035,-.035)
        crouch = pose(1.65,-.825,-.825)
        extension = pose(0.,.12,-.48)
        landing = pose(.55,-.28,-.27)
        data.qpos[robot.qpos] = tall
        data.ctrl[robot.motors] = tall
        mujoco.mj_forward(model,data)
        root.qpos[2] -= min(arena.instruments.sample(data,event).sole_clearance)-.00001
        mujoco.mj_forward(model,data)
        starting_root = root.qpos.tolist()
        initial_geometry = starting_geometry(model, data, arena.instruments.robot_geoms)
        transitions = []
        peak_actuator_force = np.zeros(len(robot.motors))
        peak_free_root_load = peak_body_load = 0.
        rack_upward_impulse = 0.
        peak_rack_upward = 0.
        fixture_contacts = []
        force = np.zeros(6)
        best_vane = None
        for _ in range(900):
            t = data.time
            if t < .04:
                target = tall
            elif t < .40:
                mix = .5-.5*math.cos(math.pi*(t-.04)/.36)
                target = tall*(1-mix)+crouch*mix
            elif t < .44:
                target = crouch
            elif t < .68:
                target = extension
            else:
                target = landing
            # The sole write after the initial placement is the actuator target.
            data.ctrl[robot.motors] = target
            mujoco.mj_step(model,data,nstep=2)
            frame = arena.instruments.sample(data,event)
            rack_upward = 0.
            if frame.other_fixture_contact or any(frame.vane):
                for k, contact in enumerate(data.contact):
                    a,b = map(int,contact.geom)
                    if contact.efc_address<0 or ((a in arena.instruments.robot_geoms)==(b in arena.instruments.robot_geoms)):
                        continue
                    body,surface = (a,b) if a in arena.instruments.robot_geoms else (b,a)
                    if surface == arena.instruments.floor:
                        continue
                    mujoco.mj_contactForce(model,data,k,force)
                    if force[0] <= .02:
                        continue
                    vertical = float((force[:3]@contact.frame.reshape(3,3))[2]) * (1 if body==b else -1)
                    rack_upward += vertical
                    if frame.other_fixture_contact and not (surface in arena.instruments.vanes and body in arena.instruments.tip_geoms):
                        fixture_contacts.append({"t":frame.t,"robot":model.geom(body).name,
                                                 "fixture":model.geom(surface).name,"upward_N":vertical})
            rack_upward_impulse += max(0.,rack_upward)*2*model.opt.timestep
            peak_rack_upward = max(peak_rack_upward,rack_upward)
            previous = judge.state
            judge.observe(frame)
            hit = max((v for v in frame.vane if v is not None), default=None)
            if previous != judge.state or (hit is not None and (best_vane is None or hit > best_vane)):
                transitions.append({"time_s":frame.t, "state":judge.state, "grounded":list(map(bool,frame.soles)),
                                    "sole_clearance_m":frame.sole_clearance,"left_fingertip_m":frame.standing_tip_z[0],
                                    "left_vane_contact_m":frame.vane[0],"vane_contact_m":frame.vane,
                                    "fingertip_m":frame.standing_tip_z,"other_floor_support":bool(frame.fall or any(frame.hand_floor))})
            if hit is not None:
                best_vane = max(best_vane or hit,hit)
            peak_actuator_force = np.maximum(peak_actuator_force,np.abs(data.actuator_force[robot.motors]))
            peak_free_root_load = max(peak_free_root_load, float(np.abs(data.qfrc_applied).max()))
            peak_body_load = max(peak_body_load, float(np.abs(data.xfrc_applied).max()))
            if judge.state in ("complete","dnf"):
                break
        limits = np.max(np.abs(model.actuator_forcerange[robot.motors]),axis=1)
        return {"evaluation":"unranked_station_witness","task":event,"rules_revision":RULES_REVISION,
                "mujoco":mujoco.__version__,"scene_sha256":arena.scene_sha256,
                "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "state":judge.state,"reason":judge.reason,"raw_in":judge.raw if initial_geometry["admitted"] else None,
                "referee_raw_in":judge.raw,"initial_geometry":initial_geometry,"wrist_spread_rad":wrist_spread,
                "starting_root":starting_root,"standing_reach_m":judge.reach,"highest_touched_vane_m":judge.peak,
                "disallowed_fixture_contacts":fixture_contacts,"rack_positive_vertical_impulse_Ns":rack_upward_impulse,
                "peak_rack_upward_force_N":peak_rack_upward,
                "max_external_generalized_force":peak_free_root_load,"max_applied_body_wrench":peak_body_load,
                "max_fraction_of_actuator_force_limit":float((peak_actuator_force/limits).max()),
                "duration_s":data.time,"events":transitions}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite",choices=("nfl","nba"),default="nfl")
    parser.add_argument("--offset",nargs=2,type=float,metavar=("X","Y"))
    parser.add_argument("--wrist-spread",type=float,default=0.)
    parser.add_argument("--output",required=True,type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.suite,args.offset,args.wrist_spread),indent=2,allow_nan=False)+"\n")
