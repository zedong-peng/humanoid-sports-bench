"""Replay native joint targets through the complete NBA maximum vertical jump."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from sports_bench.gym.nba import NBACombine, RULES_REVISION
from sports_bench.referees.fitness import nba_percentile
from sports_bench.referees.nba import MaxJump, ORDER
from tools.nfl_jump_witness import starting_geometry

EVENT = ORDER[1]


def replay(arena, root, initial, targets, standing_reach):
    arena.reset(seed=0)
    model, data, robot, instruments = arena.model, arena.data, arena.robot, arena.instruments
    if (root.shape != (7,) or not np.isfinite(root).all() or not np.isclose(np.linalg.norm(root[3:]), 1.)
            or initial.shape != (len(robot.motors),) or targets.ndim != 2 or len(targets) == 0
            or targets.shape[1] != len(robot.motors) or not np.isfinite(initial).all()
            or not np.isfinite(targets).all() or np.any(initial < arena.action_space.low)
            or np.any(initial > arena.action_space.high) or np.any(targets < arena.action_space.low)
            or np.any(targets > arena.action_space.high)):
        raise ValueError("Invalid native root pose or motor targets")
    data.joint("c1/floating_base_joint").qpos[:] = root
    data.qpos[robot.qpos] = initial
    data.qvel[:] = 0.
    data.ctrl[robot.motors] = initial
    mujoco.mj_forward(model, data)
    initial_geometry = starting_geometry(model, data, instruments.robot_geoms)
    judge = MaxJump(standing_reach)
    limits = np.max(abs(model.actuator_forcerange[robot.motors]), axis=1)
    force = np.zeros(6)
    period = 2 * model.opt.timestep
    anchor = None
    swing_clearance = [0., 0.]
    single_foot_step = None
    rack_impulse = peak_effort = external = 0.
    airborne_samples = 0
    contacts, trace = [], []
    for tick in range(len(targets) + 1):
        frame = instruments.sample(data, EVENT)
        before = (judge.state, judge.stepped, judge.peak)
        judge.observe(frame)
        if judge.state == "approach":
            if anchor is None:
                anchor = frame.feet
            for side, on in enumerate(frame.soles):
                if not on and frame.soles[1-side]:
                    swing_clearance[side] = max(swing_clearance[side], frame.sole_clearance[side])
                if on and swing_clearance[side] > .005:
                    distance = float(np.linalg.norm(np.subtract(frame.feet[side], anchor[side])))
                    if single_foot_step is None and distance > .07:
                        single_foot_step = dict(time_s=frame.t, foot=("left", "right")[side],
                                                distance_m=distance, clearance_m=swing_clearance[side])
        if judge.stepped and not any(frame.soles) and min(frame.sole_clearance) > .005:
            airborne_samples += 1
        if frame.other_fixture_contact or any(frame.vane):
            upward = 0.
            for index, contact in enumerate(data.contact):
                g0, g1 = map(int, contact.geom)
                if (contact.efc_address < 0 or instruments.floor in (g0, g1)
                        or (g0 in instruments.robot_geoms) == (g1 in instruments.robot_geoms)):
                    continue
                mujoco.mj_contactForce(model, data, index, force)
                if force[0] <= .02:
                    continue
                body, fixture = (g0, g1) if g0 in instruments.robot_geoms else (g1, g0)
                upward += float((force[:3] @ contact.frame.reshape(3, 3))[2]) * (1 if body == g1 else -1)
                if fixture not in instruments.vanes or body not in instruments.tip_geoms:
                    contacts.append(dict(time_s=frame.t, robot=model.geom(body).name, fixture=model.geom(fixture).name))
            rack_impulse += max(0., upward) * period
        if (judge.state, judge.stepped, judge.peak) != before or tick % 25 == 0:
            trace.append(dict(time_s=frame.t, state=judge.state, feet=frame.soles,
                              clearance_m=frame.sole_clearance, torso_m=frame.torso,
                              tip_height_m=frame.standing_tip_z, vane_m=frame.vane))
        if tick == len(targets) or judge.state in ("complete", "dnf"):
            break
        data.ctrl[robot.motors] = targets[tick]
        mujoco.mj_step(model, data, nstep=2)
        peak_effort = max(peak_effort, float(max(abs(data.actuator_force[robot.motors]) / limits)))
        external = max(external, float(abs(data.qfrc_applied).max()), float(abs(data.xfrc_applied).max()))
    credited = judge.raw if initial_geometry["admitted"] else None
    return dict(evaluation="unranked_station_dynamics", event=EVENT, rules_revision=RULES_REVISION,
                scene_sha256=arena.scene_sha256, judge_period_s=period, initial_root=root.tolist(),
                initial_geometry=initial_geometry, state=judge.state, reason=judge.reason,
                raw_in=credited, percentile=nba_percentile(EVENT, credited) if credited is not None else None,
                standing_reach_m=standing_reach, highest_airborne_vane_m=judge.peak, stepped=judge.stepped,
                single_foot_step=single_foot_step, elapsed_s=frame.t, frames_airborne_after_step=airborne_samples,
                disallowed_fixture_contacts=contacts, rack_upward_impulse_Ns=rack_impulse,
                motor_limits_fraction=peak_effort, max_external_input=external,
                motor_sha256=hashlib.sha256(targets[:tick].astype("<f8").tobytes()).hexdigest(), trace=trace)


def evaluate(path, reference):
    reference_payload = reference.read_bytes()
    standing = json.loads(reference_payload)
    with np.load(path, allow_pickle=False) as tape, NBACombine(channels=()) as arena:
        if (standing["state"] != "complete" or standing.get("raw_in") is None or standing["task"] != ORDER[0]
                or not standing.get("initial_geometry", {}).get("admitted")
                or standing["scene_sha256"] != arena.scene_sha256 or standing["rules_revision"] != RULES_REVISION
                or tuple(tape["joint_names"].tolist()) != tuple(arena.robot.joint_names)):
            raise ValueError("Replay needs the matching completed standing trial and stock joint names")
        row = replay(arena, tape["root"], tape["initial"], tape["targets"], max(standing["standing_reach_m"]))
        return dict(row, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    standing_trial_sha256=hashlib.sha256(reference_payload).hexdigest(),
                    tape_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tape", type=Path)
    parser.add_argument("--standing", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.tape, args.standing), indent=2, allow_nan=False) + "\n")
