"""Drive the NBA sprint and lane courses from legal station starts with released joint controllers."""
import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from sports_bench.gym.nba import NBACombine, RULES_REVISION
from sports_bench.gym.nba_venue import ORIGINS
from sports_bench.referees.fitness import nba_percentile
from sports_bench.referees.nba import CORNERS, CourtRun, LANE, ORDER, SPRINT
from tools.amp_station_gait import AmpStationGait, CHECKSUM
from tools.unitree_station_gait import DIGESTS, UnitreeStationGait

ROOT = Path(__file__).resolve().parents[1]
COURSES = {"sprint": ORDER[3], "lane": ORDER[2]}


def lane_target(leg, inset):
    start, end = np.asarray(CORNERS[leg:leg + 2])
    delta = end - start
    stride_axis = int(delta[1] != 0)
    cross_axis = 1 - stride_axis
    center = np.mean(np.asarray(CORNERS[:4]), axis=0)
    target = end.copy()
    target[stride_axis] += math.copysign(.14, delta[stride_axis])
    target[cross_axis] += math.copysign(inset, center[cross_axis] - end[cross_axis])
    return target


def evaluate(route, actor, speed, inset, limit):
    event = COURSES[route]
    sprint = route == "sprint"
    origin = np.asarray(ORIGINS[event])
    yaw_goal = 0. if sprint else math.pi
    with NBACombine(channels=()) as arena:
        arena.reset(seed=0)
        m, d, r, obs = arena.model, arena.data, arena.robot, arena.instruments
        q = d.joint("c1/floating_base_joint").qpos
        q[:2] = origin + ([-.39, 0.] if sprint else [.39, inset])
        q[3:] = (math.cos(yaw_goal / 2), 0., 0., math.sin(yaw_goal / 2))
        mujoco.mj_forward(m, d)
        q[2] -= min(obs.sample(d, event).sole_clearance) - .00001
        mujoco.mj_forward(m, d)
        start = q.tolist()
        mode = AmpStationGait if actor == "amp" else UnitreeStationGait
        folder = "mjamp" if actor == "amp" else "unitree"
        controller = mode(arena, ROOT / "runs/station-feasibility" / folder)
        judge = CourtRun(event)
        motor_hash = hashlib.sha256()
        peak_effort = peak_applied = 0.
        rated = np.max(abs(m.actuator_forcerange[r.motors]), axis=1)
        flights = []
        count_free = 0
        in_flight = False
        gates = []
        transitions = []
        last_stage = None
        foot_range = [float("inf"), 0.]
        trace = []
        first_command = None
        for tick in range(round(limit * 500) + 1):
            axes = d.xmat[r.torso].reshape(3, 3)
            f = obs.sample(d, event)
            if f.other_fixture_contact or any(f.vane):
                f = replace(f, fall=True)
            feet = np.asarray(f.feet)
            lateral_stance = float((feet[0] - feet[1]) @ axes[:2, 1])
            before = judge.leg
            judge.observe(f, axes[:2, 0], lateral_stance > .025)
            stage = judge.state
            if stage != last_stage:
                transitions.append(dict(time_s=f.t, state=stage, torso_m=f.torso,
                                        soles=f.soles, hand_floor=f.hand_floor))
                last_stage = stage
            if judge.leg > before:
                gates.append(dict(leg=before + 1, time_s=judge.gates[-1], torso_m=f.torso))
            if stage == "running":
                clear = not any(f.soles) and min(f.sole_clearance) > .005
                if clear and not in_flight:
                    flights.append(f.t)
                count_free += int(clear)
                in_flight = clear
                foot_range[0] = min(foot_range[0], lateral_stance)
                foot_range[1] = max(foot_range[1], lateral_stance)
            if tick % 2500 == 0 or stage in ("complete", "dnf"):
                trace.append([f.t, *f.torso, float(axes[0, 0])])
            if stage in ("complete", "dnf") or tick == round(limit * 500):
                break
            if tick % 10 == 0:
                nav = np.zeros(3)
                if stage != "setup":
                    if first_command is None:
                        first_command = f.t
                    heading = math.atan2(axes[1, 0], axes[0, 0])
                    xy = np.asarray(f.torso[:2])
                    goal = np.array([SPRINT + 1., 0.]) if sprint else lane_target(judge.leg, inset)
                    velocity = goal - xy
                    available = min(speed, max(0., (f.t - first_command - .35) * .50))
                    velocity *= min(1.1, available / max(np.linalg.norm(velocity), 1e-9))
                    desired_yaw = yaw_goal
                    if sprint:
                        cross_track = xy[1] + .35 * d.qvel[r.root_dof + 1]
                        velocity[1] = np.clip(-1.5 * cross_track, -.8, .8)
                        desired_yaw = math.atan2(-cross_track, 1.2)
                    else:
                        cross = int(CORNERS[judge.leg][0] != CORNERS[judge.leg + 1][0])
                        correction = 2.4 * (goal[cross] - xy[cross]) - .55 * d.qvel[r.root_dof + cross]
                        velocity[cross] = np.clip(correction, -min(.57, available), min(.57, available))
                    nav[:2] = axes[:2, :2].T @ velocity
                    yaw_error = math.atan2(math.sin(desired_yaw - heading), math.cos(desired_yaw - heading))
                    nav[2] = np.clip(3 * yaw_error, -1.2, 1.2)
                controller.command(arena, nav)
            controller.apply(d)
            motor_hash.update(np.asarray(d.ctrl[r.motors], dtype="<f8").tobytes())
            mujoco.mj_step(m, d, nstep=2)
            peak_effort = max(peak_effort, float(max(abs(d.actuator_force[r.motors]) / rated)))
            peak_applied = max(peak_applied, float(abs(d.qfrc_applied).max()), float(abs(d.xfrc_applied).max()))
        return dict(evaluation="unranked_station_dynamics", event=event, rules_revision=RULES_REVISION,
                    scene_sha256=arena.scene_sha256, state=judge.state, reason=judge.reason or "observation_limit",
                    raw_s=judge.raw, percentile=nba_percentile(event, judge.raw) if judge.raw is not None else None,
                    elapsed_s=f.t, start_s=judge.started, distance_m=SPRINT if sprint else 4*(abs(CORNERS[1][0])+LANE),
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), motor_sha256=motor_hash.hexdigest(),
                    initial_root=start, control="MJAmp" if actor=="amp" else "Unitree", command_limit_mps=speed,
                    corner_inset_m=None if sprint else inset, motor_limits_fraction=peak_effort, max_external_input=peak_applied,
                    flight_starts_s=flights, bilateral_airborne_frames_500hz=count_free, airborne_clearance_m=.005,
                    stance_range_m=foot_range if math.isfinite(foot_range[0]) else None, measured_gates=gates,
                    phase_changes=transitions, trajectory_txyz_facing=trace,
                    release_sha256=CHECKSUM if actor=="amp" else DIGESTS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=COURSES, required=True)
    parser.add_argument("--actor", choices=("amp", "unitree"), required=True)
    parser.add_argument("--speed", type=float, required=True)
    parser.add_argument("--inset", type=float, default=.36)
    parser.add_argument("--limit", type=float, default=150.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.route, args.actor, args.speed, args.inset, args.limit),
                                      indent=2, allow_nan=False) + "\n")
