"""Run three reactive shuttle trials on the NBA court without a reset between trials."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from sports_bench.gym.nba import NBACombine, RULES_REVISION
from sports_bench.gym.nba_venue import ORIGINS
from sports_bench.referees.nba import LANE, ORDER
from tools.evaluate_groot import ArenaG1, WBC_DIGESTS
from tools.unitree_station_gait import DIGESTS, UnitreeStationGait

EVENT = ORDER[-1]
ROOT = Path(__file__).resolve().parents[1]


def evaluate(seed, limit, journal=None):
    with NBACombine(channels=()) as arena:
        arena.reset(seed=seed)
        m, d, r = arena.model, arena.data, arena.robot
        origin = np.asarray(ORIGINS[EVENT])
        root = d.joint("c1/floating_base_joint").qpos
        root[:2] = origin
        root[3:] = (1., 0., 0., 0.)
        mujoco.mj_forward(m, d)
        root[2] -= min(arena.instruments.sample(d, EVENT).sole_clearance) - .00001
        mujoco.mj_forward(m, d)
        start = root.tolist()
        arena._move(EVENT, origin)
        gait = UnitreeStationGait(arena, ROOT / "runs/station-feasibility/unitree")
        stand = ArenaG1(r.joint_names, ROOT / "runs/groot17/wbc")
        upright_target = np.clip(d.ctrl[r.motors], arena.action_space.low, arena.action_space.high)
        standing_order = dict(navigate_command=np.zeros(3), base_height_command=np.array([.74]))
        for side in ("left", "right"):
            standing_order[side + "_arm"] = upright_target[stand.arms[side]]
            standing_order[side + "_hand"] = upright_target[stand.fingers[side]]
        peak_effort = external = 0.
        limits = np.max(abs(m.actuator_forcerange[r.motors]), axis=1)
        motor_digest = hashlib.sha256()
        cues, phases = [], []
        last_phase = locked_trial = None
        holding = False
        for tick in range(round(limit * 500) + 1):
            arena._referee()
            if arena.stage != EVENT:
                break
            judge = arena.judge
            index = len(arena.attempts[EVENT])
            xy = d.xpos[r.torso, :2] - origin
            observed = arena.instruments.sample(d, EVENT) if tick % 10 == 0 else None
            if journal is not None and tick % 500 == 0:
                print(json.dumps(dict(t=float(d.time), trial=index + 1, state=judge.state, leg=judge.leg,
                                      xy=xy.tolist(), upright=r.upright(d), soles=observed.soles, feet=observed.feet,
                                      holding=holding)), file=journal, flush=True)
            if (index, judge.state, judge.leg) != last_phase:
                last_phase = (index, judge.state, judge.leg)
                phases.append(dict(time_s=float(d.time), trial=index + 1, state=judge.state,
                                   leg=judge.leg, torso_m=xy.tolist()))
            if tick == round(limit * 500):
                break
            if tick % 10 == 0:
                velocity = np.zeros(2)
                feet_y = [foot[1] for foot in observed.feet]
                centered = min(feet_y) < -.015 and max(feet_y) > .015 and abs(xy[0]) < .54
                if judge.state == "setup" and index:
                    if centered and abs(d.qvel[r.root_dof + 1]) < .33:
                        locked_trial = index
                    if max(abs(xy)) > .53 or not min(feet_y) < 0. < max(feet_y):
                        locked_trial = None
                    velocity = np.clip(-1.4 * np.array([xy[0], np.mean(feet_y)])
                                       - .65 * d.qvel[r.root_dof:r.root_dof + 2], -.50, .50)
                elif judge.state == "running":
                    if len(cues) == index:
                        cues.append(dict(trial=index + 1, time_s=judge.cue_at, side=judge.side))
                    direction = judge.side * (-1 if judge.leg == 1 else 1)
                    goal_y = direction * (LANE / 2 + .36 if judge.leg < 2 else .40)
                    velocity[0] = np.clip(-1.8 * xy[0] - .55 * d.qvel[r.root_dof], -.52, .52)
                    velocity[1] = np.clip(1.3 * (goal_y - xy[1]), -.76, .76)
                axes = d.xmat[r.torso].reshape(3, 3)
                heading = math.atan2(axes[1, 0], axes[0, 0])
                gait.command(arena, np.r_[axes[:2, :2].T @ velocity, np.clip(-3. * heading, -1.2, 1.2)])
                holding = bool(index and (judge.state == "set" or (judge.state == "setup" and locked_trial == index)))
                if holding:
                    gravity = -d.xmat[r.pelvis].reshape(3, 3)[2]
                    state = dict(joint_pos=d.qpos[r.qpos], joint_vel=d.qvel[r.dofs], target=upright_target,
                                 gravity=gravity, base_angular_vel=d.qvel[r.root_dof + 3:r.root_dof + 6])
                    upright_target = np.clip(stand.motors(state, standing_order), arena.action_space.low, arena.action_space.high)
            if holding:
                d.ctrl[r.motors] = upright_target
            else:
                gait.apply(d)
            motor_digest.update(np.asarray(d.ctrl[r.motors], dtype="<f8").tobytes())
            mujoco.mj_step(m, d, nstep=2)
            peak_effort = max(peak_effort, float(max(abs(d.actuator_force[r.motors]) / limits)))
            external = max(external, float(abs(d.qfrc_applied).max()), float(abs(d.xfrc_applied).max()))
        trials = arena.attempts[EVENT]
        winner = arena.results.get(EVENT, {})
        return dict(evaluation="unranked_station_dynamics", event=EVENT, rules_revision=RULES_REVISION,
                    scene_sha256=arena.scene_sha256, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    seed=seed, reset_count=1, initial_root=start, limit_s=limit, elapsed_s=float(d.time),
                    opportunities_completed=len(trials), valid_trials=sum(t["status"] == "complete" for t in trials),
                    raw_s=winner.get("raw") if len(trials) == 3 else None,
                    percentile=winner.get("percentile") if len(trials) == 3 else None,
                    trials=trials, cue_starts=cues, phases=phases, motor_limits_fraction=peak_effort,
                    max_external_input=external, motor_sha256=motor_digest.hexdigest(),
                    release_sha256={"unitree": DIGESTS, "homie": WBC_DIGESTS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=float, default=165.)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--journal", type=argparse.FileType("w"))
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.seed, args.limit, args.journal), indent=2, allow_nan=False) + "\n")
