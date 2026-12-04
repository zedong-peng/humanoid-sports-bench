"""Replay the six preregistered native-hand load configurations at regulation weight."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from sports_bench.gym.aft import ArmyAFT, RULES_REVISION as AFT_RULES
from sports_bench.gym.nfl import NFLCombine, RULES_REVISION as NFL_RULES
from sports_bench.referees.aft_events import Deadlift
from sports_bench.referees.nfl import BenchDrill
from tools.load_path_feasibility import station

ARCHIVE = Path("notes/2026-12-02-dex3/statics")
SELECTION = {"bench": (7, 4), "mdl": (3, 0), "sdc": (6, 15)}
BODY_ROOT = "c1/floating_base_joint"


def position_targets(rows, selected, event):
    """Keep the original fitted joint coordinates at every knot, including the chosen row."""
    positions = [np.asarray(row["joint_positions_rad"]) for row in rows]
    if event == "bench":
        # Settle on hooks, clear lip, extend, descend to chest, press, return to hooks.
        order = [0, 0, 1, 2, *range(3, 9), *range(7, 1, -1), 1, 0, 0]
    elif event == "mdl":
        order = [0, 0] + ([*range(1, 7), *range(5, -1, -1)] * 3) + [0]
    else:
        order = [0, 0, *range(1, 7), 6, 6]
    times = [0.]
    for i in order[1:]:
        duration = .58 if i in (0, len(positions)-1) else .30
        times.append(times[-1] + duration + (.24 if rows[i]["phase"] == selected["phase"] else 0.))
    return np.asarray(times), np.asarray([positions[i] for i in order])


def replay(arena, event, table, row_index, exact_release, source_hash):
    arena.reset(seed=0)
    m, d, r = arena.model, arena.data, arena.robot
    if tuple(table["joint_names"]) != tuple(r.joint_names) or arena.scene_sha256 != table["scene_sha256"]:
        raise ValueError("The sampled native joints or scene differ from the replay model")
    row = table["configurations"][row_index]
    if not row["geometrically_admissible"]:
        raise ValueError("Selected state failed the geometry screen")
    rows = [item for item in table["configurations"] if item["mode"] == row["mode"]]
    start = row if exact_release else rows[0]
    _, loads, _, _ = station(arena, event)
    neutral_load_positions = d.xpos[loads].copy()
    offset = np.asarray(start["target_payload_offset_m"])
    if not exact_release and np.any(offset):
        raise ValueError("The apparatus must start on its regulation supports")
    for body in loads:
        address = m.jnt_qposadr[m.body_jntadr[body]]
        d.qpos[address:address+3] += offset
    root = d.joint(BODY_ROOT).qpos
    root[:] = start["root"]
    initial = np.asarray(start["joint_positions_rad"])
    d.qpos[r.qpos] = initial
    d.ctrl[r.motors] = initial
    d.qvel[:] = 0.
    mujoco.mj_forward(m, d)
    if not np.allclose(d.xpos[loads], neutral_load_positions + offset, atol=1e-8):
        raise ValueError("Load offset did not reproduce the archived configuration")
    initial_xyz = d.xpos[loads].copy()
    if event == "bench":
        observer = arena.instruments
        judge = BenchDrill()
    else:
        observer = arena.observer
        judge = Deadlift() if event == "mdl" else None
    times, positions = position_targets(rows, row, event)
    end = 2. if exact_release else times[-1] + 1.2
    period = 2 * m.opt.timestep
    limits = np.abs(m.actuator_forcerange[r.motors]).max(axis=1)
    gains = m.actuator_gainprm[r.motors, 0]
    max_effort = external = legal_support_s = grip_s = bell_carry_s = 0.
    max_rise = np.zeros(len(loads))
    min_height = initial_xyz[:, 2].copy()
    first_unracked = first_lock = first_pickup = None
    was_racked = False
    digest = hashlib.sha256()
    trace = []
    jac = np.zeros((3, m.nv))
    wrist = [m.body(f"c1/{side}_wrist_yaw_link").id for side in ("left", "right")]
    lift_term = np.zeros(len(r.motors))
    # When a full pickup succeeds, continue the carry out and back without a reset.
    walker = None
    turn = False
    returned = False
    carry_distance = 0.
    carry_start = None
    for tick in range(round((end + (180. if event == "sdc" and not exact_release else 0.)) / period) + 1):
        t = float(d.time)
        height = d.xpos[loads, 2].copy()
        min_height = np.minimum(min_height, height)
        max_rise = np.maximum(max_rise, height-initial_xyz[:, 2])
        if event == "bench":
            f = observer.sample(d, "bench")
            judge.observe(f)
            grip, support = f.grips, f.bench_support
            on_hooks = f.bar_racked or f.bar_on_one_hook
            if was_racked and not on_hooks and first_unracked is None:
                first_unracked = t
            was_racked |= f.bar_racked
            details = dict(racked=f.bar_racked, one_hook=f.bar_on_one_hook,
                           locked=f.locked, chest_contact=f.bar_on_chest, phase=judge.state)
        elif event == "mdl":
            contacts = observer.contacts(d)
            f = observer.lift_frame(d, contacts, 150)
            judge.observe(f)
            grip, support = f.grasp, all(side+"_foot" in contacts[0] for side in ("left", "right"))
            if grip and f.locked and not f.grounded and first_lock is None:
                first_lock = t
            details = dict(plates_on_floor=f.grounded, ready=f.ready, locked=f.locked,
                           safety=f.safety, phase=judge.phase)
        else:
            contacts = observer.contacts(d)
            f = observer.shuttle_frame(d, contacts, False)
            grip, support = f.two_bells, all(side+"_foot" in contacts[0] for side in ("left", "right"))
            airborne = (all(g not in contacts[2] for g in observer.bell_bases)
                        and min(height-neutral_load_positions[:, 2]) > .005)
            carrying = bool(grip and airborne and f.bells_upright_at_sides)
            if tick and carrying:
                bell_carry_s += period
            if not exact_release and carrying and first_pickup is None:
                first_pickup = t
            details = dict(airborne=airborne, upright_at_sides=f.bells_upright_at_sides,
                           phase="carry" if walker is not None else "pickup")
        if tick:
            grip_s += period * bool(grip)
            legal_support_s += period * bool(support)
        if tick % 50 == 0 or t >= end:
            trace.append(dict(t=t, position_m=d.xpos[loads].tolist(), bilateral_grip=bool(grip),
                              support=bool(support), **details))
        if t + 1e-9 >= end:
            if event != "sdc" or exact_release or not carrying or returned:
                break
            if walker is None:
                from tools.unitree_station_gait import UnitreeStationGait
                walker = UnitreeStationGait(arena, Path("runs/station-feasibility/unitree"))
                carry_start = d.xpos[r.pelvis].copy()
            dx = float(d.xpos[r.pelvis, 0] - carry_start[0])
            carry_distance = max(carry_distance, dx)
            turn |= dx >= 25.
            returned = turn and dx <= 0.
        if exact_release:
            target = initial.copy()
        else:
            segment = min(int(np.searchsorted(times, t, side="right"))-1, len(times)-2)
            mix = np.clip((t-times[segment])/(times[segment+1]-times[segment]), 0., 1.)
            mix = mix*mix*(3.-2.*mix)
            target = (1.-mix)*positions[segment] + mix*positions[segment+1]
        # Bias the real shoulder and wrist motors against the genuine load. The apparatus
        # receives contact forces only. The recorded joint range and motor limits still apply.
        if tick % 5 == 0:
            lift_term[:] = 0.
            for i, body in enumerate(wrist):
                point = d.site_xpos[observer.grip_sites[i]]
                mujoco.mj_jac(m, d, jac, None, point, body)
                lift_term += jac[2, r.dofs] * (sum(table["mass_kg"]) * abs(m.opt.gravity[2]) / 2)
        if walker is not None:
            if tick % 10 == 0:
                walker.command(arena, [-.65 if turn else .65, 0., 0.])
            walker.apply(d)
            for j, name in enumerate(r.joint_names):
                if any(part in name for part in ("hand_", "shoulder_", "wrist_", "elbow_")):
                    d.ctrl[r.motors[j]] = np.clip(target[j], arena.action_space.low[j], arena.action_space.high[j])
        else:
            preload = np.clip((t-.08)/.35, 0., 1.)
            d.ctrl[r.motors] = np.clip(target + preload*lift_term/gains,
                                       arena.action_space.low, arena.action_space.high)
        digest.update(d.ctrl[r.motors].astype("<f8").tobytes())
        mujoco.mj_step(m, d, nstep=2)
        max_effort = max(max_effort, float(np.max(abs(d.actuator_force[r.motors])/limits)))
        external = max(external, float(abs(d.xfrc_applied).max()), float(abs(d.qfrc_applied).max()))
    raw = judge.raw if judge is not None and not exact_release else None
    return dict(event=event, configuration_index=row_index, selected_phase=row["phase"], grip_mode=row["mode"],
                evaluation=("exact_configuration_release" if exact_release else
                            "carry_segment_from_floor" if event=="sdc" else "station_from_regulation_supports"),
                scene_sha256=arena.scene_sha256, source_table_sha256=source_hash,
                starting_configuration=table["configurations"].index(start), initial_root=start["root"],
                initial_joint_positions_rad=initial.tolist(), initial_load_positions_m=initial_xyz.tolist(),
                load_offset_m=offset.tolist(), mass_kg=m.body_mass[loads].tolist(), gravity_m_s2=m.opt.gravity.tolist(),
                rules_revision=NFL_RULES if event == "bench" else AFT_RULES,
                judge_period_s=period, elapsed_s=t, raw=raw,
                maximum_payload_rise_m=max_rise.tolist(), minimum_payload_height_m=min_height.tolist(),
                bilateral_grip_s=grip_s, observed_support_s=legal_support_s, first_off_hooks_s=first_unracked,
                first_grounded_start_lockout_s=first_lock, gripped_upright_bells_clear_s=bell_carry_s,
                first_pickup_s=first_pickup, carry_distance_m=carry_distance, carry_returned=returned,
                attempts=judge.attempts if event=="mdl" else [], trace=trace,
                peak_actuator_fraction=max_effort, max_external_applied_input=external,
                motor_commands_sha256=digest.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event", choices=SELECTION)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    source = (ARCHIVE / (args.event + ".json")).read_bytes()
    table = json.loads(source)
    records = []
    with (NFLCombine if args.event == "bench" else ArmyAFT)(channels=()) as arena:
        for index in SELECTION[args.event]:
            for exact in (False, True):
                result = replay(arena, args.event, table, index, exact, hashlib.sha256(source).hexdigest())
                records.append(result)
                print(index, result["evaluation"], result["raw"], result["maximum_payload_rise_m"], flush=True)
    output = dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), trials=records)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False, default=lambda n:n.item())+"\n")


if __name__ == "__main__":
    main()
