"""Measure the packaged gym with independent mechanical fixtures. Run with python -m tools.measure_gym."""

import argparse
import copy
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from sports_bench.gym.build import SCENE, STATIONS
from sports_bench.gym.env import EmbodiedGym
from sports_bench.gym.machines import SMITH_MASS, SMITH_PEG_STEP, SMITH_TILT
from sports_bench.gym.mjcf import node
from sports_bench.gym.weights import BENCH_HOOKS, dumbbell_name


def ramp(time, start, duration):
    u = float(np.clip((time - start) / duration, 0, 1))
    return u * u * (3 - 2 * u)


def contact_z(model, data, load_geoms, supports):
    """Sum the world vertical contact force on a load from the named supports."""
    force = np.empty(6)
    result = 0.0
    for i, contact in enumerate(data.contact):
        a, b = contact.geom
        if a in supports and b in load_geoms:
            sign = 1
        elif b in supports and a in load_geoms:
            sign = -1
        else:
            continue
        mj.mj_contactForce(model, data, i, force)
        result += sign * (force[:3] @ contact.frame.reshape(3, 3)[:, 2])
    return result


def approach_routes(env):
    """Sweep a 0.60 m wide upright envelope along a route to each station in the reset layout."""
    env.reset()
    rig = mj.MjSpec.from_file(str(SCENE))
    rig.delete(rig.key("entrance"))
    probe = rig.worldbody.add_body(name="route_probe", mocap=True)
    # An additional 4 cm covers half the distance between consecutive test positions.
    probe.add_geom(
        name="route_probe",
        type=mj.mjtGeom.mjGEOM_CYLINDER,
        size=[0.34, 0.805, 0],
        contype=0,
        conaffinity=0,
    )
    m = rig.compile()
    d = mj.MjData(m)
    d.qpos[:] = env.data.qpos
    mj.mj_forward(m, d)
    probe_id = m.geom("route_probe").id
    mocap = m.body("route_probe").mocapid[0]
    robot_root = m.body("c1/pelvis").id
    obstacles = np.flatnonzero(
        (m.geom_contype != 0)
        & (m.body_rootid[m.geom_bodyid] != robot_root)
        & (np.arange(m.ngeom) != m.geom("floor").id)
    )
    lengths = {}
    for station in STATIONS.keys() - {"entrance"}:
        start = d.site("approach_entrance").xpos[:2].copy()
        goal = d.site("approach_" + station).xpos[:2].copy()
        waypoints = [(0.0, goal[1]), goal]
        if station in ("dumbbells", "plate_tree_west"):
            waypoints = [(0.0, 1.55), (-5.12, 1.55), (-5.12, goal[1]), goal]
        length = 0.0
        for end in waypoints:
            distance = np.linalg.norm(end - start)
            for xy in np.linspace(start, end, 1 + int(np.ceil(distance / 0.08))):
                d.mocap_pos[mocap] = [*xy, 0.845]
                mj.mj_kinematics(m, d)
                nearby = (
                    np.linalg.norm(
                        d.geom_xpos[obstacles] - d.geom_xpos[probe_id], axis=1
                    )
                    < m.geom_rbound[obstacles] + m.geom_rbound[probe_id]
                )
                for other in obstacles[nearby]:
                    if mj.mj_geomDistance(m, d, probe_id, other, 0.001, None) < 0:
                        raise ValueError(
                            f"Blocked route to {station} at {xy.round(2)} by {m.geom(other).name or m.body(m.geom_bodyid[other]).name}"
                        )
            start = np.asarray(end)
            length += distance
        lengths[station] = round(float(length), 2)
    return dict(sorted(lengths.items()))


def dumbbell_cycle(env):
    """Replay the archived twin-slide carriage against the current equipment."""
    env.reset()
    kg = 5.0
    name = dumbbell_name(kg, "left")
    center = env.data.geom(name + "_grip").xpos.copy()
    source = ET.parse(SCENE).getroot()
    wrist = ET.parse(SCENE.with_name("twin-slide-carriage.xml")).getroot()
    actuators = source.find("actuator")
    source.remove(source.find("keyframe"))
    stage = node(
        source.find("worldbody"),
        "body",
        name="fixture",
        pos=(center + [0, 0, 0.173]).tolist(),
    )
    node(stage, "inertial", pos=(0, 0, 0), mass=0.2, diaginertia=(0.001, 0.001, 0.001))
    for axis, label in (([0, 0, 1], "up"), ([1, 0, 0], "out")):
        node(
            stage,
            "joint",
            name=label,
            type="slide",
            axis=axis,
            damping=0.4,
            armature=0.05,
        )
        node(actuators, "position", name=label, joint=label, kp=9000, kv=65)
    palm = node(stage, "frame", euler=(0, np.pi / 2, 0))
    for piece in wrist:
        if piece.get("name") in (
            "c1/right_gripper_mount",
            "c1/right_jaw_left",
            "c1/right_jaw_right",
        ):
            clone = copy.deepcopy(piece)
            for child in clone.iter():
                child.set("name", child.get("name").replace("c1/right_", "fixture_"))
            palm.append(clone)
    jaw_names = []
    for side in ("left", "right"):
        motor = copy.deepcopy(wrist.find(f"actuator/general[@name='c1/right_jaw_{side}']"))
        name_on_fixture = f"fixture_jaw_{side}"
        motor.set("name", name_on_fixture)
        motor.set("joint", name_on_fixture)
        actuators.append(motor)
        jaw_names.append(name_on_fixture)
    spec = mj.MjSpec.from_string(ET.tostring(source, encoding="unicode"))
    spec.modelfiledir = str(SCENE.parent) + "/"
    m = spec.compile()
    # Keep the shelf reaction available after the supported weight reaches rest.
    m.opt.enableflags &= ~int(mj.mjtEnableBit.mjENBL_SLEEP)
    d = mj.MjData(m)
    d.qpos[: env.model.nq] = env.data.qpos
    d.ctrl[: env.model.nu] = env.data.ctrl
    for jaw in jaw_names:
        d.qpos[m.joint(jaw).qposadr[0]] = 0.024
    jaw_motors = [m.actuator(jaw).id for jaw in jaw_names]
    up, out = m.actuator("up").id, m.actuator("out").id
    mj.mj_forward(m, d)
    body = m.body(name).id
    geoms = set(np.flatnonzero(m.geom_bodyid == body))
    rails = {m.geom("rack_rail_0_front").id, m.geom("rack_rail_0_rear").id}
    jaws = {m.geom(jaw).id for jaw in jaw_names}
    metrics = {
        "mass_kg": kg,
        "jaw_motor_limit_N": float(m.actuator_forcerange[jaw_motors[0], 1]),
    }
    for tick in range(7600):
        t = tick * m.opt.timestep
        d.ctrl[jaw_motors] = 0.024 * (1 - ramp(t, 0.12, 0.22) + ramp(t, 6.60, 0.30))
        d.ctrl[up] = 0.22 * (ramp(t, 0.5, 1.35) - ramp(t, 5.05, 1.35)) + 0.12 * ramp(
            t, 6.95, 0.45
        )
        d.ctrl[out] = 0.31 * (ramp(t, 1.95, 1.10) - ramp(t, 3.64, 1.15))
        mj.mj_step(m, d)
        if tick == 3300:
            dx, _, dz = d.xpos[body] - center
            metrics.update(
                lift_m=dz,
                outward_m=dx,
                jaw_support_N=contact_z(m, d, geoms, jaws),
                shelf_support_at_top_N=contact_z(m, d, geoms, rails),
            )
    metrics.update(
        return_error_m=np.linalg.norm(d.xpos[body] - center),
        shelf_support_after_release_N=contact_z(m, d, geoms, rails),
        jaw_support_after_release_N=contact_z(m, d, geoms, jaws),
    )
    return metrics


def bench_loading(env):
    """Start two plates aligned outside the free bar. Slide them on, release, then draw them clear again."""
    env.reset()
    m, d = env.model, env.data
    mj.mj_step(m, d, nstep=220)
    bar = m.body("bench_bar").id
    bar_geoms = set(np.flatnonzero(m.geom_bodyid == bar))
    cups = {m.geom(name).id for name in BENCH_HOOKS}
    metrics = {"empty_support_N": contact_z(m, d, bar_geoms, cups)}
    center = d.xpos[bar].copy()
    plates = []
    for sign, side in ((-1, "left"), (1, "right")):
        joint = m.joint(f"plate_10kg_{side}")
        body = m.body(f"plate_10kg_{side}").id
        q = int(joint.qposadr[0])
        v = int(joint.dofadr[0])
        d.qpos[q : q + 7] = [*list(center + [sign * 1.19, 0, 0]), 1, 0, 0, 0]
        d.qvel[v : v + 6] = 0
        plates.append((sign, body, q, v))
    mj.mj_forward(m, d)
    g = -m.opt.gravity[2]
    target_quat = np.array([1.0, 0.0, 0.0, 0.0])
    rot_error = np.empty(3)
    for tick in range(3400):
        t = tick * m.opt.timestep
        distance = 1.19 - 0.415 * (ramp(t, 0.08, 0.84) - ramp(t, 2.21, 0.83))
        # Transfer all load to the sleeve, then take its weight before pulling axially.
        supported = 1 - ramp(t, 1.06, 0.22) + ramp(t, 1.86, 0.23)
        for sign, body, q, v in plates:
            target = center + [sign * distance, 0, 0]
            force = 6500 * (target - d.qpos[q : q + 3]) - 220 * d.qvel[v : v + 3]
            force[2] += m.body_mass[body] * g
            mj.mju_subQuat(rot_error, target_quat, d.qpos[q + 3 : q + 7])
            torque = d.xmat[body].reshape(3, 3) @ (
                40 * rot_error - 2 * d.qvel[v + 3 : v + 6]
            )
            d.xfrc_applied[body, :3] = supported * force
            d.xfrc_applied[body, 3:] = supported * torque
        mj.mj_step(m, d)
        if tick == 1660:
            metrics["loaded_support_N"] = contact_z(m, d, bar_geoms, cups)
            metrics["loaded_plate_offsets_m"] = [
                abs(d.xpos[b, 0] - d.xpos[bar, 0]) for _, b, _, _ in plates
            ]
    metrics["unloaded_support_N"] = contact_z(m, d, bar_geoms, cups)
    metrics["unloaded_plate_offsets_m"] = [
        abs(d.xpos[b, 0] - d.xpos[bar, 0]) for _, b, _, _ in plates
    ]
    return metrics


def cable_pull(env, side, kg, height):
    env.reset(options={"stack_kg": {side: kg}, "pulley_height_m": {side: height}})
    m, d = env.model, env.data
    mj.mj_step(m, d, nstep=150)
    name = f"cable_{side}"
    joint = m.joint(name + "_handle")
    q = int(joint.qposadr[0]) + 2
    v = int(joint.dofadr[0]) + 2
    body = m.body(name + "_handle").id
    selected = m.joint(f"{name}_plate_{kg // 5}").qposadr[0]
    idle = m.joint(
        "cable_" + ("right" if side == "left" else "left") + "_plate_1"
    ).qposadr[0]
    start, stack0 = d.qpos[[q, selected]]
    for tick in range(1700):
        target = start - 0.4 * ramp(tick * m.opt.timestep, 0.0, 1.0)
        d.xfrc_applied[body, 2] = 8000 * (target - d.qpos[q]) - 140 * d.qvel[v]
        mj.mj_step(m, d)
    tendon = m.tendon(name).id
    indices = (d.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_TENDON) & (
        d.efc_id == tendon
    )
    return {
        "selected_kg": kg,
        "handle_travel_m": start - d.qpos[q],
        "stack_rise_m": d.qpos[selected] - stack0,
        "unselected_motion_m": d.qpos[
            m.joint(f"{name}_plate_{kg // 5 + 1}").qposadr[0]
        ],
        "other_stack_motion_m": d.qpos[idle],
        "tension_N": float(d.efc_force[indices].sum()),
    }


def smith_cycle(env):
    env.reset()
    m, d = env.model, env.data
    mj.mj_step(m, d, nstep=400)
    bar = m.body("smith_bar").id
    slide = m.joint("smith_slide")
    twist = m.joint("smith_twist")
    qs, vs = slide.qposadr[0], slide.dofadr[0]
    qh, vh = twist.qposadr[0], twist.dofadr[0]
    start = d.xpos[bar].copy()

    def guide(pos, angle):
        for _ in range(650):
            d.qfrc_applied[vs] = (
                SMITH_MASS * 9.81 * np.cos(SMITH_TILT)
                + 1600 * (pos - d.qpos[qs])
                - 130 * d.qvel[vs]
            )
            d.qfrc_applied[vh] = 18 * (angle - d.qpos[qh]) - 1.8 * d.qvel[vh]
            mj.mj_step(m, d)

    guide(0.06, 0)
    guide(0.06, 1.03)
    high = d.xpos[bar].copy()
    guide(-0.19, 1.03)
    delta = high - d.xpos[bar]
    next_peg = -SMITH_PEG_STEP + 0.04
    guide(next_peg, 1.03)
    guide(next_peg, 0)
    d.qfrc_applied[:] = 0
    mj.mj_step(m, d, nstep=750)
    reracked = d.xpos[bar].copy()
    guide(next_peg, 0)
    guide(next_peg, 1.03)
    # Drop the unlocked carriage. The fixture holds only rotation to keep hooks clear.
    d.qfrc_applied[vs] = 0
    for _ in range(850):
        d.qfrc_applied[vh] = 18 * (1.03 - d.qpos[qh]) - 1.8 * d.qvel[vh]
        mj.mj_step(m, d)
    stops = {m.geom(f"smith_stop_{sign}").id for sign in (-1, 1)}
    blocks = set(np.flatnonzero(m.geom_bodyid == m.body("smith_carriage").id))
    return {
        "free_travel_m": delta[2],
        "guide_angle_deg": np.degrees(np.arctan2(delta[1], delta[2])),
        "rerack_spacing_m": start[2] - reracked[2],
        "rest_on_stops_height_m": d.xpos[bar, 2],
        "stop_support_N": contact_z(m, d, blocks, stops),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    env = EmbodiedGym()
    try:
        result = {
            "scene_sha256": hashlib.sha256(SCENE.read_bytes()).hexdigest(),
            "mujoco": mj.__version__,
            "approach_route_lengths_m": approach_routes(env),
            "dumbbell_5kg": dumbbell_cycle(env),
            "bench_two_10kg_plates": bench_loading(env),
            "cable_left": cable_pull(env, "left", 20, 1.30),
            "cable_right": cable_pull(env, "right", 40, 1.45),
            "smith": smith_cycle(env),
        }
    finally:
        env.close()
    result = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
