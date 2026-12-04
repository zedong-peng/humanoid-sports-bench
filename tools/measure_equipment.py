"""Operate the packaged collar and weight selector through the registered Gymnasium room."""

import argparse
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import mujoco as mj
import numpy as np

from sports_bench.gym.build import SCENE
from sports_bench.gym.env import CONTROL_HZ
from sports_bench.gym.machines import PIN_OUT, PIN_X, PLATE_FRONT, PLATE_KG, PLATES
from sports_bench.gym.weights import COLLAR_WIDTH
from tools.measure_gym import contact_z, ramp


class Trial:
    """Hold the G1's entrance pose while a force fixture operates the equipment at 50 Hz."""

    def __init__(self, env, options=None):
        self.env = env
        obs, self.info = env.reset(seed=0, options=options)
        self.target = obs["target"]
        self.m = env.unwrapped.model
        self.d = env.unwrapped.data

    def step(self):
        _, _, ended, truncated, self.info = self.env.step(self.target)
        if ended or truncated:
            raise RuntimeError("Equipment trial exceeded the episode")

    def settle(self, seconds):
        for _ in range(round(seconds * CONTROL_HZ)):
            self.step()


class Carrier:
    """A compliant translational and rotational grip on a loose part."""

    def __init__(self, trial, name, linear_gain, angular_gain):
        self.trial = trial
        m, d = trial.m, trial.d
        self.body = m.body(name).id
        self.pose = d.body(name)
        self.joint = d.joint(name)
        self.wrench = d.xfrc_applied[self.body]
        self.mass = m.body_subtreemass[self.body]
        self.k, self.b = linear_gain
        self.kr, self.br = angular_gain

    def hold(self, target):
        d = self.trial.d
        quat = self.joint.qpos[3:]
        rot = self.pose.xmat.reshape(3, 3)
        error = np.empty(3)
        mj.mju_subQuat(error, np.array([1.0, 0.0, 0.0, 0.0]), quat)
        force = self.k * (target - self.joint.qpos[:3]) - self.b * self.joint.qvel[:3]
        force -= self.mass * self.trial.m.opt.gravity
        # xfrc_applied acts at the body's COM. Apply the grip wrench at the bore.
        self.wrench[:3] = force
        self.wrench[3:] = rot @ (
            self.kr * error - self.br * self.joint.qvel[3:]
        ) + np.cross(self.pose.xpos - d.xipos[self.body], force)

    def move(self, target, seconds=0.8, relative_to=None):
        start = self.pose.xpos.copy()
        for frame in range(round((seconds + 0.36) * CONTROL_HZ)):
            goal = target
            if relative_to is not None:
                goal = relative_to.xpos + relative_to.xmat.reshape(3, 3) @ target
            self.hold(
                start + (goal - start) * ramp((frame + 1) / CONTROL_HZ, 0, seconds)
            )
            self.trial.step()
        self.wrench[:] = 0


def contact_normal(model, data, first, second):
    force = np.empty(6)
    total = 0.0
    for i, contact in enumerate(data.contact):
        if contact.efc_address >= 0 and set(contact.geom) == {first, second}:
            mj.mj_contactForce(model, data, i, force)
            total += force[0]
    return total


def collar_cycle(env, locked):
    """Take a 10 kg plate and a collar from their tree, test the load and return both."""
    t = Trial(env)
    m, d = t.m, t.d
    # Let the bare shaft finish rolling forward against the J-cup lips.
    t.settle(4.0)
    plate = Carrier(t, "plate_10kg_right", (6500, 230), (45, 2.5))
    collar = Carrier(t, "collar_right", (200, 6.0), (0.12, 0.005))
    bar = d.body("bench_bar")
    plate_home = plate.pose.xpos.copy()
    collar_home = collar.pose.xpos.copy()
    peg = d.geom("collar_right_peg").xpos
    # The tree's weight peg slopes upward slightly toward its free end.
    plate_approach = plate_home + [0.44, 0, 0.011]
    collar_approach = np.array([plate_approach[0], peg[1], peg[2]])
    bar_approach = bar.xpos - [1.20, 0, 0]
    plate_half = 0.5 * 1.25 * 0.0254
    plate_offset = 0.655 + plate_half
    collar_offset = plate_offset + plate_half + COLLAR_WIDTH / 2
    plate.move(plate_approach)
    plate.move(bar_approach)
    plate.move([-plate_offset, 0, 0], relative_to=bar)
    collar.move(collar_approach)
    collar.move(bar_approach)
    collar.move([-collar_offset, 0, 0], relative_to=bar)
    collar_seat = collar.pose.xpos.copy()
    hinge = m.joint("collar_right_angle").dofadr[0]
    angle = d.joint("collar_right_angle")

    def turn(torque):
        # Stabilize the housing while applying a couple across the cam hinge.
        for _ in range(25):
            collar.hold(collar_seat)
            d.qfrc_applied[hinge] = torque
            t.step()
        d.qfrc_applied[hinge] = 0
        collar.wrench[:] = 0

    turn(0.85 if locked else -0.04)
    t.settle(0.3)

    def offsets():
        axis = -bar.xmat.reshape(3, 3)[:, 0]
        return np.array(
            [(part.pose.xpos - bar.xpos) @ axis for part in (plate, collar)]
        )

    start = offsets()
    angle_before = float(angle.qpos[0])
    peak = np.zeros(2)
    load = 60.0
    duration = 0.22
    normal = []
    cam = m.geom("collar_right_cam").id
    sleeve = m.geom("bench_bar_sleeve_left").id
    for _ in range(round(duration * CONTROL_HZ)):
        plate.wrench[:3] = -load * bar.xmat.reshape(3, 3)[:, 0]
        t.step()
        peak = np.maximum(peak, np.abs(offsets() - start))
        normal.append(contact_normal(m, d, cam, sleeve))
    plate.wrench[:] = 0
    shift = offsets() - start
    angle_after = float(angle.qpos[0])
    # Support the plate at its current position and remove the collar first.
    # Take up residual velocity from the open trial before reversing direction.
    anchor = plate.pose.xpos.copy()
    for _ in range(25):
        plate.hold(anchor)
        t.step()
    plate.wrench[:] = 0
    if locked:
        collar_seat = collar.pose.xpos.copy()
        turn(-0.85)
    released_angle = float(angle.qpos[0])
    ring_geoms = np.flatnonzero(
        (m.body_rootid[m.geom_bodyid] == collar.body) & (m.geom_contype != 0)
    )
    plate_geoms = np.flatnonzero((m.geom_bodyid == plate.body) & (m.geom_contype != 0))
    collar.move(bar_approach)
    collar_clear = min(
        mj.mj_geomDistance(m, d, geom, sleeve, 0.5, None) for geom in ring_geoms
    )
    collar.move(collar_approach)
    collar.move(np.array([collar_home[0], peg[1], peg[2]]))
    t.settle(0.20)
    collar_support = contact_z(m, d, set(ring_geoms), {m.geom("collar_right_peg").id})
    plate.move(bar_approach)
    plate_clear = min(
        mj.mj_geomDistance(m, d, geom, sleeve, 0.5, None) for geom in plate_geoms
    )
    plate.move(plate_approach)
    plate.move(plate_home)
    t.settle(0.4)
    plate_support = contact_z(
        m, d, set(plate_geoms), {m.geom("plate_10kg_right_peg").id}
    )
    return {
        "axial_load_N": load,
        "load_duration_s": duration,
        "start_offsets_m": start.tolist(),
        "lever_before_rad": angle_before,
        "lever_after_rad": angle_after,
        "released_lever_rad": released_angle,
        "plate_shift_m": shift[0],
        "collar_shift_m": shift[1],
        "peak_abs_shift_m": peak.tolist(),
        "mean_cam_normal_N": np.mean(normal),
        "collar_clearance_after_removal_m": collar_clear,
        "plate_clearance_after_removal_m": plate_clear,
        "collar_return_error_m": np.linalg.norm(collar.pose.xpos - collar_home),
        "plate_return_error_m": np.linalg.norm(plate.pose.xpos - plate_home),
        "collar_peg_support_N": collar_support,
        "plate_peg_support_N": plate_support,
    }


def pull_and_return(t, side):
    """Read the downward grip force, cable tension and motion of every slab under a spring pull."""
    m, d = t.m, t.d
    kg = t.info["stack_kg"][side]
    prefix = "cable_" + side
    other = "cable_" + ("right" if side == "left" else "left")
    handle = d.joint(prefix + "_handle")
    wrench = d.xfrc_applied[m.body(prefix + "_handle").id]
    rows = [m.joint(f"{prefix}_plate_{i}").qposadr[0] for i in range(1, PLATES + 1)]
    idle = [m.joint(f"{other}_plate_{i}").qposadr[0] for i in range(1, PLATES + 1)]
    start, idle_start = d.qpos[rows].copy(), d.qpos[idle].copy()
    idle_handle = d.body(other + "_handle").xpos
    idle_handle_start = idle_handle.copy()
    z0 = handle.qpos[2]
    selected = kg // PLATE_KG
    peak_idle = peak_idle_handle = peak_unused = 0.0
    samples = []
    for frame in range(6 * CONTROL_HZ):
        sec = (frame + 1) / CONTROL_HZ
        target = 0.70 * (ramp(sec, 0, 1.3) - ramp(sec, 3.6, 1.6))
        travel = z0 - handle.qpos[2]
        wrench[2] = -max(0.0, 600 * (target - travel) + 100 * handle.qvel[2])
        t.step()
        rise = d.qpos[rows] - start
        peak_idle = max(peak_idle, np.max(np.abs(d.qpos[idle] - idle_start)))
        peak_idle_handle = max(
            peak_idle_handle, np.linalg.norm(idle_handle - idle_handle_start)
        )
        if selected < PLATES:
            peak_unused = max(peak_unused, np.max(np.abs(rise[selected:])))
        if 3.2 <= sec < 3.6:
            active = (d.efc_type == mj.mjtConstraint.mjCNSTR_LIMIT_TENDON) & (
                d.efc_id == m.tendon(prefix).id
            )
            samples.append(
                [
                    -wrench[2],
                    d.efc_force[active].sum(),
                    z0 - handle.qpos[2],
                    rise[0],
                    rise[selected - 1],
                ]
            )
    wrench[:] = 0
    grip, tension, travel, head, last = np.mean(samples, axis=0)
    return {
        "selected_kg": kg,
        "handle_force_N": grip,
        "tendon_tension_N": tension,
        "handle_travel_m": travel,
        "head_rise_m": head,
        "selected_row_rise_m": last,
        "travel_ratio": travel / head,
        "max_other_stack_motion_m": peak_idle,
        "max_other_handle_motion_m": peak_idle_handle,
        "handle_force_range_N": [
            min(row[0] for row in samples),
            max(row[0] for row in samples),
        ],
        "max_unselected_motion_m": peak_unused,
        "max_return_error_m": np.max(np.abs(d.qpos[rows] - start)),
    }


def move_pin(t, side, kg, *, vertical_error=0.0, lateral_error=0.0, pitch_deg=0.0):
    """Carry the pin by a compliant grip, then release it in the new row."""
    p = "cable_" + side
    pin = t.d.body(p + "_pin")
    free = t.info["selector_guidance"] == "free"
    if free:
        joint = t.d.joint(p + "_pin")
    else:
        out = t.d.joint(p + "_pin_out")
        height = t.d.joint(p + "_pin_z")
    mbody = t.m.body(p + "_pin")
    mouth = t.d.body(f"{p}_plate_{kg // PLATE_KG}").xpos + [PIN_X, PLATE_FRONT, 0]
    start = pin.xpos.copy()
    clear_y = mouth[1] - PIN_OUT
    above_row = np.array([mouth[0] + lateral_error, clear_y, mouth[2] + vertical_error])
    in_row = above_row.copy()
    in_row[1] = mouth[1] + 0.002
    waypoints = (np.array([start[0], clear_y, start[2]]), above_row, in_row)
    stages = []
    error = np.empty(3)
    for i, end in enumerate(waypoints):
        start = pin.xpos.copy()
        pitch = np.deg2rad(pitch_deg) if i else 0.0
        target_quat = np.array([np.cos(pitch / 2), np.sin(pitch / 2), 0.0, 0.0])
        for frame in range(CONTROL_HZ):
            u = ramp((frame + 1) / CONTROL_HZ, 0, 0.65)
            target = start + u * (end - start)
            vel = (
                joint.qvel[:3] if free else np.array([0, -out.qvel[0], height.qvel[0]])
            )
            pin.xfrc_applied[:3] = np.clip(165 * (target - pin.xpos) - 4 * vel, -6, 6)
            pin.xfrc_applied[:3] -= mbody.mass[0] * t.m.opt.gravity
            if free:
                mj.mju_subQuat(error, target_quat, joint.qpos[3:])
                torque = (
                    np.array([0.15, 0.008, 0.15]) * error
                    - np.array([0.006, 0.0003, 0.006]) * joint.qvel[3:]
                )
                pin.xfrc_applied[3:] = pin.xmat.reshape(3, 3) @ torque
            else:
                # Overcome the 1 N captive guide friction during insertion/withdrawal.
                pin.xfrc_applied[1] += np.clip(650 * (target[1] - pin.xpos[1]), -2, 2)
            t.step()
        stages.append(
            {
                "time_s": t.d.time,
                "out_m": mouth[1] - pin.xpos[1],
                "height_m": pin.xpos[2],
                "stack_kg": t.info["stack_kg"].copy(),
            }
        )
    pin.xfrc_applied[:] = 0
    t.settle(0.3)
    return stages


def selector_cycle(env):
    side = "left"
    other = "right"
    t = Trial(env, {"stack_kg": {side: 20, other: 30}})
    t.settle(0.3)
    light = pull_and_return(t, side)
    change = move_pin(t, side, 40)
    heavy = pull_and_return(t, side)
    opposite = pull_and_return(t, other)
    return {
        "side": side,
        "initial_pull": light,
        "pin_motion": change,
        "second_pull": heavy,
        "opposite_pull": opposite,
        "final_stack_kg": t.info["stack_kg"],
        "elapsed_s": t.d.time,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with gym.make("sports_bench:EmbodiedGym-v0") as env:
        result = {
            "entry_point": env.spec.id,
            "backend": "MuJoCo CPU",
            "mujoco": mj.__version__,
            "gymnasium": gym.__version__,
            "scene_sha256": hashlib.sha256(SCENE.read_bytes()).hexdigest(),
            "fixture_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "physics_step_s": env.unwrapped.model.opt.timestep,
            "fixture_hz": CONTROL_HZ,
            "seed": 0,
            "collar_open": collar_cycle(env, False),
            "collar_locked_then_released": collar_cycle(env, True),
            "selector": selector_cycle(env),
        }
    record = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(record)
    print(record, end="")


if __name__ == "__main__":
    main()
