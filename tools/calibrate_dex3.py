"""Lift a free 50 mm rigid cylinder with the Unitree Dex3-1 at Earth gravity."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


DIGITS = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
CLOSED = np.array([0., .95, 1.55, -1.35, -1.6, -1.35, -1.6])
WRIST_Z = .65
RADIUS = .025
HALF_LENGTH = .055
KP, KD = 1.5, .2  # Unitree xr_teleoperate Dex3-1 LowCmd.
UPSTREAM_SHA = "77c98e7d34e428c6cdbd1e0d665e989cbc43bf17abb8a7c048494b4bc51ead88"


def fmt(values):
    return " ".join(f"{x:.10g}" for x in values)


def assemble(source, side, facing, mass, friction, center):
    xml = source.read_bytes()
    if hashlib.sha256(xml).hexdigest() != UPSTREAM_SHA:
        raise ValueError("Wrong source revision for the Dex3 calibration")
    vendor = ET.fromstring(xml)
    wrist = vendor.find(f".//body[@name='{side}_wrist_yaw_link']")
    wrist.remove(wrist.find("joint"))
    sign = 1 if side == "left" else -1
    angle = (sign * math.pi / 2 if facing == "down" else (math.pi if side == "left" else 0.))
    quat = [math.cos(angle / 2), math.sin(angle / 2), 0., 0.]
    if facing == "left":
        # Keep the cylinder horizontal in both orientations. Fingertips point down.
        q = np.empty(4)
        mj.mju_mulQuat(q, np.array([math.sqrt(.5), 0., math.sqrt(.5), 0.]), np.array(quat))
        quat = q
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, np.array(quat))
    local = np.array([center[0], -sign * center[1], 0.])
    xyz = np.array([0., 0., WRIST_Z]) + rotation.reshape(3, 3) @ local
    root = ET.Element("mujoco", model="factory_dex3_grasp")
    ET.SubElement(root, "compiler", angle="radian", meshdir=str((source.parent / "meshes").resolve()))
    ET.SubElement(root, "option", timestep=".002", integrator="implicitfast", gravity="0 0 -9.81", cone="elliptic")
    assets = ET.SubElement(root, "asset")
    meshes = {g.get("mesh") for g in wrist.iter("geom") if g.get("mesh")}
    for mesh in vendor.findall("asset/mesh"):
        if mesh.get("name") in meshes:
            assets.append(mesh)
    world = ET.SubElement(root, "worldbody")
    wrist.attrib.update(pos=fmt([0, 0, WRIST_Z]), quat=fmt(quat), mocap="true")
    world.append(wrist)
    for link in wrist.iter("body"):
        for i, geom in enumerate(link.findall("geom")):
            if geom.get("contype") == "0":
                continue
            geom.set("name", (geom.get("mesh") or link.get("name")) + "_contact")
            geom.set("friction", fmt([friction, .005, .0001]))
    actuators = ET.SubElement(root, "actuator")
    for digit in DIGITS:
        name = f"{side}_hand_{digit}_joint"
        joint = wrist.find(f".//joint[@name='{name}']")
        if digit == "thumb_1":
            bounds = [-math.radians(35), math.radians(60)] if sign == 1 else [-math.radians(60), math.radians(35)]
            joint.set("range", fmt(bounds))
        ET.SubElement(actuators, "position", name=name, joint=name, kp=str(KP), kv=str(KD))
    ET.SubElement(world, "body", name="alignment_stage", mocap="true", pos=fmt(xyz), quat=fmt(quat))
    obj = ET.SubElement(world, "body", name="test_object", pos=fmt(xyz), quat=fmt(quat))
    ET.SubElement(obj, "freejoint", name="object_joint")
    ET.SubElement(obj, "geom", name="cylinder", type="cylinder", size=fmt([RADIUS, HALF_LENGTH]),
                  mass=str(mass), friction=fmt([friction, .005, .0001]))
    ET.SubElement(ET.SubElement(root, "equality"), "weld", name="initial_support", body1="alignment_stage", body2="test_object")
    model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    return model, sign, xyz


def contact_sample(m, d, obj):
    vertical = 0.
    groups = set()
    peak_overlap = 0.
    for i, c in enumerate(d.contact):
        a, b = map(int, c.geom)
        if obj not in (a, b) or c.efc_address < 0:
            continue
        other = m.geom(b if a == obj else a).name
        f = np.empty(6)
        mj.mj_contactForce(m, d, i, f)
        if f[0] > .01:
            groups.add(next((s for s in ("thumb", "middle", "index", "palm") if s in other), "wrist"))
        vertical += (1 if b == obj else -1) * (c.frame.reshape(3, 3).T @ f[:3])[2]
        peak_overlap = max(peak_overlap, -float(c.dist))
    return sorted(groups), float(vertical), peak_overlap


def trial(source, side, facing, mass=.5, friction=.8, center=(.099, .044), closing=True):
    m, sign, initial = assemble(source, side, facing, mass, friction, center)
    d = mj.MjData(m)
    wrist = m.body(f"{side}_wrist_yaw_link").mocapid[0]
    obj = m.geom("cylinder").id
    body = m.body("test_object").id
    sample_times = (.0, .4, .6, 1.1, 1.5, 2.1, 2.4, 2.6)
    sample_steps = {round(t / m.opt.timestep) for t in sample_times}
    trace = []
    slip, min_digits, peak = 0., 4, 0.
    torque = np.zeros(7)
    contacts = []
    initial_overlap = 0.
    for k in range(1301):
        t = k * m.opt.timestep
        close = np.clip(t / .4, 0, 1) * np.clip((2.4 - t) / .3, 0, 1) if closing else 0.
        d.ctrl[:] = sign * CLOSED * close
        d.eq_active[0] = t < .6
        lift = .05 * (.5 - .5 * math.cos(math.pi * np.clip((t - .6) / .5, 0., 1.)))
        d.mocap_pos[wrist, 2] = WRIST_Z + lift
        mj.mj_forward(m, d)
        xyz = d.xpos[body].copy()
        groups, support, overlap = contact_sample(m, d, obj)
        torque = np.maximum(torque, abs(d.qfrc_actuator[m.jnt_dofadr[m.actuator_trnid[:, 0]]]))
        if k == 0:
            initial_overlap = overlap
        held = 1.1 <= t <= 2.1
        if held:
            slip = max(slip, float(np.linalg.norm(xyz - (initial + [0, 0, .05]))))
            peak = max(peak, overlap)
            min_digits = min(min_digits, len(set(groups) - {"palm", "wrist"}))
            contacts.append(support)
        if k in sample_steps:
            trace.append({"t": round(t, 3), "object_xyz_m": xyz.tolist(), "wrist_lift_m": lift,
                          "initial_support_on": bool(d.eq_active[0]), "contacts": groups,
                          "hand_vertical_N": support, "overlap_m": overlap})
        mj.mj_step(m, d)
    released_drop = trace[-3]["object_xyz_m"][2] - trace[-1]["object_xyz_m"][2]
    passed = bool(initial_overlap <= .001 and slip <= .010 and min_digits >= 2 and
                  abs(np.mean(contacts) - mass * 9.81) <= .05 * mass * 9.81 and released_drop >= .10)
    return {"side": side, "palm": facing, "mass_kg": mass,
            "palm_normal_world": ([0, 0, -1] if facing == "down" else [0, 1, 0]),
            "object_diameter_m": 2*RADIUS, "object_length_m": 2*HALF_LENGTH,
            "gravity_m_s2": 9.81, "hold_s": 1., "lift_m": .05, "finger_kp": KP, "finger_kd": KD, "friction": friction,
            "initial_center_xy_in_left_wrist_m": list(center), "close_enabled": closing,
            "initial_overlap_m": initial_overlap, "max_hold_error_m": slip, "min_digits_on_hold": min_digits,
            "mean_vertical_during_hold_N": float(np.mean(contacts)), "max_hold_overlap_m": peak,
            "release_drop_m": released_drop, "max_joint_efforts_Nm": torque.tolist(), "trace": trace,
            "passed": passed}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--xy", nargs=2, type=float, default=[.099,.044])
    p.add_argument("--sides", nargs="+", default=["left","right"])
    p.add_argument("--palms", nargs="+", default=["down","left"])
    p.add_argument("--mass", type=float, default=.5)
    p.add_argument("--friction", type=float, default=.8)
    p.add_argument("--open", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    results = [trial(args.source, s, f, args.mass, args.friction, args.xy, not args.open)
               for s in args.sides for f in args.palms]
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    for row in results:
        print(row["side"], row["palm"], row["passed"], "slip m", round(row["max_hold_error_m"], 5),
              "release drop m", round(row["release_drop_m"], 4), "digits", row["min_digits_on_hold"],
              "initial overlap m", round(row["initial_overlap_m"],5), flush=True)


if __name__ == "__main__":
    main()
