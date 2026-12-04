"""Apply a measured axial load to the gym collar on a fixed, vertical 50 mm sleeve."""

import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from sports_bench.gym.build import SCENE
from sports_bench.gym.mjcf import node
from sports_bench.gym.weights import COLLAR_WIDTH

REFERENCE_KG = 100 * 0.45359237
GRAVITY = 9.81
SLIP_M = 0.002


def vertical_rig():
    source = ET.parse(SCENE).getroot()
    root = ET.Element("mujoco", model="collar_vertical_hold")
    node(root, "compiler", angle="radian")
    opt = node(root, "option", **source.find("option").attrib)
    opt.set("gravity", "0 0 0")
    node(root, "default").append(source.find("default/geom"))
    assets = node(root, "asset")
    load = source.find(".//body[@name='plate_10kg_right']")
    collar = source.find(".//body[@name='collar_right']")
    # The guided load plate transfers its entire weight to the collar. Its
    # open bore and contact faces come from the gym's 10 kg bumper.
    load.remove(load.find("freejoint"))
    for geom in list(load.findall("geom")):
        if geom.get("contype") == "0":
            load.remove(geom)
        else:
            geom.set("mass", str(REFERENCE_KG / 16))
    node(load, "joint", name="load", type="slide", axis=(1, 0, 0))
    world = node(root, "worldbody")
    frame = node(world, "frame", quat=(2**-0.5, 0, -(2**-0.5), 0))
    frame.append(source.find(".//geom[@name='bench_bar_sleeve_left']"))
    frame.append(collar)
    frame.append(load)
    collar.set("pos", "-0.85 0 0")
    load.set("pos", f"{-0.85 + COLLAR_WIDTH / 2 + 1.25 * 0.0254 / 2 + 0.00005} 0 0")
    for geom in frame.iter("geom"):
        geom.attrib.pop("material", None)
    for name in sorted({g.get("mesh") for g in frame.iter("geom") if g.get("mesh")}):
        assets.append(source.find(f"asset/mesh[@name='{name}']"))
    node(
        node(root, "contact"),
        "exclude",
        body1="collar_right",
        body2="collar_right_lever",
    )
    node(node(root, "equality"), "weld", name="assembly_jig", body1="collar_right")
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def plate_support(m, d):
    body = m.body("plate_10kg_right").id
    force = np.empty(6)
    total = 0.0
    for i, c in enumerate(d.contact):
        a, b = m.geom_bodyid[c.geom]
        if c.efc_address >= 0 and (a == body or b == body):
            mj.mj_contactForce(m, d, i, force)
            world_z = force[:3] @ c.frame.reshape(3, 3)[:, 2]
            total += world_z if b == body else -world_z
    return float(total)


def retention_trial(
    m, mu, stiffness, ramp_test, closed=True, hold_N=REFERENCE_KG * GRAVITY
):
    m.geom("collar_right_cam").friction[0] = mu
    m.joint("collar_right_compression").stiffness[0] = stiffness
    m.opt.gravity[:] = 0
    for name in ("collar_right", "plate_10kg_right"):
        m.tree_sleep_policy[m.body_treeid[m.body(name).id]] = (
            mj.mjtSleepPolicy.mjSLEEP_NEVER
        )
    d = mj.MjData(m)
    hinge = d.joint("collar_right_angle")
    hinge.qfrc_applied[0] = 3.5 if closed else -0.04
    mj.mj_step(m, d, nstep=500)
    hinge.qfrc_applied[0] = 0
    # Seat the guided plate at 2 N before the test. A free gap would impose
    # an impact load on the collar during an intended static measurement.
    m.opt.gravity[2] = -2.0 / REFERENCE_KG
    mj.mj_step(m, d, nstep=800)
    support = []
    for _ in range(10):
        mj.mj_step(m, d, nstep=20)
        support.append(plate_support(m, d))
    initial_support = float(np.mean(support))
    if abs(initial_support - 2.0) > 0.2:
        raise RuntimeError(
            f"Load did not seat on the assembly fixture ({initial_support:.3f} N)"
        )
    d.eq_active[m.equality("assembly_jig").id] = False
    angle = float(hinge.qpos[0])
    if closed and angle < 2.1:
        return {"closure_rad": angle, "outcome": "lever_did_not_close"}
    collar = d.body("collar_right")
    start = float(collar.xpos[2])
    max_slip = 0.0
    # A ramp finds the first sampled load at 2 mm travel. In the separate
    # hold, gravity ramps up over one second and then stays at its normal value.
    seconds = 20 if ramp_test else 61
    for step in range(1, seconds * 50 + 1):
        t = step / 50
        force = 2 + (50 * t if ramp_test else min(t, 1.0) * (hold_N - 2))
        m.opt.gravity[2] = -force / REFERENCE_KG
        mj.mj_step(m, d, nstep=20)
        max_slip = max(max_slip, start - collar.xpos[2])
        if (
            np.any(d.warning.number[mj.mjtWarning.mjWARN_BADQPOS :])
            or not np.isfinite(collar.xpos).all()
        ):
            raise RuntimeError("Unstable vertical collar trial")
        if max_slip >= SLIP_M:
            break
    return {
        "outcome": "slip" if max_slip >= SLIP_M else "held",
        "closure_rad": angle,
        "plate_load_N": force,
        "initial_plate_support_N": initial_support,
        "final_plate_support_N": plate_support(m, d),
        "elapsed_s": t,
        "peak_slip_mm": 1000 * max_slip,
    }


def sweep():
    model = vertical_rig()
    trials = []
    for mu in (0.4, 0.75, 1.05):
        for stiffness in (20000, 40000, 120000):
            trials.append(
                {
                    "cam_mu": mu,
                    "spring_N_per_m": stiffness,
                    "ramp": retention_trial(model, mu, stiffness, True),
                    "hold": retention_trial(model, mu, stiffness, False),
                }
            )
    # Isolate numerical creep by changing only the solver on a second rig.
    with_noslip = vertical_rig()
    with_noslip.opt.noslip_iterations = 3
    return {
        "mujoco": mj.__version__,
        "scene_sha256": hashlib.sha256(SCENE.read_bytes()).hexdigest(),
        "fixture_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "reference_mass_kg": REFERENCE_KG,
        "reference_hold_s": 60,
        "load_ramp_N_per_s": 50,
        "sample_hz": 50,
        "travel_criterion_mm": 1000 * SLIP_M,
        "noslip_iterations": model.opt.noslip_iterations,
        "open_control": retention_trial(model, 0.75, 40000, True, False),
        "default_sustained_loads": [
            {
                "target_N": load,
                **retention_trial(model, 0.75, 40000, False, hold_N=load),
            }
            for load in (5, 20, 60)
        ],
        "solver_control": {
            "noslip_iterations": with_noslip.opt.noslip_iterations,
            "cam_mu": 0.75,
            "spring_N_per_m": 40000,
            "target_N": 60,
            **retention_trial(with_noslip, 0.75, 40000, False, hold_N=60),
        },
        "trials": trials,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(sweep(), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result)
    print(result, end="")
