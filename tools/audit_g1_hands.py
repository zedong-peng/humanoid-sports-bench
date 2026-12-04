"""Exercise the actuators and fingertip collision meshes of the two pinned G1 models."""

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


MODELS = {
    "unitree_ros": (
        "de7f712acbe0b9dde77ca4e1c35183396c2a9b82",
        "robots/g1_description/g1_29dof_with_hand_rev_1_0.xml",
        "77c98e7d34e428c6cdbd1e0d665e989cbc43bf17abb8a7c048494b4bc51ead88",
    ),
    "mujoco_menagerie": (
        "79a68d43c43bf2a2b281495be4c0fe7759506db2",
        "unitree_g1/g1_with_hands.xml",
        "a6d88c9efde50e9715c71e590ce1a8d3515a0099df7f36e62add8204dae758ad",
    ),
}
MESH_CATALOG_SHA256 = "371d8477c1f0da02344c41c27c895daca1165b0b72b48c4d9d8ae5f93de1e109"
CONTROL_MODES = {mj.mjtBias.mjBIAS_NONE: "torque", mj.mjtBias.mjBIAS_AFFINE: "position"}
TIP_LINKS = [f"{side}_hand_{digit}_link" for side in ("left", "right")
             for digit in ("thumb_2", "index_1", "middle_1")]
RADIUS = 0.01


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_fingerprint(path):
    root = ET.parse(path).getroot()
    meshdir = path.parent / root.find("compiler").get("meshdir")
    files = sorted({mesh.get("file") for mesh in root.findall("asset/mesh")})
    catalog = "".join(f"{digest(meshdir / name)}  {name}\n" for name in files)
    return {"xml_sha256": digest(path), "mesh_count": len(files),
            "mesh_catalog_sha256": hashlib.sha256(catalog.encode()).hexdigest()}


def compile_with_probe(path):
    spec = mj.MjSpec.from_file(str(path.resolve()))
    probe = spec.worldbody.add_body(name="audit_probe", mocap=True, pos=[0, 0, 10])
    probe.add_geom(name="audit_sphere", type=mj.mjtGeom.mjGEOM_SPHERE, size=[RADIUS, 0, 0])
    model = spec.compile()
    model.opt.gravity[:] = 0
    return model


def test_joint(model, actuator, baseline, mode):
    joint = model.actuator_trnid[actuator, 0]
    q = model.jnt_qposadr[joint]
    v = model.jnt_dofadr[joint]
    lo, hi = model.jnt_range[joint]
    # Both upstream transmissions are direct. Force clipping is at the joint in
    # Unitree's model and at the servo output in Menagerie.
    bounds = (model.jnt_actfrcrange[joint] if model.jnt_actfrclimited[joint]
              else model.actuator_forcerange[actuator])
    data = mj.MjData(model)
    measured = []
    for sign in (-1, 1):
        mj.mj_resetData(model, data)
        data.qpos[:] = baseline.qpos
        data.ctrl[:] = baseline.ctrl
        data.ctrl[actuator] = sign * 3 * bounds[1] if mode == "torque" else (lo if sign < 0 else hi)
        mj.mj_forward(model, data)
        measured.append(float(data.qfrc_actuator[v]))

    control = mj.MjData(model)
    for state in (control, data):
        mj.mj_resetData(model, state)
        state.qpos[:] = baseline.qpos
        state.ctrl[:] = baseline.ctrl
    data.ctrl[actuator] += 0.45 * bounds[1] if mode == "torque" else 0.12
    mj.mj_step(model, control)
    mj.mj_step(model, data)
    displacement = float(data.qpos[q] - control.qpos[q])
    return {"mode": mode, "effort_bounds_Nm": bounds.tolist(), "measured_torque_Nm": measured,
            "one_step_driven_minus_control_rad": displacement,
            "passed": bool(displacement > 1e-7 and np.allclose(bounds, measured, atol=1e-7))}


def test_tip(model, link):
    data = mj.MjData(model)
    data.qpos[2] += 1
    mj.mj_forward(model, data)
    tip_mesh = model.mesh(link).id
    geom, = [i for i in range(model.ngeom) if model.geom_type[i] == mj.mjtGeom.mjGEOM_MESH
             and model.geom_dataid[i] == tip_mesh and (model.geom_contype[i] or model.geom_conaffinity[i])]
    start = model.mesh_vertadr[tip_mesh]
    points = model.mesh_vert[start:start + model.mesh_vertnum[tip_mesh]]
    verts = data.geom_xpos[geom] + points @ data.geom_xmat[geom].reshape(3, 3).T
    top = verts[np.argmax(verts[:, 2])]
    probe = model.geom("audit_sphere").id
    mocap = model.body("audit_probe").mocapid[0]
    forces = []
    for gap in (0.005, -0.001):
        data.mocap_pos[mocap] = top + [0, 0, RADIUS + gap]
        mj.mj_forward(model, data)
        normals = []
        for i, contact in enumerate(data.contact):
            if set(contact.geom) == {geom, probe}:
                wrench = np.zeros(6)
                mj.mj_contactForce(model, data, i, wrench)
                normals.append(float(wrench[0]))
        forces.append(normals)
    return {"separated_normals_N": forces[0], "overlap_normals_N": forces[1],
            "passed": not forces[0] and any(f > 0 for f in forces[1])}


def audit(path, revision, xml_sha256):
    source = source_fingerprint(path)
    if source["xml_sha256"] != xml_sha256 or source["mesh_catalog_sha256"] != MESH_CATALOG_SHA256:
        raise ValueError(f"Model assets differ from pinned revision {revision}: {path}")
    model = compile_with_probe(path)
    baseline = mj.MjData(model)
    baseline.qpos[2] += 1
    fingers = [i for i in range(model.nu) if "_hand_" in model.actuator(i).name]
    for i in fingers:
        joint = model.actuator_trnid[i, 0]
        neutral = np.mean(model.jnt_range[joint])
        baseline.qpos[model.jnt_qposadr[joint]] = neutral
        if CONTROL_MODES[model.actuator_biastype[i]] == "position":
            baseline.ctrl[i] = neutral
    joints = {model.actuator(i).name: test_joint(model, i, baseline, CONTROL_MODES[model.actuator_biastype[i]])
              for i in fingers}
    tips = {link: test_tip(model, link) for link in TIP_LINKS}
    root_free = bool(model.joint("floating_base_joint").type[0] == mj.mjtJoint.mjJNT_FREE)
    passed = (root_free and model.nu == 43 and len(joints) == 14
              and all(row["passed"] for row in [*joints.values(), *tips.values()]))
    return {"revision": revision, **source, "nq": model.nq, "nv": model.nv,
            "nu": model.nu, "root_free": root_free, "step_s": model.opt.timestep,
            "native_sensors": [model.sensor(i).name for i in range(model.nsensor)],
            "joint_tests": joints, "fingertip_contacts": tips, "passed": passed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path, help="Directory containing the two pinned checkouts")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    results = {repo: audit(args.source_dir / repo / rel, rev, xml_hash)
               for repo, (rev, rel, xml_hash) in MODELS.items()}
    record = {"mujoco": mj.__version__, "fixture": "Zero gravity, free base elevated 1 m. One native timestep per drive. Sphere radius 10 mm, target gaps +5 and -1 mm.",
              "models": results}
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    for repo, row in results.items():
        print(repo, sum(x["passed"] for x in row["joint_tests"].values()), "of 14 drives;",
              sum(x["passed"] for x in row["fingertip_contacts"].values()), "of 6 tips")
    return 0 if all(row["passed"] for row in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
