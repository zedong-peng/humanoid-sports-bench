"""Run the same drop, impulse and breakaway tests on the gym's 5 kg dumbbell in MuJoCo or Isaac Lab."""

import argparse
import json
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import numpy as np

DT = 0.002
KG = 5.0
G = 9.81
HEIGHT = 0.05  # The 5 kg head is 100 mm across flats.


def measure(rig):
    reset, force, advance, state, reported_mass = rig
    reset(0.25)
    force(10.0, 0.0, KG * G)
    advance(50)
    pos, vel = state()
    response_mass = 10.0 * (0.10) / vel[0]
    hover_error = abs(pos[2] - 0.25)
    reset(0.25)
    advance(50)
    early_z = state()[0][2]
    advance(300)
    resting_z = state()[0][2]

    def slides(newtons):
        # Independent trials prevent accumulated displacement and breakaway hysteresis.
        reset(HEIGHT + 0.0005)
        advance(100)
        start = state()[0][1]
        force(0.0, newtons, 0.0)
        advance(200)
        return state()[0][1] - start > 0.002

    lo, hi = 0.0, 1.6 * KG * G
    if slides(lo) or not slides(hi):
        raise RuntimeError("Slip threshold lies outside the tested loads")
    for _ in range(8):
        mid = (lo + hi) / 2
        if slides(mid):
            hi = mid
        else:
            lo = mid
    return {
        "reported_mass_kg": reported_mass,
        "mass_from_impulse_kg": float(response_mass),
        "hover_error_m": float(hover_error),
        "drop_in_100ms_m": float(0.25 - early_z),
        "rest_center_height_m": float(resting_z),
        "breakaway_bracket_N": [lo, hi],
    }


@contextmanager
def mujoco_rig(mu):
    import mujoco as mj

    from sports_bench.gym.contact import dumbbell_floor_contacts
    from tools.export_isaac import dumbbell_xml

    root = dumbbell_xml(KG)
    floor = ET.SubElement(
        root.find("worldbody"), "geom", name="floor", type="plane", size="2 2 .1"
    )
    floor.set("contype", "1")
    floor.set("conaffinity", "6")
    root.find("option").set("timestep", str(DT))
    ET.SubElement(root, "contact")
    dumbbell_floor_contacts(root)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.pair_friction[:, :2] = mu
    m.opt.enableflags &= ~int(mj.mjtEnableBit.mjENBL_SLEEP)
    d = mj.MjData(m)
    b = m.body("dumbbell_5kg_left").id

    def reset(z):
        mj.mj_resetData(m, d)
        d.qpos[2] = z
        mj.mj_forward(m, d)

    def force(x, y, z):
        d.xfrc_applied[b, :3] = [x, y, z]

    def advance(n):
        mj.mj_step(m, d, nstep=n)

    yield (
        reset,
        force,
        advance,
        lambda: (d.qpos[:3].copy(), d.qvel[:3].copy()),
        float(m.body_mass[b]),
    )


@contextmanager
def isaac_rig(mu, usd):
    # Kept in a separate environment from the benchmark's pinned native MuJoCo.
    import isaaclab.sim as sim_utils
    import warp as wp
    from isaaclab_ov import tensor_types as tt
    from isaaclab_ov.physics import OvPhysxCfg, OvPhysxManager
    from isaaclab_ov.sim.views.ovphysx_view import OvPhysxView
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    cfg = sim_utils.SimulationCfg(
        physics=OvPhysxCfg(), device="cpu", dt=DT, gravity=(0, 0, -G)
    )
    with sim_utils.build_simulation_context(sim_cfg=cfg) as sim:
        stage = sim_utils.get_current_stage()
        floor = UsdGeom.Cube.Define(stage, "/World/CalibrationFloor")
        floor.CreateSizeAttr(1.0)
        floor.AddTranslateOp().Set(Gf.Vec3d(0, 0, -0.05))
        floor.AddScaleOp().Set(Gf.Vec3f(4, 4, 0.1))
        UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
        weight = UsdGeom.Xform.Define(stage, "/World/Weight").GetPrim()
        weight.GetReferences().AddReference(str(usd.resolve()))
        material = UsdShade.Material.Define(stage, "/World/ContactMaterial")
        physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics.CreateStaticFrictionAttr(mu)
        physics.CreateDynamicFrictionAttr(mu)
        physics.CreateRestitutionAttr(0.0)
        for geom in [floor.GetPrim(), *Usd.PrimRange(weight)]:
            if geom.HasAPI(UsdPhysics.CollisionAPI):
                binding = UsdShade.MaterialBindingAPI.Apply(geom)
                binding.Bind(
                    material, UsdShade.Tokens.strongerThanDescendants, "physics"
                )
        bodies = [
            str(prim.GetPath())
            for prim in Usd.PrimRange(weight)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI)
        ]
        if len(bodies) != 1:
            raise ValueError("Calibration USD must have exactly one rigid body")
        sim.reset()
        view = OvPhysxView(
            OvPhysxManager.get_physx_instance(), prim_paths=bodies, device="cpu"
        )
        pose = view.get_attribute(tt.RIGID_BODY_POSE)
        rest_pose = pose.numpy().copy()
        velocity = wp.zeros((1, 6), dtype=wp.float32, device="cpu")
        wrench = wp.zeros((1, 9), dtype=wp.float32, device="cpu")
        applied = np.zeros(3)

        def force(x, y, z):
            applied[:] = [x, y, z]

        def reset(z):
            rest_pose[0, :3] = [0, 0, z]
            pose.assign(rest_pose)
            view.set_attribute(tt.RIGID_BODY_POSE, pose)
            view.set_attribute(tt.RIGID_BODY_VELOCITY, velocity)
            force(0.0, 0.0, 0.0)

        def advance(n):
            for _ in range(n):
                if applied.any():
                    origin = view.get_attribute(tt.RIGID_BODY_POSE).numpy()[0, :3]
                    wrench.assign(
                        np.array([[*applied, 0.0, 0.0, 0.0, *origin]], np.float32)
                    )
                    view.set_attribute(tt.RIGID_BODY_WRENCH, wrench)
                sim.step(render=False)

        def state():
            return (
                view.get_attribute(tt.RIGID_BODY_POSE).numpy()[0, :3].copy(),
                view.get_attribute(tt.RIGID_BODY_VELOCITY).numpy()[0, :3].copy(),
            )

        mass = float(view.get_attribute(tt.RIGID_BODY_MASS).numpy().ravel()[0])
        yield reset, force, advance, state, mass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=("mujoco", "isaaclab"))
    p.add_argument("--usd", type=Path)
    p.add_argument("--mu", nargs="+", type=float, default=[0.4, 0.8])
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.engine == "isaaclab" and (args.usd is None or not args.usd.is_file()):
        p.error("Isaac Lab requires --usd pointing to an exported 5 kg dumbbell")
    results = {
        "engine": args.engine,
        "version": version(args.engine),
        "dt_s": DT,
        "trials": [],
    }
    if args.engine == "isaaclab":
        results["backend"] = "OvPhysX CPU"
        results["ovphysx"] = version("ovphysx")
    for mu in args.mu:
        if not 0 < mu <= 1.4:
            p.error("mu must lie in (0, 1.4] for this fixture's test range")
        context = (
            isaac_rig(mu, args.usd) if args.engine == "isaaclab" else mujoco_rig(mu)
        )
        with context as rig:
            results["trials"].append({"mu": mu, **measure(rig)})
    result = json.dumps(results, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
