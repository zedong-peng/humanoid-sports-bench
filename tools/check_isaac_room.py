"""Load a converted room in Isaac Lab and measure passive drift in the first 100 ms."""

import argparse
import json
from pathlib import Path

import numpy as np
from isaaclab import sim as sim_utils
from isaaclab_ov import tensor_types as tt
from isaaclab_ov.physics import OvPhysxCfg, OvPhysxManager
from isaaclab_ov.sim.views.ovphysx_view import OvPhysxView
from pxr import Usd, UsdGeom, UsdPhysics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("usd", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = sim_utils.SimulationCfg(device="cpu", physics=OvPhysxCfg(), dt=0.001)
    with sim_utils.build_simulation_context(sim_cfg=cfg) as sim:
        root = UsdGeom.Xform.Define(
            sim_utils.get_current_stage(), "/World/Room"
        ).GetPrim()
        root.GetReferences().AddReference(str(args.usd.resolve(strict=True)))
        bodies = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        probes = {}
        for name in ("dumbbell_5kg_left", "bench_bar", "smith_carriage", "pelvis"):
            matches = [str(p.GetPath()) for p in bodies if name in p.GetName()]
            if len(matches) != 1:
                raise ValueError(
                    f"Expected exactly one rigid body matching {name}, got {matches}"
                )
            probes[name] = matches
        sim.reset()
        views = {
            n: OvPhysxView(
                OvPhysxManager.get_physx_instance(), prim_paths=paths, device="cpu"
            )
            for n, paths in probes.items()
        }

        def positions():
            return {
                n: v.get_attribute(tt.RIGID_BODY_POSE).numpy()[0, :3].astype(float)
                for n, v in views.items()
            }

        start = positions()
        for _ in range(100):
            sim.step(render=False)
        end = positions()
        result = {
            "rigid_body_prims": len(bodies),
            "dt_s": cfg.dt,
            "steps": 100,
            "sample_displacement_m": {
                n: float(np.linalg.norm(end[n] - xyz)) for n, xyz in start.items()
            },
        }
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
