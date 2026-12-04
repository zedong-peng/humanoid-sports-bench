"""Check CPU policy inference against the pinned public authors' implementations."""

import argparse
import importlib.util
import io
import json
import subprocess
from contextlib import redirect_stdout
from pathlib import Path

import mujoco as mj
import numpy as np

from tools.pickup_policies import LUCKY_REV, VIRAL_REV, Homie, verify_assets


def upstream(repo, rev, path):
    head = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "HEAD"], text=True
    ).strip()
    if head != rev:
        raise ValueError(f"Expected {rev} in {repo}, got {head}")
    spec = importlib.util.spec_from_file_location("upstream", repo / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def homie_check(source, weights):
    import torch

    torch.set_num_threads(1)
    verify_assets("viral", weights, False)
    ref = upstream(source, VIRAL_REV, "gr00t/rl/trl/modules/homie_modules.py")
    samples = np.random.default_rng(0).normal(size=(16, 6, 86)).astype(np.float32)
    result = {}
    for mode in ("walk", "stand"):
        path = weights / f"model_{mode}.pt"
        with redirect_stdout(io.StringIO()):
            actor = ref.HIMActorCritic(**ref.init_actor_critic_dict)
        actor.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)["model_state_dict"]
        )
        port = Homie(path)
        with torch.inference_mode():
            result[mode] = max(
                float(
                    np.max(
                        np.abs(
                            port(x)
                            - actor.act_inference(
                                torch.from_numpy(x.reshape(1, -1))
                            ).numpy()[0]
                        )
                    )
                )
                for x in samples
            )
    return {
        "seed": 0,
        "observations_per_actor": len(samples),
        "max_action_abs_error": result,
    }


def lucky_check(source):
    verify_assets("lucky", source, False)
    ref = upstream(source, LUCKY_REV, "run.py")
    config = json.loads((source / "model_config.json").read_bytes())
    m = mj.MjModel.from_xml_path(str(source / "scene.xml"))
    m.opt.timestep = 0.005
    ref.set_armature(m, config["joint_names"])
    d = mj.MjData(m)
    d.qpos[:7] = [-0.6, 0, 0.76, 1, 0, 0, 0]
    for i, name in enumerate(config["joint_names"]):
        d.qpos[7 + i] = config["default_joint_pos"][name]
    mj.mj_forward(m, d)
    walker = ref.ONNXPolicy(str(source / "walker.onnx"))
    with redirect_stdout(io.StringIO()):
        driver = ref.G1Controller(m, d, walker, None, None, config)
    pelvis = d.body("pelvis")
    start = pelvis.xpos.copy()
    lowest = start[2]
    # Walk away from the table on the negative world-X side.
    driver.lin_vel_x = -0.25
    for _ in range(150):
        driver.apply_pd_control(driver.step())
        mj.mj_step(m, d, nstep=4)
        lowest = min(lowest, pelvis.xpos[2])
    return {
        "simulation_s": float(d.time),
        "command_vx_m_s": driver.lin_vel_x,
        "pelvis_displacement_m": (pelvis.xpos - start).tolist(),
        "minimum_pelvis_height_m": float(lowest),
        "final_pelvis_up_z": float(pelvis.xmat[8]),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--viral-source", type=Path, required=True)
    ap.add_argument("--viral-weights", type=Path, required=True)
    ap.add_argument("--lucky-source", type=Path, required=True)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    record = {
        "viral_revision": VIRAL_REV,
        "lucky_revision": LUCKY_REV,
        "homie": homie_check(args.viral_source, args.viral_weights),
        "lucky_author_scene": lucky_check(args.lucky_source),
    }
    serialized = json.dumps(record, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(serialized)
    print(serialized, end="")
