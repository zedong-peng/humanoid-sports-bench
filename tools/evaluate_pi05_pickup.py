"""Frozen pi0.5 grasp reference at the original gym entrance, using stock G1 sensor packets."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from sports_bench.gym.build import DATA, SCENE
from sports_bench.gym.dex3 import PROFILE as HAND_PROFILE
from sports_bench.gym.factory_sensors import FactorySensors, PROFILE, add_sensors, observation_space
from sports_bench.gym.pickup import PickupReturn
from tools.evaluate_nfl import INPUTS, ROOT, digest, frozen
from tools.evaluate_pickup import load_motor_replay, save_motor_replay

PROMPT = ("Walk from the gym entrance to the dumbbell rack. Take the 2.5 kg dumbbell from the left slot, "
          "lift it at least ten centimetres, hold it for one second and return it to the same slot.")


class FactoryPickup(PickupReturn):
    def __init__(self):
        super().__init__(mass_kg=2.5,side="left",max_steps=1500)
        self.factory = FactorySensors(self.model,self.robot,INPUTS)
        self.observation_space = observation_space(INPUTS,len(self.robot.motors),PROMPT)

    def _make_model(self, selector_guidance):
        root = ET.parse(SCENE).getroot()
        add_sensors(root)
        xml = ET.tostring(root,encoding="unicode")
        self.scene_hash = hashlib.sha256(xml.encode()).hexdigest()
        spec = mujoco.MjSpec.from_string(xml)
        spec.modelfiledir = str(DATA)+"/"
        return spec.compile()

    def reset(self, **kwargs):
        super().reset(**kwargs)
        self.factory.reset(self.data)
        return self.factory.read(PROMPT), {}

    def _advance_physics(self):
        for _ in range(10):
            mujoco.mj_step(self.model,self.data,nstep=2)
            self.factory.tick(self.data)

    def step(self, action):
        _,_,terminal,truncated,_ = super().step(action)
        return self.factory.read(PROMPT),0.,terminal,truncated,{}

    def close(self):
        self.factory.close()
        super().close()


def evaluate(record_at=None):
    start = time.perf_counter()
    files = {path:digest(ROOT/path) for path in (
        "tools/evaluate_pi05_pickup.py","tools/evaluate_pickup.py","tools/evaluate_nfl.py","tools/evaluate_groot.py",
        "sports_bench/gym/pickup.py","sports_bench/gym/env.py",
        "sports_bench/gym/dex3.py","sports_bench/gym/factory_sensors.py")}
    with FactoryPickup() as env:
        packet,_ = env.reset(seed=0)
        pelvis = env.data.xpos[env.robot.pelvis].copy()
        nearest = np.inf
        peak_load,grip_steps,steps = 0.,0,0
        actions = []
        with frozen("pi05",env.robot.joint_names,packet["joint_pos"].copy(),instruction=PROMPT) as (act,details):
            while True:
                target = np.clip(act(packet),env.action_space.low,env.action_space.high).astype(np.float32)
                if record_at is not None:
                    actions.append(target)
                packet,_,done,truncated,_ = env.step(target)
                hands = env.data.geom_xpos[env.fingers]
                nearest = min(nearest,np.linalg.norm(hands-env.data.geom_xpos[env.grip],axis=1).min())
                grip,_,load,_ = env._contacts()
                grip_steps += int(grip)
                peak_load = max(peak_load,load)
                steps += 1
                if done or truncated:
                    break
        result = {"evaluation":"supplementary_entrance_grasp","controller":"openpi pi05_base + HOMIE stand",
                "instruction":PROMPT,"actual_inputs":details,"sensor_profile":PROFILE,"scene_sha256":env.scene_hash,
                "end_effector":HAND_PROFILE,"mujoco_version":mujoco.__version__,
                "file_sha256":files,
                "seed":0,"reset_count":1,"control_steps":steps,"duration_s":float(env.data.time),
                "end":env.outcome,"final_phase":env.phase,"success":int(env.outcome=="success"),
                "nearest_jaw_center_to_handle_center_m":float(nearest),"opposed_grip_steps":grip_steps,
                "peak_upward_jaw_force_N":float(peak_load),
                "contact_geometry":"Two native palms and fourteen finger links. A grip requires two distinct digits or a palm and one digit on the same hand.",
                "pelvis_displacement_m":float(np.linalg.norm(env.data.xpos[env.robot.pelvis,:2]-pelvis[:2])),
                "wall_s":time.perf_counter()-start}
        if record_at is not None:
            result["replay"] = save_motor_replay(record_at, actions, env)
        return result


def verify(record_path):
    """Replay the native motor tape through the same pickup referee without a policy worker."""
    record = json.loads(record_path.read_text())
    trace = record["replay"]
    with FactoryPickup() as env:
        env.reset(seed=record["seed"])
        if env.scene_hash != record["scene_sha256"]:
            raise ValueError("Pickup scene differs from the recorded episode")
        actions = load_motor_replay(record_path, trace, env, record["control_steps"])
        grips = 0
        for target in actions:
            env.step(target)
            grips += int(env._contacts()[0])
        state_hash = hashlib.sha256(env.data.qpos.tobytes()).hexdigest()
        if (state_hash != trace["end_qpos_sha256"] or grips != record["opposed_grip_steps"]
                or env.outcome != record["end"] or env.phase != record["final_phase"]):
            raise ValueError("Pickup replay diverged from the final posture, grip count or referee result")
        return {"control_steps":env.steps,"opposed_grip_steps":grips,"end":env.outcome,
                "final_phase":env.phase,"end_qpos_sha256":state_hash}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output",type=Path)
    mode.add_argument("--verify",type=Path, help="Replay a completed JSON with its archived motor tape")
    parser.add_argument("--record-motors", action="store_true", help="Archive each clipped native motor command beside the JSON")
    args=parser.parse_args()
    if args.verify is not None:
        print(json.dumps(verify(args.verify),allow_nan=False))
        raise SystemExit(0)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    result=evaluate(args.output if args.record_motors else None)
    temporary=args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    temporary.replace(args.output)
