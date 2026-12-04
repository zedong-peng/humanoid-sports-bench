"""Run frozen instruction policies from a field-test entrance on the G1 factory profile."""
import argparse
import base64
from collections import deque
from contextlib import contextmanager
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import time

import gymnasium as gym
import mujoco
import numpy as np
from PIL import Image, ImageOps

import sports_bench
from sports_bench.gym.factory_sensors import PROFILE
from sports_bench.gym.nfl import INSTRUCTION

ROOT = Path(__file__).resolve().parents[1]
COLD_START_S = 30.
INPUTS = ("encoders", "imu", "rgb")
SIX = ("shoulder_yaw_joint","shoulder_pitch_joint","elbow_joint",
       "wrist_roll_joint","wrist_pitch_joint","wrist_yaw_joint")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Pi05Upper:
    """Map ALOHA's yaw/pitch/elbow/forearm-roll/wrist-pitch/wrist-roll chain to G1."""
    def __init__(self, worker, bridge, names):
        self.worker, self.bridge = worker, bridge
        self.arms = [[names.index(side+"_"+j) for j in SIX] for side in ("left","right")]
        from tools.evaluate_groot import CLOSED
        self.fingers = [bridge.fingers[side] for side in ("left","right")]
        self.closures = (CLOSED, -CLOSED)
        self.buffer, self.chunks = deque(), []
        self.zeros = np.zeros(3,np.float32)

    def __call__(self, packet, low):
        if not self.buffer:
            state = []
            for indices,fingers,closure in zip(self.arms,self.fingers,self.closures):
                state.extend(packet["joint_pos"][indices].tolist())
                state.append(float(np.clip(1-np.dot(packet["joint_pos"][fingers],closure)/np.dot(closure,closure),0,1)))
            image = packet["rgb"]
            png = io.BytesIO()
            Image.fromarray(image).save(png,format="PNG",compress_level=1)
            data = {"instruction":packet["instruction"],"state":state,
                    "png":base64.b64encode(png.getvalue()).decode("ascii")}
            self.worker.stdin.write(json.dumps(data,allow_nan=False)+"\n")
            self.worker.stdin.flush()
            from tools.evaluate_groot import read_reply
            reply = read_reply(self.worker)
            actions = np.asarray(reply["actions"],np.float32)
            if actions.shape != (50,14) or hashlib.sha256(actions.tobytes()).hexdigest() != reply["sha256"]:
                raise ValueError("Unexpected pi05_aloha output")
            self.buffer.extend(actions)
            self.chunks.append({"rgb_sha256":hashlib.sha256(image.tobytes()).hexdigest(),
                                "capture_s":float(packet["rgb_time"]),"action_chunk_sha256":reply["sha256"]})
        row = self.buffer.popleft()
        quiet = {"navigate_command":self.zeros,"base_height_command":np.array([.74],np.float32)}
        for side in ("left","right"):
            quiet[side+"_arm"] = low["joint_pos"][self.bridge.arms[side]]
            quiet[side+"_hand"] = np.zeros(7,np.float32)
        targets = self.bridge.motors(low,quiet)
        for i,(indices,fingers,closure) in enumerate(zip(self.arms,self.fingers,self.closures)):
            targets[indices] = row[7*i:7*i+6]
            targets[fingers] = closure * (1-np.clip(row[7*i+6],0,1))
        return targets


@contextmanager
def frozen(name, names, initial, *, instruction=INSTRUCTION):
    if name=="pd":
        yield lambda packet: initial, {"streams_actually_read":["joint_pos at reset"], "weights":"none"}
        return
    from tools.evaluate_groot import ArenaG1, GrootController, WBC_DIGESTS, read_reply
    folder = (ROOT/"runs"/name).resolve()
    script = ROOT/"tools"/("pi05_worker.py" if name=="pi05" else "groot_worker.py")
    args = [str(folder/"env/bin/python"),str(script)]
    env = {**os.environ,"CUDA_VISIBLE_DEVICES":"","HF_HUB_OFFLINE":"1","NO_ALBUMENTATIONS_UPDATE":"1"}
    if name=="pi05":
        args.append(str(folder/"checkpoint"))
        env.update(PYTHONPATH=str(folder/"source/src"),JAX_PLATFORMS="cpu",OPENPI_DATA_HOME=str(folder/"cache"))
    else:
        args += ["--checkpoint",str(folder/"checkpoint"),"--qwen-config",str(folder/"qwen-config"),
                 "--device","cpu","--threads","2"]
        env.update(PYTHONPATH=str(folder/"source"))
    worker = subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
    try:
        info = read_reply(worker)
        bridge = ArenaG1(names,ROOT/"runs/groot17/wbc")
        previous = initial.copy()
        last = {}
        if name=="pi05":
            controller = Pi05Upper(worker,bridge,names)
        else:
            def resized():
                photo = Image.fromarray(last["rgb"])
                return np.asarray(ImageOps.pad(photo,(640,480),method=Image.Resampling.BILINEAR))
            controller = GrootController(worker,bridge,resized,instruction,0)
        metadata = {"worker":info,"worker_source_sha256":digest(script),"homie":WBC_DIGESTS,
                    "streams_actually_read":["instruction","head RGB","joint positions and speeds",
                                             "pelvis gyroscope","pelvis accelerometer via gravity filter"],
                    "chunks":controller.chunks}
        def act(packet):
            nonlocal previous,last
            low = dict(joint_pos=packet["joint_pos"],joint_vel=packet["joint_vel"],target=previous,
                       base_angular_vel=packet["gyro"],gravity=packet["gravity_estimate"])
            last = packet
            previous = controller(packet,low) if name=="pi05" else controller(low)
            return previous
        yield act,metadata
    finally:
        worker.stdin.close()
        if worker.wait()!=0:
            raise RuntimeError(f"{name} worker failed")


FIELD_TESTS = {"nba": ("EmbodiedGym-NBADraftCombine-v0", ("sports_bench/gym/nba.py","sports_bench/gym/nba_venue.py",
                       "sports_bench/referees/nba.py","sports_bench/gym/nfl.py","sports_bench/gym/nfl_venue.py",
                       "sports_bench/referees/nfl.py","sports_bench/referees/fitness.py","standards/tables/nba_combine.csv")),
               "nfl": ("EmbodiedGym-NFLCombine-v0", ("sports_bench/gym/nfl.py","sports_bench/gym/nfl_venue.py",
                       "sports_bench/referees/nfl.py","sports_bench/referees/fitness.py","standards/tables/nfl_combine.csv")),
               "aft": ("EmbodiedGym-ArmyAFT-v0", ("sports_bench/gym/aft.py","sports_bench/gym/aft_observer.py",
                       "sports_bench/gym/aft_venue.py","sports_bench/referees/aft.py","sports_bench/referees/aft_events.py",
                       "sports_bench/referees/run_course.py","standards/tables/aft_scores.csv"))}


def evaluate(name, *, journal=None, observe_seconds=None, suite="nfl"):
    if observe_seconds is not None and (not math.isfinite(observe_seconds) or observe_seconds <= 0):
        raise ValueError("Choose a finite positive observation window in seconds")
    channels = ("encoders",) if name=="pd" else INPUTS
    env_id,sources = FIELD_TESTS[suite]
    common = ("sports_bench/gym/factory_sensors.py","sports_bench/gym/field_session.py",
              "sports_bench/gym/field.py","sports_bench/gym/dex3.py","tools/evaluate_groot.py","tools/evaluate_nfl.py")
    source_digests = {fn:digest(ROOT/fn) for fn in (*common,*sources)}
    with gym.make(env_id,channels=channels) as wrapped:
        arena = wrapped.unwrapped
        packet,_ = wrapped.reset(seed=0)
        start = time.perf_counter()
        snapshots, motor_hash = [],hashlib.sha256()
        observed_to_cutoff = False
        written_chunks = 0
        instruction = packet["instruction"]
        with frozen(name,arena.robot.joint_names,packet["joint_pos"].copy(),instruction=instruction) as (act,details):
            if journal is not None:
                print(json.dumps({"kind":"start","controller":name,"seed":0,"scene_sha256":arena.scene_sha256,
                                  "instruction":instruction,"sensor_profile":PROFILE,
                                  "controller_details":{k:v for k,v in details.items() if k!="chunks"}},
                                 allow_nan=False),file=journal,flush=True)
            while True:
                target = np.clip(act(packet),arena.action_space.low,arena.action_space.high).astype(np.float32)
                motor_hash.update(target.tobytes())
                packet,_,end,trunc,_ = wrapped.step(target)
                now = float(arena.data.time)
                if int(now+1e-8) >= len(snapshots):
                    snapshots.append({"t":round(now,4),"pelvis_xyz":arena.data.xpos[arena.robot.pelvis].tolist(),
                                      "stage":arena.scorecard()["current_stage"]})
                    if journal is not None:
                        chunks = details.get("chunks",[])
                        card = arena.scorecard()
                        state = card["stage_state"] if "stage_state" in card else arena.judge.state
                        row = {**snapshots[-1],"scorecard":card,"event_state":state,
                               "upright":bool(arena.robot.upright(arena.data)),
                               "motor_action_sha256":motor_hash.hexdigest(),"chunk_count":len(chunks),
                               "new_chunks":chunks[written_chunks:]}
                        print(json.dumps(row,allow_nan=False),file=journal,flush=True)
                        written_chunks = len(chunks)
                if end or trunc:
                    break
                if now+1e-7 >= COLD_START_S:
                    if not arena.arrivals:
                        arena.finished,arena.reason = True,"adapter_withdrew_before_first_station"
                        break
                    if suite=="aft" and arena.prep_started is None:
                        arena.finished,arena.reason = True,"adapter_withdrew_before_preparation_drill"
                        break
                    if suite=="nba" and arena.warmup_started is None:
                        arena.finished,arena.reason = True,"adapter_withdrew_before_warmup"
                        break
                if observe_seconds is not None and now+1e-7 >= observe_seconds:
                    observed_to_cutoff = True
                    break
            card = arena.scorecard()
        card.update(robot="unitree-g1-edu-29-dex3-1-v1",controller=name,sensor_profile=PROFILE)
        return {"scorecard":card,"instruction":instruction,"seed":0,"reset_count":1,"gymnasium_id":env_id,
                "record_type":"observation_window" if observed_to_cutoff else "finished_evaluation",
                "observation_limit_s":observe_seconds,
                "controller":details,"motor_action_sha256":motor_hash.hexdigest(),"sampled_trajectory":snapshots,
                "wall_s":time.perf_counter()-start,"physics":"MuJoCo "+mujoco.__version__,
                "scene_sha256":arena.scene_sha256,"file_sha256":source_digests,
                "cold_start_withdrawal_s":COLD_START_S}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy",required=True,choices=("pd","pi05","groot17"))
    p.add_argument("--suite",default="nfl",choices=FIELD_TESTS)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--journal",type=Path,help="Flush observer-only measurements and new action digests every simulated second")
    p.add_argument("--observe-seconds",type=float,help="Measure a fixed time window without declaring a live session finished")
    a=p.parse_args()
    a.output.parent.mkdir(exist_ok=True,parents=True)
    if a.journal:
        if a.journal.resolve()==a.output.resolve():
            p.error("Choose separate output and journal paths")
        a.journal.parent.mkdir(exist_ok=True,parents=True)
        with a.journal.open("x",encoding="utf-8") as stream:
            result=evaluate(a.policy,journal=stream,observe_seconds=a.observe_seconds,suite=a.suite)
    else:
        result=evaluate(a.policy,observe_seconds=a.observe_seconds,suite=a.suite)
    part=a.output.with_suffix(".tmp")
    part.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    part.replace(a.output)
