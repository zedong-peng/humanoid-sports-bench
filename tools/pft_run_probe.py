"""CPU running diagnostic on the native gym plane. A short probe never certifies three miles."""
import argparse
from collections import deque
from contextlib import ExitStack
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from sports_bench.gym.dex3 import PROFILE as HAND_MODEL
from sports_bench.gym.env import EmbodiedGym, CONTROL_HZ
from sports_bench.referees.pft import COURSE_M, START_Y, ThreeMileRun


def run(policy, folder, duration, short_distance=50., worker_threads=4):
    env = EmbodiedGym(max_steps=round(duration * CONTROL_HZ),vision=policy=="viral")
    resources = ExitStack()
    try:
        obs, _ = env.reset(seed=0)
        robot, model, data = env.robot, env.model, env.data
        root = data.joint("c1/floating_base_joint").qpos
        root[:2] = (-.18, START_Y)
        root[3:] = (1, 0, 0, 0)
        mujoco.mj_forward(model, data)
        obs = env._observe()
        digests = {}
        if policy in ("viral","groot17"):
            from tools.pft_vision import vision_policy
            command,digests = resources.enter_context(vision_policy(policy,env,folder,lambda:"run3mi",
                                                                      worker_threads=worker_threads))
        elif policy == "pd":
            home = obs["target"].copy()
            command = lambda _: home
        else:
            from tools.pickup_policies import Lucky, FILES, match_lucky_gains, verify_assets
            verify_assets("lucky", folder, False)
            digests = {k: v[1] for k, v in FILES["lucky"].items()}
            # Keep the upstream walking network/observation construction. The sole
            # waypoint is beyond the diagnostic course, so the reacher never activates.
            from types import SimpleNamespace
            view = SimpleNamespace(home=np.array([0., START_Y, 0.]), data=data, robot=robot)
            actor = Lucky(folder, robot.joint_names, view)
            actor.waypoints = deque([np.array([short_distance + 5., START_Y])])
            command = match_lucky_gains(folder, actor, env) if policy=="lucky-gains" else actor
        race = ThreeMileRun()
        pose = data.xpos[robot.pelvis].copy()
        start_x = float(pose[0])
        race.start(data.time, *pose[:2])
        trace = [[0., *pose.tolist()]]
        speed1, speed5 = [], []
        crossed_start = None
        short_finish = None
        fall = None
        begin = time.perf_counter()
        for step in range(env.max_steps):
            action = np.clip(command(obs), env.action_space.low, env.action_space.high)
            obs,_,_,_,_ = env.step(np.asarray(action,np.float32))
            x,y,z = map(float, data.xpos[robot.pelvis])
            now = float(data.time)
            race.observe(now,x,y)
            if not robot.upright(data):
                fall = now
                break
            prev_t, prev_x = trace[-1][:2]
            if prev_x < 0 <= x and crossed_start is None:
                crossed_start = prev_t+(now-prev_t)*(-prev_x)/(x-prev_x)
            trace.append([now,x,y,z])
            for width,values in [(CONTROL_HZ,speed1),(5*CONTROL_HZ,speed5)]:
                if len(trace) > width:
                    old_t, old_x = trace[-1-width][:2]
                    values.append((x-old_x)/(now-old_t))
            if prev_x < short_distance <= x:
                short_finish = prev_t+(now-prev_t)*(short_distance-prev_x)/(x-prev_x)
                break
        return dict(policy=policy, hand_model=HAND_MODEL, probe_limit_s=duration, target_distance_m=short_distance,
                    sim_s=now, wall_s=time.perf_counter()-begin, input_file_sha256=digests,
                    start_signal_s=0., crossed_start_s=crossed_start, fall_s=fall,
                    final_forward_displacement_m=x-start_x, best_course_progress_m=race.distance_m,
                    max_forward_mps_1s=max(speed1,default=None), max_forward_mps_5s=max(speed5,default=None),
                    qualified_short_finish_s=short_finish,
                    mean_mps_from_signal=None if short_finish is None else short_distance/short_finish,
                    passing_speed_mps=COURSE_M/1680, three_mile_status="incomplete",
                    measured_full_course_s=None, pelvis_xyz_every_second=[trace[0],*trace[CONTROL_HZ::CONTROL_HZ]],
                    mujoco=mujoco.__version__, numpy=np.__version__)
    finally:
        try:
            resources.close()
        finally:
            env.close()


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy",choices=["pd","lucky","lucky-gains","viral","groot17"],required=True)
    p.add_argument("--folder",type=Path)
    p.add_argument("--worker-threads",type=int,default=4,choices=range(1,9))
    p.add_argument("--seconds",type=float,default=20.)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(run(a.policy,a.folder or Path("runs")/a.policy.split("-")[0],a.seconds,worker_threads=a.worker_threads),indent=2)+"\n")
