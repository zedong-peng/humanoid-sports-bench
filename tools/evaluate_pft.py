"""Continuous Marine PFT sessions and separately labelled free-root feasibility trials."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import sys
from pathlib import Path
import time
from types import SimpleNamespace

import gymnasium as gym
import mujoco
import numpy as np
import sports_bench
from sports_bench.gym.build import SCENE
from sports_bench.gym.pft import MarinePFT, NATIVE_STARTS
from sports_bench.gym.dex3 import PROFILE as HAND_MODEL
from sports_bench.referees.pft import COURSE_M, FloorOrBar, event_score

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def provenance():
    return dict(hand_model=HAND_MODEL,mujoco=mujoco.__version__,numpy=np.__version__,gymnasium=gym.__version__,seed=0,
                scene_sha256=digest(SCENE),starts_sha256=digest(NATIVE_STARTS),
                referee_sha256=digest(ROOT/"sports_bench/referees/pft.py"),
                observer_sha256=digest(ROOT/"sports_bench/gym/pft.py"),runner_sha256=digest(Path(__file__)))


def lucky_controller(folder, env, gains=False):
    from tools.pickup_policies import FILES, Lucky, match_lucky_gains, verify_assets
    verify_assets("lucky",folder,False)
    view = SimpleNamespace(home=np.array([0.,0.,0.]),data=env.data,robot=env.robot)
    actor = Lucky(folder,env.robot.joint_names,view)
    # Upper-body and rest stages send the upstream standing command.
    def act(obs):
        ids = actor.ids
        pelvis = env.data.xmat[env.robot.pelvis].reshape(3,3)
        dof = env.robot.root_dof
        vel = pelvis.T @ env.data.qvel[dof:dof+3]
        cmd = [0.4 if env.phase=="run3mi" else 0.,0.,0.]
        actor.old = actor.infer(actor.walker,[vel,obs["base_angular_vel"],obs["gravity"],
            obs["joint_pos"][ids]-actor.default,obs["joint_vel"][ids],actor.old,cmd])
        body = actor.default+actor.scale*actor.old
        body[15:] = actor.default[15:]
        targets = obs["target"].copy()
        targets[ids] = body
        return targets
    if gains:
        # The original helper takes a callable with the joint index map.
        act.ids = actor.ids
        act = match_lucky_gains(folder,act,env)
    return act,{name:entry[1] for name,entry in FILES["lucky"].items()}


def evaluate(upper,policy,bar,folder,probe_path,worker_threads=4):
    probe = json.loads(probe_path.read_bytes())
    if probe["policy"] != policy or probe["target_distance_m"] != 50. or probe.get("hand_model") != HAND_MODEL:
        raise ValueError("The preflight must use the same robot, policy and registered 50 m course")
    elapsed = probe.get("qualified_short_finish_s")
    qualified = elapsed is not None and elapsed > 0 and 50./elapsed >= COURSE_M/1680.
    env = gym.make("EmbodiedGym-MarinePFT-v0",upper=upper,bar=bar,vision=policy=="viral").unwrapped
    resources = ExitStack()
    protocol = provenance()
    start_wall = time.perf_counter()
    try:
        obs,_ = env.reset(seed=0)
        files = {}
        if policy in ("viral","groot17"):
            from tools.pft_vision import vision_policy
            actor,files = resources.enter_context(vision_policy(policy,env,folder,lambda:env.phase,
                                                                  worker_threads=worker_threads))
        elif policy.startswith("lucky"):
            actor,files = lucky_controller(folder,env,policy=="lucky-gains")
        else:
            def actor(_obs):
                stage = env.events[env.stage] if env.phase=="recovery" else env.phase
                if stage == "run3mi":
                    return _obs["target"]
                return env.station_pose(stage)["joint_pos"]
        transitions = []
        last_phase = None
        next_report = 60.
        while env.phase != "finished":
            t = float(env.data.time)
            if env.phase != last_phase:
                transitions.append([t,env.phase])
                last_phase = env.phase
                print(f"{policy} {upper}: {env.phase} at {t:.2f} sim s",file=sys.stderr,flush=True)
            if t >= next_report:
                print(f"{policy} {upper}: {t:.0f} sim s ({time.perf_counter()-start_wall:.0f} wall s)",file=sys.stderr,flush=True)
                next_report += 60.
            if env.phase == "run3mi" and not qualified:
                env._record_stage("no_qualifying_short_run")
                continue
            if env.phase in (upper,"plank"):
                if env.judge.started is None and t-env.clock[env.phase]>=8.:
                    env.withdraw_event()
                    continue
                if env.phase=="pullup" and t-env.clock[upper]>=20. and env.judge.raw==0:
                    env.withdraw_event()
                    continue
            target = np.asarray(np.clip(actor(obs),env.action_space.low,env.action_space.high),np.float32)
            obs,_,terminal,truncated,_ = env.step(target)
            if terminal or truncated:
                break
        hashes = files.get("worker",{}).get("checkpoint_sha256",files.get("file_sha256",files))
        return dict(provenance=protocol,policy=policy,policy_file_sha256=hashes,policy_details=files,
                    evaluation="continuous_session",reset_count=1,phase_changes=transitions,
                    run_probe_sha256=digest(probe_path),run_qualified=qualified,
                    wall_s=time.perf_counter()-start_wall,scorecard=env.scorecard())
    finally:
        try:
            resources.close()
        finally:
            env.close()


def witness(station,bar,duration):
    env = MarinePFT(upper="pushup" if station=="pushup" else "pullup",bar=bar)
    try:
        env.reset(seed=0)
        if station=="plank":
            # Independent station initial condition, preceding its first dynamics step.
            env._station_pose(station)
        d,m,r = env.data,env.model,env.robot
        judge = FloorOrBar(station)
        conf=env.station_pose(station)
        reference = np.array(conf["joint_pos"])
        q = np.array(conf.get("witness_target", reference))
        d.ctrl[r.motors]=np.clip(q,env.action_space.low,env.action_space.high)
        mujoco.mj_forward(m,d)
        ref=env.sensor
        body_height=d.xpos[r.pelvis,2]
        peak_streak=streak=0.
        external = peak_effort = 0.
        limits = np.max(np.abs(m.actuator_forcerange[r.motors]), axis=1)
        record=[]
        start_wall=time.perf_counter()
        n=round(duration/.005)
        for i in range(n+1):
            f=ref.sample(d)
            judge.observe(f)
            if f.both_grips and not f.floor and not f.other_support:
                streak += .005 if i else 0.
            else:
                streak = 0.
            peak_streak=max(peak_streak,streak)
            peak_effort = max(peak_effort, float(np.max(np.abs(d.actuator_force[r.motors]) / limits)))
            external = max(external, float(np.abs(d.qfrc_applied).max()), float(np.abs(d.xfrc_applied).max()))
            if i in (0,2,4,8,16,32,64,128) or i%200==0 or judge.ended is not None:
                feet=[d.geom("c1/"+s+"_foot4_collision") for s in ("left","right")]
                toe_bottom=min(g.xpos[2]-m.geom_size[g.id,0]-m.geom_size[g.id,1]*abs(g.xmat[8]) for g in feet)
                record.append(dict(t=round(f.time,6),raw=round(judge.raw,5),floor=sorted(f.floor),
                    both_grips=f.both_grips,other_support=f.other_support,elbow_deg=round(f.elbow_degrees,3),
                    straight_line_error_m=round(f.body_error,5),toe_clearance_m=round(float(toe_bottom),5),
                    chin_minus_bar_m=round(f.chin_clearance,5),z_m=round(float(d.xpos[r.pelvis,2]),5)))
            if judge.ended is not None or i==n:
                break
            if station=="plank" and i%4==0:
                d.ctrl[r.motors]=np.clip(q+1.5*(reference-d.qpos[r.qpos]),env.action_space.low,env.action_space.high)
            mujoco.mj_step(m,d,nstep=5)
        return dict(provenance=provenance(),evaluation="independent_unranked_station_witness",
                    station=station,bar=bar,applied_forces="native position actuators only",
                    setup_profile=env.starts["profile"],initial_geometry=env.initial_geometry,
                    max_external_input=external,peak_actuator_fraction=peak_effort,
                    bar_diameter_m=2*float(m.geom_size[ref.bar,0]),robot_mass_kg=float(m.body_subtreemass[r.pelvis]),
                    sim_limit_s=duration,initial_pelvis_z_m=float(body_height),
                    score=event_score(station,judge.raw),judge=judge.record(),
                    max_loaded_bilateral_hand_streak_s=round(peak_streak,6),
                    wall_s=time.perf_counter()-start_wall,samples=record)
    finally:
        env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upper",choices=["pullup","pushup"],default="pullup")
    p.add_argument("--policy",choices=["pd","lucky","lucky-gains","viral","groot17"],default="pd")
    p.add_argument("--bar",choices=["rack","freestanding"],default="rack")
    p.add_argument("--witness",choices=["pullup","pushup","plank"])
    p.add_argument("--seconds",type=float,default=8.)
    p.add_argument("--probe",type=Path,help="Matching 50 m preflight JSON for a full session")
    p.add_argument("--folder",type=Path)
    p.add_argument("--worker-threads",type=int,default=4,choices=range(1,9))
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=witness(a.witness,a.bar,a.seconds) if a.witness else evaluate(a.upper,a.policy,a.bar,a.folder or Path("runs")/a.policy.split("-")[0],
        a.probe or Path(f"runs/pft/run-{a.policy}.json"),a.worker_threads)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
