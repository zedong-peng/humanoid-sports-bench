"""Run independent policies against a frozen park task and emit one JSON record."""

import argparse
from contextlib import ExitStack
import hashlib
from importlib import import_module, metadata
import inspect
import json
import math
import multiprocessing
from pathlib import Path
import random
import time
import traceback

import numpy as np

from . import __version__
from .env import CONTROL_HZ, MODEL, SEATS, TASKS, SportsPark


DEFAULT_POLICY = "sports_bench.policies:hold"


def load_policy(spec):
    module, sep, name = spec.partition(":")
    if not sep or not module or not name:
        raise ValueError("A policy must be a Python module:function")
    policy = getattr(import_module(module), name)
    if not callable(policy):
        raise ValueError(f"{spec} must be callable")
    return policy


def _worker(conn, spec, seed):
    try:
        random.seed(seed)
        np.random.seed(seed % 2**32)
        policy = load_policy(spec)
        path = inspect.getsourcefile(policy)
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest() if path else None
        conn.send(("ready", digest))
        while True:
            packet = conn.recv()
            if packet is None:
                break
            tick, obs, info = packet
            conn.send(("action", (tick, policy(obs, info))))
    except EOFError:
        pass
    except Exception:
        conn.send(("error", traceback.format_exc(limit=4)))
    finally:
        conn.close()


class PolicyProcess:
    def __init__(self, spec, seed):
        ctx = multiprocessing.get_context("spawn")
        self.conn, other = ctx.Pipe()
        self.process = ctx.Process(target=_worker, args=(other, spec, seed), daemon=True)
        self.process.start()
        other.close()
        self.pending = False
        self.accepted = 0
        self.last_observation_step = None

    def ready(self):
        if not self.conn.poll(60):
            raise TimeoutError("Policy did not initialize within 60 seconds")
        kind, value = self.conn.recv()
        if kind != "ready":
            raise RuntimeError(value)
        return value

    def submit(self, tick, obs, info):
        self.conn.send((tick, obs, info))
        self.pending = True

    def action(self, wait=False):
        if not self.pending:
            return None
        if not self.conn.poll(60 if wait else 0):
            if wait:
                raise TimeoutError("Policy did not return a diagnostic action within 60 seconds")
            return None
        kind, value = self.conn.recv()
        if kind == "error":
            raise RuntimeError(value)
        self.pending = False
        self.accepted += 1
        self.last_observation_step, target = value
        return target

    def close(self):
        if self.process.is_alive():
            self.process.terminate()
        self.process.join(2)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self.conn.close()


def run(task, policy, partner, *, vision, seed, realtime, seconds=None, policy_id=None, partner_id=None):
    if seconds is not None and (not math.isfinite(seconds) or seconds <= 0):
        raise ValueError("seconds must be positive and finite")
    cap = TASKS[task][0] * CONTROL_HZ
    steps = cap if seconds is None else min(cap, max(1, math.ceil(seconds * CONTROL_HZ)))
    spec = dict(zip(SEATS, (policy, partner)))
    report = {"benchmark_version": __version__, "scene_sha256": hashlib.sha256(MODEL.read_bytes()).hexdigest(),
              "mujoco": metadata.version("mujoco"), "task": task, "seed": seed, "policies": spec,
              "policy_ids": dict(zip(SEATS, (policy_id, partner_id))),
              "clock": "realtime" if realtime else "stepped", "observation": "rgb_proprio" if vision else "proprio",
              "physics_hz": 1000, "control_hz": CONTROL_HZ, "step_limit": steps}
    with ExitStack() as stack:
        env = SportsPark(task, vision=vision)
        stack.callback(env.close)
        obs, info = env.reset(seed=seed)
        workers = {}
        for i, seat in enumerate(SEATS):
            worker = PolicyProcess(spec[seat], seed + i)
            stack.callback(worker.close)
            workers[seat] = worker
        try:
            report["policy_source_sha256"] = {seat: worker.ready() for seat, worker in workers.items()}
            held = {seat: obs[seat]["target"].copy() for seat in SEATS}
            max_lag = 0.
            start = time.monotonic()
            for tick in range(steps):
                for seat, worker in workers.items():
                    if realtime:
                        action = worker.action()
                        if not worker.pending:
                            worker.submit(tick, obs[seat], info[seat])
                    else:
                        worker.submit(tick, obs[seat], info[seat])
                        action = worker.action(wait=True)
                    if action is not None:
                        held[seat] = action
                obs, _, _, _, info = env.step(held)
                if realtime:
                    deadline = start + (tick + 1) / CONTROL_HZ
                    ahead = deadline - time.monotonic()
                    if ahead > 0:
                        time.sleep(ahead)
                    max_lag = max(max_lag, time.monotonic() - deadline)
                if not env.agents:
                    break
            wall = time.monotonic() - start
            report.update(env.report(), wall_seconds=round(wall, 4),
                          max_clock_lag_s=round(max_lag, 4) if realtime else None,
                          actions_applied={k: w.accepted for k, w in workers.items()})
            if not realtime or steps < cap:
                status = "diagnostic"
            elif max_lag > .10:
                status = "timing_invalid"
            else:
                status = "passed" if report["physical_complete"] else "incomplete"
            report["status"] = status
        except (RuntimeError, TimeoutError, EOFError, BrokenPipeError, ValueError) as error:
            report.update(env.report(), status="run_error", error=str(error))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--policy", default=DEFAULT_POLICY)
    parser.add_argument("--partner", default=DEFAULT_POLICY)
    parser.add_argument("--policy-id", help="checkpoint, model or build identifier for athlete 1")
    parser.add_argument("--partner-id", help="checkpoint, model or build identifier for athlete 2")
    parser.add_argument("--proprio-only", action="store_true", help="use only proprioception and the starter signal")
    parser.add_argument("--stepped", action="store_true", help="diagnostic clock, waits for both actions")
    parser.add_argument("--seconds", type=float, help="shorten a diagnostic run, in simulated seconds")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    result = run(args.task, args.policy, args.partner, vision=not args.proprio_only, seed=args.seed,
                 realtime=not args.stepped, seconds=args.seconds, policy_id=args.policy_id, partner_id=args.partner_id)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 2 if result["status"] in ("run_error", "timing_invalid") else int(result["status"] == "incomplete")


if __name__ == "__main__":
    raise SystemExit(main())
