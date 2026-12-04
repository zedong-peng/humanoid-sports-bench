"""Rerun a frozen entrance evaluation unchanged and also log the full MuJoCo state after every control step.

The evaluation itself is ``tools.evaluate_nfl.evaluate``. This wrapper only copies ``qpos`` after reset and after
each environment step, so the motor-action digest of the rerun can be compared with the archived record:

    uv run --frozen python -m tools.record_entrance_state groot17 nfl runs/nfl-groot17

writes ``runs/nfl-groot17.json`` (the normal evaluation record) and ``runs/nfl-groot17.npz`` (qpos, sim time,
motor-action and scene digests) for ``tools.render_demo states``.
"""
import functools
import importlib
import json
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np

import sports_bench  # noqa: F401
import tools.evaluate_nfl as evaluator


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    policy, suite, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    module, name = gym.spec(evaluator.FIELD_TESTS[suite][0]).entry_point.split(":")
    env_class = getattr(importlib.import_module(module), name)
    frames, times = [], []
    original_step, original_reset = env_class.step, env_class.reset

    def log(env):
        frames.append(env.data.qpos.astype(np.float32).copy())
        times.append(float(env.data.time))

    @functools.wraps(original_reset)
    def reset(self, *args, **kwargs):
        result = original_reset(self, *args, **kwargs)
        log(self)
        return result

    @functools.wraps(original_step)
    def step(self, action):
        result = original_step(self, action)
        log(self)
        return result

    env_class.step, env_class.reset = step, reset
    result = evaluator.evaluate(policy, suite=suite)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out.with_suffix(".npz"), qpos=np.stack(frames), time=np.array(times),
                        motor_action_sha256=result["motor_action_sha256"], scene_sha256=result["scene_sha256"])
    out.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["motor_action_sha256"], result["scorecard"].get("current_stage"), len(frames))


if __name__ == "__main__":
    main()
