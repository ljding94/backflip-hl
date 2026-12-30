"""Score stock Hopper episodes. Development runs are train-only."""
import argparse
import json
import math
from multiprocessing import Pool
import runpy
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np

POLICIES = dict(r00="rounds/r00/policy.py", r01="rounds/r01/policy.py",
                r02="policy.py", golf="policy_golf.py")


def episode(env, policy, seed, capture=None):
    obs, _ = env.reset(seed=seed)
    data = env.unwrapped.data
    previous_angle = obs[1]
    low, high = obs[1], obs[0]
    crash = geom = pending = None
    clean = peak = 0
    inverted = False
    floor = set()

    # Read-only callback catches even contacts between Gym observations.
    def contacts(model, state):
        if crash is None and state.ncon:
            for c in state.contact:
                if c.geom1 == 0:
                    floor.add(c.geom2)
                elif c.geom2 == 0:
                    floor.add(c.geom1)

    if capture:
        capture(data, clean)
    previous = mujoco.get_mjcb_control()
    mujoco.set_mjcb_control(contacts)
    try:
        for t in range(1000):
            floor.clear()
            obs = env.step(np.clip(policy(obs, t), -1, 1))[0]
            z, angle = data.qpos[1:3]
            low, high = min(low, angle), max(high, z)
            if crash is None and floor - {4}:
                crash, geom = t + 1, min(floor - {4})
            if crash is None:
                target = -math.tau * (clean + 1)
                if pending is not None:
                    upright = abs(angle - target) <= .45 and z >= .95
                    if upright and t - pending >= 62 and not departed:
                        clean += 1
                        pending = None
                        target -= math.tau
                    elif not upright:
                        if floor or angle > target + .45:
                            pending = None
                        else:
                            departed = True
                if floor:
                    if pending is not None and departed:
                        pending = None
                    if inverted and peak >= 1.35 and abs(angle-target) <= .45 and z >= .95:
                        pending, departed = t, False
                    peak, inverted = 0, False
                else:
                    peak = max(peak, z)
                    if pending is not None:
                        # A short hold counts only once the next aerial inverts.
                        if angle <= target - math.pi and peak >= 1.35:
                            clean += 1
                            pending = None
                            target -= math.tau
                            inverted = True
                    elif previous_angle > target + math.pi >= angle:
                        inverted = True
                previous_angle = angle
            if capture:
                capture(data, clean)
    finally:
        mujoco.set_mjcb_control(previous)
    return dict(seed=seed, success=clean > 0 and crash is None, clean_flips=clean,
                min_angle=low, max_z=high, crash_step=crash, crash_geom=geom,
                final_z=z, final_angle=angle,
                cause="crash" if crash else "held" if clean else "no verified landing")


def initialize():
    global env, controllers
    env = gym.make("Hopper-v5", terminate_when_unhealthy=False)
    controllers = {k: runpy.run_path(v)["policy"] for k, v in POLICIES.items()}


def score(job):
    name, seed = job
    return episode(env, controllers[name], seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--report", action="store_true")
    mode.add_argument("--round", choices=POLICIES)
    args = parser.parse_args()
    splits = {"train": range(10)}
    if args.report:
        splits["blind"] = range(1000, 1100)
    with Pool(8 if args.report else 1, initializer=initialize) as pool, Path("trials.jsonl").open("w" if args.report else "a") as log:
        for name in POLICIES if args.report else [args.round]:
            for split, seeds in splits.items():
                rows = pool.map(score, [(name, seed) for seed in seeds])
                for row in rows:
                    print(json.dumps(dict(round=name, split=split, **row)), file=log)
                print(name, split, sum(r["success"] for r in rows),
                      np.mean([r["clean_flips"] for r in rows]),
                      sum(r["crash_step"] is None for r in rows), flush=True)

