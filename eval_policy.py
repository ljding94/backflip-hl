"""Run train diagnostics by default. Report held-out results only after freezing."""
import argparse
import json
import runpy
from collections import Counter
from pathlib import Path

import gymnasium as gym
import numpy as np


def episode(env, policy, seed, capture=None):
    obs, info = env.reset(seed=seed)
    start = info["x_position"]
    total = 0.
    step = 0
    while True:
        if capture:
            capture(env.unwrapped.data, step)
        obs, reward, terminated, truncated, info = env.step(policy(obs, step))
        total += reward
        step += 1
        if terminated or truncated:
            break
    if capture:
        capture(env.unwrapped.data, step)
    height, angle = obs[:2]
    cause = "timeout"
    if terminated:
        cause = ("low" if height <= .8 else "high" if height >= 2 else
                 "forward tilt" if angle > 0 else "backward tilt")
    return dict(seed=seed, steps=step, distance=info["x_position"] - start,
                height=height, angle=angle, cause=cause, **{"return": total})


def evaluate(env, folder, report):
    source = folder / "policy.py"
    metrics = dict(loc=sum(bool(line.split("#")[0].strip())
                           for line in source.read_text().splitlines()))
    splits = {"train": range(5)}
    if report:
        splits["holdout_v1"] = range(1000, 1010)
        splits["holdout_v2"] = range(3000, 3010)
    summary = []
    for split, seeds in splits.items():
        rows = [episode(env, runpy.run_path(str(source))["policy"], s) for s in seeds]
        scores = [r["return"] for r in rows]
        metrics[split] = dict(mean=np.mean(scores), std=np.std(scores), episodes=rows)
        causes = dict(Counter(r["cause"] for r in rows))
        summary.append(f"{split} {np.mean(scores):.2f} ± {np.std(scores):.2f}, "
                       f"{np.mean([r['steps'] for r in rows]):.1f} steps, "
                       f"{np.mean([r['distance'] for r in rows]):.2f} m, {causes}")
        with open("trials.jsonl", "a") as log:
            for row in rows:
                print(json.dumps(dict(round=folder.name, split=split, **row)), file=log)
    print(folder, metrics["loc"], *summary)
    # Preserve the original v1 reports. The full sweep lives in trials.jsonl.
    if folder.name in {f"r{i:02}" for i in range(10)}:
        return
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (folder / "summary.txt").write_text("\n".join(summary) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", type=Path)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.report and not args.folders:
        Path("trials.jsonl").write_text("")
    with gym.make("Walker2d-v5") as env:
        for folder in args.folders or sorted(Path("rounds").glob("r*")):
            evaluate(env, folder, args.report)
