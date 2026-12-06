"""Evaluate the multi-seed runs from tools/multiseed.py.

    python tools/evaluate_seeds.py                       # CartPole: standard test + noise sweep
    python tools/evaluate_seeds.py --env LunarLander-v3  # LunarLander: 100 greedy episodes per run

Every trained run (runs/<env>/<algo>_s<seed>.torch) is evaluated on its own,
so the spread between seeds is visible. Writes results/seeds_<env>.csv with
one row per run and condition.

CartPole uses the same protocol as tools/evaluate_all.py (seeds 10001+ for the
standard test, sigma sweep with 30 episodes of up to 1000 steps). LunarLander
reports mean return and the share of episodes scoring >= 200, the usual
"solved" line.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import glob
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

LEVELS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]


def eval_run(env_name: str, path: str, std_eps: int, noise_eps: int) -> list[dict]:
    import gymnasium as gym
    import torch

    from tools.evaluate_all import NOISE_SCALE
    from tools.multiseed import make_agent

    torch.set_num_threads(1)
    algo, seed = re.match(r".*/(\w+)_s(\d+)\.torch$", path).groups()
    env = gym.make(env_name)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.n
    env.close()
    agent = make_agent(algo, obs_dim, act_dim)
    with contextlib.redirect_stdout(io.StringIO()):
        agent.load(path)

    def play(episodes, max_steps, sigma, seed0):
        env = gym.make(env_name, max_episode_steps=max_steps)
        rng = np.random.default_rng(seed0)
        rets, lens = [], []
        for ep in range(1, episodes + 1):
            s, _ = env.reset(seed=seed0 + ep)
            done, ret, n = False, 0.0, 0
            while not done:
                obs = s + rng.normal(0.0, sigma, obs_dim) * NOISE_SCALE if sigma > 0 else s
                s, r, term, trunc, _ = env.step(agent.act(np.reshape(obs, (1, obs_dim)), evaluation_mode=True))
                done = term or trunc
                ret += r
                n += 1
            rets.append(ret)
            lens.append(n)
        env.close()
        return np.array(rets), np.array(lens)

    base = dict(algo=algo.upper(), seed=int(seed))
    if env_name.startswith("CartPole"):
        _, lens = play(std_eps, 500, 0.0, 10_000)
        rows = [dict(base, test="standard", sigma=0.0, mean=lens.mean(), success=(lens == 500).mean())]
        for sg in LEVELS:
            _, lens = play(noise_eps, 1000, sg, 20_000)
            rows.append(dict(base, test="noise", sigma=sg, mean=lens.mean(), success=(lens == 1000).mean()))
        return rows
    rets, _ = play(std_eps, 1000, 0.0, 10_000)
    return [dict(base, test="standard", sigma=0.0, mean=rets.mean(), success=(rets >= 200).mean())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="CartPole-v1")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--noise-episodes", type=int, default=30)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    paths = sorted(glob.glob(f"runs/{args.env}/*_s*.torch"))
    if not paths:
        sys.exit(f"no runs in runs/{args.env}; run tools/multiseed.py first")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = pool.map(eval_run, [args.env] * len(paths), paths,
                           [args.episodes] * len(paths), [args.noise_episodes] * len(paths))
        rows = [r for rs in results for r in rs]

    os.makedirs("results", exist_ok=True)
    out = f"results/seeds_{args.env}.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})

    for algo in sorted({r["algo"] for r in rows}, key=["DQN", "DQNFIX", "PPO", "A2C"].index):
        mine = [r for r in rows if r["algo"] == algo]
        std = [r for r in mine if r["test"] == "standard"]
        line = f"{algo}: standard " + " ".join(f"{r['mean']:.0f}" for r in sorted(std, key=lambda r: r["seed"]))
        if any(r["test"] == "noise" for r in mine):
            for sg in LEVELS:
                v = [r["mean"] for r in mine if r["test"] == "noise" and r["sigma"] == sg]
                line += f" | s{sg}: {np.mean(v):.0f}±{np.std(v):.0f}"
        print(line)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
