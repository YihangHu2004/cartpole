"""Evaluate every saved model with the same seeds and print a results table.

    python tools/evaluate_all.py                  # standard test + robustness sweep
    python tools/evaluate_all.py --episodes 20 --no-robustness   # quick check

Online agents (models/cartpole_*.torch) and behavior-cloning policies
(models/bc_expert_*.pth) all act greedily.

Standard test: CartPole-v1 as shipped, which caps an episode at 500 steps,
so 500 is a perfect score.

Robustness sweep: episodes run up to 1000 steps while every observation the
policy sees gets Gaussian sensor noise with std = sigma * (1, 1, 0.1, 1) for
(cart position, cart velocity, pole angle, pole angular velocity). The angle
is scaled down because it is measured in radians and fails at 0.21 rad.
The true state is never touched, only what the agent observes.

Writes results/evaluation.csv and results/robustness.csv.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import os
import sys
import warnings

import gymnasium as gym
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

warnings.filterwarnings("ignore", category=FutureWarning)  # torch.load weights_only notice
with contextlib.redirect_stdout(io.StringIO()):  # the agent modules print on import
    from agents.A2C import A2CAgent, A2CConfig  # noqa: E402
    from agents.cartpole_dqn import DQNConfig, DQNSolver  # noqa: E402
    from agents.cartpole_ppo import PPOConfig, PPOSolver  # noqa: E402
    from agents.offline_train import BehaviorCloningAgent  # noqa: E402

ENV = "CartPole-v1"
SEED0 = 10_000  # same evaluation seeds as train.py --evaluate
NAMES = ["DQN", "PPO", "A2C", "BC (from DQN)", "BC (from PPO)", "BC (from A2C)"]
NOISE_SCALE = np.array([1.0, 1.0, 0.1, 1.0])


def load(name: str, obs_dim: int, act_dim: int):
    with contextlib.redirect_stdout(io.StringIO()):
        return _load(name, obs_dim, act_dim)


def _load(name: str, obs_dim: int, act_dim: int):
    if name == "DQN":
        a = DQNSolver(obs_dim, act_dim, cfg=DQNConfig()); a.load("models/cartpole_dqn.torch")
    elif name == "PPO":
        a = PPOSolver(obs_dim, act_dim, cfg=PPOConfig()); a.load("models/cartpole_ppo.torch")
    elif name == "A2C":
        a = A2CAgent(obs_dim, act_dim, config=A2CConfig()); a.load("models/cartpole_a2c.torch")
    else:  # "BC (from DQN)" etc.
        expert = name.split("from ")[1].rstrip(")").lower()
        bc = BehaviorCloningAgent(obs_dim, act_dim); bc.load(f"models/bc_expert_{expert}.pth")
        return lambda s: bc.act(s)
    return lambda s: a.act(s, evaluation_mode=True)


def run(policy, episodes: int, max_steps: int, sigma: float, seed0: int) -> np.ndarray:
    env = gym.make(ENV, max_episode_steps=max_steps)
    rng = np.random.default_rng(seed0)
    scores = []
    for ep in range(1, episodes + 1):
        s, _ = env.reset(seed=seed0 + ep)
        done, steps = False, 0
        while not done:
            obs = s + rng.normal(0.0, sigma, 4) * NOISE_SCALE if sigma > 0 else s
            s, _, term, trunc, _ = env.step(policy(np.reshape(obs, (1, 4))))
            done = term or trunc
            steps += 1
        scores.append(steps)
    env.close()
    return np.array(scores)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100, help="episodes per model in the standard test")
    ap.add_argument("--noise-episodes", type=int, default=30, help="episodes per model and noise level")
    ap.add_argument("--no-robustness", action="store_true", help="skip the noise sweep")
    args = ap.parse_args()

    policies = {n: load(n, 4, 2) for n in NAMES}
    os.makedirs("results", exist_ok=True)

    rows = []
    for name in NAMES:
        sc = run(policies[name], args.episodes, 500, 0.0, SEED0)
        rows.append(dict(model=name, mean=round(sc.mean(), 1), std=round(sc.std(), 1),
                         min=int(sc.min()), perfect=round(float((sc == 500).mean()), 3)))
        print(f"  standard  {name:<14} mean {sc.mean():6.1f}  min {sc.min():3d}", file=sys.stderr)
    write_csv("results/evaluation.csv", rows)
    print(f"\n| Model | Mean score ({args.episodes} episodes) | Worst episode | Perfect 500/500 |")
    print("|---|---:|---:|---:|")
    for r in rows:
        print(f"| {r['model']} | {r['mean']:.1f} ± {r['std']:.1f} | {r['min']} | {100 * r['perfect']:.0f}% |")

    if args.no_robustness:
        return
    levels = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    rob = []
    for name in NAMES:
        for sigma in levels:
            sc = run(policies[name], args.noise_episodes, 1000, sigma, 20_000)
            rob.append(dict(model=name, sigma=sigma, mean=round(sc.mean(), 1), min=int(sc.min()),
                            survived=round(float((sc == 1000).mean()), 3)))
            print(f"  noise {sigma:.1f}  {name:<14} mean {sc.mean():6.1f}  survived {100 * (sc == 1000).mean():5.1f}%", file=sys.stderr)
    write_csv("results/robustness.csv", rob)
    print("\n| Model | " + " | ".join(f"σ={l}" for l in levels) + " |")
    print("|---|" + "---:|" * len(levels))
    for name in NAMES:
        cells = [f"{r['mean']:.0f}" for r in rob if r["model"] == name]
        print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
