"""Train every algorithm on several independent seeds, in parallel.

    python tools/multiseed.py                                  # CartPole, 3 algos x 5 seeds
    python tools/multiseed.py --env LunarLander-v3 --episodes 1000
    python tools/multiseed.py --env LunarLander-v3 --episodes 1000 --algos dqnfix
    python tools/multiseed.py --algos ppo --seeds 0 1 --episodes 50   # quick check

Each run seeds Python, NumPy, PyTorch and the environment from its seed, uses
the same agent code and default hyperparameters as train.py, and gets the same
episode budget for every algorithm. Results go to runs/<env>/:

    <algo>_s<seed>.torch   final weights
    <algo>_s<seed>.csv     episode, return, steps

train.py's terminal penalty (reward -1 on the last step) is kept for CartPole,
where it is the shipped setting, and turned off elsewhere: on LunarLander it
would overwrite the +100 / -100 landing reward.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import os
import random
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
warnings.filterwarnings("ignore")


def make_agent(algo: str, obs_dim: int, act_dim: int):
    with contextlib.redirect_stdout(io.StringIO()):  # agent modules print on import
        from agents.A2C import A2CAgent, A2CConfig
        from agents.cartpole_dqn import DQNConfig, DQNSolver
        from agents.cartpole_ppo import PPOConfig, PPOSolver
        if algo == "dqn":
            return DQNSolver(obs_dim, act_dim, cfg=DQNConfig(device="cpu"))
        if algo == "dqnfix":  # DQN plus the usual stabilizers, for LunarLander
            return DQNSolver(obs_dim, act_dim, cfg=DQNConfig(
                device="cpu", gamma=0.99, lr=5e-4, eps_decay=0.99995, target_update=1000,
                huber_loss=True, grad_clip=10.0))
        if algo == "ppo":
            return PPOSolver(obs_dim, act_dim, cfg=PPOConfig())
        if algo == "a2c":
            return A2CAgent(obs_dim, act_dim, config=A2CConfig())
    raise ValueError(algo)


def train_one(env_name: str, algo: str, seed: int, episodes: int, out_dir: str) -> str:
    import gymnasium as gym
    import numpy as np
    import torch

    torch.set_num_threads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    env = gym.make(env_name)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.n
    agent = make_agent(algo, obs_dim, act_dim)
    if hasattr(agent, "device") and str(agent.device) != "cpu":
        agent.device = torch.device("cpu")
    penalty = env_name.startswith("CartPole")

    rows, t0 = [], time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        for ep in range(1, episodes + 1):
            s, _ = env.reset(seed=seed * 100_000 + ep)
            s = np.reshape(s, (1, obs_dim))
            ret, steps, done = 0.0, 0, False
            while not done:
                a = agent.act(s, evaluation_mode=False)
                s2, r, term, trunc, _ = env.step(a)
                done = term or trunc
                ret += r
                steps += 1
                if penalty and done:
                    r = -1.0
                s2 = np.reshape(s2, (1, obs_dim))
                agent.step(s, a, r, s2, done)
                s = s2
            rows.append((ep, round(ret, 2), steps))
        agent.save(os.path.join(out_dir, f"{algo}_s{seed}.torch"))
    env.close()

    with open(os.path.join(out_dir, f"{algo}_s{seed}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "return", "steps"])
        w.writerows(rows)
    last = np.mean([r[1] for r in rows[-100:]])
    return f"{algo} seed {seed}: last-100 mean return {last:.1f}  ({time.time() - t0:.0f} s)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="CartPole-v1")
    ap.add_argument("--algos", nargs="+", default=["dqn", "ppo", "a2c"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    out_dir = os.path.join("runs", args.env)
    os.makedirs(out_dir, exist_ok=True)
    jobs = [(args.env, a, s, args.episodes, out_dir) for a in args.algos for s in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(train_one, *j) for j in jobs]
        for f in as_completed(futs):
            print(f.result(), flush=True)


if __name__ == "__main__":
    main()
