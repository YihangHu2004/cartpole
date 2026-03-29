""""
CartPole Training & Evaluation (PyTorch + Gymnasium)
---------------------------------------------------
- Trains DQN, PPO, or A2C agents and logs scores via ScoreLogger (PNG + CSV)
- Saves model to ./models/cartpole_{algorithm}.torch
- Evaluates from a saved model (render optional)

Usage:
  python train.py --algorithm dqn --episodes 500
  python train.py --algorithm ppo --episodes 500
  python train.py --algorithm a2c --episodes 500
  python train.py --evaluate --algorithm ppo --episodes 100

Supported Algorithms:
  - DQN (Deep Q-Network): Value-based method with experience replay
  - PPO (Proximal Policy Optimization): Policy gradient with clipped objective
  - A2C (Advantage Actor-Critic): Actor-Critic with advantage function

Student reading map:
  1) train(): env loop to agent.act() to env.step() to agent.step()
  2) evaluate(): loads saved model and runs agent.act(evaluation_mode=True)
"""

from __future__ import annotations
import os
import time
import argparse
import numpy as np
import gymnasium as gym
import torch

from agents.cartpole_dqn import DQNSolver, DQNConfig
from agents.cartpole_ppo import PPOSolver, PPOConfig
from agents.A2C import A2CAgent, A2CConfig
from scores.score_logger import ScoreLogger

ENV_NAME = "CartPole-v1"
MODEL_DIR = "models"


def train(algorithm: str = "dqn", num_episodes: int = 200, terminal_penalty: bool = True):
    """
    Main training loop:
      - Creates the environment and agent (DQN or PPO)
      - For each episode:
          * Reset env → get initial state
          * Loop: select action, step environment, call agent.step()
          * Log episode score with ScoreLogger
      - Saves the trained model to disk

    Args:
        algorithm: "dqn" or "ppo"
        num_episodes: Number of episodes to train
        terminal_penalty: Whether to apply penalty for episode failure
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Create CartPole environment (no render during training for speed)
    env = gym.make(ENV_NAME)
    logger = ScoreLogger(ENV_NAME, algorithm=algorithm)

    # Infer observation/action dimensions from the env spaces
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    # Construct agent based on algorithm choice
    if algorithm.lower() == "dqn":
        agent = DQNSolver(obs_dim, act_dim, cfg=DQNConfig())
        model_path = os.path.join(MODEL_DIR, "cartpole_dqn.torch")
    elif algorithm.lower() == "ppo":
        agent = PPOSolver(obs_dim, act_dim, cfg=PPOConfig())
        model_path = os.path.join(MODEL_DIR, "cartpole_ppo.torch")
    elif algorithm.lower() == "a2c":
        agent = A2CAgent(obs_dim, act_dim, config=A2CConfig())
        model_path = os.path.join(MODEL_DIR, "cartpole_a2c.torch")
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}. Supported: dqn, ppo, a2c")

    print(f"[Train] Using algorithm: {algorithm.upper()}")
    print(f"[Info] Using device: {agent.device}")

    # Episode loop
    for run in range(1, num_episodes + 1):
        # Gymnasium reset returns (obs, info). Seed for repeatability.
        state, info = env.reset(seed=run)
        state = np.reshape(state, (1, obs_dim))
        steps = 0

        while True:
            steps += 1

            # 1. Select action from the agent (training mode)
            #    state shape is [1, obs_dim]
            action = agent.act(state, evaluation_mode=False)

            # 2. Gymnasium step returns: obs', reward, terminated, truncated, info
            next_state_raw, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # 3. Optional small terminal penalty (encourage agent to avoid failure)
            if terminal_penalty and done:
                reward = -1.0
            
            # 4. Reshape next_state for agent and next loop iteration
            next_state = np.reshape(next_state_raw, (1, obs_dim))

            # 5. Give (s, a, r, s', done) to the agent, which handles
            #    remembering and learning internally.
            agent.step(state, action, reward, next_state, done)

            # 6. Move to next state
            state = next_state

            # 7. Episode end: log and break
            if done:
                if hasattr(agent, 'exploration_rate'):
                    # DQN has exploration rate
                    print(f"Run: {run}, Epsilon: {agent.exploration_rate:.3f}, Score: {steps}")
                else:
                    # PPO doesn't
                    print(f"Run: {run}, Score: {steps}")
                logger.add_score(steps, run)  # writes CSV + updates score PNG
                break

    env.close()
    # Persist the trained model
    agent.save(model_path)
    print(f"[Train] Model saved to {model_path}")
    return agent


def evaluate(algorithm: str = "dqn",
             model_path: str | None = None,
             episodes: int = 5,
             render: bool = True,
             fps: int = 60):
    """
    Evaluate a trained agent in the environment using greedy policy.
    - Loads weights from disk
    - Optionally renders (pygame window)
    - Reports per-episode steps and average

    Args:
        algorithm: "dqn" or "ppo"
        model_path: If None, auto-pick the model for the algorithm
        episodes: Number of evaluation episodes
        render: Whether to show a window; set False for headless CI
        fps: Target frame-rate during render (sleep-based pacing)
    """
    # Resolve model path
    if model_path is None:
        default_models = {
            "dqn": "cartpole_dqn.torch",
            "ppo": "cartpole_ppo.torch",
            "a2c": "cartpole_a2c.torch",
        }
        model_name = default_models.get(algorithm.lower())
        if not model_name:
            raise ValueError(f"Unknown algorithm: {algorithm}. Supported: dqn, ppo, a2c")
        model_path = os.path.join(MODEL_DIR, model_name)

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at: {model_path}. Please train first.")

    print(f"[Eval] Using provided model: {model_path}")

    # Create env for evaluation; 'human' enables pygame-based rendering
    render_mode = "human" if render else None
    env = gym.make(ENV_NAME, render_mode=render_mode)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n

    # Instantiate agent based on algorithm
    if algorithm.lower() == "dqn":
        agent = DQNSolver(obs_dim, act_dim, cfg=DQNConfig())
    elif algorithm.lower() == "ppo":
        agent = PPOSolver(obs_dim, act_dim, cfg=PPOConfig())
    elif algorithm.lower() == "a2c":
        agent = A2CAgent(obs_dim, act_dim, config=A2CConfig())
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}. Supported: dqn, ppo, a2c")

    # Load trained weights
    agent.load(model_path)
    print(f"[Eval] Loaded {algorithm.upper()} model from: {model_path}")

    scores = []
    # Sleep interval to approximate fps; set 0 for fastest evaluation
    dt = (1.0 / fps) if render and fps else 0.0

    for ep in range(1, episodes + 1):
        state, _ = env.reset(seed=10_000 + ep)
        state = np.reshape(state, (1, obs_dim))
        done = False
        steps = 0

        while not done:
            # Greedy action (no exploration) by calling act() in evaluation mode
            action = agent.act(state, evaluation_mode=True)

            # Step env forward
            next_state, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            state = np.reshape(next_state, (1, obs_dim))
            steps += 1

            # Slow down rendering to be watchable
            if dt > 0:
                time.sleep(dt)

        scores.append(steps)
        print(f"[Eval] Episode {ep}: steps={steps}")

    env.close()
    avg = float(np.mean(scores)) if scores else 0.0
    print(f"[Eval] Average over {episodes} episodes: {avg:.2f}")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CartPole RL Training & Evaluation")
    parser.add_argument("--algorithm", choices=["dqn", "ppo", "a2c"], default="dqn",
                        help="RL algorithm to use (default: dqn)")
    parser.add_argument("--episodes", type=int, default=600,
                        help="Number of training episodes (default: 600)")
    parser.add_argument("--evaluate", action="store_true",
                        help="Run evaluation instead of training")
    parser.add_argument("--eval-episodes", type=int, default=100,
                        help="Number of evaluation episodes (default: 100)")
    parser.add_argument("--render", action="store_true",
                        help="Render environment during evaluation")
    parser.add_argument("--no-penalty", action="store_true",
                        help="Disable terminal penalty during training")

    args = parser.parse_args()

    if args.evaluate:
        # Evaluation mode
        evaluate(algorithm=args.algorithm, episodes=args.eval_episodes, render=args.render, fps=60)
    else:
        # Training mode
        terminal_penalty = not args.no_penalty
        train(algorithm=args.algorithm, num_episodes=args.episodes, terminal_penalty=terminal_penalty)