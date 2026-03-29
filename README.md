<h3 align="center">
  <img src="assets/cartpole_icon_web.png" width="260" alt="cartpole icon">
</h3>

# CartPole Reinforcement Learning Project

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-CartPole--v1-00875A)](https://gymnasium.farama.org/environments/classic_control/cart_pole/)

This project is the implementation workspace for the STA303 AI course project (2025-2026), focusing on CartPole-v1 with online RL (DQN/PPO/A2C) and offline imitation-learning extensions.

## 1. Problem Description

CartPole-v1 is a classic control task:
- State: 4D continuous vector [x, x_dot, theta, theta_dot]
- Action: discrete {0: left, 1: right}
- Reward: +1 per timestep while the pole remains upright
- Episode terminates when angle/position exceeds threshold or max steps reached

Goal:
- Learn a policy maximizing episode return, and reach stable performance under repeated evaluation.

## 2. What This Repository Implements

This repository already includes a complete training and evaluation pipeline:
- Unified entry script for training and evaluation
- Three online algorithms with a common interface
- Score logging to CSV and learning curves to PNG
- Model checkpoint saving/loading
- Optional offline workflow (expert data collection + behavior cloning)

## 3. Project Architecture (Actual Files)

```text
Final_Project/
|- agents/
|  |- cartpole_dqn.py          # DQN agent (value-based, replay buffer, target net)
|  |- cartpole_ppo.py          # PPO agent (actor-critic, GAE, clipped objective)
|  |- A2C.py                   # A2C agent (actor-critic with entropy scheduling)
|  |- dataset_collector.py     # expert/random/human demo collection tools
|  |- offline_train.py         # behavior cloning training from datasets
|  \- evaluate_offline.py      # offline/hybrid comparison and analysis tools
|- scores/
|  |- score_logger.py          # CSV logging + curve plotting
|  |- CartPole-v1_*_scores.csv
|  \- CartPole-v1_*_scores.png
|- datasets/                   # expert demonstration datasets (*.pkl)
|- models/                     # trained online models and BC models
|- assets/                     # icon/demo assets
|- train.py                    # unified online train/evaluate entry point
|- ALGORITHM_GUIDE.md          # algorithm notes
|- requirements.txt            # dependencies
|- LICENSE
\- report.pdf
```

## 4. Core Module Responsibilities

### 4.1 train.py (Orchestrator)

`train.py` provides one consistent CLI for all online algorithms:
- `train(...)`: environment loop, action selection, stepping, learning callback, score logging, checkpoint saving
- `evaluate(...)`: load checkpoint, run greedy policy, optional rendering, report average score

Supported algorithms in CLI:
- `dqn`
- `ppo`
- `a2c`

Important runtime options:
- `--algorithm {dqn,ppo,a2c}`
- `--episodes` (training episodes)
- `--evaluate` (switch to evaluation mode)
- `--eval-episodes` (evaluation episodes)
- `--render` (visual rendering during eval)
- `--no-penalty` (disable terminal penalty used in training)

### 4.2 agents/cartpole_dqn.py

- Q-network + target network architecture
- Replay buffer and mini-batch TD updates
- Epsilon-greedy exploration with decay
- Public API compatible with `train.py`: `act`, `step`, `save`, `load`

### 4.3 agents/cartpole_ppo.py

- Actor-Critic style PPO implementation
- GAE advantage estimation
- PPO clipped surrogate objective
- Multiple epochs per rollout update
- Public API compatible with `train.py`

### 4.4 agents/A2C.py

- Advantage Actor-Critic implementation
- Separate actor and critic optimization
- Entropy regularization + entropy decay strategy
- Public API compatible with `train.py`

### 4.5 Offline Extension Scripts

- `agents/dataset_collector.py`
  - Collect demonstrations from expert agents, random policy, or keyboard input
  - Save datasets as `.pkl`
- `agents/offline_train.py`
  - Behavior Cloning (supervised learning on state-action pairs)
  - Save BC checkpoints in `models/`
- `agents/evaluate_offline.py`
  - Compare online/offline/hybrid methods with plots/tables

## 5. Data Flow and Artifact Flow

### 5.1 Online Training Flow

1. Initialize env and selected agent
2. Roll out episodes in CartPole-v1
3. For each transition, call `agent.step(...)`
4. Log score to CSV and update PNG via `ScoreLogger`
5. Save final checkpoint to `models/cartpole_<algo>.torch`

### 5.2 Evaluation Flow

1. Load selected checkpoint
2. Run greedy policy for `--eval-episodes`
3. Print per-episode and average scores

### 5.3 Offline Flow (Optional)

1. Collect expert trajectories -> `datasets/expert_<algo>.pkl`
2. Train behavior cloning model -> `models/bc_expert_<algo>.pth`
3. Evaluate and compare with online baselines

## 6. Environment Setup

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

## 7. Run Commands

### 7.1 Online Training

```bash
python train.py --algorithm dqn --episodes 600
python train.py --algorithm ppo --episodes 600
python train.py --algorithm a2c --episodes 600
```

### 7.2 Online Evaluation

```bash
python train.py --evaluate --algorithm dqn --eval-episodes 100
python train.py --evaluate --algorithm ppo --eval-episodes 100
python train.py --evaluate --algorithm a2c --eval-episodes 100
```

### 7.3 Offline Pipeline (Optional)

```bash
python agents/dataset_collector.py
python agents/offline_train.py
python agents/evaluate_offline.py
```

## 8. Expected Outputs

After training/evaluation, you should see:
- Score logs: `scores/CartPole-v1_<algo>_scores.csv`
- Curves: `scores/CartPole-v1_<algo>_scores.png`
- Online checkpoints: `models/cartpole_<algo>.torch`
- Offline datasets/checkpoints (if used): `datasets/*.pkl`, `models/bc_*.pth`

## 9. Reproducibility Notes

- Keep algorithm and episode settings fixed when comparing methods.
- Use the same evaluation episode count for fair comparison.
- For report figures, prefer curves generated by `scores/score_logger.py` and evaluation summaries from `train.py`.

## 10. Roadmap

- Add stricter experiment configuration management (centralized seeds/config files)
- Add CI for smoke tests and basic training/evaluation checks
- Add standardized benchmark table for DQN/PPO/A2C/BC comparison

## License

MIT License. See `LICENSE`.

## Acknowledgement

This project framework is adapted from Greg Surma's CartPole DQN repository and extended for STA303 coursework.
