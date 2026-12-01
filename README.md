<h1 align="center">CartPole: DQN vs PPO vs A2C, plus behavior cloning</h1>

<p align="center">
  Three deep-RL agents written from scratch in PyTorch, trained on CartPole-v1, then imitated by supervised
  "behavior cloning" policies. All six score a perfect 500/500. A sensor-noise stress test is what tells them apart.
</p>

<p align="center">
  <a href="https://github.com/YihangHu2004/cartpole/actions/workflows/ci.yml"><img src="https://github.com/YihangHu2004/cartpole/actions/workflows/ci.yml/badge.svg" alt="ci"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.x">
  <a href="https://gymnasium.farama.org/environments/classic_control/cart_pole/"><img src="https://img.shields.io/badge/Gymnasium-CartPole--v1-00875A" alt="Gymnasium CartPole-v1"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT"></a>
</p>

<p align="center">
  <img src="assets/demo.gif" width="760" alt="The three trained agents balance the pole side by side on the same episode with noisy sensors. A2C loses the pole at step 350 and greys out; DQN and PPO are still balancing at step 400.">
</p>
<p align="center"><sub>The shipped models on one episode with noisy sensors (σ = 0.3). This episode was picked because A2C falls in it, but the averages below show the same ranking.</sub></p>

## Results

### Standard test: everyone is perfect

All six shipped policies balance the pole for the full 500 steps on **100 out of 100** evaluation episodes
(seeds 10001–10100, greedy actions):

| Model | Mean score (100 episodes) | Worst episode |
|---|---:|---:|
| DQN | 500.0 | 500 |
| PPO | 500.0 | 500 |
| A2C | 500.0 | 500 |
| BC (from DQN) | 500.0 | 500 |
| BC (from PPO) | 500.0 | 500 |
| BC (from A2C) | 500.0 | 500 |

### Stress test: noisy sensors

To tell them apart, episodes run to 1000 steps and every observation the agent sees gets Gaussian noise
with std σ·(1, 1, 0.1, 1) on (cart position, cart velocity, pole angle, pole angular velocity).
The physics stays exact. Only the agent's view gets blurred.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/robustness-dark.png">
    <img src="assets/robustness-light.png" width="780" alt="Two line charts of mean steps survived out of 1000 versus sensor noise from 0 to 0.5. Online agents: DQN degrades slowest (493 at 0.5), then PPO (271), then A2C (193), which already drops at 0.2. Behavior clones: the PPO clone is the most robust (236 at 0.5); the DQN clone collapses fastest (110).">
  </picture>
</p>

Mean steps survived out of 1000, 30 episodes per cell:

| Model | σ = 0 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---:|---:|---:|---:|---:|---:|
| DQN | 1000 | 1000 | 1000 | 988 | **847** | **493** |
| PPO | 1000 | 1000 | 1000 | 980 | 536 | 271 |
| A2C | 1000 | 1000 | 934 | 570 | 293 | 193 |
| BC (from DQN) | 1000 | 1000 | 1000 | 497 | 172 | 110 |
| BC (from PPO) | 1000 | 1000 | 1000 | **944** | 520 | 236 |
| BC (from A2C) | 1000 | 1000 | 976 | 595 | 392 | 211 |

What it shows:

- **DQN is the most noise-tolerant agent.** It still averages about half the episode at σ = 0.5.
  A2C is the first to break, already slipping at σ = 0.2.
- **A clone is not as good as its teacher.** The BC policies match their expert on clean data,
  but they only learned from states the expert visited. Noise pushes them into unfamiliar states.
  The DQN clone suffers most: it falls from 988 to 497 at σ = 0.3, while its teacher holds on.
- **PPO's clone is the exception.** It survives nearly as well as PPO itself, probably because PPO's policy is
  smoother and therefore easier to imitate.

### Training curves

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/training-dark.png">
    <img src="assets/training-light.png" width="760" alt="Training curves: steps balanced per episode with a 20-episode moving average. DQN first reaches 500 around episode 130 but collapses twice later; PPO climbs to around 500 by about episode 270; A2C oscillates between 300 and 500.">
  </picture>
</p>

| | Episodes trained | First 500-step episode | First 10 in a row at 500 | Mean of last 100 episodes |
|---|---:|---:|---:|---:|
| DQN | 600 | 131 | 145 | 423.8 |
| PPO | 338 | 140 | 239 | 476.4 |
| A2C | 500 | 164 | 335 | 441.6 |

DQN learns fastest but is unstable during training: it has two large collapses, a known failure mode of
Q-learning with function approximation. PPO's clipped updates give the smoothest, most stable curve. A2C learns,
but it keeps oscillating. The final saved weights of all three are perfect on the standard test.

## Quick start

```bash
git clone https://github.com/YihangHu2004/cartpole.git
cd cartpole
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt

python train.py --evaluate --algorithm ppo --render  # watch a shipped model
python tools/evaluate_all.py                         # reproduce both result tables (~1 min)
```

Train your own (CPU is fine):

```bash
python train.py --algorithm dqn --episodes 600
python train.py --algorithm ppo --episodes 338
python train.py --algorithm a2c --episodes 500
```

> **Note:** training overwrites `models/cartpole_<algo>.torch` and `scores/CartPole-v1_<algo>_scores.*`.
> `git checkout models scores` brings back the shipped versions.

Behavior cloning (collect expert demonstrations → supervised training → evaluate):

```bash
python agents/offline_train.py --algorithm all
```

## How the agents work

| | Type | Key ideas in this implementation | File |
|---|---|---|---|
| **DQN** | value-based, off-policy | replay buffer, target network, ε-greedy with decay | `agents/cartpole_dqn.py` |
| **PPO** | policy gradient, on-policy | actor-critic, GAE advantages, clipped surrogate objective, several epochs per rollout, entropy schedule | `agents/cartpole_ppo.py` |
| **A2C** | policy gradient, on-policy | separate actor and critic, advantage = TD error, entropy decay | `agents/A2C.py` |
| **BC** | supervised imitation | MLP trained with cross-entropy on (state, expert action) pairs | `agents/offline_train.py` |

All three RL agents expose the same `act / step / save / load` interface, so `train.py` runs them with one loop.
A small terminal penalty (reward −1 when the pole falls) is on by default; `--no-penalty` disables it.
`ALGORITHM_GUIDE.md` (Chinese) has more detail, and `report.pdf` is the full course report.

## Project layout

```text
train.py                  train / evaluate any online agent (one CLI)
agents/                   DQN, PPO, A2C, behavior cloning, dataset tools
models/                   shipped weights: cartpole_{dqn,ppo,a2c}.torch, bc_expert_*.pth
datasets/                 expert demonstrations used for behavior cloning (*.pkl)
scores/                   training logs (CSV) and the logger
tools/evaluate_all.py     standard test + noise sweep -> results/*.csv
tools/plot_results.py     README charts
tools/make_demo_gif.py    README demo GIF
results/                  evaluation.csv, robustness.csv
assets/                   GIF and charts
```

## Acknowledgements

Started from [Greg Surma's CartPole DQN](https://github.com/gsurma/cartpole) (MIT) and rebuilt with PPO, A2C,
behavior cloning and the evaluation tooling for the STA303 AI course (2025–2026).

## License

[MIT](LICENSE)
