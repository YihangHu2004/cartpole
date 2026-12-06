<h1 align="center">DQN vs PPO vs A2C: CartPole, LunarLander and behavior cloning</h1>

<p align="center">
  Three deep-RL agents written from scratch in PyTorch and compared the careful way: a sensor-noise stress test,
  5 independent training seeds per algorithm, and a second, harder task.
</p>

<p align="center">
  <a href="https://github.com/YihangHu2004/cartpole/actions/workflows/ci.yml"><img src="https://github.com/YihangHu2004/cartpole/actions/workflows/ci.yml/badge.svg" alt="ci"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.x">
  <a href="https://gymnasium.farama.org/environments/classic_control/cart_pole/"><img src="https://img.shields.io/badge/Gymnasium-CartPole--v1-00875A" alt="Gymnasium CartPole-v1"></a>
  <a href="https://gymnasium.farama.org/environments/box2d/lunar_lander/"><img src="https://img.shields.io/badge/Gymnasium-LunarLander--v3-00875A" alt="Gymnasium LunarLander-v3"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT"></a>
</p>

<p align="center">
  <img src="assets/demo.gif" width="760" alt="The three trained agents balance the pole side by side on the same episode with noisy sensors. A2C loses the pole at step 350 and greys out; DQN and PPO are still balancing at step 400.">
</p>
<p align="center"><sub>The shipped models on one episode with noisy sensors (σ = 0.3). This episode was picked because A2C falls in it; the noise table below shows the same order for these three models.</sub></p>

## Results

| Finding | Evidence |
|---|---|
| **PPO is the reliable algorithm** | 500/500 on 5 of 5 CartPole seeds; solves LunarLander out of the box (mean 222, 4 of 5 seeds ≥ 200) |
| **DQN is a lottery** | best single models on both tasks, but 2 of 5 CartPole seeds perfect, and late collapses on LunarLander |
| **One run can mislead** | the shipped DQN looked most noise-robust; across 5 seeds it was a lucky draw |
| **Hyperparameters don't travel** | CartPole-tuned DQN diverges on LunarLander in 5 of 5 seeds; Huber loss + gradient clipping fix it |
| **A clone can be more fragile than its teacher** | the DQN clone halves its survival at σ = 0.3 (988 → 497); the PPO clone stays close to PPO and the A2C clone even beats A2C |

The sections run in that order: the shipped models first (one training run each), then
[five seeds per algorithm](#five-seeds-per-algorithm-is-it-the-algorithm-or-the-seed), then
[LunarLander](#harder-task-lunarlander).

### Standard test: every shipped model is perfect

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

- **The shipped DQN is the most noise-tolerant model.** It still averages about half the episode at σ = 0.5.
  A2C is the first to break, already slipping at σ = 0.2. That ranks these three trained models, not the
  algorithms: across 5 seeds the shipped DQN turns out to be one of DQN's lucky draws (next section).
- **A clone can be more fragile than its teacher.** The BC policies match their expert on clean data,
  but they only learned from states the expert visited, and noise pushes them into unfamiliar ones.
  The DQN clone shows it clearly: it falls from 988 to 497 at σ = 0.3, while its teacher holds on.
- **The PPO and A2C clones don't.** The PPO clone stays within 36 steps of PPO at every noise level, and the
  A2C clone actually outlasts A2C (by up to 99 steps at σ = 0.4). A plausible reason is that these two experts' policies are smoother
  and easier to imitate, but this experiment doesn't test that.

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

These are the training runs behind the shipped models (one per algorithm). DQN learns fastest but is unstable
during training: it has two large collapses, a known failure mode of
Q-learning with function approximation. PPO's clipped updates give the smoothest, most stable curve. A2C learns,
but it keeps oscillating. The final saved weights of all three are perfect on the standard test.

### Five seeds per algorithm: is it the algorithm or the seed?

Each shipped model is a single training run, so the tables above can't separate "DQN is robust" from
"this DQN got lucky". `tools/multiseed.py` retrains every algorithm from scratch on 5 seeds (0–4), each with
the same budget of 500 episodes and the default hyperparameters, and evaluates every resulting model with
the same tests as above.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/seeds-training-dark.png">
    <img src="assets/seeds-training-light.png" width="820" alt="Three small multiples of CartPole training curves, five thin lines per algorithm plus a bold mean. DQN rises fastest, by episode 130, but its seeds keep swinging between 100 and 500 to the end. PPO's five seeds climb together and settle near 500 by episode 300. A2C learns more slowly and two seeds dip late in training.">
  </picture>
</p>

| 5 seeds each | Seeds at 500/500 (standard test) | Standard-test score per seed | Noise σ = 0.3, mean (range) | Noise σ = 0.5, mean (range) |
|---|---:|---|---:|---:|
| DQN | 2 / 5 | 160, 347, 500, 315, 500 | 454 (91–942) | 255 (120–457) |
| PPO | **5 / 5** | 500, 500, 500, 500, 500 | **742** (416–1000) | **398** (98–936) |
| A2C | 3 / 5 | 500, 495, 500, 500, 489 | 546 (471–600) | 183 (155–267) |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/seeds-robustness-dark.png">
    <img src="assets/seeds-robustness-light.png" width="820" alt="Noise stress test per seed, three small multiples. DQN's five models are spread from 160 to 1000 steps even without noise. PPO's five all survive 1000 steps up to sigma 0.2 and then fan out. A2C's five stay close together and fall steadily to under 300 at sigma 0.5.">
  </picture>
</p>

What changes:

- **PPO is the most reliable algorithm**, not DQN. Every PPO seed is perfect on the standard test and still survives
  practically every episode at σ = 0.2. Its seeds only fan out from σ = 0.3 on.
- **DQN is a lottery.** It learns fastest, but its training curve never settles, so the final weights depend on
  which episode training happens to stop at. Only 2 of 5 seeds end perfect. The shipped DQN (600 episodes)
  sits at the top of that range, so its noise result above is real for that model but not typical.
- **A2C is consistent but weak.** Its five seeds are close together, and all of them degrade early under noise.

### Harder task: LunarLander

CartPole is easy enough that nearly anything solves it. The same agents, unchanged, were trained on
[LunarLander-v3](https://gymnasium.farama.org/environments/box2d/lunar_lander/) (8-D state, 4 actions, shaped
reward, up to 1000 steps; 200+ counts as solved) for 2000 episodes × 5 seeds, then evaluated greedily on
100 fresh episodes each. (DQN with its CartPole settings was stopped at 1000: it had diverged within 100.)

<p align="center">
  <img src="assets/lunar.gif" width="820" alt="Three landers on the same LunarLander episode. DQN with its CartPole settings drifts and hovers near the top until the 1000-step limit, return minus 147. DQN with stabilizers lands between the flags, return 285. PPO lands between the flags, return 275.">
</p>
<p align="center"><sub>One trained model per algorithm on the first evaluation episode where both working agents score 200+ (<code>tools/make_lunar_gif.py</code>).</sub></p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/lunar-training-dark.png">
    <img src="assets/lunar-training-light.png" width="900" alt="LunarLander training curves, four small multiples with five seeds each. DQN with its CartPole settings collapses within 100 episodes and stays far below minus 400. DQN with stabilizers reaches 200 by episode 200; three seeds end above 200 (one of them after a deep dip around episode 1000), one never stabilises and sinks below minus 400, and one collapses around episode 1600. PPO's five seeds climb steadily and converge together just under 200. A2C climbs more slowly and levels off between 130 and 230 after episode 1200.">
  </picture>
</p>

| 5 seeds each | Mean return (100 episodes) per seed | Mean | Episodes ≥ 200 |
|---|---|---:|---:|
| DQN, CartPole settings (1000 episodes) | −625, −4031, −601, −305, −1517 | −1416 | 0% |
| DQN + stabilizers | **255**, **255**, −234, −789, 173 | −68 | 47% |
| PPO | 221, 191, 234, 214, 251 | **222** | **81%** |
| A2C | 226, 81, 205, 153, 220 | 177 | 55% |

- **DQN's CartPole hyperparameters don't transfer.** With γ = 0.999, plain MSE loss, no gradient clipping and a
  target network synced every 50 steps, LunarLander's ±100 rewards blow the Q-values up in all 5 seeds.
- **The usual stabilizers fix that.** γ = 0.99, Huber loss, gradient clipping at 10, target sync every 1000 steps
  and a slower ε decay (`DQNConfig(huber_loss=True, grad_clip=10.0, ...)`, off by default so CartPole is
  unchanged). With those, DQN produces the two best landers of the whole experiment, but two of its five seeds
  end far below zero. One of them was at 244 (last-100 training mean) after 1000 episodes and ends at −789,
  while another seed went the other way, from −270 back up to 234. That's the same pattern as on
  CartPole, only sharper: the result depends on the seed and on when you stop.
- **PPO, untouched, is again the most consistent:** four of five seeds average 200 or more, and the fifth gets 191.
- **A2C gets there more slowly and less evenly:** three seeds solve the task and two level off well below 200.
  At 1000 episodes it was still far from solving (mean 68), so the extra budget mattered most for A2C.

Only DQN got LunarLander-specific settings. PPO and A2C ran with their CartPole defaults, so this compares
"out of the box" behaviour plus one round of standard DQN fixes, not tuned agents.

## Quick start

```bash
git clone https://github.com/YihangHu2004/cartpole.git
cd cartpole
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt

python train.py --evaluate --algorithm ppo --render  # watch a shipped model
python tools/evaluate_all.py                         # reproduce both result tables (~1 min)
```

Reproduce the multi-seed and LunarLander experiments (all runs in parallel; times on a 10-core laptop):

```bash
python tools/multiseed.py                                                  # CartPole, 3 algos x 5 seeds (~5 min)
python tools/evaluate_seeds.py
pip install "gymnasium[box2d]"                                             # LunarLander needs Box2D (and swig on Linux)
python tools/multiseed.py --env LunarLander-v3 --episodes 1000 --algos dqn  # ~17 min, diverges
python tools/multiseed.py --env LunarLander-v3 --episodes 2000 --algos dqnfix ppo a2c   # ~20 min
python tools/evaluate_seeds.py --env LunarLander-v3
python tools/plot_seeds.py
```

Training logs for every seed are committed in `runs/`; the weights aren't (about 13 MB), so evaluating needs a
retrain. Runs are seeded and repeated exactly on the same machine (the 2000-episode runs match the earlier
1000-episode runs episode for episode), but other PyTorch versions or CPUs can give slightly different numbers.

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
tools/make_demo_gif.py    README demo GIF (CartPole)
tools/make_lunar_gif.py   LunarLander demo GIF (needs weights from multiseed.py)
tools/multiseed.py        retrain every algorithm on several seeds, any env (CartPole, LunarLander)
tools/evaluate_seeds.py   evaluate every seed's model -> results/seeds_<env>.csv
tools/plot_seeds.py       multi-seed and LunarLander charts
runs/<env>/               per-seed training logs (episode, return, steps)
results/                  evaluation.csv, robustness.csv, seeds_*.csv
assets/                   GIF and charts
```

## Acknowledgements

Started from [Greg Surma's CartPole DQN](https://github.com/gsurma/cartpole) (MIT) and rebuilt with PPO, A2C,
behavior cloning and the evaluation tooling for the STA303 AI course (2025–2026).

## License

[MIT](LICENSE)
