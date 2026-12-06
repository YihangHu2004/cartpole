"""Multi-seed charts, light and dark (one small multiple per algorithm, one thin line per seed):
  assets/seeds-training-{light,dark}.png     CartPole training curves (runs/CartPole-v1/*.csv)
  assets/seeds-robustness-{light,dark}.png   CartPole survival vs sensor noise (results/seeds_CartPole-v1.csv)
  assets/lunar-training-{light,dark}.png     LunarLander training curves (runs/LunarLander-v3/*.csv)

    python tools/plot_seeds.py
"""
import csv
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from plot_results import ALGOS, THEMES, style  # noqa: E402  (same palette and axes as the other charts)


def curves(env, col, k):
    out = {}
    for p in sorted(glob.glob(f"runs/{env}/*_s*.csv")):
        a = re.search(r"(\w+)_s\d+\.csv$", p).group(1).upper()
        v = np.array([float(r[col]) for r in csv.DictReader(open(p))])
        out.setdefault(a, []).append(np.convolve(v, np.ones(k) / k, mode="valid"))
    return out, k


LABELS = {"DQNFIX": "DQN + stabilizers", "DQN_LL": "DQN, CartPole settings"}


def small_multiples(t, name, series, x_of, ylim, xlabel, ylabel, title, ref=None, refs_label=None, keys=ALGOS):
    fig, axes = plt.subplots(1, len(keys), figsize=(3.4 * len(keys), 3.6), dpi=150, sharey=True)
    fig.patch.set_facecolor(t["bg"])
    for ax, a in zip(axes, keys):
        color = t["c"]["DQN" if a.startswith("DQN") else a]
        style(ax, t)
        if ref is not None:
            ax.axhline(ref, color=t["sub"], lw=1, ls=(0, (4, 3)))
            ax.annotate(refs_label, (0, ref), xycoords=("axes fraction", "data"), xytext=(2, 4),
                        textcoords="offset points", color=t["sub"], fontsize=8.5)
        ys = series[a]
        for y in ys:
            ax.plot(x_of(y), y, color=color, lw=1.1, alpha=0.45)
        n = min(len(y) for y in ys)
        mean = np.mean([y[:n] for y in ys], axis=0)
        ax.plot(x_of(mean), mean, color=color, lw=2.4)
        if np.mean(mean[-100:]) < ylim[0]:
            ax.text(0.5, 0.62, f"diverged: last-100 mean\n{np.mean(mean[-100:]):,.0f}, off the chart",
                    transform=ax.transAxes, ha="center", va="center", color=t["fg"], fontsize=9.5)
        label = LABELS.get(a if not (a == "DQN" and len(keys) == 4) else "DQN_LL", a)
        ax.set_title(f"{label}  ({len(ys)} seeds)", loc="left", color=t["fg"], fontsize=10.5)
        ax.set_ylim(*ylim)
        ax.set_xlabel(xlabel, color=t["sub"])
    axes[0].set_ylabel(ylabel, color=t["sub"])
    fig.suptitle(title, x=0.01, ha="left", color=t["fg"], fontsize=11.5)
    fig.tight_layout()
    fig.savefig(f"assets/{name}.png", facecolor=t["bg"])
    plt.close(fig)


def robustness_series():
    rows = [r for r in csv.DictReader(open("results/seeds_CartPole-v1.csv")) if r["test"] == "noise"]
    out = {}
    for a in ALGOS:
        seeds = sorted({r["seed"] for r in rows if r["algo"] == a})
        out[a] = [np.array([float(r["mean"]) for r in rows if r["algo"] == a and r["seed"] == s]) for s in seeds]
    return out


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5})
    sigmas = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    for theme, t in THEMES.items():
        cp, k = curves("CartPole-v1", "steps", 20)
        small_multiples(t, f"seeds-training-{theme}", cp, lambda y, k=k: np.arange(k, k + len(y)), (0, 520),
                        "Training episode", "Steps balanced (max 500)",
                        "CartPole training, 5 independent seeds each (thin: one seed, 20-episode average; bold: mean)")
        small_multiples(t, f"seeds-robustness-{theme}", robustness_series(), lambda y: sigmas[:len(y)], (0, 1050),
                        "Sensor noise σ", "Mean steps survived (of 1000)",
                        "Noise stress test per seed (thin: one trained model; bold: mean of 5)")
        if glob.glob("runs/LunarLander-v3/*.csv"):
            ll, k = curves("LunarLander-v3", "return", 50)
            small_multiples(t, f"lunar-training-{theme}", ll, lambda y, k=k: np.arange(k, k + len(y)), (-400, 300),
                            "Training episode", "Episode return",
                            "LunarLander training, 5 seeds each (thin: one seed, 50-episode average; bold: mean)",
                            ref=200, refs_label="solved = 200", keys=[k for k in ["DQN", "DQNFIX", "PPO", "A2C"] if k in ll])
    print("ok")
