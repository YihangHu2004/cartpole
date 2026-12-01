"""README charts, light and dark:
  assets/training-{light,dark}.png    episode score while training (scores/*.csv)
  assets/robustness-{light,dark}.png  survival vs sensor noise (results/robustness.csv)

    python tools/plot_results.py
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ALGOS = ["DQN", "PPO", "A2C"]
THEMES = {
    "light": dict(bg="#ffffff", fg="#191919", sub="#666666", grid="#e6e6e6",
                  c={"DQN": "#257de0", "PPO": "#f47230", "A2C": "#00a888"}),
    "dark": dict(bg="#0d1117", fg="#efefef", sub="#9c9c9c", grid="#30363d",
                 c={"DQN": "#338ced", "PPO": "#e76624", "A2C": "#00a888"}),
}


def style(ax, t):
    ax.set_facecolor(t["bg"])
    ax.grid(axis="y", color=t["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(t["grid"])
    ax.tick_params(colors=t["sub"], length=0)


def training(t, name):
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    fig.patch.set_facecolor(t["bg"]); style(ax, t)
    for a in ALGOS:
        v = np.array([float(r[0]) for r in csv.reader(open(f"scores/CartPole-v1_{a.lower()}_scores.csv")) if r])
        x = np.arange(1, len(v) + 1)
        ax.plot(x, v, color=t["c"][a], lw=0.8, alpha=0.18)
        k = 20
        ma = np.convolve(v, np.ones(k) / k, mode="valid")
        ax.plot(x[k - 1:], ma, color=t["c"][a], lw=2, label=f"{a} ({len(v)} episodes)")
        ax.annotate(a, (x[-1], ma[-1]), textcoords="offset points", xytext=(6, 0), va="center",
                    color=t["fg"], fontsize=10)
    ax.set_xlim(0, 640); ax.set_ylim(0, 520)
    ax.set_xlabel("Training episode", color=t["sub"]); ax.set_ylabel("Steps balanced (max 500)", color=t["sub"])
    ax.set_title("Training: steps balanced per episode (20-episode moving average; faint = raw)",
                 loc="left", color=t["fg"], fontsize=11.5, pad=10)
    ax.legend(loc="lower center", frameon=False, labelcolor=t["fg"], fontsize=9.5)
    fig.tight_layout(); fig.savefig(f"assets/training-{name}.png", facecolor=t["bg"]); plt.close(fig)


def robustness(t, name):
    rows = list(csv.DictReader(open("results/robustness.csv")))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=150, sharey=True)
    fig.patch.set_facecolor(t["bg"])
    for ax, (title, fmt) in zip(axes, [("Online RL agents", "{}"), ("Behavior clones of each agent", "BC (from {})")]):
        style(ax, t)
        ends = []
        for a in ALGOS:
            pts = [(float(r["sigma"]), float(r["mean"])) for r in rows if r["model"] == fmt.format(a)]
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=t["c"][a], lw=2, marker="o", ms=6, mec=t["bg"], mew=1.5, label=a)
            ends.append([ys[-1], a, xs[-1]])
        ends.sort()  # spread end labels at least 45 units apart so they never overlap
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 45)
        for y, a, x in ends:
            ax.annotate(a, (x, y), textcoords="offset points", xytext=(6, 0), va="center",
                        color=t["fg"], fontsize=9.5)
        ax.set_title(title, loc="left", color=t["fg"], fontsize=11)
        ax.set_xlim(-0.02, 0.58); ax.set_ylim(0, 1050)
        ax.set_xlabel("Sensor noise σ", color=t["sub"])
    axes[0].set_ylabel("Mean steps survived (of 1000)", color=t["sub"])
    axes[1].legend(loc="lower left", frameon=False, labelcolor=t["fg"], fontsize=9.5)
    fig.tight_layout(); fig.savefig(f"assets/robustness-{name}.png", facecolor=t["bg"]); plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5})
    for name, t in THEMES.items():
        training(t, name)
        robustness(t, name)
    print("ok")
