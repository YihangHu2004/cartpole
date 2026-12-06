"""Render the LunarLander demo: DQN with its CartPole settings, DQN with stabilizers
and PPO, side by side on the same episode.

    python tools/make_lunar_gif.py [--episode-seed 10001] [--out assets/lunar.gif]

Needs the trained weights in runs/LunarLander-v3/ (tools/multiseed.py; they are
not committed). Uses one model per algorithm, named below. By default the episode
is the first evaluation episode (seeds 10001+) in which both the stabilized DQN and
PPO score 200 or more, so it shows what a solved landing looks like. Averages over
100 episodes and all 5 seeds are in results/seeds_LunarLander-v3.csv.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys

import gymnasium as gym
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from tools.multiseed import make_agent  # noqa: E402

ENV = "LunarLander-v3"
PANELS = [("DQN, CartPole settings", "dqn", 3), ("DQN + stabilizers", "dqnfix", 1), ("PPO", "ppo", 4)]
W, H, HEADER, FOOTER = 330, 220, 30, 46


def load(algo, seed):
    agent = make_agent(algo, 8, 4)
    with contextlib.redirect_stdout(io.StringIO()):
        agent.load(f"runs/{ENV}/{algo}_s{seed}.torch")
    return lambda s: agent.act(np.reshape(s, (1, 8)), evaluation_mode=True)


def play(policy, seed, render=False):
    env = gym.make(ENV, render_mode="rgb_array" if render else None)
    s, _ = env.reset(seed=seed)
    frames, rets, ret, done = ([env.render()] if render else []), [0.0], 0.0, False
    while not done:
        s, r, term, trunc, _ = env.step(policy(s))
        done = term or trunc
        ret += r
        rets.append(ret)
        if render:
            frames.append(env.render())
    env.close()
    return frames, rets, term


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode-seed", type=int, default=0, help="0 = pick automatically")
    ap.add_argument("--out", default="assets/lunar.gif")
    args = ap.parse_args()

    policies = [load(a, s) for _, a, s in PANELS]
    seed = args.episode_seed
    if not seed:
        seed = next(sd for sd in range(10_001, 10_101)
                    if all(play(p, sd)[1][-1] >= 200 for p in policies[1:]))
    runs = [play(p, seed, render=True) for p in policies]

    font_path = os.path.join(matplotlib.get_data_path(), "fonts/ttf/DejaVuSans.ttf")
    font, small = ImageFont.truetype(font_path, 15), ImageFont.truetype(font_path, 12)
    # Stop shortly after the slowest lander; a hovering agent's 1000-step episode would make a 40 s GIF.
    n_frames = min(max(len(f) for f, _, _ in runs), max(len(f) for f, _, term in runs if term) + 60)
    out = []
    for t in range(0, n_frames, 2):
        canvas = Image.new("RGB", (W * 3 + 16, H + HEADER + FOOTER), "white")
        d = ImageDraw.Draw(canvas)
        for k, ((label, _, _), (frames, rets, term)) in enumerate(zip(PANELS, runs)):
            i = min(t, len(frames) - 1)
            over = t >= len(frames) - 1 or t + 2 >= n_frames
            img = Image.fromarray(frames[i]).resize((W, H), Image.LANCZOS)
            if over:
                img = Image.blend(img, Image.new("RGB", img.size, "white"), 0.35)
            x = k * (W + 8)
            canvas.paste(img, (x, HEADER))
            d.text((x + 8, 8), label, fill="#191919", font=font)
            if over:
                final = rets[-1]
                verdict = ("landed" if final >= 200 else "ended") if term else f"still hovering at the {len(frames) - 1}-step limit"
                if final < 0 and term:
                    verdict = "crashed"
                status = f"{verdict}, return {final:+.0f}"
                color = "#00875a" if final >= 200 else "#dc3c3d"
            else:
                status, color = f"step {i}, return {rets[i]:+.0f}", "#666666"
            d.text((x + 8, H + HEADER + 5), status, fill=color, font=small)
        d.text((8, H + HEADER + 27), f"Same episode (seed {seed}), one trained model per algorithm. 200+ = solved.",
               fill="#666666", font=small)
        out.append(canvas)

    # Build the palette from a mid-flight frame plus the final frame, so the status colours survive.
    mid, last = out[min(len(out) - 1, 60)], out[-1]
    both = Image.new("RGB", (mid.width, mid.height * 2))
    both.paste(mid, (0, 0)); both.paste(last, (0, mid.height))
    pal = both.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in out]
    q += [q[-1]] * 30  # hold the last frame
    q[0].save(args.out, save_all=True, append_images=q[1:], duration=40, loop=0, optimize=True)
    print(args.out, "seed", seed, len(q), "frames", os.path.getsize(args.out) // 1024, "KB",
          [round(r[1][-1]) for r in runs], [len(r[0]) - 1 for r in runs])


if __name__ == "__main__":
    main()
