"""Render the README demo: DQN, PPO and A2C side by side on the same episode with
noisy sensors (sigma = 0.3, see evaluate_all.py), until step 400.

    python tools/make_demo_gif.py [--seed 2] [--sigma 0.3] [--out assets/demo.gif]

The default seed is one illustrative episode in which A2C falls. Averages over
many episodes are in results/robustness.csv.
"""
from __future__ import annotations

import argparse
import os
import sys

import gymnasium as gym
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_all as E  # noqa: E402  (also chdirs to the repo root)

W, H, HEADER = 300, 200, 34


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--out", default="assets/demo.gif")
    args = ap.parse_args()

    font_path = os.path.join(matplotlib.get_data_path(), "fonts/ttf/DejaVuSans.ttf")
    font = ImageFont.truetype(font_path, 15)
    small = ImageFont.truetype(font_path, 12)

    names = ["DQN", "PPO", "A2C"]
    runs = {}
    for n in names:
        policy = E.load(n, 4, 2)
        env = gym.make("CartPole-v1", render_mode="rgb_array", max_episode_steps=args.steps)
        rng = np.random.default_rng(args.seed)
        s, _ = env.reset(seed=args.seed)
        frames, done = [env.render()], False
        while not done:
            obs = s + rng.normal(0.0, args.sigma, 4) * E.NOISE_SCALE
            s, _, term, trunc, _ = env.step(policy(obs.reshape(1, 4)))
            done = term or trunc
            frames.append(env.render())
        runs[n] = (frames, term)
        env.close()

    out = []
    for t in range(0, args.steps + 1, 2):
        canvas = Image.new("RGB", (W * 3 + 16, H + HEADER + 22), "white")
        d = ImageDraw.Draw(canvas)
        for k, n in enumerate(names):
            frames, fell = runs[n]
            alive = t < len(frames) - 1 or not fell
            img = Image.fromarray(frames[min(t, len(frames) - 1)]).resize((W, H), Image.LANCZOS)
            if not alive:
                img = Image.blend(img.convert("L").convert("RGB"), Image.new("RGB", img.size, "white"), 0.45)
            x = k * (W + 8)
            canvas.paste(img, (x, HEADER))
            d.text((x + 8, 8), n, fill="#191919", font=font)
            status = f"step {min(t, len(frames) - 1)}" if alive else f"fell at step {len(frames) - 1}"
            d.text((x + W - 8, 10), status, fill="#666666" if alive else "#dc3c3d", font=small, anchor="ra")
        d.text((8, H + HEADER + 4), f"Same episode, noisy sensors (σ = {args.sigma})", fill="#666666", font=small)
        out.append(canvas)

    pal = out[len(out) // 2].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    q = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in out]
    q += [q[-1]] * 20  # hold the last frame
    q[0].save(args.out, save_all=True, append_images=q[1:], duration=40, loop=0, optimize=True)
    print(args.out, len(q), "frames", os.path.getsize(args.out) // 1024, "KB")


if __name__ == "__main__":
    main()
