"""Render battle replay GIFs with live HUD (tick, Red vs Blue alive counts) for any two TorchScript policies."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
import battle_zones as bz


def load_pol(path: str, deterministic: bool = False):
    m = torch.jit.load(path, map_location="cpu").eval()

    @torch.no_grad()
    def act(x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return np.zeros(0, dtype=np.int64)
        logits = m(torch.as_tensor(x, dtype=torch.float32))
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        if deterministic:
            return logits.argmax(-1).numpy()
        return torch.distributions.Categorical(logits=logits).sample().numpy()

    return act


def add_hud(frame: np.ndarray, title: str, t: int, n_r: int, n_b: int) -> Image.Image:
    base = Image.fromarray(frame)
    w, h = base.size
    bar_h = 34
    canvas = Image.new("RGB", (w, h + bar_h), (18, 20, 26))
    canvas.paste(base, (0, bar_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 4), title, fill=(235, 240, 250))
    draw.text((8, 18), f"t={t:3d}  |  RED: {n_r:2d}", fill=(255, 110, 110))
    draw.text((145, 18), f"BLUE: {n_b:2d}", fill=(110, 170, 255))
    return canvas


def render_match(red_name: str, red_path: str, blue_name: str, blue_path: str, out_gif: Path,
                 setting: str = "hard", seed: int = 64_000_000, cell: int = 8, stride: int = 2,
                 fps: int = 12, max_cycles: int = 500):
    env = bz.parallel_env(setting, max_cycles=max_cycles)
    obs, _ = env.reset(seed=seed)
    R = [a for a in env.possible_agents if a.startswith("red")]
    B = [a for a in env.possible_agents if a.startswith("blue")]
    rp, bp = load_pol(red_path), load_pol(blue_path)
    title = f"RED: {red_name}  vs  BLUE: {blue_name}"

    frames = []
    t = 0
    while env.agents:
        live = set(env.agents)
        n_r = sum(1 for n in R if n in live)
        n_b = sum(1 for n in B if n in live)
        if t % stride == 0:
            frames.append(add_hud(bz.render_state(env.state(), cell=cell), title, t, n_r, n_b))
        xr = np.zeros((len(R), 13, 13, 7), np.float32)
        xb = np.zeros((len(B), 13, 13, 7), np.float32)
        for i, n in enumerate(R):
            if n in live:
                xr[i] = obs[n]
        for i, n in enumerate(B):
            if n in live:
                xb[i] = obs[n]
        ar, ab = rp(xr), bp(xb)
        act = {n: int(a) for n, a in zip(R, ar) if n in live}
        act.update({n: int(a) for n, a in zip(B, ab) if n in live})
        obs, *_ = env.step(act)
        t += 1

    st = env.get_stats()
    # Hold final frame for 1.5s
    end_title = f"{title}  -> WIN: {st['winner'].upper()} (t={st['frames']})"
    final_img = add_hud(
        bz.render_state(env.state(), cell=cell), end_title, st["frames"],
        st["n_red"] - st["red_deaths"], st["n_blue"] - st["red_kills"],
    )
    frames.append(final_img)
    durations = [int(1000 / fps)] * (len(frames) - 1) + [1800]

    out_gif.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_gif, save_all=True, append_images=frames[1:],
        duration=durations, loop=0, optimize=True,
    )
    print(f"[GIF] {out_gif.name:34s} | win={st['winner']:4s} frames={st['frames']:3d} "
          f"R_kill={st['red_kills']:2d} R_death={st['red_deaths']:2d} | {len(frames)} frames "
          f"({out_gif.stat().st_size / 1024:.0f} KB)", flush=True)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="/t/friend_policies/replays")
    ap.add_argument("--red", type=str, default=None)
    ap.add_argument("--blue", type=str, default=None)
    ap.add_argument("--red-name", type=str, default="red")
    ap.add_argument("--blue-name", type=str, default="blue")
    ap.add_argument("--name", type=str, default="match.gif")
    ap.add_argument("--seed", type=int, default=64_000_000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.red and args.blue:
        render_match(args.red_name, args.red, args.blue_name, args.blue, out_dir / args.name, seed=args.seed)
        return

    Q0 = "/t/qmix_pure_exp/q0_base_o0/best_online.pt"
    Q3 = "/t/qmix_pure_exp/q3_cmd_app_o0/best_target.pt"
    MAPPO = "/t/friend_policies/mappo/mappo_hard.pt"
    VDN = "/t/friend_policies/vdn/vdn_hard.pt"
    HARD = "/t/friend_policies/friend_hard.pt"

    matches = [
        ("q0_vs_mappo_hard.gif", "QMIX_q0", Q0, "Friend_MAPPO", MAPPO),
        ("q0_vs_friend_hard.gif", "QMIX_q0", Q0, "Friend_hard.zip", HARD),
        ("q0_vs_vdn_hard.gif", "QMIX_q0", Q0, "Friend_VDN", VDN),
        ("q3_vs_friend_hard.gif", "QMIX_q3", Q3, "Friend_hard.zip", HARD),
    ]
    for fname, rn, rp, bn, bp in matches:
        render_match(rn, rp, bn, bp, out_dir / fname, seed=args.seed)


if __name__ == "__main__":
    main()
