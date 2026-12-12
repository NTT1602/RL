"""Fast GPU-batched symmetric head-to-head evaluation: MAPPO v25 vs Group 1, vdn_pure_v2,
v24_r3, v24, v23, v22, v21, v20 (Hard) & Group 1, v24, v22 (Easy) + combat telemetry & keyframes."""

import json
import sys
from pathlib import Path
from time import perf_counter

import battle_zones as bz
import numpy as np
import torch
from PIL import Image, ImageDraw

DIAGNOSTICS = Path(__file__).resolve().parent
OUTPUT = DIAGNOSTICS.parent
sys.path.insert(0, str(DIAGNOSTICS))

from eval_v19_vs_opponent_20261211 import (
    DEFAULT_SEED,
    combine_sides,
    fmt_row,
    summarize_perspective,
    team_names,
)
from eval_v23_vs_all_20261211 import run_batched_side_setting
from eval_vs_vdn_pure_v2_20261211 import DEVICE
from deep_analysis_v19_vs_opponent_20261211 import (
    KEYFRAME_STEPS,
    ScaledTorchPolicy,
    TeamTelemetry,
    stack_obs,
)

V25_DIR = OUTPUT / "v25_kaggle"
V24R3_HARD = Path("/mnt/c/Users/Admin/.gemini/antigravity/brain/e4747025-4c14-48aa-b225-1a058142027f/scratch/results3/mappo_hard.pt")
OPP_DIR = DIAGNOSTICS / "opponent_group_20261211"
VDN_NEW = DIAGNOSTICS / "opponent_vdn_pure_v2_20261211" / "vdn_pure_v2_hard.pt"
REPLAY_DIR = DIAGNOSTICS / "replays_v25_20261212"


def collect_telemetry(focal_path: Path, opp_name: str, opp_path: Path, seeds: list[int]):
    torch.manual_seed(seeds[0])
    np.random.seed(seeds[0])
    red_mod = torch.jit.load(str(focal_path), map_location="cpu").eval()
    blue_mod = torch.jit.load(str(opp_path), map_location="cpu").eval()
    red_pol = ScaledTorchPolicy(red_mod, temperature=1.0, deterministic=False)
    blue_pol = ScaledTorchPolicy(blue_mod, temperature=1.0, deterministic=False)
    red_tel, blue_tel = TeamTelemetry(), TeamTelemetry()
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    keyframes = {}
    env = bz.parallel_env("hard", max_cycles=500)
    try:
        for idx, s in enumerate(seeds):
            obs, _ = env.reset(seed=s)
            R, B = team_names(env, "red"), team_names(env, "blue")
            step = 0
            if idx == 0 and 0 in KEYFRAME_STEPS:
                keyframes[0] = (bz.render_state(env.state(), cell=6), env.alive_counts())
            while env.agents:
                live = set(env.agents)
                xr, mr = stack_obs(obs, R, live)
                xb, mb = stack_obs(obs, B, live)
                ar, ab = red_pol.act(xr), blue_pol.act(xb)
                red_tel.record_local(xr[mr], ar[mr], step)
                blue_tel.record_local(xb[mb], ab[mb], step)
                actions = {n: int(a) for n, a, m in zip(R, ar, mr) if m}
                actions.update({n: int(a) for n, a, m in zip(B, ab, mb) if m})
                obs, *_ = env.step(actions)
                step += 1
                if idx == 0 and step in KEYFRAME_STEPS:
                    keyframes[step] = (bz.render_state(env.state(), cell=6), env.alive_counts())
    finally:
        env.close()

    if keyframes:
        sample_img = next(iter(keyframes.values()))[0]
        h, w = sample_img.shape[:2]
        pad = 24
        sheet = Image.new("RGB", (3 * w + 4 * 8, 2 * (h + pad) + 3 * 8), (20, 20, 24))
        draw = ImageDraw.Draw(sheet)
        for slot, t in enumerate(KEYFRAME_STEPS):
            row, col = divmod(slot, 3)
            x0, y0 = 8 + col * (w + 8), 8 + row * (h + pad + 8)
            if t in keyframes:
                arr, (ra, ba) = keyframes[t]
                label = f"t={t:3d} | v25(R)={ra:2d} vs {opp_name}(B)={ba:2d}"
            else:
                last_t = max(keyframes.keys())
                arr, (ra, ba) = keyframes[last_t]
                label = f"t={t:3d} (ended@{last_t}) R={ra:2d} B={ba:2d}"
            sheet.paste(Image.fromarray(arr), (x0, y0 + pad))
            draw.text((x0 + 4, y0 + 5), label, fill=(235, 235, 240))
        sheet.save(REPLAY_DIR / f"keyframes_v25_vs_{opp_name}.png")
    return red_tel.summary(), blue_tel.summary()


def main():
    t0 = perf_counter()
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name() if DEVICE.type == 'cuda' else 'cpu'})", flush=True)
    v25_e, v25_h = V25_DIR / "mappo_easy.pt", V25_DIR / "mappo_hard.pt"

    env = bz.parallel_env("hard", max_cycles=10)
    obs, _ = env.reset(seed=DEFAULT_SEED)
    x = torch.from_numpy(np.stack([obs[a] for a in team_names(env, "red")]).astype(np.float32))
    env.close()
    for name, p in [("v25_easy", v25_e), ("v25_hard", v25_h)]:
        m = torch.jit.load(str(p), map_location="cpu").eval()
        with torch.no_grad():
            y = m(x)
            probs = torch.softmax(y, dim=-1)
            ent = -(probs * probs.clamp_min(1e-12).log()).sum(-1).mean().item()
            maxp = probs.max(dim=-1).values.mean().item()
            temp = m.temperature.item() if hasattr(m, "temperature") else 1.0
        print(f"[inspect] {name:10s} | params={sum(par.numel() for par in m.parameters()):,} | T={temp:g} | ent={ent:.3f} | maxp={maxp:.3f} | finite={torch.isfinite(y).all().item()}", flush=True)

    h2h_specs = [
        # Hard arena
        ("hard_v25_vs_opp_mappo_hard", "hard", "v25_hard", v25_h, "opp_mappo_hard", OPP_DIR / "mappo/mappo_hard.pt", 25),
        ("hard_v25_vs_opp_hard_zip", "hard", "v25_hard", v25_h, "opp_hard_zip", OPP_DIR / "hard.pt", 25),
        ("hard_v25_vs_opp_vdn_hard", "hard", "v25_hard", v25_h, "opp_vdn_hard", OPP_DIR / "vdn/vdn_hard.pt", 25),
        ("hard_v25_vs_vdn_pure_v2", "hard", "v25_hard", v25_h, "vdn_pure_v2", VDN_NEW, 25),
        ("hard_v25_vs_v24r3_hard", "hard", "v25_hard", v25_h, "v24r3_hard", V24R3_HARD, 25),
        ("hard_v25_vs_v24_hard", "hard", "v25_hard", v25_h, "v24_hard", OUTPUT / "v24_kaggle/mappo_hard.pt", 25),
        ("hard_v25_vs_v23_hard", "hard", "v25_hard", v25_h, "v23_hard", OUTPUT / "v23_kaggle/mappo_hard.pt", 25),
        ("hard_v25_vs_v22_hard", "hard", "v25_hard", v25_h, "v22_hard", OUTPUT / "v22_kaggle/mappo_hard.pt", 25),
        ("hard_v25_vs_v21_hard", "hard", "v25_hard", v25_h, "v21_hard", OUTPUT / "v21_kaggle/mappo_hard.pt", 25),
        ("hard_v25_vs_v20_hard", "hard", "v25_hard", v25_h, "v20_hard", OUTPUT / "v20_kaggle/mappo_hard.pt", 25),
        # Easy arena
        ("easy_v25_vs_opp_mappo_easy", "easy", "v25_easy", v25_e, "opp_mappo_easy", OPP_DIR / "mappo/mappo_easy.pt", 20),
        ("easy_v25_vs_opp_vdn_easy", "easy", "v25_easy", v25_e, "opp_vdn_easy", OPP_DIR / "vdn/vdn_easy.pt", 20),
        ("easy_v25_vs_v24_easy", "easy", "v25_easy", v25_e, "v24_easy", OUTPUT / "v24_kaggle/mappo_easy.pt", 20),
        ("easy_v25_vs_v22_easy", "easy", "v25_easy", v25_e, "v22_easy", OUTPUT / "v22_kaggle/mappo_easy.pt", 20),
    ]

    h2h_out = {}
    for mid, setting, fn, fp, on, op, n_seeds in h2h_specs:
        seeds = list(range(DEFAULT_SEED, DEFAULT_SEED + n_seeds))
        r_eps = run_batched_side_setting(setting, fp, op, seeds, batch_envs=8)
        b_eps = run_batched_side_setting(setting, op, fp, seeds, batch_envs=8)
        r_sum = summarize_perspective(r_eps, "red")
        b_sum = summarize_perspective(b_eps, "blue")
        comb = combine_sides(r_eps, b_eps)
        h2h_out[mid] = {
            "setting": setting, "focal": fn, "opponent": on,
            "combined": comb, "focal_as_red": r_sum, "focal_as_blue": b_sum,
        }
        print(
            f"  done [{setting:4s}] {fn:9s} vs {on:14s} | W-D-L {comb['wins']:2d}-{comb['draws']:2d}-{comb['losses']:2d} "
            f"(R:{r_sum['wins']}-{r_sum['losses']}, B:{b_sum['wins']}-{b_sum['losses']}) | "
            f"Kill {comb['kill_pct']:5.1f}% Dth {comb['death_pct']:5.1f}% | K/D {comb['kd_ratio']:5.2f} | "
            f"Len {comb['mean_len']:5.1f} | S_B {comb['s_b']:.4f}",
            flush=True,
        )

    tel_out = {}
    tel_seeds = list(range(DEFAULT_SEED, DEFAULT_SEED + 10))
    for on, op in [
        ("opp_mappo_hard", OPP_DIR / "mappo/mappo_hard.pt"),
        ("opp_hard_zip", OPP_DIR / "hard.pt"),
        ("opp_vdn_hard", OPP_DIR / "vdn/vdn_hard.pt"),
        ("vdn_pure_v2", VDN_NEW),
    ]:
        vt, ot = collect_telemetry(v25_h, on, op, tel_seeds)
        tel_out[on] = {"v25_telemetry": vt, "opp_telemetry": ot}
        print(
            f"  [telemetry] v25_hard vs {on:14s} | open_adv={vt['opening_advance_pct']}% | "
            f"vis_stay={vt['vis_nonadj_stay_pct']}% | close={vt['vis_nonadj_close_gap_pct']}% | "
            f"ret={vt['vis_healthy_retreat_pct']}% | focus={vt['focus_lowest_hp_pct']}% | "
            f"kill_shot={vt['kill_shot_pct']}% | lanch={vt['local_lanchester_ratio']}",
            flush=True,
        )

    out_path = DIAGNOSTICS / "eval_v25_vs_all_20261212.json"
    out_path.write_text(
        json.dumps({"elapsed_sec": round(perf_counter() - t0, 1), "head_to_head": h2h_out, "telemetry": tel_out}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved {out_path} in {perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
