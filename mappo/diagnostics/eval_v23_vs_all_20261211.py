"""Fast GPU-batched symmetric head-to-head evaluation: MAPPO v23 vs Group 1, vdn_pure_v2,
v22, v21, v20, v19 + Hard combat telemetry & keyframes."""

import json
from pathlib import Path
from time import perf_counter

import battle_zones as bz
import numpy as np
import torch
from PIL import Image, ImageDraw

from eval_v19_vs_opponent_20261211 import (
    DEFAULT_SEED,
    combine_sides,
    fmt_row,
    summarize_perspective,
    team_names,
)
from eval_vs_vdn_pure_v2_20261211 import DEVICE, run_batched_side
from deep_analysis_v19_vs_opponent_20261211 import (
    KEYFRAME_STEPS,
    ScaledTorchPolicy,
    TeamTelemetry,
    stack_obs,
)

DIAGNOSTICS = Path(__file__).resolve().parent
OUTPUT = DIAGNOSTICS.parent
V23_DIR = OUTPUT / "v23_kaggle"
OPP_DIR = DIAGNOSTICS / "opponent_group_20261211"
VDN_NEW = DIAGNOSTICS / "opponent_vdn_pure_v2_20261211" / "vdn_pure_v2_hard.pt"
REPLAY_DIR = DIAGNOSTICS / "replays_v23_20261211"


@torch.inference_mode()
def run_batched_side_setting(setting: str, red_path: Path, blue_path: Path, seeds: list[int], batch_envs: int = 8):
    if setting == "hard":
        return run_batched_side(red_path, blue_path, seeds, batch_envs=batch_envs)
    red_mod = torch.jit.load(str(red_path), map_location=DEVICE).eval()
    blue_mod = torch.jit.load(str(blue_path), map_location=DEVICE).eval()
    torch.manual_seed(seeds[0])
    np.random.seed(seeds[0])

    all_eps = []
    envs = [bz.parallel_env(setting, max_cycles=500) for _ in range(min(batch_envs, len(seeds)))]
    try:
        for chunk_start in range(0, len(seeds), len(envs)):
            chunk_seeds = seeds[chunk_start:chunk_start + len(envs)]
            active = list(range(len(chunk_seeds)))
            obs_list, R_list, B_list = [None] * len(chunk_seeds), [None] * len(chunk_seeds), [None] * len(chunk_seeds)
            for idx, s in enumerate(chunk_seeds):
                o, _ = envs[idx].reset(seed=s)
                obs_list[idx] = o
                R_list[idx] = team_names(envs[idx], "red")
                B_list[idx] = team_names(envs[idx], "blue")
            chunk_results = [None] * len(chunk_seeds)
            while active:
                red_obs_all, red_meta, blue_obs_all, blue_meta = [], [], [], []
                for idx in active:
                    o = obs_list[idx]
                    live = set(envs[idx].agents)
                    r_names = [n for n in R_list[idx] if n in live]
                    b_names = [n for n in B_list[idx] if n in live]
                    if r_names:
                        red_meta.append((idx, r_names, len(red_obs_all), len(red_obs_all) + len(r_names)))
                        red_obs_all.extend(o[n] for n in r_names)
                    if b_names:
                        blue_meta.append((idx, b_names, len(blue_obs_all), len(blue_obs_all) + len(b_names)))
                        blue_obs_all.extend(o[n] for n in b_names)
                actions_by_env = {idx: {} for idx in active}
                if red_obs_all:
                    xr = torch.from_numpy(np.asarray(red_obs_all, dtype=np.float32)).to(DEVICE, non_blocking=True)
                    lr = red_mod(xr)
                    if isinstance(lr, (tuple, list)):
                        lr = lr[0]
                    ar = torch.distributions.Categorical(logits=lr.float()).sample().cpu().numpy()
                    for idx, names, s0, s1 in red_meta:
                        actions_by_env[idx].update(zip(names, map(int, ar[s0:s1])))
                if blue_obs_all:
                    xb = torch.from_numpy(np.asarray(blue_obs_all, dtype=np.float32)).to(DEVICE, non_blocking=True)
                    lb = blue_mod(xb)
                    if isinstance(lb, (tuple, list)):
                        lb = lb[0]
                    ab = torch.distributions.Categorical(logits=lb.float()).sample().cpu().numpy()
                    for idx, names, s0, s1 in blue_meta:
                        actions_by_env[idx].update(zip(names, map(int, ab[s0:s1])))
                next_active = []
                for idx in active:
                    o, *_ = envs[idx].step(actions_by_env[idx])
                    obs_list[idx] = o
                    if envs[idx].agents:
                        next_active.append(idx)
                    else:
                        st = envs[idx].get_stats()
                        st["seed"] = chunk_seeds[idx]
                        chunk_results[idx] = st
                active = next_active
            all_eps.extend(chunk_results)
    finally:
        for e in envs:
            e.close()
    return all_eps


def collect_telemetry(opp_name: str, opp_path: Path, seeds: list[int]):
    torch.manual_seed(seeds[0])
    np.random.seed(seeds[0])
    red_mod = torch.jit.load(str(V23_DIR / "mappo_hard.pt"), map_location="cpu").eval()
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
                label = f"t={t:3d} | v23(R)={ra:2d} vs {opp_name}(B)={ba:2d}"
            else:
                last_t = max(keyframes.keys())
                arr, (ra, ba) = keyframes[last_t]
                label = f"t={t:3d} (ended@{last_t}) R={ra:2d} B={ba:2d}"
            sheet.paste(Image.fromarray(arr), (x0, y0 + pad))
            draw.text((x0 + 4, y0 + 5), label, fill=(235, 235, 240))
        sheet.save(REPLAY_DIR / f"keyframes_v23_vs_{opp_name}.png")
    return red_tel.summary(), blue_tel.summary()


def main():
    t0 = perf_counter()
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name() if DEVICE.type == 'cuda' else 'cpu'})", flush=True)
    v23_e, v23_h = V23_DIR / "mappo_easy.pt", V23_DIR / "mappo_hard.pt"

    env = bz.parallel_env("hard", max_cycles=10)
    obs, _ = env.reset(seed=DEFAULT_SEED)
    x = torch.from_numpy(np.stack([obs[a] for a in team_names(env, "red")]).astype(np.float32))
    env.close()
    for name, p in [("v23_easy", v23_e), ("v23_hard", v23_h)]:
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
        ("hard_v23_vs_opp_mappo_hard", "hard", "v23_hard", v23_h, "opp_mappo_hard", OPP_DIR / "mappo/mappo_hard.pt", 25),
        ("hard_v23_vs_opp_hard_zip", "hard", "v23_hard", v23_h, "opp_hard_zip", OPP_DIR / "hard.pt", 25),
        ("hard_v23_vs_opp_vdn_hard", "hard", "v23_hard", v23_h, "opp_vdn_hard", OPP_DIR / "vdn/vdn_hard.pt", 25),
        ("hard_v23_vs_vdn_pure_v2", "hard", "v23_hard", v23_h, "vdn_pure_v2", VDN_NEW, 25),
        ("hard_v23_vs_v22_hard", "hard", "v23_hard", v23_h, "v22_hard", OUTPUT / "v22_kaggle/mappo_hard.pt", 25),
        ("hard_v23_vs_v21_hard", "hard", "v23_hard", v23_h, "v21_hard", OUTPUT / "v21_kaggle/mappo_hard.pt", 25),
        ("hard_v23_vs_v20_hard", "hard", "v23_hard", v23_h, "v20_hard", OUTPUT / "v20_kaggle/mappo_hard.pt", 25),
        ("hard_v23_vs_v19_hard", "hard", "v23_hard", v23_h, "v19_hard", OUTPUT / "v19_kaggle/mappo_hard.pt", 25),
        # Easy arena
        ("easy_v23_vs_opp_mappo_easy", "easy", "v23_easy", v23_e, "opp_mappo_easy", OPP_DIR / "mappo/mappo_easy.pt", 20),
        ("easy_v23_vs_opp_vdn_easy", "easy", "v23_easy", v23_e, "opp_vdn_easy", OPP_DIR / "vdn/vdn_easy.pt", 20),
        ("easy_v23_vs_v22_easy", "easy", "v23_easy", v23_e, "v22_easy", OUTPUT / "v22_kaggle/mappo_easy.pt", 20),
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

    # Compact 10-ep telemetry on key Hard opponents
    tel_out = {}
    tel_seeds = list(range(DEFAULT_SEED, DEFAULT_SEED + 10))
    for on, op in [("opp_mappo_hard", OPP_DIR / "mappo/mappo_hard.pt"), ("opp_vdn_hard", OPP_DIR / "vdn/vdn_hard.pt")]:
        vt, ot = collect_telemetry(on, op, tel_seeds)
        tel_out[on] = {"v23_telemetry": vt, "opp_telemetry": ot}
        print(
            f"  [telemetry] v23_hard vs {on:14s} | open_adv={vt['opening_advance_pct']}% | "
            f"vis_stay={vt['vis_nonadj_stay_pct']}% | close={vt['vis_nonadj_close_gap_pct']}% | "
            f"ret={vt['vis_healthy_retreat_pct']}% | focus={vt['focus_lowest_hp_pct']}% | "
            f"kill_shot={vt['kill_shot_pct']}% | lanch={vt['local_lanchester_ratio']}",
            flush=True,
        )

    header = (
        f"{'Matchup (focal = v23)':34s} | {'W-D-L':8s} | {'Win%':6s} | {'Drw%':5s} | "
        f"{'Kill%':6s} | {'Dth%':6s} | {'K/D':5s} | {'AlvΔ':5s} | {'Len':5s} | {'S_B':6s}"
    )
    print("\n" + "=" * len(header))
    print("HEAD-TO-HEAD SUMMARY: MAPPO v23 vs All Opponents & v19-v22 [STOCHASTIC]")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for mid, setting, fn, _, on, _, _ in h2h_specs:
        d = h2h_out[mid]
        print(fmt_row(f"[{setting.upper()}] {fn} vs {on} (ALL)", d["combined"]))
        print(fmt_row("   ├─ as Red", d["focal_as_red"]))
        print(fmt_row("   └─ as Blue", d["focal_as_blue"]))
        print("-" * len(header))

    out_path = DIAGNOSTICS / "eval_v23_vs_all_20261211.json"
    out_path.write_text(
        json.dumps({"elapsed_sec": round(perf_counter() - t0, 1), "head_to_head": h2h_out, "telemetry": tel_out}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved {out_path} in {perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
