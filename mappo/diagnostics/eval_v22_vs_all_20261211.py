"""Symmetric head-to-head evaluation: MAPPO v22 vs Opponent Group, v21, v20, and v19,
plus Hard combat telemetry & keyframes.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import battle_zones as bz
import numpy as np
import torch
from PIL import Image, ImageDraw

from eval_v19_vs_opponent_20261211 import (
    DEFAULT_SEED,
    combine_sides,
    fmt_row,
    run_side_task,
)
from deep_analysis_v19_vs_opponent_20261211 import (
    KEYFRAME_STEPS,
    TIMELINE_STEPS,
    ScaledTorchPolicy,
    TeamTelemetry,
    stack_obs,
    team_names,
)

DIAGNOSTICS = Path(__file__).resolve().parent
OUTPUT = DIAGNOSTICS.parent
V19_DIR = OUTPUT / "v19_kaggle"
V20_DIR = OUTPUT / "v20_kaggle"
V21_DIR = OUTPUT / "v21_kaggle"
V22_DIR = OUTPUT / "v22_kaggle"
OPP_DIR = DIAGNOSTICS / "opponent_group_20261211"
REPLAY_DIR = DIAGNOSTICS / "replays_v22_20261211"


def analyze_v22_hard_matchup(opp_name: str, opp_path: Path, seeds: list[int]):
    torch.set_num_threads(1)
    torch.manual_seed(seeds[0])
    np.random.seed(seeds[0])

    red_mod = torch.jit.load(str(V22_DIR / "mappo_hard.pt"), map_location="cpu").eval()
    blue_mod = torch.jit.load(str(opp_path), map_location="cpu").eval()
    red_pol = ScaledTorchPolicy(red_mod, temperature=1.0, deterministic=False)
    blue_pol = ScaledTorchPolicy(blue_mod, temperature=1.0, deterministic=False)

    red_tel = TeamTelemetry()
    blue_tel = TeamTelemetry()
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    keyframes = {}
    timeline = {t: {"red_alive": [], "blue_alive": [], "red_hp": [], "blue_hp": [],
                    "red_std": [], "blue_std": []} for t in TIMELINE_STEPS}

    env = bz.parallel_env("hard", max_cycles=500)
    try:
        for idx, s in enumerate(seeds):
            obs, _ = env.reset(seed=s)
            R, B = team_names(env, "red"), team_names(env, "blue")
            step = 0

            def snap(t):
                st = env.state()
                rm, bm = st[..., 1] > 0.5, st[..., 3] > 0.5
                ry, rx = np.nonzero(rm)
                by, bx = np.nonzero(bm)
                timeline[t]["red_alive"].append(int(rm.sum()))
                timeline[t]["blue_alive"].append(int(bm.sum()))
                timeline[t]["red_hp"].append(float(st[..., 2][rm].sum()))
                timeline[t]["blue_hp"].append(float(st[..., 4][bm].sum()))
                timeline[t]["red_std"].append(float(np.hypot(rx.std(), ry.std())) if len(rx) else np.nan)
                timeline[t]["blue_std"].append(float(np.hypot(bx.std(), by.std())) if len(bx) else np.nan)

            snap(0)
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
                if step in TIMELINE_STEPS:
                    snap(step)
                if idx == 0 and step in KEYFRAME_STEPS:
                    keyframes[step] = (bz.render_state(env.state(), cell=6), env.alive_counts())

            st_final = env.get_stats()
            final_st = env.state()
            for t in TIMELINE_STEPS:
                if len(timeline[t]["red_alive"]) < idx + 1:
                    timeline[t]["red_alive"].append(st_final["red_alive"])
                    timeline[t]["blue_alive"].append(st_final["blue_alive"])
                    timeline[t]["red_hp"].append(float(final_st[..., 2][final_st[..., 1] > 0.5].sum()))
                    timeline[t]["blue_hp"].append(float(final_st[..., 4][final_st[..., 3] > 0.5].sum()))
                    timeline[t]["red_std"].append(np.nan)
                    timeline[t]["blue_std"].append(np.nan)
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
            x0 = 8 + col * (w + 8)
            y0 = 8 + row * (h + pad + 8)
            if t in keyframes:
                arr, (ra, ba) = keyframes[t]
                label = f"t={t:3d} | v22(R)={ra:2d} vs {opp_name}(B)={ba:2d}"
            else:
                last_t = max(keyframes.keys())
                arr, (ra, ba) = keyframes[last_t]
                label = f"t={t:3d} (ended@{last_t}) R={ra:2d} B={ba:2d}"
            sheet.paste(Image.fromarray(arr), (x0, y0 + pad))
            draw.text((x0 + 4, y0 + 5), label, fill=(235, 235, 240))
        sheet.save(REPLAY_DIR / f"keyframes_v22_vs_{opp_name}.png")

    tl_out = {
        str(t): {k: (None if np.all(np.isnan(v)) else round(float(np.nanmean(v)), 2)) for k, v in d.items()}
        for t, d in timeline.items()
    }
    return opp_name, {
        "v22_telemetry": red_tel.summary(),
        "opp_telemetry": blue_tel.summary(),
        "timeline": tl_out,
    }


def main():
    t0 = perf_counter()
    v22_easy, v22_hard = V22_DIR / "mappo_easy.pt", V22_DIR / "mappo_hard.pt"
    v21_easy, v21_hard = V21_DIR / "mappo_easy.pt", V21_DIR / "mappo_hard.pt"
    v20_hard = V20_DIR / "mappo_hard.pt"
    v19_easy, v19_hard = V19_DIR / "mappo_easy.pt", V19_DIR / "mappo_hard.pt"
    opp_hard_zip = OPP_DIR / "hard.pt"
    opp_mappo_easy = OPP_DIR / "mappo" / "mappo_easy.pt"
    opp_mappo_hard = OPP_DIR / "mappo" / "mappo_hard.pt"
    opp_vdn_easy = OPP_DIR / "vdn" / "vdn_easy.pt"
    opp_vdn_hard = OPP_DIR / "vdn" / "vdn_hard.pt"

    env = bz.parallel_env("hard", max_cycles=10)
    obs, _ = env.reset(seed=DEFAULT_SEED)
    x = torch.from_numpy(np.stack([obs[a] for a in team_names(env, "red")]).astype(np.float32))
    env.close()
    for name, p in [("v22_easy", v22_easy), ("v22_hard", v22_hard)]:
        m = torch.jit.load(str(p), map_location="cpu").eval()
        with torch.no_grad():
            y = m(x)
            probs = torch.softmax(y, dim=-1)
            ent = -(probs * probs.clamp_min(1e-12).log()).sum(-1).mean().item()
            maxp = probs.max(dim=-1).values.mean().item()
            nparams = sum(par.numel() for par in m.parameters())
            temp = m.temperature.item() if hasattr(m, "temperature") else 1.0
        print(f"[inspect] {name:10s} | params={nparams:,} | T={temp:g} | ent={ent:.3f} | maxp={maxp:.3f} | finite={torch.isfinite(y).all().item()}", flush=True)

    h2h_specs = [
        # Hard arena
        ("hard_v22_vs_opp_mappo_hard", "hard", "v22_hard", v22_hard, "opp_mappo_hard", opp_mappo_hard, 25),
        ("hard_v22_vs_opp_hard_zip", "hard", "v22_hard", v22_hard, "opp_hard_zip", opp_hard_zip, 25),
        ("hard_v22_vs_opp_vdn_hard", "hard", "v22_hard", v22_hard, "opp_vdn_hard", opp_vdn_hard, 25),
        ("hard_v22_vs_v20_hard", "hard", "v22_hard", v22_hard, "v20_hard", v20_hard, 25),
        ("hard_v22_vs_v21_hard", "hard", "v22_hard", v22_hard, "v21_hard", v21_hard, 25),
        ("hard_v22_vs_v19_hard", "hard", "v22_hard", v22_hard, "v19_hard", v19_hard, 25),
        # Easy arena
        ("easy_v22_vs_opp_mappo_easy", "easy", "v22_easy", v22_easy, "opp_mappo_easy", opp_mappo_easy, 20),
        ("easy_v22_vs_opp_vdn_easy", "easy", "v22_easy", v22_easy, "opp_vdn_easy", opp_vdn_easy, 20),
        ("easy_v22_vs_v21_easy", "easy", "v22_easy", v22_easy, "v21_easy", v21_easy, 20),
        ("easy_v22_vs_v19_easy", "easy", "v22_easy", v22_easy, "v19_easy", v19_easy, 20),
    ]

    tasks = []
    for mid, setting, fn, fp, on, op, n_seeds in h2h_specs:
        seeds = list(range(DEFAULT_SEED, DEFAULT_SEED + n_seeds))
        tasks.append((mid, "focal_red", setting, fn, fp, on, op, seeds, False))
        tasks.append((mid, "focal_blue", setting, on, op, fn, fp, seeds, False))

    tel_specs = [
        ("opp_mappo_hard", opp_mappo_hard),
        ("opp_hard_zip", opp_hard_zip),
        ("opp_vdn_hard", opp_vdn_hard),
    ]
    tel_seeds = list(range(DEFAULT_SEED, DEFAULT_SEED + 15))

    n_workers = min(os.cpu_count() or 4, 8)
    total_games = sum(len(t[7]) for t in tasks) + len(tel_specs) * len(tel_seeds)
    print(f"Running {len(tasks)} h2h tasks + {len(tel_specs)} telemetry tasks ({total_games} games) on {n_workers} workers...", flush=True)

    raw = {}
    tel_out = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        h2h_futs = [pool.submit(run_side_task, t) for t in tasks]
        tel_futs = [pool.submit(analyze_v22_hard_matchup, on, op, tel_seeds) for on, op in tel_specs]
        for fut in as_completed(h2h_futs):
            mid, side_tag, setting, rn, bn, summary, eps = fut.result()
            raw.setdefault(mid, {})[side_tag] = dict(setting=setting, red=rn, blue=bn, summary=summary, episodes=eps)
            print(
                f"  done [{setting:4s}] {rn:14s} vs {bn:14s} ({side_tag:10s}) | "
                f"W-D-L {summary['wins']:2d}-{summary['draws']:2d}-{summary['losses']:2d} | "
                f"Kill {summary['kill_pct']:5.1f}% Death {summary['death_pct']:5.1f}% | "
                f"K/D {summary['kd_ratio']:5.2f} | S_B {summary['s_b']:.4f}",
                flush=True,
            )
        for fut in as_completed(tel_futs):
            on, data = fut.result()
            tel_out[on] = data
            vt = data["v22_telemetry"]
            print(
                f"  [telemetry] v22_hard vs {on:14s} | open_adv={vt['opening_advance_pct']}% | "
                f"vis_stay={vt['vis_nonadj_stay_pct']}% | close={vt['vis_nonadj_close_gap_pct']}% | "
                f"ret={vt['vis_healthy_retreat_pct']}% | focus={vt['focus_lowest_hp_pct']}% | "
                f"kill_shot={vt['kill_shot_pct']}% | lanch={vt['local_lanchester_ratio']}",
                flush=True,
            )

    header = (
        f"{'Matchup (focal = v22)':34s} | {'W-D-L':8s} | {'Win%':6s} | {'Drw%':5s} | "
        f"{'Kill%':6s} | {'Dth%':6s} | {'K/D':5s} | {'AlvΔ':5s} | {'Len':5s} | {'S_B':6s}"
    )
    print("\n" + "=" * len(header))
    print("HEAD-TO-HEAD SUMMARY: MAPPO v22 vs Opponent Group, v21, v20 & v19 [STOCHASTIC]")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    h2h_out = {}
    for mid, setting, fn, _, on, _, _ in h2h_specs:
        r_data = raw[mid]["focal_red"]
        b_data = raw[mid]["focal_blue"]
        comb = combine_sides(r_data["episodes"], b_data["episodes"])
        h2h_out[mid] = {
            "setting": setting,
            "focal": fn,
            "opponent": on,
            "combined": comb,
            "focal_as_red": r_data["summary"],
            "focal_as_blue": b_data["summary"],
        }
        print(fmt_row(f"[{setting.upper()}] {fn} vs {on} (ALL)", comb))
        print(fmt_row("   ├─ as Red", r_data["summary"]))
        print(fmt_row("   └─ as Blue", b_data["summary"]))
        print("-" * len(header))

    payload = {
        "elapsed_sec": round(perf_counter() - t0, 1),
        "head_to_head": h2h_out,
        "telemetry": tel_out,
    }
    out_path = DIAGNOSTICS / "eval_v22_vs_all_20261211.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path} in {perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
