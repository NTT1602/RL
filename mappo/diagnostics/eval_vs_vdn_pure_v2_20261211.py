"""Fast GPU-batched symmetric Hard gauntlet: MAPPO v19/v20/v21/v22 vs vdn_pure_v2_hard,
plus reference matches vs Staff Base Policy and opponent group."""

import json
import os
from pathlib import Path
from time import perf_counter

import battle_zones as bz
import numpy as np
import torch

from eval_v19_vs_opponent_20261211 import (
    DEFAULT_SEED,
    STAFF_POLICY,
    combine_sides,
    fmt_row,
    summarize_perspective,
    team_names,
)

DIAGNOSTICS = Path(__file__).resolve().parent
OUTPUT = DIAGNOSTICS.parent
VDN_NEW = DIAGNOSTICS / "opponent_vdn_pure_v2_20261211" / "vdn_pure_v2_hard.pt"
OPP_DIR = DIAGNOSTICS / "opponent_group_20261211"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.inference_mode()
def run_batched_side(red_path: Path, blue_path: Path, seeds: list[int], batch_envs: int = 8):
    """Run `len(seeds)` Hard episodes in parallel chunks of `batch_envs` with batched GPU inference."""
    red_mod = torch.jit.load(str(red_path), map_location=DEVICE).eval()
    blue_mod = torch.jit.load(str(blue_path), map_location=DEVICE).eval()
    torch.manual_seed(seeds[0])
    np.random.seed(seeds[0])

    all_eps = []
    envs = [bz.parallel_env("hard", max_cycles=500) for _ in range(min(batch_envs, len(seeds)))]
    try:
        for chunk_start in range(0, len(seeds), len(envs)):
            chunk_seeds = seeds[chunk_start:chunk_start + len(envs)]
            active = list(range(len(chunk_seeds)))
            obs_list = [None] * len(chunk_seeds)
            R_list = [None] * len(chunk_seeds)
            B_list = [None] * len(chunk_seeds)
            for idx, s in enumerate(chunk_seeds):
                o, _ = envs[idx].reset(seed=s)
                obs_list[idx] = o
                R_list[idx] = team_names(envs[idx], "red")
                B_list[idx] = team_names(envs[idx], "blue")

            chunk_results = [None] * len(chunk_seeds)
            while active:
                red_obs_all, red_meta = [], []
                blue_obs_all, blue_meta = [], []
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


def main():
    t0 = perf_counter()
    print(f"Device: {DEVICE} ({torch.cuda.get_device_name() if DEVICE.type == 'cuda' else 'cpu'})", flush=True)

    # Inspect model
    env = bz.parallel_env("hard", max_cycles=10)
    obs, _ = env.reset(seed=DEFAULT_SEED)
    x = torch.from_numpy(np.stack([obs[a] for a in team_names(env, "red")]).astype(np.float32)).to(DEVICE)
    env.close()
    m = torch.jit.load(str(VDN_NEW), map_location=DEVICE).eval()
    with torch.no_grad():
        y = m(x).float().cpu()
        y17 = m(x[:17]).float().cpu()
        probs = torch.softmax(y, dim=-1)
        ent = -(probs * probs.clamp_min(1e-12).log()).sum(-1).mean().item()
        maxp = probs.max(dim=-1).values.mean().item()
        nparams = sum(p.numel() for p in m.parameters())
    print(
        f"[inspect] vdn_pure_v2_hard | shape={tuple(y.shape)} y17={tuple(y17.shape)} "
        f"finite={torch.isfinite(y).all().item()} min={y.min().item():.2f} max={y.max().item():.2f} "
        f"ent={ent:.3f} maxp={maxp:.3f} params={nparams:,}",
        flush=True,
    )

    h2h_specs = [
        ("v22_hard_vs_vdn_pure_v2", "v22_hard", OUTPUT / "v22_kaggle/mappo_hard.pt", "vdn_pure_v2", VDN_NEW, 25),
        ("v22_easy_vs_vdn_pure_v2", "v22_easy", OUTPUT / "v22_kaggle/mappo_easy.pt", "vdn_pure_v2", VDN_NEW, 25),
        ("v21_hard_vs_vdn_pure_v2", "v21_hard", OUTPUT / "v21_kaggle/mappo_hard.pt", "vdn_pure_v2", VDN_NEW, 25),
        ("v20_hard_vs_vdn_pure_v2", "v20_hard", OUTPUT / "v20_kaggle/mappo_hard.pt", "vdn_pure_v2", VDN_NEW, 25),
        ("v19_hard_vs_vdn_pure_v2", "v19_hard", OUTPUT / "v19_kaggle/mappo_hard.pt", "vdn_pure_v2", VDN_NEW, 25),
        ("opp_mappo_vs_vdn_pure_v2", "opp_mappo_hard", OPP_DIR / "mappo/mappo_hard.pt", "vdn_pure_v2", VDN_NEW, 10),
        ("opp_vdn_vs_vdn_pure_v2", "opp_vdn_hard", OPP_DIR / "vdn/vdn_hard.pt", "vdn_pure_v2", VDN_NEW, 10),
    ]

    h2h_out = {}
    for mid, fn, fp, on, op, n_seeds in h2h_specs:
        seeds = list(range(DEFAULT_SEED, DEFAULT_SEED + n_seeds))
        r_eps = run_batched_side(fp, op, seeds, batch_envs=8)
        b_eps = run_batched_side(op, fp, seeds, batch_envs=8)
        r_sum = summarize_perspective(r_eps, "red")
        b_sum = summarize_perspective(b_eps, "blue")
        comb = combine_sides(r_eps, b_eps)
        h2h_out[mid] = {
            "focal": fn,
            "opponent": on,
            "combined": comb,
            "focal_as_red": r_sum,
            "focal_as_blue": b_sum,
        }
        print(
            f"  done {fn:15s} vs {on:12s} | W-D-L {comb['wins']:2d}-{comb['draws']:2d}-{comb['losses']:2d} "
            f"(R:{r_sum['wins']}-{r_sum['losses']}, B:{b_sum['wins']}-{b_sum['losses']}) | "
            f"Kill {comb['kill_pct']:5.1f}% Death {comb['death_pct']:5.1f}% | K/D {comb['kd_ratio']:5.2f} | "
            f"Len {comb['mean_len']:5.1f} | S_B {comb['s_b']:.4f}",
            flush=True,
        )

    staff_eps = run_batched_side(VDN_NEW, STAFF_POLICY, list(range(DEFAULT_SEED, DEFAULT_SEED + 20)), batch_envs=8)
    st_sum = summarize_perspective(staff_eps, "red")

    header = (
        f"{'Matchup (focal perspective)':34s} | {'W-D-L':8s} | {'Win%':6s} | {'Drw%':5s} | "
        f"{'Kill%':6s} | {'Dth%':6s} | {'K/D':5s} | {'AlvΔ':5s} | {'Len':5s} | {'S_B':6s}"
    )
    print("\n" + "=" * len(header))
    print("HARD GAUNTLET vs vdn_pure_v2_hard [STOCHASTIC (official)]")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for mid, fn, _, on, _, _ in h2h_specs:
        d = h2h_out[mid]
        print(fmt_row(f"{fn} vs {on} (ALL)", d["combined"]))
        print(fmt_row("   ├─ as Red", d["focal_as_red"]))
        print(fmt_row("   └─ as Blue", d["focal_as_blue"]))
        print("-" * len(header))
    print("\nREFERENCE: vdn_pure_v2_hard (Red) vs Staff Base Policy (Blue)")
    print("-" * len(header))
    print(fmt_row("vdn_pure_v2 vs staff_base", st_sum))
    print("=" * len(header))

    out_path = DIAGNOSTICS / "eval_vs_vdn_pure_v2_20261211.json"
    out_path.write_text(
        json.dumps(
            {
                "elapsed_sec": round(perf_counter() - t0, 1),
                "inspect": dict(params=nparams, ent=round(ent, 3), maxp=round(maxp, 3),
                                min=round(y.min().item(), 2), max=round(y.max().item(), 2)),
                "head_to_head": h2h_out,
                "vdn_pure_v2_vs_staff": st_sum,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved {out_path} in {perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
