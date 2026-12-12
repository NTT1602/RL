"""Symmetric head-to-head evaluation: MAPPO v19 vs opponent group policies.

Supports both sides (v19 as Red vs Opponent as Blue, and Opponent as Red vs v19 as Blue)
on Easy and Hard maps using the official starter_kit TorchPolicy sampling protocol.
"""

import argparse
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


DIAGNOSTICS = Path(__file__).resolve().parent
OUTPUT = DIAGNOSTICS.parent
ROOT = OUTPUT.parent
V19_DIR = OUTPUT / "v19_kaggle"
OPP_DIR = DIAGNOSTICS / "opponent_group_20261211"
STAFF_POLICY = ROOT / "staff_base_policy" / "base_policy_hard.pt"

DEFAULT_SEED = 20261216


class TorchPolicy:
    """Matches starter_kit.ipynb TorchPolicy exactly."""

    def __init__(self, module, device=torch.device("cpu"), deterministic=False):
        self.m = module.to(device).eval()
        self.device = device
        self.det = deterministic

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        if len(obs) == 0:
            return np.zeros(0, dtype=np.int64)
        logits = self.m(torch.as_tensor(obs, dtype=torch.float32, device=self.device))
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        if self.det:
            a = logits.argmax(-1)
        else:
            a = torch.distributions.Categorical(logits=logits).sample()
        return a.cpu().numpy()


def team_names(env, team: str):
    return [a for a in env.possible_agents if a.startswith(team)]


def stack_obs(obs_dict, names, live, shape=(13, 13, 7)):
    x = np.zeros((len(names),) + shape, dtype=np.float32)
    m = np.zeros(len(names), dtype=np.float32)
    for i, n in enumerate(names):
        if n in live:
            x[i] = obs_dict[n]
            m[i] = 1.0
    return x, m


def score_subtask_b(win: float, draw: float, kill_pct: float, death_pct: float) -> float:
    return float(0.8 * (win + 0.5 * draw) + 0.2 * (kill_pct - death_pct + 100.0) / 200.0)


def summarize_perspective(eps, perspective: str):
    """Summarize episode stats from `perspective` ('red' or 'blue')."""
    assert perspective in ("red", "blue")
    other = "blue" if perspective == "red" else "red"
    n = len(eps)
    n_self = eps[0][f"n_{perspective}"]
    n_opp = eps[0][f"n_{other}"]

    wins = sum(e["winner"] == perspective for e in eps)
    draws = sum(e["winner"] == "draw" for e in eps)
    losses = sum(e["winner"] == other for e in eps)
    timeouts = sum(e["frames"] >= 500 for e in eps)

    kills = sum(e[f"{perspective}_kills"] for e in eps)
    deaths = sum(e[f"{perspective}_deaths"] for e in eps)
    self_alive = float(np.mean([e[f"{perspective}_alive"] for e in eps]))
    opp_alive = float(np.mean([e[f"{other}_alive"] for e in eps]))

    win_rate = wins / n
    draw_rate = draws / n
    loss_rate = losses / n
    kill_pct = 100.0 * kills / (n_opp * n)
    death_pct = 100.0 * deaths / (n_self * n)
    kd_ratio = kills / max(1, deaths)
    mean_len = float(np.mean([e["frames"] for e in eps]))
    sb = score_subtask_b(win_rate, draw_rate, kill_pct, death_pct)

    return dict(
        episodes=n,
        wins=wins,
        draws=draws,
        losses=losses,
        timeouts=timeouts,
        win=win_rate,
        draw=draw_rate,
        loss=loss_rate,
        kill_pct=kill_pct,
        death_pct=death_pct,
        kd_ratio=kd_ratio,
        self_alive=self_alive,
        opp_alive=opp_alive,
        alive_margin=self_alive - opp_alive,
        mean_len=mean_len,
        s_b=sb,
    )


def combine_sides(red_eps, blue_eps):
    """Combine episodes where focal policy played Red (red_eps) and Blue (blue_eps)."""
    normalized = []
    for e in red_eps:
        normalized.append(
            dict(
                winner=e["winner"],
                frames=e["frames"],
                n_red=e["n_red"],
                n_blue=e["n_blue"],
                red_kills=e["red_kills"],
                red_deaths=e["red_deaths"],
                red_alive=e["red_alive"],
                blue_alive=e["blue_alive"],
            )
        )
    for e in blue_eps:
        w = e["winner"]
        swapped_w = "red" if w == "blue" else ("blue" if w == "red" else "draw")
        normalized.append(
            dict(
                winner=swapped_w,
                frames=e["frames"],
                n_red=e["n_blue"],
                n_blue=e["n_red"],
                red_kills=e["blue_kills"],
                red_deaths=e["blue_deaths"],
                red_alive=e["blue_alive"],
                blue_alive=e["red_alive"],
            )
        )
    return summarize_perspective(normalized, "red")


def run_side_task(args):
    matchup_id, side_tag, setting, red_name, red_path, blue_name, blue_path, seeds, deterministic = args
    torch.set_num_threads(1)
    torch.manual_seed(seeds[0] + (0 if side_tag == "focal_red" else 100_000))
    np.random.seed(seeds[0] + (0 if side_tag == "focal_red" else 100_000))

    red_mod = torch.jit.load(str(red_path), map_location="cpu").eval()
    blue_mod = torch.jit.load(str(blue_path), map_location="cpu").eval()
    red = TorchPolicy(red_mod, deterministic=deterministic)
    blue = TorchPolicy(blue_mod, deterministic=deterministic)

    env = bz.parallel_env(setting, max_cycles=500)
    eps = []
    try:
        for s in seeds:
            obs, _ = env.reset(seed=s)
            R, B = team_names(env, "red"), team_names(env, "blue")
            while env.agents:
                live = set(env.agents)
                xr, mr = stack_obs(obs, R, live)
                xb, mb = stack_obs(obs, B, live)
                ar, ab = red.act(xr), blue.act(xb)
                actions = {n: int(a) for n, a, m in zip(R, ar, mr) if m}
                actions.update({n: int(a) for n, a, m in zip(B, ab, mb) if m})
                obs, *_ = env.step(actions)
            st = env.get_stats()
            st["seed"] = s
            eps.append(st)
    finally:
        env.close()

    perspective = "red" if side_tag == "focal_red" else "blue"
    summary = summarize_perspective(eps, perspective)
    return matchup_id, side_tag, setting, red_name, blue_name, summary, eps


def fmt_row(label, m):
    wdl = f"{m['wins']:2d}-{m['draws']:2d}-{m['losses']:2d}"
    return (
        f"{label:34s} | {wdl:8s} | {100*m['win']:5.1f}% | {100*m['draw']:4.1f}% | "
        f"{m['kill_pct']:5.1f}% | {m['death_pct']:5.1f}% | {m['kd_ratio']:5.2f} | "
        f"{m['alive_margin']:+5.1f} | {m['mean_len']:5.1f} | {m['s_b']:.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hard-seeds", type=int, default=25, help="Seeds per side on Hard (total 2x games)")
    parser.add_argument("--easy-seeds", type=int, default=20, help="Seeds per side on Easy (total 2x games)")
    parser.add_argument("--staff-seeds", type=int, default=20, help="Seeds for optional opponent vs Staff reference")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Starting seed")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 4, 8))
    parser.add_argument("--deterministic", action="store_true", help="Use argmax instead of official stochastic sampling")
    parser.add_argument("--skip-staff", action="store_true", help="Skip opponent vs Staff Base Policy reference checks")
    parser.add_argument(
        "--output",
        type=Path,
        default=DIAGNOSTICS / "eval_v19_vs_opponent_20261211.json",
    )
    args = parser.parse_args()

    t0 = perf_counter()
    v19_easy = V19_DIR / "mappo_easy.pt"
    v19_hard = V19_DIR / "mappo_hard.pt"
    opp_hard_zip = OPP_DIR / "hard.pt"
    opp_mappo_easy = OPP_DIR / "mappo" / "mappo_easy.pt"
    opp_mappo_hard = OPP_DIR / "mappo" / "mappo_hard.pt"
    opp_vdn_easy = OPP_DIR / "vdn" / "vdn_easy.pt"
    opp_vdn_hard = OPP_DIR / "vdn" / "vdn_hard.pt"

    # (matchup_id, setting, focal_name, focal_path, opp_name, opp_path, n_seeds)
    h2h_specs = [
        # Hard arena (Subtask B)
        ("hard_v19_vs_opp_mappo_hard", "hard", "v19_hard", v19_hard, "opp_mappo_hard", opp_mappo_hard, args.hard_seeds),
        ("hard_v19_vs_opp_hard_zip", "hard", "v19_hard", v19_hard, "opp_hard_zip", opp_hard_zip, args.hard_seeds),
        ("hard_v19_vs_opp_vdn_hard", "hard", "v19_hard", v19_hard, "opp_vdn_hard", opp_vdn_hard, args.hard_seeds),
        # Easy arena
        ("easy_v19_vs_opp_mappo_easy", "easy", "v19_easy", v19_easy, "opp_mappo_easy", opp_mappo_easy, args.easy_seeds),
        ("easy_v19_vs_opp_vdn_easy", "easy", "v19_easy", v19_easy, "opp_vdn_easy", opp_vdn_easy, args.easy_seeds),
    ]

    tasks = []
    for mid, setting, fn, fp, on, op, n_seeds in h2h_specs:
        seeds = list(range(args.seed, args.seed + n_seeds))
        tasks.append((mid, "focal_red", setting, fn, fp, on, op, seeds, args.deterministic))
        tasks.append((mid, "focal_blue", setting, on, op, fn, fp, seeds, args.deterministic))

    staff_specs = []
    if not args.skip_staff and STAFF_POLICY.exists():
        staff_seeds = list(range(args.seed, args.seed + args.staff_seeds))
        staff_specs = [
            ("staff_opp_mappo_hard", "hard", "opp_mappo_hard", opp_mappo_hard),
            ("staff_opp_hard_zip", "hard", "opp_hard_zip", opp_hard_zip),
            ("staff_opp_vdn_hard", "hard", "opp_vdn_hard", opp_vdn_hard),
            ("staff_opp_mappo_easy", "easy", "opp_mappo_easy", opp_mappo_easy),
            ("staff_opp_vdn_easy", "easy", "opp_vdn_easy", opp_vdn_easy),
        ]
        for mid, setting, fn, fp in staff_specs:
            tasks.append((mid, "focal_red", setting, fn, fp, "staff_base", STAFF_POLICY, staff_seeds, args.deterministic))

    mode_str = "DETERMINISTIC" if args.deterministic else "STOCHASTIC (official)"
    total_games = sum(len(t[7]) for t in tasks)
    print(f"Running {len(tasks)} tasks ({total_games} games) [{mode_str}] on {args.workers} CPU workers...", flush=True)

    raw = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(run_side_task, t) for t in tasks]
        for fut in as_completed(futs):
            mid, side_tag, setting, rn, bn, summary, eps = fut.result()
            raw.setdefault(mid, {})[side_tag] = dict(
                setting=setting, red=rn, blue=bn, summary=summary, episodes=eps
            )
            tag = f"[{setting:4s}] {rn} vs {bn} ({side_tag})"
            print(
                f"  done {tag:48s} | W-D-L {summary['wins']:2d}-{summary['draws']:2d}-{summary['losses']:2d} | "
                f"Kill {summary['kill_pct']:5.1f}% Death {summary['death_pct']:5.1f}% | "
                f"K/D {summary['kd_ratio']:5.2f} | S_B {summary['s_b']:.4f}",
                flush=True,
            )

    header = (
        f"{'Matchup (focal perspective)':34s} | {'W-D-L':8s} | {'Win%':6s} | {'Drw%':5s} | "
        f"{'Kill%':6s} | {'Dth%':6s} | {'K/D':5s} | {'AlvΔ':5s} | {'Len':5s} | {'S_B':6s}"
    )
    print("\n" + "=" * len(header))
    print(f"HEAD-TO-HEAD SUMMARY: MAPPO v19 vs Opponent Group [{mode_str}]")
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

    staff_out = {}
    if staff_specs:
        print("\nREFERENCE: Opponent Group (Red) vs Staff Base Policy (Blue)")
        print("-" * len(header))
        for mid, setting, fn, _ in staff_specs:
            s_data = raw[mid]["focal_red"]["summary"]
            staff_out[mid] = {"setting": setting, "policy": fn, "summary": s_data}
            print(fmt_row(f"[{setting.upper()}] {fn} vs staff", s_data))
        print("=" * len(header))

    payload = {
        "mode": "deterministic" if args.deterministic else "stochastic",
        "seed_start": args.seed,
        "hard_seeds_per_side": args.hard_seeds,
        "easy_seeds_per_side": args.easy_seeds,
        "staff_seeds": args.staff_seeds,
        "elapsed_sec": round(perf_counter() - t0, 2),
        "head_to_head": h2h_out,
        "opponent_vs_staff": staff_out,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved results to {args.output} in {perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
