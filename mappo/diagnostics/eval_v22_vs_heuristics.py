"""Evaluate v22 exported TorchScript policies (Easy & Hard) against all 16 heuristics + Staff base_policy
on the exact same 20 validation seeds (31415000..31415019) used for v19 and v21."""

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from eval_v21_vs_heuristics import (
    DIAGNOSTICS,
    H7_NAMES,
    N_EPISODES,
    OUTPUT,
    SEEDS,
    run_matchup,
)

V22_DIR = OUTPUT / "v22_kaggle"
V19_JSON = DIAGNOSTICS / "eval_v19_heuristics_20261211.json"
V21_JSON = DIAGNOSTICS / "eval_v21_heuristics_20261211.json"


def main():
    t0 = perf_counter()
    opponents = [
        "aggr@0.1", "teacher", "commander", "crescent", "lanchester", "hedgehog", "zoneeco",
        "aggressive", "zone", "formation", "flank", "green_kiting", "hold", "greenhold", "pincer", "cautious",
        "base_policy",
    ]
    tasks = []
    for setting in ("easy", "hard"):
        pol_path = str(V22_DIR / f"mappo_{setting}.pt")
        for opp in opponents:
            tasks.append((pol_path, setting, opp, SEEDS, False))

    n_workers = min(os.cpu_count() or 4, 8)
    print(f"Running {len(tasks)} matchups ({N_EPISODES} eps each = {len(tasks)*N_EPISODES} games) on {n_workers} CPU workers...", flush=True)
    results = {"easy": {}, "hard": {}}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(run_matchup, t) for t in tasks]
        for fut in as_completed(futs):
            setting, opp, m = fut.result()
            results[setting][opp] = m
            print(f"  [{setting:4s}] vs {opp:13s} | win {100*m['win']:5.1f}% | draw {100*m['draw']:4.1f}% | "
                  f"kill {m['kill_pct']:5.1f}% | death {m['death_pct']:5.1f}% | K/D {m['kd_ratio']:5.2f} | "
                  f"len {m['mean_len']:5.1f} | term {m['term']:.3f}", flush=True)

    v19 = json.loads(V19_JSON.read_text(encoding="utf-8")) if V19_JSON.exists() else None
    v21 = json.loads(V21_JSON.read_text(encoding="utf-8")) if V21_JSON.exists() else None
    summary = {"seeds": [SEEDS[0], SEEDS[-1]], "n_episodes": N_EPISODES, "results": results, "h7": {}}
    print("\n" + "=" * 116)
    for setting in ("easy", "hard"):
        h7 = float(np.mean([results[setting][name]["term"] for name in H7_NAMES]))
        all_heur = [o for o in opponents if o != "base_policy"]
        mean_all = float(np.mean([results[setting][name]["term"] for name in all_heur]))
        summary["h7"][setting] = {"h7_term": h7, "all16_term": mean_all}
        cmp_str = ""
        if v19 and v21:
            cmp_str = (
                f"  (v19: H7={v19['h7'][setting]['h7_term']:.4f}, All16={v19['h7'][setting]['all16_term']:.4f} | "
                f"v21: H7={v21['h7'][setting]['h7_term']:.4f}, All16={v21['h7'][setting]['all16_term']:.4f})"
            )
        print(f"SUMMARY [{setting.upper()}]: H7 = {h7:.4f} | All-16 = {mean_all:.4f}{cmp_str}")
        print(f"{'Opponent':14s} | {'Grp':5s} | {'Win%':6s} | {'Drw%':5s} | {'Kill%':6s} | {'Dth%':6s} | {'K/D':6s} | {'Len':5s} | {'v22':6s} | {'v19':6s} | {'v21':6s} | {'Δv19':7s}")
        print("-" * 116)
        for opp in opponents:
            m = results[setting][opp]
            grp = "H7" if opp in H7_NAMES else ("Base" if opp == "base_policy" else "Extra")
            v19_t = v19["results"][setting][opp]["term"] if v19 else float("nan")
            v21_t = v21["results"][setting][opp]["term"] if v21 else float("nan")
            delta = m["term"] - v19_t if v19 else float("nan")
            print(f"{opp:14s} | {grp:5s} | {100*m['win']:5.1f}% | {100*m['draw']:4.1f}% | "
                  f"{m['kill_pct']:5.1f}% | {m['death_pct']:5.1f}% | {m['kd_ratio']:6.2f} | "
                  f"{m['mean_len']:5.0f} | {m['term']:.4f} | {v19_t:.4f} | {v21_t:.4f} | {delta:+.4f}")
        print()

    out_path = DIAGNOSTICS / "eval_v22_heuristics_20261211.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
