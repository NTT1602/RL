"""Evaluate v24 exported TorchScript policies (Easy & Hard) against all 17 heuristics
(16 standard heuristics + NTT1602/RL blitz) + Staff base_policy on the exact same
20 validation seeds (31415000..31415019) used for v19, v21, v22, and v23."""

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from eval_v23_vs_heuristics import (
    ALL_OPPONENTS,
    DIAGNOSTICS,
    H7_NAMES,
    N_EPISODES,
    OUTPUT,
    SEEDS,
    STD16_NAMES,
    run_matchup,
)

V24_DIR = OUTPUT / "v24_kaggle"
V19_JSON = DIAGNOSTICS / "eval_v19_heuristics_20261211.json"
V22_JSON = DIAGNOSTICS / "eval_v22_heuristics_20261211.json"
V23_JSON = DIAGNOSTICS / "eval_v23_heuristics_20261211.json"


def main():
    t0 = perf_counter()
    tasks = []
    for setting in ("easy", "hard"):
        pol_path = str(V24_DIR / f"mappo_{setting}.pt")
        for opp in ALL_OPPONENTS:
            tasks.append(("v24", pol_path, setting, opp, SEEDS, False))

    n_workers = min(os.cpu_count() or 4, 8)
    print(f"Running {len(tasks)} matchups ({N_EPISODES} eps each = {len(tasks)*N_EPISODES} games) on {n_workers} CPU workers...", flush=True)
    results = {"easy": {}, "hard": {}}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(run_matchup, t) for t in tasks]
        for fut in as_completed(futs):
            _, setting, opp, m = fut.result()
            results[setting][opp] = m
            print(f"  [v24][{setting:4s}] vs {opp:13s} | win {100*m['win']:5.1f}% | draw {100*m['draw']:4.1f}% | "
                  f"kill {m['kill_pct']:5.1f}% | death {m['death_pct']:5.1f}% | K/D {m['kd_ratio']:5.2f} | "
                  f"len {m['mean_len']:5.1f} | term {m['term']:.3f}", flush=True)

    v19 = json.loads(V19_JSON.read_text(encoding="utf-8")) if V19_JSON.exists() else None
    v22 = json.loads(V22_JSON.read_text(encoding="utf-8")) if V22_JSON.exists() else None
    v23 = json.loads(V23_JSON.read_text(encoding="utf-8")) if V23_JSON.exists() else None

    summary = {"seeds": [SEEDS[0], SEEDS[-1]], "n_episodes": N_EPISODES, "results": results, "h7": {}}
    print("\n" + "=" * 124)
    for setting in ("easy", "hard"):
        h7 = float(np.mean([results[setting][name]["term"] for name in H7_NAMES]))
        all16 = float(np.mean([results[setting][name]["term"] for name in STD16_NAMES]))
        all17 = float(np.mean([results[setting][name]["term"] for name in list(STD16_NAMES) + ["blitz"]]))
        summary["h7"][setting] = {"h7_term": h7, "all16_term": all16, "all17_term": all17}
        print(f"SUMMARY [{setting.upper()}]: H7 = {h7:.4f} | All-16 = {all16:.4f} | All-17(+blitz) = {all17:.4f}")
        if v19 and v22 and v23:
            print(
                f"  Ref -> v19: H7={v19['h7'][setting]['h7_term']:.4f}, All16={v19['h7'][setting]['all16_term']:.4f} | "
                f"v22: H7={v22['h7'][setting]['h7_term']:.4f}, All16={v22['h7'][setting]['all16_term']:.4f} | "
                f"v23: H7={v23['h7'][setting]['h7_term']:.4f}, All16={v23['h7'][setting]['all16_term']:.4f}"
            )
        print(
            f"{'Opponent':14s} | {'Grp':5s} | {'Win%':6s} | {'Drw%':5s} | {'Kill%':6s} | {'Dth%':6s} | "
            f"{'K/D':6s} | {'Len':5s} | {'v24':6s} | {'v19':6s} | {'v22':6s} | {'v23':6s} | {'Δv23':7s}"
        )
        print("-" * 124)
        for opp in ALL_OPPONENTS:
            m = results[setting][opp]
            grp = "H7" if opp in H7_NAMES else ("Base" if opp == "base_policy" else ("New" if opp == "blitz" else "Extra"))
            if opp == "blitz":
                v19_t = v23["blitz_comparison"][setting].get("v19", {}).get("term", float("nan")) if v23 else float("nan")
                v22_t = v23["blitz_comparison"][setting].get("v22", {}).get("term", float("nan")) if v23 else float("nan")
            else:
                v19_t = v19["results"][setting][opp]["term"] if v19 else float("nan")
                v22_t = v22["results"][setting][opp]["term"] if v22 else float("nan")
            v23_t = v23["results"][setting][opp]["term"] if v23 else float("nan")
            delta = m["term"] - v23_t if not np.isnan(v23_t) else float("nan")
            print(
                f"{opp:14s} | {grp:5s} | {100*m['win']:5.1f}% | {100*m['draw']:4.1f}% | "
                f"{m['kill_pct']:5.1f}% | {m['death_pct']:5.1f}% | {m['kd_ratio']:6.2f} | "
                f"{m['mean_len']:5.0f} | {m['term']:.4f} | {v19_t:.4f} | {v22_t:.4f} | {v23_t:.4f} | {delta:+.4f}"
            )
        print()

    out_path = DIAGNOSTICS / "eval_v24_heuristics_20261212.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
