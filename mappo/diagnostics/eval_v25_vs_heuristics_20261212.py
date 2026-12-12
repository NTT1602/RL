"""Evaluate MAPPO v25 (Easy & Hard) against all 17 heuristics (16 standard + NTT1602/RL blitz)
+ Staff base_policy on the exact same 20 validation seeds (31415000..31415019)."""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

DIAGNOSTICS = Path(__file__).resolve().parent
OUTPUT = DIAGNOSTICS.parent
sys.path.insert(0, str(DIAGNOSTICS))

from eval_v23_vs_heuristics import (
    ALL_OPPONENTS,
    H7_NAMES,
    N_EPISODES,
    SEEDS,
    STD16_NAMES,
    run_matchup,
)

V25_DIR = OUTPUT / "v25_kaggle"
V24_JSON = DIAGNOSTICS / "eval_v24_heuristics_20261212.json"
V24R3_JSON = DIAGNOSTICS / "eval_v24_results3_heuristics_20261212.json"


def main():
    t0 = perf_counter()
    tasks = []
    for setting in ("easy", "hard"):
        pol_path = str(V25_DIR / f"mappo_{setting}.pt")
        for opp in ALL_OPPONENTS:
            tasks.append(("v25", pol_path, setting, opp, SEEDS, False))

    n_workers = min(os.cpu_count() or 4, 8)
    print(f"Running {len(tasks)} matchups ({N_EPISODES} eps each = {len(tasks)*N_EPISODES} games) on {n_workers} CPU workers...", flush=True)
    results = {"easy": {}, "hard": {}}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(run_matchup, t) for t in tasks]
        for fut in as_completed(futs):
            _, setting, opp, m = fut.result()
            results[setting][opp] = m
            print(f"  [v25][{setting:4s}] vs {opp:13s} | win {100*m['win']:5.1f}% | draw {100*m['draw']:4.1f}% | "
                  f"kill {m['kill_pct']:5.1f}% | death {m['death_pct']:5.1f}% | K/D {m['kd_ratio']:5.2f} | "
                  f"len {m['mean_len']:5.1f} | term {m['term']:.3f}", flush=True)

    v24 = json.loads(V24_JSON.read_text(encoding="utf-8")) if V24_JSON.exists() else None
    v24r3 = json.loads(V24R3_JSON.read_text(encoding="utf-8")) if V24R3_JSON.exists() else None

    summary = {"seeds": [SEEDS[0], SEEDS[-1]], "n_episodes": N_EPISODES, "results": results, "h7": {}}
    print("\n" + "=" * 120)
    for setting in ("easy", "hard"):
        h7 = float(np.mean([results[setting][name]["term"] for name in H7_NAMES]))
        all16 = float(np.mean([results[setting][name]["term"] for name in STD16_NAMES]))
        all17 = float(np.mean([results[setting][name]["term"] for name in list(STD16_NAMES) + ["blitz"]]))
        summary["h7"][setting] = {"h7_term": h7, "all16_term": all16, "all17_term": all17}
        print(f"SUMMARY [{setting.upper()}]: H7 = {h7:.4f} | All-16 = {all16:.4f} | All-17(+blitz) = {all17:.4f}")
        if v24:
            print(f"  Ref v24: H7={v24['h7'][setting]['h7_term']:.4f}, All16={v24['h7'][setting]['all16_term']:.4f}, All17={v24['h7'][setting]['all17_term']:.4f}")
        if setting == "hard" and v24r3:
            print(f"  Ref v24r3: H7={v24r3['h7']['hard']['h7_term']:.4f}, All16={v24r3['h7']['hard']['all16_term']:.4f}, All17={v24r3['h7']['hard']['all17_term']:.4f}")
        for opp in ALL_OPPONENTS:
            m = results[setting][opp]
            print(
                f"  {opp:14s} | win {100*m['win']:5.1f}% | drw {100*m['draw']:4.1f}% | "
                f"kill {m['kill_pct']:5.1f}% | dth {m['death_pct']:5.1f}% | K/D {m['kd_ratio']:6.2f} | "
                f"len {m['mean_len']:5.0f} | term {m['term']:.4f}"
            )
        print()

    out_path = DIAGNOSTICS / "eval_v25_heuristics_20261212.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
