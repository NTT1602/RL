"""Diagnostic only (no training use): how do Group-1 / vdn_pure_v2 Hard policies fare vs the 17 heuristics + Staff?"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
from eval_v23_vs_heuristics import ALL_OPPONENTS, H7_NAMES, N_EPISODES, SEEDS, STD16_NAMES, run_matchup

POLS = {
    "opp_mappo_hard": D / "opponent_group_20261211/mappo/mappo_hard.pt",
    "opp_hard_zip": D / "opponent_group_20261211/hard.pt",
    "opp_vdn_hard": D / "opponent_group_20261211/vdn/vdn_hard.pt",
    "vdn_pure_v2": D / "opponent_vdn_pure_v2_20261211/vdn_pure_v2_hard.pt",
}

def main():
    t0 = perf_counter()
    tasks = [(name, str(p), "hard", opp, SEEDS, False) for name, p in POLS.items() for opp in ALL_OPPONENTS]
    res = {n: {} for n in POLS}
    with ProcessPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(run_matchup, t) for t in tasks]
        for f in as_completed(futs):
            name, setting, opp, m = f.result()
            res[name][opp] = m
            print(f"[{name:14s}] vs {opp:13s} | win {100*m['win']:5.1f}% | K/D {m['kd_ratio']:5.2f} | len {m['mean_len']:5.0f} | term {m['term']:.3f}", flush=True)
    summ = {}
    for name in POLS:
        r = res[name]
        summ[name] = dict(h7=float(np.mean([r[k]["term"] for k in H7_NAMES])),
                          all16=float(np.mean([r[k]["term"] for k in STD16_NAMES])),
                          all17=float(np.mean([r[k]["term"] for k in list(STD16_NAMES) + ["blitz"]])))
        print(f"SUMMARY {name}: {summ[name]}")
    out = D / "eval_group1_vs_heuristics_20261212.json"
    out.write_text(json.dumps({"results": res, "summary": summ}, indent=2), encoding="utf-8")
    print(f"Saved {out} in {perf_counter()-t0:.1f}s")

if __name__ == "__main__":
    main()
