"""Fast 4-way internal round-robin among our top 4 Value-Based candidates (6 eps/side on 64M)
combined with their existing H2H scores vs the 3 rival models -> true 6-opponent Subtask B ranking!
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/t/work")
import numpy as np
import bz_league as L


def main():
    t0 = time.monotonic()
    CANDS = {
        "sp70_qmix": "/t/qmix_pure_exp/v3b_sp70_etax014_o0/best_target.pt",
        "v4_qmix": "/t/qmix_pure_exp/v4_qmix_lethal_sp70_o0/best_target.pt",
        "vdn_exp1": "/t/qmix_pure_exp/v3b_vdn_exp1_sp55_o0/best_target.pt",
        "lethal_0953": "/t/qmix_pure_exp/v3b_combat_lethal_o0/best_target.pt",
        "q0_base": "/t/qmix_pure_exp/q0_base_o0/best_online.pt",
    }
    names = list(CANDS.keys())
    seeds = L.validation_seeds(6, base=64_000_000)
    matchups = {}
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i != j:
                matchups[f"{a}|{b}"] = (
                    dict(kind="torchscript", path=CANDS[a]),
                    dict(kind="torchscript", path=CANDS[b]),
                )

    res = L.run_matchups(matchups, "hard", seeds, n_workers=8, verbose=False)
    mat = {a: {} for a in names}
    for a in names:
        for b in names:
            if a == b:
                continue
            r_eps = res[f"{a}|{b}"]
            b_eps = res[f"{b}|{a}"]
            w_r = float(np.mean([e["winner"] == "red" for e in r_eps]))
            w_b = float(np.mean([e["winner"] == "blue" for e in b_eps]))
            mat[a][b] = round(0.5 * (w_r + w_b), 4)

    print(f"=== INTERNAL 5-WAY ROUND-ROBIN (6 eps/side = 12 games/pair, {time.monotonic()-t0:.1f}s) ===")
    hdr = f"{'model':13s} | " + " ".join(f"{n:>11s}" for n in names) + " | INTERNAL_AVG"
    print(hdr)
    print("-" * len(hdr))
    for a in names:
        vals = [mat[a][b] for b in names if b != a]
        row_s = " ".join(f"{'--':>11s}" if a == b else f"{mat[a][b]*100:10.1f}%" for b in names)
        print(f"{a:13s} | {row_s} | {np.mean(vals)*100:6.1f}%")
    Path("/t/qmix_pure_exp/tourney_top5.json").write_text(json.dumps(mat, indent=2))


if __name__ == "__main__":
    main()
