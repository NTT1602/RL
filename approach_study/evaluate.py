"""Evaluate the nets of teach.py: red vs aggressive@0.1 (validation opponent, no base) and vs the staff
base (evaluation only), at T=1 and T=0.25, with the behaviour fingerprint of heuristic_study/study.py.

    python evaluate.py [episodes]   -> results/eval.json + a printed table
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np

sys.path.insert(0, "/t/work")
sys.path.insert(0, "/t/heuristic_study")
import bz_league as L  # noqa: E402
import study as S  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SEED0 = 31_415_000
OPPONENTS = {"aggr@0.1": dict(kind="heuristic", mode="aggressive", noise=0.1),
             "base": dict(kind="torchscript", path=S.BASE)}


def main(n):
    reds = {"teacher (highest HP)": dict(kind="heuristic", mode="aggressive", target="highest")}
    methods = os.environ.get("EVAL_METHODS", "bc,weighted,coord,aux_head,combo").split(",")
    temps = [float(t) for t in os.environ.get("EVAL_TEMPS", "1,0.25").split(",")]
    if os.environ.get("EVAL_METHODS"):
        reds = {}                                    # teacher rows already in results/eval.json
    for m in methods:
        p = os.path.join(HERE, "nets", f"{m}.pt")
        if os.path.exists(p):
            for t in temps:
                reds[f"{m} T={t:g}"] = dict(kind="torchscript", path=p, temperature=t)
    seeds = [SEED0 + k for k in range(n)]
    tasks = [(f"{r}|{o}", rs, os_, "hard", seeds[i:i + 4]) for r, rs in reds.items() for o, os_ in OPPONENTS.items()
             for i in range(0, n, 4)]
    res, t0 = {}, time.time()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "12")), mp_context=mp.get_context("spawn")) as ex:
        for name, out in ex.map(S.run_chunk, tasks):
            res.setdefault(name, []).extend(e for _, e in out)
    rows = []
    for key, eps in res.items():
        red, opp = key.split("|")
        terms = L.episode_terms(eps)
        f = dict(zip(S.FP_KEYS, np.sum([[e["fingerprint"]["red"][k] for k in S.FP_KEYS] for e in eps], 0)))
        rows.append(dict(red=red, opp=opp, n=len(eps), term=float(terms.mean()), ci=L.bootstrap_ci([terms]),
                         win=float(np.mean([e["winner"] == "red" for e in eps])),
                         death=float(100 * np.mean([e["red_deaths"] / e["n_red"] for e in eps])),
                         len_median=float(np.median([e["frames"] for e in eps])),
                         timeouts=int(sum(e["frames"] >= 500 for e in eps)),
                         approach=float(f["approached"] / max(f["far"], 1)),
                         attack_adj=float(f["attack_when_adj"] / max(f["adj"], 1)),
                         fwd_blind=float(f["forward_when_blind"] / max(f["blind"], 1))))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    fn = os.path.join(HERE, "results", "eval.json")
    if os.path.exists(fn):                           # merge: same seeds, so earlier rows stay comparable
        new = {(r["red"], r["opp"]) for r in rows}
        rows = [r for r in json.load(open(fn)) if (r["red"], r["opp"]) not in new] + rows
    json.dump(rows, open(fn, "w"), indent=1)
    order = list(dict.fromkeys(r["red"] for r in rows))
    print(f"done in {(time.time() - t0) / 60:.1f} min")
    print(f"{'red':<22}{'opponent':<10}{'S_B':>7}{'95% CI':>16}{'win':>6}{'death':>7}{'len':>5}{'500s':>6}"
          f"{'approach':>9}{'att|adj':>8}{'blind+x':>8}")
    for r in sorted(rows, key=lambda r: (r["opp"], order.index(r["red"]))):
        print(f"{r['red']:<22}{r['opp']:<10}{r['term']:7.3f}  [{r['ci'][0]:.3f},{r['ci'][1]:.3f}]{100*r['win']:6.0f}"
              f"{r['death']:7.1f}{r['len_median']:5.0f}{r['timeouts']:6d}{r['approach']:9.2f}{r['attack_adj']:8.2f}"
              f"{r['fwd_blind']:8.2f}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
