"""Does MAT-Dec (round 4) beat the heuristics, and does it beat them better than a heuristic does?

Red: the final checkpoint (180 min) of every round-4 run, the 60-min checkpoint of the four baseline
seeds (the real notebook budget), and two heuristics playing red as a reference (same engine side).
Blue: the aggressive heuristic with 10% / 5% / 0% random agents (0% = never seen in training),
the aggressive teacher (highest-HP target), and four modes no run trained against: zone, hold,
greenhold, pincer. The staff base is not used here (its numbers are already in round4/RESULTS.md).
Seeds 62_000_000 + k (validation_seeds, never EVAL_SEED).

    python check.py [episodes]  -> results/check.json + printed tables
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.environ.get("BZ_LEAGUE_DIR", "/t/work"))
import bz_league as L  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.environ.get("RUNS", "/t/matdec_tricks/round4/runs")
SEED0 = 62_000_000


def ckpt(run, minutes=None):
    h = json.load(open(os.path.join(RUNS, run, "history.json")))
    cks = h["ckpts"]
    ck = cks[-1] if minutes is None else min(cks, key=lambda c: abs(c["minutes"] - minutes))
    return ck, dict(kind="torchscript", path=os.path.join(RUNS, run, ck["path"]))


def reds():
    out, info = {}, {}
    for run in sorted(d for d in os.listdir(RUNS) if os.path.isfile(os.path.join(RUNS, d, "history.json"))):
        ck, spec = ckpt(run)
        out[f"{run}@final"], info[f"{run}@final"] = spec, ck
    for s in (1, 2, 3, 4):
        ck, spec = ckpt(f"baseline_s{s}", 60.0)
        out[f"baseline_s{s}@60"], info[f"baseline_s{s}@60"] = spec, ck
    out["HEUR aggressive (lowest)"] = dict(kind="heuristic", mode="aggressive")
    out["HEUR aggressive (highest)"] = dict(kind="heuristic", mode="aggressive", target="highest")
    return out, info


BLUES = {
    "aggr@0.1": dict(kind="heuristic", mode="aggressive", noise=0.1),
    "aggr@0.05": dict(kind="heuristic", mode="aggressive", noise=0.05),
    "aggr@0.0": dict(kind="heuristic", mode="aggressive"),
    "teacher@0.0": dict(kind="heuristic", mode="aggressive", target="highest"),
    "zone@0.0": dict(kind="heuristic", mode="zone", target="highest"),
    "hold@0.0": dict(kind="heuristic", mode="hold", target="highest"),
    "greenhold": dict(kind="heuristic", mode="greenhold", target="highest", hold_green=True),
    "pincer": dict(kind="heuristic", mode="pincer", target="highest", flank=2.0),
}


def row(eps):
    t = L.episode_terms(eps)
    lo, hi = L.bootstrap_ci([t])
    return dict(term=float(t.mean()), ci=(lo, hi),
                win=float(np.mean([e["winner"] == "red" for e in eps])),
                draw=float(np.mean([e["winner"] == "draw" for e in eps])),
                kill=float(100 * np.mean([e["red_kills"] / e["n_blue"] for e in eps])),
                death=float(100 * np.mean([e["red_deaths"] / e["n_red"] for e in eps])),
                len_median=float(np.median([e["frames"] for e in eps])),
                timeouts=int(sum(e["frames"] >= 500 for e in eps)), n=len(eps))


def main():
    episodes = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    R, info = reds()
    jobs = {f"{r} | {b}": (rs, bs) for r, rs in R.items() for b, bs in BLUES.items()}
    seeds = L.validation_seeds(episodes, base=SEED0)
    print(f"{len(jobs)} matchups x {episodes} episodes, workers {os.cpu_count()}", flush=True)
    t0 = time.monotonic()
    found = L.run_matchups(jobs, "hard", seeds, n_workers=int(os.environ.get("WORKERS", os.cpu_count() or 4)),
                           chunk=5, verbose=True)
    res = {k: row(v) for k, v in found.items()}
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(dict(episodes=episodes, seed0=SEED0, ckpts=info, blues=BLUES, reds=list(R), results=res,
                   seconds=round(time.monotonic() - t0)),
              open(os.path.join(HERE, "results", "check.json"), "w"), indent=1)
    for metric in ("win", "term"):
        print(f"\n{metric}")
        print(f"{'red':<28}" + "".join(f"{b:>12}" for b in BLUES))
        for r in R:
            print(f"{r:<28}" + "".join(f"{res[f'{r} | {b}'][metric]:>12.2f}" for b in BLUES))
    print(f"\nALL DONE {round(time.monotonic() - t0)} s", flush=True)


if __name__ == "__main__":
    main()
