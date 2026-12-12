"""Round 5 evaluation (after the training): learning curves and checkpoint selection on the strong heuristics.

For every run of <runs_dir>: the checkpoints nearest to CURVE_MIN minutes and the final one.
  select : validation seeds 65_000_000 + k, only the TRAINING-side opponents at noise 0 (commander, crescent,
           lanchester, teacher) -> the checkpoint with the best mean S_B term is the run's "selected" one.
  report : seeds 64_000_000 + k (the same seeds as new_heuristics/strong5, so round-4 numbers compare),
           every heuristic incl. the held-out hedgehog / zoneeco, plus the staff base (reporting only).

    CURVE_MIN=30,60,90,120,150 EPISODES=20 SEL_EPISODES=12 WORKERS=16 python eval_strong.py <runs_dir>
        -> <runs_dir>/eval_strong.json
"""
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.environ.get("BZ_LEAGUE_DIR", "/t/work"))
import bz_league as L  # noqa: E402

BASE = os.environ.get("BASE_POLICY", "/t/policies/base_policy_hard.pt")
TARGETS = [float(x) for x in os.environ.get("CURVE_MIN", "30,60,90,120,150").split(",")]
REPORT = {"teacher": dict(kind="heuristic", mode="aggressive", target="highest"),
          "aggr": dict(kind="heuristic", mode="aggressive"),
          "zone": dict(kind="heuristic", mode="zone", target="highest"),
          **{m: dict(kind="heuristic", mode=m) for m in L.HeuristicPolicy.STRONG_MODES},
          "base": dict(kind="torchscript", path=BASE)}
SELECT = ("teacher", "commander", "crescent", "lanchester")     # training-side only, never base or held-out


def ckpts(run_dir):
    found = sorted((float(m.group(1)), f) for f in os.listdir(run_dir)
                   if (m := re.fullmatch(r"ckpt_(\d+\.\d)\.pt", f)))
    pick = {min(found, key=lambda c: abs(c[0] - t))[1] for t in TARGETS if found}
    pick.add(found[-1][1])
    return sorted(((mn, f) for mn, f in found if f in pick))


def row(eps):
    t = L.episode_terms(eps)
    return dict(term=float(t.mean()), win=float(np.mean([e["winner"] == "red" for e in eps])),
                death=float(100 * np.mean([e["red_deaths"] / e["n_red"] for e in eps])),
                timeouts=int(sum(e["frames"] >= 500 for e in eps)), n=len(eps))


def main(runs_dir):
    n, n_sel = int(os.environ.get("EPISODES", "20")), int(os.environ.get("SEL_EPISODES", "12"))
    workers = int(os.environ.get("WORKERS", "16"))
    runs = sorted(d for d in os.listdir(runs_dir) if os.path.isfile(os.path.join(runs_dir, d, "history.json")))
    cks = {r: ckpts(os.path.join(runs_dir, r)) for r in runs}
    spec = lambda r, f: dict(kind="torchscript", path=os.path.join(runs_dir, r, f))
    t0 = time.monotonic()
    sel_jobs = {f"{r}|{f}|{o}": (spec(r, f), REPORT[o]) for r in runs for _, f in cks[r] for o in SELECT}
    print(f"select: {len(sel_jobs)} matchups x {n_sel}", flush=True)
    sel = L.run_matchups(sel_jobs, "hard", L.validation_seeds(n_sel, base=65_000_000), n_workers=workers, verbose=False)
    rep_jobs = {f"{r}|{f}|{o}": (spec(r, f), REPORT[o]) for r in runs for _, f in cks[r] for o in REPORT}
    print(f"report: {len(rep_jobs)} matchups x {n}  ({time.monotonic() - t0:.0f}s)", flush=True)
    rep = L.run_matchups(rep_jobs, "hard", L.validation_seeds(n, base=64_000_000), n_workers=workers, verbose=False)
    out = {}
    for r in runs:
        curve = []
        for mn, f in cks[r]:
            val = float(np.mean([L.episode_terms(sel[f"{r}|{f}|{o}"]).mean() for o in SELECT]))
            curve.append(dict(minutes=mn, ckpt=f, select_term=val,
                              report={o: row(rep[f"{r}|{f}|{o}"]) for o in REPORT}))
        best = max(curve, key=lambda c: c["select_term"])
        out[r] = dict(curve=curve, selected=best["ckpt"], selected_minutes=best["minutes"])
        print(r, "selected", best["ckpt"], "| final win:",
              {o: round(curve[-1]["report"][o]["win"], 2) for o in REPORT}, flush=True)
    json.dump(dict(episodes=n, select_episodes=n_sel, select=SELECT, opponents=REPORT, runs=out,
                   seconds=round(time.monotonic() - t0)),
              open(os.path.join(runs_dir, "eval_strong.json"), "w"), indent=1)
    print(f"ALL DONE {time.monotonic() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
