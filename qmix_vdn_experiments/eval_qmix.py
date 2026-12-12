"""Evaluate a trained QMIX run on validation seeds 64M (20 eps/opp, never EVAL_SEED).

Evaluates best_online.pt, best_target.pt, and last_target.pt on the exact same
H7 + Random + base_policy (reporting-only) benchmark used in kaggle_sim/eval_run.py.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/t/work")
import numpy as np
import bz_league as L

H7_KEYS = ("aggr@0.1", "teacher", "commander", "crescent", "lanchester", "hedgehog", "zoneeco")

OPP = {
    "random": dict(kind="random"),
    "aggr@0.1": dict(kind="heuristic", mode="aggressive", noise=0.1),
    "teacher": dict(kind="heuristic", mode="aggressive", target="highest"),
    **{m: dict(kind="heuristic", mode=m) for m in L.HeuristicPolicy.STRONG_MODES},
    "base": dict(kind="torchscript", path="/t/policies/base_policy_hard.pt"),
}


def row(e):
    return dict(
        term=round(float(L.episode_terms(e).mean()), 4),
        win=round(float(np.mean([x["winner"] == "red" for x in e])), 4),
        death=round(float(np.mean([x["red_deaths"] / x["n_red"] for x in e])), 4),
        length=round(float(np.mean([x["frames"] for x in e])), 1),
    )


def eval_dir(run_dir: Path, n_eps: int = 20, n_workers: int = 8, include_last: bool = False):
    t0 = time.monotonic()
    seeds = L.validation_seeds(n_eps, base=64_000_000)
    matchups = {}
    cand = ("best_online", "best_target", "last_target") if include_last else ("best_online", "best_target")
    ckpts = [c for c in cand if (run_dir / f"{c}.pt").is_file()]
    for ck in ckpts:
        pol = dict(kind="torchscript", path=str(run_dir / f"{ck}.pt"), temperature=0.0)
        for o, s in OPP.items():
            matchups[f"{ck}|{o}"] = (pol, s)

    res = L.run_matchups(matchups, "hard", seeds, n_workers=n_workers, verbose=False)
    out = {k: row(e) for k, e in res.items()}

    summary = {}
    for ck in ckpts:
        h7 = float(np.mean([out[f"{ck}|{k}"]["term"] for k in H7_KEYS]))
        summary[ck] = dict(
            H7=round(h7, 4),
            rand_len=out[f"{ck}|random"]["length"],
            rand_win=out[f"{ck}|random"]["win"],
            cmd=out[f"{ck}|commander"]["term"],
            cresc=out[f"{ck}|crescent"]["term"],
            lanch=out[f"{ck}|lanchester"]["term"],
            hedg=out[f"{ck}|hedgehog"]["term"],
            hedg_len=out[f"{ck}|hedgehog"]["length"],
            zone=out[f"{ck}|zoneeco"]["term"],
            base_win_RO=out[f"{ck}|base"]["win"],
            base_death_RO=out[f"{ck}|base"]["death"],
            base_len_RO=out[f"{ck}|base"]["length"],
        )

    payload = dict(n_eps=n_eps, elapsed_sec=round(time.monotonic() - t0, 1), summary=summary, rows=out)
    with open(run_dir / "eval.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[EVAL {run_dir.name}] ({payload['elapsed_sec']}s)", flush=True)
    for ck, s in summary.items():
        print(
            f"  {ck:11s}: H7={s['H7']:.3f} | cmd={s['cmd']:.3f} cresc={s['cresc']:.3f} "
            f"lanch={s['lanch']:.3f} hedg={s['hedg']:.3f}({s['hedg_len']:.0f}b) zone={s['zone']:.3f} | "
            f"rand={s['rand_win']*100:.0f}%/{s['rand_len']:.0f}b | "
            f"base(RO)={s['base_win_RO']*100:.0f}% d={s['base_death_RO']*100:.1f}%/{s['base_len_RO']:.0f}b",
            flush=True,
        )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=str)
    ap.add_argument("--n-eps", type=int, default=20)
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    eval_dir(Path(args.run_dir), n_eps=args.n_eps, n_workers=args.workers)
