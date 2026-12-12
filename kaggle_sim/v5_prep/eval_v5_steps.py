"""eval_v5_steps.py - Offline Step S checkpoint selection + Kaggle-750-iter & temperature comparison.

Rules strictly enforced:
  - Selection uses ONLY seed 66M and TRAINING-SIDE opponents: commander, crescent, lanchester, bastion.
  - NEVER uses held-out hedgehog/zoneeco, NEVER uses staff base policy, NEVER uses EVAL_SEED.
  - Reporting uses seed 64M (20 eps) on full H7 + Random + base (reporting only).

Usage (inside bzgpu container):
    python -u eval_v5_steps.py <run_name_1> [<run_name_2> ...]
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

for _p in ("/t/work", "/t/v5_prep"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import battle_zones as bz  # noqa: E402
import bz_league as L  # noqa: E402
from bastion import BastionPolicy  # noqa: E402

H = "/t/kaggle_sim"
H7 = ("aggr@0.1", "teacher", "commander", "crescent", "lanchester", "hedgehog", "zoneeco")
OPP_REPORT = {
    "random": dict(kind="random"),
    "aggr@0.1": dict(kind="heuristic", mode="aggressive", noise=0.1),
    "teacher": dict(kind="heuristic", mode="aggressive", target="highest"),
    **{m: dict(kind="heuristic", mode=m) for m in L.HeuristicPolicy.STRONG_MODES},
    "base": dict(kind="torchscript", path="/t/policies/base_policy_hard.pt"),
}
SEL_SNAPS = (660, 690, 720, 750, 780, 810, 840)


def eval_vs_bastion_local(pt_path: str, seeds, temperature: float = 1.0) -> dict:
    env = bz.parallel_env("hard", max_cycles=500)
    red = L.build_policy(dict(kind="torchscript", path=pt_path, temperature=temperature))
    blue = BastionPolicy(seed=66_000_999, noise=0.0)
    eps = []
    for s in seeds:
        red.reseed(s)
        blue.reseed(s + 1_000_003)
        eps.append(L.play_episode(env, red, blue, s))
    env.close()
    m = L.summarize(eps)
    return dict(term=float(m["sb_term"]), win=float(m["win"]), length=float(m["mean_len"]))


def row(eps) -> dict:
    return dict(
        term=float(L.episode_terms(eps).mean()),
        win=float(np.mean([x["winner"] == "red" for x in eps])),
        death=float(np.mean([x["red_deaths"] / x["n_red"] for x in eps])),
        length=float(np.mean([x["frames"] for x in eps])),
    )


def eval_one_run(run: str, n_sel: int = 10, n_rep: int = 20, workers: int = 8) -> dict:
    t0 = time.monotonic()
    snaps_dir = os.path.join(H, run, "snaps")
    avail = [it for it in SEL_SNAPS if os.path.isfile(os.path.join(snaps_dir, f"hard_{it}.pt"))]
    if not avail:
        raise FileNotFoundError(f"no snaps in {snaps_dir}")

    seeds_sel = L.validation_seeds(n_sel, base=66_000_000)
    sel_jobs = {}
    for it in avail:
        p = os.path.join(snaps_dir, f"hard_{it}.pt")
        for o in ("commander", "crescent", "lanchester"):
            sel_jobs[f"{it}|{o}"] = (dict(kind="torchscript", path=p, temperature=1.0), OPP_REPORT[o])
    sel_raw = L.run_matchups(sel_jobs, "hard", seeds_sel, n_workers=workers, verbose=False)

    snap_scores = {}
    for it in avail:
        p = os.path.join(snaps_dir, f"hard_{it}.pt")
        b_res = eval_vs_bastion_local(p, seeds_sel, temperature=1.0)
        terms = [float(L.episode_terms(sel_raw[f"{it}|{o}"]).mean()) for o in ("commander", "crescent", "lanchester")]
        mean4 = float(np.mean(terms + [b_res["term"]]))
        len_pen = 0.15 * max(0.0, (b_res["length"] - 150.0) / 350.0)
        snap_scores[it] = dict(
            score=round(mean4 - len_pen, 4), mean4=round(mean4, 4),
            bastion_term=round(b_res["term"], 3), bastion_len=round(b_res["length"], 1),
        )

    best_it = max(avail, key=lambda it: snap_scores[it]["score"])
    # Also check best among <= 750 (exact Kaggle 743-iter budget!)
    kag_avail = [it for it in avail if it <= 750]
    best_kag_it = max(kag_avail, key=lambda it: snap_scores[it]["score"]) if kag_avail else best_it

    # Report on 64M: (a) final@T=1, (b) best_S@T=1, (c) best_S@T=0.7, (d) best_S@argmax, (e) best_kag750@T=1
    seeds_rep = L.validation_seeds(n_rep, base=64_000_000)
    picks = {
        "final_T1": (os.path.join(snaps_dir, f"hard_{avail[-1]}.pt"), 1.0),
        "stepS_T1": (os.path.join(snaps_dir, f"hard_{best_it}.pt"), 1.0),
        "stepS_T07": (os.path.join(snaps_dir, f"hard_{best_it}.pt"), 0.7),
        "stepS_argmax": (os.path.join(snaps_dir, f"hard_{best_it}.pt"), 0.0),
        "kag750_T1": (os.path.join(snaps_dir, f"hard_{best_kag_it}.pt"), 1.0),
    }
    rep_jobs = {
        f"{tag}|{o}": (dict(kind="torchscript", path=path, temperature=temp), spec)
        for tag, (path, temp) in picks.items()
        for o, spec in OPP_REPORT.items()
    }
    rep_raw = L.run_matchups(rep_jobs, "hard", seeds_rep, n_workers=workers, verbose=False)
    rep = {k: row(v) for k, v in rep_raw.items()}

    summary = {}
    for tag in picks:
        h7 = float(np.mean([rep[f"{tag}|{o}"]["term"] for o in H7]))
        hh = rep[f"{tag}|hedgehog"]
        rnd = rep[f"{tag}|random"]
        bs = rep[f"{tag}|base"]
        summary[tag] = dict(
            H7=round(h7, 4),
            hh_win=round(hh["win"], 2), hh_len=round(hh["length"], 1),
            rnd_len=round(rnd["length"], 1),
            base_win=round(bs["win"], 2), base_len=round(bs["length"], 1), base_term=round(bs["term"], 3),
        )
    out = dict(
        run=run, best_it=best_it, best_kag_it=best_kag_it,
        snap_scores=snap_scores, summary=summary, report=rep,
        wall_sec=round(time.monotonic() - t0, 1),
    )
    out_path = os.path.join(H, run, "eval_steps_v5.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"\n[{run}] best_S=it{best_it}, best_kag750=it{best_kag_it} ({out['wall_sec']}s)", flush=True)
    for tag, s in summary.items():
        print(f"  {tag:<13} H7={s['H7']:.3f} | hh win={s['hh_win']:.2f} len={s['hh_len']:5.1f} "
              f"| rnd len={s['rnd_len']:5.1f} | base(rep) win={s['base_win']:.2f} len={s['base_len']:5.1f} ({s['base_term']:.3f})",
              flush=True)
    return out


def main() -> None:
    runs = sys.argv[1:]
    for r in runs:
        eval_one_run(r)


if __name__ == "__main__":
    main()
