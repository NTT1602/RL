"""Evaluate a QMIX v2 run on BOTH:
1. Full 64M H7 (20 eps/opp) + Random + base_policy (reporting-only), AND
2. Head-to-Head sparring (10 eps/side on 64M) vs friend policies (mappo_hard, vdn_hard, friend_hard).
"""
import argparse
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
FRIENDS = {
    "mappo_hard": "/t/friend_policies/mappo/mappo_hard.pt",
    "vdn_hard": "/t/friend_policies/vdn/vdn_hard.pt",
    "friend_hard": "/t/friend_policies/friend_hard.pt",
}


def row(e):
    return dict(
        term=round(float(L.episode_terms(e).mean()), 4),
        win=round(float(np.mean([x["winner"] == "red" for x in e])), 4),
        draw=round(float(np.mean([x["winner"] == "draw" for x in e])), 4),
        kill=round(float(np.mean([x["red_kills"] / x["n_blue"] for x in e])), 4),
        death=round(float(np.mean([x["red_deaths"] / x["n_red"] for x in e])), 4),
        length=round(float(np.mean([x["frames"] for x in e])), 1),
    )


def eval_v2(run_dir: Path, n_eps: int = 20, h2h_eps: int = 10, n_workers: int = 4):
    t0 = time.monotonic()
    seeds = L.validation_seeds(n_eps, base=64_000_000)
    ckpts = [c for c in ("best_online", "best_target", "best_target_soft") if (run_dir / f"{c}.pt").is_file()]

    # 1. H7 + Random + base(RO) (for best_target_soft use default stoch temperature embedded in TorchScript!)
    matchups = {}
    for ck in ckpts:
        pol = dict(kind="torchscript", path=str(run_dir / f"{ck}.pt")) if ck.endswith("_soft") else dict(kind="torchscript", path=str(run_dir / f"{ck}.pt"), temperature=0.0)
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

    # 2. H2H vs friend policies (both Red & Blue sides)
    h2h_seeds = L.validation_seeds(h2h_eps, base=64_000_000)
    h2h_m = {}
    for ck in ckpts:
        pol = dict(kind="torchscript", path=str(run_dir / f"{ck}.pt"))
        for fn, fp in FRIENDS.items():
            if Path(fp).is_file():
                fspec = dict(kind="torchscript", path=fp)
                h2h_m[f"{ck}|as_red_vs_{fn}"] = (pol, fspec)
                h2h_m[f"{ck}|as_blue_vs_{fn}"] = (fspec, pol)
    h2h_res = L.run_matchups(h2h_m, "hard", h2h_seeds, n_workers=n_workers, verbose=False)
    h2h_out = {k: row(e) for k, e in h2h_res.items()}

    h2h_summary = {}
    for ck in ckpts:
        h2h_summary[ck] = {}
        for fn in FRIENDS:
            r_k = f"{ck}|as_red_vs_{fn}"
            b_k = f"{ck}|as_blue_vs_{fn}"
            if r_k in h2h_out and b_k in h2h_out:
                w_red = h2h_out[r_k]["win"]
                w_blue = 1.0 - h2h_out[b_k]["win"] - h2h_out[b_k]["draw"]
                h2h_summary[ck][fn] = dict(
                    overall_win=round(0.5 * (w_red + w_blue), 4),
                    as_red_win=w_red,
                    as_blue_win=round(w_blue, 4),
                    len=round(0.5 * (h2h_out[r_k]["length"] + h2h_out[b_k]["length"]), 1),
                )

    payload = dict(
        n_eps=n_eps, h2h_eps=h2h_eps, elapsed_sec=round(time.monotonic() - t0, 1),
        summary=summary, h2h_summary=h2h_summary, rows=out, h2h_rows=h2h_out,
    )
    with open(run_dir / "eval.json", "w") as f:
        json.dump(payload, f, indent=2)

    print(f"[EVAL-V2 {run_dir.name}] ({payload['elapsed_sec']}s)", flush=True)
    for ck in ckpts:
        s = summary[ck]
        h = h2h_summary[ck]
        h_str = " | ".join(f"{fn}={h[fn]['overall_win']*100:.0f}%({h[fn]['len']:.0f}b)" for fn in h)
        print(
            f"  {ck:11s}: H7={s['H7']:.4f} (hedg={s['hedg']:.3f}/{s['hedg_len']:.0f}b) "
            f"base(RO)={s['base_win_RO']*100:.0f}% d={s['base_death_RO']*100:.1f}%/{s['base_len_RO']:.0f}b || H2H: {h_str}",
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=str)
    ap.add_argument("--n-eps", type=int, default=20)
    ap.add_argument("--h2h-eps", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    eval_v2(Path(args.run_dir), n_eps=args.n_eps, h2h_eps=args.h2h_eps, n_workers=args.workers)
