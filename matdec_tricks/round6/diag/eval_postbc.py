"""Diagnose round 6: is the 10-min weakness caused by imitation itself or by the first PPO iterations?
Evaluates the checkpoint saved right after imitation (ckpt_08.x, the first one) against teacher-side opponents."""
import os, sys, json, re
sys.path.insert(0, "/t/work")
import numpy as np
import bz_league as L
R = "/t/matdec_tricks/round6/runs"
OPP = {"teacher": dict(kind="heuristic", mode="aggressive", target="highest"),
       "lanchester": dict(kind="heuristic", mode="lanchester"),
       "commander": dict(kind="heuristic", mode="commander"),
       "lanch_self": dict(kind="heuristic", mode="lanchester")}
OPP.pop("lanch_self")

def main():
    jobs = {}
    for r in sorted(os.listdir(R)):
        d = os.path.join(R, r)
        if not os.path.isdir(d): continue
        cks = sorted((float(m.group(1)), f) for f in os.listdir(d) if (m := re.fullmatch(r"ckpt_(\d+\.\d)\.pt", f)))
        for mn, f in cks[:3]:
            for o, s in OPP.items():
                jobs[f"{r}|{f}|{o}"] = (dict(kind="torchscript", path=os.path.join(d, f)), s)
    # reference: the teacher heuristic itself playing red
    for o, s in OPP.items():
        jobs[f"TEACHER_lanchester|-|{o}"] = (dict(kind="heuristic", mode="lanchester"), s)
    res = L.run_matchups(jobs, "hard", L.validation_seeds(20, base=64_000_000), n_workers=16, verbose=False)
    out = {k: float(L.episode_terms(v).mean()) for k, v in res.items()}
    for k in sorted(out): print(f"{k:45s} {out[k]:.3f}")
    json.dump(out, open("/t/matdec_tricks/round6/diag/eval_postbc.json", "w"), indent=1)


if __name__ == "__main__":
    main()
