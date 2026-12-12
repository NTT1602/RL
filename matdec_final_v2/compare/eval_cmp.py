"""Hard policies of v1 / v2 on validation seeds 64M (never EVAL_SEED). base = reporting only."""
import sys, json, os
sys.path.insert(0, "/t/work")
import numpy as np, bz_league as L
OPP = {"random": dict(kind="random"),
       **{f"aggr@{n}": dict(kind="heuristic", mode="aggressive", noise=n) for n in (0.5, 0.2, 0.1)},
       "teacher": dict(kind="heuristic", mode="aggressive", target="highest"),
       **{m: dict(kind="heuristic", mode=m) for m in L.HeuristicPolicy.STRONG_MODES},
       "base": dict(kind="torchscript", path="/t/policies/base_policy_hard.pt")}
def main():
    R = "/t/nb_final_v2/compare"
    jobs = {f"{v}|{o}": (dict(kind="torchscript", path=f"{R}/{v}/outputs/matdec_hard.pt"), s)
            for v in ("v1", "v2") for o, s in OPP.items()}
    res = L.run_matchups(jobs, "hard", L.validation_seeds(20, base=64_000_000), n_workers=16, verbose=False)
    out = {k: dict(term=float(L.episode_terms(e).mean()), win=float(np.mean([x["winner"] == "red" for x in e])))
           for k, e in res.items()}
    json.dump(out, open(f"{R}/eval_cmp.json", "w"), indent=1)
    for o in OPP: print(f"{o:12s} v1 {out['v1|'+o]['term']:.3f}  v2 {out['v2|'+o]['term']:.3f}")
if __name__ == "__main__":
    main()
