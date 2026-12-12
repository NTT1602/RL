"""Evaluate every simulated run on validation seeds 64M (never EVAL_SEED). base = reporting only."""
import os, sys, json
sys.path.insert(0, "/t/work")
import numpy as np, bz_league as L
H = "/t/kaggle_sim"
OPP = {"random": dict(kind="random"),
       **{f"aggr@{n}": dict(kind="heuristic", mode="aggressive", noise=n) for n in (0.5, 0.2, 0.1)},
       "teacher": dict(kind="heuristic", mode="aggressive", target="highest"),
       **{m: dict(kind="heuristic", mode=m) for m in L.HeuristicPolicy.STRONG_MODES},
       "base": dict(kind="torchscript", path="/t/policies/base_policy_hard.pt")}
def main():
    runs = sorted(d for d in os.listdir(H) if os.path.exists(f"{H}/{d}/outputs/matdec_hard.pt") and
                  (os.path.exists(f"{H}/{d}/DONE") or "SIM DONE" in open(f"{H}/{d}.log").read()))
    jobs = {}
    for r in runs:
        for o, s in OPP.items():
            jobs[f"{r}|hard|{o}"] = (dict(kind="torchscript", path=f"{H}/{r}/outputs/matdec_hard.pt"), s)
    res = L.run_matchups(jobs, "hard", L.validation_seeds(20, base=64_000_000), n_workers=12, verbose=False)
    out = {k: dict(term=float(L.episode_terms(e).mean()), win=float(np.mean([x["winner"] == "red" for x in e])),
                   death=float(np.mean([x["red_deaths"] / x["n_red"] for x in e]))) for k, e in res.items()}
    # easy policies of the full runs: easy map vs random/base, and easy policy on hard (easy_to_hard)
    ej = {}
    for r in runs:
        if r.startswith("final") or r.startswith("v2_"):
            p = dict(kind="torchscript", path=f"{H}/{r}/outputs/matdec_easy.pt")
            ej[f"{r}|easy|random"] = (p, OPP["random"]); ej[f"{r}|easy|base"] = (p, OPP["base"])
            ej[f"{r}|easy2hard|base"] = (p, OPP["base"])
    for setting in ("easy", "hard"):
        sub = {k: v for k, v in ej.items() if (k.split("|")[1] == "easy") == (setting == "easy")}
        if sub:
            rr = L.run_matchups(sub, setting, L.validation_seeds(20, base=64_000_000), n_workers=12, verbose=False)
            out.update({k: dict(term=float(L.episode_terms(e).mean()), win=float(np.mean([x["winner"] == "red" for x in e])),
                                death=float(np.mean([x["red_deaths"] / x["n_red"] for x in e]))) for k, e in rr.items()})
    json.dump(out, open(f"{H}/eval_sim.json", "w"), indent=1)
    print("ALL DONE", len(out))
if __name__ == "__main__":
    main()
