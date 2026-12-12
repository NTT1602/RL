"""Evaluate one simulated run on validation seeds 64M (never EVAL_SEED) -> <run>/eval.json.
Selection may only use the heuristic rows; base is reporting only."""
import os, sys, json
sys.path.insert(0, "/t/work")
import numpy as np, bz_league as L
H = "/t/kaggle_sim"
OPP = {"random": dict(kind="random"),
       **{f"aggr@{n}": dict(kind="heuristic", mode="aggressive", noise=n) for n in (0.5, 0.2, 0.1)},
       "teacher": dict(kind="heuristic", mode="aggressive", target="highest"),
       **{m: dict(kind="heuristic", mode=m) for m in L.HeuristicPolicy.STRONG_MODES},
       "base": dict(kind="torchscript", path="/t/policies/base_policy_hard.pt")}
def row(e):
    return dict(term=float(L.episode_terms(e).mean()), win=float(np.mean([x["winner"] == "red" for x in e])),
                death=float(np.mean([x["red_deaths"] / x["n_red"] for x in e])),
                length=float(np.mean([x["frames"] for x in e])))
def main(run):
    d = f"{H}/{run}/outputs"; seeds = L.validation_seeds(20, base=64_000_000)
    hard = {f"hard|{o}": (dict(kind="torchscript", path=f"{d}/matdec_hard.pt"), s) for o, s in OPP.items()}
    # argmax (temperature 0) for the H7 panel + base (step 0 of v16_lessons: argmax is better on 10/11 pairs)
    hard.update({f"hard0|{o}": (dict(kind="torchscript", path=f"{d}/matdec_hard.pt", temperature=0.0), s)
                 for o, s in OPP.items() if o not in ("random", "aggr@0.5", "aggr@0.2")})
    out = {k: row(e) for k, e in L.run_matchups(hard, "hard", seeds, n_workers=10, verbose=False).items()}
    if run.rsplit("_o", 1)[0] == "final":                      # only plain 'final' runs train the easy map
        easy = dict(kind="torchscript", path=f"{d}/matdec_easy.pt")
        out.update({k: row(e) for k, e in L.run_matchups({"easy|random": (easy, OPP["random"]), "easy|base": (easy, OPP["base"])},
                                                         "easy", seeds, n_workers=10, verbose=False).items()})
        out.update({k: row(e) for k, e in L.run_matchups({"easy2hard|base": (easy, OPP["base"])},
                                                         "hard", seeds, n_workers=10, verbose=False).items()})
    json.dump(out, open(f"{H}/{run}/eval.json", "w"), indent=1)
    print(run, {k: round(v["term"], 3) for k, v in out.items()})
if __name__ == "__main__":
    main(sys.argv[1])
