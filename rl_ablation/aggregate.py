"""Summarise the ablation ladders: held-out ladder scores (mean +- sd over seeds), convergence
diagnostics from the training logs, and learning-curve points for plotting.

    python aggregate.py <runs_dir>   -> <runs_dir>/summary.json + printed tables
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablate import PG_LADDER, Q_LADDER  # noqa: E402

OPPS = ["random", "aggr@0.5", "aggr@0.2", "aggr@0.1", "base"]
LADDER_SCORE = ["random", "aggr@0.5", "aggr@0.2", "aggr@0.1"]


def slope_second_half(xs, ys):
    """Least-squares slope (per minute) over the second half of a curve: ~0 = flat (plateau or stuck)."""
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None and x >= xs[-1] / 2]
    if len(pts) < 3:
        return None
    x, y = np.array(pts).T
    return float(np.polyfit(x, y, 1)[0])


def main(runs):
    rows = {}
    for d in sorted(glob.glob(os.path.join(runs, "*_s*"))):
        if not os.path.isdir(d) or not os.path.exists(os.path.join(d, "history.json")):
            continue
        h = json.load(open(os.path.join(d, "history.json")))
        fam, rung, seed = h["family"], h["rung"], h["seed"]
        rl = [x for x in h["history"] if x.get("phase") == "rl"]
        mins = [x["minutes"] for x in rl]
        curve = [x.get("term40") for x in rl]
        key = (fam, rung)
        r = rows.setdefault(key, dict(family=fam, rung=rung, name=h["flags"]["name"], seeds=[], env_steps=[],
                                      episodes=[], ladder={o: [] for o in OPPS}, ladder_score=[], diag=[], curves=[]))
        r["seeds"].append(seed)
        r["env_steps"].append(h["env_steps"])
        r["episodes"].append(rl[-1]["episodes"] if rl else 0)
        diag = dict(train_term_slope=slope_second_half(mins, curve))
        for k in ("entropy", "kl", "loss", "q_mean", "v_loss"):
            vals = [x.get(k) for x in rl if x.get(k) is not None and x.get(k) == x.get(k)]
            if len(vals) >= 6:
                q = len(vals) // 3
                diag[k] = [round(float(np.mean(vals[:q])), 4), round(float(np.mean(vals[-q:])), 4)]
        r["diag"].append(diag)
        r["curves"].append([(round(m, 2), c) for m, c in zip(mins, curve) if c is not None])
        ev = os.path.join(d, "eval.json")
        if os.path.exists(ev):
            lad = json.load(open(ev))["ladder"]
            for o in OPPS:
                r["ladder"][o].append(lad[o]["term"])
            r["ladder_score"].append(float(np.mean([lad[o]["term"] for o in LADDER_SCORE])))
    out = []
    for (fam, rung), r in sorted(rows.items()):
        s = dict(family=fam, rung=rung, name=r["name"], n_seeds=len(r["seeds"]),
                 env_steps=float(np.mean(r["env_steps"])), episodes=float(np.mean(r["episodes"])),
                 ladder={o: (float(np.mean(v)), float(np.std(v))) if v else None for o, v in r["ladder"].items()},
                 ladder_score=(float(np.mean(r["ladder_score"])), float(np.std(r["ladder_score"])))
                 if r["ladder_score"] else None,
                 diag=r["diag"], curves=r["curves"])
        out.append(s)
    json.dump(out, open(os.path.join(runs, "summary.json"), "w"), indent=1)
    for fam, ladder in (("pg", PG_LADDER), ("q", Q_LADDER)):
        print(f"\n== {fam} ladder (held-out S_B term, mean +- sd over seeds)")
        print(f"{'rung':<34}{'seeds':>6}{'env st':>8}" + "".join(f"{o:>14}" for o in OPPS) + f"{'ladder':>14}")
        for s in [x for x in out if x["family"] == fam]:
            cells = "".join(f"{s['ladder'][o][0]:8.3f}+-{s['ladder'][o][1]:.2f}" if s["ladder"][o] else f"{'-':>14}"
                            for o in OPPS)
            ls = f"{s['ladder_score'][0]:8.3f}+-{s['ladder_score'][1]:.2f}" if s["ladder_score"] else f"{'-':>14}"
            print(f"{str(s['rung']) + ' ' + s['name']:<34}{s['n_seeds']:>6}{s['env_steps']:>8.0f}{cells}{ls}")
        print("   convergence (second-half slope of the training score per minute; first->last third of logs):")
        for s in [x for x in out if x["family"] == fam]:
            sl = [d["train_term_slope"] for d in s["diag"] if d.get("train_term_slope") is not None]
            extra = {k: [d[k] for d in s["diag"] if k in d] for k in ("entropy", "kl", "loss", "q_mean")}
            extra = {k: v for k, v in extra.items() if v}
            print(f"   {s['rung']} slope {np.mean(sl) if sl else float('nan'):+.4f}/min  {extra}")


if __name__ == "__main__":
    main(sys.argv[1])
