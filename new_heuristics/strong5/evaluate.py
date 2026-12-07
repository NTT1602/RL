"""Five strong heuristics: (A) round robin among 7 heuristics, every ordered pair (red i vs blue j);
(B) the current MAT-Dec checkpoints (round 4: every final checkpoint + the 60-min checkpoint of the 4
baseline seeds) as red against each heuristic as blue. Base is not used. Seeds 64_000_000 + k
(tuning used 63_000_000 + k against the aggressive teacher only).

    python evaluate.py [episodes] -> results/eval.json + printed tables
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.environ.get("BZ_LEAGUE_DIR", "/t/work"))
import bz_league as L  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = "/t/matdec_tricks/round4/runs"
SEED0 = 64_000_000
H = {"teacher": dict(kind="heuristic", mode="aggressive", target="highest"),
     "zone": dict(kind="heuristic", mode="zone", target="highest"),
     **{m: dict(kind="heuristic", mode=m) for m in L.HeuristicPolicy.STRONG_MODES}}


def ckpt(run, minutes=None):
    cks = json.load(open(os.path.join(RUNS, run, "history.json")))["ckpts"]
    ck = cks[-1] if minutes is None else min(cks, key=lambda c: abs(c["minutes"] - minutes))
    return dict(kind="torchscript", path=os.path.join(RUNS, run, ck["path"])), ck["minutes"]


def rl_reds():
    out = {}
    for run in sorted(d for d in os.listdir(RUNS) if os.path.isfile(os.path.join(RUNS, d, "history.json"))):
        out[f"{run}@final"] = ckpt(run)
    for s in (1, 2, 3, 4):
        out[f"baseline_s{s}@60"] = ckpt(f"baseline_s{s}", 60.0)
    return out


def row(eps):
    t = L.episode_terms(eps)
    return dict(term=float(t.mean()), ci=L.bootstrap_ci([t]),
                win=float(np.mean([e["winner"] == "red" for e in eps])),
                draw=float(np.mean([e["winner"] == "draw" for e in eps])),
                death=float(100 * np.mean([e["red_deaths"] / e["n_red"] for e in eps])),
                kill=float(100 * np.mean([e["red_kills"] / e["n_blue"] for e in eps])),
                len_median=float(np.median([e["frames"] for e in eps])),
                timeouts=int(sum(e["frames"] >= 500 for e in eps)), n=len(eps))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    seeds = L.validation_seeds(n, base=SEED0)
    R = rl_reds()
    jobs = {f"RR {a} | {b}": (H[a], H[b]) for a in H for b in H}
    jobs.update({f"RL {r} | {b}": (spec, H[b]) for r, (spec, _) in R.items() for b in H})
    print(f"{len(jobs)} matchups x {n} episodes", flush=True)
    t0 = time.monotonic()
    found = L.run_matchups(jobs, "hard", seeds, n_workers=int(os.environ.get("WORKERS", "16")), chunk=5, verbose=False)
    res = {k: row(v) for k, v in found.items()}
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(dict(episodes=n, seed0=SEED0, heuristics=H, rl_minutes={k: m for k, (_, m) in R.items()},
                   results=res, seconds=round(time.monotonic() - t0)),
              open(os.path.join(HERE, "results", "eval.json"), "w"), indent=1)
    print("\n(A) round robin: red win rate, rows = red, columns = blue")
    print(f"{'':<12}" + "".join(f"{b:>12}" for b in H))
    for a in H:
        print(f"{a:<12}" + "".join(f"{res[f'RR {a} | {b}']['win']:>12.2f}" for b in H))
    print("\n(B) MAT-Dec as red: win rate vs each heuristic as blue")
    print(f"{'':<24}" + "".join(f"{b:>12}" for b in H))
    for r in R:
        print(f"{r:<24}" + "".join(f"{res[f'RL {r} | {b}']['win']:>12.2f}" for b in H))
    print(f"\nALL DONE {round(time.monotonic() - t0)} s", flush=True)


if __name__ == "__main__":
    main()
