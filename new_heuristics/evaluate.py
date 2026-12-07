"""New heuristics (greenhold, pincer) against the current teacher (aggressive, highest-HP target).

Every candidate plays red against three blue opponents - the staff base (evaluation only), the
aggressive teacher and 'zone' - and plays blue against the aggressive teacher (red), because the
engine favours blue. Seeds 60_000_000 + k, never EVAL_SEED. A short diagnostic also records how many
agents stand on green squares (greenhold) and how far the team spreads vertically (pincer).

    python evaluate.py [episodes]  -> results/matchups.json, results/diagnostics.json, printed tables
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.environ.get("BZ_LEAGUE_DIR", "/t/work"))
import battle_zones as bz  # noqa: E402
import bz_league as L  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("BASE_POLICY", "/t/policies/base_policy_hard.pt")
SEED0 = 60_000_000

CANDIDATES = {
    "aggressive (teacher)": dict(kind="heuristic", mode="aggressive", target="highest"),
    "greenhold": dict(kind="heuristic", mode="greenhold", target="highest", hold_green=True),
    "greenhold, no hold": dict(kind="heuristic", mode="greenhold", target="highest", hold_green=False),
    "pincer": dict(kind="heuristic", mode="pincer", target="highest", flank=2.0),
    "pincer, flank 4": dict(kind="heuristic", mode="pincer", target="highest", flank=4.0),
}
BLUES = {
    "base": dict(kind="torchscript", path=BASE),
    "aggressive": dict(kind="heuristic", mode="aggressive", target="highest"),
    "zone": dict(kind="heuristic", mode="zone", target="highest"),
}


def row(eps, as_blue=False):
    terms = L.episode_terms(eps)
    if as_blue:                                   # the S_B term is zero-sum: blue's = 1 - red's
        terms = 1.0 - terms
    lo, hi = L.bootstrap_ci([terms])
    side_win = "blue" if as_blue else "red"
    dead_key, n_key = ("blue_deaths", "n_blue") if as_blue else ("red_deaths", "n_red")
    return dict(term=float(terms.mean()), ci=(lo, hi), win=float(np.mean([e["winner"] == side_win for e in eps])),
                draw=float(np.mean([e["winner"] == "draw" for e in eps])),
                death=float(100 * np.mean([e[dead_key] / e[n_key] for e in eps])),
                len_median=float(np.median([e["frames"] for e in eps])),
                timeouts=int(sum(e["frames"] >= 500 for e in eps)), n=len(eps))


def diagnostics(n_eps=4):
    """greenhold: share of red agent-steps on green; pincer: vertical spread of the red team."""
    env = bz.parallel_env("hard", max_cycles=500)
    base = L.build_policy(dict(kind="torchscript", path=BASE))
    out = {}
    for name in [c for c in ("aggressive (teacher)", "greenhold", "pincer") if c in CANDIDATES]:
        on_green, steps, spread = 0.0, 0.0, {0: [], 10: [], 20: [], 30: []}
        for k in range(n_eps):
            red = L.build_policy(CANDIDATES[name], seed=k)
            base.reseed(k + 1)
            obs, _ = env.reset(seed=SEED0 + k)
            R, B = L.team_names(env, "red"), L.team_names(env, "blue")
            t = 0
            while env.agents:
                live = set(env.agents)
                xr, mr = L.stack_obs(obs, R, live)
                xb, mb = L.stack_obs(obs, B, live)
                on_green += float((xr[mr > 0, L.CENTER, L.CENTER, L.GREEN_ZONE] > 0).sum())
                steps += float(mr.sum())
                if t in spread:
                    ys = np.nonzero(env.state()[..., 1] > 0)[0]
                    spread[t].append(float(ys.max() - ys.min()) if len(ys) else 0.0)
                acts = {a: int(u) for a, u, m in zip(R, red.act(xr), mr) if m}
                acts.update({a: int(u) for a, u, m in zip(B, base.act(xb), mb) if m})
                obs, *_ = env.step(acts)
                t += 1
        out[name] = dict(share_on_green=on_green / max(steps, 1),
                         vertical_span={t: float(np.mean(v)) for t, v in spread.items() if v})
    return out


def main(n):
    seeds = [SEED0 + k for k in range(n)]
    jobs = {}
    for c, cs in CANDIDATES.items():
        for b, bs in BLUES.items():
            jobs[f"{c}|red vs {b}"] = (cs, bs)
        jobs[f"{c}|blue vs aggressive"] = (BLUES["aggressive"], cs)
    t0 = time.time()
    res = L.run_matchups(jobs, "hard", seeds, n_workers=int(os.environ.get("WORKERS", "12")), verbose=False)
    rows = []
    for key, eps in res.items():
        cand, match = key.split("|")
        rows.append(dict(candidate=cand, match=match, **row(eps, as_blue=match.startswith("blue"))))
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(rows, open(os.path.join(HERE, "results", "matchups.json"), "w"), indent=1)
    print(f"matchups done in {(time.time() - t0) / 60:.1f} min ({n} episodes each)")
    print(f"{'candidate':<22}{'match':<22}{'S_B':>7}{'95% CI':>16}{'win':>6}{'draw':>6}{'death':>7}{'len':>5}{'500s':>6}")
    for r in rows:
        print(f"{r['candidate']:<22}{r['match']:<22}{r['term']:7.3f}  [{r['ci'][0]:.3f},{r['ci'][1]:.3f}]"
              f"{100 * r['win']:6.0f}{100 * r['draw']:6.0f}{r['death']:7.1f}{r['len_median']:5.0f}{r['timeouts']:6d}")
    d = diagnostics()
    json.dump(d, open(os.path.join(HERE, "results", "diagnostics.json"), "w"), indent=1)
    print("diagnostics (red vs base, 4 episodes):", json.dumps(d))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 40)
