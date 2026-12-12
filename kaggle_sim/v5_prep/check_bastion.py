"""check_bastion.py - Quick diagnostic verify of BastionPolicy before training Queue 13.

Checks:
  1. All actions legal across noise levels.
  2. Blue stillness rate (efrac >= 0.8) and game outcomes when facing:
     - teacher (aggressive highest)
     - commander
     - v2 (final_o0)
     - v4nb_o0 (to confirm bastion actually exposes the standoff/passive weakness!)
"""
from __future__ import annotations

import os
import sys

import numpy as np

for _p in ("/t/work", "/t/v5_prep", r"C:\Users\admin\bz_work\work", r"C:\Users\admin\bz_work\v5_prep"):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import battle_zones as bz  # noqa: E402
import bz_league as L  # noqa: E402
from bastion import BastionPolicy, self_test  # noqa: E402


def eval_vs_bastion(name: str, red_pol: L.Policy, n_eps: int = 8, seed_base: int = 67_000_000) -> None:
    env = bz.parallel_env("hard", max_cycles=500)
    R, B = L.team_names(env, "red"), L.team_names(env, "blue")
    bi = np.array([int(n.split("_")[1]) for n in B])
    nslot_r = len(R)
    blue = BastionPolicy(seed=seed_base + 7, noise=0.0)
    eps, e80_rates = [], []
    for k in range(n_eps):
        sd = seed_base + k
        red_pol.reseed(sd)
        blue.reseed(sd + 1000)
        obs, _ = env.reset(seed=sd)
        from collections import deque
        bhist = deque(maxlen=7)
        e80_cnt, steps = 0, 0
        while env.agents:
            live = set(env.agents)
            xr, mr = L.stack_obs(obs, R, live)
            xb, mb = L.stack_obs(obs, B, live)
            ar, ab = red_pol.act(xr), blue.act(xb)
            acts = {n: int(a) for n, a, m in zip(R, ar, mr) if m}
            acts.update({n: int(a) for n, a, m in zip(B, ab, mb) if m})
            obs, *_ = env.step(acts)
            if env.agents:
                g = env.env
                p = np.full((len(B), 2), np.nan)
                ids = np.asarray(g.get_agent_id(env.handles[1])) - nslot_r
                if len(ids):
                    p[ids] = g.get_pos(env.handles[1])
                bhist.append(p[bi])
                if len(bhist) == 7:
                    bp0, bp1 = bhist[0], bhist[-1]
                    bv = ~np.isnan(bp0[:, 0]) & ~np.isnan(bp1[:, 0])
                    efrac = (np.abs(bp1 - bp0).max(1)[bv] <= 1).mean() if bv.any() else 0.0
                    e80_cnt += int(efrac >= 0.8)
                    steps += 1
        eps.append(env.get_stats())
        e80_rates.append(e80_cnt / max(1, steps))
    env.close()
    m = L.summarize(eps)
    print(f"  {name:<18} vs bastion@0.0 | win {100*m['win']:5.1f}% term {m['sb_term']:.3f} "
          f"kill {m['kill_pct']:5.1f}% death {m['death_pct']:5.1f}% len {m['mean_len']:5.1f} "
          f"| blue_still>=0.8: {100*np.mean(e80_rates):4.1f}%", flush=True)


def main() -> None:
    self_test()
    tests = [
        ("teacher", L.HeuristicPolicy("aggressive", target="highest")),
        ("commander", L.HeuristicPolicy("commander")),
    ]
    for label, path in [
        ("final_o0 (v2)", "/t/kaggle_sim/final_o0/outputs/matdec_hard.pt"),
        ("cmd_sched+adv_o0", "/t/kaggle_sim/cmd_sched+adv_o0/outputs/matdec_hard.pt"),
        ("v4nb_o0", "/t/kaggle_sim/v4nb_o0/outputs/matdec_hard.pt"),
    ]:
        if os.path.isfile(path):
            tests.append((label, L.build_policy(dict(kind="torchscript", path=path))))
    print("=== BastionPolicy Diagnostic (8 eps, seed 67M) ===", flush=True)
    for name, pol in tests:
        eval_vs_bastion(name, pol)


if __name__ == "__main__":
    main()
