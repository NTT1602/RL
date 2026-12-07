import sys, time; sys.path.insert(0, '/t/work')
import numpy as np, bz_league as L
def main():
    L.self_test(n_envs=2, steps=10)
    lg = L.make_strong_league(seed=0); print(sorted(lg.members))
    # speed + quick games vs aggressive teacher, both sides
    seeds = L.validation_seeds(4, base=63_000_000)
    for m in L.HeuristicPolicy.STRONG_MODES:
        jobs = {f"{m} red": (dict(kind="heuristic", mode=m), dict(kind="heuristic", mode="aggressive", target="highest")),
                f"{m} blue": (dict(kind="heuristic", mode="aggressive", target="highest"), dict(kind="heuristic", mode=m))}
        t = time.time(); L.run_matchups(jobs, "hard", seeds, n_workers=8, chunk=1); print(m, round(time.time() - t), "s")

if __name__ == '__main__':
    main()
