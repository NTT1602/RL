"""Evaluate the final checkpoint of every finished run on a difficulty ladder of opponents (blue):
Random (the kit's), aggressive heuristic with 50% / 20% / 10% random agents, and the staff base
(evaluation only, never used in training or selection). Validation seeds 31_415_000 + k.

    CONC=3 EPISODES=16 python eval_ladders.py <runs_dir>      -> <run>/eval.json, then aggregate.py
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np

sys.path.insert(0, os.environ.get("BZ_LEAGUE_DIR", "/t/work"))
BASE = os.environ.get("BASE_POLICY", "/t/policies/base_policy_hard.pt")
SEED0 = 31_415_000
LADDER = [("random", dict(kind="random", masked=False)),
          ("aggr@0.5", dict(kind="heuristic", mode="aggressive", noise=0.5)),
          ("aggr@0.2", dict(kind="heuristic", mode="aggressive", noise=0.2)),
          ("aggr@0.1", dict(kind="heuristic", mode="aggressive", noise=0.1)),
          ("base", dict(kind="torchscript", path=BASE))]


def play_batched(venv, actor, opponent, seeds):
    import torch
    K, N = venv.n_envs, venv.n_agents
    queue, active, results = list(seeds), {}, {}
    out = venv.reset()
    for k in range(K):
        if queue:
            active[k] = queue.pop(0)
            out = venv.reset_one(k, active[k])
    while active:
        with torch.no_grad():
            logits = actor(torch.as_tensor(out["x"]).view(K * N, 13, 13, 7))
            a = torch.distributions.Categorical(logits=logits).sample().view(K, N).numpy()
        ab = np.asarray(opponent.act(out["xb"].reshape(K * N, 13, 13, 7))).reshape(K, N)
        step = out = venv.step(a, ab)              # keep the step result: reset_one() below replaces `out`
        for k in np.flatnonzero(step["finished"]):
            if k in active:
                results[active.pop(k)] = step["stats"][k]
                if queue:
                    active[k] = queue.pop(0)
                    out = venv.reset_one(k, active[k])
    return [results[s] for s in seeds]


def evaluate_run(run_dir, episodes):
    import torch
    import bz_league as L
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    h = json.load(open(os.path.join(run_dir, "history.json")))
    ck = h["ckpts"][-1]
    actor = torch.jit.load(os.path.join(run_dir, ck["path"]), map_location="cpu").eval()
    venv = L.ParallelBattleEnv("hard", n_envs=8, seed=99, max_cycles=500)
    seeds = L.validation_seeds(episodes, base=SEED0)
    res = {}
    for name, spec in LADDER:
        opp = L.build_policy(spec, seed=SEED0 + 7)
        eps = play_batched(venv, actor, opp, seeds)
        t = L.episode_terms(eps)
        res[name] = dict(term=float(t.mean()), win=float(np.mean([e["winner"] == "red" for e in eps])),
                         kill=float(100 * np.mean([e["red_kills"] / e["n_blue"] for e in eps])),
                         death=float(100 * np.mean([e["red_deaths"] / e["n_red"] for e in eps])),
                         len_median=float(np.median([e["frames"] for e in eps])), n=len(eps))
    venv.close()
    json.dump(dict(ckpt=ck, ladder=res), open(os.path.join(run_dir, "eval.json"), "w"), indent=1)
    return os.path.basename(run_dir), {k: round(v["term"], 3) for k, v in res.items()}


def main(runs_dir):
    episodes = int(os.environ.get("EPISODES", "16"))
    todo = sorted(os.path.join(runs_dir, d) for d in os.listdir(runs_dir)
                  if os.path.exists(os.path.join(runs_dir, d, "history.json"))
                  and (os.environ.get("REEVAL") or not os.path.exists(os.path.join(runs_dir, d, "eval.json"))))
    print(f"evaluating {len(todo)} runs", flush=True)
    with ProcessPoolExecutor(max_workers=int(os.environ.get("CONC", "3")), mp_context=mp.get_context("spawn")) as ex:
        for name, terms in ex.map(evaluate_run, todo, [episodes] * len(todo)):
            print(name, terms, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
