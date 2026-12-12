"""Learning curves (round 4): evaluate, for every run, the first checkpoint at or after each target minute,
plus the final checkpoint, on the same ladder and seeds as rl_ablation/eval_ladders.py (base: reporting only).

Runs as a watcher next to the training: EVAL_CONC_LIVE workers while training is going on (a roughly
constant extra load that every batch of runs shares), EVAL_CONC workers once <runs_dir>/TRAINING_DONE
exists. Exits when that file exists and nothing is left. --once: evaluate what is there now, then exit.

    CURVE_MIN=10,20,40,60,90,120,150 EVAL_CONC_LIVE=1 EVAL_CONC=4 python eval_curve.py <runs_dir> [--once]
        -> <run>/eval_t<min>.json for each target, <run>/eval.json for the final checkpoint
"""
import json
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rl_ablation"))
TARGETS = [float(x) for x in os.environ.get("CURVE_MIN", "10,20,40,60,90,120,150").split(",")]
MIN_AGE = 60.0          # seconds: a younger checkpoint file of a live run may still be being written


def ckpt_files(run_dir):
    out = []
    for f in os.listdir(run_dir):
        m = re.fullmatch(r"ckpt_(\d+\.\d)\.pt", f)
        if m:
            out.append((float(m.group(1)), f))
    return sorted(out)


def todo_items(runs_dir):
    """(minutes, run_dir, ckpt file, output path) still to evaluate, earliest checkpoints first."""
    items = []
    for d in sorted(os.listdir(runs_dir)):
        rd = os.path.join(runs_dir, d)
        if not os.path.isdir(rd):
            continue
        finished = os.path.exists(os.path.join(rd, "history.json"))
        cks = ckpt_files(rd)
        for t in TARGETS:
            out = os.path.join(rd, f"eval_t{t:g}.json")
            c = next(((m, f) for m, f in cks if m >= t - 0.05), None)
            if os.path.exists(out) or c is None:
                continue
            if not finished and time.time() - os.path.getmtime(os.path.join(rd, c[1])) < MIN_AGE:
                continue
            items.append((c[0], rd, c[1], out))
        if finished and not os.path.exists(os.path.join(rd, "eval.json")):
            ck = json.load(open(os.path.join(rd, "history.json")))["ckpts"][-1]
            same = [f for f in os.listdir(rd) if re.fullmatch(r"eval_t[\d.]+\.json", f)
                    and json.load(open(os.path.join(rd, f)))["ckpt"]["path"] == ck["path"]]
            if same:      # the final checkpoint is also a curve point: reuse that evaluation
                shutil.copy(os.path.join(rd, same[0]), os.path.join(rd, "eval.json"))
            else:
                items.append((ck["minutes"], rd, ck["path"], os.path.join(rd, "eval.json")))
    return sorted(items)


def evaluate_ckpt(minutes, run_dir, ckpt, out_path, episodes):
    import numpy as np
    import torch
    from eval_ladders import LADDER, SEED0, play_batched   # first: it puts bz_league's folder on sys.path
    import bz_league as L
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    t0 = time.time()
    actor = torch.jit.load(os.path.join(run_dir, ckpt), map_location="cpu").eval()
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
    tmp = out_path + ".tmp"
    json.dump(dict(ckpt=dict(minutes=minutes, path=ckpt), ladder=res, eval_sec=round(time.time() - t0)),
              open(tmp, "w"), indent=1)
    os.replace(tmp, out_path)          # atomic: a crash never leaves a half-written eval file behind
    ladder = np.mean([res[k]["term"] for k in ("random", "aggr@0.5", "aggr@0.2", "aggr@0.1")])
    return f"{os.path.basename(run_dir)} {ckpt}: ladder {ladder:.3f} base {res['base']['term']:.3f} ({time.time() - t0:.0f}s)"


def main(runs_dir, once=False):
    base = os.environ.get("BASE_POLICY", "/t/policies/base_policy_hard.pt")
    if not os.path.exists(base):
        print(f"ERROR: base policy {base} not found", flush=True)
        raise SystemExit(1)
    episodes = int(os.environ.get("EPISODES", "16"))
    live, full = int(os.environ.get("EVAL_CONC_LIVE", "1")), int(os.environ.get("EVAL_CONC", "4"))
    flag = os.path.join(runs_dir, "TRAINING_DONE")
    pending, failures = {}, {}
    with ProcessPoolExecutor(max_workers=max(live, full), mp_context=mp.get_context("spawn")) as ex:
        while True:
            training_over = once or os.path.exists(flag)
            limit = full if training_over else live
            todo = [it for it in todo_items(runs_dir) if failures.get(it[3], 0) < 2]
            for it in todo:
                if len(pending) >= limit:
                    break
                if it[3] not in pending:
                    pending[it[3]] = ex.submit(evaluate_ckpt, *it, episodes)
            if not pending:
                if training_over:
                    break
                time.sleep(30)
                continue
            wait(list(pending.values()), timeout=60, return_when=FIRST_COMPLETED)
            for key in [k for k, f in pending.items() if f.done()]:
                f = pending.pop(key)
                try:
                    print(time.strftime("%H:%M:%S ") + f.result(), flush=True)
                except Exception as e:  # noqa: BLE001 - log, retry once, then give up on this checkpoint
                    failures[key] = failures.get(key, 0) + 1
                    print(f"FAILED {key}: {e!r}", flush=True)
    lost = sorted(k for k, n in failures.items() if n >= 2)
    print(f"curve evaluation finished, {len(lost)} checkpoints failed twice", flush=True)
    if lost:
        raise SystemExit(1)


if __name__ == "__main__":
    main(sys.argv[1], once="--once" in sys.argv[2:])
