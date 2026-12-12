"""Test the new scripted opponents with the current Battle-Zones kit and v11 actors."""

import ast
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import median
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")

import battle_zones as bz
import numpy as np
import torch

from analyze_matchups import ActionStats, episode


DIAGNOSTICS = Path(__file__).resolve().parent
OUTPUT = DIAGNOSTICS.parent
REPO = OUTPUT.parent / "magent-battle-zones-marl"
UPSTREAM = DIAGNOSTICS / "ntt1602_rl_c751a88"
COMMIT = "c751a88bc560405f81515aa9955c62a5d79b4286"
STRONG = ("commander", "crescent", "lanchester", "hedgehog", "zoneeco")
NEW = ("greenhold", "pincer", *STRONG)
TRAIN_MODES = ("commander", "crescent", "lanchester")
MAP_SEEDS = tuple(range(20263311, 20263317))


def load_heuristics():
    notebook = json.loads((REPO / "A_policy_based.ipynb").read_text(encoding="utf-8-sig"))
    local = dict(np=np, torch=torch, bz=bz, DEVICE=torch.device("cpu"))
    for index in (5, 9):
        source = "".join(notebook["cells"][index]["source"])
        exec(compile(source, f"local_cell_{index}", "exec"), local)
    source = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "show", f"{COMMIT}:bz_league.py"], text=True, encoding="utf-8"
    )
    definitions = {"HeuristicPolicy", "action_mask_np", "_nearest_cell", "_count8"}
    geometry = {"HIT", "_NB_ROWS", "_NB_COLS", "_OPPOSITE", "_BEFORE_ME"}
    nodes = [
        node for node in ast.parse(source).body
        if (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in definitions)
        or (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in geometry)
    ]
    assert len(nodes) == len(definitions) + len(geometry)
    upstream = dict(local)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "upstream_heuristics", "exec"), upstream)
    return local, upstream


def legal_actions(policy, observations, mask):
    actions = policy.act(observations)
    assert actions.shape == (len(observations),) and np.issubdtype(actions.dtype, np.integer)
    assert ((actions >= 0) & (actions < bz.N_ACTIONS)).all()
    assert mask(observations)[np.arange(len(actions)), actions].all()
    return actions


class CheckedHeuristic:
    def __init__(self, policy, mask):
        self.policy, self.mask = policy, mask

    def __call__(self, observations):
        actions = legal_actions(self.policy, observations.numpy(), self.mask)
        logits = torch.full((len(observations), bz.N_ACTIONS), -torch.inf)
        return logits.scatter_(1, torch.from_numpy(actions)[:, None], 0.0)


def check_batches(local, upstream):
    mask = local["action_mask_np"]
    empty = np.empty((0, 13, 13, 7), dtype=np.float32)
    blocked = np.zeros((1, 13, 13, 7), dtype=np.float32)
    blocked[:, local["MOVE_ROWS"], local["MOVE_COLS"], local["OBSTACLE"]] = 1.0
    samples = [empty, blocked]
    for setting in ("easy", "hard"):
        env = bz.parallel_env(setting)
        try:
            obs, _ = env.reset(seed=MAP_SEEDS[0])
            samples.extend(np.stack([value for name, value in obs.items() if name.startswith(side)])
                           for side in ("red", "blue"))
        finally:
            env.close()
    assert all(np.array_equal(mask(obs), upstream["action_mask_np"](obs)) for obs in samples)
    parity = {
        mode: all(np.array_equal(local["make_heuristic"](mode, 12, 0.1).act(obs),
                                 upstream["HeuristicPolicy"](mode, seed=12, noise=0.1).act(obs))
                  for obs in samples)
        for mode in ("aggressive", "hold", "zone")
    }
    for mode in NEW:
        for noise in (0.0, 0.3):
            for obs in samples:
                actions = legal_actions(upstream["HeuristicPolicy"](mode, seed=12, noise=noise), obs, mask)
                same = upstream["HeuristicPolicy"](mode, seed=12, noise=noise).act(obs)
                assert np.array_equal(actions, same)
    print("PASS seven modes, both team observations, legal actions and seeded noise", flush=True)
    return parity, samples[-1]


def benchmark(local, upstream, observations):
    modes = [(mode, upstream["HeuristicPolicy"](mode, seed=12)) for mode in NEW]
    policies = [("local_aggressive", local["make_heuristic"]("aggressive", 12, 0.0)), *modes]
    results = {}
    for mode, policy in policies:
        policy.act(observations)
        samples = []
        for _ in range(5):
            start = perf_counter()
            for _ in range(80):
                policy.act(observations)
            samples.append(1000 * (perf_counter() - start) / 80)
        results[mode] = median(samples)
    return results


def matchup(setting, mode, noise, focus):
    torch.set_num_threads(1)
    local, upstream = load_heuristics()
    mask = local["action_mask_np"]
    red = torch.jit.load(str(OUTPUT / "pfsp_kaggle_v11" / f"mappo_{setting}.pt"), map_location="cpu").eval()
    env = bz.parallel_env(setting, max_cycles=500)
    telemetry = ActionStats(), ActionStats()
    try:
        results = []
        with torch.inference_mode():
            for seed in MAP_SEEDS:
                if mode == "local_aggressive":
                    policy = local["make_heuristic"]("aggressive", seed + 1, noise)
                else:
                    policy = upstream["HeuristicPolicy"](mode, seed=seed + 1, noise=noise, focus=focus)
                results.append(episode(env, red, CheckedHeuristic(policy, mask), seed, *telemetry))
    finally:
        env.close()
    summary = dict(
        setting=setting, opponent=mode, noise=noise, focus=focus,
        wdl=[sum(r["winner"] == side for r in results) for side in ("red", "draw", "blue")],
        red_death_pct=float(100 * np.mean([1 - r["red_alive"] / 81 for r in results])),
        red_alive_at_step_40=float(np.mean([r["alive_at_steps"][40][0] for r in results])),
        mean_steps=float(np.mean([r["frames"] for r in results])),
        timeouts=sum(r["frames"] >= 500 for r in results),
    )
    return dict(summary=summary, episodes=results)


def main():
    torch.set_num_threads(1)
    local, upstream = load_heuristics()
    parity, batch = check_batches(local, upstream)
    timings = benchmark(local, upstream, batch)
    print(json.dumps(dict(battle_zones=bz.__version__, existing_modes_match=parity,
                          benchmark_batch=len(batch), median_ms=timings)), flush=True)
    conditions = [("local_aggressive", 0.0, None), *((mode, 0.0, None) for mode in NEW),
                  *((mode, 0.3, None) for mode in TRAIN_MODES), ("lanchester", 0.0, False)]
    jobs = [(setting, *condition) for setting in ("easy", "hard") for condition in conditions]
    rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(matchup, *job) for job in jobs]
        for future in as_completed(futures):
            row = future.result()
            print(json.dumps(row["summary"]), flush=True)
            rows.append(row)
    rows.sort(key=lambda row: (row["summary"]["setting"], row["summary"]["opponent"],
                               row["summary"]["noise"], row["summary"]["focus"] is False))
    payload = dict(commit=COMMIT, seeds=MAP_SEEDS, existing_modes_match=parity,
                   benchmark_median_ms=timings, battle_zones=bz.__version__, matchups=rows)
    path = Path(__file__).with_suffix(".json")
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {path.name}", flush=True)


if __name__ == "__main__":
    main()
