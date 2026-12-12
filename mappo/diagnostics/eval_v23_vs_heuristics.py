"""Evaluate v23 exported TorchScript policies (Easy & Hard) against all 17 heuristics
(16 standard heuristics + new NTT1602/RL blitz) + Staff base_policy on the exact same
20 validation seeds (31415000..31415019) used for v19, v21, and v22.
Also evaluates v19, v21, v22 on `blitz` for an apples-to-apples comparison."""

import ast
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import battle_zones as bz
import numpy as np
import torch

DIAGNOSTICS = Path(__file__).resolve().parent
OUTPUT = DIAGNOSTICS.parent
REPO = OUTPUT.parent / "magent-battle-zones-marl"
UPSTREAM = DIAGNOSTICS / "ntt1602_rl_c751a88"
COMMIT = "983c30a3aa80f714e0fd5cb8b7f1de0ab9e15827"
STAFF_POLICY = OUTPUT.parent / "staff_base_policy" / "base_policy_hard.pt"

V19_DIR = OUTPUT / "v19_kaggle"
V21_DIR = OUTPUT / "v21_kaggle"
V22_DIR = OUTPUT / "v22_kaggle"
V23_DIR = OUTPUT / "v23_kaggle"

V19_JSON = DIAGNOSTICS / "eval_v19_heuristics_20261211.json"
V21_JSON = DIAGNOSTICS / "eval_v21_heuristics_20261211.json"
V22_JSON = DIAGNOSTICS / "eval_v22_heuristics_20261211.json"

N_EPISODES = 20
SEEDS = list(range(31_415_000, 31_415_000 + N_EPISODES))
H7_NAMES = ("aggr@0.1", "teacher", "commander", "crescent", "lanchester", "hedgehog", "zoneeco")
STD16_NAMES = (
    "aggr@0.1", "teacher", "commander", "crescent", "lanchester", "hedgehog", "zoneeco",
    "aggressive", "zone", "formation", "flank", "green_kiting", "hold", "greenhold", "pincer", "cautious",
)
ALL_OPPONENTS = list(STD16_NAMES) + ["blitz", "base_policy"]

_LOCAL = None
_UPSTREAM = None


def _ensure_loaded():
    global _LOCAL, _UPSTREAM
    if _LOCAL is not None:
        return _LOCAL, _UPSTREAM
    torch.set_num_threads(1)

    nb = json.loads((REPO / "A_policy_based_v13.ipynb").read_text(encoding="utf-8-sig"))
    local = dict(np=np, torch=torch, bz=bz, DEVICE=torch.device("cpu"))
    for idx in (5, 9):
        exec(compile("".join(nb["cells"][idx]["source"]), f"repo_cell_{idx}", "exec"), local)

    v19_cautious = """
class CautiousCommanderPolicy(CommanderPolicy):
    def _advance_targets(self, obs):
        enemies = obs[..., ENEMY] > 0
        seen, _, _ = _nearest_cell(enemies, self.rng)
        dy, dx = super()._advance_targets(obs)
        if seen.all():
            return dy, dx
        n = len(obs)
        advance = self.rng.random(n, dtype=np.float32) < 0.40
        green_seen, gdy, gdx = _nearest_cell(obs[..., GREEN_ZONE] > 0, self.rng)
        idle_dy = np.where(green_seen, gdy, np.float32(0.0))
        idle_dx = np.where(green_seen, gdx, np.float32(0.0))
        unseen_dy = np.where(advance, np.float32(0.0), idle_dy)
        unseen_dx = np.where(advance, np.float32(2.0 * CENTER), idle_dx)
        return np.where(seen, dy, unseen_dy), np.where(seen, dx, unseen_dx)
"""
    exec(compile(v19_cautious, "v19_cautious", "exec"), local)

    bz_league_file = UPSTREAM / "bz_league.py"
    if bz_league_file.exists():
        source = bz_league_file.read_text(encoding="utf-8")
    else:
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
    upstream = dict(local)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "upstream_heuristics", "exec"), upstream)

    _LOCAL, _UPSTREAM = local, upstream
    return local, upstream


def build_opponent(opp_name, seed):
    local, upstream = _ensure_loaded()
    HP = upstream["HeuristicPolicy"]
    if opp_name == "aggr@0.1":
        return HP(mode="aggressive", seed=seed, noise=0.1)
    if opp_name == "teacher":
        return HP(mode="aggressive", seed=seed, noise=0.0, target="highest")
    if opp_name in ("aggressive", "zone", "hold", "greenhold", "pincer", "blitz",
                    "commander", "crescent", "lanchester", "hedgehog", "zoneeco"):
        return HP(mode=opp_name, seed=seed, noise=0.0)
    if opp_name in ("formation", "flank", "green_kiting"):
        return local["make_heuristic"](opp_name, seed=seed, noise=0.0)
    if opp_name == "cautious":
        return local["CautiousCommanderPolicy"](seed=seed, noise=0.0)
    if opp_name == "base_policy":
        m = torch.jit.load(str(STAFF_POLICY), map_location="cpu").eval()
        return local["TorchPolicy"](m, device=torch.device("cpu"), deterministic=False)
    raise ValueError(f"Unknown opponent: {opp_name}")


def run_matchup(args):
    tag, policy_path, setting, opp_name, seeds, deterministic = args
    local, _ = _ensure_loaded()
    torch.manual_seed(seeds[0])
    np.random.seed(seeds[0])

    mod = torch.jit.load(policy_path, map_location="cpu").eval()
    red = local["TorchPolicy"](mod, device=torch.device("cpu"), deterministic=deterministic)
    blue = build_opponent(opp_name, seed=seeds[0] + 777)

    env = bz.parallel_env(setting, max_cycles=500)
    team_names = local["team_names"]
    stack_obs = local["stack_obs"]
    eps = []
    try:
        for s in seeds:
            if hasattr(blue, "reseed"):
                blue.reseed(s + 777)
            obs, _ = env.reset(seed=s)
            R, B = team_names(env, "red"), team_names(env, "blue")
            while env.agents:
                live = set(env.agents)
                xr, mr = stack_obs(obs, R, live)
                xb, mb = stack_obs(obs, B, live)
                ar, ab = red.act(xr), blue.act(xb)
                actions = {n: int(a) for n, a, m in zip(R, ar, mr) if m}
                actions.update({n: int(a) for n, a, m in zip(B, ab, mb) if m})
                obs, *_ = env.step(actions)
            eps.append(env.get_stats())
    finally:
        env.close()

    n_red, n_blue = eps[0]["n_red"], eps[0]["n_blue"]
    n = len(eps)
    kills = sum(e["red_kills"] for e in eps)
    deaths = sum(e["red_deaths"] for e in eps)
    win = float(np.mean([e["winner"] == "red" for e in eps]))
    draw = float(np.mean([e["winner"] == "draw" for e in eps]))
    loss = float(np.mean([e["winner"] == "blue" for e in eps]))
    kill_pct = 100.0 * kills / (n_blue * n)
    death_pct = 100.0 * deaths / (n_red * n)
    kd = kills / max(1, deaths)
    mean_len = float(np.mean([e["frames"] for e in eps]))
    term = 0.8 * (win + 0.5 * draw) + 0.2 * (kill_pct - death_pct + 100.0) / 200.0
    return (tag, setting, opp_name, dict(
        episodes=n, win=win, draw=draw, loss=loss,
        kill_pct=kill_pct, death_pct=death_pct, kd_ratio=kd,
        mean_len=mean_len, term=term,
    ))


def main():
    t0 = perf_counter()
    tasks = []
    for setting in ("easy", "hard"):
        pol_path = str(V23_DIR / f"mappo_{setting}.pt")
        for opp in ALL_OPPONENTS:
            tasks.append(("v23", pol_path, setting, opp, SEEDS, False))
        # Also test v19, v21, v22 on blitz for apples-to-apples comparison
        for ver, vdir in (("v19", V19_DIR), ("v21", V21_DIR), ("v22", V22_DIR)):
            p = vdir / f"mappo_{setting}.pt"
            if p.exists():
                tasks.append((ver, str(p), setting, "blitz", SEEDS, False))

    n_workers = min(os.cpu_count() or 4, 8)
    print(f"Running {len(tasks)} matchups ({N_EPISODES} eps each = {len(tasks)*N_EPISODES} games) on {n_workers} CPU workers...", flush=True)
    results = {"easy": {}, "hard": {}}
    blitz_cmp = {"easy": {}, "hard": {}}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(run_matchup, t) for t in tasks]
        for fut in as_completed(futs):
            tag, setting, opp, m = fut.result()
            if tag == "v23":
                results[setting][opp] = m
            else:
                blitz_cmp[setting][tag] = m
            print(f"  [{tag:3s}][{setting:4s}] vs {opp:13s} | win {100*m['win']:5.1f}% | draw {100*m['draw']:4.1f}% | "
                  f"kill {m['kill_pct']:5.1f}% | death {m['death_pct']:5.1f}% | K/D {m['kd_ratio']:5.2f} | "
                  f"len {m['mean_len']:5.1f} | term {m['term']:.3f}", flush=True)

    v19 = json.loads(V19_JSON.read_text(encoding="utf-8")) if V19_JSON.exists() else None
    v21 = json.loads(V21_JSON.read_text(encoding="utf-8")) if V21_JSON.exists() else None
    v22 = json.loads(V22_JSON.read_text(encoding="utf-8")) if V22_JSON.exists() else None

    summary = {
        "seeds": [SEEDS[0], SEEDS[-1]],
        "n_episodes": N_EPISODES,
        "results": results,
        "blitz_comparison": blitz_cmp,
        "h7": {},
    }
    print("\n" + "=" * 124)
    for setting in ("easy", "hard"):
        h7 = float(np.mean([results[setting][name]["term"] for name in H7_NAMES]))
        all16 = float(np.mean([results[setting][name]["term"] for name in STD16_NAMES]))
        all17 = float(np.mean([results[setting][name]["term"] for name in list(STD16_NAMES) + ["blitz"]]))
        summary["h7"][setting] = {"h7_term": h7, "all16_term": all16, "all17_term": all17}
        print(
            f"SUMMARY [{setting.upper()}]: H7 = {h7:.4f} | All-16 = {all16:.4f} | All-17(+blitz) = {all17:.4f}"
        )
        if v19 and v21 and v22:
            print(
                f"  Ref -> v19: H7={v19['h7'][setting]['h7_term']:.4f}, All16={v19['h7'][setting]['all16_term']:.4f} | "
                f"v21: H7={v21['h7'][setting]['h7_term']:.4f}, All16={v21['h7'][setting]['all16_term']:.4f} | "
                f"v22: H7={v22['h7'][setting]['h7_term']:.4f}, All16={v22['h7'][setting]['all16_term']:.4f}"
            )
        print(
            f"{'Opponent':14s} | {'Grp':5s} | {'Win%':6s} | {'Drw%':5s} | {'Kill%':6s} | {'Dth%':6s} | "
            f"{'K/D':6s} | {'Len':5s} | {'v23':6s} | {'v19':6s} | {'v21':6s} | {'v22':6s} | {'Δv19':7s}"
        )
        print("-" * 124)
        for opp in ALL_OPPONENTS:
            m = results[setting][opp]
            grp = "H7" if opp in H7_NAMES else ("Base" if opp == "base_policy" else ("New" if opp == "blitz" else "Extra"))
            if opp == "blitz":
                v19_t = blitz_cmp[setting].get("v19", {}).get("term", float("nan"))
                v21_t = blitz_cmp[setting].get("v21", {}).get("term", float("nan"))
                v22_t = blitz_cmp[setting].get("v22", {}).get("term", float("nan"))
            else:
                v19_t = v19["results"][setting][opp]["term"] if v19 else float("nan")
                v21_t = v21["results"][setting][opp]["term"] if v21 else float("nan")
                v22_t = v22["results"][setting][opp]["term"] if v22 else float("nan")
            delta = m["term"] - v19_t if not np.isnan(v19_t) else float("nan")
            print(
                f"{opp:14s} | {grp:5s} | {100*m['win']:5.1f}% | {100*m['draw']:4.1f}% | "
                f"{m['kill_pct']:5.1f}% | {m['death_pct']:5.1f}% | {m['kd_ratio']:6.2f} | "
                f"{m['mean_len']:5.0f} | {m['term']:.4f} | {v19_t:.4f} | {v21_t:.4f} | {v22_t:.4f} | {delta:+.4f}"
            )
        print()

    out_path = DIAGNOSTICS / "eval_v23_heuristics_20261211.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
