"""Compare saved Hard actors on paired seeds outside the course evaluation."""

import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

os.environ.setdefault("OMP_NUM_THREADS", "1")

import battle_zones as bz
import numpy as np
import torch

from analyze_matchups import ActionStats, episode


OUTPUT = Path(__file__).resolve().parents[1]
V10 = OUTPUT / "pfsp_kaggle_v10"
ACTORS = {
    "v8": (OUTPUT / "pfsp_kaggle_20261205/mappo_hard.pt", None),
    "v9": (OUTPUT / "pfsp_kaggle_v9/mappo_hard.pt", None),
    "v10": (V10 / "mappo_hard.pt", None),
    "v10_unit_temperature": (V10 / "mappo_hard.pt", 1.0),
}
OPPONENTS = ("aggressive", "zone", "formation", "green_kiting", "flank", "v10_easy")
MAP_SEEDS = tuple(range(20263001, 20263007))


class HeuristicLogits:
    def __init__(self, policy):
        self.policy = policy

    def __call__(self, observations):
        actions = torch.from_numpy(self.policy.act(observations.numpy()))
        logits = torch.full((len(observations), bz.N_ACTIONS), -torch.inf)
        return logits.scatter_(1, actions[:, None], 0.0)


def heuristic_factory():
    source = json.loads((V10 / "a-policy-based-heuristic.ipynb").read_text(encoding="utf-8"))
    namespace = dict(np=np, torch=torch, bz=bz, Optional=Optional, DEVICE=torch.device("cpu"))
    for index in (5, 9):
        code = "".join(source["cells"][index]["source"])
        exec(compile(code, f"v10_cell_{index}", "exec"), namespace)
    return namespace["make_heuristic"]


def matchup(label, opponent):
    torch.set_num_threads(1)
    path, temperature = ACTORS[label]
    red = torch.jit.load(str(path), map_location="cpu").eval()
    if temperature is not None:
        red.temperature.fill_(temperature)
    current_temperature = float(getattr(red, "temperature", 1.0))
    env = bz.parallel_env("hard", max_cycles=500)
    red_stats, blue_stats = ActionStats(), ActionStats()
    try:
        blue = None
        if opponent == "v10_easy":
            blue = torch.jit.load(str(V10 / "mappo_easy.pt"), map_location="cpu").eval()
        else:
            make_heuristic = heuristic_factory()
        results = []
        with torch.inference_mode():
            for seed in MAP_SEEDS:
                if opponent != "v10_easy":
                    blue = HeuristicLogits(make_heuristic(opponent, seed=seed + 1, noise=0.0))
                results.append(episode(env, red, blue, seed, red_stats, blue_stats))
    finally:
        env.close()
    survivors = np.array([[r["red_alive"], r["blue_alive"]] for r in results])
    wins, draws, losses = [sum(r["winner"] == side for r in results) for side in ("red", "draw", "blue")]
    score = 0.8 * (wins + 0.5 * draws) / len(results) + 0.2 * (1 + np.mean(
        survivors[:, 0] - survivors[:, 1]
    ) / 81) / 2
    summary = dict(
        actor=label, temperature=current_temperature, opponent=opponent,
        wins=wins, draws=draws, losses=losses, score=float(score),
        avg_red_alive=float(survivors[:, 0].mean()),
        avg_blue_alive=float(survivors[:, 1].mean()),
        red_death_pct=float(100 * (1 - survivors[:, 0].mean() / 81)),
        avg_alive_at_step_40=np.mean([r["alive_at_steps"][40] for r in results], axis=0).tolist(),
        mean_steps=float(np.mean([r["frames"] for r in results])),
        actions=red_stats.summary(),
    )
    return {"summary": summary, "episodes": results}


def main():
    print(f"Battle-Zones {bz.__version__}, PyTorch {torch.__version__}, {len(MAP_SEEDS)} paired seeds",
          flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(matchup, actor, opponent) for actor in ACTORS for opponent in OPPONENTS]
        results = []
        for future in as_completed(futures):
            result = future.result()
            print(json.dumps(result["summary"]), flush=True)
            results.append(result)
    results.sort(key=lambda r: (r["summary"]["actor"], r["summary"]["opponent"]))
    output = Path(__file__).with_suffix(".json")
    output.write_text(json.dumps({"map_seeds": MAP_SEEDS, "matchups": results}, indent=2) + "\n",
                      encoding="utf-8")
    print(f"Saved {output.name}", flush=True)


if __name__ == "__main__":
    main()
