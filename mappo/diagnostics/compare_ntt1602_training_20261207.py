"""Compare one new Hard training opponent at a time against the v11 league."""

import json
import multiprocessing as mp
import os
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from time import monotonic

os.environ.setdefault("OMP_NUM_THREADS", "1")

import battle_zones as bz
import numpy as np
import torch

from analyze_matchups import ActionStats, episode
from check_ntt1602_heuristics_20261207 import (
    COMMIT, NEW, OUTPUT, REPO, CheckedHeuristic, load_heuristics,
)
from mappo_v11_verify_20261207 import code_cells, model_module


TRAIN_SEED = 456
PREFIX_UPDATES = 72
TRIAL_UPDATES = 32
HEURISTIC_REPLACEMENT_SHARE = 0.50
PANEL_SEEDS = tuple(range(20263411, 20263416))
PANEL = (
    ("aggressive", 0.0),
    ("zone", 0.15),
    ("formation", 0.0),
    ("green_kiting", 0.0),
    ("v10_easy", 0.0),
)


class TrialLeague:
    """Substitute only a fraction of the matches the v11 league assigns to heuristics."""

    def __init__(self, league, make_opponent, mode):
        self.league, self.make_opponent, self.mode = league, make_opponent, mode
        self.rng = np.random.default_rng(TRAIN_SEED + 17_051)

    def sample(self, progress):
        opponent = self.league.sample(progress)
        if (self.mode is not None and opponent.kind.startswith("heur_")
                and self.rng.random() < HEURISTIC_REPLACEMENT_SHARE):
            return self.make_opponent(f"heur_{self.mode}", noise=opponent.noise)
        return opponent

    def capture_if_due(self, actor, progress):
        self.league.capture_if_due(actor, progress)

    def record(self, opponent, winner):
        self.league.record(opponent, winner)


def counted_vector_env(module):
    class CountedBattleVecEnv(module.SubprocBattleVecEnv):
        def __init__(self, setting, cfg):
            self.opponent_by_slot = {}
            self.steps_by_opponent = Counter()
            super().__init__(setting, cfg)

        def reset(self, assignments, validation=False):
            self.opponent_by_slot.update({i: opponent.kind for i, (opponent, _) in assignments.items()})
            return super().reset(assignments, validation=validation)

        def step(self, red_actions, blue_actions, indices, **kwargs):
            self.steps_by_opponent.update(self.opponent_by_slot[i] for i in indices)
            return super().step(red_actions, blue_actions, indices, **kwargs)

    return CountedBattleVecEnv


def train_segment(module, vec_class, model, optimizer, league, episode_seeds,
                  updates, start_progress, end_progress, name):
    cfg = module.MAPPO_CFG
    batch = module.Rollout()
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    start = monotonic()
    deadline = start + 600
    episodes, collection_seconds = [], 0.0
    with vec_class("hard", cfg) as vec:
        opponents = {i: league.sample(start_progress) for i in range(module.N_ENVS)}
        assignments = {i: (opponent, int(episode_seeds.integers(1, 2**31)))
                       for i, opponent in opponents.items()}
        alive = np.stack(list(vec.reset(assignments).values()))
        for index in range(updates):
            progress = start_progress + (end_progress - start_progress) * index / updates
            next_progress = start_progress + (end_progress - start_progress) * (index + 1) / updates
            before_collection = monotonic()
            batch_result = module.collect_rollout(
                vec, model, batch, opponents, alive, league, episodes, episode_seeds,
                lambda: progress, deadline, cfg,
            )
            collection_seconds += monotonic() - before_collection
            if batch_result is None or batch.steps != module.ROLLOUT_LEN:
                raise RuntimeError(f"{name} reached the deadline before completing rollout {index + 1}")
            metrics = module.ppo_update(model, optimizer, scaler, batch, *batch_result,
                                        next_progress, deadline, cfg)
            if metrics is None or not np.isfinite(metrics["critic_loss"]):
                raise RuntimeError(f"{name} failed to complete PPO update {index + 1}")
            league.capture_if_due(model.actor, next_progress)
            if (index + 1) % 12 == 0 or index + 1 == updates:
                print(f"[{name}] {index + 1}/{updates} PPO updates, {len(episodes)} complete games",
                      flush=True)
        steps_by_opponent = dict(vec.steps_by_opponent)
    steps = sum(steps_by_opponent.values())
    assert steps == updates * module.ROLLOUT_LEN * module.N_ENVS
    return dict(
        updates=updates, env_steps=steps, wall_seconds=monotonic() - start,
        collection_sps=steps / collection_seconds, steps_by_opponent=steps_by_opponent,
        episodes_by_opponent=dict(Counter(item["training_opponent"] for item in episodes)),
    )


def play_panel_match(actor_path, mode, noise):
    torch.set_num_threads(1)
    local, _ = load_heuristics()
    red = torch.jit.load(str(actor_path), map_location="cpu").eval()
    reference = None
    if mode == "v10_easy":
        reference = torch.jit.load(str(OUTPUT / "pfsp_kaggle_v10/mappo_easy.pt"), map_location="cpu").eval()
    env = bz.parallel_env("hard", max_cycles=500)
    counters = ActionStats(), ActionStats()
    try:
        rows = []
        with torch.inference_mode():
            for seed in PANEL_SEEDS:
                blue = reference
                if blue is None:
                    blue = CheckedHeuristic(local["make_heuristic"](mode, seed + 1, noise),
                                            local["action_mask_np"])
                rows.append(episode(env, red, blue, seed, *counters))
    finally:
        env.close()
    return dict(opponent=mode, noise=noise, episodes=rows)


def evaluate_panel(pool, actor_path):
    pending = [pool.submit(play_panel_match, actor_path, mode, noise) for mode, noise in PANEL]
    matches = [job.result() for job in pending]
    rows = [row for match in matches for row in match["episodes"]]
    wins, draws, losses = [sum(row["winner"] == side for row in rows)
                           for side in ("red", "draw", "blue")]
    red_alive = float(np.mean([row["red_alive"] for row in rows]))
    blue_alive = float(np.mean([row["blue_alive"] for row in rows]))
    score = 0.8 * (wins + 0.5 * draws) / len(rows) + 0.1 * (1 + (red_alive - blue_alive) / 81)
    return dict(
        score=score, wdl=[wins, draws, losses], kill_pct=100 * (1 - blue_alive / 81),
        death_pct=100 * (1 - red_alive / 81),
        red_alive_at_step_40=float(np.mean([row["alive_at_steps"][40][0] for row in rows])),
        matches=matches,
    )


def save_report(path, report):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def main():
    torch.set_num_threads(2)
    version = OUTPUT / "pfsp_kaggle_v11/a-policy-based-heuristic.ipynb"
    cells, current = code_cells(version), code_cells(REPO / "A_policy_based.ipynb")
    assert cells[5] == current[5] and cells[9] == current[9], "Heuristic wrapper differs from v11"
    _, upstream = load_heuristics()
    path = Path(__file__).with_suffix(".json")
    report = dict(
        complete=False, upstream_commit=COMMIT, kaggle_version=11, setting="hard",
        battle_zones=bz.__version__, train_seed=TRAIN_SEED,
        prefix_updates=PREFIX_UPDATES, trial_updates=TRIAL_UPDATES,
        fraction_of_heuristic_picks_replaced=HEURISTIC_REPLACEMENT_SHARE,
        evaluation_seeds=PANEL_SEEDS, evaluation_panel=PANEL, arms=[],
    )
    start = monotonic()
    with tempfile.TemporaryDirectory(prefix="ntt1602_training_") as directory:
        root = Path(directory)
        module = model_module("candidate", cells, root)
        old_make_heuristic = module.make_heuristic

        def make_trial_heuristic(mode, seed, noise):
            if mode in NEW:
                return upstream["HeuristicPolicy"](mode, seed=seed, noise=noise)
            return old_make_heuristic(mode, seed, noise)

        module.make_heuristic = make_trial_heuristic
        vec_class = counted_vector_env(module)
        module.seed_everything(TRAIN_SEED)
        model = module.MAPPO("hard").to(module.DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=module.MAPPO_CFG["lr_start"], eps=1e-5)
        league = module.CurriculumLeagueManager("hard", TRAIN_SEED + 900)
        episode_seeds = np.random.default_rng(TRAIN_SEED)
        fork_progress = module.SCHEDULES_BY_SETTING["hard"]["mixed"]["until"]
        print(f"Battle-Zones {bz.__version__}. CPU training, seed {TRAIN_SEED}. "
              f"{PREFIX_UPDATES} shared + {TRIAL_UPDATES} trial updates.", flush=True)
        prefix = train_segment(module, vec_class, model, optimizer, league, episode_seeds,
                               PREFIX_UPDATES, 0.0, fork_progress, "shared")
        report["prefix"] = prefix
        save_report(path, report)
        anchor_weights = deepcopy(model.state_dict())
        anchor_optimizer = deepcopy(optimizer.state_dict())
        anchor_torch_rng = torch.get_rng_state()
        anchor_episode_rng = deepcopy(episode_seeds.bit_generator.state)

        with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
            for mode in (None, *NEW):
                name = mode or "v11_control"
                print(f"[{name}] starting trial", flush=True)
                model.load_state_dict(anchor_weights)
                optimizer.load_state_dict(deepcopy(anchor_optimizer))
                torch.set_rng_state(anchor_torch_rng)
                episode_seeds.bit_generator.state = deepcopy(anchor_episode_rng)
                trial = TrialLeague(deepcopy(league), module.Opponent, mode)
                meters = train_segment(module, vec_class, model, optimizer, trial, episode_seeds,
                                       TRIAL_UPDATES, fork_progress, 1.0, name)
                if mode is not None:
                    assert meters["steps_by_opponent"].get(f"heur_{mode}", 0) > 0
                export = root / f"{name}.pt"
                module.save_policy(model, export)
                outcome = evaluate_panel(pool, export)
                report["arms"].append(dict(mode=name, training=meters, evaluation=outcome))
                save_report(path, report)
                print(json.dumps(dict(mode=name, score=outcome["score"], wdl=outcome["wdl"],
                                      death_pct=outcome["death_pct"], sps=meters["collection_sps"],
                                      trial_steps=meters["steps_by_opponent"].get(f"heur_{mode}", 0))),
                      flush=True)
    report.update(complete=True, wall_seconds=monotonic() - start)
    save_report(path, report)
    print(f"Saved {path.name}", flush=True)


if __name__ == "__main__":
    main()
