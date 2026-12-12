"""Collect development diagnostics for exported actors on unseen map seeds."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import battle_zones as bz
import numpy as np
import torch
from battle_zones.env import ATTACK_OFFSETS, MOVE_OFFSETS, VIEW_RADIUS


ROOT = Path(__file__).resolve().parents[2]
OPPONENT = ROOT / 'staff_base_policy/base_policy_hard.pt'
ACTORS = {
    'v1_easy': ROOT / 'notebook_output/mappo_easy.pt',
    'v1_hard': ROOT / 'notebook_output/mappo_hard.pt',
    'v3_easy': ROOT / 'notebook_output/self_play_v3/mappo_easy.pt',
    'v3_hard': ROOT / 'notebook_output/self_play_v3/mappo_hard.pt',
}
MOVE_FIRST = np.array([dx > 0 for dx, _ in MOVE_OFFSETS])
LANDMARKS = (20, 40, 80)
STAY_ACTION = MOVE_OFFSETS.index((0, 0))


class ActionStats:
    def __init__(self):
        self.no_enemy = 0
        self.advance = 0
        self.adjacent = 0
        self.attack = 0
        self.aimed = 0
        self.opening_no_enemy = 0
        self.opening_advance = 0
        self.opening_stay = 0

    def record(self, observations, actions, step):
        enemy = observations[..., 3] > 0
        adjacent = np.stack([
            enemy[:, VIEW_RADIUS + dy, VIEW_RADIUS + dx] for dx, dy in ATTACK_OFFSETS
        ], axis=1)
        no_enemy = ~enemy.any(axis=(1, 2))
        has_adjacent = adjacent.any(axis=1)
        is_attack = actions >= len(MOVE_OFFSETS)
        move_index = actions.clip(max=len(MOVE_OFFSETS) - 1)
        aimed = adjacent[np.arange(len(actions)), (actions - len(MOVE_OFFSETS)).clip(min=0)]
        no_enemy_count = int(no_enemy.sum())
        advances = int((no_enemy & ~is_attack & MOVE_FIRST[move_index]).sum())
        self.no_enemy += no_enemy_count
        self.advance += advances
        if step < LANDMARKS[0]:
            self.opening_no_enemy += no_enemy_count
            self.opening_advance += advances
            self.opening_stay += int((no_enemy & (actions == STAY_ACTION)).sum())
        self.adjacent += int(has_adjacent.sum())
        self.attack += int((has_adjacent & is_attack).sum())
        self.aimed += int((has_adjacent & is_attack & aimed).sum())

    def summary(self):
        return {
            'advance_without_enemy_pct': ratio(self.advance, self.no_enemy),
            'attack_when_adjacent_pct': ratio(self.attack, self.adjacent),
            'aim_at_visible_target_pct_when_adjacent': ratio(self.aimed, self.adjacent),
            'opening_advance_without_enemy_pct': ratio(self.opening_advance, self.opening_no_enemy),
            'opening_stay_without_enemy_pct': ratio(self.opening_stay, self.opening_no_enemy),
            'no_enemy_decisions': self.no_enemy,
            'adjacent_enemy_decisions': self.adjacent,
        }


def ratio(numerator, denominator):
    return None if denominator == 0 else 100 * numerator / denominator


def choose_actions(policy, observations, generator):
    logits = policy(torch.from_numpy(observations))
    return torch.multinomial(logits.softmax(-1), 1, generator=generator).squeeze(-1).numpy()


def episode(env, red, blue, seed, red_stats, blue_stats):
    generators = [torch.Generator().manual_seed(10 * seed + offset) for offset in (1, 2)]
    observations, _ = env.reset(seed=seed)
    landmarks = {}
    step = 0
    first_losses = [None, None]
    policies = (red, blue)
    action_stats = (red_stats, blue_stats)
    while env.agents:
        actions = {}
        for side, policy, telemetry, rng in zip(('red_', 'blue_'), policies, action_stats, generators):
            names = [agent for agent in env.agents if agent.startswith(side)]
            if names:
                inputs = np.stack([observations[name] for name in names])
                sampled = choose_actions(policy, inputs, rng)
                telemetry.record(inputs, sampled, step)
                actions.update((name, int(action)) for name, action in zip(names, sampled))
        observations, *_ = env.step(actions)
        step += 1
        if step in LANDMARKS or None in first_losses:
            allies_alive = env.alive_counts()
            for i, alive in enumerate(allies_alive):
                if first_losses[i] is None and alive < 81:
                    first_losses[i] = step
            if step in LANDMARKS:
                landmarks[step] = allies_alive

    result = env.get_stats()
    for step in LANDMARKS:
        if step not in landmarks:
            landmarks[step] = [result['red_alive'], result['blue_alive']]
    return {
        'seed': seed,
        'winner': result['winner'],
        'frames': result['frames'],
        'red_alive': result['red_alive'],
        'blue_alive': result['blue_alive'],
        'first_red_loss': first_losses[0],
        'first_blue_loss': first_losses[1],
        'alive_at_steps': landmarks,
    }


def matchup(label, actor_path, setting, seed_start, count):
    torch.set_num_threads(1)
    red = torch.jit.load(str(actor_path), map_location='cpu').eval()
    blue = torch.jit.load(str(OPPONENT), map_location='cpu').eval()
    red_stats, blue_stats = ActionStats(), ActionStats()
    env = bz.parallel_env(setting, max_cycles=500)
    try:
        with torch.inference_mode():
            results = [episode(env, red, blue, seed, red_stats, blue_stats)
                       for seed in range(seed_start, seed_start + count)]
    finally:
        env.close()

    mean = lambda values: float(np.mean(list(values)))
    summary = {
        'label': label,
        'setting': setting,
        'wins': sum(e['winner'] == 'red' for e in results),
        'draws': sum(e['winner'] == 'draw' for e in results),
        'losses': sum(e['winner'] == 'blue' for e in results),
        'timeouts': sum(e['frames'] == 500 for e in results),
        'mean_steps': mean(e['frames'] for e in results),
        'final_survivor_margin': mean(e['red_alive'] - e['blue_alive'] for e in results),
        'mean_alive_at_steps': {
            step: [mean(e['alive_at_steps'][step][i] for e in results) for i in (0, 1)]
            for step in LANDMARKS
        },
        'red_actions': red_stats.summary(),
        'staff_actions': blue_stats.summary(),
    }
    return {'summary': summary, 'episodes': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=12)
    parser.add_argument('--seed', type=int, default=26011)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('staff_matchups.json'))
    parser.add_argument('--baseline-folder', type=Path, help='Folder containing exported reference actors')
    parser.add_argument('--candidate-folder', type=Path, help='Optional folder containing exported Easy and Hard actors')
    parser.add_argument('--easy-only', action='store_true', help='Compare Easy-trained actors on Easy and Hard')
    args = parser.parse_args()

    actors = dict(ACTORS)
    if args.baseline_folder:
        actors = {f'baseline_{setting}': args.baseline_folder / f'mappo_{setting}.pt'
                  for setting in ('easy', 'hard')}
    if args.candidate_folder:
        for setting in ('easy', 'hard'):
            actors[f'candidate_{setting}'] = args.candidate_folder / f'mappo_{setting}.pt'
    jobs = [(label, path, setting, args.seed, args.episodes)
            for label, path in actors.items()
            if not args.easy_only or label.endswith('_easy')
            for setting in (('easy', 'hard') if label.endswith('_easy') else ('hard',))]

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(matchup, *job) for job in jobs]
        results = [future.result() for future in futures]
    for result in results:
        print(json.dumps(result['summary']), flush=True)
    args.output.write_text(json.dumps({'seed_start': args.seed, 'episodes_per_matchup': args.episodes,
                                       'matchups': results}, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
