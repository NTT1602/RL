"""bastion.py - Defensive counter-attack heuristic ('bastion') for training MAT-Dec v5.

Strictly local observations (13x13x7), team-written, completely distinct from held-out
'hedgehog' and 'zoneeco' (which remain untouched for honest out-of-distribution evaluation).

Behavior:
  1. Exact focus-fire (_focus_attack from bz_league.py) whenever any enemy is adjacent:
     red cannot trickle in piecemeal without getting shredded.
  2. Never marches forward (+x) when no enemy is visible: holds its defensive half of the map,
     gently packing laterally toward teammates so red MUST cross the map to initiate combat.
  3. When enemies are visible:
     - If nearest enemy is far (dist^2 > trigger_d2, default 9 i.e. > 3 cells): holds a tight
       defensive wall (packs toward visible teammates, zero forward advance) -> forces red to
       commit across the standoff gap.
     - If an enemy steps inside counter-attack range (dist^2 <= trigger_d2): counter-charges
       together (with local-support preference so defenders don't suicide 1-vs-many), avoiding
       red zones.
  4. Supports `noise` (fraction of agents taking a random legal action) for smooth curriculum.
"""
from __future__ import annotations

import os
import sys
from typing import Optional

import numpy as np

for _p in (os.environ.get("BZ_LEAGUE_DIR", "/t/work"),
           r"C:\Users\admin\bz_work\work",
           r"C:\Users\admin\OneDrive\Máy tính\RL\RL"):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import bz_league as L  # noqa: E402


class BastionPolicy(L.Policy):
    """Defensive counter-attack wall: holds ground, packs together, counter-charges at <=3 cells
    with exact focus-fire. Uses only local (13,13,7) observations."""

    def __init__(self, seed: Optional[int] = None, noise: float = 0.0, trigger_d2: float = 9.0,
                 red_zone_cost: float = 4.0):
        self.noise = float(noise)
        self.trigger_d2 = float(trigger_d2)
        self.red_zone_cost = float(red_zone_cost)
        self.name = f"bastion@{self.noise:g}"
        # Reuse HeuristicPolicy's exact _focus_attack helper without duplicating tables
        self._focus_helper = L.HeuristicPolicy("commander", seed=seed, noise=0.0)
        self.reseed(seed)

    def reseed(self, seed: Optional[int]) -> None:
        self.rng = np.random.default_rng(seed)
        self._focus_helper.reseed(None if seed is None else seed + 17)

    def act(self, obs: np.ndarray) -> np.ndarray:
        actions = self._act(obs)
        if self.noise > 0.0 and len(actions):
            pick = self.rng.random(len(actions)) < self.noise
            if pick.any():
                scores = self.rng.random((int(pick.sum()), L.N_ACTIONS))
                scores[~L.action_mask_np(np.asarray(obs)[pick])] = -1.0
                actions[pick] = scores.argmax(1)
        return actions

    def _act(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32)
        n = len(obs)
        if n == 0:
            return np.zeros(0, np.int64)
        legal = L.action_mask_np(obs)
        jitter = self.rng.random((n, L.N_ACTIONS)) * 1e-3
        actions = np.full(n, L.STAY, dtype=np.int64)

        # 1. Exact focus-fire on any adjacent enemy
        attacking = self._focus_helper._focus_attack(obs, legal, jitter, actions)
        free = ~attacking
        if not free.any():
            return actions

        team = obs[..., L.MY_TEAM] > 0
        mates = team.copy()
        mates[:, L.CENTER, L.CENTER] = False
        enemy_g = obs[..., L.ENEMY] > 0
        red_d = (obs[:, L.MOVE_ROWS, L.MOVE_COLS, L.RED_ZONE] > 0).astype(np.float64)
        enemy_d = L._count8(enemy_g)[:, L.MOVE_ROWS, L.MOVE_COLS]
        mates_d = L._count8(mates)[:, L.MOVE_ROWS, L.MOVE_COLS]

        n_mates = mates.sum((1, 2)).astype(np.float64)
        mdx = (mates * L._GX[None]).sum((1, 2)) / np.maximum(n_mates, 1.0)
        mdy = (mates * L._GY[None]).sum((1, 2)) / np.maximum(n_mates, 1.0)
        seen, ey, ex = L._nearest_cell(enemy_g, self.rng)
        d2 = np.where(seen, ey ** 2 + ex ** 2, np.inf)

        # 2. Counter-charge enemies that step within trigger_d2 (<= 3 cells)
        counter = free & seen & (d2 <= self.trigger_d2)
        if counter.any():
            extra_c = 2.0 * np.maximum(0.0, enemy_d - mates_d) + self.red_zone_cost * red_d
            cost = ((ey[:, None] - L._MDY[None]) ** 2 + (ex[:, None] - L._MDX[None]) ** 2
                    + extra_c + jitter[:, :L.N_MOVES])
            cost = np.where(legal[:, :L.N_MOVES], cost, np.inf)
            actions[counter] = cost[counter].argmin(1)

        # 3. Hold defensive line otherwise: gently tighten laterally toward teammates (never rush +x)
        hold = free & ~counter
        if hold.any():
            # Only move if isolated or standing on red zone; otherwise hold firmly in place
            on_red = obs[:, L.CENTER, L.CENTER, L.RED_ZONE] > 0
            # Target: slight lateral cohesion with teammates, keep x <= 0 (never charge forward)
            ty = np.where(n_mates > 0, np.clip(mdy, -1.5, 1.5), 0.0)
            tx = np.where(n_mates > 0, np.clip(mdx, -1.5, 0.0), 0.0)
            # Only shift when far from teammates (>2 cells) or on red zone; else prefer STAY
            need_shift = on_red | ((n_mates > 0) & ((mdy ** 2 + mdx ** 2) > 4.0))
            cost = ((ty[:, None] - L._MDY[None]) ** 2 + (tx[:, None] - L._MDX[None]) ** 2
                    + self.red_zone_cost * red_d + 20.0 * (enemy_d > 0) + jitter[:, :L.N_MOVES])
            cost = np.where(legal[:, :L.N_MOVES], cost, np.inf)
            shift_act = cost.argmin(1)
            actions[hold] = np.where(need_shift[hold], shift_act[hold], L.STAY)

        return actions


def self_test() -> None:
    rng = np.random.default_rng(0)
    obs = (rng.random((32, 13, 13, 7)) > 0.85).astype(np.float32)
    m = L.action_mask_np(obs)
    for nz in (0.0, 0.25, 0.5):
        pol = BastionPolicy(seed=42, noise=nz)
        a = pol.act(obs)
        assert a.shape == (32,) and m[np.arange(32), a].all(), f"illegal action at noise={nz}"
    print("BastionPolicy self_test OK")


if __name__ == "__main__":
    self_test()
