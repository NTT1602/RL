"""bz_league.py - shared tooling for the Battle-Zones team (MAPPO, QMIX, ladder).

One file, no relative imports: import it, or paste it into a notebook cell.

    1. Action geometry and action mask      action_mask_np, ActionMask, MaskedActor
    2. Policies (all with .act(obs) like the kit)
                                            LogitsPolicy (temperature, mask), VFlipPolicy,
                                            HeuristicPolicy, RandomPolicy
    3. League of opponents with PFSP        League, make_league, heuristic_opponents
    4. Parallel environments                ParallelBattleEnv
    5. Evaluation and the Subtask-B score   play_episode, run_matchups, summarize,
                                            episode_terms, sb_term, bootstrap_ci,
                                            validation_seeds

Rules (course update reported on 29/11/2026; replaces the repo README of 22/11): the staff base policy and
the baselines may NOT be used for training - not as an opponent, teacher or validation opponent -
nor as initial weights. They may only be loaded by evaluation code (the kit's evaluate cells,
the ladder). make_league() refuses a base path for that reason. Model selection must not use
the official EVAL_SEED episodes: use validation_seeds().

The engine is not side-symmetric: on 50 hard mirror matches base-vs-base gives red a term of
0.61, heuristic-vs-heuristic lets blue win 98%. Subtask B always plays our policy as red, so
evaluate candidates as red, and play policy-vs-policy duels on both sides.

Minimal use in a training loop (single environment, learner = red):

    league = make_league(device=DEVICE, seed=seed)    # heuristics (+ random); no base policy
    name, opponent = league.sample()               # at every env.reset()
    ...                                            # play the episode with `opponent` as blue
    league.report(name, env.get_stats())           # when the episode ends
    league.add_snapshot(model.actor)               # e.g. every 20 updates

With parallel environments:

    venv = ParallelBattleEnv('hard', n_envs=4, seed=seed, reward_args=REWARD_ARGS)
    out = venv.reset()                             # out['x'] (K,81,13,13,7), out['m'] (K,81)
    opp = [league.sample() for _ in range(venv.n_envs)]
    while training:
        a_red = ...                                # (K, 81) from your policy on out['x']
        a_blue = np.stack([p.act(xb) for (_, p), xb in zip(opp, out['xb'])])
        out = venv.step(a_red, a_blue)             # reward, done, phi_next, finished, stats
        for k in np.flatnonzero(out['finished']):  # env k ended and was reset
            league.report(opp[k][0], out['stats'][k])
            opp[k] = league.sample()
"""

from __future__ import annotations

import copy
import multiprocessing as mp
import os
import time
import traceback
import warnings
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

import battle_zones as bz
from battle_zones.env import ATTACK_OFFSETS, MOVE_OFFSETS, VIEW_RADIUS

# the course mandates TorchScript; newer torch warns that torch.jit is deprecated (also in workers)
warnings.filterwarnings("ignore", message=r".*torch\.jit.*", category=FutureWarning)

__all__ = [
    "N_ACTIONS", "N_MOVES", "STAY", "CENTER", "VFLIP_ACTION", "HFLIP_ACTION",
    "action_mask_np", "ActionMask", "MaskedActor", "masked_logits",
    "Policy", "RandomPolicy", "LogitsPolicy", "VFlipPolicy", "HeuristicPolicy",
    "League", "make_league", "make_strong_league", "heuristic_opponents", "load_torchscript",
    "ParallelBattleEnv", "team_names", "stack_obs",
    "play_episode", "build_policy", "run_matchups", "summarize", "episode_terms", "sb_term",
    "bootstrap_ci", "validation_seeds", "match_score", "EVAL_SEED", "self_test",
]

EVAL_SEED = 2026_12_16          # official evaluation seeds: EVAL_SEED + k, k < 50. Never tune on them.

# =============================================================================================
# 1. Action geometry and action mask
# =============================================================================================
N_ACTIONS = int(bz.N_ACTIONS)                 # 21
N_MOVES = len(MOVE_OFFSETS)                   # 13 moves (radius-2 disc), then 8 attacks
STAY = MOVE_OFFSETS.index((0, 0))             # 6
CENTER = VIEW_RADIUS                          # the agent sits at obs[6, 6]
OBSTACLE, MY_TEAM, MY_HP, ENEMY, ENEMY_HP, RED_ZONE, GREEN_ZONE = range(7)

_MOVE = np.asarray(MOVE_OFFSETS, dtype=np.int64)      # (13, 2) as (dx, dy)
_ATTACK = np.asarray(ATTACK_OFFSETS, dtype=np.int64)  # (8, 2)
MOVE_ROWS, MOVE_COLS = CENTER + _MOVE[:, 1], CENTER + _MOVE[:, 0]          # obs is [row=y, col=x]
ATTACK_ROWS, ATTACK_COLS = CENTER + _ATTACK[:, 1], CENTER + _ATTACK[:, 0]


def _flip_table(fx: int, fy: int) -> np.ndarray:
    """Action index after mirroring the offset (dx, dy) -> (fx*dx, fy*dy)."""
    table = []
    for i in range(N_ACTIONS):
        offsets, base = (MOVE_OFFSETS, 0) if i < N_MOVES else (ATTACK_OFFSETS, N_MOVES)
        dx, dy = offsets[i - base]
        table.append(offsets.index((fx * dx, fy * dy)) + base)
    return np.asarray(table, dtype=np.int64)


VFLIP_ACTION = _flip_table(1, -1)    # up <-> down
HFLIP_ACTION = _flip_table(-1, 1)    # left <-> right, identical to bz.MIRROR_ACTION
assert np.array_equal(HFLIP_ACTION, np.asarray(bz.MIRROR_ACTION)), "action layout changed"


def action_mask_np(obs: np.ndarray) -> np.ndarray:
    """Legal actions from the agent's own observation: (N,13,13,7) -> bool (N,21).

    Move k is legal when its target cell holds no wall, team mate or enemy (stay is always
    legal). Attack k is legal when an enemy stands on that neighbouring cell; attacking an
    empty cell or a team mate only costs the attack penalty. Dead slots (all-zero obs) can
    only stay.
    """
    obs = np.asarray(obs)
    tgt = obs[:, MOVE_ROWS, MOVE_COLS, :]                                    # (N, 13, 7)
    move_ok = (tgt[..., OBSTACLE] <= 0) & (tgt[..., MY_TEAM] <= 0) & (tgt[..., ENEMY] <= 0)
    move_ok[:, STAY] = True
    attack_ok = obs[:, ATTACK_ROWS, ATTACK_COLS, ENEMY] > 0                  # (N, 8)
    return np.concatenate([move_ok, attack_ok], axis=1)


class ActionMask(nn.Module):
    """Torch version of action_mask_np; traceable, so it can live inside an exported policy."""

    def __init__(self):
        super().__init__()
        self.register_buffer("move_rows", torch.as_tensor(MOVE_ROWS))
        self.register_buffer("move_cols", torch.as_tensor(MOVE_COLS))
        self.register_buffer("attack_rows", torch.as_tensor(ATTACK_ROWS))
        self.register_buffer("attack_cols", torch.as_tensor(ATTACK_COLS))
        stay = torch.zeros(N_MOVES, dtype=torch.bool)
        stay[STAY] = True
        self.register_buffer("stay", stay)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        tgt = obs[:, self.move_rows, self.move_cols]                         # (N, 13, 7)
        blocked = (tgt[..., OBSTACLE] > 0) | (tgt[..., MY_TEAM] > 0) | (tgt[..., ENEMY] > 0)
        move_ok = (~blocked) | self.stay
        attack_ok = obs[:, self.attack_rows, self.attack_cols][..., ENEMY] > 0
        return torch.cat([move_ok, attack_ok], dim=1)


def masked_logits(logits: torch.Tensor, mask: torch.Tensor, fill: float = -1e9) -> torch.Tensor:
    """Illegal actions get `fill`. For Q-values before argmax use fill=float('-inf')."""
    return logits.masked_fill(~mask, fill)


class MaskedActor(nn.Module):
    """Wrap an actor obs -> logits (N,21) so that illegal actions get -1e9.

    Train with the same mask you export with. Export: torch.jit.trace(MaskedActor(actor).eval(),
    torch.zeros(2,13,13,7)). The mask reads only the local observation, so the
    (N,13,13,7) -> (N,21) interface rule still holds.
    """

    def __init__(self, actor: nn.Module):
        super().__init__()
        self.actor = actor
        self.mask = ActionMask()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(obs).masked_fill(~self.mask(obs), -1e9)


# =============================================================================================
# 2. Policies - every policy has act(obs (N,13,13,7) float32) -> int64 actions (N,)
# =============================================================================================
class Policy:
    def act(self, obs: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def reseed(self, seed: Optional[int]) -> None:
        """Reset the policy's own random stream (used to make evaluations reproducible)."""


class RandomPolicy(Policy):
    """Uniform random actions, like the kit. masked=True draws only legal actions."""

    def __init__(self, seed: Optional[int] = None, masked: bool = False):
        self.masked = masked
        self.reseed(seed)

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)

    def act(self, obs):
        n = len(obs)
        if not self.masked:
            return self.rng.integers(0, N_ACTIONS, size=n)
        if n == 0:
            return np.zeros(0, np.int64)
        scores = self.rng.random((n, N_ACTIONS))
        scores[~action_mask_np(obs)] = -1.0
        return scores.argmax(1)


class LogitsPolicy(Policy):
    """Any module obs -> logits (N,21): TorchScript file, actor, QToLogits wrapper, ...

    temperature=1 samples exactly like the kit's TorchPolicy; 0 = argmax; T>1 = noisier.
    mask=True removes illegal actions before sampling. The policy owns its random generator,
    so reseed() makes it reproducible.
    """

    def __init__(self, module: nn.Module, device="cpu", temperature: float = 1.0,
                 mask: bool = False, seed: Optional[int] = None):
        self.device = torch.device(device)
        self.m = module.to(self.device).eval()
        self.temperature = float(temperature)
        self.mask = ActionMask().to(self.device) if mask else None
        self.gen = torch.Generator(device=self.device)
        self.reseed(seed)

    def reseed(self, seed):
        if seed is None:
            self.gen.seed()
        else:
            self.gen.manual_seed(int(seed) % (2 ** 62))

    @torch.no_grad()
    def logits(self, obs: np.ndarray) -> torch.Tensor:
        x = torch.as_tensor(np.ascontiguousarray(obs), dtype=torch.float32, device=self.device)
        out = self.m(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        if self.mask is not None:
            out = out.masked_fill(~self.mask(x), -1e9)
        return out

    @torch.no_grad()
    def act(self, obs):
        if len(obs) == 0:
            return np.zeros(0, np.int64)
        z = self.logits(obs).float()
        if self.temperature <= 0:
            a = z.argmax(-1)
        else:
            probs = torch.softmax(z / self.temperature, dim=-1)
            a = torch.multinomial(probs, 1, generator=self.gen).squeeze(1)
        return a.cpu().numpy()


class VFlipPolicy(Policy):
    """Play `inner` in a world flipped upside down: rows of the observation are reversed and
    the chosen action is mapped back with VFLIP_ACTION. Same strength as `inner` on mirror
    maps, different behaviour - a cheap new opponent."""

    def __init__(self, inner: Policy):
        self.inner = inner

    def reseed(self, seed):
        self.inner.reseed(seed)

    def act(self, obs):
        if len(obs) == 0:
            return np.zeros(0, np.int64)
        a = self.inner.act(np.ascontiguousarray(np.asarray(obs)[:, ::-1]))
        return VFLIP_ACTION[np.asarray(a, dtype=np.int64)]


_GY, _GX = np.mgrid[-CENTER:CENTER + 1, -CENTER:CENTER + 1]     # (dy, dx) of every obs cell
_GD2 = (_GY ** 2 + _GX ** 2).astype(np.float64)
_MDY, _MDX = _MOVE[:, 1].astype(np.float64), _MOVE[:, 0].astype(np.float64)


def _nearest_cell(cells: np.ndarray, rng: Optional[np.random.Generator] = None):
    """cells (N,13,13) bool -> found (N,), dy (N,), dx (N,) of the nearest True cell.
    Ties are broken at random when rng is given (otherwise the top-left cell would always win,
    which makes the heuristic prefer one side of the map)."""
    n = cells.shape[0]
    dist = _GD2 if rng is None else _GD2 + 1e-3 * rng.random((n,) + _GD2.shape)
    d2 = np.where(cells, dist, np.inf).reshape(n, -1)
    idx = d2.argmin(1)
    found = np.isfinite(d2[np.arange(n), idx])
    return found, _GY.ravel()[idx].astype(np.float64), _GX.ravel()[idx].astype(np.float64)


# -- geometry for the strong modes -------------------------------------------------------------
HIT = 0.2                      # one hit in the observation's HP units (damage 2 of 10 HP)
# the 8 cells around the enemy that stands on attack slot d: rows/cols (8 slots d, 8 neighbours j)
_NB_ROWS = ATTACK_ROWS[:, None] + _ATTACK[None, :, 1]
_NB_COLS = ATTACK_COLS[:, None] + _ATTACK[None, :, 0]
_OPPOSITE = np.asarray([ATTACK_OFFSETS.index((-dx, -dy)) for dx, dy in ATTACK_OFFSETS])
_BEFORE_ME = np.arange(8)[None, :] < _OPPOSITE[:, None]      # (d, j): neighbour j ranks before me


def _count8(grid: np.ndarray) -> np.ndarray:
    """(N,13,13) -> for every cell, how many of its 8 neighbours are set (cells outside the view = 0)."""
    g = np.pad(grid.astype(np.float32), ((0, 0), (1, 1), (1, 1)))
    h, w = grid.shape[1:]
    out = np.zeros(grid.shape, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                out += g[:, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return out


class HeuristicPolicy(Policy):
    """Scripted opponents, vectorised over the N agents.

    Every mode first attacks an adjacent enemy - which one is set by `target`:
      'lowest' (default, the original rule) | 'highest' HP | 'random'.
      aggressive : otherwise step towards the nearest visible enemy, else march forward (+x).
      hold       : otherwise stay - a static line the learner has to break.
      zone       : like aggressive, avoids red squares, and a wounded agent (HP < retreat_hp)
                   walks to the nearest visible green square and heals there.
      greenhold  : take the green squares. An agent that sees a free green cell closer than the
                   nearest enemy walks to it; an agent on green lines up on the square's edge facing
                   the enemy and holds it (hold_green=True: it never steps off green), healing at
                   twice the normal rate while the enemy has to stand outside. Avoids red squares.
                   Agents with no green square in sight fight like 'aggressive'.
      pincer     : two wings. An agent whose visible team mates are mostly below it joins the top
                   wing, mostly above the bottom wing (threshold wing_threshold rows), otherwise the
                   centre. With no enemy in sight the wings advance diagonally outwards (until a wall
                   is 3 rows away) and the centre straight ahead; with an enemy in sight a wing aims
                   at a point `flank` cells beside it on the wing's own side, the centre at it.
      blitz      : high-speed 2-cell pincer-rush opponent (models Subtask B blitz-flankers, strictly
                   local observations + exact focus fire). Prefers full 2-cell dashes when closing
                   distance and splits outer wings to wrap behind the enemy line on contact.
      commander, crescent, lanchester, hedgehog, zoneeco : the five strong modes, see _strong().
                   They use only the agent's own observation and target 'highest' by default.
    'Forward' is +x for both teams because the environment mirrors the blue observations.

    Measured on hard, 20 validation episodes per side: aggressive and zone beat the staff base
    policy 20/20 as red and as blue (S_B term 0.93 for the heuristic). Ablation (heuristic_study/,
    30 maps): what wins is attacking every turn an enemy is adjacent and the whole team advancing
    together; the target rule hardly matters ('highest' 0.946, 'random' 0.941, 'lowest' 0.934).
    """

    STRONG_MODES = ("commander", "crescent", "lanchester", "hedgehog", "zoneeco")   # see _strong()
    MODES = ("aggressive", "hold", "zone", "greenhold", "pincer", "blitz") + STRONG_MODES
    LEAGUE_MODES = ("aggressive", "hold", "zone")     # default training league (unchanged)
    STRONG_TRAIN = ("commander", "crescent", "lanchester")    # may be used as training opponents
    STRONG_HELDOUT = ("hedgehog", "zoneeco")                  # keep for evaluation only (generalisation)
    TARGETS = ("lowest", "highest", "random")

    def __init__(self, mode: str = "aggressive", seed: Optional[int] = None,
                 retreat_hp: float = 0.5, red_zone_cost: float = 8.0, noise: float = 0.0,
                 target: Optional[str] = None, hold_green: bool = True, wing_threshold: float = 0.5,
                 flank: float = 2.0, superiority: float = 1.5, line_slack: float = 2.0,
                 last_stand_hp: float = -1.0, heal_hp: float = 0.9, support_weight: float = 4.0,
                 veto: float = 1e3, focus: Optional[bool] = None, zone_hold: bool = True):
        """noise: share of agents that take a random legal action instead (graded difficulty).
        target=None: 'lowest' for the original modes (unchanged), 'highest' for the strong ones."""
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        self.mode, self.retreat_hp, self.red_zone_cost = mode, retreat_hp, red_zone_cost
        self.noise = float(noise)
        self.superiority, self.line_slack = float(superiority), float(line_slack)
        self.last_stand_hp, self.heal_hp = float(last_stand_hp), float(heal_hp)
        self.support_weight, self.veto, self.zone_hold = float(support_weight), float(veto), bool(zone_hold)
        # focus=None: exact focus fire (_focus_attack) in every strong mode + blitz
        self.focus = mode in (self.STRONG_MODES + ("blitz",)) if focus is None else bool(focus)
        if target is None:
            target = "highest" if mode in (self.STRONG_MODES + ("blitz",)) else "lowest"
        if target not in self.TARGETS:
            raise ValueError(f"target must be one of {self.TARGETS}")
        self.target = target
        self.hold_green, self.wing_threshold, self.flank = bool(hold_green), float(wing_threshold), float(flank)
        self.reseed(seed)

    def act(self, obs):
        actions = self._act(obs)
        if self.noise > 0 and len(actions):
            pick = self.rng.random(len(actions)) < self.noise
            if pick.any():
                scores = self.rng.random((int(pick.sum()), N_ACTIONS))
                scores[~action_mask_np(np.asarray(obs)[pick])] = -1.0
                actions[pick] = scores.argmax(1)
        return actions

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)

    def _act(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        n = len(obs)
        if n == 0:
            return np.zeros(0, np.int64)
        legal = action_mask_np(obs)
        jitter = self.rng.random((n, N_ACTIONS)) * 1e-3          # random tie-breaking
        actions = np.full(n, STAY, dtype=np.int64)

        attack_ok = legal[:, N_MOVES:]
        enemy_hp = obs[:, ATTACK_ROWS, ATTACK_COLS, ENEMY_HP]
        key = (enemy_hp if self.target == "lowest" else -enemy_hp if self.target == "highest"
               else self.rng.random(enemy_hp.shape))
        attack_cost = np.where(attack_ok, key + jitter[:, N_MOVES:], np.inf)
        attacking = attack_ok.any(1)
        actions[attacking] = N_MOVES + attack_cost[attacking].argmin(1)
        if self.mode == "hold":
            return actions
        if self.mode in self.STRONG_MODES:
            return self._strong(obs, legal, jitter, actions, attacking)

        free = ~attacking
        if self.mode == "greenhold":
            return self._greenhold(obs, legal, jitter, actions, free)
        if self.mode == "pincer":
            return self._pincer(obs, legal, jitter, actions, free)
        if self.mode == "blitz":
            return self._blitz(obs, legal, jitter, actions, attacking)
        seen, ty, tx = _nearest_cell(obs[..., ENEMY] > 0, self.rng)
        ty = np.where(seen, ty, 0.0)
        tx = np.where(seen, tx, 2.0 * CENTER)                    # nobody in sight: march right
        if self.mode == "zone":
            my_hp = obs[:, CENTER, CENTER, MY_HP]
            on_green = obs[:, CENTER, CENTER, GREEN_ZONE] > 0
            occupied = (obs[..., MY_TEAM] > 0) | (obs[..., ENEMY] > 0) | (obs[..., OBSTACLE] > 0)
            occupied[:, CENTER, CENTER] = False
            g_found, gy, gx = _nearest_cell((obs[..., GREEN_ZONE] > 0) & ~occupied, self.rng)
            wounded = free & (my_hp < self.retreat_hp)
            heal_here = wounded & on_green
            go_heal = wounded & ~on_green & g_found
            ty, tx = np.where(go_heal, gy, ty), np.where(go_heal, gx, tx)
            free = free & ~heal_here                              # healers keep STAY

        cost = (ty[:, None] - _MDY[None]) ** 2 + (tx[:, None] - _MDX[None]) ** 2
        if self.mode == "zone":
            cost = cost + self.red_zone_cost * (obs[:, MOVE_ROWS, MOVE_COLS, RED_ZONE] > 0)
        cost = np.where(legal[:, :N_MOVES], cost + jitter[:, :N_MOVES], np.inf)
        actions[free] = cost[free].argmin(1)
        return actions

    def _move_to(self, obs, legal, jitter, actions, free, ty, tx, extra=0.0):
        """Every free agent takes the legal move that ends closest to (ty, tx) (+ extra cost)."""
        cost = (ty[:, None] - _MDY[None]) ** 2 + (tx[:, None] - _MDX[None]) ** 2 + extra
        cost = np.where(legal[:, :N_MOVES], cost + jitter[:, :N_MOVES], np.inf)
        actions[free] = cost[free].argmin(1)
        return actions

    def _greenhold(self, obs, legal, jitter, actions, free):
        seen, ey, ex = _nearest_cell(obs[..., ENEMY] > 0, self.rng)
        d_enemy = np.where(seen, ey ** 2 + ex ** 2, np.inf)
        on_green = obs[:, CENTER, CENTER, GREEN_ZONE] > 0
        occupied = (obs[..., MY_TEAM] > 0) | (obs[..., ENEMY] > 0) | (obs[..., OBSTACLE] > 0)
        occupied[:, CENTER, CENTER] = False
        g_found, gy, gx = _nearest_cell((obs[..., GREEN_ZONE] > 0) & ~occupied, self.rng)
        d_green = np.where(g_found, gy ** 2 + gx ** 2, np.inf)
        go_green = ~on_green & g_found & (d_green < d_enemy)    # a free green cell nearer than any enemy
        ty = np.where(seen, ey, 0.0)
        tx = np.where(seen, ex, 2.0 * CENTER)                    # towards the enemy (or forward)
        ty, tx = np.where(go_green, gy, ty), np.where(go_green, gx, tx)
        dest_green = obs[:, MOVE_ROWS, MOVE_COLS, GREEN_ZONE] > 0
        extra = self.red_zone_cost * (obs[:, MOVE_ROWS, MOVE_COLS, RED_ZONE] > 0)
        if self.hold_green:                                      # holders slide to the front edge, never off it
            extra = extra + np.where(on_green[:, None] & ~dest_green, 1e6, 0.0)
        return self._move_to(obs, legal, jitter, actions, free, ty, tx, extra)

    def _pincer(self, obs, legal, jitter, actions, free):
        team = obs[..., MY_TEAM] > 0
        team[:, CENTER, CENTER] = False
        mean_dy = (team * _GY[None]).sum((1, 2)) / np.maximum(team.sum((1, 2)), 1)
        wing = np.where(mean_dy > self.wing_threshold, -1.0,                 # mates below me: top wing
                        np.where(mean_dy < -self.wing_threshold, 1.0, 0.0))  # mates above me: bottom wing
        wall = obs[..., OBSTACLE] > 0
        wall_up = wall[:, CENTER - 3:CENTER, :].any((1, 2))
        wall_down = wall[:, CENTER + 1:CENTER + 4, :].any((1, 2))
        lat = np.where(((wing < 0) & wall_up) | ((wing > 0) & wall_down), 0.0, wing)
        seen, ey, ex = _nearest_cell(obs[..., ENEMY] > 0, self.rng)
        ty = np.where(seen, ey + wing * self.flank, lat * 2.0 * CENTER)   # flank point / drift outwards
        tx = np.where(seen, ex + np.abs(wing), 2.0 * CENTER)
        extra = self.red_zone_cost * 0.5 * (obs[:, MOVE_ROWS, MOVE_COLS, RED_ZONE] > 0)
        return self._move_to(obs, legal, jitter, actions, free, ty, tx, extra)

    def _blitz(self, obs, legal, jitter, actions, attacking):
        """High-speed 2-cell pincer-rush + rear wrap-around with exact focus fire (strictly local obs)."""
        if self.focus:
            attacking = self._focus_attack(obs, legal, jitter, actions)
        free = ~attacking
        enemy_g = obs[..., ENEMY] > 0
        seen, ey, ex = _nearest_cell(enemy_g, self.rng)
        mates = obs[..., MY_TEAM] > 0
        mates[:, CENTER, CENTER] = False
        above = (mates & (_GY[None] < 0)).sum((1, 2))
        below = (mates & (_GY[None] > 0)).sum((1, 2))
        my_hp = obs[:, CENTER, CENTER, MY_HP]
        red_d = (obs[:, MOVE_ROWS, MOVE_COLS, RED_ZONE] > 0).astype(np.float64)

        wing = np.where(above > below + 2, 1.0, np.where(below > above + 2, -1.0, 0.0))
        wrap = seen & (my_hp >= 0.4) & (wing != 0.0) & ((ey ** 2 + ex ** 2) <= 25.0)
        ty = np.where(wrap, ey + wing * 2.5, np.where(seen, ey, wing * 2.0))
        tx = np.where(wrap, ex + 3.0, np.where(seen, ex + 1.0, 2.0 * CENTER))
        step_len = np.abs(_MDX) + np.abs(_MDY)
        extra = np.where(step_len[None, :] < 2.0, 1.5, 0.0) + 1.5 * red_d
        return self._move_to(obs, legal, jitter, actions, free, ty, tx, extra)

    # -- the five strong modes (local observations only, so they also run inside the kit) --------
    def _focus_attack(self, obs, legal, jitter, actions):
        """Commander's fire allocation without communication. Every agent next to enemy E ranks the
        team mates around E in one fixed slot order (the same for the whole team) and attacks E only
        if fewer than k(E) = ceil(HP/hit) mates come before it: E gets the hits it needs, not more.
        Enemies that die this step are preferred (they lose their own attack), cheapest first.
        An agent that is surplus everywhere hits the healthiest adjacent enemy."""
        enemy = legal[:, N_MOVES:]
        hp = obs[:, ATTACK_ROWS, ATTACK_COLS, ENEMY_HP]
        k = np.maximum(1.0, np.ceil(hp / HIT - 1e-3))
        team = obs[..., MY_TEAM] > 0                           # includes me (centre cell)
        around = team[:, _NB_ROWS, _NB_COLS]                    # (N, 8, 8)
        a = around.sum(-1)
        rank = (around & _BEFORE_ME[None]).sum(-1)
        mine = enemy & (rank < k)
        key = np.where(a >= k, 0.0, 100.0) + 10.0 * k - np.minimum(a, k)
        j = jitter[:, N_MOVES:]
        pick = np.where(mine.any(1), np.where(mine, key + j, np.inf).argmin(1),
                        np.where(enemy, -hp + j, np.inf).argmin(1))
        attacking = enemy.any(1)
        actions[attacking] = N_MOVES + pick[attacking]
        return attacking

    def _focus_target(self, obs):
        """Nearest visible enemy, but enemies that already have many of my mates next to them count as
        farther away: free agents spread over the enemies instead of piling onto one."""
        n = len(obs)
        adj = _count8(obs[..., MY_TEAM] > 0)
        score = np.where(obs[..., ENEMY] > 0, _GD2 + 3.0 * adj + 1e-3 * self.rng.random((n,) + _GD2.shape), np.inf)
        idx = score.reshape(n, -1).argmin(1)
        found = np.isfinite(score.reshape(n, -1)[np.arange(n), idx])
        return found, _GY.ravel()[idx].astype(np.float64), _GX.ravel()[idx].astype(np.float64)

    def _retreat(self, obs, legal, jitter, actions, who, enemy_d, mates_d):
        """Step away from the fight: few enemies next to the destination, team mates around it,
        backwards (-x), green preferred, red avoided."""
        red = obs[:, MOVE_ROWS, MOVE_COLS, RED_ZONE] > 0
        green = obs[:, MOVE_ROWS, MOVE_COLS, GREEN_ZONE] > 0
        cost = 10.0 * enemy_d - mates_d + 3.0 * red - 2.0 * green + _MDX[None]
        cost = np.where(legal[:, :N_MOVES], cost + jitter[:, :N_MOVES], np.inf)
        actions[who] = cost[who].argmin(1)

    def _strong(self, obs, legal, jitter, actions, attacking):
        """commander : focus fire with exact allocation (_focus_attack); free agents go to the
                       enemies with the fewest of my mates around them.
        crescent   : a line abreast before contact - an agent more than line_slack columns ahead of its
                     visible mates waits, the rest advance and fill the sparser rows; in contact the two
                     ends of the line (few mates on one side) wrap round the enemy's flank by `flank`
                     cells while the centre does not run ahead of the line.
        lanchester : only fight where we are locally stronger: never step next to >= 2 enemies without
                     >= 2 mates next to that cell, and pay for every enemy above the mates there. An
                     agent next to >= 2 enemies that will survive this step's hits but be left with
                     <= last_stand_hp steps back behind its mates (unless it has a kill shot).
        hedgehog   : counter-punch. Focus fire on whoever comes adjacent; otherwise hold 2-3 cells from
                     the nearest enemy in a tight group, never stepping next to an enemy, until the
                     group is locally superior (mates+1 >= superiority x visible enemies), then attack
                     like commander.
        zoneeco    : zone economy. Wounded front agents (HP <= retreat_hp) step back to green and heal
                     to heal_hp before returning; healthy agents take the front edge of a green square
                     between them and the enemy and fight from it until locally superior; never step
                     on red. No green in sight: fight like aggressive, avoiding red.
        """
        mode, n = self.mode, len(obs)
        team = obs[..., MY_TEAM] > 0
        mates = team.copy()
        mates[:, CENTER, CENTER] = False
        enemy_g = obs[..., ENEMY] > 0
        enemy_d = _count8(enemy_g)[:, MOVE_ROWS, MOVE_COLS]          # enemies next to each move's cell
        mates_d = _count8(mates)[:, MOVE_ROWS, MOVE_COLS]            # my mates next to it (not me)
        red_d = (obs[:, MOVE_ROWS, MOVE_COLS, RED_ZONE] > 0).astype(np.float64)
        green_d = obs[:, MOVE_ROWS, MOVE_COLS, GREEN_ZONE] > 0
        my_hp = obs[:, CENTER, CENTER, MY_HP]
        n_mates = mates.sum((1, 2)).astype(np.float64)
        n_enemy = enemy_g.sum((1, 2)).astype(np.float64)
        mdx = (mates * _GX[None]).sum((1, 2)) / np.maximum(n_mates, 1)
        mdy = (mates * _GY[None]).sum((1, 2)) / np.maximum(n_mates, 1)
        above = (mates & (_GY[None] < 0)).sum((1, 2))
        below = (mates & (_GY[None] > 0)).sum((1, 2))
        seen, ey, ex = _nearest_cell(enemy_g, self.rng)
        superior = n_mates + 1 >= self.superiority * np.maximum(n_enemy, 1)

        if self.focus:
            actions[:] = STAY
            attacking = self._focus_attack(obs, legal, jitter, actions)
        n_adj = legal[:, N_MOVES:].sum(1)
        kill_shot = (legal[:, N_MOVES:] & (obs[:, ATTACK_ROWS, ATTACK_COLS, ENEMY_HP] <= HIT + 1e-3)).any(1)
        after = my_hp - HIT * n_adj                                   # HP left after this step's hits
        if mode == "lanchester":
            back = attacking & (n_adj >= 2) & (after > 0) & (after <= self.last_stand_hp) & ~kill_shot
            self._retreat(obs, legal, jitter, actions, back, enemy_d, mates_d)
        if mode == "zoneeco":
            back = attacking & (after > 0) & (after <= self.last_stand_hp) & ~kill_shot
            self._retreat(obs, legal, jitter, actions, back, enemy_d, mates_d)
        free = ~attacking

        ty = np.where(seen, ey, 0.0)
        tx = np.where(seen, ex, 2.0 * CENTER)                      # nobody in sight: march forward
        extra = np.zeros((n, N_MOVES))
        stay = np.zeros(n, bool)
        ahead = (n_mates >= 3) & (mdx < -self.line_slack)          # the visible mates are behind me

        if mode == "commander":
            f, fy, fx = self._focus_target(obs)
            ty, tx = np.where(f, fy, ty), np.where(f, fx, tx)
        elif mode == "crescent":
            fill = np.where(above > below + 3, 2.0, np.where(below > above + 3, -2.0, 0.0))
            wing = np.where((above <= 1) & (below >= 3), -1.0, np.where((below <= 1) & (above >= 3), 1.0, 0.0))
            ty = np.where(seen, ey + wing * self.flank, fill)
            tx = np.where(seen, ex + np.abs(wing), 2.0 * CENTER)
            stay = (~seen & ahead) | (seen & (wing == 0) & ahead & (ey ** 2 + ex ** 2 > 9))
        elif mode == "lanchester":
            extra = (self.support_weight * np.maximum(0.0, enemy_d - mates_d) + self.veto * ((enemy_d >= 2) & (mates_d < 2))
                     + 2.0 * red_d)
        elif mode == "hedgehog":
            f, fy, fx = self._focus_target(obs)
            push = seen & superior
            ty, tx = np.where(push & f, fy, ty), np.where(push & f, fx, tx)
            hold = free & seen & ~superior
            dist = np.sqrt((ey[:, None] - _MDY[None]) ** 2 + (ex[:, None] - _MDX[None]) ** 2)
            cy, cx = np.where(n_mates > 0, mdy, 0.0), np.where(n_mates > 0, mdx, 0.0)
            hold_cost = (1e3 * (enemy_d > 0) + (dist - 2.5) ** 2
                         + 0.1 * ((cy[:, None] - _MDY[None]) ** 2 + (cx[:, None] - _MDX[None]) ** 2) + 2.0 * red_d)
            hold_cost = np.where(legal[:, :N_MOVES], hold_cost + jitter[:, :N_MOVES], np.inf)
            actions[hold] = hold_cost[hold].argmin(1)
            free = free & ~hold
            stay = ~seen & ahead
            extra = 2.0 * red_d
        elif mode == "zoneeco":
            on_green = obs[:, CENTER, CENTER, GREEN_ZONE] > 0
            occupied = team | enemy_g | (obs[..., OBSTACLE] > 0)
            occupied[:, CENTER, CENTER] = False
            g_found, gy, gx = _nearest_cell((obs[..., GREEN_ZONE] > 0) & ~occupied, self.rng)
            healing = on_green & (my_hp < self.heal_hp) & ~seen    # rest between fights, never during one
            stay = healing
            go_heal = ~on_green & (my_hp <= self.retreat_hp) & ~seen
            ty = np.where(go_heal, np.where(g_found, gy, 0.0), ty)
            tx = np.where(go_heal, np.where(g_found, gx, -2.0 * CENTER), tx)
            d_green, d_enemy = gy ** 2 + gx ** 2, np.where(seen, ey ** 2 + ex ** 2, np.inf)
            take = ~go_heal & ~on_green & g_found & (gx >= -1) & (d_green < d_enemy)
            ty, tx = np.where(take, gy, ty), np.where(take, gx, tx)
            hold = ~go_heal & on_green & seen & ~superior & self.zone_hold
            extra = self.red_zone_cost * red_d + np.where(hold[:, None] & ~green_d, 1e6, 0.0)

        self._move_to(obs, legal, jitter, actions, free, ty, tx, extra)
        actions[free & stay] = STAY
        return actions


# =============================================================================================
# 3. League: fixed opponents + snapshot pool, sampled with PFSP
# =============================================================================================
def match_score(stats: dict, side: str = "red") -> float:
    """1 win, 0.5 draw, 0 loss for `side`, from env.get_stats()."""
    w = stats["winner"]
    return 0.5 if w == "draw" else float(w == side)


class Member:
    def __init__(self, name: str, policy: Policy, kind: str, window: int):
        self.name, self.policy, self.kind = name, policy, kind
        self.results: deque = deque(maxlen=window)
        self.games = 0

    @property
    def score(self) -> float:
        """Learner's recent score against this member (prior 0.5 before any game)."""
        return float(np.mean(self.results)) if self.results else 0.5


class League:
    """Opponent pool with prioritised fictitious self-play (PFSP, as in AlphaStar).

    The weight of a member is f(p) + floor, where p is the learner's recent score against it:
        'hard'     f = (1 - p) ** power   focus on opponents the learner still loses to
        'variance' f = p * (1 - p)        focus on even matches (gentler curriculum)
        'linear'   f = 1 - p
        'uniform'  f = 1
    group_share, e.g. {'snapshot': .5, 'heuristic': .3, 'reference': .2}, first picks a kind of
    member with these shares, then applies PFSP inside it. latest_prob plays the newest
    snapshot directly (plain self-play) with that probability.
    """

    def __init__(self, seed: int = 0, pfsp: str = "hard", power: float = 2.0,
                 floor: float = 0.05, window: int = 50, max_snapshots: int = 10,
                 latest_prob: float = 0.0, group_share: Optional[Dict[str, float]] = None):
        if pfsp not in ("hard", "variance", "linear", "uniform"):
            raise ValueError("pfsp must be hard, variance, linear or uniform")
        self.rng = np.random.default_rng(seed)
        self.pfsp, self.power, self.floor, self.window = pfsp, power, floor, window
        self.max_snapshots, self.latest_prob, self.group_share = max_snapshots, latest_prob, group_share
        self.members: Dict[str, Member] = {}
        self.snapshots: List[str] = []
        self._n_snap = 0

    # -- membership ---------------------------------------------------------------------------
    def add(self, name: str, policy: Policy, kind: str = "fixed") -> str:
        self.members[name] = Member(name, policy, kind, self.window)
        return name

    def remove(self, name: str) -> None:
        self.members.pop(name, None)
        if name in self.snapshots:
            self.snapshots.remove(name)

    def add_snapshot(self, module: nn.Module, name: Optional[str] = None,
                     temperature: float = 1.0, mask: bool = False, device=None) -> str:
        """Freeze a copy of `module` (obs -> logits) as a new opponent; oldest snapshot leaves
        when the pool is full. For a Q-network pass a module returning logits (e.g. QToLogits)
        or Q-values with a temperature (Boltzmann)."""
        frozen = copy.deepcopy(module).eval()
        for p in frozen.parameters():
            p.requires_grad_(False)
        if device is None:
            device = next(iter(frozen.parameters()), torch.zeros(0)).device
        name = name or f"snap_{self._n_snap:03d}"
        self._n_snap += 1
        policy = LogitsPolicy(frozen, device=device, temperature=temperature, mask=mask,
                              seed=int(self.rng.integers(2 ** 31)))
        self.add(name, policy, kind="snapshot")
        self.snapshots.append(name)
        while len(self.snapshots) > self.max_snapshots:
            self.remove(self.snapshots[0])
        return name

    def __len__(self):
        return len(self.members)

    def __contains__(self, name):
        return name in self.members

    # -- sampling -----------------------------------------------------------------------------
    def _f(self, p: float) -> float:
        if self.pfsp == "hard":
            return (1.0 - p) ** self.power
        if self.pfsp == "variance":
            return p * (1.0 - p)
        if self.pfsp == "linear":
            return 1.0 - p
        return 1.0

    def probabilities(self) -> Dict[str, float]:
        if not self.members:
            return {}
        names = list(self.members)
        w = np.array([self._f(self.members[n].score) + self.floor for n in names])
        if self.group_share:
            kinds = np.array([self.members[n].kind for n in names])
            share = {k: s for k, s in self.group_share.items() if s > 0 and (kinds == k).any()}
            if not share:
                raise ValueError("group_share gives no weight to any member kind present")
            total = sum(share.values())
            probs = np.zeros(len(names))
            for k, s in share.items():
                sel = kinds == k
                probs[sel] = (s / total) * w[sel] / w[sel].sum()
        else:
            probs = w / w.sum()
        return dict(zip(names, probs))

    def sample(self) -> Tuple[str, Policy]:
        if not self.members:
            raise RuntimeError("the league is empty")
        if self.snapshots and self.latest_prob > 0 and self.rng.random() < self.latest_prob:
            name = self.snapshots[-1]
        else:
            probs = self.probabilities()
            names = list(probs)
            name = names[int(self.rng.choice(len(names), p=np.array([probs[n] for n in names])))]
        return name, self.members[name].policy

    def report(self, name: str, stats: dict, side: str = "red") -> float:
        """Record one finished episode against `name` (stats = env.get_stats())."""
        score = match_score(stats, side)
        if name in self.members:
            m = self.members[name]
            m.results.append(score)
            m.games += 1
        return score

    def summary(self) -> List[dict]:
        probs = self.probabilities()
        return [dict(name=m.name, kind=m.kind, games=m.games, score=round(m.score, 3),
                     prob=round(float(probs.get(m.name, 0.0)), 3))
                for m in self.members.values()]


def load_torchscript(path, device="cpu") -> torch.jit.ScriptModule:
    return torch.jit.load(str(path), map_location=device).eval()


def heuristic_opponents(modes: Sequence[str] = HeuristicPolicy.LEAGUE_MODES, seed: int = 0,
                        noises: Sequence[float] = (0.0,)) -> Dict[str, Policy]:
    """heur_<mode> for noise 0, heur_<mode>_n<percent> for the noisier (easier) copies."""
    out: Dict[str, Policy] = {}
    for i, m in enumerate(modes):
        for j, nz in enumerate(noises):
            name = f"heur_{m}" if nz == 0 else f"heur_{m}_n{int(round(100 * nz))}"
            out[name] = HeuristicPolicy(m, seed=seed + 10 * i + j, noise=nz)
    return out


def make_league(base_path=None, *, heuristics: Sequence[str] = HeuristicPolicy.LEAGUE_MODES,
                heuristic_noises: Sequence[float] = (0.0,), random: bool = True,
                device="cpu", seed: int = 0, **league_kw) -> League:
    """Training league: the scripted heuristics (at each noise level) and random. Add snapshots of
    the learner during training with league.add_snapshot(actor).

    The staff base policy is not allowed in training (course rule update): `base_path` is kept
    only so that old calls fail loudly instead of silently training against the base."""
    if base_path:
        raise ValueError("the staff base policy may not be used for training (opponent, teacher, "
                         "validation or initial weights); keep it for evaluation code only")
    league = League(seed=seed, **league_kw)
    for name, pol in heuristic_opponents(heuristics, seed + 10, heuristic_noises).items():
        league.add(name, pol, kind="heuristic")
    if random:
        league.add("random", RandomPolicy(seed=seed + 20), kind="random")
    return league


def make_strong_league(*, noises: Sequence[float] = (0.3, 0.1, 0.0), heldout: bool = False,
                       classic: Sequence[str] = ("aggressive", "zone"), random: bool = True,
                       seed: int = 0, **league_kw) -> League:
    """Training league with the strong heuristics (commander, crescent, lanchester) at each noise
    level, plus the classic aggressive/zone and random. hedgehog and zoneeco stay out (held out for
    evaluation) unless heldout=True. Use pfsp='hard' or a p(1-p) weighting so that the learner
    meets the opponents it beats about half the time."""
    modes = tuple(classic) + HeuristicPolicy.STRONG_TRAIN + (HeuristicPolicy.STRONG_HELDOUT if heldout else ())
    return make_league(heuristics=modes, heuristic_noises=noises, random=random, seed=seed, **league_kw)


# =============================================================================================
# 4. Parallel environments (one process per environment, shared-memory buffers)
# =============================================================================================
def team_names(env, team: str) -> List[str]:
    return [a for a in env.possible_agents if a.startswith(team)]


def stack_obs(obs_dict, names, live, shape=(13, 13, 7)):
    """dict -> (N,13,13,7) array + alive mask over a fixed list of agent slots (as the kit)."""
    x = np.zeros((len(names),) + shape, dtype=np.float32)
    m = np.zeros(len(names), dtype=np.float32)
    for i, n in enumerate(names):
        if n in live:
            x[i] = obs_dict[n]
            m[i] = 1.0
    return x, m


_TEAM_KEYS = ("obs", "alive", "reward", "done", "phi_next", "counts")


def _array_specs(n_envs: int, n_agents: int, map_size: int, return_state: bool):
    specs = {
        "obs": (2, n_envs, n_agents, 13, 13, 7),
        "alive": (2, n_envs, n_agents),
        "reward": (2, n_envs, n_agents),
        "done": (2, n_envs, n_agents),
        "phi_next": (2, n_envs, n_agents),
        "counts": (2, n_envs),          # alive agents per team after the step, before any reset
    }
    if return_state:
        specs["state"] = (n_envs, map_size, map_size, 7)
    return specs


def _as_arrays(raw: dict, specs: dict) -> dict:
    return {k: np.frombuffer(raw[k], dtype=np.float32).reshape(shape) for k, shape in specs.items()}


def _env_slice(arrays: dict, i: int) -> dict:
    return {k: (a[:, i] if k in _TEAM_KEYS else a[i]) for k, a in arrays.items()}


class _EnvRunner:
    """One environment writing its outputs into numpy views (team 0 = red, 1 = blue)."""

    def __init__(self, setting, seed, reward_args, max_cycles, views):
        self.env = bz.parallel_env(setting, max_cycles=max_cycles, seed=seed, **(reward_args or {}))
        self.names = (team_names(self.env, "red"), team_names(self.env, "blue"))
        self.seed, self.v, self.started = seed, views, False

    def _write_obs(self, obs):
        live = set(self.env.agents)
        for t in (0, 1):
            o, a = self.v["obs"][t], self.v["alive"][t]
            o[:] = 0.0
            a[:] = 0.0
            for i, n in enumerate(self.names[t]):
                if n in live:
                    o[i] = obs[n]
                    a[i] = 1.0
        if "state" in self.v:
            self.v["state"][:] = self.env.state()

    def reset(self, seed=None):
        if seed is None and not self.started:
            seed = self.seed
        self.started = True
        obs, _ = self.env.reset(seed=seed)
        for k in ("reward", "done", "phi_next"):
            self.v[k][:] = 0.0
        self.v["counts"][:] = self.env.alive_counts()
        self._write_obs(obs)

    def step(self, actions: np.ndarray):
        alive = self.v["alive"]
        act = {}
        for t in (0, 1):
            for i, n in enumerate(self.names[t]):
                if alive[t, i] > 0:
                    act[n] = int(actions[t, i])
        nxt, rew, terms, truncs, _ = self.env.step(act)
        for t in (0, 1):
            r, d, phi = self.v["reward"][t], self.v["done"][t], self.v["phi_next"][t]
            for i, n in enumerate(self.names[t]):
                term = bool(terms.get(n, False))
                r[i] = rew.get(n, 0.0)
                d[i] = float(term or truncs.get(n, False))
                phi[i] = float(nxt[n][..., ENEMY].sum()) if (n in nxt and not term) else 0.0
        self.v["counts"][:] = self.env.alive_counts()
        finished = not self.env.agents
        stats = None
        if finished:
            stats = self.env.get_stats()
            nxt, _ = self.env.reset()
        self._write_obs(nxt)
        return finished, stats


def _vec_worker(conn, raw, specs, idx, setting, seed, reward_args, max_cycles):
    try:
        runner = _EnvRunner(setting, seed, reward_args, max_cycles,
                            _env_slice(_as_arrays(raw, specs), idx))
        conn.send(("ok", None))
        while True:
            cmd, data = conn.recv()
            if cmd == "step":
                conn.send(("ok", runner.step(data)))
            elif cmd == "reset":
                runner.reset(data)
                conn.send(("ok", None))
            elif cmd == "close":
                break
    except (EOFError, KeyboardInterrupt):
        pass
    except Exception:
        try:
            conn.send(("error", traceback.format_exc()))
        except Exception:
            pass
    finally:
        conn.close()


def _fork_or_spawn() -> str:
    return "fork" if "fork" in mp.get_all_start_methods() else "spawn"


class ParallelBattleEnv:
    """n_envs Battle-Zones environments stepped together, one worker process each.

    step(red_actions, blue_actions), both (K, 81) ints, returns a dict of copies:
        x, m            red observations (K,81,13,13,7) and alive mask (K,81) - after the step
        xb, mb          the same for blue (already mirrored by the environment)
        reward, reward_blue      raw per-agent rewards of this step (K,81)
        done, done_blue          1 if that agent terminated or was truncated at this step
        phi_next, phi_next_blue  visible enemies in the agent's next observation (0 if dead):
                                 the potential of the kit's shaping term
        alive_counts (K,2)       [red, blue] agents alive after this step (before any reset):
                                 differences give the kills and deaths of the step
        finished (K,) bool       the episode of env k ended; env k was reset and x[k] is the
                                 first observation of the next episode
        stats (K,) list          env.get_stats() of the finished episode, else None
        state (K,45,45,7)        red-centric global state, only if return_state=True
    Env k gets seed `seed + 1000*k` at its first reset; later resets continue its own random
    stream, exactly like the kit's training loop. processes=False runs everything in this
    process (same interface; useful on Windows or for debugging).
    """

    def __init__(self, setting: str = "hard", n_envs: int = 4, seed: int = 0,
                 reward_args: Optional[dict] = None, max_cycles: int = 500,
                 return_state: bool = False, processes: bool = True,
                 start_method: Optional[str] = None):
        probe = bz.parallel_env(setting, max_cycles=max_cycles)
        self.red_names, self.blue_names = team_names(probe, "red"), team_names(probe, "blue")
        map_size = probe.map_size
        probe.close()
        self.n_envs, self.n_agents = n_envs, len(self.red_names)
        self.seeds = [seed + 1000 * k for k in range(n_envs)]
        self.processes = processes
        specs = _array_specs(n_envs, self.n_agents, map_size, return_state)
        args = (setting, reward_args or {}, max_cycles)
        self._closed = False
        if processes:
            ctx = mp.get_context(start_method or _fork_or_spawn())
            raw = {k: ctx.RawArray("f", int(np.prod(shape))) for k, shape in specs.items()}
            self._arrays = _as_arrays(raw, specs)
            self._conns, self._procs = [], []
            for k in range(n_envs):
                parent, child = ctx.Pipe()
                p = ctx.Process(target=_vec_worker, daemon=True,
                                args=(child, raw, specs, k, setting, self.seeds[k], *args[1:]))
                p.start()
                child.close()
                self._conns.append(parent)
                self._procs.append(p)
            for c in self._conns:
                self._recv(c)
        else:
            self._arrays = {k: np.zeros(shape, np.float32) for k, shape in specs.items()}
            self._runners = [_EnvRunner(setting, self.seeds[k], reward_args, max_cycles,
                                        _env_slice(self._arrays, k)) for k in range(n_envs)]

    @staticmethod
    def _recv(conn):
        tag, data = conn.recv()
        if tag == "error":
            raise RuntimeError("worker failed:\n" + data)
        return data

    def reset(self, seeds: Optional[Sequence[Optional[int]]] = None) -> dict:
        seeds = list(seeds) if seeds is not None else [None] * self.n_envs
        if self.processes:
            for c, s in zip(self._conns, seeds):
                c.send(("reset", s))
            for c in self._conns:
                self._recv(c)
        else:
            for r, s in zip(self._runners, seeds):
                r.reset(s)
        return self._pack(np.zeros(self.n_envs, bool), [None] * self.n_envs)

    def reset_one(self, k: int, seed: Optional[int] = None) -> dict:
        """Reset env k only, e.g. to start an evaluation episode on a chosen seed. Returns the
        same dict as reset() (finished all False); read the previous step's stats before."""
        if self.processes:
            self._conns[k].send(("reset", seed))
            self._recv(self._conns[k])
        else:
            self._runners[k].reset(seed)
        return self._pack(np.zeros(self.n_envs, bool), [None] * self.n_envs)

    def step(self, red_actions, blue_actions) -> dict:
        acts = np.stack([np.asarray(red_actions, np.int64).reshape(self.n_envs, -1),
                         np.asarray(blue_actions, np.int64).reshape(self.n_envs, -1)], axis=1)
        if self.processes:
            for c, a in zip(self._conns, acts):
                c.send(("step", a))
            results = [self._recv(c) for c in self._conns]
        else:
            results = [r.step(a) for r, a in zip(self._runners, acts)]
        return self._pack(np.array([f for f, _ in results], bool), [s for _, s in results])

    def _pack(self, finished, stats) -> dict:
        a = self._arrays
        out = dict(x=a["obs"][0].copy(), m=a["alive"][0].copy(),
                   xb=a["obs"][1].copy(), mb=a["alive"][1].copy(),
                   reward=a["reward"][0].copy(), reward_blue=a["reward"][1].copy(),
                   done=a["done"][0].copy(), done_blue=a["done"][1].copy(),
                   phi_next=a["phi_next"][0].copy(), phi_next_blue=a["phi_next"][1].copy(),
                   alive_counts=a["counts"].T.copy(), finished=finished, stats=stats)
        if "state" in a:
            out["state"] = a["state"].copy()
        return out

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self.processes:
            for c in self._conns:
                try:
                    c.send(("close", None))
                    c.close()
                except (BrokenPipeError, OSError):
                    pass
            for p in self._procs:
                p.join(timeout=5)
                if p.is_alive():
                    p.terminate()
        else:
            for r in self._runners:
                r.env.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# =============================================================================================
# 5. Evaluation and the Subtask-B score
# =============================================================================================
def play_episode(env, red: Policy, blue: Policy, seed: int) -> dict:
    """Same game loop as the kit's run_episode (without recording)."""
    obs, _ = env.reset(seed=seed)
    R, B = team_names(env, "red"), team_names(env, "blue")
    while env.agents:
        live = set(env.agents)
        xr, mr = stack_obs(obs, R, live)
        xb, mb = stack_obs(obs, B, live)
        ar, ab = red.act(xr), blue.act(xb)
        actions = {n: int(a) for n, a, m in zip(R, ar, mr) if m}
        actions.update({n: int(a) for n, a, m in zip(B, ab, mb) if m})
        obs, *_ = env.step(actions)
    return env.get_stats()


def sb_term(metrics: dict) -> float:
    """One baseline's term of S_B: 0.8 (W + 0.5 D) + 0.2 (k - d + 100) / 200, in [0, 1]."""
    return (0.8 * (metrics["win"] + 0.5 * metrics["draw"])
            + 0.2 * (metrics["kill_pct"] - metrics["death_pct"] + 100.0) / 200.0)


def episode_terms(episodes: Sequence[dict]) -> np.ndarray:
    """Per-episode S_B term; its mean equals sb_term(summarize(episodes))."""
    out = []
    for e in episodes:
        w, d = float(e["winner"] == "red"), float(e["winner"] == "draw")
        k, dd = 100.0 * e["red_kills"] / e["n_blue"], 100.0 * e["red_deaths"] / e["n_red"]
        out.append(0.8 * (w + 0.5 * d) + 0.2 * (k - dd + 100.0) / 200.0)
    return np.asarray(out, dtype=np.float64)


def summarize(episodes: Sequence[dict]) -> dict:
    """Same metrics as the kit's evaluate(), plus the S_B term."""
    E = len(episodes)
    n_red, n_blue = episodes[0]["n_red"], episodes[0]["n_blue"]
    kills = sum(e["red_kills"] for e in episodes)
    deaths = sum(e["red_deaths"] for e in episodes)
    m = dict(
        episodes=E,
        win=float(np.mean([e["winner"] == "red" for e in episodes])),
        draw=float(np.mean([e["winner"] == "draw" for e in episodes])),
        loss=float(np.mean([e["winner"] == "blue" for e in episodes])),
        kill_pct=100.0 * kills / (n_blue * E),
        death_pct=100.0 * deaths / (n_red * E),
        kd_ratio=kills / max(1, deaths),
        mean_len=float(np.mean([e["frames"] for e in episodes])),
    )
    m["sb_term"] = sb_term(m)
    return m


def bootstrap_ci(term_groups: Sequence[Sequence[float]], n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 0) -> Tuple[float, float]:
    """Percentile CI of mean_b(mean of group b), resampling episodes inside each group."""
    rng = np.random.default_rng(seed)
    groups = [np.asarray(g, dtype=np.float64) for g in term_groups if len(g)]
    if not groups:
        return float("nan"), float("nan")
    boots = np.zeros(n_boot)
    for g in groups:
        boots += g[rng.integers(0, len(g), size=(n_boot, len(g)))].mean(1)
    boots /= len(groups)
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def validation_seeds(n: int, base: int = 31_415_000) -> List[int]:
    seeds = [base + k for k in range(n)]
    official = set(range(EVAL_SEED, EVAL_SEED + 50))
    if official.intersection(seeds):
        raise ValueError("validation seeds overlap the official evaluation seeds")
    return seeds


# -- parallel matchups -----------------------------------------------------------------------
_MODULES: Dict[tuple, torch.jit.ScriptModule] = {}
_EVAL_ENVS: Dict[tuple, object] = {}


def build_policy(spec: dict, device="cpu", seed: Optional[int] = None) -> Policy:
    """Policy from a picklable spec:
        {'kind': 'torchscript', 'path': ..., 'temperature': 1.0, 'mask': False, 'vflip': False}
        {'kind': 'heuristic', 'mode': 'aggressive' | 'hold' | 'zone', 'noise': 0.0, 'target': 'lowest'}
        {'kind': 'random', 'masked': False}
    """
    kind = spec["kind"]
    if kind == "torchscript":
        path = os.path.abspath(spec["path"])
        key = (path, os.path.getmtime(path), str(device))
        if key not in _MODULES:
            _MODULES[key] = load_torchscript(path, device)
        pol: Policy = LogitsPolicy(_MODULES[key], device=device,
                                   temperature=spec.get("temperature", 1.0),
                                   mask=spec.get("mask", False), seed=seed)
    elif kind == "heuristic":
        kw = {k: v for k, v in spec.items() if k not in ("kind", "mode", "vflip")}
        pol = HeuristicPolicy(spec.get("mode", "aggressive"), seed=seed, **kw)
    elif kind == "random":
        pol = RandomPolicy(seed=seed, masked=spec.get("masked", False))
    else:
        raise ValueError(f"unknown policy kind {kind!r}")
    return VFlipPolicy(pol) if spec.get("vflip") else pol


def _eval_chunk(task):
    red_spec, blue_spec, setting, seeds, max_cycles, threads = task
    if threads:
        torch.set_num_threads(threads)
    key = (setting, max_cycles)
    if key not in _EVAL_ENVS:
        _EVAL_ENVS[key] = bz.parallel_env(setting, max_cycles=max_cycles)
    env = _EVAL_ENVS[key]
    red, blue = build_policy(red_spec), build_policy(blue_spec)
    out = []
    for s in seeds:
        red.reseed(s)                 # each episode is reproducible on its own,
        blue.reseed(s + 1_000_003)    # whatever the number of workers
        out.append((s, play_episode(env, red, blue, s)))
    return out


def _eval_start_method() -> str:
    # spawn is safe after CUDA/OpenMP were used, but needs this file to be importable
    importable = __name__ != "__main__" and os.path.isfile(globals().get("__file__", ""))
    return "spawn" if importable else _fork_or_spawn()


def run_matchups(jobs: Dict[str, Tuple[dict, dict]], setting: str, seeds: Sequence[int],
                 n_workers: Optional[int] = None, chunk: int = 5, max_cycles: int = 500,
                 start_method: Optional[str] = None, verbose: bool = True) -> Dict[str, List[dict]]:
    """Play every job {key: (red_spec, blue_spec)} on the given seeds, in parallel.

    Returns {key: [env.get_stats() per seed, in seed order]}. n_workers=0 runs in this
    process. Results do not depend on n_workers or chunk.
    """
    if n_workers is None:
        n_workers = os.cpu_count() or 1
    seeds = list(seeds)
    tasks = [(key, (red, blue, setting, seeds[i:i + chunk], max_cycles, 1 if n_workers else 0))
             for key, (red, blue) in jobs.items() for i in range(0, len(seeds), chunk)]
    found: Dict[str, Dict[int, dict]] = {k: {} for k in jobs}
    t0 = time.monotonic()

    def collect(key, out):
        for s, st in out:
            found[key][s] = st
        if verbose and len(found[key]) == len(seeds):
            m = summarize([found[key][s] for s in seeds])
            print(f"  {key:<24} win {100*m['win']:5.1f}% draw {100*m['draw']:5.1f}% "
                  f"kill {m['kill_pct']:5.1f}% death {m['death_pct']:5.1f}% "
                  f"term {m['sb_term']:.3f}  ({time.monotonic()-t0:.0f}s)")

    if n_workers == 0:
        for key, task in tasks:
            collect(key, _eval_chunk(task))
    else:
        ctx = mp.get_context(start_method or _eval_start_method())
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            futures = {ex.submit(_eval_chunk, task): key for key, task in tasks}
            for fut in as_completed(futures):
                collect(futures[fut], fut.result())
    return {k: [found[k][s] for s in seeds] for k in jobs}


# =============================================================================================
# Self test
# =============================================================================================
def self_test(setting: str = "hard", n_envs: int = 2, steps: int = 30) -> None:
    """Quick checks of the mask, flips, heuristics, league, one game and the parallel env."""
    rng = np.random.default_rng(0)
    obs = (rng.random((16, 13, 13, 7)) > 0.8).astype(np.float32)
    m_np = action_mask_np(obs)
    m_t = ActionMask()(torch.as_tensor(obs)).numpy()
    assert m_np.shape == (16, N_ACTIONS) and np.array_equal(m_np, m_t), "numpy/torch masks differ"
    assert m_np[:, STAY].all()
    assert np.array_equal(VFLIP_ACTION[VFLIP_ACTION], np.arange(N_ACTIONS))
    for mode in HeuristicPolicy.MODES:
        for nz in (0.0, 0.5):
            a = HeuristicPolicy(mode, seed=0, noise=nz).act(obs)
            assert m_np[np.arange(len(obs)), a].all(), f"heuristic {mode} chose an illegal action"
    a = RandomPolicy(seed=0, masked=True).act(obs)
    assert m_np[np.arange(len(obs)), a].all()

    league = League(seed=0, pfsp="hard")
    league.add("h", HeuristicPolicy("aggressive", seed=0), kind="heuristic")
    league.add_snapshot(nn.Sequential(nn.Flatten(), nn.Linear(13 * 13 * 7, N_ACTIONS)))
    for _ in range(5):
        name, pol = league.sample()
        assert pol.act(obs).shape == (16,)
        league.report(name, {"winner": "red"})
    assert abs(sum(league.probabilities().values()) - 1) < 1e-9
    try:                                              # the base policy is refused for training
        make_league("base_policy_hard.pt")
        raise AssertionError("make_league accepted a base policy")
    except ValueError:
        pass
    assert all(m.kind != "base" for m in make_league(seed=0).members.values())

    env = bz.parallel_env(setting)
    st = play_episode(env, HeuristicPolicy("aggressive", seed=1), RandomPolicy(seed=2), seed=0)
    print("aggressive heuristic vs random:", {k: st[k] for k in ("winner", "red_kills", "red_deaths", "frames")})

    with ParallelBattleEnv(setting, n_envs=n_envs, seed=0, processes=True) as venv:
        out = venv.reset()
        assert out["x"].shape == (n_envs, venv.n_agents, 13, 13, 7)
        pol = HeuristicPolicy("aggressive", seed=3)
        for _ in range(steps):
            ar = np.stack([pol.act(x) for x in out["x"]])
            ab = np.stack([pol.act(x) for x in out["xb"]])
            out = venv.step(ar, ab)
    print("self_test OK")


if __name__ == "__main__":
    self_test()
