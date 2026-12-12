"""Tactical MAPPO local training heuristics (v12-v26): CommanderPolicy, BlitzPolicy,
CrescentPolicy, LanchesterPolicy, BastionPolicy, CautiousCommanderPolicy, plus
VFLIP_ACTION, HFLIP_ACTION, and action_mask_np (strictly 13x13x7 local observations)."""

import numpy as np
import battle_zones as bz

class Policy:
    def act(self, obs): raise NotImplementedError
    def reseed(self, seed): pass

from typing import Optional

from battle_zones.env import ATTACK_OFFSETS, MOVE_OFFSETS, VIEW_RADIUS

# Strong local heuristics & exact vertical-flip geometry adapted from NTT1602/RL bz_league.py (strictly local 13x13x7 obs)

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
    """Action index after mirroring offset (dx, dy) -> (fx*dx, fy*dy)."""
    table = []
    for i in range(N_ACTIONS):
        offsets, base = (MOVE_OFFSETS, 0) if i < N_MOVES else (ATTACK_OFFSETS, N_MOVES)
        dx, dy = offsets[i - base]
        table.append(offsets.index((fx * dx, fy * dy)) + base)
    return np.asarray(table, dtype=np.int64)


VFLIP_ACTION = _flip_table(1, -1)             # exact vertical symmetry (up <-> down)
HFLIP_ACTION = _flip_table(-1, 1)             # left <-> right (matches bz.MIRROR_ACTION)


def action_mask_np(obs: np.ndarray) -> np.ndarray:
    """Legal actions from the agent's own observation: (N,13,13,7) -> bool (N,21).

    Move k is legal when its target cell holds no wall, team mate or enemy (stay is always
    legal). Attack k is legal when an enemy stands on that neighbouring cell.
    """
    obs = np.asarray(obs)
    tgt = obs[:, MOVE_ROWS, MOVE_COLS, :]                                    # (N, 13, 7)
    move_ok = (tgt[..., OBSTACLE] <= 0) & (tgt[..., MY_TEAM] <= 0) & (tgt[..., ENEMY] <= 0)
    move_ok[:, STAY] = True
    attack_ok = obs[:, ATTACK_ROWS, ATTACK_COLS, ENEMY] > 0                  # (N, 8)
    return np.concatenate([move_ok, attack_ok], axis=1)


_GY, _GX = np.mgrid[-CENTER:CENTER + 1, -CENTER:CENTER + 1]     # (dy, dx) of every obs cell
_GY_F32 = _GY.ravel().astype(np.float32)
_GX_F32 = _GX.ravel().astype(np.float32)
_GD2 = (_GY ** 2 + _GX ** 2).astype(np.float32)
_MDY, _MDX = _MOVE[:, 1].astype(np.float32), _MOVE[:, 0].astype(np.float32)
_STEP_LEN = np.abs(_MDX) + np.abs(_MDY)
_INF32 = np.float32(np.inf)


def _nearest_cell(cells: np.ndarray, rng: Optional[np.random.Generator] = None):
    """cells (N,13,13) bool -> found (N,), dy (N,), dx (N,) of the nearest True cell."""
    n = cells.shape[0]
    if rng is None:
        dist = _GD2
    else:
        dist = _GD2 + np.float32(1e-3) * rng.random((n,) + _GD2.shape, dtype=np.float32)
    d2 = np.where(cells, dist, _INF32).reshape(n, -1)
    idx = d2.argmin(1)
    found = np.isfinite(d2[np.arange(n), idx])
    return found, _GY_F32[idx], _GX_F32[idx]


def _count8(grid: np.ndarray) -> np.ndarray:
    """(N,13,13) -> number of True cells in the 8-neighbourhood of every cell."""
    g = np.pad(grid.astype(np.float32), ((0, 0), (1, 1), (1, 1)))
    h, w = grid.shape[1:]
    out = np.zeros(grid.shape, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                out += g[:, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return out


class CommanderPolicy(Policy):
    """Focus-fire scripted heuristic: allocate attacks by local ally position to avoid overkill
    and spread movement towards uncovered enemies."""

    hit_size = np.float32(0.2)
    target_rows = ATTACK_ROWS[:, None] + _ATTACK[None, :, 1]
    target_cols = ATTACK_COLS[:, None] + _ATTACK[None, :, 0]
    reverse_slots = np.array([ATTACK_OFFSETS.index((-dx, -dy)) for dx, dy in ATTACK_OFFSETS])
    earlier_slots = np.arange(len(ATTACK_OFFSETS))[None, :] < reverse_slots[:, None]

    def __init__(self, seed: Optional[int] = None, noise: float = 0.0):
        self.noise = float(noise)
        self.reseed(seed)

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)

    def act(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        if not len(obs):
            return np.zeros(0, np.int64)
        legal = action_mask_np(obs)
        actions = self._act_with_legal(obs, legal)
        if self.noise > 0.0:
            pick = self.rng.random(len(actions), dtype=np.float32) < self.noise
            if pick.any():
                scores = self.rng.random((int(pick.sum()), N_ACTIONS), dtype=np.float32)
                scores[~legal[pick]] = -1.0
                actions[pick] = scores.argmax(1)
        return actions

    def _attack_indices(self, obs, attack_ok, jitter):
        hp = obs[:, ATTACK_ROWS, ATTACK_COLS, ENEMY_HP]
        hits_needed = np.maximum(np.float32(1.0), np.ceil(hp / self.hit_size - np.float32(1e-3)))
        allies = obs[:, self.target_rows, self.target_cols, MY_TEAM] > 0
        support = allies.sum(axis=-1).astype(np.float32)
        rank = (allies & self.earlier_slots).sum(axis=-1)
        assigned = attack_ok & (rank < hits_needed)
        cost = np.float32(10.0) * hits_needed - np.minimum(support, hits_needed)
        cost += np.where(support >= hits_needed, np.float32(0.0), np.float32(100.0))
        focused = np.where(assigned, cost + jitter, _INF32).argmin(axis=1)
        fallback = np.where(attack_ok, hp + jitter, _INF32).argmin(axis=1)
        return np.where(assigned.any(axis=1), focused, fallback)

    def _advance_targets(self, obs):
        enemies = obs[..., ENEMY] > 0
        seen, dy, dx = _nearest_cell(enemies, self.rng)
        dy, dx = np.where(seen, dy, np.float32(0.0)), np.where(seen, dx, np.float32(2.0 * CENTER))
        allies = np.pad(obs[..., MY_TEAM] > 0, ((0, 0), (1, 1), (1, 1)))
        support = sum(
            allies[:, 1 + row:1 + row + 2 * CENTER + 1, 1 + col:1 + col + 2 * CENTER + 1]
            for col, row in ATTACK_OFFSETS
        ).astype(np.float32)
        need = enemies & (support < np.ceil(obs[..., ENEMY_HP] / self.hit_size - np.float32(1e-3)))
        score = np.where(need, np.float32(100.0) * support + _GD2, _INF32)
        score = score + np.float32(1e-3) * self.rng.random(score.shape, dtype=np.float32)
        best = score.reshape(len(obs), -1).argmin(axis=1)
        found = np.isfinite(score.reshape(len(obs), -1)[np.arange(len(obs)), best])
        return np.where(found, _GY_F32[best], dy), np.where(found, _GX_F32[best], dx)

    def _act_with_legal(self, obs, legal):
        jitter = np.float32(1e-3) * self.rng.random((len(obs), N_ACTIONS), dtype=np.float32)
        attack_ok = legal[:, N_MOVES:]
        attacks = N_MOVES + self._attack_indices(obs, attack_ok, jitter[:, N_MOVES:])
        dy, dx = self._advance_targets(obs)
        travel = (dy[:, None] - _MDY) ** 2 + (dx[:, None] - _MDX) ** 2
        moves = np.where(legal[:, :N_MOVES], travel + jitter[:, :N_MOVES], _INF32).argmin(axis=1)
        return np.where(attack_ok.any(axis=1), attacks, moves)


class BlitzPolicy(CommanderPolicy):
    """High-speed 2-cell pincer-rush + rear wrap-around with exact focus fire (NTT1602/RL f4f5f6f)."""

    def _act_with_legal(self, obs, legal):
        jitter = np.float32(1e-3) * self.rng.random((len(obs), N_ACTIONS), dtype=np.float32)
        attack_ok = legal[:, N_MOVES:]
        attacking = attack_ok.any(axis=1)
        attacks = N_MOVES + self._attack_indices(obs, attack_ok, jitter[:, N_MOVES:])

        enemy_g = obs[..., ENEMY] > 0
        seen, ey, ex = _nearest_cell(enemy_g, self.rng)
        mates = (obs[..., MY_TEAM] > 0).copy()
        mates[:, CENTER, CENTER] = False
        above = (mates & (_GY[None] < 0)).sum(axis=(1, 2))
        below = (mates & (_GY[None] > 0)).sum(axis=(1, 2))
        my_hp = obs[:, CENTER, CENTER, MY_HP]
        red_d = (obs[:, MOVE_ROWS, MOVE_COLS, RED_ZONE] > 0).astype(np.float32)

        wing = np.where(above > below + 2, np.float32(1.0),
                        np.where(below > above + 2, np.float32(-1.0), np.float32(0.0)))
        wrap = seen & (my_hp >= np.float32(0.4)) & (wing != 0.0) & ((ey ** 2 + ex ** 2) <= np.float32(25.0))
        ty = np.where(wrap, ey + wing * np.float32(2.5), np.where(seen, ey, wing * np.float32(2.0)))
        tx = np.where(wrap, ex + np.float32(3.0), np.where(seen, ex + np.float32(1.0), np.float32(2.0 * CENTER)))
        extra = np.where(_STEP_LEN[None, :] < np.float32(2.0), np.float32(1.5), np.float32(0.0)) + np.float32(1.5) * red_d
        travel = (ty[:, None] - _MDY) ** 2 + (tx[:, None] - _MDX) ** 2 + extra
        moves = np.where(legal[:, :N_MOVES], travel + jitter[:, :N_MOVES], _INF32).argmin(axis=1)
        return np.where(attacking, attacks, moves)


class CrescentPolicy(CommanderPolicy):
    """Line-abreast + flanking wrap heuristic: advances as a cohesive line before contact
    and wraps outer wings around the enemy flank during engagement."""

    line_slack = np.float32(2.0)
    flank = np.float32(2.0)

    def _act_with_legal(self, obs, legal):
        jitter = np.float32(1e-3) * self.rng.random((len(obs), N_ACTIONS), dtype=np.float32)
        attack_ok = legal[:, N_MOVES:]
        attacking = attack_ok.any(axis=1)
        attacks = N_MOVES + self._attack_indices(obs, attack_ok, jitter[:, N_MOVES:])

        team = obs[..., MY_TEAM] > 0
        mates = team.copy()
        mates[:, CENTER, CENTER] = False
        n_mates = mates.sum(axis=(1, 2)).astype(np.float32)
        mdx = (mates * _GX[None]).sum(axis=(1, 2)).astype(np.float32) / np.maximum(n_mates, np.float32(1.0))
        above = (mates & (_GY[None] < 0)).sum(axis=(1, 2))
        below = (mates & (_GY[None] > 0)).sum(axis=(1, 2))
        seen, ey, ex = _nearest_cell(obs[..., ENEMY] > 0, self.rng)

        ahead = (n_mates >= 3) & (mdx < -self.line_slack)
        fill = np.where(above > below + 3, np.float32(2.0), np.where(below > above + 3, np.float32(-2.0), np.float32(0.0)))
        wing = np.where((above <= 1) & (below >= 3), np.float32(-1.0),
                        np.where((below <= 1) & (above >= 3), np.float32(1.0), np.float32(0.0)))
        ty = np.where(seen, ey + wing * self.flank, fill)
        tx = np.where(seen, ex + np.abs(wing), np.float32(2.0 * CENTER))
        stay_mask = (~seen & ahead) | (seen & (wing == 0) & ahead & ((ey ** 2 + ex ** 2) > np.float32(9.0)))

        travel = (ty[:, None] - _MDY) ** 2 + (tx[:, None] - _MDX) ** 2
        moves = np.where(legal[:, :N_MOVES], travel + jitter[:, :N_MOVES], _INF32).argmin(axis=1)
        actions = np.where(attacking, attacks, moves)
        actions[(~attacking) & stay_mask] = STAY
        return actions


class LanchesterPolicy(CommanderPolicy):
    """Cohesive formation heuristic: exact focus-fire, avoids outnumbered tiles, and pulls
    critically wounded units back when outnumbered without a kill-shot."""

    support_weight = np.float32(4.0)
    veto_cost = np.float32(1e3)
    last_stand_hp = np.float32(0.25)

    def _act_with_legal(self, obs, legal):
        jitter = np.float32(1e-3) * self.rng.random((len(obs), N_ACTIONS), dtype=np.float32)
        attack_ok = legal[:, N_MOVES:]
        attacking = attack_ok.any(axis=1)
        attacks = N_MOVES + self._attack_indices(obs, attack_ok, jitter[:, N_MOVES:])

        team = obs[..., MY_TEAM] > 0
        mates = team.copy()
        mates[:, CENTER, CENTER] = False
        enemy_g = obs[..., ENEMY] > 0
        enemy_d = _count8(enemy_g)[:, MOVE_ROWS, MOVE_COLS]
        mates_d = _count8(mates)[:, MOVE_ROWS, MOVE_COLS]
        red_d = (obs[:, MOVE_ROWS, MOVE_COLS, RED_ZONE] > 0).astype(np.float32)
        green_d = (obs[:, MOVE_ROWS, MOVE_COLS, GREEN_ZONE] > 0).astype(np.float32)

        seen, ey, ex = _nearest_cell(enemy_g, self.rng)
        ty = np.where(seen, ey, np.float32(0.0))
        tx = np.where(seen, ex, np.float32(2.0 * CENTER))
        extra = (
            self.support_weight * np.maximum(np.float32(0.0), enemy_d - mates_d)
            + self.veto_cost * ((enemy_d >= 2) & (mates_d < 2)).astype(np.float32)
            + np.float32(2.0) * red_d
        )
        travel = (ty[:, None] - _MDY) ** 2 + (tx[:, None] - _MDX) ** 2 + extra
        moves = np.where(legal[:, :N_MOVES], travel + jitter[:, :N_MOVES], _INF32).argmin(axis=1)
        actions = np.where(attacking, attacks, moves)

        n_adj = attack_ok.sum(axis=1).astype(np.float32)
        my_hp = obs[:, CENTER, CENTER, MY_HP]
        kill_shot = (attack_ok & (obs[:, ATTACK_ROWS, ATTACK_COLS, ENEMY_HP] <= self.hit_size + np.float32(1e-3))).any(axis=1)
        after = my_hp - self.hit_size * n_adj
        back = attacking & (n_adj >= 2) & (after > 0) & (after <= self.last_stand_hp) & ~kill_shot
        if back.any():
            rcost = (
                np.float32(10.0) * enemy_d - mates_d
                + np.float32(3.0) * red_d - np.float32(2.0) * green_d + _MDX[None]
            )
            rcost = np.where(legal[:, :N_MOVES], rcost + jitter[:, :N_MOVES], _INF32)
            actions[back] = rcost[back].argmin(axis=1)
        return actions


class BastionPolicy(CommanderPolicy):
    """Defensive green-zone & cohesive fortress heuristic: exact focus-fire, captures/holds
    nearby green tiles, heals wounded units out of melee, and avoids red/outnumbered tiles."""

    retreat_hp = np.float32(0.50)
    red_zone_cost = np.float32(6.0)
    support_weight = np.float32(3.0)

    def _act_with_legal(self, obs, legal):
        jitter = np.float32(1e-3) * self.rng.random((len(obs), N_ACTIONS), dtype=np.float32)
        attack_ok = legal[:, N_MOVES:]
        attacking = attack_ok.any(axis=1)
        attacks = N_MOVES + self._attack_indices(obs, attack_ok, jitter[:, N_MOVES:])

        team = obs[..., MY_TEAM] > 0
        mates = team.copy()
        mates[:, CENTER, CENTER] = False
        enemy_g = obs[..., ENEMY] > 0
        enemy_d = _count8(enemy_g)[:, MOVE_ROWS, MOVE_COLS]
        mates_d = _count8(mates)[:, MOVE_ROWS, MOVE_COLS]
        red_d = (obs[:, MOVE_ROWS, MOVE_COLS, RED_ZONE] > 0).astype(np.float32)
        green_d = obs[:, MOVE_ROWS, MOVE_COLS, GREEN_ZONE] > 0

        my_hp = obs[:, CENTER, CENTER, MY_HP]
        on_green = obs[:, CENTER, CENTER, GREEN_ZONE] > 0
        occupied = team | enemy_g | (obs[..., OBSTACLE] > 0)
        occupied[:, CENTER, CENTER] = False
        g_found, gy, gx = _nearest_cell((obs[..., GREEN_ZONE] > 0) & ~occupied, self.rng)
        seen, ey, ex = _nearest_cell(enemy_g, self.rng)

        d_enemy = np.where(seen, ey ** 2 + ex ** 2, _INF32)
        d_green = np.where(g_found, gy ** 2 + gx ** 2, _INF32)
        wounded = my_hp < self.retreat_hp
        heal_stay = wounded & on_green
        go_green = g_found & ((wounded & ~on_green) | (~on_green & (d_green < d_enemy)))

        ty = np.where(go_green, gy, np.where(seen, ey, np.float32(0.0)))
        tx = np.where(go_green, gx, np.where(seen, ex, np.float32(2.0 * CENTER)))
        extra = (
            self.red_zone_cost * red_d
            + self.support_weight * np.maximum(np.float32(0.0), enemy_d - mates_d)
            + np.where(on_green[:, None] & ~green_d & seen[:, None], np.float32(12.0), np.float32(0.0))
        )
        travel = (ty[:, None] - _MDY) ** 2 + (tx[:, None] - _MDX) ** 2 + extra
        moves = np.where(legal[:, :N_MOVES], travel + jitter[:, :N_MOVES], _INF32).argmin(axis=1)
        actions = np.where(attacking, attacks, moves)
        actions[(~attacking) & heal_stay] = STAY
        return actions


class CautiousCommanderPolicy(CommanderPolicy):
    """Defensive tactical heuristic: uses Commander focus-fire when enemies are visible,
    otherwise advances cautiously (~40%) or holds green zones."""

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


def make_heuristic(mode, seed, noise):
    if mode == 'commander':
        return CommanderPolicy(seed=seed, noise=noise)
    if mode == 'blitz':
        return BlitzPolicy(seed=seed, noise=noise)
    if mode == 'crescent':
        return CrescentPolicy(seed=seed, noise=noise)
    if mode == 'lanchester':
        return LanchesterPolicy(seed=seed, noise=noise)
    if mode == 'bastion':
        return BastionPolicy(seed=seed, noise=noise)
    if mode == 'cautious':
        return CautiousCommanderPolicy(seed=seed, noise=noise)
    raise ValueError(
        f"Unsupported heuristic mode {mode!r}; expected 'commander', 'blitz', 'crescent', 'lanchester', 'bastion', or 'cautious'"
    )
