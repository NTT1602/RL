"""Kaggle-calibrated Pure-RL Standard QMIX experiment runner (Hard setting).

Reproduces A_value_based_qmix_pure.ipynb faithfully at the exact Kaggle T4 step
budget (316,000 env-steps on Hard), with lossless uint8 (*250) replay storage
for 2x lower RAM, simultaneous online & Polyak-EMA target validation, and clean
ablation switches.

Course rules strictly enforced:
- 100% Pure Value-Based RL (zero BC/imitation/policy warmstart).
- base_policy is NEVER loaded or used here (reporting-only in eval_qmix.py).
- Held-out opponents (hedgehog, zoneeco) are NEVER used in training or validation.
- EVAL_SEED (2026_12_16) is NEVER used here.
"""
import copy
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
import warnings
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import battle_zones as bz
from battle_zones.env import ATTACK_OFFSETS, MOVE_OFFSETS, VIEW_RADIUS

warnings.filterwarnings("ignore", message=r".*torch\.jit.*", category=FutureWarning)

EVAL_SEED = 2026_12_16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

N_ACTIONS = int(bz.N_ACTIONS)
N_MOVES = len(MOVE_OFFSETS)
CENTER = int(VIEW_RADIUS)
STAY_ACTION = MOVE_OFFSETS.index((0, 0))
OBSTACLE, MY_TEAM, MY_HP, ENEMY, ENEMY_HP, RED_ZONE, GREEN_ZONE = range(7)

_MOVE_ARR = np.asarray(MOVE_OFFSETS, dtype=np.int64)
_ATTACK_ARR = np.asarray(ATTACK_OFFSETS, dtype=np.int64)
MOVE_ROWS = CENTER + _MOVE_ARR[:, 1]
MOVE_COLS = CENTER + _MOVE_ARR[:, 0]
ATTACK_ROWS = CENTER + _ATTACK_ARR[:, 1]
ATTACK_COLS = CENTER + _ATTACK_ARR[:, 0]


def _make_vflip_table():
    table = []
    for i in range(N_ACTIONS):
        offsets, base = (MOVE_OFFSETS, 0) if i < N_MOVES else (ATTACK_OFFSETS, N_MOVES)
        dx, dy = offsets[i - base]
        table.append(offsets.index((dx, -dy)) + base)
    return np.asarray(table, dtype=np.int64)


VFLIP_ACTION = _make_vflip_table()
assert np.array_equal(VFLIP_ACTION[VFLIP_ACTION], np.arange(N_ACTIONS))


def _make_hflip_table():
    table = []
    for i in range(N_ACTIONS):
        offsets, base = (MOVE_OFFSETS, 0) if i < N_MOVES else (ATTACK_OFFSETS, N_MOVES)
        dx, dy = offsets[i - base]
        table.append(offsets.index((-dx, dy)) + base)
    return np.asarray(table, dtype=np.int64)


HFLIP_ACTION = _make_hflip_table()
assert np.array_equal(HFLIP_ACTION[HFLIP_ACTION], np.arange(N_ACTIONS))


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def team_names(env, team: str):
    return [a for a in env.possible_agents if a.startswith(team)]


def stack_obs(obs_dict, names, live, shape=(13, 13, 7)):
    x = np.zeros((len(names),) + shape, dtype=np.float32)
    m = np.zeros(len(names), dtype=np.float32)
    for i, n in enumerate(names):
        if n in live:
            x[i] = obs_dict[n]
            m[i] = 1.0
    return x, m


def extract_global_state_np(state: np.ndarray, mr: np.ndarray, mb: np.ndarray, grid: int = 4) -> np.ndarray:
    st = np.asarray(state, dtype=np.float32)
    if st.ndim == 3:
        H, W, C = st.shape
        rs = np.linspace(0, H, grid + 1, dtype=np.int64)
        cs = np.linspace(0, W, grid + 1, dtype=np.int64)
        pooled = np.empty((grid, grid, C), dtype=np.float32)
        for i in range(grid):
            for j in range(grid):
                pooled[i, j] = st[rs[i]:rs[i + 1], cs[j]:cs[j + 1]].mean(axis=(0, 1))
        pooled = pooled.reshape(-1)
    else:
        pooled = st.reshape(-1)
    extra = np.array([float(mr.mean()), float(mb.mean())], dtype=np.float32)
    return np.concatenate([pooled, extra], axis=0).astype(np.float16)


def vflip_state_batch(state_t: torch.Tensor, grid: int = 4) -> torch.Tensor:
    """Vertically flip the grid*grid*C portion of global state while preserving [mr_mean, mb_mean]."""
    B, D = state_t.shape
    c = (D - 2) // (grid * grid)
    if c * grid * grid + 2 != D:
        return state_t
    grid_part = state_t[:, :-2].reshape(B, grid, grid, c).flip(dims=[1]).reshape(B, -1)
    return torch.cat([grid_part, state_t[:, -2:]], dim=-1)


def hflip_state_batch(state_t: torch.Tensor, grid: int = 4) -> torch.Tensor:
    """Horizontally flip the grid*grid*C portion of global state while preserving [mr_mean, mb_mean]."""
    B, D = state_t.shape
    c = (D - 2) // (grid * grid)
    if c * grid * grid + 2 != D:
        return state_t
    grid_part = state_t[:, :-2].reshape(B, grid, grid, c).flip(dims=[2]).reshape(B, -1)
    return torch.cat([grid_part, state_t[:, -2:]], dim=-1)


class ActionMask(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("move_rows", torch.as_tensor(MOVE_ROWS, dtype=torch.long))
        self.register_buffer("move_cols", torch.as_tensor(MOVE_COLS, dtype=torch.long))
        self.register_buffer("attack_rows", torch.as_tensor(ATTACK_ROWS, dtype=torch.long))
        self.register_buffer("attack_cols", torch.as_tensor(ATTACK_COLS, dtype=torch.long))
        stay = torch.zeros(N_MOVES, dtype=torch.bool)
        stay[STAY_ACTION] = True
        self.register_buffer("stay", stay)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        tgt = obs[:, self.move_rows, self.move_cols]
        blocked = (tgt[..., OBSTACLE] > 0) | (tgt[..., MY_TEAM] > 0) | (tgt[..., ENEMY] > 0)
        move_ok = (~blocked) | self.stay
        attack_ok = obs[:, self.attack_rows, self.attack_cols][..., ENEMY] > 0
        return torch.cat([move_ok, attack_ok], dim=1)


class Trunk(nn.Module):
    def __init__(self, channels: int = 32, hidden: int = 128):
        super().__init__()
        self.c1 = nn.Conv2d(7, channels, 3, padding=1)
        self.c2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.c3 = nn.Conv2d(channels, channels, 3, stride=2)
        self.fc = nn.Sequential(
            nn.Linear(channels * 6 * 6 + channels * 3 * 3, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.permute(0, 3, 1, 2).contiguous()
        h = F.relu(self.c2(F.relu(self.c1(x))))
        near = h[:, :, 5:8, 5:8].flatten(1)
        far = F.relu(self.c3(h)).flatten(1)
        return self.fc(torch.cat([far, near], dim=1))


class AgentQ(nn.Module):
    def __init__(self, channels: int = 32, hidden: int = 128):
        super().__init__()
        self.trunk = Trunk(channels=channels, hidden=hidden)
        self.val_head = nn.Linear(hidden, 1)
        self.adv_head = nn.Linear(hidden, N_ACTIONS)
        nn.init.orthogonal_(self.adv_head.weight, 0.01)
        nn.init.zeros_(self.adv_head.bias)
        self.mask = ActionMask()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.trunk(obs)
        v = self.val_head(h)
        a = self.adv_head(h)
        legal = self.mask(obs).float()
        mean_adv = (a * legal).sum(dim=-1, keepdim=True) / legal.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return v + (a - mean_adv)


class QMixer(nn.Module):
    def __init__(self, n_agents: int, state_dim: int, embed_dim: int = 32, hyper_hidden: int = 64):
        super().__init__()
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.embed_dim = embed_dim

        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, hyper_hidden),
            nn.ReLU(),
            nn.Linear(hyper_hidden, n_agents * embed_dim),
        )
        self.hyper_b1 = nn.Linear(state_dim, embed_dim)
        self.hyper_w_final = nn.Sequential(
            nn.Linear(state_dim, hyper_hidden),
            nn.ReLU(),
            nn.Linear(hyper_hidden, embed_dim),
        )
        self.V = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )

    def forward(self, agent_q: torch.Tensor, alive_mask: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        b_sz = agent_q.shape[0]
        q_in = ((agent_q * alive_mask) / float(self.n_agents)).unsqueeze(1)
        w1 = torch.abs(self.hyper_w1(state)).view(b_sz, self.n_agents, self.embed_dim)
        b1 = self.hyper_b1(state).view(b_sz, 1, self.embed_dim)
        hidden = F.elu(torch.bmm(q_in, w1) + b1)
        w_final = torch.abs(self.hyper_w_final(state)).view(b_sz, self.embed_dim, 1)
        v = self.V(state).view(b_sz, 1, 1)
        return (torch.bmm(hidden, w_final) + v).squeeze(-1).squeeze(-1)


class VDNMixer(nn.Module):
    def __init__(self, n_agents: int):
        super().__init__()
        self.n_agents = int(n_agents)

    def forward(self, agent_q: torch.Tensor, alive_mask: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return (agent_q * alive_mask).sum(dim=-1) / float(self.n_agents)


class QToLogits(nn.Module):
    def __init__(self, q_network: AgentQ, temperature: float = 0.0, greedy_logit: float = 25.0):
        super().__init__()
        self.q = q_network
        self.temperature = float(temperature)
        self.greedy_logit = float(greedy_logit)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        q_values = self.q(obs)
        legal = self.q.mask(obs)
        if self.temperature <= 0.0:
            q_masked = q_values.masked_fill(~legal, -1e9)
            greedy_action = q_masked.argmax(dim=-1)
            return F.one_hot(greedy_action, num_classes=N_ACTIONS).float() * self.greedy_logit
        return (q_values / self.temperature).masked_fill(~legal, -1e9)


def save_policy(model: AgentQ, path: str, temperature: float = 0.0) -> str:
    m_cpu = copy.deepcopy(model).eval().cpu()
    wrapper = QToLogits(m_cpu, temperature=temperature, greedy_logit=25.0).eval()
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, torch.zeros(2, 13, 13, 7))
    torch.jit.save(traced, path)
    return path


# ==============================================================================
# SCRIPTED OPPONENTS (TRAIN-ALLOWED ONLY: NO base_policy, NO hedgehog/zoneeco)
# ==============================================================================
_GY, _GX = np.mgrid[-CENTER:CENTER + 1, -CENTER:CENTER + 1]
_GD2 = (_GY ** 2 + _GX ** 2).astype(np.float64)
_MDY = _MOVE_ARR[:, 1].astype(np.float64)
_MDX = _MOVE_ARR[:, 0].astype(np.float64)

_HIT = 0.2
_NB_ROWS = ATTACK_ROWS[:, None] + _ATTACK_ARR[None, :, 1]
_NB_COLS = ATTACK_COLS[:, None] + _ATTACK_ARR[None, :, 0]
_OPPOSITE = np.asarray([ATTACK_OFFSETS.index((-dx, -dy)) for dx, dy in ATTACK_OFFSETS])
_BEFORE_ME = np.arange(8)[None, :] < _OPPOSITE[:, None]


def action_mask_np(obs: np.ndarray) -> np.ndarray:
    obs = np.asarray(obs)
    tgt = obs[:, MOVE_ROWS, MOVE_COLS, :]
    move_ok = (tgt[..., OBSTACLE] <= 0) & (tgt[..., MY_TEAM] <= 0) & (tgt[..., ENEMY] <= 0)
    move_ok[:, STAY_ACTION] = True
    att_ok = obs[:, ATTACK_ROWS, ATTACK_COLS, ENEMY] > 0
    return np.concatenate([move_ok, att_ok], axis=1)


def _nearest_cell(cells: np.ndarray, rng=None):
    n = cells.shape[0]
    dist = _GD2 if rng is None else _GD2 + 1e-3 * rng.random((n,) + _GD2.shape)
    d2 = np.where(cells, dist, np.inf).reshape(n, -1)
    idx = d2.argmin(1)
    found = np.isfinite(d2[np.arange(n), idx])
    return found, _GY.ravel()[idx].astype(np.float64), _GX.ravel()[idx].astype(np.float64)


def _count8(grid: np.ndarray) -> np.ndarray:
    g = np.pad(grid.astype(np.float32), ((0, 0), (1, 1), (1, 1)))
    h, w = grid.shape[1:]
    out = np.zeros(grid.shape, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                out += g[:, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return out


class RandomPolicy:
    def __init__(self, n_actions=N_ACTIONS, seed=None):
        self.n = n_actions
        self.rng = np.random.default_rng(seed)

    def act(self, obs):
        return self.rng.integers(0, self.n, size=len(obs))


class HeuristicPolicy:
    TRAIN_STRONG = ("commander", "crescent", "lanchester", "bastion", "blitz")

    def __init__(self, mode: str = "aggressive", seed=None, noise: float = 0.0, target=None):
        assert mode not in ("hedgehog", "zoneeco"), f"Held-out mode {mode} forbidden in training/val!"
        self.mode = mode
        self.noise = float(noise)
        self.focus = mode in self.TRAIN_STRONG
        self.target = ("highest" if mode in self.TRAIN_STRONG else "lowest") if target is None else target
        self.retreat_hp = 0.5
        self.red_zone_cost = 8.0
        self.line_slack = 2.0
        self.flank = 2.0
        self.support_weight = 4.0
        self.veto = 1e3
        self.rng = np.random.default_rng(seed)

    def _focus_attack(self, obs, legal, jitter, actions):
        enemy = legal[:, N_MOVES:]
        hp = obs[:, ATTACK_ROWS, ATTACK_COLS, ENEMY_HP]
        k = np.maximum(1.0, np.ceil(hp / _HIT - 1e-3))
        team = obs[..., MY_TEAM] > 0
        around = team[:, _NB_ROWS, _NB_COLS]
        a = around.sum(-1)
        rank = (around & _BEFORE_ME[None]).sum(-1)
        mine = enemy & (rank < k)
        key = np.where(a >= k, 0.0, 100.0) + 10.0 * k - np.minimum(a, k)
        j = jitter[:, N_MOVES:]
        pick = np.where(
            mine.any(1),
            np.where(mine, key + j, np.inf).argmin(1),
            np.where(enemy, -hp + j, np.inf).argmin(1),
        )
        attacking = enemy.any(1)
        actions[attacking] = N_MOVES + pick[attacking]
        return attacking

    def _focus_target(self, obs):
        n = len(obs)
        adj = _count8(obs[..., MY_TEAM] > 0)
        score = np.where(obs[..., ENEMY] > 0, _GD2 + 3.0 * adj + 1e-3 * self.rng.random((n,) + _GD2.shape), np.inf)
        idx = score.reshape(n, -1).argmin(1)
        found = np.isfinite(score.reshape(n, -1)[np.arange(n), idx])
        return found, _GY.ravel()[idx].astype(np.float64), _GX.ravel()[idx].astype(np.float64)

    def _move_to(self, legal, jitter, actions, free, ty, tx, extra=0.0):
        cost = (ty[:, None] - _MDY[None]) ** 2 + (tx[:, None] - _MDX[None]) ** 2 + extra
        cost = np.where(legal[:, :N_MOVES], cost + jitter[:, :N_MOVES], np.inf)
        actions[free] = cost[free].argmin(1)
        return actions

    def _act_core(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        n = len(obs)
        if n == 0:
            return np.zeros(0, dtype=np.int64)
        legal = action_mask_np(obs)
        jitter = self.rng.random((n, N_ACTIONS)) * 1e-3
        actions = np.full(n, STAY_ACTION, dtype=np.int64)

        if self.focus:
            attacking = self._focus_attack(obs, legal, jitter, actions)
        else:
            att_ok = legal[:, N_MOVES:]
            ehp = obs[:, ATTACK_ROWS, ATTACK_COLS, ENEMY_HP]
            key = ehp if self.target == "lowest" else (-ehp if self.target == "highest" else self.rng.random(ehp.shape))
            att_cost = np.where(att_ok, key + jitter[:, N_MOVES:], np.inf)
            attacking = att_ok.any(1)
            actions[attacking] = N_MOVES + att_cost[attacking].argmin(1)

        if self.mode == "hold":
            return actions

        free = ~attacking
        enemy_g = obs[..., ENEMY] > 0
        seen, ey, ex = _nearest_cell(enemy_g, self.rng)
        ty = np.where(seen, ey, 0.0)
        tx = np.where(seen, ex, 2.0 * CENTER)

        if self.mode in ("aggressive", "zone"):
            extra = 0.0
            if self.mode == "zone":
                my_hp = obs[:, CENTER, CENTER, MY_HP]
                on_green = obs[:, CENTER, CENTER, GREEN_ZONE] > 0
                occ = (obs[..., MY_TEAM] > 0) | enemy_g | (obs[..., OBSTACLE] > 0)
                occ[:, CENTER, CENTER] = False
                gf, gy, gx = _nearest_cell((obs[..., GREEN_ZONE] > 0) & ~occ, self.rng)
                wounded = free & (my_hp < self.retreat_hp)
                go_heal = wounded & ~on_green & gf
                ty = np.where(go_heal, gy, ty)
                tx = np.where(go_heal, gx, tx)
                free = free & ~(wounded & on_green)
                extra = self.red_zone_cost * (obs[:, MOVE_ROWS, MOVE_COLS, RED_ZONE] > 0)
            return self._move_to(legal, jitter, actions, free, ty, tx, extra)

        team = obs[..., MY_TEAM] > 0
        mates = team.copy()
        mates[:, CENTER, CENTER] = False
        enemy_d = _count8(enemy_g)[:, MOVE_ROWS, MOVE_COLS]
        mates_d = _count8(mates)[:, MOVE_ROWS, MOVE_COLS]
        red_d = (obs[:, MOVE_ROWS, MOVE_COLS, RED_ZONE] > 0).astype(np.float64)
        my_hp = obs[:, CENTER, CENTER, MY_HP]
        n_mates = mates.sum((1, 2)).astype(np.float64)
        mdx = (mates * _GX[None]).sum((1, 2)) / np.maximum(n_mates, 1.0)
        mdy = (mates * _GY[None]).sum((1, 2)) / np.maximum(n_mates, 1.0)
        above = (mates & (_GY[None] < 0)).sum((1, 2))
        below = (mates & (_GY[None] > 0)).sum((1, 2))
        ahead = (n_mates >= 3) & (mdx < -self.line_slack)

        extra = np.zeros((n, N_MOVES), dtype=np.float64)
        stay = np.zeros(n, dtype=bool)

        if self.mode == "commander":
            f, fy, fx = self._focus_target(obs)
            ty, tx = np.where(f, fy, ty), np.where(f, fx, tx)
        elif self.mode == "crescent":
            fill = np.where(above > below + 3, 2.0, np.where(below > above + 3, -2.0, 0.0))
            wing = np.where((above <= 1) & (below >= 3), -1.0, np.where((below <= 1) & (above >= 3), 1.0, 0.0))
            ty = np.where(seen, ey + wing * self.flank, fill)
            tx = np.where(seen, ex + np.abs(wing), 2.0 * CENTER)
            stay = (~seen & ahead) | (seen & (wing == 0) & ahead & (ey ** 2 + ex ** 2 > 9))
        elif self.mode == "lanchester":
            extra = (self.support_weight * np.maximum(0.0, enemy_d - mates_d)
                     + self.veto * ((enemy_d >= 2) & (mates_d < 2)) + 2.0 * red_d)
        elif self.mode == "bastion":
            d2 = np.where(seen, ey ** 2 + ex ** 2, np.inf)
            counter = free & seen & (d2 <= 9.0)
            f, fy, fx = self._focus_target(obs)
            ty = np.where(counter & f, fy, np.where(counter, ey, mdy))
            tx = np.where(counter & f, fx, np.where(counter, ex, np.minimum(mdx, 0.0)))
            stay = free & ~counter & ((n_mates >= 2) & (np.abs(mdx) <= 1.5) & (np.abs(mdy) <= 1.5))
            extra = 2.0 * red_d
        elif self.mode == "blitz":
            # High-speed 2-cell pincer-rush opponent (models Subtask B blitz-flankers; strictly local-obs)
            wing = np.where(above > below + 2, 1.0, np.where(below > above + 2, -1.0, 0.0))
            wrap = seen & (my_hp >= 0.4) & (wing != 0.0) & ((ey ** 2 + ex ** 2) <= 25.0)
            ty = np.where(wrap, ey + wing * 2.5, np.where(seen, ey, wing * 2.0))
            tx = np.where(wrap, ex + 3.0, np.where(seen, ex + 1.0, 2.0 * CENTER))
            # Prefer full-speed 2-cell dashes when closing distance
            step_len = np.abs(_MDX) + np.abs(_MDY)
            extra = np.where(step_len[None, :] < 2.0, 1.5, 0.0) + 1.5 * red_d

        self._move_to(legal, jitter, actions, free, ty, tx, extra)
        actions[free & stay] = STAY_ACTION
        return actions

    def act(self, obs):
        actions = self._act_core(obs)
        if self.noise > 0.0 and len(actions):
            pick = self.rng.random(len(actions)) < self.noise
            if pick.any():
                legal = action_mask_np(obs[pick])
                s = self.rng.random((int(pick.sum()), N_ACTIONS))
                s[~legal] = -1.0
                actions[pick] = s.argmax(1)
        return actions


class VFlipPolicy:
    def __init__(self, inner):
        self.inner = inner

    def act(self, obs):
        if len(obs) == 0:
            return np.zeros(0, dtype=np.int64)
        flipped = np.ascontiguousarray(np.asarray(obs)[:, ::-1])
        a = self.inner.act(flipped)
        return VFLIP_ACTION[np.asarray(a, dtype=np.int64)]


class SelfPlayPool:
    def __init__(self, model_cls, device=DEVICE, max_size=12, seed=900, live_mirror_prob=0.0):
        self.model_cls = model_cls
        self.device = device
        self.max_size = max_size
        self.live_mirror_prob = float(live_mirror_prob)
        self.rng = np.random.default_rng(seed)
        self.pool = []
        self.live_model = None
        self.active_model = None
        self.active_vflip = False

    def set_live_model(self, model):
        self.live_model = model

    def add_snapshot(self, online_model):
        snap = self.model_cls().to(self.device)
        snap.load_state_dict({k: v.detach().cpu().clone() for k, v in online_model.state_dict().items()})
        snap.eval()
        for p in snap.parameters():
            p.requires_grad_(False)
        self.pool.append(snap)
        if len(self.pool) > self.max_size:
            self.pool.pop(int(self.rng.integers(1, len(self.pool) - 1)))
        if self.active_model is None:
            self.active_model = snap

    def sample(self):
        self.active_vflip = bool(self.rng.random() < 0.5)
        if self.live_model is not None and self.live_mirror_prob > 0.0 and self.rng.random() < self.live_mirror_prob:
            self.active_model = self.live_model
            return self.active_model
        if not self.pool:
            self.active_model = self.live_model
            return self.active_model
        if len(self.pool) > 3 and self.rng.random() < 0.65:
            idx = int(self.rng.integers(len(self.pool) - 3, len(self.pool)))
        else:
            idx = int(self.rng.integers(0, len(self.pool)))
        self.active_model = self.pool[idx]
        return self.active_model

    @torch.no_grad()
    def act(self, obs):
        if len(obs) == 0:
            return np.zeros(0, dtype=np.int64)
        if self.active_model is None:
            return self.rng.integers(0, N_ACTIONS, size=len(obs))
        x_in = np.ascontiguousarray(np.asarray(obs)[:, ::-1]) if self.active_vflip else obs
        xt = torch.as_tensor(x_in, dtype=torch.float32, device=self.device)
        q = self.active_model(xt)
        legal = self.active_model.mask(xt)
        a = q.masked_fill(~legal, -1e9).argmax(dim=-1).cpu().numpy()
        rand_mask = self.rng.random(len(obs)) < 0.03
        if rand_mask.any():
            legal_np = legal.cpu().numpy()
            s = self.rng.random((int(rand_mask.sum()), N_ACTIONS))
            s[~legal_np[rand_mask]] = -1.0
            a[rand_mask] = s.argmax(axis=-1)
        if self.active_vflip:
            a = VFLIP_ACTION[a]
        return a


class GatedMappoPFSPLeague:
    def __init__(self, setting: str, model_cls, cfg: dict, seed: int = 900):
        self.setting = setting
        self.cfg = cfg
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.unlocked = False
        self.gate_step = None
        self.gate_progress = None
        self.recent_s0 = deque(maxlen=20)
        self.hist = {}
        self.cache = {}
        self.self_play = SelfPlayPool(
            model_cls, device=DEVICE, max_size=12, seed=seed + 100,
            live_mirror_prob=cfg.get("live_mirror_prob", 0.0),
        )
        self.rand_pol = RandomPolicy(seed=seed + 1)
        self.hold_pol = HeuristicPolicy("hold", seed=seed + 2)
        self.aggr05 = HeuristicPolicy("aggressive", seed=seed + 3, noise=0.5, target="highest")

    def _get_heur(self, mode: str, noise: float, vflip: bool = False):
        nz = round(float(noise), 2)
        key = (mode, nz, vflip)
        if key not in self.cache:
            h = HeuristicPolicy(
                mode,
                seed=self.seed + 200 + len(self.cache) * 7,
                noise=nz,
                target="highest" if (mode in HeuristicPolicy.TRAIN_STRONG or mode in ("aggressive", "zone")) else None,
            )
            self.cache[key] = VFlipPolicy(h) if vflip else h
        return self.cache[key]

    def _pfsp_weight(self, family: str, power: float = 1.5, floor: float = 0.08) -> float:
        h = self.hist.get(family)
        score = float(np.mean(h)) if h else 0.5
        return ((1.0 - score) ** power) + floor

    def add_snapshot(self, online_model):
        if self.cfg["use_self_play"]:
            self.self_play.add_snapshot(online_model)

    def sample(self, progress: float):
        if not self.unlocked:
            if self.rng.random() < 0.75:
                return "random", self.rand_pol
            return "aggr@0.5", self.aggr05

        p_curr = min(1.0, max(0.0, (progress - self.gate_progress) / max(1e-6, 1.0 - self.gate_progress)))

        u_rand = self.rng.random()
        p2_start = self.cfg.get("phase2_start_frac", None)
        if p2_start is not None and progress >= float(p2_start) and len(self.self_play.pool) > 0:
            if u_rand < float(self.cfg.get("phase2_sp_prob", 0.70)):
                self.self_play.sample()
                return "self_play", self.self_play
            if self.rng.random() < 0.15:
                return "random", self.rand_pol
            anchor_fams = ["commander", "crescent", "lanchester", "bastion", "blitz", "aggressive"]
            w_a = np.asarray([self._pfsp_weight(f, power=self.cfg["pfsp_power"]) for f in anchor_fams], dtype=np.float64)
            w_a /= max(1e-12, w_a.sum())
            fam = anchor_fams[int(self.rng.choice(len(anchor_fams), p=w_a))]
            return fam, self._get_heur(fam, 0.0, vflip=(self.rng.random() < 0.40))

        if u_rand < self.cfg["rand_share"]:
            return "random", self.rand_pol
        if u_rand < self.cfg["rand_share"] + self.cfg["hold_share"]:
            return "hold", self.hold_pol

        nz_zero = float(self.cfg["noise_zero_frac"])
        nz_mid = nz_zero * 0.5
        if p_curr < nz_mid:
            nz = 0.40 + (0.12 - 0.40) * (p_curr / max(1e-6, nz_mid))
        elif p_curr < nz_zero:
            nz = 0.12 * (1.0 - (p_curr - nz_mid) / max(1e-6, nz_zero - nz_mid))
        else:
            nz = 0.0

        families = ["aggressive", "commander", "bastion"]
        if self.cfg.get("use_blitz_opp", False):
            families.append("blitz")
        if self.setting == "hard" and self.cfg["use_zone_opp"]:
            families.append("zone")
        if p_curr >= self.cfg["cresc_start_frac"]:
            families.extend(["crescent", "lanchester"])
        if self.cfg["use_self_play"] and p_curr >= self.cfg.get("sp_start_frac", 0.30) and len(self.self_play.pool) > 0:
            families.append("self_play")

        fam_mult = {
            "aggressive": self.cfg["aggr_weight"],
            "zone": self.cfg["zone_weight"],
            "commander": self.cfg["cmd_weight"],
            "bastion": self.cfg["bast_weight"],
            "blitz": self.cfg.get("blitz_weight", 1.4),
            "crescent": self.cfg["cresc_weight"],
            "lanchester": self.cfg["lanch_weight"],
            "self_play": self.cfg["sp_weight"],
        }
        weights = [self._pfsp_weight(f, power=self.cfg["pfsp_power"]) * fam_mult.get(f, 1.0) for f in families]
        probs = np.asarray(weights, dtype=np.float64)
        probs /= max(1e-12, probs.sum())
        fam = families[int(self.rng.choice(len(families), p=probs))]

        if fam == "self_play":
            self.self_play.sample()
            return "self_play", self.self_play

        use_vf = (p_curr >= 0.25) and (self.rng.random() < 0.35)
        if fam in ("aggressive", "zone") and p_curr >= 0.25:
            fam_nz = 0.0 if (self.cfg["aggr_zero_noise"] and p_curr >= 0.40) else min(nz, 0.15)
        else:
            fam_nz = nz
        pol = self._get_heur(fam, fam_nz, vflip=use_vf)
        return fam, pol

    def report(self, family: str, stats: dict, env_steps: int, progress: float):
        w = stats["winner"]
        score = 1.0 if w == "red" else (0.5 if w == "draw" else 0.0)
        self.hist.setdefault(family, deque(maxlen=35)).append(score)

        if not self.unlocked:
            death_pct = 100.0 * stats["red_deaths"] / max(1, stats["n_red"])
            self.recent_s0.append((float(w == "red"), death_pct))
            passed = False
            reason = ""
            if env_steps >= self.cfg["gate_min_steps"] and len(self.recent_s0) >= 20:
                w20 = float(np.mean([x[0] for x in self.recent_s0]))
                d20 = float(np.mean([x[1] for x in self.recent_s0]))
                if w20 >= self.cfg["gate_win20"] and d20 <= self.cfg["gate_max_death20"]:
                    passed = True
                    reason = f"win20={w20:.2f}, death20={d20:.1f}%"
            if not passed and progress >= self.cfg["gate_fallback_frac"]:
                passed = True
                reason = f"fallback p={progress:.2f}"
            if passed:
                self.unlocked = True
                self.gate_step = env_steps
                self.gate_progress = progress
                print(f"[{self.setting} GATE OPEN] step={env_steps} ({reason}) -> Stage 1!", flush=True)


# ==============================================================================
# PARALLEL ENVS & LOSSLESS UINT8 (*250) REPLAY RING BUFFER
# ==============================================================================
def _qmix_env_worker(conn, setting, seed, reward_args, max_cycles, state_grid):
    env = bz.parallel_env(setting, max_cycles=max_cycles, seed=seed, **reward_args)
    R, B = team_names(env, "red"), team_names(env, "blue")

    def pack(obs):
        live = set(env.agents)
        xr, mr = stack_obs(obs, R, live)
        xb, mb = stack_obs(obs, B, live)
        st = extract_global_state_np(env.state(), mr, mb, grid=state_grid)
        return dict(x=xr, m=mr, xb=xb, mb=mb, state=st)

    first = True
    while True:
        cmd, data = conn.recv()
        if cmd == "reset":
            ep_seed = data if data is not None else (seed if first else None)
            obs, _ = env.reset(seed=ep_seed)
            first = False
            conn.send(pack(obs))
        elif cmd == "step":
            ar, ab = data
            live = set(env.agents)
            actions = {n: int(a) for n, a in zip(R, ar) if n in live}
            actions.update({n: int(a) for n, a in zip(B, ab) if n in live})
            nxt, rew, terms, truncs, _ = env.step(actions)
            r_raw = np.array([rew.get(n, 0.0) for n in R], np.float32)
            phi_next = np.array(
                [nxt[n][..., ENEMY].sum() if (n in nxt and not terms.get(n, False)) else 0.0 for n in R],
                np.float32,
            )
            finished = not env.agents
            stats = env.get_stats() if finished else None
            if finished:
                next_alive = np.zeros(len(R), np.float32)
                on_red = np.zeros(len(R), np.float32)
                wounded_green = np.zeros(len(R), np.float32)
                nxt, _ = env.reset()
            else:
                nlive = set(env.agents)
                nxr, next_alive = stack_obs(nxt, R, nlive)
                on_red = ((nxr[:, CENTER, CENTER, RED_ZONE] > 0) & (next_alive > 0.5)).astype(np.float32)
                wounded_green = (
                    (nxr[:, CENTER, CENTER, GREEN_ZONE] > 0)
                    & (nxr[:, CENTER, CENTER, MY_HP] < 0.6)
                    & (next_alive > 0.5)
                ).astype(np.float32)
            out = pack(nxt)
            out.update(
                reward=r_raw,
                phi_next=phi_next,
                next_alive=next_alive,
                on_red=on_red,
                wounded_green=wounded_green,
                finished=finished,
                stats=stats,
            )
            conn.send(out)
        else:
            env.close()
            conn.close()
            return


class ParallelQMixEnvs:
    def __init__(self, setting, n_envs, seed, reward_args, max_cycles=500, state_grid=4):
        method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
        ctx = mp.get_context(method)
        self.K, self.conns, self.procs = n_envs, [], []
        for k in range(n_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(
                target=_qmix_env_worker,
                daemon=True,
                args=(child, setting, seed + 1000 * k, reward_args, max_cycles, state_grid),
            )
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)

    def _gather(self):
        outs = [c.recv() for c in self.conns]
        res = {key: np.stack([o[key] for o in outs]) for key in outs[0] if key != "stats"}
        res["stats"] = [o.get("stats") for o in outs]
        return res

    def reset(self, seeds=None):
        for k, c in enumerate(self.conns):
            c.send(("reset", None if seeds is None else int(seeds[k])))
        return self._gather()

    def step(self, red_actions, blue_actions):
        for k, c in enumerate(self.conns):
            c.send(("step", (red_actions[k], blue_actions[k])))
        return self._gather()

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


class QMixNStepRing:
    """Lossless uint8 (*250) obs storage halves RAM (2.3 GB @ 24k steps vs 4.6 GB float16)."""
    def __init__(self, capacity, n_agents, state_dim, obs_shape=(13, 13, 7)):
        self.cap = capacity
        self.n_agents = n_agents
        self.ptr = 0
        self.total_written = 0
        self.obs = np.zeros((capacity, n_agents) + obs_shape, dtype=np.uint8)
        self.state = np.zeros((capacity, state_dim), dtype=np.float16)
        self.alive = np.zeros((capacity, n_agents), dtype=np.float32)
        self.actions = np.zeros((capacity, n_agents), dtype=np.uint8)
        self.rewards = np.zeros((capacity, n_agents), dtype=np.float32)
        self.ep_done = np.zeros((capacity,), dtype=np.float32)
        self.agent_done = np.zeros((capacity, n_agents), dtype=np.float32)

    def push(self, obs, state, alive, actions, rewards, ep_done, next_alive):
        i = self.ptr
        self.obs[i] = np.rint(np.clip(obs, 0.0, 1.0) * 250.0).astype(np.uint8)
        self.state[i] = state
        self.alive[i] = alive
        self.actions[i] = actions
        self.rewards[i] = rewards
        self.ep_done[i] = float(ep_done)
        died = (alive > 0.5) & (next_alive < 0.5)
        self.agent_done[i] = np.where(ep_done, 1.0, died.astype(np.float32))
        self.ptr = (self.ptr + 1) % self.cap
        self.total_written += 1

    def ready(self, warmup_steps, n_step):
        return (self.total_written - 1 - n_step) >= warmup_steps

    def sample(self, batch_size, n_step, gamma, rng, recent_frac=0.0):
        lo = max(0, self.total_written - self.cap)
        hi = self.total_written - 1 - n_step
        if recent_frac > 0.0 and (hi - lo) > 200:
            n_rec = int(round(batch_size * recent_frac))
            n_uni = batch_size - n_rec
            rec_lo = lo + (hi - lo) // 2
            t_parts = []
            if n_uni > 0:
                t_parts.append(rng.integers(lo, hi + 1, size=n_uni))
            if n_rec > 0:
                t_parts.append(rng.integers(rec_lo, hi + 1, size=n_rec))
            t = np.concatenate(t_parts)
        else:
            t = rng.integers(lo, hi + 1, size=batch_size)

        G_ind = np.zeros((batch_size, self.n_agents), dtype=np.float32)
        cont_ind = np.ones((batch_size, self.n_agents), dtype=np.float32)
        G_team = np.zeros((batch_size,), dtype=np.float32)
        cont_team = np.ones((batch_size,), dtype=np.float32)
        disc = 1.0

        for m in range(n_step):
            jm = (t + m) % self.cap
            r_m = self.rewards[jm]
            G_ind += cont_ind * disc * r_m
            cont_ind *= (1.0 - self.agent_done[jm])

            r_team_m = r_m.sum(axis=-1) / float(self.n_agents)
            G_team += cont_team * disc * r_team_m
            cont_team *= (1.0 - self.ep_done[jm])
            disc *= gamma

        j0 = t % self.cap
        jn = (t + n_step) % self.cap
        obs0 = torch.as_tensor(self.obs[j0], device=DEVICE).float().mul_(1.0 / 250.0)
        obsn = torch.as_tensor(self.obs[jn], device=DEVICE).float().mul_(1.0 / 250.0)
        return (
            obs0,
            torch.as_tensor(self.state[j0], dtype=torch.float32, device=DEVICE),
            torch.as_tensor(self.alive[j0], dtype=torch.float32, device=DEVICE),
            torch.as_tensor(self.actions[j0], dtype=torch.long, device=DEVICE),
            torch.as_tensor(G_ind, dtype=torch.float32, device=DEVICE),
            torch.as_tensor(cont_ind * disc, dtype=torch.float32, device=DEVICE),
            torch.as_tensor(G_team, dtype=torch.float32, device=DEVICE),
            torch.as_tensor(cont_team * disc, dtype=torch.float32, device=DEVICE),
            obsn,
            torch.as_tensor(self.state[jn], dtype=torch.float32, device=DEVICE),
            torch.as_tensor(self.alive[jn], dtype=torch.float32, device=DEVICE),
        )


class ParallelQMixReplayBuffer:
    def __init__(self, capacity, n_agents, state_dim, n_envs, n_step):
        self.n_envs = n_envs
        per_cap = max(n_step + 4, (capacity + n_envs - 1) // n_envs)
        self.buffers = [QMixNStepRing(per_cap, n_agents, state_dim) for _ in range(n_envs)]

    def push(self, env_id, *args):
        self.buffers[env_id].push(*args)

    def ready(self, warmup_steps, n_step):
        per_w = (warmup_steps + self.n_envs - 1) // self.n_envs
        return all(b.ready(per_w, n_step) for b in self.buffers)

    def sample(self, batch_size, n_step, gamma, rng, recent_frac=0.0):
        sizes = [batch_size // self.n_envs] * self.n_envs
        for i in range(batch_size % self.n_envs):
            sizes[i] += 1
        parts = [b.sample(sz, n_step, gamma, rng, recent_frac=recent_frac) for b, sz in zip(self.buffers, sizes) if sz > 0]
        return tuple(torch.cat([p[i] for p in parts], dim=0) for i in range(len(parts[0])))


def compute_shaped_rewards_batch(prev_x, prev_m, prev_mb, actions, step_out, setting, cfg, cur_approach, ep_steps_arr, cur_time_coef, cur_etax_coef):
    alive = prev_m
    phi = prev_x[..., ENEMY].sum(axis=(2, 3))
    r = step_out["reward"] + cur_approach * (cfg["gamma"] * step_out["phi_next"] - phi)
    adv_c = float(cfg.get("advance_coef", 0.0))
    if adv_c > 0.0:
        dx_table = np.zeros(N_ACTIONS, dtype=np.float32)
        dx_table[:N_MOVES] = np.maximum(0.0, _MDX.astype(np.float32)) / 2.0
        no_enemy = (phi <= 0.0).astype(np.float32)
        max_st = cfg.get("advance_max_step", None)
        opening = (ep_steps_arr < int(max_st)).astype(np.float32)[:, None] if max_st is not None else 1.0
        r = r + adv_c * dx_table[actions] * no_enemy * opening
    r = r * alive

    team = r.sum(axis=1, keepdims=True) / np.maximum(alive.sum(axis=1, keepdims=True), 1.0)
    r = (1.0 - cfg["team_mix"]) * r + cfg["team_mix"] * team * alive

    blue_frac = prev_mb.sum(axis=1, keepdims=True) / max(1.0, float(prev_mb.shape[1]))
    r = r - (cur_time_coef + cur_etax_coef * blue_frac) * alive

    if setting == "hard":
        r = r + step_out["on_red"] * cfg["red_zone_penalty"] + step_out["wounded_green"] * cfg["green_heal_bonus"]

    for k in np.flatnonzero(step_out["finished"]):
        st = step_out["stats"][k]
        if st is not None:
            w = st["winner"]
            bonus = cfg["win_bonus"] if w == "red" else (-cfg["win_bonus"] if w == "blue" else 0.0)
            r[k] = r[k] + bonus * alive[k]

    return (r * alive).astype(np.float32)


def _sb_score(episodes):
    E = len(episodes)
    n_red, n_blue = episodes[0]["n_red"], episodes[0]["n_blue"]
    win = float(np.mean([e["winner"] == "red" for e in episodes]))
    draw = float(np.mean([e["winner"] == "draw" for e in episodes]))
    kill_pct = 100.0 * sum(e["red_kills"] for e in episodes) / (n_blue * E)
    death_pct = 100.0 * sum(e["red_deaths"] for e in episodes) / (n_red * E)
    return 0.8 * (win + 0.5 * draw) + 0.2 * (kill_pct - death_pct + 100.0) / 200.0


@torch.no_grad()
def validate_policy_parallel(model, setting, cfg, temperature=0.0, venv=None, sp_anchor=None):
    """Parallel validation on train-allowed opponents ONLY (never base_policy, hedgehog, zoneeco, EVAL_SEED)."""
    model.eval()
    val_modes = [
        ("aggr@0.1", "aggressive", 0.1),
        ("cmd@0.0", "commander", 0.0),
        ("cresc@0.0", "crescent", 0.0),
        ("lanch@0.0", "lanchester", 0.0),
        ("bast@0.0", "bastion", 0.0),
    ]
    if cfg.get("val_include_blitz", False):
        val_modes.append(("blitz@0.0", "blitz", 0.0))
    n_eps = int(cfg["val_episodes_per_opp"])
    owns_venv = venv is None
    K_val = min(int(cfg["val_n_envs"]), n_eps) if owns_venv else venv.K
    if owns_venv:
        venv = ParallelQMixEnvs(setting, K_val, cfg["val_seed"], {}, max_cycles=500, state_grid=4)
    terms = {}
    seed_cursor = cfg["val_seed"]
    try:
        for label, mode, nz in val_modes:
            eps = []
            while len(eps) < n_eps:
                batch_k = min(K_val, n_eps - len(eps))
                seeds = [seed_cursor + j for j in range(K_val)]
                seed_cursor += batch_k
                for s in seeds[:batch_k]:
                    assert not (EVAL_SEED <= s < EVAL_SEED + 50), "Validation seed overlaps EVAL_SEED!"
                opps = [
                    HeuristicPolicy(
                        mode,
                        seed=seeds[j] + 999,
                        noise=nz,
                        target="highest" if (mode in HeuristicPolicy.TRAIN_STRONG or mode == "aggressive") else None,
                    )
                    for j in range(K_val)
                ]
                out = venv.reset(seeds=seeds)
                done_flags = [False] * K_val
                ep_stats = [None] * K_val
                while not all(done_flags[:batch_k]):
                    xr, xb = out["x"], out["xb"]
                    n_red = xr.shape[1]
                    xt = torch.as_tensor(xr.reshape(K_val * n_red, 13, 13, 7), dtype=torch.float32, device=DEVICE)
                    q = model(xt)
                    legal = model.mask(xt)
                    if temperature <= 0.0:
                        ar = q.masked_fill(~legal, -1e9).argmax(dim=-1).cpu().numpy().reshape(K_val, n_red)
                    else:
                        logits = (q / temperature).masked_fill(~legal, -1e9)
                        ar = torch.distributions.Categorical(logits=logits).sample().cpu().numpy().reshape(K_val, n_red)
                    ab = np.stack([opps[j].act(xb[j]) for j in range(K_val)])
                    out = venv.step(ar, ab)
                    for j in range(batch_k):
                        if not done_flags[j] and out["finished"][j]:
                            done_flags[j] = True
                            ep_stats[j] = out["stats"][j]
                eps.extend(ep_stats[:batch_k])
            terms[label] = round(_sb_score(eps), 3)

        if sp_anchor is not None:
            sp_eps = []
            while len(sp_eps) < n_eps:
                batch_k = min(K_val, n_eps - len(sp_eps))
                seeds = [seed_cursor + j for j in range(K_val)]
                seed_cursor += batch_k
                out = venv.reset(seeds=seeds)
                done_flags = [False] * K_val
                ep_stats = [None] * K_val
                while not all(done_flags[:batch_k]):
                    xr, xb = out["x"], out["xb"]
                    n_red = xr.shape[1]
                    xt = torch.as_tensor(xr.reshape(K_val * n_red, 13, 13, 7), dtype=torch.float32, device=DEVICE)
                    q = model(xt)
                    legal = model.mask(xt)
                    ar = q.masked_fill(~legal, -1e9).argmax(dim=-1).cpu().numpy().reshape(K_val, n_red)
                    xbt = torch.as_tensor(xb.reshape(K_val * n_red, 13, 13, 7), dtype=torch.float32, device=DEVICE)
                    qb = sp_anchor(xbt)
                    lb = sp_anchor.mask(xbt)
                    ab = qb.masked_fill(~lb, -1e9).argmax(dim=-1).cpu().numpy().reshape(K_val, n_red)
                    out = venv.step(ar, ab)
                    for j in range(batch_k):
                        if not done_flags[j] and out["finished"][j]:
                            done_flags[j] = True
                            ep_stats[j] = out["stats"][j]
                sp_eps.extend(ep_stats[:batch_k])
            terms["sp_anchor"] = round(_sb_score(sp_eps), 3)
    finally:
        if owns_venv:
            venv.close()

    h_vals = np.sort(np.asarray([v for k, v in terms.items() if k != "sp_anchor"], dtype=np.float64))
    worst2 = float(h_vals[:min(2, len(h_vals))].mean())
    h_score = 0.55 * float(h_vals.mean()) + 0.45 * worst2
    if "sp_anchor" in terms:
        guard = float(cfg.get("phase2_heur_guard", 0.80))
        score = (0.70 * h_score + 0.30 * float(terms["sp_anchor"])) if h_score >= guard else (0.70 * h_score)
    else:
        score = h_score
    return float(score), terms


# ==============================================================================
# DEFAULT CONFIG & VARIANTS
# ==============================================================================
BASE_CFG = dict(
    # Exact Kaggle T4 Hard budget measured from value-based-baseline.ipynb (315,960 steps)
    target_steps=316_000,
    n_envs=8,
    channels=32,
    hidden=128,
    state_grid=4,
    mix_embed_dim=32,
    mix_hyper_hidden=64,
    # Core RL
    gamma=0.98,
    n_step=5,
    lr_start=3e-4,
    lr_end=5e-5,
    batch_size=32,
    buffer_size=18_000,
    warmup_steps=3_200,
    train_every=4,
    updates_per_train=2,
    target_tau=0.005,
    grad_clip=5.0,
    iql_coef=0.5,
    huber_beta=1.0,
    recent_frac=0.0,
    vflip_aug=False,
    hflip_combat_aug=False,
    advance_max_step=None,
    phase2_start_frac=None,
    phase2_sp_prob=0.70,
    phase2_heur_guard=0.80,
    phase2_etax_coef=None,
    phase2_time_coef=None,
    phase2_lr_restart=None,
    live_mirror_prob=0.0,
    use_vdn=False,
    export_soft_temp=0.025,
    # Exploration
    eps_stage0_start=0.40,
    eps_stage0_end=0.15,
    eps_stage1_start=0.15,
    eps_stage1_end=0.02,
    eps_stage1_decay_frac=0.70,
    # Gate
    gate_min_steps=16_000,
    gate_win20=0.85,
    gate_max_death20=35.0,
    gate_fallback_frac=0.15,
    # League / Curriculum
    use_self_play=True,
    use_blitz_opp=False,
    val_include_blitz=False,
    snapshot_from_target=False,
    sp_start_frac=0.30,
    use_zone_opp=True,
    rand_share=0.09,
    hold_share=0.03,
    noise_zero_frac=0.70,
    cresc_start_frac=0.20,
    pfsp_power=1.5,
    aggr_weight=1.0,
    zone_weight=1.0,
    cmd_weight=1.5,
    bast_weight=1.25,
    blitz_weight=1.4,
    cresc_weight=1.0,
    lanch_weight=1.0,
    sp_weight=0.55,
    aggr_zero_noise=False,
    # Reward shaping
    reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02),
    approach_coef=0.05,
    approach_end=None,          # If set, linearly anneal approach_coef -> approach_end over Stage 1
    advance_coef=0.0,           # Pre-contact forward-march bonus (0 when any enemy visible)
    team_mix=0.5,
    time_coef=0.005,
    etax_coef=0.012,
    win_bonus=0.5,
    red_zone_penalty=-0.02,
    green_heal_bonus=0.02,
    # Checkpointing & Validation (41M train-allowed ONLY)
    snapshot_every_steps=28_000,
    val_start_step=120_000,
    val_every_steps=45_000,
    val_late_steps=30_000,      # More frequent val for progress >= 0.55
    val_episodes_per_opp=8,     # 8 eps/opp on 4 persistent envs (~2x lower variance than 4 eps!)
    val_n_envs=4,
    val_seed=41_000_000,
    val_margin=0.005,
    print_every_eps=25,
)


VARIANTS = {
    # Exact Kaggle baseline reproduction (+ simultaneous target EMA tracking & 8-ep val)
    "q0_base": {},
    # V1: Remove oscillation culprits (etax=0, no self-play) + faster full-strength (0.50) + lower lr_end
    "q1_clean": dict(
        etax_coef=0.0,
        use_self_play=False,
        noise_zero_frac=0.50,
        lr_end=1e-5,
    ),
    # V2: On top of q1_clean: n_step=3 + vflip replay aug (free 2x symmetry) + tau=0.003 + updates_per_train=3
    "q2_n3_vf": dict(
        etax_coef=0.0,
        use_self_play=False,
        noise_zero_frac=0.50,
        lr_end=1e-5,
        n_step=3,
        vflip_aug=True,
        target_tau=0.003,
        updates_per_train=3,
    ),
    # V3: On top of q1_clean: fix commander/crescent/teacher + cut casualties (anneal approach 0.05->0.015, cmd=2.2, cresc=1.6, aggr@0.0, iql=0.65)
    "q3_cmd_app": dict(
        etax_coef=0.0,
        use_self_play=False,
        noise_zero_frac=0.50,
        lr_end=1e-5,
        approach_end=0.015,
        cmd_weight=2.2,
        cresc_weight=1.6,
        aggr_zero_noise=True,
        iql_coef=0.65,
    ),
    # V4: On top of q1_clean: higher update efficiency (updates_per_train=3 -> 29k updates, batch=48) + iql_coef=0.65
    "q4_upd3_iql65": dict(
        etax_coef=0.0,
        use_self_play=False,
        noise_zero_frac=0.50,
        lr_end=1e-5,
        updates_per_train=3,
        batch_size=48,
        iql_coef=0.65,
        target_tau=0.003,
    ),
    # V5: Bigger capacity (48ch / 192h) + q2_n3_vf
    "q5_48ch_n3_vf": dict(
        etax_coef=0.0,
        use_self_play=False,
        noise_zero_frac=0.50,
        lr_end=1e-5,
        channels=48,
        hidden=192,
        n_step=3,
        vflip_aug=True,
        target_tau=0.003,
    ),
    # V6: Full combo (clean + n3 + vflip + approach anneal + cmd/cresc focus + upd3 + iql65)
    "q6_combo": dict(
        etax_coef=0.0,
        use_self_play=False,
        noise_zero_frac=0.50,
        lr_end=1e-5,
        n_step=3,
        vflip_aug=True,
        target_tau=0.003,
        approach_end=0.015,
        cmd_weight=2.2,
        cresc_weight=1.6,
        aggr_zero_noise=True,
        updates_per_train=3,
        iql_coef=0.65,
    ),
    # V7: Keep gentle etax=0.004 (anti-standoff vs hedgehog!) + combo
    "q7_combo_etax004": dict(
        etax_coef=0.004,
        use_self_play=False,
        noise_zero_frac=0.50,
        lr_end=1e-5,
        n_step=3,
        vflip_aug=True,
        target_tau=0.003,
        approach_end=0.015,
        cmd_weight=2.2,
        cresc_weight=1.6,
        aggr_zero_noise=True,
        updates_per_train=3,
        iql_coef=0.65,
    ),
    # === QMIX v2 CANDIDATES (Subtask A H7>=0.94 + Subtask B Anti-Blitz H2H) ===
    # V2A: Best of q0 + q2 + q3 (etax=0.008, n_step=3, vflip, upd=3, iql=0.65, approach->0.02) + validated EMA self-play
    "v2_n3_etax008": dict(
        etax_coef=0.008,
        use_self_play=True,
        snapshot_from_target=True,
        sp_weight=1.1,
        sp_start_frac=0.25,
        noise_zero_frac=0.55,
        lr_end=1.5e-5,
        n_step=3,
        vflip_aug=True,
        target_tau=0.003,
        updates_per_train=3,
        iql_coef=0.65,
        approach_end=0.02,
        cmd_weight=2.0,
        cresc_weight=1.5,
        aggr_zero_noise=True,
    ),
    # V2B: Full QMIX v2 Anti-Blitz (adds blitz pincer-rush opp + pre-contact center advance_coef=0.008 + EMA self-play 1.25)
    "v2_antiblitz": dict(
        etax_coef=0.008,
        use_self_play=True,
        snapshot_from_target=True,
        sp_weight=1.25,
        sp_start_frac=0.25,
        use_blitz_opp=True,
        val_include_blitz=True,
        blitz_weight=1.5,
        advance_coef=0.008,
        noise_zero_frac=0.55,
        lr_end=1.5e-5,
        n_step=3,
        vflip_aug=True,
        target_tau=0.003,
        updates_per_train=3,
        iql_coef=0.65,
        approach_end=0.02,
        cmd_weight=2.0,
        cresc_weight=1.5,
        aggr_zero_noise=True,
    ),
    # V2C: Aggressive Subtask B Anti-Blitz & High-Self-Play Specialist (counters hard.zip & vdn_hard rushers!)
    "v2_rush_sp": dict(
        etax_coef=0.010,
        time_coef=0.008,
        use_self_play=True,
        snapshot_from_target=True,
        sp_weight=2.2,
        sp_start_frac=0.15,
        use_blitz_opp=True,
        val_include_blitz=True,
        blitz_weight=2.2,
        advance_coef=0.015,
        noise_zero_frac=0.50,
        lr_end=1.5e-5,
        n_step=3,
        vflip_aug=True,
        target_tau=0.003,
        updates_per_train=3,
        iql_coef=0.65,
        approach_end=0.03,
        cmd_weight=2.0,
        cresc_weight=1.5,
        aggr_zero_noise=True,
    ),
    # === QMIX v3: PHASE-2 HEAVY SELF-PLAY + t<25 ADVANCE + HFLIP 360 COMBAT SYMMETRY ===
    "v3_sp70_hflip": dict(
        etax_coef=0.008,
        time_coef=0.005,
        phase2_start_frac=0.55,
        phase2_sp_prob=0.70,
        phase2_etax_coef=0.010,
        phase2_time_coef=0.006,
        use_self_play=True,
        snapshot_from_target=True,
        sp_weight=1.25,
        sp_start_frac=0.25,
        use_blitz_opp=True,
        val_include_blitz=True,
        blitz_weight=1.5,
        advance_coef=0.012,
        advance_max_step=25,
        noise_zero_frac=0.50,
        lr_end=1.5e-5,
        n_step=3,
        vflip_aug=True,
        hflip_combat_aug=True,
        target_tau=0.003,
        updates_per_train=3,
        iql_coef=0.65,
        approach_end=0.02,
        cmd_weight=2.0,
        cresc_weight=1.5,
        aggr_zero_noise=True,
    ),
    "v3_sp80_etax014": dict(
        etax_coef=0.010,
        time_coef=0.006,
        phase2_start_frac=0.45,
        phase2_sp_prob=0.80,
        phase2_etax_coef=0.014,
        phase2_time_coef=0.008,
        use_self_play=True,
        snapshot_from_target=True,
        sp_weight=1.5,
        sp_start_frac=0.20,
        use_blitz_opp=True,
        val_include_blitz=True,
        blitz_weight=1.8,
        advance_coef=0.015,
        advance_max_step=25,
        noise_zero_frac=0.45,
        lr_end=1.5e-5,
        n_step=3,
        vflip_aug=True,
        hflip_combat_aug=True,
        target_tau=0.003,
        updates_per_train=3,
        iql_coef=0.55,
        approach_end=0.03,
        cmd_weight=2.0,
        cresc_weight=1.5,
        aggr_zero_noise=True,
    ),
    # === QMIX v3b FIXED (no batch HFlip bug + Phase-2 heuristic guardrail >= 0.80 + t<25 advance) ===
    "v3b_sp55_t25": dict(
        etax_coef=0.008,
        time_coef=0.005,
        phase2_start_frac=0.55,
        phase2_sp_prob=0.55,
        phase2_etax_coef=0.010,
        phase2_time_coef=0.006,
        use_self_play=True,
        snapshot_from_target=True,
        sp_weight=1.25,
        sp_start_frac=0.25,
        use_blitz_opp=True,
        val_include_blitz=True,
        blitz_weight=1.5,
        advance_coef=0.012,
        advance_max_step=25,
        noise_zero_frac=0.50,
        lr_end=1.5e-5,
        n_step=3,
        vflip_aug=True,
        hflip_combat_aug=False,
        target_tau=0.003,
        updates_per_train=3,
        iql_coef=0.65,
        approach_end=0.02,
        cmd_weight=2.0,
        cresc_weight=1.5,
        aggr_zero_noise=True,
    ),
    "v3b_sp70_etax014": dict(
        etax_coef=0.010,
        time_coef=0.006,
        phase2_start_frac=0.50,
        phase2_sp_prob=0.70,
        phase2_etax_coef=0.014,
        phase2_time_coef=0.008,
        use_self_play=True,
        snapshot_from_target=True,
        sp_weight=1.5,
        sp_start_frac=0.20,
        use_blitz_opp=True,
        val_include_blitz=True,
        blitz_weight=1.8,
        advance_coef=0.015,
        advance_max_step=25,
        noise_zero_frac=0.45,
        lr_end=1.5e-5,
        n_step=3,
        vflip_aug=True,
        hflip_combat_aug=False,
        target_tau=0.003,
        updates_per_train=3,
        iql_coef=0.55,
        approach_end=0.03,
        cmd_weight=2.0,
        cresc_weight=1.5,
        aggr_zero_noise=True,
    ),
    # === OVERNIGHT WAVE 2-5 VARIANTS (Targeting Subtask B Dominance + H7 >= 0.92+) ===
    # W2A: Ultra-Heavy Self-Play (85% SP from p=0.35, guardrail 0.70) — probes Subtask B ceiling!
    "v3b_sp85_pure": dict(
        etax_coef=0.010,
        time_coef=0.006,
        phase2_start_frac=0.35,
        phase2_sp_prob=0.85,
        phase2_heur_guard=0.70,
        phase2_etax_coef=0.012,
        phase2_time_coef=0.007,
        use_self_play=True,
        snapshot_from_target=True,
        sp_weight=1.8,
        sp_start_frac=0.15,
        use_blitz_opp=True,
        val_include_blitz=True,
        blitz_weight=1.8,
        advance_coef=0.012,
        advance_max_step=25,
        noise_zero_frac=0.40,
        lr_end=1.5e-5,
        n_step=3,
        vflip_aug=True,
        hflip_combat_aug=False,
        target_tau=0.003,
        updates_per_train=3,
        iql_coef=0.50,
        approach_end=0.03,
        cmd_weight=2.0,
        cresc_weight=1.5,
        aggr_zero_noise=True,
    ),
    # W2B: Higher Capacity (48ch / 192h, ~460k params matching vdn_hard) + Phase-2 65% SP
    "v3b_48ch_sp65": dict(
        channels=48,
        hidden=192,
        etax_coef=0.008,
        time_coef=0.005,
        phase2_start_frac=0.50,
        phase2_sp_prob=0.65,
        phase2_etax_coef=0.012,
        phase2_time_coef=0.007,
        use_self_play=True,
        snapshot_from_target=True,
        sp_weight=1.4,
        sp_start_frac=0.20,
        use_blitz_opp=True,
        val_include_blitz=True,
        blitz_weight=1.6,
        advance_coef=0.012,
        advance_max_step=25,
        noise_zero_frac=0.48,
        lr_end=1.5e-5,
        n_step=3,
        vflip_aug=True,
        hflip_combat_aug=False,
        target_tau=0.003,
        updates_per_train=3,
        iql_coef=0.55,
        approach_end=0.025,
        cmd_weight=2.0,
        cresc_weight=1.5,
        aggr_zero_noise=True,
    ),
    # W3A: Stronger QMIX Coordination (0.70 QMIX / 0.30 IQL, wider embed_dim=64) + Phase-2 65% SP
    "v3b_qmix_heavy": dict(
        mix_embed_dim=64,
        mix_hyper_hidden=96,
        iql_coef=0.30,
        etax_coef=0.010,
        time_coef=0.006,
        phase2_start_frac=0.50,
        phase2_sp_prob=0.65,
        phase2_etax_coef=0.012,
        phase2_time_coef=0.007,
        use_self_play=True,
        snapshot_from_target=True,
        sp_weight=1.4,
        sp_start_frac=0.20,
        use_blitz_opp=True,
        val_include_blitz=True,
        blitz_weight=1.6,
        advance_coef=0.012,
        advance_max_step=25,
        noise_zero_frac=0.48,
        lr_end=1.5e-5,
        n_step=3,
        vflip_aug=True,
        hflip_combat_aug=False,
        target_tau=0.003,
        updates_per_train=3,
        approach_end=0.025,
        cmd_weight=2.0,
        cresc_weight=1.5,
        aggr_zero_noise=True,
    ),
    # W3B: High-Lethality Melee Shaping (attack_penalty=-0.005, dead=-1.5, team_mix=0.25) + Phase-2 65% SP
    "v3b_combat_lethal": dict(
        reward_args=dict(step_reward=0.0, dead_penalty=-1.5, attack_penalty=-0.005),
        team_mix=0.25,
        etax_coef=0.012,
        time_coef=0.006,
        phase2_start_frac=0.50,
        phase2_sp_prob=0.65,
        phase2_etax_coef=0.014,
        phase2_time_coef=0.008,
        use_self_play=True,
        snapshot_from_target=True,
        sp_weight=1.4,
        sp_start_frac=0.20,
        use_blitz_opp=True,
        val_include_blitz=True,
        blitz_weight=1.6,
        advance_coef=0.010,
        advance_max_step=25,
        noise_zero_frac=0.48,
        lr_end=1.5e-5,
        n_step=3,
        vflip_aug=True,
        hflip_combat_aug=False,
        target_tau=0.003,
        updates_per_train=3,
        iql_coef=0.60,
        approach_end=0.03,
        cmd_weight=2.0,
        cresc_weight=1.5,
        aggr_zero_noise=True,
    ),
    # W4A: Clean No-Advance Ablation (advance=0.0 like q0_base which beat mappo 92.5%!) + Phase-2 65% SP + blitz
    "v3b_noadv_sp65": dict(
        etax_coef=0.012,
        time_coef=0.005,
        phase2_start_frac=0.50,
        phase2_sp_prob=0.65,
        phase2_etax_coef=0.012,
        phase2_time_coef=0.006,
        use_self_play=True,
        snapshot_from_target=True,
        sp_weight=1.4,
        sp_start_frac=0.20,
        use_blitz_opp=True,
        val_include_blitz=True,
        blitz_weight=1.6,
        advance_coef=0.0,
        noise_zero_frac=0.50,
        lr_end=1.5e-5,
        n_step=3,
        vflip_aug=True,
        hflip_combat_aug=False,
        target_tau=0.003,
        updates_per_train=3,
        iql_coef=0.50,
        approach_end=0.03,
        cmd_weight=2.0,
        cresc_weight=1.5,
        aggr_zero_noise=True,
    ),
    # VDN v3 Exp 1 (exact counterpart of A_value_based_vdn_v3_exp1_sp70.ipynb: 55% Phase-2 SP + t<25 adv)
    "v3b_vdn_exp1_sp55": dict(
        use_vdn=True,
        etax_coef=0.008,
        time_coef=0.005,
        phase2_start_frac=0.55,
        phase2_sp_prob=0.55,
        phase2_etax_coef=0.010,
        phase2_time_coef=0.006,
        use_self_play=True,
        snapshot_from_target=True,
        sp_weight=1.25,
        sp_start_frac=0.25,
        use_blitz_opp=True,
        val_include_blitz=True,
        blitz_weight=1.5,
        advance_coef=0.012,
        advance_max_step=25,
        noise_zero_frac=0.50,
        lr_end=1.5e-5,
        n_step=3,
        vflip_aug=True,
        hflip_combat_aug=False,
        target_tau=0.003,
        updates_per_train=3,
        iql_coef=0.65,
        approach_end=0.02,
        cmd_weight=2.0,
        cresc_weight=1.5,
        aggr_zero_noise=True,
    ),
    # VDN v3 Exp 2 (exact counterpart of A_value_based_vdn_v3_exp2_sp80_softq.ipynb: 70% Phase-2 SP + etax=0.014 + Soft-Q)
    "v3b_vdn_exp2_sp70": dict(
        use_vdn=True,
        etax_coef=0.010,
        time_coef=0.006,
        phase2_start_frac=0.50,
        phase2_sp_prob=0.70,
        phase2_etax_coef=0.014,
        phase2_time_coef=0.008,
        use_self_play=True,
        snapshot_from_target=True,
        sp_weight=1.5,
        sp_start_frac=0.20,
        use_blitz_opp=True,
        val_include_blitz=True,
        blitz_weight=1.8,
        advance_coef=0.015,
        advance_max_step=25,
        noise_zero_frac=0.45,
        lr_end=1.5e-5,
        n_step=3,
        vflip_aug=True,
        hflip_combat_aug=False,
        target_tau=0.003,
        updates_per_train=3,
        iql_coef=0.55,
        approach_end=0.03,
        cmd_weight=2.0,
        cresc_weight=1.5,
        aggr_zero_noise=True,
    ),
    # === QMIX / VDN v4: MERGE OVERNIGHT CHAMPIONS (combat_lethal H7=0.9533 + sp70 H2H=51.7%) + LIVE-MIRROR SP + PHASE-2 LR RESTART ===
    "v4_qmix_lethal_sp70": dict(
        reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.005),
        team_mix=0.35,
        etax_coef=0.010,
        time_coef=0.006,
        phase2_start_frac=0.50,
        phase2_sp_prob=0.70,
        phase2_etax_coef=0.014,
        phase2_time_coef=0.008,
        phase2_lr_restart=1.5e-4,
        live_mirror_prob=0.25,
        export_soft_temp=0.0,
        use_self_play=True,
        snapshot_from_target=True,
        sp_weight=1.5,
        sp_start_frac=0.20,
        use_blitz_opp=True,
        val_include_blitz=True,
        blitz_weight=1.8,
        advance_coef=0.014,
        advance_max_step=25,
        noise_zero_frac=0.45,
        lr_end=1.5e-5,
        n_step=3,
        vflip_aug=True,
        hflip_combat_aug=False,
        target_tau=0.003,
        updates_per_train=3,
        iql_coef=0.55,
        approach_end=0.03,
        cmd_weight=2.0,
        cresc_weight=1.5,
        aggr_zero_noise=True,
    ),
    "v4_vdn_lethal_sp65": dict(
        use_vdn=True,
        reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.005),
        team_mix=0.35,
        etax_coef=0.010,
        time_coef=0.006,
        phase2_start_frac=0.50,
        phase2_sp_prob=0.65,
        phase2_etax_coef=0.014,
        phase2_time_coef=0.008,
        phase2_lr_restart=1.5e-4,
        live_mirror_prob=0.25,
        export_soft_temp=0.0,
        use_self_play=True,
        snapshot_from_target=True,
        sp_weight=1.5,
        sp_start_frac=0.20,
        use_blitz_opp=True,
        val_include_blitz=True,
        blitz_weight=1.8,
        advance_coef=0.014,
        advance_max_step=25,
        noise_zero_frac=0.45,
        lr_end=1.5e-5,
        n_step=3,
        vflip_aug=True,
        hflip_combat_aug=False,
        target_tau=0.003,
        updates_per_train=3,
        iql_coef=0.60,
        approach_end=0.03,
        cmd_weight=2.0,
        cresc_weight=1.5,
        aggr_zero_noise=True,
    ),
    # === v4b FINAL: Smooth continuous cosine LR (NO Phase-2 LR restart!) + lethal attack=-0.005 + live_mirror=0.20 ===
    "v4b_qmix_final": dict(
        reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.005),
        team_mix=0.35,
        etax_coef=0.010,
        time_coef=0.006,
        phase2_start_frac=0.50,
        phase2_sp_prob=0.70,
        phase2_etax_coef=0.014,
        phase2_time_coef=0.008,
        phase2_lr_restart=None,
        live_mirror_prob=0.20,
        export_soft_temp=0.0,
        use_self_play=True,
        snapshot_from_target=True,
        sp_weight=1.5,
        sp_start_frac=0.20,
        use_blitz_opp=True,
        val_include_blitz=True,
        blitz_weight=1.8,
        advance_coef=0.014,
        advance_max_step=25,
        noise_zero_frac=0.45,
        lr_end=1.5e-5,
        n_step=3,
        vflip_aug=True,
        hflip_combat_aug=False,
        target_tau=0.003,
        updates_per_train=3,
        iql_coef=0.55,
        approach_end=0.03,
        cmd_weight=2.0,
        cresc_weight=1.5,
        aggr_zero_noise=True,
    ),
    "v4b_vdn_final": dict(
        use_vdn=True,
        reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.005),
        team_mix=0.35,
        etax_coef=0.010,
        time_coef=0.006,
        phase2_start_frac=0.50,
        phase2_sp_prob=0.65,
        phase2_etax_coef=0.014,
        phase2_time_coef=0.008,
        phase2_lr_restart=None,
        live_mirror_prob=0.20,
        export_soft_temp=0.0,
        use_self_play=True,
        snapshot_from_target=True,
        sp_weight=1.5,
        sp_start_frac=0.20,
        use_blitz_opp=True,
        val_include_blitz=True,
        blitz_weight=1.8,
        advance_coef=0.014,
        advance_max_step=25,
        noise_zero_frac=0.45,
        lr_end=1.5e-5,
        n_step=3,
        vflip_aug=True,
        hflip_combat_aug=False,
        target_tau=0.003,
        updates_per_train=3,
        iql_coef=0.60,
        approach_end=0.03,
        cmd_weight=2.0,
        cresc_weight=1.5,
        aggr_zero_noise=True,
    ),
}


def train_hard(variant_name: str, seed_off: int, out_dir: Path, overrides: dict = None):
    cfg = copy.deepcopy(BASE_CFG)
    if variant_name not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant_name}. Available: {list(VARIANTS)}")
    cfg.update(VARIANTS[variant_name])
    if overrides:
        cfg.update(overrides)

    out_dir.mkdir(parents=True, exist_ok=True)
    seed = 456 + int(seed_off)
    seed_everything(seed)
    rng = np.random.default_rng(seed)

    K = int(cfg["n_envs"])
    target_steps = int(cfg["target_steps"])
    vflip_act_t = torch.as_tensor(VFLIP_ACTION, dtype=torch.long, device=DEVICE)
    hflip_act_t = torch.as_tensor(HFLIP_ACTION, dtype=torch.long, device=DEVICE)

    print(f"=== RUN {variant_name} (seed_off={seed_off}, seed={seed}) | target_steps={target_steps} | device={DEVICE} ===", flush=True)
    print("CFG overrides:", {k: cfg[k] for k in cfg if cfg[k] != BASE_CFG.get(k)}, flush=True)

    venv = ParallelQMixEnvs("hard", K, seed, cfg["reward_args"], max_cycles=500, state_grid=cfg["state_grid"])
    # Pre-spawn persistent validation env pool BEFORE allocating the ~2 GB replay buffer (zero COW RAM!)
    K_val = min(int(cfg["val_n_envs"]), int(cfg["val_episodes_per_opp"]))
    val_venv = ParallelQMixEnvs("hard", K_val, cfg["val_seed"], {}, max_cycles=500, state_grid=4)
    t0 = time.monotonic()

    try:
        vec = venv.reset()
        n_red = vec["x"].shape[1]
        state_dim = vec["state"].shape[1]

        model_cls = lambda: AgentQ(channels=cfg["channels"], hidden=cfg["hidden"])
        online = model_cls().to(DEVICE)
        target = model_cls().to(DEVICE)
        target.load_state_dict(online.state_dict())
        target.eval()

        if cfg.get("use_vdn", False):
            mixer = VDNMixer(n_red).to(DEVICE)
            target_mixer = VDNMixer(n_red).to(DEVICE)
        else:
            mixer = QMixer(n_red, state_dim, embed_dim=cfg["mix_embed_dim"], hyper_hidden=cfg["mix_hyper_hidden"]).to(DEVICE)
            target_mixer = QMixer(n_red, state_dim, embed_dim=cfg["mix_embed_dim"], hyper_hidden=cfg["mix_hyper_hidden"]).to(DEVICE)
            target_mixer.load_state_dict(mixer.state_dict())
        target_mixer.eval()

        params = list(online.parameters()) + list(mixer.parameters())
        optimizer = torch.optim.Adam(params, lr=cfg["lr_start"], eps=1e-5)

        league = GatedMappoPFSPLeague("hard", model_cls, cfg=cfg, seed=seed + 10)
        league.self_play.set_live_model(target)
        buf = ParallelQMixReplayBuffer(cfg["buffer_size"], n_red, state_dim, K, cfg["n_step"])
        opps = [league.sample(progress=0.0) for _ in range(K)]

        best_on_score = -1.0
        best_on_state = {k: v.detach().cpu().clone() for k, v in online.state_dict().items()}
        best_tg_score = -1.0
        best_tg_state = {k: v.detach().cpu().clone() for k, v in target.state_dict().items()}
        val_log = []

        env_steps, vec_steps, updates, ep_count = 0, 0, 0, 0
        ep_steps_arr = np.zeros(K, dtype=np.int32)
        phase2_started = False
        sp_anchor = None
        recent_eps = []
        last_loss = float("nan")
        next_val_step = int(cfg["val_start_step"])

        while env_steps < target_steps:
            progress = min(1.0, env_steps / max(1, target_steps))

            p2_start = cfg.get("phase2_start_frac", None)
            if (p2_start is not None) and (not phase2_started) and (progress >= float(p2_start)):
                phase2_started = True
                sp_anchor = model_cls().to(DEVICE)
                anchor_sd = best_tg_state if best_tg_score >= best_on_score else best_on_state
                sp_anchor.load_state_dict({k: v.to(DEVICE) for k, v in anchor_sd.items()})
                sp_anchor.eval()
                for p_a in sp_anchor.parameters():
                    p_a.requires_grad_(False)
                league.add_snapshot(sp_anchor)
                league.add_snapshot(target)
                best_on_score = -1.0
                best_tg_score = -1.0
                print(
                    f"[hard PHASE 2] step={env_steps} p={progress:.2f} -> "
                    f"{int(cfg['phase2_sp_prob']*100)}% Heavy Self-Play + frozen sp_anchor!",
                    flush=True,
                )
            p2_lr0 = cfg.get("phase2_lr_restart", None)
            if phase2_started and p2_lr0 is not None and p2_start is not None:
                p2_prog = min(1.0, max(0.0, (progress - float(p2_start)) / max(1e-6, 1.0 - float(p2_start))))
                cur_lr = cfg["lr_end"] + 0.5 * (float(p2_lr0) - cfg["lr_end"]) * (1.0 + math.cos(math.pi * p2_prog))
            else:
                cur_lr = cfg["lr_end"] + 0.5 * (cfg["lr_start"] - cfg["lr_end"]) * (1.0 + math.cos(math.pi * progress))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            cur_time_coef = float(cfg["phase2_time_coef"]) if (phase2_started and cfg.get("phase2_time_coef") is not None) else float(cfg["time_coef"])
            cur_etax_coef = float(cfg["phase2_etax_coef"]) if (phase2_started and cfg.get("phase2_etax_coef") is not None) else float(cfg["etax_coef"])

            if not league.unlocked:
                s0_frac = min(1.0, env_steps / max(1, cfg["gate_min_steps"]))
                eps = cfg["eps_stage0_start"] + s0_frac * (cfg["eps_stage0_end"] - cfg["eps_stage0_start"])
                cur_approach = float(cfg["approach_coef"])
            else:
                p_curr = min(1.0, max(0.0, (progress - league.gate_progress) / max(1e-6, 1.0 - league.gate_progress)))
                s1_frac = min(1.0, p_curr / max(1e-6, cfg["eps_stage1_decay_frac"]))
                eps = cfg["eps_stage1_start"] + s1_frac * (cfg["eps_stage1_end"] - cfg["eps_stage1_start"])
                if cfg["approach_end"] is not None:
                    cur_approach = float(cfg["approach_coef"]) + p_curr * (float(cfg["approach_end"]) - float(cfg["approach_coef"]))
                else:
                    cur_approach = float(cfg["approach_coef"])

            xr, mr = vec["x"], vec["m"]
            xb, mb = vec["xb"], vec["mb"]
            cur_states = vec["state"]

            online.eval()
            with torch.no_grad():
                xt = torch.as_tensor(xr.reshape(K * n_red, 13, 13, 7), dtype=torch.float32, device=DEVICE)
                q_vals = online(xt)
                legal_t = online.mask(xt)
                ar = q_vals.masked_fill(~legal_t, -1e9).argmax(dim=-1).cpu().numpy().reshape(K, n_red)

            rand_mask = rng.random((K, n_red)) < eps
            if rand_mask.any():
                legal_np = legal_t.cpu().numpy().reshape(K, n_red, N_ACTIONS)
                for k in range(K):
                    if rand_mask[k].any():
                        s = rng.random((int(rand_mask[k].sum()), N_ACTIONS))
                        s[~legal_np[k, rand_mask[k]]] = -1.0
                        ar[k, rand_mask[k]] = s.argmax(axis=-1)

            ab = np.stack([opps[k][1].act(xb[k]) for k in range(K)])
            step_out = venv.step(ar, ab)
            shaped_r = compute_shaped_rewards_batch(
                xr, mr, mb, ar, step_out, "hard", cfg, cur_approach, ep_steps_arr, cur_time_coef, cur_etax_coef
            )
            ep_steps_arr += 1

            for k in range(K):
                fin = bool(step_out["finished"][k])
                buf.push(k, xr[k], cur_states[k], mr[k], ar[k], shaped_r[k], fin, step_out["next_alive"][k])
                if fin:
                    ep_steps_arr[k] = 0
                    st = step_out["stats"][k]
                    league.report(opps[k][0], st, env_steps + K, progress)
                    recent_eps.append(st)
                    if len(recent_eps) > 25:
                        recent_eps.pop(0)
                    ep_count += 1
                    if ep_count % cfg["print_every_eps"] == 0:
                        win_r = float(np.mean([e["winner"] == "red" for e in recent_eps]))
                        death_r = float(np.mean([100.0 * e["red_deaths"] / max(1, e["n_red"]) for e in recent_eps]))
                        len_r = float(np.mean([e["frames"] for e in recent_eps]))
                        stg = 1 if league.unlocked else 0
                        print(
                            f"[hard] {(time.monotonic()-t0)/60:4.1f}m step={env_steps+K} upd={updates} "
                            f"stg={stg} p={progress:.2f} eps={eps:.2f} win25={win_r*100:.0f}% "
                            f"death25={death_r:.1f}% len25={len_r:.0f} loss={last_loss:.4f}",
                            flush=True,
                        )
                    opps[k] = league.sample(progress=progress)

            vec = step_out
            vec_steps += 1
            env_steps += K

            if buf.ready(cfg["warmup_steps"], cfg["n_step"]) and (vec_steps % cfg["train_every"] == 0):
                online.train()
                for _ in range(cfg["updates_per_train"]):
                    (b_obs, b_state, b_alive, b_act, b_G_ind, b_boot_ind,
                     b_G_team, b_boot_team, b_nobs, b_nstate, b_nalive) = buf.sample(
                        cfg["batch_size"], cfg["n_step"], cfg["gamma"], rng, recent_frac=cfg["recent_frac"]
                    )
                    if cfg["vflip_aug"] and rng.random() < 0.5:
                        b_obs = b_obs.flip(dims=[2])
                        b_nobs = b_nobs.flip(dims=[2])
                        b_act = vflip_act_t[b_act]
                        b_state = vflip_state_batch(b_state, grid=cfg["state_grid"])
                        b_nstate = vflip_state_batch(b_nstate, grid=cfg["state_grid"])
                    if cfg.get("hflip_combat_aug", False):
                        has_enemy = (b_obs[..., ENEMY].sum(dim=(1, 2, 3)) > 0.5)
                        do_hf = has_enemy & (torch.rand(b_obs.shape[0], device=DEVICE) < 0.5)
                        if do_hf.any():
                            b_obs = b_obs.clone()
                            b_nobs = b_nobs.clone()
                            b_act = b_act.clone()
                            b_state = b_state.clone()
                            b_nstate = b_nstate.clone()
                            b_obs[do_hf] = b_obs[do_hf].flip(dims=[3])
                            b_nobs[do_hf] = b_nobs[do_hf].flip(dims=[3])
                            b_act[do_hf] = hflip_act_t[b_act[do_hf]]
                            b_state[do_hf] = hflip_state_batch(b_state[do_hf], grid=cfg["state_grid"])
                            b_nstate[do_hf] = hflip_state_batch(b_nstate[do_hf], grid=cfg["state_grid"])

                    B_sz, N_ag = b_obs.shape[:2]
                    flat_obs = b_obs.reshape(B_sz * N_ag, 13, 13, 7)
                    flat_nobs = b_nobs.reshape(B_sz * N_ag, 13, 13, 7)

                    q_all = online(flat_obs).reshape(B_sz, N_ag, N_ACTIONS)
                    q_taken = q_all.gather(-1, b_act.unsqueeze(-1)).squeeze(-1)
                    q_tot = mixer(q_taken, b_alive, b_state)

                    with torch.no_grad():
                        next_q_online = online(flat_nobs)
                        next_legal = online.mask(flat_nobs)
                        next_act = next_q_online.masked_fill(~next_legal, -1e9).argmax(dim=-1).reshape(B_sz, N_ag, 1)

                        next_q_target = target(flat_nobs).reshape(B_sz, N_ag, N_ACTIONS)
                        next_q = next_q_target.gather(-1, next_act).squeeze(-1)
                        next_q_tot = target_mixer(next_q, b_nalive, b_nstate)

                        y_qmix = b_G_team + b_boot_team * next_q_tot
                        y_iql = b_G_ind + b_boot_ind * next_q * b_nalive

                    beta = float(cfg["huber_beta"])
                    loss_qmix = F.smooth_l1_loss(q_tot, y_qmix, beta=beta)
                    loss_iql = (
                        F.smooth_l1_loss(q_taken, y_iql, reduction="none", beta=beta) * b_alive
                    ).sum() / b_alive.sum().clamp(min=1.0)
                    loss = cfg["iql_coef"] * loss_iql + (1.0 - cfg["iql_coef"]) * loss_qmix

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
                    optimizer.step()
                    last_loss = float(loss.item())
                    updates += 1

                    with torch.no_grad():
                        tau = float(cfg["target_tau"])
                        for p_on, p_tg in zip(online.parameters(), target.parameters()):
                            p_tg.data.lerp_(p_on.data, tau)
                        for p_on, p_tg in zip(mixer.parameters(), target_mixer.parameters()):
                            p_tg.data.lerp_(p_on.data, tau)

            if league.unlocked and env_steps % cfg["snapshot_every_steps"] < K and env_steps >= cfg["snapshot_every_steps"]:
                league.add_snapshot(target if cfg.get("snapshot_from_target", False) else online)

            if env_steps >= next_val_step and env_steps < target_steps:
                s_on, t_on = validate_policy_parallel(online, "hard", cfg, temperature=0.0, venv=val_venv, sp_anchor=sp_anchor)
                s_tg, t_tg = validate_policy_parallel(target, "hard", cfg, temperature=0.0, venv=val_venv, sp_anchor=sp_anchor)
                tag_on = ""
                if s_on > best_on_score + cfg["val_margin"]:
                    best_on_score = s_on
                    best_on_state = {k: v.detach().cpu().clone() for k, v in online.state_dict().items()}
                    tag_on = " *BEST_ON*"
                tag_tg = ""
                if s_tg > best_tg_score + cfg["val_margin"]:
                    best_tg_score = s_tg
                    best_tg_state = {k: v.detach().cpu().clone() for k, v in target.state_dict().items()}
                    tag_tg = " *BEST_TG*"
                    if cfg.get("snapshot_from_target", False) and s_tg >= 0.80:
                        league.add_snapshot(target)
                val_log.append(dict(
                    env_steps=env_steps,
                    minutes=round((time.monotonic() - t0) / 60.0, 2),
                    online_score=round(s_on, 4),
                    online_terms=t_on,
                    target_score=round(s_tg, 4),
                    target_terms=t_tg,
                ))
                print(
                    f"[VAL] {(time.monotonic()-t0)/60:4.1f}m step={env_steps} | "
                    f"ON={s_on:.3f} {t_on}{tag_on} | TG={s_tg:.3f} {t_tg}{tag_tg}",
                    flush=True,
                )
                step_inc = cfg["val_late_steps"] if progress >= 0.55 else cfg["val_every_steps"]
                next_val_step = env_steps + int(step_inc)

        # Final validation at target_steps
        s_on, t_on = validate_policy_parallel(online, "hard", cfg, temperature=0.0, venv=val_venv, sp_anchor=sp_anchor)
        s_tg, t_tg = validate_policy_parallel(target, "hard", cfg, temperature=0.0, venv=val_venv, sp_anchor=sp_anchor)
        if s_on > best_on_score + cfg["val_margin"]:
            best_on_score = s_on
            best_on_state = {k: v.detach().cpu().clone() for k, v in online.state_dict().items()}
        if s_tg > best_tg_score + cfg["val_margin"]:
            best_tg_score = s_tg
            best_tg_state = {k: v.detach().cpu().clone() for k, v in target.state_dict().items()}
        val_log.append(dict(
            env_steps=env_steps,
            minutes=round((time.monotonic() - t0) / 60.0, 2),
            online_score=round(s_on, 4),
            online_terms=t_on,
            target_score=round(s_tg, 4),
            target_terms=t_tg,
            final=True,
        ))
        print(
            f"[VAL-END] {(time.monotonic()-t0)/60:4.1f}m step={env_steps} | "
            f"ON={s_on:.3f} {t_on} | TG={s_tg:.3f} {t_tg}",
            flush=True,
        )
    finally:
        venv.close()
        val_venv.close()

    elapsed_min = (time.monotonic() - t0) / 60.0

    # Export TorchScript checkpoints: best_online, best_target, last_target + Soft-Q T=0.025 (free H2H test!)
    save_policy(target, str(out_dir / "last_target.pt"), temperature=0.0)
    online.load_state_dict({k: v.to(DEVICE) for k, v in best_on_state.items()})
    save_policy(online, str(out_dir / "best_online.pt"), temperature=0.0)
    target.load_state_dict({k: v.to(DEVICE) for k, v in best_tg_state.items()})
    save_policy(target, str(out_dir / "best_target.pt"), temperature=0.0)
    soft_t = float(cfg.get("export_soft_temp", 0.0))
    if soft_t > 0.0:
        save_policy(target, str(out_dir / "best_target_soft.pt"), temperature=soft_t)

    meta = dict(
        variant=variant_name,
        seed_off=seed_off,
        seed=seed,
        env_steps=env_steps,
        updates=updates,
        episodes=ep_count,
        gate_step=league.gate_step,
        elapsed_min=round(elapsed_min, 2),
        best_online_val=round(best_on_score, 4),
        best_target_val=round(best_tg_score, 4),
        val_log=val_log,
        cfg={k: v for k, v in cfg.items() if k != "reward_args"},
    )
    with open(out_dir / "train_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(
        f"[DONE] {variant_name}_o{seed_off} | {elapsed_min:.1f}m | steps={env_steps} upd={updates} | "
        f"gate={league.gate_step} | best_ON={best_on_score:.3f} best_TG={best_tg_score:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("variant", type=str)
    ap.add_argument("--seed-off", type=int, default=0)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--target-steps", type=int, default=None)
    ap.add_argument("--val-eps", type=int, default=None)
    ap.add_argument("--val-every", type=int, default=None)
    args = ap.parse_args()

    ov = {}
    if args.target_steps is not None:
        ov["target_steps"] = args.target_steps
    if args.val_eps is not None:
        ov["val_episodes_per_opp"] = args.val_eps
        ov["val_n_envs"] = min(8, args.val_eps)
    if args.val_every is not None:
        ov["val_every_steps"] = args.val_every
        ov["val_late_steps"] = args.val_every
    train_hard(args.variant, args.seed_off, Path(args.out_dir), overrides=ov)
