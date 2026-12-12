"""Legacy MAPPO local training heuristics (v1-v11): aggressive, zone, slow_advance,
formation, flank, retreat, hold, and green_kiting (strictly 13x13x7 local observations)."""

import numpy as np
import battle_zones as bz

class Policy:
    def act(self, obs): raise NotImplementedError
    def reseed(self, seed): pass

from typing import Optional

from battle_zones.env import ATTACK_OFFSETS, MOVE_OFFSETS, VIEW_RADIUS

# Heuristics adapted from https://github.com/NTT1602/RL/blob/beebde8a993d19a0c8f7b366a0c494826c0a5e2d/bz_league.py

N_ACTIONS = int(bz.N_ACTIONS)                 # 21
N_MOVES = len(MOVE_OFFSETS)                   # 13 moves (radius-2 disc), then 8 attacks
STAY = MOVE_OFFSETS.index((0, 0))             # 6
CENTER = VIEW_RADIUS                          # the agent sits at obs[6, 6]
OBSTACLE, MY_TEAM, MY_HP, ENEMY, ENEMY_HP, RED_ZONE, GREEN_ZONE = range(7)

_MOVE = np.asarray(MOVE_OFFSETS, dtype=np.int64)      # (13, 2) as (dx, dy)
_ATTACK = np.asarray(ATTACK_OFFSETS, dtype=np.int64)  # (8, 2)
MOVE_ROWS, MOVE_COLS = CENTER + _MOVE[:, 1], CENTER + _MOVE[:, 0]          # obs is [row=y, col=x]
ATTACK_ROWS, ATTACK_COLS = CENTER + _ATTACK[:, 1], CENTER + _ATTACK[:, 0]

def action_mask_np(obs: np.ndarray) -> np.ndarray:
    """Legal actions from the agent's own observation: (N,13,13,7) -> bool (N,21).

    Move k is legal when its target cell holds no wall, team mate or enemy (stay is always
    legal). Attack k is legal when an enemy stands on that neighbouring cell; attacking an
    empty cell or a team mate only costs the attack penalty. The caller filters out actions for dead agent slots.
    """
    obs = np.asarray(obs)
    tgt = obs[:, MOVE_ROWS, MOVE_COLS, :]                                    # (N, 13, 7)
    move_ok = (tgt[..., OBSTACLE] <= 0) & (tgt[..., MY_TEAM] <= 0) & (tgt[..., ENEMY] <= 0)
    move_ok[:, STAY] = True
    attack_ok = obs[:, ATTACK_ROWS, ATTACK_COLS, ENEMY] > 0                  # (N, 8)
    return np.concatenate([move_ok, attack_ok], axis=1)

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


class HeuristicPolicy(Policy):
    """Scripted opponents, vectorised over the N agents.

    Every mode first attacks an adjacent enemy - which one is set by `target`:
      'lowest' (default, the original rule) | 'highest' HP | 'random'.
      aggressive : otherwise step towards the nearest visible enemy, else march forward (+x).
      hold       : otherwise stay - a static line the learner has to break.
      zone       : like aggressive, avoids red squares, and a wounded agent (HP < retreat_hp)
                   walks to the nearest visible green square and heals there.
    'Forward' is +x for both teams because the environment mirrors the blue observations.

    """

    MODES = ("aggressive", "hold", "zone")
    TARGETS = ("lowest", "highest", "random")

    def __init__(self, mode: str = "aggressive", seed: Optional[int] = None,
                 retreat_hp: float = 0.5, red_zone_cost: float = 8.0, noise: float = 0.0,
                 target: str = "lowest"):
        """noise: share of agents that take a random legal action instead (graded difficulty)."""
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        self.mode, self.retreat_hp, self.red_zone_cost = mode, retreat_hp, red_zone_cost
        self.noise = float(noise)
        if target not in self.TARGETS:
            raise ValueError(f"target must be one of {self.TARGETS}")
        self.target = target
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

        free = ~attacking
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


# Additional opponents for Battle-Zones use the inherited noise mechanism.
_NEIGHBOR_ROWS = MOVE_ROWS[:, None] + _ATTACK[None, :, 1]
_NEIGHBOR_COLS = MOVE_COLS[:, None] + _ATTACK[None, :, 0]


def neighbor_counts(obs, channel):
    """Count occupied neighboring cells around each move destination."""
    return (obs[:, _NEIGHBOR_ROWS, _NEIGHBOR_COLS, channel] > 0).sum(axis=-1)


class FormationPolicy(HeuristicPolicy):
    """Attack adjacent enemies and prefer nearby allies when approaching."""
    def __init__(self, seed=None, noise=0.0):
        super().__init__('aggressive', seed=seed, noise=noise)

    def _act(self, obs):
        actions = super()._act(obs)
        obs = np.asarray(obs)
        # Keep the original attack and forward-search rules.
        advancing = np.flatnonzero((actions < N_MOVES) & (obs[..., ENEMY] > 0).any(axis=(1, 2)))
        if not advancing.size:
            return actions

        team_obs = obs[advancing].copy()
        team_obs[:, CENTER, CENTER, MY_TEAM] = 0  # the agent itself is not support
        _, enemy_y, enemy_x = _nearest_cell(team_obs[..., ENEMY] > 0, self.rng)
        distance = np.hypot(enemy_y[:, None] - _MDY, enemy_x[:, None] - _MDX)
        missing_support = np.maximum(2 - neighbor_counts(team_obs, MY_TEAM), 0)
        score = distance + 0.8 * missing_support
        # Prefer legal destinations and break symmetric ties with the seeded RNG.
        score += 1e-3 * self.rng.random(score.shape)
        can_move = action_mask_np(team_obs)[:, :N_MOVES]
        actions[advancing] = np.where(can_move, score, np.inf).argmin(axis=1)
        return actions


class RetreatPolicy(HeuristicPolicy):
    """Break contact when wounded if a safer destination is available."""
    def __init__(self, seed=None, noise=0.0):
        super().__init__('zone', seed=seed, noise=noise)

    def _act(self, obs):
        actions = super()._act(obs)
        obs = np.asarray(obs)
        wounded = obs[:, CENTER, CENTER, MY_HP] < self.retreat_hp
        retreating = np.flatnonzero(wounded & (obs[..., ENEMY] > 0).any(axis=(1, 2)))
        if not retreating.size:
            return actions

        team_obs = obs[retreating]
        can_move = action_mask_np(team_obs)[:, :N_MOVES]
        threats = neighbor_counts(team_obs, ENEMY)
        min_threat = np.where(can_move, threats, np.inf).min(axis=1)
        # A surrounded agent keeps its regular attack if every exit is as risky as staying.
        use_retreat = (threats[:, STAY] == 0) | (min_threat < threats[:, STAY])
        safer_moves = can_move & (threats == min_threat[:, None])

        blocked = (team_obs[..., OBSTACLE] > 0) | (team_obs[..., MY_TEAM] > 0) | (team_obs[..., ENEMY] > 0)
        blocked[:, CENTER, CENTER] = False
        has_green, green_y, green_x = _nearest_cell((team_obs[..., GREEN_ZONE] > 0) & ~blocked, self.rng)
        _, enemy_y, enemy_x = _nearest_cell(team_obs[..., ENEMY] > 0, self.rng)
        to_green = np.hypot(green_y[:, None] - _MDY, green_x[:, None] - _MDX)
        from_enemy = np.hypot(enemy_y[:, None] - _MDY, enemy_x[:, None] - _MDX)
        score = np.where(has_green[:, None], to_green, -from_enemy)
        score += (team_obs[:, MOVE_ROWS, MOVE_COLS, RED_ZONE] > 0)
        score += 1e-3 * self.rng.random(score.shape)
        moves = np.where(safer_moves, score, np.inf).argmin(axis=1)
        actions[retreating[use_retreat]] = moves[use_retreat]
        return actions


class SlowAdvancePolicy(HeuristicPolicy):
    """Search at one forward cell per step when possible, then attack normally."""

    def __init__(self, seed=None, noise=0.0):
        super().__init__('aggressive', seed=seed, noise=noise)

    def _act(self, obs):
        actions = super()._act(obs)
        obs = np.asarray(obs)
        searching = np.flatnonzero(~(obs[..., ENEMY] > 0).any(axis=(1, 2)))
        if not searching.size:
            return actions

        can_move = action_mask_np(obs[searching])[:, :N_MOVES] & (_MOVE[:, 0] == 1)
        score = np.abs(_MOVE[:, 1]) + 1e-3 * self.rng.random(can_move.shape)
        can_advance_slowly = can_move.any(axis=1)
        moves = np.where(can_move, score, np.inf).argmin(axis=1)
        actions[searching[can_advance_slowly]] = moves[can_advance_slowly]
        return actions


class FlankPolicy(HeuristicPolicy):
    """Close the distance with a side step when there is room to flank."""

    def __init__(self, seed=None, noise=0.0):
        super().__init__('aggressive', seed=seed, noise=noise)

    def _act(self, obs):
        actions = super()._act(obs)
        obs = np.asarray(obs)
        approaching = np.flatnonzero((actions < N_MOVES) & (obs[..., ENEMY] > 0).any(axis=(1, 2)))
        if not approaching.size:
            return actions

        team_obs = obs[approaching]
        _, enemy_y, enemy_x = _nearest_cell(team_obs[..., ENEMY] > 0, self.rng)
        current_distance = np.hypot(enemy_y, enemy_x)
        distance = np.hypot(enemy_y[:, None] - _MDY, enemy_x[:, None] - _MDX)
        # Project the neighborhood onto the axis perpendicular to the enemy.
        side_of_cell = enemy_x[:, None, None] * _GY - enemy_y[:, None, None] * _GX
        allies = team_obs[..., MY_TEAM] > 0
        crowding = (allies & (side_of_cell > 0)).sum(axis=(1, 2)) - (allies & (side_of_cell < 0)).sum(axis=(1, 2))
        preferred_side = np.where(crowding > 0, -1, 1)
        ties = crowding == 0
        preferred_side[ties] = self.rng.choice((-1, 1), size=int(ties.sum()))
        lateral = (enemy_x[:, None] * _MDY - enemy_y[:, None] * _MDX) / np.maximum(current_distance[:, None], 1)
        score = distance - 0.75 * preferred_side[:, None] * lateral
        score += 1e-3 * self.rng.random(score.shape)
        can_move = action_mask_np(team_obs)[:, :N_MOVES]
        closing_moves = can_move & (distance < current_distance[:, None])
        can_close = closing_moves.any(axis=1)
        moves = np.where(closing_moves, score, np.inf).argmin(axis=1)
        actions[approaching[can_close]] = moves[can_close]
        return actions


class GreenKitingPolicy(RetreatPolicy):
    """Hold a green position, attack nearby enemies and disengage when hurt."""

    def __init__(self, seed=None, noise=0.0):
        super().__init__(seed=seed, noise=noise)
        self.retreat_hp = 0.80

    def _act(self, obs):
        actions = super()._act(obs)
        obs = np.asarray(obs)
        moves = actions < N_MOVES
        enemies = (obs[..., ENEMY] > 0).any(axis=(1, 2))
        healthy = obs[:, CENTER, CENTER, MY_HP] >= self.retreat_hp
        defending = np.flatnonzero(moves & (healthy | ~enemies))
        if not defending.size:
            return actions

        view = obs[defending]
        open_cells = ~((view[..., OBSTACLE] > 0) | (view[..., MY_TEAM] > 0) | (view[..., ENEMY] > 0))
        open_cells[:, CENTER, CENTER] = True
        has_green, y, x = _nearest_cell(open_cells & (view[..., GREEN_ZONE] > 0), self.rng)
        distance = np.hypot(y[:, None] - _MDY, x[:, None] - _MDX)
        pressure = neighbor_counts(view, ENEMY)
        red = view[:, MOVE_ROWS, MOVE_COLS, RED_ZONE] > 0
        score = distance + 3.0 * pressure + 2.0 * red
        legal = action_mask_np(view)[:, :N_MOVES]
        best = np.where(legal, score, np.inf).argmin(axis=1)
        improves = score[np.arange(len(best)), best] < score[:, STAY]
        actions[defending] = np.where(has_green & improves, best, STAY)
        return actions


def make_heuristic(mode, seed, noise):
    if mode == 'green_kiting':
        return GreenKitingPolicy(seed=seed, noise=noise)
    if mode == 'formation':
        return FormationPolicy(seed=seed, noise=noise)
    if mode == 'retreat':
        return RetreatPolicy(seed=seed, noise=noise)
    if mode == 'slow_advance':
        return SlowAdvancePolicy(seed=seed, noise=noise)
    if mode == 'flank':
        return FlankPolicy(seed=seed, noise=noise)
    return HeuristicPolicy(mode, seed=seed, noise=noise)

