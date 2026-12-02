"""Why does the focus-fire heuristic beat the staff base policy?

Ablation study: every variant below changes ONE part of the 'aggressive' heuristic and plays red
against the staff base policy (blue) on hard, on validation seeds (never EVAL_SEED). The base policy
is only an evaluation opponent here; nothing is trained.

Each episode also logs a behaviour fingerprint of both teams (how often an agent with an adjacent
enemy attacks, whether it picks the weakest one, wasted attacks/moves, approach, search) and the
number of alive agents at every step (how fast each side loses units).

    python study.py run      # all experiments -> results/*.json
    python study.py table    # summary table from results/
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np

sys.path.insert(0, "/t/work")
import torch  # noqa: E402
import battle_zones as bz  # noqa: E402
import bz_league as L  # noqa: E402
from bz_league import (ATTACK_COLS, ATTACK_ROWS, CENTER, ENEMY, ENEMY_HP, GREEN_ZONE, MOVE_COLS,  # noqa: E402
                       MOVE_ROWS, MY_HP, MY_TEAM, N_ACTIONS, N_MOVES, OBSTACLE, RED_ZONE, STAY,
                       action_mask_np)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
BASE = "/t/policies/base_policy_hard.pt"
SEED0 = 31_415_000                     # validation seeds of the ladder, not EVAL_SEED
_MDY, _MDX = L._MDY, L._MDX


class Variant(L.Policy):
    """The 'aggressive' heuristic with one switch per ingredient (defaults = the teacher).

    target      : which adjacent enemy to attack: lowest HP | random | highest HP | fixed direction order
    attack_prob : probability to attack when an enemy is adjacent (else the agent moves)
    move        : nearest (step towards the nearest visible enemy) | random | stay | forward (+x only)
    search      : no enemy in sight -> forward (+x) | stay | random
    noise       : share of agents replaced by a random legal action (applied last)
    jitter      : random tie-breaking; False -> first index wins (deterministic)
    heal/avoid  : the 'zone' extras (wounded agents go to green squares; red squares cost 8)
    """

    def __init__(self, target="lowest", attack_prob=1.0, move="nearest", search="forward", noise=0.0,
                 jitter=True, heal=False, avoid_red=False, retreat_hp=0.5, seed=None):
        self.target, self.attack_prob, self.move, self.search = target, attack_prob, move, search
        self.noise, self.jitter, self.heal, self.avoid_red, self.retreat_hp = noise, jitter, heal, avoid_red, retreat_hp
        self.reseed(seed)

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)

    def _random_legal(self, legal_rows):
        s = self.rng.random(legal_rows.shape)
        s[~legal_rows] = -1.0
        return s.argmax(1)

    def act(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        n = len(obs)
        if n == 0:
            return np.zeros(0, np.int64)
        legal = action_mask_np(obs)
        jit = self.rng.random((n, N_ACTIONS)) * (1e-3 if self.jitter else 0.0)
        actions = np.full(n, STAY, dtype=np.int64)

        # 1. attack
        attack_ok = legal[:, N_MOVES:]
        hp = obs[:, ATTACK_ROWS, ATTACK_COLS, ENEMY_HP]
        if self.target == "lowest":
            key = hp
        elif self.target == "highest":
            key = -hp
        elif self.target == "random":
            key = self.rng.random(hp.shape)
        elif self.target == "fixed":
            key = np.broadcast_to(np.arange(8, dtype=np.float64), hp.shape)
        else:
            raise ValueError(self.target)
        cost = np.where(attack_ok, key + jit[:, N_MOVES:], np.inf)
        attacking = attack_ok.any(1) & (self.rng.random(n) < self.attack_prob)
        actions[attacking] = N_MOVES + cost[attacking].argmin(1)
        free = ~attacking

        # 2. move
        if self.move == "stay":
            pass
        elif self.move == "random":
            actions[free] = self._random_legal(legal[free, :N_MOVES])
        else:
            seen, ty, tx = L._nearest_cell(obs[..., ENEMY] > 0, self.rng if self.jitter else None)
            if self.move == "forward":
                seen = np.zeros_like(seen)
            ty = np.where(seen, ty, 0.0)
            tx = np.where(seen, tx, 2.0 * CENTER)
            searching = free & ~seen
            if self.heal:
                my_hp = obs[:, CENTER, CENTER, MY_HP]
                on_green = obs[:, CENTER, CENTER, GREEN_ZONE] > 0
                occupied = (obs[..., MY_TEAM] > 0) | (obs[..., ENEMY] > 0) | (obs[..., OBSTACLE] > 0)
                occupied[:, CENTER, CENTER] = False
                g_found, gy, gx = L._nearest_cell((obs[..., GREEN_ZONE] > 0) & ~occupied, self.rng)
                wounded = free & (my_hp < self.retreat_hp)
                heal_here = wounded & on_green
                go_heal = wounded & ~on_green & g_found
                ty, tx = np.where(go_heal, gy, ty), np.where(go_heal, gx, tx)
                searching = searching & ~go_heal
                free = free & ~heal_here
            mcost = (ty[:, None] - _MDY[None]) ** 2 + (tx[:, None] - _MDX[None]) ** 2
            if self.avoid_red:
                mcost = mcost + 8.0 * (obs[:, MOVE_ROWS, MOVE_COLS, RED_ZONE] > 0)
            mcost = np.where(legal[:, :N_MOVES], mcost + jit[:, :N_MOVES], np.inf)
            chosen = mcost.argmin(1)
            go = free.copy()
            if self.move == "nearest" and self.search != "forward":
                go = free & ~searching
                if self.search == "random":
                    pick = free & searching
                    actions[pick] = self._random_legal(legal[pick, :N_MOVES])
                # search == 'stay': those agents keep STAY
            actions[go] = chosen[go]

        # 3. noise
        if self.noise > 0:
            pick = self.rng.random(n) < self.noise
            if pick.any():
                actions[pick] = self._random_legal(legal[pick])
        return actions


def build(spec, seed=None):
    if spec["kind"] == "variant":
        kw = {k: v for k, v in spec.items() if k != "kind"}
        return Variant(seed=seed, **kw)
    return L.build_policy(spec, seed=seed)


# ---------------------------------------------------------------------------------------------
def fingerprint(obs, act):
    """Behaviour counts for one team at one step (live agents only)."""
    if len(obs) == 0:
        return np.zeros(12)
    legal = action_mask_np(obs)
    att_ok = legal[:, N_MOVES:]
    adj = att_ok.any(1)
    is_att = act >= N_MOVES
    a_idx = np.clip(act - N_MOVES, 0, 7)
    hit = is_att & att_ok[np.arange(len(act)), a_idx]
    hp = obs[:, ATTACK_ROWS, ATTACK_COLS, ENEMY_HP]
    hpm = np.where(att_ok, hp, np.inf)
    hpx = np.where(att_ok, hp, -np.inf)
    multi = hit & ((hpx.max(1) - hpm.min(1)) > 1e-6)          # >= 2 adjacent enemies with different HP
    lowest = multi & (hp[np.arange(len(act)), a_idx] <= hpm.min(1) + 1e-6)
    is_move = (~is_att) & (act != STAY)
    m_idx = np.clip(act, 0, N_MOVES - 1)
    blocked = is_move & ~legal[np.arange(len(act)), m_idx]
    # approach: an enemy is visible but not adjacent -> did the chosen move reduce the distance?
    seen, ty, tx = L._nearest_cell(obs[..., ENEMY] > 0, None)
    far = seen & ~adj
    dy, dx = np.where(is_move, _MDY[m_idx], 0.0), np.where(is_move, _MDX[m_idx], 0.0)
    d_now = ty ** 2 + tx ** 2
    d_new = (ty - dy) ** 2 + (tx - dx) ** 2
    closer = far & (d_new < d_now - 1e-9) & ~blocked
    blind = ~seen
    fwd = blind & is_move & (dx > 0) & ~blocked
    return np.array([len(obs), adj.sum(), (adj & hit).sum(), (is_att & ~hit).sum(), multi.sum(),
                     lowest.sum(), is_move.sum(), blocked.sum(), far.sum(), closer.sum(), blind.sum(),
                     fwd.sum()], dtype=np.float64)


FP_KEYS = ["agent_steps", "adj", "attack_when_adj", "wasted_attacks", "multi_choice", "picked_lowest",
           "moves", "blocked_moves", "far", "approached", "blind", "forward_when_blind"]


def play_logged(env, red, blue, seed):
    obs, _ = env.reset(seed=seed)
    R, B = L.team_names(env, "red"), L.team_names(env, "blue")
    fp = {"red": np.zeros(12), "blue": np.zeros(12)}
    alive = []
    while env.agents:
        live = set(env.agents)
        xr, mr = L.stack_obs(obs, R, live)
        xb, mb = L.stack_obs(obs, B, live)
        ar, ab = np.asarray(red.act(xr)), np.asarray(blue.act(xb))
        alive.append((int(mr.sum()), int(mb.sum())))
        lr, lb = mr > 0, mb > 0
        fp["red"] += fingerprint(xr[lr], ar[lr])
        fp["blue"] += fingerprint(xb[lb], ab[lb])
        actions = {n: int(a) for n, a, m in zip(R, ar, mr) if m}
        actions.update({n: int(a) for n, a, m in zip(B, ab, mb) if m})
        obs, *_ = env.step(actions)
    st = env.get_stats()
    st["fingerprint"] = {side: dict(zip(FP_KEYS, v.tolist())) for side, v in fp.items()}
    st["alive"] = alive
    return st


_ENV = {}


def run_chunk(task):
    name, red_spec, blue_spec, setting, seeds = task
    torch.set_num_threads(1)
    if setting not in _ENV:
        _ENV[setting] = bz.parallel_env(setting, max_cycles=500)
    env = _ENV[setting]
    red, blue = build(red_spec), build(blue_spec)
    out = []
    for s in seeds:
        red.reseed(s)
        blue.reseed(s + 1_000_003)
        out.append((s, play_logged(env, red, blue, s)))
    return name, out


TEACHER = dict(kind="variant")
EXPERIMENTS = {
    # reference rows
    "teacher (aggressive)": TEACHER,
    "zone mode (heal + avoid red)": dict(kind="variant", heal=True, avoid_red=True),
    "base as red": dict(kind="torchscript", path=BASE),
    "random (legal actions)": dict(kind="random", masked=True),
    # which enemy to hit
    "target: random adjacent": dict(kind="variant", target="random"),
    "target: highest HP": dict(kind="variant", target="highest"),
    "target: fixed direction": dict(kind="variant", target="fixed"),
    # attack priority
    "attack only 50% of the time": dict(kind="variant", attack_prob=0.5),
    # movement
    "move: stay (hold the line)": dict(kind="variant", move="stay"),
    "move: random": dict(kind="variant", move="random"),
    "move: forward only (ignore enemies)": dict(kind="variant", move="forward"),
    # search when nobody is visible
    "search: stay": dict(kind="variant", search="stay"),
    "search: random": dict(kind="variant", search="random"),
    # determinism
    "noise 5%": dict(kind="variant", noise=0.05),
    "noise 10%": dict(kind="variant", noise=0.10),
    "noise 20%": dict(kind="variant", noise=0.20),
    "noise 30%": dict(kind="variant", noise=0.30),
    "no tie-break jitter": dict(kind="variant", jitter=False),
    # our trained networks (sampling at T=1, as exported)
    "net: PR-SQL prior (BC)": dict(kind="torchscript", path="/t/work/cands/sq1_prior_hard.pt"),
    "net: PR-SQL soft-Q": dict(kind="torchscript", path="/t/work/cands/sq1_hard.pt"),
    "net: KS-UPGO imitation": dict(kind="torchscript", path="/t/work/cands/bcsym_hard.pt"),
}


def run(n_episodes=30, workers=10, only=None):
    os.makedirs(RESULTS, exist_ok=True)
    seeds = [SEED0 + k for k in range(n_episodes)]
    base = dict(kind="torchscript", path=BASE)
    tasks = []
    for name, spec in EXPERIMENTS.items():
        if only and name not in only:
            continue
        for i in range(0, n_episodes, 5):
            tasks.append((name, spec, base, "hard", seeds[i:i + 5]))
    res = {}
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for name, out in ex.map(run_chunk, tasks):
            res.setdefault(name, []).extend(out)
    for name, out in res.items():
        out.sort(key=lambda p: p[0])
        fn = os.path.join(RESULTS, slug(name) + ".json")
        json.dump(dict(name=name, spec=EXPERIMENTS[name], opponent="staff base (blue), hard",
                       seeds=[s for s, _ in out], episodes=[e for _, e in out]), open(fn, "w"))
    print(f"done {len(tasks)} tasks in {(time.time() - t0) / 60:.1f} min")


def slug(name):
    return "".join(c if c.isalnum() else "_" for c in name).strip("_").lower()


def summarize(name):
    d = json.load(open(os.path.join(RESULTS, slug(name) + ".json")))
    eps = d["episodes"]
    terms = L.episode_terms(eps)
    win = np.mean([e["winner"] == "red" for e in eps])
    k = 100 * np.mean([e["red_kills"] / e["n_blue"] for e in eps])
    de = 100 * np.mean([e["red_deaths"] / e["n_red"] for e in eps])
    ln = np.median([e["frames"] for e in eps])
    lo, hi = L.bootstrap_ci([terms])
    f = {s: np.sum([[e["fingerprint"][s][k_] for k_ in FP_KEYS] for e in eps], 0) for s in ("red", "blue")}
    g = dict(zip(FP_KEYS, f["red"]))
    gb = dict(zip(FP_KEYS, f["blue"]))
    ratio = lambda a, b: float(a / b) if b > 0 else float("nan")
    return dict(name=name, n=len(eps), term=float(terms.mean()), ci=(lo, hi), win=float(win), kill=float(k),
                death=float(de), len_median=float(ln),
                red_attack_when_adj=ratio(g["attack_when_adj"], g["adj"]),
                red_lowest=ratio(g["picked_lowest"], g["multi_choice"]),
                red_wasted_att=ratio(g["wasted_attacks"], g["agent_steps"]),
                red_blocked=ratio(g["blocked_moves"], g["moves"]),
                red_approach=ratio(g["approached"], g["far"]),
                red_fwd_blind=ratio(g["forward_when_blind"], g["blind"]),
                blue_attack_when_adj=ratio(gb["attack_when_adj"], gb["adj"]),
                blue_lowest=ratio(gb["picked_lowest"], gb["multi_choice"]),
                blue_wasted_att=ratio(gb["wasted_attacks"], gb["agent_steps"]),
                blue_blocked=ratio(gb["blocked_moves"], gb["moves"]),
                blue_approach=ratio(gb["approached"], gb["far"]))


def table():
    rows = [summarize(n) for n in EXPERIMENTS if os.path.exists(os.path.join(RESULTS, slug(n) + ".json"))]
    json.dump(rows, open(os.path.join(RESULTS, "summary.json"), "w"), indent=1)
    print(f"{'variant (red) vs base (blue)':<36}{'term':>7}{'95% CI':>15}{'win':>6}{'kill':>6}{'death':>6}{'len':>5}"
          f"{'att|adj':>8}{'lowest':>7}{'waste':>6}{'appr':>6}{'blind+x':>8}")
    for r in rows:
        print(f"{r['name']:<36}{r['term']:7.3f}  [{r['ci'][0]:.3f},{r['ci'][1]:.3f}]{100*r['win']:6.0f}"
              f"{r['kill']:6.1f}{r['death']:6.1f}{r['len_median']:5.0f}{r['red_attack_when_adj']:8.2f}"
              f"{r['red_lowest']:7.2f}{r['red_wasted_att']:6.2f}{r['red_approach']:6.2f}{r['red_fwd_blind']:8.2f}")
    r = rows[0]
    print(f"\nbase as blue (in the teacher's games): attack|adj {r['blue_attack_when_adj']:.2f}, lowest "
          f"{r['blue_lowest']:.2f}, wasted attacks/agent-step {r['blue_wasted_att']:.2f}, blocked moves "
          f"{r['blue_blocked']:.2f}, approach {r['blue_approach']:.2f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        run(n_episodes=int(os.environ.get("EPISODES", "30")), workers=int(os.environ.get("WORKERS", "10")))
        table()
    else:
        table()
