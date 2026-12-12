"""MAT-Dec + switchable tricks, for one-trick-at-a-time ablations (see README.md).

Same algorithm as ../matdec/matdec.py (the basic version, left untouched); every trick is a key
of CFG that is off by default and is marked in the code with  # [trick: <name>].

    python matdec_tricks.py <trick> <seed> <minutes> <out_dir> ['{"json": "overrides"}']
        <trick> is a key of TRICKS (ROUND=1, default), TRICKS2 (ROUND=2) or TRICKS3 (ROUND=3),
        or any name when overrides are given
        -> <out_dir>/<trick>_s<seed>/{history.json, ckpt_*.pt}

The staff base policy is never used here (only by the evaluation script, for reporting).
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "rl_ablation"))
from ablate import Collector, Head, Trunk, done_flags, episode_summary, export, make_league, reward_fn  # noqa: E402
import bz_league as L  # noqa: E402

CFG = dict(
    # ---- identical to the basic MAT-Dec
    n_envs=8, max_cycles=500, gamma=0.98, threads=4, ckpt_every_min=5.0,
    kit_reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02), approach_coef=0.05,
    channels=32, hidden=128, critic_channels=16, d_model=64, n_heads=4, n_layers=2,
    rollout_len=64, lam=0.95, clip=0.2, value_clip=0.2, epochs=4, minibatch_envsteps=32,
    lr_actor=3e-4, lr_critic=5e-4, entropy_coef=0.01, max_grad_norm=1.0, agent_frac=0.25,
    # ---- tricks (all off)
    critic_every=1,          # [trick: critic_sub]    train the critic on 1 of every k minibatches
    state_token=False,       # [trick: state_token]   extra critic token from the 45x45 global state
    valuenorm=False,         # [trick: valuenorm]     critic learns normalised returns (MAPPO's ValueNorm)
    valuenorm_beta=0.99,
    time_coef=0.0,           # [trick: time_penalty]  -time_coef per live agent per step
    team_mix=0.0,            # [trick: team_reward]   r_i <- (1-a) r_i + a * mean of the team's rewards
    entropy_end=None,        # [trick: entropy_decay] entropy coef linearly to this value over the budget
    opponents="random",      # [trick: self_play | curriculum | mixed_opp | anchored_self_play]
    snapshot_every_min=3.0, self_play_latest=0.3, max_snapshots=6,
    snapshot_start_min=0.0,  # [trick: anchored_self_play] first snapshot only after this many minutes
    cur_start=1.0, cur_step=0.1, cur_min=0.0, cur_up=0.75, cur_down=0.4, cur_window=24,
    # ---- round 3 tricks (all off; theory in ROUND3.md). value_clip=None turns value clipping off.
    lr_anneal=False,          # [trick: lr_anneal]         both learning rates linearly to 0 over the budget
    kl_target=None,           # [trick: kl_adaptive_lr]    actor lr x1.5 / /1.5 to keep the PPO KL near this
    kl_lr_max=5.0,            #                            ... the actor lr never above kl_lr_max x lr_actor
    dual_clip=None,           # [trick: dual_clip]         for A<0 the PPO objective is bounded below by c*A
    value_loss="mse",         # [trick: huber_v]           "huber": Huber critic loss with huber_delta
    huber_delta=1.0,
    orth_init=False,          # [trick: orth_init]         orthogonal init (gain sqrt 2) of the conv/linear trunks
    timeout_bootstrap=False,  # [trick: timeout_bootstrap] a time-limit end is not terminal: bootstrap with V
    timeout_penalty=0.0,      # [trick: timeout_pen]       -this to every live agent when the episode times out
    mix_start_min=10.0,       # [trick: late_mixed]        Random only, the mixed opponents from this minute on
    hold_noise=0.2,           # [trick: random_hold]       Random + a static 'hold' line with this noise
    # ---- round 5: the strong league (bz_league strong heuristics), see ROUND5.md
    switch_entropy=None,      # [trick: strong_gated]  switch Random -> strong league once the policy entropy
    switch_patience=3,        #                         stayed below this for switch_patience iterations
    strong_noises=(0.5, 0.3, 0.1, 0.0),   # [trick: strong_*] noise levels of each strong heuristic
    random_share=0.1,         # [trick: strong_*]       share of Random games after the switch
    # ---- round 6: imitation warm start from one of our own strong heuristics (never the staff base), see ROUND6.md
    bc_teacher=None,          # [trick: bc_* | ks_*] heuristic mode imitated by DAgger before the RL phase
    bc_minutes=8.0,           #   DAgger length (counts in the training budget)
    bc_rollout=32, bc_epochs=3, bc_lr=1e-3,
    bc_beta_end=0.2,          #   share of envs driven by the teacher: 1 -> bc_beta_end (the rest by the student)
    bc_smooth=0.05,           #   label smoothing over the LEGAL actions only (keeps some entropy for PPO)
    critic_warmup_iters=0,    # [trick: bc_*] first RL iterations train the critic only (the actor keeps its BC weights)
    ks_start=0.0,             # [trick: ks_*] kickstarting: + ks * CE(teacher action) in the actor loss,
    ks_end_min=30.0,          #   ks linearly from ks_start to 0 at this training minute
)

TRICKS = {
    "baseline": {},
    "critic_sub": dict(critic_every=4),
    "state_token": dict(state_token=True),
    "valuenorm": dict(valuenorm=True),
    "epochs8": dict(epochs=8),
    "lr_x3": dict(lr_actor=9e-4, lr_critic=1.5e-3),
    "all_agents": dict(agent_frac=1.0),
    "time_penalty": dict(time_coef=0.005),
    "team_reward": dict(team_mix=0.5),
    "entropy_decay": dict(entropy_end=0.0),
    "self_play": dict(opponents="self_play"),
    "curriculum": dict(opponents="curriculum"),
}
# tricks that change the same thing: a combination takes at most one of each group
EXCLUSIVE = [("self_play", "curriculum"), ("lr_x3", "epochs8")]

# ---- round 2: every config is built on the round-1 combo (the new baseline), see ROUND2.md
COMBO1 = dict(team_mix=0.5, time_coef=0.005, critic_every=4)
TRICKS2 = {name: dict(COMBO1, **extra) for name, extra in {
    "baseline": {},
    "critic_every8": dict(critic_every=8),
    "small_critic": dict(d_model=32, n_layers=1),
    "epochs2": dict(epochs=2),
    "valuenorm_slow": dict(valuenorm=True, valuenorm_beta=0.999),
    "team_mix1": dict(team_mix=1.0),
    "time_x2": dict(time_coef=0.01),
    "mixed_opp": dict(opponents="mixed"),
    "anchored_self_play": dict(opponents="mixed+self", snapshot_start_min=10.0),
    "curriculum_fast": dict(opponents="curriculum", cur_up=0.6, cur_window=8, cur_step=0.2),
    "lam_0.9": dict(lam=0.9),
}.items()}
EXCLUSIVE2 = [("mixed_opp", "anchored_self_play", "curriculum_fast"), ("critic_every8", "small_critic", "epochs2"),
              ("team_mix1",), ("time_x2",)]

# ---- round 3: same baseline as round 2 (combo1), one change each; theory and hypotheses in ROUND3.md
TRICKS3 = {name: dict(COMBO1, **extra) for name, extra in {
    "baseline": {},
    # PPO optimisation
    "lr_anneal": dict(lr_anneal=True),
    "kl_adaptive_lr": dict(kl_target=0.016),
    "clip_0.3": dict(clip=0.3),
    "dual_clip": dict(dual_clip=3.0),
    "ent_0.003": dict(entropy_coef=0.003),
    "orth_init": dict(orth_init=True),
    # critic
    "no_value_clip": dict(value_clip=None),
    "huber_v": dict(value_loss="huber"),
    "gamma_0.99": dict(gamma=0.99),
    "timeout_bootstrap": dict(timeout_bootstrap=True),
    # data per update / speed
    "mb64": dict(minibatch_envsteps=64),
    "agent_frac_0.125": dict(agent_frac=0.125),
    "rollout_32": dict(rollout_len=32),
    # reward
    "timeout_pen": dict(timeout_penalty=0.5),
    "team_mix_0.25": dict(team_mix=0.25),
    "team_mix_0.75": dict(team_mix=0.75),
    "approach_x2": dict(approach_coef=0.1),
    # opponents
    "late_mixed": dict(opponents="late_mixed"),
    "random_hold": dict(opponents="random+hold"),
}.items()}
EXCLUSIVE3 = [("lr_anneal", "kl_adaptive_lr", "clip_0.3"), ("mb64", "agent_frac_0.125", "rollout_32"),
              ("timeout_bootstrap", "timeout_pen"), ("team_mix_0.25", "team_mix_0.75"), ("late_mixed", "random_hold")]

# ---- round 4: long runs (learning curves / convergence), see ROUND4.md. Ideas that may be slow early but
# better late; the late_* configs are identical to the baseline for their first 60 minutes.
TRICKS4 = {name: dict(COMBO1, **extra) for name, extra in {
    "baseline": {},
    "lr_anneal": dict(lr_anneal=True),
    "late_mixed60": dict(opponents="late_mixed", mix_start_min=60.0),
    "late_self60": dict(opponents="self_play", snapshot_start_min=60.0, snapshot_every_min=10.0),
    "big_actor": dict(channels=64, hidden=256),
}.items()}
# run order: every batch of 3 concurrent runs mixes configs; the baseline gets 4 seeds, the others 2
RUNS4 = [("baseline", 1), ("lr_anneal", 1), ("late_mixed60", 1), ("late_self60", 1), ("big_actor", 1), ("baseline", 2),
         ("lr_anneal", 2), ("late_mixed60", 2), ("late_self60", 2), ("big_actor", 2), ("baseline", 3), ("baseline", 4)]

# ---- round 5: train against the strong league (commander / crescent / lanchester at several noise levels,
# aggressive at 0.5 / 0.2, a little Random), opponents picked by PFSP p(1-p). See ROUND5.md.
TRICKS5 = {name: dict(COMBO1, **extra) for name, extra in {
    "strong_gated": dict(opponents="strong", switch_entropy=1.0, mix_start_min=60.0),  # switch after the transition
    "strong60": dict(opponents="strong", mix_start_min=60.0),                          # as late_mixed60
    "strong_early": dict(opponents="strong", mix_start_min=0.0),                       # from the first episode
}.items()}
RUNS5 = [("strong_gated", 1), ("strong60", 1), ("strong_early", 1),
         ("strong_gated", 2), ("strong60", 2), ("strong_early", 2)]

# ---- round 6: skip the cold start by imitating a strong heuristic, then PPO against the strong league from the
# first RL iteration (the policy is no longer passive, so hard opponents should not hurt any more). See ROUND6.md.
BC_BASE = dict(opponents="strong", mix_start_min=0.0, critic_warmup_iters=5)
TRICKS6 = {name: dict(COMBO1, **BC_BASE, **extra) for name, extra in {
    "ks_lanchester": dict(bc_teacher="lanchester", ks_start=1.0),   # DAgger + decaying CE to the teacher
    "bc_lanchester": dict(bc_teacher="lanchester", ks_start=0.0),   # DAgger warm start only
    "ks_soft": dict(bc_teacher="lanchester", ks_start=1.0, bc_smooth=0.3),  # softer targets: keep entropy for PPO
}.items()}
RUNS6 = [("ks_lanchester", 1), ("bc_lanchester", 1), ("ks_soft", 1),
         ("ks_lanchester", 2), ("bc_lanchester", 2), ("ks_soft", 2)]

ROUND = int(os.environ.get("ROUND", "1"))
ACTIVE, ACTIVE_EXCLUSIVE = {1: (TRICKS, EXCLUSIVE), 2: (TRICKS2, EXCLUSIVE2), 3: (TRICKS3, EXCLUSIVE3),
                            4: (TRICKS4, []), 5: (TRICKS5, []), 6: (TRICKS6, [])}[ROUND]


# ---------------------------------------------------------------------------------------------
# Critic
# ---------------------------------------------------------------------------------------------
class TransformerCritic(nn.Module):
    """V_i(o_1..o_N [, s]): one token per red agent (dead ones masked), optionally a state token."""

    def __init__(self, c, d, heads, layers, state_token=False):
        super().__init__()
        self.embed = Trunk(c, d)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.v = nn.Linear(d, 1)
        self.state_token = state_token
        if state_token:  # [trick: state_token] the 45x45 map, avg-pooled to 15x15, as one more token
            self.glob = nn.Sequential(nn.Conv2d(7, c, 3, padding=1), nn.ReLU(), nn.Conv2d(c, c, 3, stride=2), nn.ReLU(),
                                      nn.Flatten(), nn.Linear(c * 7 * 7, d), nn.ReLU())

    def forward(self, obs, alive, state=None):
        """obs (B,N,13,13,7), alive (B,N), state (B,45,45,7) or None -> values (B,N)."""
        B, N = alive.shape
        tok = self.embed(obs.reshape(B * N, 13, 13, 7)).view(B, N, -1)
        pad = alive <= 0
        if self.state_token:
            g = self.glob(F.avg_pool2d(state.permute(0, 3, 1, 2).contiguous(), 3)).unsqueeze(1)
            tok = torch.cat([g, tok], 1)
            pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool), pad], 1)
        pad = pad & ~pad.all(1, keepdim=True)
        h = self.encoder(tok, src_key_padding_mask=pad)
        return self.v(h[:, 1:] if self.state_token else h).squeeze(-1)


class ValueNorm:
    """[trick: valuenorm] debiased running mean/std of the returns (as MAPPO's ValueNorm)."""

    def __init__(self, beta):
        self.beta, self.m, self.m2, self.w = beta, 0.0, 0.0, 0.0

    def update(self, x):
        b = self.beta
        self.m = b * self.m + (1 - b) * float(x.mean())
        self.m2 = b * self.m2 + (1 - b) * float((x ** 2).mean())
        self.w = b * self.w + (1 - b)

    def stats(self):
        if self.w == 0:
            return 0.0, 1.0
        mean = self.m / self.w
        return mean, max(self.m2 / self.w - mean ** 2, 1e-4) ** 0.5

    def normalize(self, x):
        mean, std = self.stats()
        return (x - mean) / std

    def denormalize(self, x):
        mean, std = self.stats()
        return x * std + mean


# ---------------------------------------------------------------------------------------------
# Opponents
# ---------------------------------------------------------------------------------------------
class CurriculumLeague:
    """[trick: curriculum] the aggressive heuristic with a share `noise` of random legal actions.
    noise starts at 1 (a masked random player) and drops by cur_step whenever the learner's mean
    S_B term over the last cur_window episodes is above cur_up (rises again below cur_down)."""

    def __init__(self, seed, cfg):
        self.cfg, self.seed, self.noise = cfg, seed, cfg["cur_start"]
        self.policies, self.recent, self.trace = {}, [], []

    def name(self):
        return f"aggr@{self.noise:.1f}"

    def sample(self):
        key = round(self.noise, 2)
        if key not in self.policies:
            self.policies[key] = L.HeuristicPolicy("aggressive", seed=self.seed + int(key * 100), noise=key)
        return self.name(), self.policies[key]

    def report(self, name, stats):
        if name != self.name():
            return
        c = self.cfg
        self.recent = (self.recent + [float(L.episode_terms([stats])[0])])[-c["cur_window"]:]
        if len(self.recent) < c["cur_window"]:
            return
        m, old = float(np.mean(self.recent)), self.noise
        if m > c["cur_up"]:
            self.noise = max(c["cur_min"], round(self.noise - c["cur_step"], 2))
        elif m < c["cur_down"]:
            self.noise = min(1.0, round(self.noise + c["cur_step"], 2))
        if self.noise != old:
            self.recent = []
            self.trace.append(dict(env_steps=stats.get("env_steps"), noise=self.noise, after_mean=round(m, 3)))

    def add_snapshot(self, module):
        pass

    def summary(self):
        return dict(noise=self.noise, trace=self.trace)


class SwitchLeague:
    """[trick: late_mixed] one league until `start` seconds of training, another one after that.
    Episodes are reported to both (a League ignores names it does not know)."""

    def __init__(self, first, second, start, clock):
        self.first, self.second, self.start, self.clock = first, second, start, clock
        self.switched_at_min = None

    def trigger(self):
        """[trick: strong_gated] switch now (earlier than `start`)."""
        self.start = min(self.start, self.clock())

    def sample(self):
        if self.clock() < self.start:
            return self.first.sample()
        if self.switched_at_min is None:
            self.switched_at_min = round(self.clock() / 60.0, 2)
        return self.second.sample()

    def report(self, name, stats):
        self.first.report(name, stats)
        self.second.report(name, stats)

    def add_snapshot(self, module):
        pass

    def summary(self):
        return dict(switched_at_min=self.switched_at_min, first=self.first.summary(), second=self.second.summary())


def mixed_league(cfg, seed):
    # fixed anchors: Random + aggressive heuristic with 50% and 20% random actions (+ own snapshots later)
    lg = L.League(seed=seed, pfsp="uniform", max_snapshots=cfg["max_snapshots"], latest_prob=0.0)
    lg.add("random", L.RandomPolicy(seed=seed + 20), kind="random")
    for nz in (0.5, 0.2):
        lg.add(f"aggr@{nz}", L.HeuristicPolicy("aggressive", seed=seed + int(nz * 100), noise=nz), kind="heuristic")
    return lg


def strong_league(cfg, seed):
    """[trick: strong_*] Random (random_share of the games) + aggressive@0.5/0.2 + every training-side strong
    heuristic (commander, crescent, lanchester) at each of strong_noises. PFSP 'variance' p(1-p): most games go to
    the opponents the learner beats about half the time, so the noise level climbs with the learner's skill.
    hedgehog and zoneeco are never used here (held out for evaluation)."""
    lg = L.League(seed=seed, pfsp="variance", group_share={"random": cfg["random_share"],
                                                            "heuristic": 1.0 - cfg["random_share"]})
    lg.add("random", L.RandomPolicy(seed=seed + 20), kind="random")
    for nz in (0.5, 0.2):
        lg.add(f"aggr@{nz}", L.HeuristicPolicy("aggressive", seed=seed + int(nz * 100), noise=nz), kind="heuristic")
    for i, mode in enumerate(L.HeuristicPolicy.STRONG_TRAIN):
        for j, nz in enumerate(cfg["strong_noises"]):
            lg.add(f"{mode}@{nz}", L.HeuristicPolicy(mode, seed=seed + 1000 + 10 * i + j, noise=nz), kind="heuristic")
    return lg


def build_opponents(cfg, seed, clock=None):
    if cfg["opponents"] == "curriculum":
        return CurriculumLeague(seed, cfg)
    if cfg["opponents"] in ("mixed", "mixed+self"):  # [trick: mixed_opp | anchored_self_play]
        return mixed_league(cfg, seed)
    if cfg["opponents"] == "strong":  # [trick: strong_*] Random first, the strong league from mix_start_min
        if cfg["mix_start_min"] <= 0:
            return strong_league(cfg, seed)
        return SwitchLeague(make_league("random", seed), strong_league(cfg, seed), cfg["mix_start_min"] * 60.0, clock)
    if cfg["opponents"] == "late_mixed":  # [trick: late_mixed] Random alone first, then the mixed anchors
        return SwitchLeague(make_league("random", seed), mixed_league(cfg, seed), cfg["mix_start_min"] * 60.0, clock)
    if cfg["opponents"] == "random+hold":  # [trick: random_hold] Random + a static line that must be broken
        lg = L.League(seed=seed, pfsp="uniform")
        lg.add("random", L.RandomPolicy(seed=seed + 20), kind="random")
        lg.add(f"hold@{cfg['hold_noise']}", L.HeuristicPolicy("hold", seed=seed + 77, noise=cfg["hold_noise"]),
               kind="heuristic")
        return lg
    if cfg["opponents"] == "self_play":  # [trick: self_play] Random + frozen copies of the learner
        lg = L.League(seed=seed, pfsp="uniform", max_snapshots=cfg["max_snapshots"], latest_prob=cfg["self_play_latest"])
        lg.add("random", L.RandomPolicy(seed=seed + 20), kind="random")
        return lg
    return make_league("random", seed)


# ---------------------------------------------------------------------------------------------
# Imitation warm start (round 6)
# ---------------------------------------------------------------------------------------------
def smoothed_ce(logits, target, smooth):
    """Cross-entropy to the teacher's action with label smoothing over the legal actions only
    (masked logits are -1e9: plain label smoothing would put mass on them -> huge loss)."""
    logp = F.log_softmax(logits, -1).clamp(min=-50.0)
    nll = -logp.gather(1, target[:, None]).squeeze(1)
    if smooth <= 0:
        return nll.mean()
    legal = (logits > -1e8).float()
    uni = -(logp * legal).sum(-1) / legal.sum(-1).clamp(min=1.0)
    return ((1 - smooth) * nll + smooth * uni).mean()


def imitation(actor, teacher, col, league, cfg, seed, history, elapsed):
    """[trick: bc_* | ks_*] DAgger: the teacher drives a share beta of the envs (1 -> bc_beta_end), the student the
    rest; every visited red state is labelled with the teacher's action. Opponents come from the training league."""
    K, N = col.K, col.N
    rng = np.random.default_rng(seed + 11)
    opt = torch.optim.Adam(actor.parameters(), lr=cfg["bc_lr"], eps=1e-5)
    t0, seconds = time.monotonic(), cfg["bc_minutes"] * 60.0
    while time.monotonic() - t0 < seconds:
        beta = 1.0 + (cfg["bc_beta_end"] - 1.0) * min(1.0, (time.monotonic() - t0) / seconds)
        X, Y, agree = [], [], []
        for _ in range(cfg["bc_rollout"]):
            x, m = col.out["x"], col.out["m"]
            flat = x.reshape(K * N, 13, 13, 7)
            teach = np.asarray(teacher.act(flat)).reshape(K, N)
            with torch.no_grad():
                student = torch.distributions.Categorical(logits=actor(torch.as_tensor(flat))).sample().view(K, N).numpy()
            drive = rng.random(K) < beta
            X.append(x[m > 0])
            Y.append(teach[m > 0])
            agree.append(float((student == teach)[m > 0].mean()) if m.sum() else 0.0)
            col.step(np.where(drive[:, None], teach, student))
        X, Y = torch.as_tensor(np.concatenate(X)), torch.as_tensor(np.concatenate(Y), dtype=torch.long)
        for _ in range(cfg["bc_epochs"]):
            perm = torch.randperm(len(X))
            for i in range(0, len(X), 4096):
                idx = perm[i:i + 4096]
                logits = actor(X[idx])
                loss = smoothed_ce(logits, Y[idx], cfg["bc_smooth"])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), cfg["max_grad_norm"])
                opt.step()
        with torch.no_grad():
            ent = torch.distributions.Categorical(logits=actor(X[:4096])).entropy().mean().item()
        s = episode_summary(col.episodes[-40:])
        history.append(dict(phase="imitation", minutes=elapsed() / 60.0, env_steps=col.env_steps,
                            episodes=len(col.episodes), term40=s.get("term"), win40=s.get("win"), beta=beta,
                            bc_loss=float(loss.item()), agree=float(np.mean(agree)), entropy=ent))
        h = history[-1]
        print(f"{h['minutes']:5.1f} min  BC  loss {h['bc_loss']:.3f}  agree {h['agree']:.2f}  ent {ent:.2f}  "
              f"beta {beta:.2f}  term40 {h['term40']}", flush=True)
    # the league's PFSP scores were earned by the teacher (it drove most games): start them afresh
    for lg in (league.first, league.second) if isinstance(league, SwitchLeague) else (league,):
        for mem in getattr(lg, "members", {}).values():
            mem.results.clear()


# ---------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def gae(rew, done, alive, values, v_boot, gamma, lam, trunc=None):
    """trunc (T,K,N) or None: [trick: timeout_bootstrap] agents alive when the episode hit the time limit.
    Their step still cuts the lambda-trace (the next row is a new episode) but is bootstrapped with
    gamma * V(s_t), the closest available stand-in for V(s_{t+1}) of the lost final observation."""
    T = rew.shape[0]
    adv, last = torch.zeros_like(rew), torch.zeros_like(v_boot)
    for t in reversed(range(T)):
        v_next = v_boot if t == T - 1 else values[t + 1]
        nonterm = 1.0 - done[t]
        boot = gamma * nonterm * v_next
        if trunc is not None:
            boot = boot + gamma * trunc[t] * values[t]
        delta = rew[t] + boot - values[t]
        last = (delta + gamma * lam * nonterm * last) * alive[t]
        adv[t] = last
    return adv, adv + values


def train(trick, seed, minutes, out_dir, overrides=None):
    over = dict(ACTIVE.get(trick, {}), **(overrides or {}))
    unknown = set(over) - set(CFG)
    assert not unknown, f"unknown config keys {unknown}"
    cfg = dict(CFG, **over)
    run_dir = os.path.join(out_dir, f"{trick}_s{seed}")
    os.makedirs(run_dir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(cfg["threads"])
    t0, budget = time.monotonic(), minutes * 60.0
    elapsed = lambda: time.monotonic() - t0

    league = build_opponents(cfg, seed, elapsed)
    venv = L.ParallelBattleEnv("hard", n_envs=cfg["n_envs"], seed=seed, reward_args=cfg["kit_reward_args"],
                               max_cycles=cfg["max_cycles"], return_state=cfg["state_token"])
    col = Collector(venv, league)
    K, N, T = col.K, col.N, cfg["rollout_len"]
    rcfg = dict(gamma=cfg["gamma"], approach_coef=cfg["approach_coef"])

    actor = Head(cfg["channels"], cfg["hidden"], symmetric=False, mask=True)
    critic = TransformerCritic(cfg["critic_channels"], cfg["d_model"], cfg["n_heads"], cfg["n_layers"], cfg["state_token"])
    if cfg["orth_init"]:  # [trick: orth_init] the policy output layer keeps its small (0.01) orthogonal init
        for trunk in (actor.trunk, critic.embed):
            for mod in trunk.modules():
                if isinstance(mod, (nn.Conv2d, nn.Linear)):
                    nn.init.orthogonal_(mod.weight, 2 ** 0.5)
                    nn.init.zeros_(mod.bias)
    opt_a = torch.optim.Adam(actor.parameters(), lr=cfg["lr_actor"], eps=1e-5)
    opt_c = torch.optim.Adam(critic.parameters(), lr=cfg["lr_critic"], eps=1e-5)
    vnorm = ValueNorm(cfg["valuenorm_beta"]) if cfg["valuenorm"] else None
    teacher = L.HeuristicPolicy(cfg["bc_teacher"], seed=seed + 7) if cfg["bc_teacher"] else None

    history, ckpts, iter_time, lr_mult, low_ent = [], [], None, 1.0, 0
    next_ckpt, next_snap = cfg["ckpt_every_min"] * 60.0, cfg["snapshot_every_min"] * 60.0

    def checkpoint():
        m = round(elapsed() / 60.0, 1)
        path = os.path.join(run_dir, f"ckpt_{m:04.1f}.pt")
        export(actor, path)
        ckpts.append(dict(minutes=m, env_steps=col.env_steps, path=os.path.basename(path)))

    def critic_values(o, al, st):
        return critic(o, al, st)

    def vloss(pred, tgt):
        if cfg["value_loss"] == "huber":  # [trick: huber_v]
            return F.huber_loss(pred, tgt, reduction="none", delta=cfg["huber_delta"])
        return (pred - tgt) ** 2

    if teacher is not None:   # [trick: bc_* | ks_*] imitation warm start (inside the budget)
        imitation(actor, teacher, col, league, cfg, seed, history, elapsed)
        checkpoint()          # the pure-imitation policy, for the curve
    rl_iter = 0

    while elapsed() + (iter_time or 0.0) * 1.2 < budget:
        ti = time.monotonic()
        warm = rl_iter < cfg["critic_warmup_iters"]   # [trick: bc_*] critic only: a random critic would wreck BC
        ks_w = 0.0
        if teacher is not None and cfg["ks_start"] > 0:   # [trick: ks_*]
            ks_w = cfg["ks_start"] * max(0.0, 1.0 - elapsed() / (cfg["ks_end_min"] * 60.0))
        ent_coef = cfg["entropy_coef"]
        if cfg["entropy_end"] is not None:  # [trick: entropy_decay]
            ent_coef += (cfg["entropy_end"] - cfg["entropy_coef"]) * min(1.0, elapsed() / budget)
        frac = max(0.0, 1.0 - elapsed() / budget) if cfg["lr_anneal"] else 1.0  # [trick: lr_anneal]
        for g in opt_a.param_groups:
            g["lr"] = cfg["lr_actor"] * lr_mult * frac                         # lr_mult: [trick: kl_adaptive_lr]
        for g in opt_c.param_groups:
            g["lr"] = cfg["lr_critic"] * frac
        # ---------------- 1. rollout
        obs_b = torch.zeros(T, K, N, 13, 13, 7, dtype=torch.float16)
        st_b = torch.zeros(T, K, 45, 45, 7, dtype=torch.float16) if cfg["state_token"] else None
        act_b = torch.zeros(T, K, N, dtype=torch.long)
        teach_b = torch.zeros(T, K, N, dtype=torch.long) if ks_w > 0 else None
        lp_b, rew_b, done_b, alive_b, trunc_b = (torch.zeros(T, K, N) for _ in range(5))
        for t in range(T):
            xt = torch.as_tensor(col.out["x"]).view(K * N, 13, 13, 7)
            with torch.no_grad():
                dist = torch.distributions.Categorical(logits=actor(xt))
                a = dist.sample()
            if teach_b is not None:   # [trick: ks_*] the teacher's action in every visited state
                teach_b[t] = torch.as_tensor(np.asarray(teacher.act(xt.numpy())).reshape(K, N))
            prev, new, losses = col.step(a.view(K, N).numpy())
            m = prev["m"]
            obs_b[t] = xt.view(K, N, 13, 13, 7).half()
            if st_b is not None:
                st_b[t] = torch.as_tensor(prev["state"]).half()
            act_b[t], lp_b[t] = a.view(K, N), dist.log_prob(a).view(K, N)
            r = reward_fn(dict(reward="kit"), rcfg, prev, new, losses, m)
            if cfg["team_mix"] > 0:  # [trick: team_reward]
                team = (r * m).sum(1, keepdims=True) / np.maximum(m.sum(1, keepdims=True), 1.0)
                r = (1 - cfg["team_mix"]) * r + cfg["team_mix"] * team * m
            if cfg["time_coef"] > 0:  # [trick: time_penalty]
                r = r - cfg["time_coef"] * m
            trunc = np.zeros_like(r)  # live agents of envs that just hit the time limit (winner = more survivors)
            for k in np.flatnonzero(new["finished"]):
                if new["stats"][k]["frames"] >= cfg["max_cycles"]:
                    trunc[k] = m[k]
            if cfg["timeout_penalty"] > 0:  # [trick: timeout_pen]
                r = r - cfg["timeout_penalty"] * trunc
            trunc_b[t] = torch.as_tensor(trunc)
            rew_b[t] = torch.as_tensor(r, dtype=torch.float32)
            done_b[t] = torch.as_tensor(done_flags(new, m))
            alive_b[t] = torch.as_tensor(m)
        last = col.out
        t_collect = time.monotonic() - ti

        # ---------------- 2. values (raw = critic output; normalised space if valuenorm)
        flat_obs, flat_alive = obs_b.view(T * K, N, 13, 13, 7), alive_b.view(T * K, N)
        flat_st = st_b.view(T * K, 45, 45, 7) if st_b is not None else None
        with torch.no_grad():
            raw = torch.cat([critic_values(flat_obs[i:i + 64].float(), flat_alive[i:i + 64],
                                           flat_st[i:i + 64].float() if flat_st is not None else None)
                             for i in range(0, T * K, 64)]).view(T, K, N)
            m_last = torch.as_tensor(last["m"])
            raw_boot = critic_values(torch.as_tensor(last["x"]), m_last,
                                     torch.as_tensor(last["state"]) if cfg["state_token"] else None)
        values = vnorm.denormalize(raw) if vnorm else raw
        v_boot = (vnorm.denormalize(raw_boot) if vnorm else raw_boot) * m_last
        adv, ret = gae(rew_b, done_b, alive_b, values, v_boot, cfg["gamma"], cfg["lam"],
                       trunc_b if cfg["timeout_bootstrap"] else None)
        live = alive_b > 0
        adv = (adv - adv[live].mean()) / (adv[live].std() + 1e-8)
        if vnorm:  # [trick: valuenorm] update the statistics, then regress on normalised returns
            vnorm.update(ret[live])
            target = vnorm.normalize(ret)
        else:
            target = ret
        t_values = time.monotonic() - ti - t_collect

        # ---------------- 3. PPO epochs (a minibatch = whole env-steps: the critic needs every token)
        Ns = max(1, int(round(N * cfg["agent_frac"])))
        f_act, f_lp, f_adv = act_b.view(T * K, N), lp_b.view(T * K, N), adv.view(T * K, N)
        f_tgt, f_raw = target.view(T * K, N), raw.view(T * K, N)
        f_teach = teach_b.view(T * K, N) if teach_b is not None else None
        logs, n_mb, lv_logs = [], 0, []
        for _ in range(cfg["epochs"]):
            perm = torch.randperm(T * K)
            for i in range(0, T * K, cfg["minibatch_envsteps"]):
                rows = perm[i:i + cfg["minibatch_envsteps"]]
                o, al = flat_obs[rows].float(), flat_alive[rows]
                if warm or n_mb % cfg["critic_every"] == 0:  # [trick: critic_sub] skip most critic updates
                    v = critic_values(o, al, flat_st[rows].float() if flat_st is not None else None)
                    v_old, r_ = f_raw[rows], f_tgt[rows]
                    if cfg["value_clip"] is None:  # [trick: no_value_clip]
                        lv = vloss(v, r_)
                    else:
                        v_clip = v_old + (v - v_old).clamp(-cfg["value_clip"], cfg["value_clip"])
                        lv = torch.max(vloss(v, r_), vloss(v_clip, r_))
                    loss_v = (lv * al).sum() / al.sum().clamp(min=1.0)
                    opt_c.zero_grad()
                    loss_v.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), cfg["max_grad_norm"])
                    opt_c.step()
                    lv_logs.append(loss_v.item())
                n_mb += 1
                if warm:
                    continue
                sub = torch.randperm(N)[:Ns]
                sel = al[:, sub] > 0
                if sel.sum() == 0:
                    continue
                ob = o[:, sub][sel]
                act, lp_old, A = f_act[rows][:, sub][sel], f_lp[rows][:, sub][sel], f_adv[rows][:, sub][sel]
                logits = actor(ob)
                logp = F.log_softmax(logits, -1).gather(1, act[:, None]).squeeze(1)
                ratio = torch.exp(logp - lp_old)
                obj = torch.min(ratio * A, ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * A)
                if cfg["dual_clip"]:  # [trick: dual_clip] (Ye et al. 2020) bound the loss when A < 0, ratio >> 1
                    obj = torch.where(A < 0, torch.max(obj, cfg["dual_clip"] * A), obj)
                pg = -obj.mean()
                ent = torch.distributions.Categorical(logits=logits).entropy().mean()
                loss_a = pg - ent_coef * ent
                if f_teach is not None:  # [trick: ks_*] kickstarting term
                    loss_a = loss_a + ks_w * smoothed_ce(logits, f_teach[rows][:, sub][sel], cfg["bc_smooth"])
                opt_a.zero_grad()
                loss_a.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), cfg["max_grad_norm"])
                opt_a.step()
                with torch.no_grad():
                    kl = (lp_old - logp).mean().item()
                    clipfrac = ((ratio - 1).abs() > cfg["clip"]).float().mean().item()
                logs.append((pg.item(), ent.item(), kl, clipfrac))
        t_update = time.monotonic() - ti - t_collect - t_values

        # ---------------- 4. bookkeeping
        dt = time.monotonic() - ti
        iter_time = dt if iter_time is None else 0.8 * iter_time + 0.2 * dt
        pg_, ent_, kl_, cf_ = np.mean(logs, 0) if logs else [float("nan")] * 4
        lr_now = opt_a.param_groups[0]["lr"]
        if cfg["kl_target"] and logs:  # [trick: kl_adaptive_lr] (rl_games-style step-size control)
            if kl_ > 2.0 * cfg["kl_target"]:
                lr_mult = max(0.1, lr_mult / 1.5)
            elif kl_ < 0.5 * cfg["kl_target"]:
                lr_mult = min(cfg["kl_lr_max"], lr_mult * 1.5)
        s = episode_summary(col.episodes[-40:])
        live_v = values[live]
        history.append(dict(phase="rl", minutes=elapsed() / 60.0, env_steps=col.env_steps, episodes=len(col.episodes),
                            term40=s.get("term"), win40=s.get("win"), per_opp40=s.get("per_opp"), pg=pg_,
                            v_loss=float(np.mean(lv_logs)) if lv_logs else None, entropy=ent_, ent_coef=ent_coef,
                            kl=kl_, clipfrac=cf_, v_mean=float(live_v.mean()), ret_mean=float(ret[live].mean()),
                            explained_var=float(1 - (ret[live] - live_v).var() / (ret[live].var() + 1e-8)),
                            iter_sec=dt, collect_sec=t_collect, values_sec=t_values, update_sec=t_update,
                            opponent_noise=getattr(league, "noise", None), lr_actor=lr_now,
                            timeouts=int((trunc_b.sum((0, 2)) > 0).sum()), ks_w=ks_w, critic_warmup=warm))
        rl_iter += 1
        if cfg["switch_entropy"] is not None and isinstance(league, SwitchLeague) and league.switched_at_min is None:
            low_ent = low_ent + 1 if ent_ < cfg["switch_entropy"] else 0   # [trick: strong_gated]
            if low_ent >= cfg["switch_patience"]:
                league.trigger()
        history[-1]["league_switched"] = getattr(league, "switched_at_min", None)
        h = history[-1]
        print(f"{h['minutes']:5.1f} min  steps {h['env_steps']:6d}  eps {h['episodes']:4d}  term40 {h['term40']}  "
              f"ent {ent_:.2f}  kl {kl_:.4f}  clip {cf_:.2f}  EV {h['explained_var']:.2f}  "
              f"{dt:.0f}s/it (collect {t_collect:.0f}, values {t_values:.0f}, update {t_update:.0f})"
              + (f"  noise {league.noise:.1f}" if cfg["opponents"] == "curriculum" else ""), flush=True)
        if cfg["opponents"] in ("self_play", "mixed+self") and elapsed() >= max(next_snap, cfg["snapshot_start_min"] * 60.0):
            league.add_snapshot(actor)
            next_snap = max(next_snap, elapsed()) + cfg["snapshot_every_min"] * 60.0   # no catch-up burst after the start
        if elapsed() >= next_ckpt:
            checkpoint()
            next_ckpt += cfg["ckpt_every_min"] * 60.0

    checkpoint()
    venv.close()
    summ = league.summary() if hasattr(league, "summary") else None
    json.dump(dict(family="matdec", rung=trick, seed=seed, flags=dict(name=trick, **over), cfg=cfg, budget_min=minutes,
                   env_steps=col.env_steps, iterations=len(history), history=history, ckpts=ckpts, league=summ),
              open(os.path.join(run_dir, "history.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    tr, sd, mins, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    ov = json.loads(sys.argv[5]) if len(sys.argv) > 5 else None
    if os.environ.get("CFG_OVERRIDES"):   # smoke tests only, e.g. CFG_OVERRIDES='{"ckpt_every_min": 1}'
        ov = dict(ov or {}, **json.loads(os.environ["CFG_OVERRIDES"]))
    assert ov is not None or tr in ACTIVE, f"unknown trick {tr} for ROUND={ROUND}; known: {list(ACTIVE)}"
    train(tr, sd, mins, out, ov)
