"""RL ablation ladders for Battle-Zones (red learner, hard map, learning from scratch).

Two families, each a cumulative ladder: rung k = rung k-1 + one change.

  pg (KS-UPGO, policy-based)                 q (PR-SQL, value-based)
  0 actor-critic, truncated-IS PG + GAE,      0 parameter-shared DQN: 1-step, max target,
    central critic, Random opponent,            eps-greedy, hard target copy, Random opponent,
    kit reward (+approach shaping)              kit reward (+approach shaping)
  1 + action mask                             1 + action mask
  2 + heuristic league (PFSP)                 2 + 5-step returns, double Q, dueling head
  3 + self-play snapshots in the league       3 + heuristic league (PFSP)
  4 + S_B-aligned reward + time penalty       4 + S_B-aligned reward + time penalty
  5 + UPGO advantage                          5 + soft (entropy-regularised) target, Boltzmann acting
  6 + up/down symmetric actor                 6 + up/down symmetric Q-network
  7 + kickstarting (DAgger warm start +       7 + behaviour prior learned by DAgger (full PR-SQL)
      decaying cross-entropy to the teacher)

    python ablate.py <pg|q> <rung> <seed> <minutes> <out_dir>

Writes <out_dir>/<family><rung>_s<seed>/: history.json, ckpt_<min>.pt (TorchScript, obs -> logits).
The staff base policy is never used here.
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.environ.get("BZ_LEAGUE_DIR", "/t/work"))
import battle_zones as bz  # noqa: E402
import bz_league as L  # noqa: E402

DEVICE = torch.device("cpu")
NA = bz.N_ACTIONS

# ---------------------------------------------------------------------------------------------
# Ladders
# ---------------------------------------------------------------------------------------------
PG_LADDER = [
    dict(name="AC baseline (Random opp.)"),
    dict(name="+ action mask", mask=True),
    dict(name="+ heuristic league", opponents="league"),
    dict(name="+ self-play snapshots", opponents="league+self"),
    dict(name="+ S_B reward + time penalty", reward="sb"),
    dict(name="+ UPGO", upgo=True),
    dict(name="+ symmetric actor", symmetric=True),
    dict(name="+ kickstarting", kickstart=True),
]
Q_LADDER = [
    dict(name="DQN baseline (Random opp.)"),
    dict(name="+ action mask", mask=True),
    dict(name="+ n-step, double, dueling", nstep=5, double=True, dueling=True),
    dict(name="+ heuristic league", opponents="league"),
    dict(name="+ S_B reward + time penalty", reward="sb"),
    dict(name="+ soft target (entropy reg.)", soft=True),
    dict(name="+ symmetric Q", symmetric=True),
    dict(name="+ imitation prior", prior="bc"),
]
BASE_FLAGS = dict(mask=False, opponents="random", reward="kit", upgo=False, symmetric=False, kickstart=False,
                  nstep=1, double=False, dueling=False, soft=False, prior="uniform")


def rung_flags(family, rung):
    flags = dict(BASE_FLAGS)
    for step in (PG_LADDER if family == "pg" else Q_LADDER)[:rung + 1]:
        flags.update({k: v for k, v in step.items() if k != "name"})
    flags["name"] = (PG_LADDER if family == "pg" else Q_LADDER)[rung]["name"]
    return flags


COMMON = dict(n_envs=8, max_cycles=500, gamma=0.98, channels=32, hidden=128, threads=4,   # ablation-scale nets (CPU)
              kit_reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02), approach_coef=0.05,
              sb_reward_args=dict(step_reward=0.0, dead_penalty=-5.0, attack_penalty=-0.01),
              reward_scale=0.2, team_coef=0.1, win_bonus=1.0, time_coef=0.005,
              snapshot_every_min=3.0, ckpt_every_min=5.0, teacher_target="highest",
              bc_minutes=4.0, bc_rollout=32, bc_epochs=3, bc_lr=1e-3, bc_beta_end=0.2)
PG_CFG = dict(rollout_len=64, agent_frac=0.25, lam=0.95, rho_bar=1.0, epochs=2, minibatch=4096, target_kl=0.03, lr_actor=3e-4,
              lr_critic=5e-4, entropy_coef=0.01, max_grad_norm=1.0, critic_channels=16, ks_start=1.0, ks_end=0.3,
              ks_decay_frac=0.5)
Q_CFG = dict(rollout_len=16, replay_steps=384, batch_size=1024, updates_per_iter=3, lr=2.5e-4, target_every=250,
             huber_beta=1.0, max_grad_norm=10.0, learn_after_steps=64, eps_start=1.0, eps_end=0.05, eps_frac=0.4,
             tau_start=0.5, tau_end=0.05, tau_frac=0.5, prior_tau_start=1.0, prior_tau_end=0.15)


# ---------------------------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------------------------
class Trunk(nn.Module):
    def __init__(self, c=64, hidden=256):
        super().__init__()
        self.c1 = nn.Conv2d(7, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)
        self.c3 = nn.Conv2d(c, c, 3, stride=2)
        self.fc = nn.Linear(c * 6 * 6 + c * 3 * 3, hidden)

    def forward(self, obs):
        x = obs.permute(0, 3, 1, 2).contiguous()
        h = F.relu(self.c2(F.relu(self.c1(x))))
        return F.relu(self.fc(torch.cat([F.relu(self.c3(h)).flatten(1), h[:, :, 5:8, 5:8].flatten(1)], 1)))


class Head(nn.Module):
    """obs -> 21 outputs: plain, dueling (V + A - mean A) and/or up/down symmetric; masked or not."""

    def __init__(self, c, hidden, symmetric, mask, dueling=False, zero_adv=False, gain=0.01):
        super().__init__()
        self.trunk = Trunk(c, hidden)
        self.out = nn.Linear(hidden, NA)
        nn.init.orthogonal_(self.out.weight, gain)
        nn.init.zeros_(self.out.bias)
        if zero_adv:
            nn.init.zeros_(self.out.weight)
        self.v = nn.Linear(hidden, 1) if dueling else None
        self.symmetric, self.use_mask, self.dueling = symmetric, mask, dueling
        self.mask = L.ActionMask()
        self.register_buffer("vflip", torch.as_tensor(L.VFLIP_ACTION))

    def raw(self, obs):
        n = obs.shape[0]
        if self.symmetric:
            h = self.trunk(torch.cat([obs, obs.flip(1)], 0))
            z = 0.5 * (self.out(h[:n]) + self.out(h[n:])[:, self.vflip])
            v = 0.5 * (self.v(h[:n]) + self.v(h[n:])) if self.dueling else None
        else:
            h = self.trunk(obs)
            z = self.out(h)
            v = self.v(h) if self.dueling else None
        return z, v

    def legal(self, obs):
        return self.mask(obs) if self.use_mask else torch.ones(obs.shape[0], NA, dtype=torch.bool)

    def forward(self, obs):
        z, v = self.raw(obs)
        legal = self.legal(obs)
        if self.dueling:
            lf = legal.float()
            z = v + z - (z * lf).sum(-1, keepdim=True) / lf.sum(-1, keepdim=True)
        return z.masked_fill(~legal, -1e9) if self.use_mask else z


class Critic(nn.Module):
    def __init__(self, c=32, hidden=256):
        super().__init__()
        self.local = Trunk(c, hidden)
        self.glob = nn.Sequential(nn.Conv2d(7, c, 3, padding=1), nn.ReLU(), nn.Conv2d(c, c, 3, stride=2), nn.ReLU(),
                                  nn.Flatten(), nn.Linear(c * 7 * 7, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def global_features(self, states):
        return self.glob(F.avg_pool2d(states.permute(0, 3, 1, 2).contiguous(), 3))

    def forward(self, obs, gfeat):
        return self.head(torch.cat([self.local(obs), gfeat], 1)).squeeze(-1)


class GreedyQ(nn.Module):
    """Export of a max-target Q-network: the argmax as near one-hot logits (the kit's QToLogits)."""

    def __init__(self, q):
        super().__init__()
        self.q = q

    def forward(self, obs):
        q = self.q(obs)
        return F.one_hot(q.argmax(-1), NA).float() * 25.0


class SoftQ(nn.Module):
    """Export of a soft Q-network: logits = log pi_0 + Q / tau (pi_0 uniform or a learned prior)."""

    def __init__(self, q, prior, tau):
        super().__init__()
        self.q, self.prior = q, prior
        self.register_buffer("inv_tau", torch.tensor(1.0 / tau))

    def forward(self, obs):
        z = self.q(obs) * self.inv_tau
        if self.prior is not None:
            z = z + F.log_softmax(self.prior(obs), -1)
        return z


def export(module, path):
    m = copy.deepcopy(module).cpu().eval()
    with torch.no_grad():
        torch.jit.save(torch.jit.trace(m, torch.zeros(2, 13, 13, 7)), path)


# ---------------------------------------------------------------------------------------------
# Environment loop pieces
# ---------------------------------------------------------------------------------------------
def make_league(kind, seed):
    if kind == "random":
        lg = L.League(seed=seed, pfsp="uniform")
        lg.add("random", L.RandomPolicy(seed=seed + 20), kind="random")
        return lg
    # opponents from very easy (random, 50% noise) to full-strength focus fire; 'variance' PFSP
    # prefers the opponents the learner beats about half of the time (a self-adjusting curriculum)
    return L.make_league(heuristics=("aggressive", "zone", "hold"), heuristic_noises=(0.0, 0.1, 0.2, 0.3, 0.5),
                         random=True, pfsp="variance", floor=0.1, max_snapshots=6, seed=seed)


def opponents_act(opp, xb):
    actions = np.full(xb.shape[:2], L.STAY, dtype=np.int64)
    groups = {}
    for k, (name, _) in enumerate(opp):
        groups.setdefault(name, []).append(k)
    for ks in groups.values():
        actions[ks] = np.asarray(opp[ks[0]][1].act(xb[ks].reshape(-1, 13, 13, 7))).reshape(len(ks), -1)
    return actions


class Collector:
    def __init__(self, venv, league):
        self.venv, self.league = venv, league
        self.K, self.N = venv.n_envs, venv.n_agents
        self.out = venv.reset()
        self.opp = [league.sample() for _ in range(self.K)]
        self.alive_before = self.out["alive_counts"].astype(np.float32)
        self.episodes, self.env_steps = [], 0

    def step(self, red_actions):
        prev = self.out
        out = self.venv.step(red_actions, opponents_act(self.opp, prev["xb"]))
        counts = out["alive_counts"].astype(np.float32)
        losses = self.alive_before - counts
        for k in np.flatnonzero(out["finished"]):
            st = dict(out["stats"][k], opponent=self.opp[k][0], env_steps=self.env_steps)
            self.league.report(self.opp[k][0], st)
            self.episodes.append(st)
            self.opp[k] = self.league.sample()
        self.alive_before = np.where(out["finished"][:, None], float(self.N), counts)
        self.env_steps += self.K
        self.out = out
        return prev, out, losses


def reward_fn(flags, cfg, prev, out, losses, alive):
    if flags["reward"] == "kit":                     # kit MAPPO: raw env reward + approach shaping
        phi = prev["x"][..., L.ENEMY].sum((2, 3))
        r = out["reward"] + cfg["approach_coef"] * (cfg["gamma"] * out["phi_next"] - phi)
        return (r * alive).astype(np.float32)
    r = cfg["reward_scale"] * out["reward"] + cfg["team_coef"] * (losses[:, 1:2] - losses[:, 0:1])
    for k in np.flatnonzero(out["finished"]):
        w = out["stats"][k]["winner"]
        r[k] += cfg["win_bonus"] * (1.0 if w == "red" else -1.0 if w == "blue" else 0.0)
    r = r - cfg["time_coef"]
    return (r * alive).astype(np.float32)


def done_flags(out, alive):
    d = out["done"].copy()
    fin = out["finished"]
    d[fin] = np.maximum(d[fin], alive[fin])
    return (d * alive).astype(np.float32)


def episode_summary(eps):
    if not eps:
        return {}
    by = {}
    for e in eps:
        by.setdefault(e["opponent"], []).append(e)
    t = L.episode_terms(eps)
    return dict(term=float(t.mean()), win=float(np.mean([e["winner"] == "red" for e in eps])),
                per_opp={k: round(float(L.episode_terms(v).mean()), 3) for k, v in by.items()})


# ---------------------------------------------------------------------------------------------
# Runner base: budget, checkpoints, history, imitation warm start
# ---------------------------------------------------------------------------------------------
class Run:
    def __init__(self, family, rung, seed, minutes, out_dir):
        self.flags = rung_flags(family, rung)
        self.cfg = dict(COMMON, **(PG_CFG if family == "pg" else Q_CFG))
        self.family, self.rung, self.seed = family, rung, seed
        self.dir = os.path.join(out_dir, f"{family}{rung}_s{seed}")
        os.makedirs(self.dir, exist_ok=True)
        torch.manual_seed(seed)
        np.random.seed(seed)
        torch.set_num_threads(self.cfg["threads"])
        self.budget = minutes * 60.0
        self.t0 = time.monotonic()
        self.next_ckpt = self.cfg["ckpt_every_min"] * 60.0
        self.next_snap = self.cfg["snapshot_every_min"] * 60.0
        ra = self.cfg["kit_reward_args"] if self.flags["reward"] == "kit" else self.cfg["sb_reward_args"]
        self.league = make_league(self.flags["opponents"], seed)
        self.venv = L.ParallelBattleEnv("hard", n_envs=self.cfg["n_envs"], seed=seed, reward_args=ra,
                                        max_cycles=self.cfg["max_cycles"], return_state=(family == "pg"))
        self.col = Collector(self.venv, self.league)
        self.teacher = L.HeuristicPolicy("aggressive", seed=seed + 7, target=self.cfg["teacher_target"])
        self.rng = np.random.default_rng(seed + 11)
        self.history, self.ckpts = [], []

    def elapsed(self):
        return time.monotonic() - self.t0

    def maybe_checkpoint(self, module, force=False):
        e = self.elapsed()
        if force or e >= self.next_ckpt:
            m = round(e / 60.0, 1)
            path = os.path.join(self.dir, f"ckpt_{m:04.1f}.pt")
            export(module, path)
            self.ckpts.append(dict(minutes=m, env_steps=self.col.env_steps, path=os.path.basename(path)))
            self.next_ckpt += self.cfg["ckpt_every_min"] * 60.0

    def maybe_snapshot(self, module):
        if self.flags["opponents"] == "league+self" and self.elapsed() >= self.next_snap:
            self.league.add_snapshot(module)
            self.next_snap += self.cfg["snapshot_every_min"] * 60.0

    def log(self, **kw):
        recent = self.col.episodes[-40:]
        s = episode_summary(recent)
        self.history.append(dict(minutes=self.elapsed() / 60.0, env_steps=self.col.env_steps,
                                 episodes=len(self.col.episodes), term40=s.get("term"), win40=s.get("win"),
                                 per_opp40=s.get("per_opp"), **kw))

    def imitation(self, net, seconds):
        """DAgger on the scripted teacher (used only by the kickstarting / prior rungs)."""
        cfg, K, N = self.cfg, self.col.K, self.col.N
        opt = torch.optim.Adam(net.parameters(), lr=cfg["bc_lr"], eps=1e-5)
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            beta = 1.0 + (cfg["bc_beta_end"] - 1.0) * min(1.0, (time.monotonic() - t0) / seconds)
            X, Y = [], []
            for _ in range(cfg["bc_rollout"]):
                x, m = self.col.out["x"], self.col.out["m"]
                flat = x.reshape(K * N, 13, 13, 7)
                teach = self.teacher.act(flat).reshape(K, N)
                with torch.no_grad():
                    student = torch.distributions.Categorical(logits=net(torch.as_tensor(flat))).sample().view(K, N).numpy()
                drive = self.rng.random(K) < beta
                X.append(x[m > 0])
                Y.append(teach[m > 0])
                self.col.step(np.where(drive[:, None], teach, student))
            X, Y = torch.as_tensor(np.concatenate(X)), torch.as_tensor(np.concatenate(Y))
            for _ in range(cfg["bc_epochs"]):
                perm = torch.randperm(len(X))
                for i in range(0, len(X), 4096):
                    idx = perm[i:i + 4096]
                    loss = F.nll_loss(F.log_softmax(net(X[idx]), -1).clamp(min=-50.0), Y[idx])
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
            self.log(phase="imitation", bc_loss=float(loss.item()))

    def finish(self, module):
        self.maybe_checkpoint(module, force=True)
        self.venv.close()
        json.dump(dict(family=self.family, rung=self.rung, seed=self.seed, flags=self.flags, cfg=self.cfg,
                       budget_min=self.budget / 60.0, env_steps=self.col.env_steps, history=self.history,
                       ckpts=self.ckpts, league=self.league.summary()),
                  open(os.path.join(self.dir, "history.json"), "w"), indent=1, default=str)


# ---------------------------------------------------------------------------------------------
# Policy-based family (KS-UPGO without imitation unless kickstart=True)
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def lambda_and_upgo(rew, done, alive, values, v_boot, gamma, lam):
    T = rew.shape[0]
    adv, upgo = torch.zeros_like(rew), torch.zeros_like(rew)
    gae, g_next = torch.zeros_like(v_boot), v_boot.clone()
    for t in reversed(range(T)):
        v_next = v_boot if t == T - 1 else values[t + 1]
        nonterm = 1.0 - done[t]
        delta = rew[t] + gamma * nonterm * v_next - values[t]
        gae = (delta + gamma * lam * nonterm * gae) * alive[t]
        adv[t] = gae
        if t == T - 1:
            boot = v_boot
        else:
            v_after = v_boot if t + 1 == T - 1 else values[t + 2]
            q_next = rew[t + 1] + gamma * (1.0 - done[t + 1]) * v_after
            boot = torch.where(q_next >= values[t + 1], g_next, values[t + 1])
        g = rew[t] + gamma * nonterm * boot
        upgo[t] = (g - values[t]) * alive[t]
        g_next = g
    return adv, adv + values, upgo


def train_pg(run):
    f, cfg = run.flags, run.cfg
    actor = Head(cfg["channels"], cfg["hidden"], f["symmetric"], f["mask"])
    critic = Critic(cfg["critic_channels"], cfg["hidden"])
    opt_a = torch.optim.Adam(actor.parameters(), lr=cfg["lr_actor"], eps=1e-5)
    opt_c = torch.optim.Adam(critic.parameters(), lr=cfg["lr_critic"], eps=1e-5)
    K, N, T = run.col.K, run.col.N, cfg["rollout_len"]
    if f["kickstart"]:
        run.imitation(actor, cfg["bc_minutes"] * 60.0)
    rl_t0, iter_time, it = run.elapsed(), None, 0
    rl_seconds = run.budget - rl_t0
    while run.elapsed() + (iter_time or 0.0) * 1.2 < run.budget:
        ti = time.monotonic()
        frac = min(1.0, (run.elapsed() - rl_t0) / (rl_seconds * cfg["ks_decay_frac"]))
        ks_w = (cfg["ks_start"] + (cfg["ks_end"] - cfg["ks_start"]) * frac) if f["kickstart"] else 0.0
        # ---- collect
        obs_b = torch.zeros(T, K, N, 13, 13, 7, dtype=torch.float16)
        st_b = torch.zeros(T, K, 45, 45, 7, dtype=torch.float16)
        act_b = torch.zeros(T, K, N, dtype=torch.long)
        lp_b, rew_b, done_b, alive_b = (torch.zeros(T, K, N) for _ in range(4))
        teach_b = torch.zeros(T, K, N, dtype=torch.long)
        for t in range(T):
            out = run.col.out
            xt = torch.as_tensor(out["x"]).view(K * N, 13, 13, 7)
            with torch.no_grad():
                dist = torch.distributions.Categorical(logits=actor(xt))
                a = dist.sample()
            if f["kickstart"]:
                teach_b[t] = torch.as_tensor(run.teacher.act(out["x"].reshape(K * N, 13, 13, 7)).reshape(K, N))
            prev, new, losses = run.col.step(a.view(K, N).numpy())
            m = prev["m"]
            obs_b[t] = xt.view(K, N, 13, 13, 7).half()
            st_b[t] = torch.as_tensor(prev["state"]).half()
            act_b[t], lp_b[t] = a.view(K, N), dist.log_prob(a).view(K, N)
            rew_b[t] = torch.as_tensor(reward_fn(f, cfg, prev, new, losses, m))
            done_b[t] = torch.as_tensor(done_flags(new, m))
            alive_b[t] = torch.as_tensor(m)
        last = run.col.out
        # ---- learn from a random subset of the agents: the 81 agents share one policy and see very
        # similar states, so their samples are highly redundant (an engineering trick, same for all rungs)
        Ns = max(1, int(round(N * cfg["agent_frac"])))
        sub = torch.randperm(N)[:Ns]
        obs_b, act_b, lp_b, rew_b, done_b, alive_b, teach_b = (
            x[:, :, sub] for x in (obs_b, act_b, lp_b, rew_b, done_b, alive_b, teach_b))
        # ---- advantages
        states = torch.cat([st_b.view(T * K, 45, 45, 7).float(), torch.as_tensor(last["state"])])
        sidx = torch.arange(T * K).view(T, K, 1).expand(T, K, Ns).reshape(-1)
        lidx = (T * K + torch.arange(K)).view(K, 1).expand(K, Ns).reshape(-1)
        obs_all = obs_b.reshape(-1, 13, 13, 7)
        with torch.no_grad():
            gfeat = critic.global_features(states)
            values = torch.cat([critic(obs_all[i:i + 8192].float(), gfeat[sidx[i:i + 8192]])
                                for i in range(0, len(obs_all), 8192)]).view(T, K, Ns)
            last_x = torch.as_tensor(last["x"])[:, sub].reshape(K * Ns, 13, 13, 7)
            v_boot = critic(last_x, gfeat[lidx]).view(K, Ns) * torch.as_tensor(last["m"])[:, sub]
        adv, ret, upgo = lambda_and_upgo(rew_b, done_b, alive_b, values, v_boot, cfg["gamma"], cfg["lam"])
        valid = (alive_b.reshape(-1) > 0).nonzero().squeeze(1)
        A = (adv + (upgo if f["upgo"] else 0.0)).reshape(-1)[valid]
        A = (A - A.mean()) / (A.std() + 1e-8)
        obs, s_i = obs_all[valid], sidx[valid]
        act, lp_old = act_b.reshape(-1)[valid], lp_b.reshape(-1)[valid]
        teach, ret = teach_b.reshape(-1)[valid], ret.reshape(-1)[valid]
        logs = []
        for _ in range(cfg["epochs"]):
            perm = torch.randperm(len(valid))
            kls = []
            for i in range(0, len(valid), cfg["minibatch"]):
                idx = perm[i:i + cfg["minibatch"]]
                o = obs[idx].float()
                logits = actor(o)
                logp_all = F.log_softmax(logits, -1)
                lp = logp_all.gather(1, act[idx, None]).squeeze(1)
                w = torch.exp(lp - lp_old[idx]).clamp(max=cfg["rho_bar"]).detach()
                pg = -(w * lp * A[idx]).mean()
                ent = torch.distributions.Categorical(logits=logits).entropy().mean()
                loss_a = pg - cfg["entropy_coef"] * ent
                if ks_w > 0:
                    loss_a = loss_a + ks_w * F.nll_loss(logp_all.clamp(min=-50.0), teach[idx])
                opt_a.zero_grad()
                loss_a.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), cfg["max_grad_norm"])
                opt_a.step()
                v = critic(o, critic.global_features(states)[s_i[idx]])
                loss_v = F.smooth_l1_loss(v, ret[idx])
                opt_c.zero_grad()
                loss_v.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), cfg["max_grad_norm"])
                opt_c.step()
                kl = (lp_old[idx] - lp).mean().item()
                kls.append(kl)
                logs.append((pg.item(), loss_v.item(), ent.item(), kl))
            if np.mean(kls) > cfg["target_kl"]:
                break
        it += 1
        dt = time.monotonic() - ti
        iter_time = dt if iter_time is None else 0.8 * iter_time + 0.2 * dt
        pg_, lv, ent, kl = np.mean(logs, 0)
        run.log(phase="rl", pg=pg_, v_loss=lv, entropy=ent, kl=kl, ks_w=ks_w, samples=len(valid))
        run.maybe_snapshot(actor)
        run.maybe_checkpoint(actor)
    run.finish(actor)


# ---------------------------------------------------------------------------------------------
# Value-based family (PR-SQL with a uniform prior unless prior='bc')
# ---------------------------------------------------------------------------------------------
class StepReplay:
    def __init__(self, C, K, N):
        z = lambda *s, dt: torch.zeros(s, dtype=dt)
        self.C, self.K, self.N = C, K, N
        self.obs = z(C, K, N, 13, 13, 7, dt=torch.float16)
        self.logp0 = z(C, K, N, NA, dt=torch.float16)
        self.act = z(C, K, N, dt=torch.uint8)
        self.rew = z(C, K, N, dt=torch.float32)
        self.done = z(C, K, N, dt=torch.float16)
        self.alive = z(C, K, N, dt=torch.bool)
        self.klpen = z(C, K, N, dt=torch.float16)
        self.head = 0

    def add(self, obs, logp0, act, rew, done, alive, klpen):
        j = self.head % self.C
        self.obs[j], self.logp0[j], self.act[j] = obs, logp0, act
        self.rew[j], self.done[j], self.alive[j], self.klpen[j] = rew, done, alive, klpen
        self.head += 1

    def ready(self, n, min_steps):
        return self.head - 1 - n >= max(0, min_steps)

    def sample(self, B, n, gamma, tau, soft):
        lo, hi = max(0, self.head - self.C), self.head - 1 - n
        t = torch.randint(lo, hi + 1, (2 * B,))
        k = torch.randint(0, self.K, (2 * B,))
        i = torch.randint(0, self.N, (2 * B,))
        keep = self.alive[t % self.C, k, i].nonzero().squeeze(1)[:B]
        t, k, i = t[keep], k[keep], i[keep]
        G, cont, disc = torch.zeros(len(t)), torch.ones(len(t)), 1.0
        for m in range(n):
            j = (t + m) % self.C
            r = self.rew[j, k, i]
            if soft and m > 0:
                r = r - tau * self.klpen[j, k, i].float()
            G = G + cont * disc * r
            cont = cont * (1.0 - self.done[j, k, i].float())
            disc *= gamma
        j0, jn = t % self.C, (t + n) % self.C
        return dict(obs=self.obs[j0, k, i].float(), act=self.act[j0, k, i].long(), G=G, boot=cont * disc,
                    obs_n=self.obs[jn, k, i].float(), logp0_n=self.logp0[jn, k, i].float())


def schedule(start, end, frac_done, geometric=False):
    f = min(1.0, max(0.0, frac_done))
    return start * (end / start) ** f if geometric else start + (end - start) * f


def train_q(run):
    f, cfg = run.flags, run.cfg
    K, N = run.col.K, run.col.N
    q = Head(cfg["channels"], cfg["hidden"], f["symmetric"], f["mask"], dueling=f["dueling"],
             zero_adv=(f["prior"] == "bc"), gain=1.0)
    prior = None
    if f["prior"] == "bc":
        prior = Head(cfg["channels"], cfg["hidden"], f["symmetric"], True)
        run.imitation(prior, cfg["bc_minutes"] * 60.0)
        for p in prior.parameters():
            p.requires_grad_(False)
        q.trunk.load_state_dict(prior.trunk.state_dict())
    q_targ = copy.deepcopy(q).eval()
    opt = torch.optim.Adam(q.parameters(), lr=cfg["lr"], eps=1e-5)
    replay = StepReplay(cfg["replay_steps"], K, N)
    rl_t0, iter_time, updates = run.elapsed(), None, 0
    rl_seconds = run.budget - rl_t0
    t_lo, t_hi = ((cfg["prior_tau_start"], cfg["prior_tau_end"]) if f["prior"] == "bc"
                  else (cfg["tau_start"], cfg["tau_end"]))
    tau = t_lo

    def logp0_of(x, legal):
        if prior is not None:
            return F.log_softmax(prior(x), -1)
        n_legal = legal.float().sum(-1, keepdim=True)
        return torch.where(legal, -torch.log(n_legal), torch.full_like(legal, -1e9, dtype=torch.float32))

    while run.elapsed() + (iter_time or 0.0) * 1.2 < run.budget:
        ti = time.monotonic()
        prog = (run.elapsed() - rl_t0) / rl_seconds
        eps = schedule(cfg["eps_start"], cfg["eps_end"], prog / cfg["eps_frac"])
        tau = schedule(t_lo, t_hi, prog / cfg["tau_frac"], geometric=True)
        kl_sum = n_live = 0.0
        for _ in range(cfg["rollout_len"]):
            out = run.col.out
            xt = torch.as_tensor(out["x"]).view(K * N, 13, 13, 7)
            with torch.no_grad():
                qv = q(xt)
                legal = q.legal(xt) if f["mask"] or prior is not None else torch.ones(K * N, NA, dtype=torch.bool)
                lp0 = logp0_of(xt, legal)
                if f["soft"]:
                    logp = F.log_softmax(lp0 + qv / tau, -1)
                    a = torch.distributions.Categorical(logits=logp).sample()
                    klpen = (logp.gather(1, a[:, None]) - lp0.gather(1, a[:, None])).squeeze(1)
                else:
                    greedy = qv.masked_fill(~legal, -1e9).argmax(-1)
                    rnd = torch.distributions.Categorical(logits=torch.where(legal, 0.0, -1e9)).sample()
                    a = torch.where(torch.rand(K * N) < eps, rnd, greedy)
                    klpen = torch.zeros(K * N)
            prev, new, losses = run.col.step(a.view(K, N).numpy())
            m = prev["m"]
            replay.add(xt.view(K, N, 13, 13, 7).half(), lp0.clamp(min=-60.0).view(K, N, NA).half(),
                       a.view(K, N).to(torch.uint8), torch.as_tensor(reward_fn(f, cfg, prev, new, losses, m)),
                       torch.as_tensor(done_flags(new, m)).half(), torch.as_tensor(m > 0), klpen.view(K, N).half())
            mt = torch.as_tensor(m)
            kl_sum += float((klpen.view(K, N) * mt).sum())
            n_live += float(mt.sum())
        infos = []
        if replay.ready(f["nstep"], cfg["learn_after_steps"]):
            for _ in range(cfg["updates_per_iter"]):
                b = replay.sample(cfg["batch_size"], f["nstep"], cfg["gamma"], tau, f["soft"])
                with torch.no_grad():
                    legal_n = q.legal(b["obs_n"]) if f["mask"] else torch.ones(len(b["G"]), NA, dtype=torch.bool)
                    qt = q_targ(b["obs_n"]).masked_fill(~legal_n, -1e9)
                    if f["soft"]:
                        v_next = tau * torch.logsumexp(b["logp0_n"].masked_fill(~legal_n, -1e9) + qt / tau, -1)
                    elif f["double"]:
                        a_star = q(b["obs_n"]).masked_fill(~legal_n, -1e9).argmax(-1)
                        v_next = qt.gather(1, a_star[:, None]).squeeze(1)
                    else:
                        v_next = qt.max(-1).values
                    y = b["G"] + b["boot"] * v_next
                qa = q(b["obs"]).gather(1, b["act"][:, None]).squeeze(1)
                loss = F.smooth_l1_loss(qa, y, beta=cfg["huber_beta"])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q.parameters(), cfg["max_grad_norm"])
                opt.step()
                updates += 1
                if updates % cfg["target_every"] == 0:
                    q_targ.load_state_dict(q.state_dict())
                infos.append((loss.item(), qa.mean().item()))
        dt = time.monotonic() - ti
        iter_time = dt if iter_time is None else 0.8 * iter_time + 0.2 * dt
        loss_, q_ = np.mean(infos, 0) if infos else (float("nan"), float("nan"))
        run.log(phase="rl", loss=float(loss_), q_mean=float(q_), eps=eps if not f["soft"] else None,
                tau=tau if f["soft"] else None, kl=kl_sum / max(n_live, 1.0), updates=updates)
        policy = SoftQ(q, prior, tau) if f["soft"] else GreedyQ(q)
        run.maybe_checkpoint(policy)
    run.finish(SoftQ(q, prior, tau) if f["soft"] else GreedyQ(q))


if __name__ == "__main__":
    fam, rung, seed, minutes, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
    run = Run(fam, rung, seed, minutes, out)
    print(f"[{fam}{rung} s{seed}] {run.flags['name']} | flags {json.dumps(run.flags)}", flush=True)
    (train_pg if fam == "pg" else train_q)(run)
    h = [x for x in run.history if x.get("phase") == "rl"]
    print(f"[{fam}{rung} s{seed}] done: {run.col.env_steps} env steps, {len(run.col.episodes)} episodes, "
          f"last term40 {h[-1]['term40'] if h else None}", flush=True)
