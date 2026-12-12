"""MAT-Dec for Battle-Zones: MAPPO with a transformer (attention) critic - the most basic version.

Where it comes from
    MAPPO (Yu et al., 2022) = PPO with one actor shared by all agents (decentralised execution) and
    a centralised critic V(s) trained on the global state. MAT (Multi-Agent Transformer, Wen et al.,
    2022) replaces both networks by a transformer; its decentralised variant MAT-Dec keeps the MAPPO
    actor (each agent acts on its own 13x13 view) and only makes the critic a transformer encoder:
    every agent's observation becomes a token, the tokens attend to each other, and the critic
    outputs one value per agent, V_i(o_1..o_N). That is the only change to MAPPO here.

Why MAT-Dec and not HAPPO / full MAT
    The course interface is a TorchScript policy (N,13,13,7) -> (N,21): an agent sees only its own
    observation and no agent id. HAPPO needs one policy per agent (sequential, heterogeneous
    updates) and full MAT decodes actions auto-regressively over agents - neither can be exported
    through that interface. MAT-Dec's actor can.

Basic version = deliberately no extra tricks
    - PPO clipped objective, GAE(lambda), value loss with clipping, entropy bonus (as in MAPPO)
    - action mask (MAPPO's "available actions"; without it nothing learns, see rl_ablation)
    - opponent: the kit's Random policy; reward: the kit's (env reward + approach shaping)
    - no league, no self-play, no imitation, no reward redesign, no PopArt, no symmetry
    The staff base policy is never used (only in the separate evaluation script).

    python matdec.py <seed> <minutes> <out_dir>      -> <out_dir>/matdec_s<seed>/{history.json, ckpt_*.pt}

The output layout is the same as rl_ablation/ablate.py, so rl_ablation/eval_ladders.py evaluates it.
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
# environment plumbing shared with the ablation study (no algorithm code is reused)
from ablate import Collector, Head, Trunk, done_flags, episode_summary, export, make_league, reward_fn  # noqa: E402
import bz_league as L  # noqa: E402  (ablate.py already put it on sys.path)

CFG = dict(
    # environment / budget (identical to the rl_ablation PG ladder, for a fair comparison)
    n_envs=8, max_cycles=500, gamma=0.98, threads=4, ckpt_every_min=5.0,
    kit_reward_args=dict(step_reward=0.0, dead_penalty=-1.0, attack_penalty=-0.02), approach_coef=0.05,
    # actor (same size as the ablation actor)
    channels=32, hidden=128,
    # transformer critic
    critic_channels=16, d_model=64, n_heads=4, n_layers=2,
    # PPO
    rollout_len=64, lam=0.95, clip=0.2, value_clip=0.2, epochs=4, minibatch_envsteps=32,
    lr_actor=3e-4, lr_critic=5e-4, entropy_coef=0.01, max_grad_norm=1.0,
    agent_frac=0.25,          # actor loss on a random 25% of the agents (CPU budget; same as the ablation)
)


class TransformerCritic(nn.Module):
    """V_i(o_1..o_N): one token per red agent, dead agents masked out of the attention."""

    def __init__(self, c, d, heads, layers):
        super().__init__()
        self.embed = Trunk(c, d)                       # CNN: 13x13x7 -> d
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.v = nn.Linear(d, 1)

    def forward(self, obs, alive):
        """obs (B,N,13,13,7), alive (B,N) -> values (B,N)."""
        B, N = alive.shape
        tok = self.embed(obs.reshape(B * N, 13, 13, 7)).view(B, N, -1)
        pad = alive <= 0
        pad = pad & ~pad.all(1, keepdim=True)          # an all-dead row would give NaN: let it attend
        return self.v(self.encoder(tok, src_key_padding_mask=pad)).squeeze(-1)


@torch.no_grad()
def gae(rew, done, alive, values, v_boot, gamma, lam):
    """GAE over (T,K,N); done=1 cuts the bootstrap, dead (alive=0) steps get advantage 0."""
    T = rew.shape[0]
    adv, last = torch.zeros_like(rew), torch.zeros_like(v_boot)
    for t in reversed(range(T)):
        v_next = v_boot if t == T - 1 else values[t + 1]
        nonterm = 1.0 - done[t]
        delta = rew[t] + gamma * nonterm * v_next - values[t]
        last = (delta + gamma * lam * nonterm * last) * alive[t]
        adv[t] = last
    return adv, adv + values


def train(seed, minutes, out_dir):
    cfg = CFG
    run_dir = os.path.join(out_dir, f"matdec_s{seed}")
    os.makedirs(run_dir, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(cfg["threads"])
    t0, budget = time.monotonic(), minutes * 60.0
    elapsed = lambda: time.monotonic() - t0

    league = make_league("random", seed)
    venv = L.ParallelBattleEnv("hard", n_envs=cfg["n_envs"], seed=seed, reward_args=cfg["kit_reward_args"],
                               max_cycles=cfg["max_cycles"])
    col = Collector(venv, league)
    K, N, T = col.K, col.N, cfg["rollout_len"]
    rcfg = dict(gamma=cfg["gamma"], approach_coef=cfg["approach_coef"])
    flags = dict(reward="kit")

    actor = Head(cfg["channels"], cfg["hidden"], symmetric=False, mask=True)
    critic = TransformerCritic(cfg["critic_channels"], cfg["d_model"], cfg["n_heads"], cfg["n_layers"])
    opt_a = torch.optim.Adam(actor.parameters(), lr=cfg["lr_actor"], eps=1e-5)
    opt_c = torch.optim.Adam(critic.parameters(), lr=cfg["lr_critic"], eps=1e-5)

    history, ckpts, next_ckpt, iter_time = [], [], cfg["ckpt_every_min"] * 60.0, None

    def checkpoint():
        m = round(elapsed() / 60.0, 1)
        path = os.path.join(run_dir, f"ckpt_{m:04.1f}.pt")
        export(actor, path)
        ckpts.append(dict(minutes=m, env_steps=col.env_steps, path=os.path.basename(path)))

    while elapsed() + (iter_time or 0.0) * 1.2 < budget:
        ti = time.monotonic()
        # ---------------- 1. rollout: T steps of K envs, all 81 red agents act with the shared actor
        obs_b = torch.zeros(T, K, N, 13, 13, 7, dtype=torch.float16)
        act_b = torch.zeros(T, K, N, dtype=torch.long)
        lp_b, rew_b, done_b, alive_b = (torch.zeros(T, K, N) for _ in range(4))
        for t in range(T):
            xt = torch.as_tensor(col.out["x"]).view(K * N, 13, 13, 7)
            with torch.no_grad():
                dist = torch.distributions.Categorical(logits=actor(xt))
                a = dist.sample()
            prev, new, losses = col.step(a.view(K, N).numpy())
            m = prev["m"]
            obs_b[t] = xt.view(K, N, 13, 13, 7).half()
            act_b[t], lp_b[t] = a.view(K, N), dist.log_prob(a).view(K, N)
            rew_b[t] = torch.as_tensor(reward_fn(flags, rcfg, prev, new, losses, m))
            done_b[t] = torch.as_tensor(done_flags(new, m))
            alive_b[t] = torch.as_tensor(m)
        last = col.out

        # ---------------- 2. values from the transformer critic (it sees all 81 agents of an env-step)
        with torch.no_grad():
            flat_obs, flat_alive = obs_b.view(T * K, N, 13, 13, 7), alive_b.view(T * K, N)
            values = torch.cat([critic(flat_obs[i:i + 64].float(), flat_alive[i:i + 64])
                                for i in range(0, T * K, 64)]).view(T, K, N)
            m_last = torch.as_tensor(last["m"])
            v_boot = critic(torch.as_tensor(last["x"]), m_last) * m_last
        adv, ret = gae(rew_b, done_b, alive_b, values, v_boot, cfg["gamma"], cfg["lam"])
        live = alive_b > 0
        a_mean, a_std = adv[live].mean(), adv[live].std() + 1e-8
        adv = (adv - a_mean) / a_std                     # advantage normalisation over live agents

        # ---------------- 3. PPO epochs; a minibatch = whole env-steps (the critic needs all tokens)
        Ns = max(1, int(round(N * cfg["agent_frac"])))
        f_act, f_lp, f_adv = act_b.view(T * K, N), lp_b.view(T * K, N), adv.view(T * K, N)
        f_ret, f_val = ret.view(T * K, N), values.view(T * K, N)
        logs, stop = [], False
        for _ in range(cfg["epochs"]):
            perm = torch.randperm(T * K)
            for i in range(0, T * K, cfg["minibatch_envsteps"]):
                rows = perm[i:i + cfg["minibatch_envsteps"]]
                o, al = flat_obs[rows].float(), flat_alive[rows]
                # critic: clipped value loss on every live agent
                v = critic(o, al)
                v_old, r = f_val[rows], f_ret[rows]
                v_clip = v_old + (v - v_old).clamp(-cfg["value_clip"], cfg["value_clip"])
                lv = torch.max((v - r) ** 2, (v_clip - r) ** 2)
                loss_v = (lv * al).sum() / al.sum().clamp(min=1.0)
                opt_c.zero_grad()
                loss_v.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), cfg["max_grad_norm"])
                opt_c.step()
                # actor: PPO clip on a random subset of the live agents of these env-steps
                sub = torch.randperm(N)[:Ns]
                sel = al[:, sub] > 0
                if sel.sum() == 0:
                    continue
                ob = o[:, sub][sel]
                act, lp_old, A = f_act[rows][:, sub][sel], f_lp[rows][:, sub][sel], f_adv[rows][:, sub][sel]
                logits = actor(ob)
                logp = F.log_softmax(logits, -1).gather(1, act[:, None]).squeeze(1)
                ratio = torch.exp(logp - lp_old)
                pg = -torch.min(ratio * A, ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * A).mean()
                ent = torch.distributions.Categorical(logits=logits).entropy().mean()
                loss_a = pg - cfg["entropy_coef"] * ent
                opt_a.zero_grad()
                loss_a.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), cfg["max_grad_norm"])
                opt_a.step()
                with torch.no_grad():
                    kl = (lp_old - logp).mean().item()
                    clipfrac = ((ratio - 1).abs() > cfg["clip"]).float().mean().item()
                logs.append((pg.item(), loss_v.item(), ent.item(), kl, clipfrac))

        # ---------------- 4. bookkeeping
        dt = time.monotonic() - ti
        iter_time = dt if iter_time is None else 0.8 * iter_time + 0.2 * dt
        pg_, lv_, ent_, kl_, cf_ = np.mean(logs, 0) if logs else [float("nan")] * 5
        s = episode_summary(col.episodes[-40:])
        live_v = values[live]
        history.append(dict(phase="rl", minutes=elapsed() / 60.0, env_steps=col.env_steps, episodes=len(col.episodes),
                            term40=s.get("term"), win40=s.get("win"), pg=pg_, v_loss=lv_, entropy=ent_, kl=kl_,
                            clipfrac=cf_, v_mean=float(live_v.mean()), ret_mean=float(ret[live].mean()),
                            explained_var=float(1 - (ret[live] - live_v).var() / (ret[live].var() + 1e-8)),
                            iter_sec=dt))
        h = history[-1]
        print(f"{h['minutes']:5.1f} min  steps {h['env_steps']:6d}  eps {h['episodes']:4d}  term40 {h['term40']}  "
              f"ent {ent_:.2f}  kl {kl_:.4f}  clip {cf_:.2f}  EV {h['explained_var']:.2f}  {dt:.1f}s/it", flush=True)
        if elapsed() >= next_ckpt:
            checkpoint()
            next_ckpt += cfg["ckpt_every_min"] * 60.0

    checkpoint()
    venv.close()
    json.dump(dict(family="matdec", rung=0, seed=seed, flags=dict(name="MAT-Dec basic (Random opp.)"), cfg=cfg,
                   budget_min=minutes, env_steps=col.env_steps, history=history, ckpts=ckpts),
              open(os.path.join(run_dir, "history.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    train(int(sys.argv[1]), float(sys.argv[2]), sys.argv[3])
