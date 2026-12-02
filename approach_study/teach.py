"""How to teach the network to close in on visible enemies?

Every method trains the same policy network (the notebooks' symmetric conv net) by DAgger on the
same teacher - the 'aggressive' heuristic that hits the adjacent enemy with the HIGHEST HP - with
the same wall-clock budget, the same league of heuristic opponents (no base policy) and the same
seed. Only the way of teaching changes:

    bc        plain DAgger cross-entropy (what the notebooks do)
    weighted  cross-entropy x4 on 'approach states': an enemy in sight, none adjacent
    coord     3 extra input channels (row, column, distance to the agent) - CoordConv
    aux_head  auxiliary head regressing the offset of the nearest visible enemy (weight 0.5)
    combo     weighted + coord + aux_head
    passive   plain DAgger, but the imitation league also holds passive opponents: 'hold' (a static
              line that still hits back) and random agents - enemies that stand still or wander, like the
              stragglers the net fails to hunt
    passive_w passive + the x4 weight on approach states

    python teach.py <method> [minutes]      -> nets/<method>.pt (masked logits), logs/<method>.json
"""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/t/work")
import battle_zones as bz  # noqa: E402
import bz_league as L  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
METHODS = {
    "bc": dict(weight=1.0, coord=False, aux=0.0),
    "weighted": dict(weight=4.0, coord=False, aux=0.0),
    "coord": dict(weight=1.0, coord=True, aux=0.0),
    "aux_head": dict(weight=1.0, coord=False, aux=0.5),
    "combo": dict(weight=4.0, coord=True, aux=0.5),
    "passive": dict(weight=1.0, coord=False, aux=0.0, passive=True),
    "passive_w": dict(weight=4.0, coord=False, aux=0.0, passive=True),
}
CFG = dict(n_envs=8, rollout=32, epochs=3, minibatch=4096, lr=1e-3, beta_end=0.2, channels=64, hidden=256,
           seed=456, teacher_target="highest")


class Trunk(nn.Module):
    def __init__(self, c=64, hidden=256, coord=False):
        super().__init__()
        self.coord = coord
        if coord:
            g = torch.linspace(-1.0, 1.0, 13)
            yy, xx = torch.meshgrid(g, g, indexing="ij")
            self.register_buffer("grid", torch.stack([yy, xx, (yy ** 2 + xx ** 2).sqrt()], 0)[None])
        self.c1 = nn.Conv2d(7 + (3 if coord else 0), c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)
        self.c3 = nn.Conv2d(c, c, 3, stride=2)
        self.fc = nn.Linear(c * 6 * 6 + c * 3 * 3, hidden)

    def forward(self, obs):
        x = obs.permute(0, 3, 1, 2).contiguous()
        if self.coord:
            x = torch.cat([x, self.grid.expand(x.shape[0], -1, -1, -1)], 1)
        h = F.relu(self.c2(F.relu(self.c1(x))))
        near = h[:, :, 5:8, 5:8].flatten(1)
        far = F.relu(self.c3(h)).flatten(1)
        return F.relu(self.fc(torch.cat([far, near], 1)))


class Net(nn.Module):
    """Masked logits, up/down symmetric (as in the notebooks); optional auxiliary head."""

    def __init__(self, c=64, hidden=256, coord=False, aux=False):
        super().__init__()
        self.trunk = Trunk(c, hidden, coord)
        self.head = nn.Linear(hidden, bz.N_ACTIONS)
        nn.init.orthogonal_(self.head.weight, 0.01)
        nn.init.zeros_(self.head.bias)
        self.aux = nn.Linear(hidden, 2) if aux else None
        self.mask = L.ActionMask()
        self.register_buffer("vflip", torch.as_tensor(L.VFLIP_ACTION))

    def both(self, obs):
        h = self.trunk(torch.cat([obs, obs.flip(1)], 0))
        n = obs.shape[0]
        z = 0.5 * (self.head(h[:n]) + self.head(h[n:])[:, self.vflip])
        return z.masked_fill(~self.mask(obs), -1e9), h[:n]

    def forward(self, obs):
        return self.both(obs)[0]


class Logits(nn.Module):
    """What gets exported: forward(obs) -> masked logits, nothing else."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, obs):
        return self.net(obs)


def approach_info(obs):
    """far: an enemy in sight but none adjacent; target: (dy, dx)/6 of the nearest visible enemy."""
    legal = L.action_mask_np(obs)
    adj = legal[:, L.N_MOVES:].any(1)
    seen, ty, tx = L._nearest_cell(obs[..., L.ENEMY] > 0, None)
    return seen & ~adj, seen, np.stack([ty, tx], 1).astype(np.float32) / 6.0


def train(method, minutes):
    m = METHODS[method]
    torch.manual_seed(CFG["seed"])
    np.random.seed(CFG["seed"])
    torch.set_num_threads(int(os.environ.get("THREADS", "6")))
    net = Net(CFG["channels"], CFG["hidden"], m["coord"], m["aux"] > 0)
    opt = torch.optim.Adam(net.parameters(), lr=CFG["lr"], eps=1e-5)
    passive = m.get("passive", False)
    league = L.make_league(heuristics=("aggressive", "zone", "hold") if passive else ("aggressive", "zone"),
                           heuristic_noises=(0.0, 0.1, 0.2), random=passive, pfsp="uniform", seed=CFG["seed"])
    teacher = L.HeuristicPolicy("aggressive", seed=CFG["seed"] + 7, target=CFG["teacher_target"])
    venv = L.ParallelBattleEnv("hard", n_envs=CFG["n_envs"], seed=CFG["seed"], max_cycles=500)
    out = venv.reset()
    K, N = venv.n_envs, venv.n_agents
    opp = [league.sample() for _ in range(K)]
    rng = np.random.default_rng(CFG["seed"] + 11)
    log, t0, it, steps = [], time.monotonic(), 0, 0
    budget = minutes * 60
    while time.monotonic() - t0 < budget:
        beta = 1.0 + (CFG["beta_end"] - 1.0) * min(1.0, (time.monotonic() - t0) / budget)
        X, Y = [], []
        for _ in range(CFG["rollout"]):
            x, msk = out["x"], out["m"]
            flat = x.reshape(K * N, 13, 13, 7)
            teach = teacher.act(flat).reshape(K, N)
            with torch.no_grad():
                student = torch.distributions.Categorical(logits=net(torch.as_tensor(flat))).sample().view(K, N).numpy()
            drive = rng.random(K) < beta
            live = msk > 0
            X.append(x[live])
            Y.append(teach[live])
            blue = np.full((K, N), L.STAY, dtype=np.int64)
            for k in range(K):
                blue[k] = np.asarray(opp[k][1].act(out["xb"][k]))
            out = venv.step(np.where(drive[:, None], teach, student), blue)
            steps += K
            for k in np.flatnonzero(out["finished"]):
                opp[k] = league.sample()
        X = np.concatenate(X)
        Y = np.concatenate(Y)
        far, seen, tgt = approach_info(X)
        w = np.where(far, m["weight"], 1.0).astype(np.float32)
        Xt, Yt, Wt = torch.as_tensor(X), torch.as_tensor(Y), torch.as_tensor(w)
        Ft, St, Tt = torch.as_tensor(far), torch.as_tensor(seen), torch.as_tensor(tgt)
        stats = []
        for _ in range(CFG["epochs"]):
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), CFG["minibatch"]):
                idx = perm[i:i + CFG["minibatch"]]
                logits, h = net.both(Xt[idx])
                ce = F.nll_loss(F.log_softmax(logits, -1).clamp(min=-50.0), Yt[idx], reduction="none")
                loss = (Wt[idx] * ce).sum() / Wt[idx].sum()
                if net.aux is not None:
                    s = St[idx]
                    if s.any():
                        loss = loss + m["aux"] * F.mse_loss(net.aux(h[s]), Tt[idx][s])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    ok = logits.argmax(-1) == Yt[idx]
                    f = Ft[idx]
                    stats.append((ok.float().mean().item(), ok[f].float().mean().item() if f.any() else float("nan"),
                                  f.float().mean().item()))
        it += 1
        a = np.nanmean(np.array(stats[-5:]), 0)
        log.append(dict(it=it, minutes=(time.monotonic() - t0) / 60, env_steps=steps, beta=beta, loss=loss.item(),
                        agree=float(a[0]), agree_far=float(a[1]), far_share=float(a[2])))
        if it % 5 == 0:
            print(f"[{method}] {log[-1]['minutes']:4.1f}m it={it} steps={steps} agree={a[0]:.3f} "
                  f"agree_far={a[1]:.3f} far_share={a[2]:.2f} beta={beta:.2f}", flush=True)
    venv.close()
    os.makedirs(os.path.join(HERE, "nets"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    net.eval()
    with torch.no_grad():
        traced = torch.jit.trace(Logits(net), torch.zeros(2, 13, 13, 7))
    torch.jit.save(traced, os.path.join(HERE, "nets", f"{method}.pt"))
    json.dump(dict(method=method, cfg=CFG, spec=METHODS[method], minutes=minutes, log=log),
              open(os.path.join(HERE, "logs", f"{method}.json"), "w"), indent=1)
    print(f"[{method}] done: {it} iterations, {steps} env steps, final agree {log[-1]['agree']:.3f}, "
          f"approach-state agree {log[-1]['agree_far']:.3f}", flush=True)


if __name__ == "__main__":
    train(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 8.0)
