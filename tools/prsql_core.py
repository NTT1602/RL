# %% [network]
ALG_NAME = 'prsql'
ALG_FAMILY = 'value-based'


class Trunk(nn.Module):
    """Conv encoder of the 13x13x7 view; the 3x3 patch around the agent (its attack targets)
    is also passed on at full resolution."""

    def __init__(self, c=64, hidden=256):
        super().__init__()
        self.c1 = nn.Conv2d(7, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)
        self.c3 = nn.Conv2d(c, c, 3, stride=2)                      # 13 -> 6
        self.fc = nn.Linear(c * 6 * 6 + c * 3 * 3, hidden)

    def forward(self, obs):
        x = obs.permute(0, 3, 1, 2).contiguous()
        h = F.relu(self.c2(F.relu(self.c1(x))))                      # (N, c, 13, 13)
        near = h[:, :, 5:8, 5:8].flatten(1)                          # agent + 8 neighbours
        far = F.relu(self.c3(h)).flatten(1)
        return F.relu(self.fc(torch.cat([far, near], 1)))


def _both_orientations(trunk, obs, symmetric):
    """Trunk features of obs and, if symmetric, of its up/down flip (one batched call)."""
    if not symmetric:
        return trunk(obs), None
    h = trunk(torch.cat([obs, obs.flip(1)], 0))
    return h[:obs.shape[0]], h[obs.shape[0]:]


class Prior(nn.Module):
    """Behaviour prior pi_0: obs (N,13,13,7) -> masked logits (N,21), learned by imitation and
    then frozen. symmetric=True: logits(o)[a] = f(o)[a] + f(flip(o))[vflip(a)] (up/down
    equivariant, hard maps are drawn uniformly in y)."""

    def __init__(self, c=64, hidden=256, symmetric=True):
        super().__init__()
        self.trunk = Trunk(c, hidden)
        self.head = nn.Linear(hidden, bz.N_ACTIONS)
        nn.init.orthogonal_(self.head.weight, 0.01)
        nn.init.zeros_(self.head.bias)
        self.mask = L.ActionMask()
        self.symmetric = symmetric
        self.register_buffer('vflip', torch.as_tensor(L.VFLIP_ACTION))

    def forward(self, obs):
        h, hf = _both_orientations(self.trunk, obs, self.symmetric)
        z = self.head(h)
        if hf is not None:
            z = 0.5 * (z + self.head(hf)[:, self.vflip])
        return z.masked_fill(~self.mask(obs), -1e9)


class SoftQNet(nn.Module):
    """Shared local soft Q-network, dueling: Q(o,a) = V(o) + A(o,a) - mean_legal A(o,.).
    The A head starts at exactly zero, so the first soft-greedy policy IS the prior.
    Same up/down symmetry as the prior."""

    def __init__(self, c=64, hidden=256, symmetric=True):
        super().__init__()
        self.trunk = Trunk(c, hidden)
        self.v = nn.Linear(hidden, 1)
        self.a = nn.Linear(hidden, bz.N_ACTIONS)
        nn.init.zeros_(self.a.weight)
        nn.init.zeros_(self.a.bias)
        self.mask = L.ActionMask()
        self.symmetric = symmetric
        self.register_buffer('vflip', torch.as_tensor(L.VFLIP_ACTION))

    def forward(self, obs):
        h, hf = _both_orientations(self.trunk, obs, self.symmetric)
        v, a = self.v(h), self.a(h)
        if hf is not None:
            v, a = 0.5 * (v + self.v(hf)), 0.5 * (a + self.a(hf)[:, self.vflip])
        legal = self.mask(obs).float()
        return v + a - (a * legal).sum(-1, keepdim=True) / legal.sum(-1, keepdim=True)


class SoftQPolicy(nn.Module):
    """The policy of a KL-regularised (soft) Q-function:  pi(a|o) ~ pi_0(a|o) exp(Q(o,a) / tau).
    forward -> masked logits log pi_0 + Q/tau (times 1/T at export). This is what the .pt holds."""

    def __init__(self, prior, q, tau=1.0, temperature=1.0):
        super().__init__()
        self.prior, self.q = prior, q
        self.register_buffer('inv_tau', torch.tensor(1.0 / float(tau)))
        self.inv_t = 1.0 / float(temperature)

    def set_tau(self, tau):
        self.inv_tau.fill_(1.0 / float(tau))

    def forward(self, obs):
        logp0 = F.log_softmax(self.prior(obs), -1)
        z = (logp0 + self.q(obs) * self.inv_tau).masked_fill(~self.q.mask(obs), -1e9)
        return z * self.inv_t


def save_policy(policy, path, temperature=1.0):
    module = copy.deepcopy(policy).cpu().eval()
    module.inv_t = 1.0 / float(temperature)
    with torch.no_grad():
        traced = torch.jit.trace(module, torch.zeros(2, 13, 13, 7))
    torch.jit.save(traced, path)
    return path


# %% [algorithm]
PRSQL_CFG = dict(
    # data collection
    n_envs=min(8, 2 * (os.cpu_count() or 2)), rollout_len=16, max_cycles=500,
    # networks
    channels=64, hidden=256, symmetric=True,
    # behaviour prior: DAgger on the scripted focus-fire teacher, then frozen
    # teacher: hits the adjacent enemy with the HIGHEST HP (ablation, heuristic_study/: the target rule
    # matters little; 'highest' lost fewer units than the original 'lowest')
    teacher='aggressive', teacher_target='highest', bc_minutes=5.0, bc_rollout=32, bc_epochs=3, bc_beta_end=0.2, bc_lr=1e-3,
    bc_minibatch=4096,
    # soft Q-learning with the KL(pi || pi_0) regulariser (G-learning)
    gamma=0.98, n_step=5,
    tau_start=1.0, tau_end=0.15, tau_anneal_frac=0.5,    # KL weight, annealed geometrically
    prior_act_iters=40,          # first iterations: act with pi_0 while Q learns its values
    lr=2.5e-4, batch_size=4096, updates_per_iter=4, polyak=0.01, huber_beta=1.0, max_grad_norm=10.0,
    replay_steps=1024,           # ring buffer of environment steps (x n_envs x 81 transitions)
    learn_after_steps=64,
    # rewards used for learning (environment rewards are left untouched)
    reward_args=dict(step_reward=0.0, dead_penalty=-5.0, attack_penalty=-0.01),
    reward_scale=0.2,       # env units -> kill +1, death -1, hit +0.04
    team_coef=0.1,          # every agent: +0.1 per enemy killed, -0.1 per team mate lost
    win_bonus=1.0,          # agents alive at the end: +1 win, -1 loss
    # league (the learner always plays red, as in Subtask B)
    league=dict(pfsp='hard', power=1.0, floor=0.05, max_snapshots=8, random=False,
                heuristics=('aggressive', 'zone'),
                heuristic_noises=(0.0, 0.1, 0.2),   # 10% random agents: red wins about half the time
                group_share={'heuristic': 0.5, 'snapshot': 0.33, 'reference': 0.17}),   # no base policy
    snapshot_every_min=3.0,
    # checkpoint selection on validation seeds (never the official ones). Measured with imitation
    # policies: full-strength heuristics -> term ~0.08 for all, 20% noise -> ~0.9 for all; 10% noise
    # (~0.3-0.6) is where the score separates policies
    val_every_min=8.0, val_episodes=32, val_opponents=('aggressive@0.1', 'zone@0.1'),
    val_margin=0.02, val_seed=41_000_000,
    # export: (tau scale, temperature). tau/2 acts greedier w.r.t. the learned Q (a policy-improvement
    # step); T=0.5 sharpens the whole policy. The default (1, 1) wins unless beaten by export_margin
    export_candidates=((1.0, 1.0), (0.5, 1.0), (1.0, 0.5)), export_margin=0.01,
    val_workers=min(4, os.cpu_count() or 2),
    print_every=10,
)


def opponents_act(opp, xb):
    """Blue actions for every env; envs that face the same opponent are batched together."""
    actions = np.full(xb.shape[:2], L.STAY, dtype=np.int64)
    groups = {}
    for k, (name, _) in enumerate(opp):
        groups.setdefault(name, []).append(k)
    for ks in groups.values():
        pol = opp[ks[0]][1]
        actions[ks] = np.asarray(pol.act(xb[ks].reshape(-1, 13, 13, 7))).reshape(len(ks), -1)
    return actions


class Collector:
    """Steps the parallel envs: the learner (or the teacher) plays red, league members play blue."""

    def __init__(self, venv, league):
        self.venv, self.league = venv, league
        self.K, self.N = venv.n_envs, venv.n_agents
        self.out = venv.reset()
        self.opp = [league.sample() for _ in range(self.K)]
        self.alive_before = self.out['alive_counts'].astype(np.float32)
        self.episodes, self.env_steps = [], 0

    def step(self, red_actions):
        out = self.venv.step(red_actions, opponents_act(self.opp, self.out['xb']))
        counts = out['alive_counts'].astype(np.float32)
        losses = self.alive_before - counts                          # (K,2): red, blue deaths
        for k in np.flatnonzero(out['finished']):
            st = dict(out['stats'][k], opponent=self.opp[k][0])
            self.league.report(self.opp[k][0], st)
            self.episodes.append(st)
            self.opp[k] = self.league.sample()
        self.alive_before = np.where(out['finished'][:, None], float(self.N), counts)
        self.env_steps += self.K
        self.out = out
        return out, losses


@torch.no_grad()
def play_batched(venv, actor, opponent, seeds, temperature=1.0):
    """One episode per seed: `actor` plays red (all envs batched on DEVICE), `opponent` blue.
    Each env starts its next episode on the next seed, so the maps are exactly the seeds' maps.
    Returns env.get_stats() per seed, in seed order."""
    K, N = venv.n_envs, venv.n_agents
    queue, active, results = list(seeds), {}, {}
    out = venv.reset()
    for k in range(K):
        if queue:
            active[k] = queue.pop(0)
            out = venv.reset_one(k, active[k])
    while active:
        x = torch.as_tensor(out['x'], device=DEVICE).view(K * N, 13, 13, 7)
        logits = actor(x).float() / temperature
        a = torch.distributions.Categorical(logits=logits).sample().view(K, N).cpu().numpy()
        ab = np.asarray(opponent.act(out['xb'].reshape(K * N, 13, 13, 7))).reshape(K, N)
        step = out = venv.step(a, ab)
        for k in np.flatnonzero(step['finished']):
            if k in active:
                results[active.pop(k)] = step['stats'][k]
                if queue:
                    active[k] = queue.pop(0)
                    out = venv.reset_one(k, active[k])
    return [results[s] for s in seeds]


def shaped_reward(out, losses, alive, cfg):
    r = cfg['reward_scale'] * out['reward'] + cfg['team_coef'] * (losses[:, 1:2] - losses[:, 0:1])
    for k in np.flatnonzero(out['finished']):
        w = out['stats'][k]['winner']
        r[k] += cfg['win_bonus'] * (1.0 if w == 'red' else -1.0 if w == 'blue' else 0.0)
    return (r * alive).astype(np.float32)


def done_flags(out, alive):
    d = out['done'].copy()
    fin = out['finished']
    d[fin] = np.maximum(d[fin], alive[fin])      # never bootstrap across an env reset
    return (d * alive).astype(np.float32)


def parse_opponent(name, seed):
    """'aggressive' or 'zone@0.3' (30% of the agents act at random) -> HeuristicPolicy."""
    mode, _, noise = name.partition('@')
    return L.HeuristicPolicy(mode, seed=seed, noise=float(noise or 0.0))


def opponent_spec(name):
    mode, _, noise = name.partition('@')
    return dict(kind='heuristic', mode=mode, noise=float(noise or 0.0))


class StepReplay:
    """Ring buffer indexed [step % C, env, agent]; each observation is stored once (float16) and
    n-step targets are assembled at sampling time from the stored rewards and done flags.
    Also stores log pi_0 (for the soft value of bootstrap states) and log(pi/pi_0) of the action
    taken (the KL cost of the intermediate steps of an n-step return)."""

    def __init__(self, C, K, N, device):
        z = lambda *s, dt: torch.zeros(s, dtype=dt, device=device)
        self.C, self.K, self.N, self.device = C, K, N, device
        self.obs = z(C, K, N, 13, 13, 7, dt=torch.float16)
        self.logp0 = z(C, K, N, bz.N_ACTIONS, dt=torch.float16)
        self.act = z(C, K, N, dt=torch.uint8)
        self.rew = z(C, K, N, dt=torch.float32)
        self.done = z(C, K, N, dt=torch.float16)
        self.alive = z(C, K, N, dt=torch.bool)
        self.klpen = z(C, K, N, dt=torch.float16)
        self.head = 0                                   # environment steps written so far

    def add(self, obs, logp0, act, rew, done, alive, klpen):
        j = self.head % self.C
        self.obs[j], self.logp0[j], self.act[j] = obs, logp0, act
        self.rew[j], self.done[j], self.alive[j], self.klpen[j] = rew, done, alive, klpen
        self.head += 1

    def ready(self, n, min_steps):
        return self.head - 1 - n >= max(0, min_steps)

    def sample(self, B, n, gamma, tau):
        lo, hi = max(0, self.head - self.C), self.head - 1 - n
        cand = 2 * B
        t = torch.randint(lo, hi + 1, (cand,), device=self.device)
        k = torch.randint(0, self.K, (cand,), device=self.device)
        i = torch.randint(0, self.N, (cand,), device=self.device)
        keep = self.alive[t % self.C, k, i].nonzero().squeeze(1)[:B]   # live agents only
        t, k, i = t[keep], k[keep], i[keep]
        G = torch.zeros(len(t), device=self.device)
        cont = torch.ones(len(t), device=self.device)
        disc = 1.0
        for m in range(n):
            j = (t + m) % self.C
            r = self.rew[j, k, i]
            if m > 0:
                r = r - tau * self.klpen[j, k, i].float()
            G = G + cont * disc * r
            cont = cont * (1.0 - self.done[j, k, i].float())
            disc *= gamma
        j0, jn = t % self.C, (t + n) % self.C
        return dict(obs=self.obs[j0, k, i].float(), act=self.act[j0, k, i].long(), G=G,
                    boot=cont * disc, obs_n=self.obs[jn, k, i].float(),
                    logp0_n=self.logp0[jn, k, i].float())


class PRSQL:
    """Prior-Regularised Soft Q-Learning (value-based, parameter sharing, PFSP league).

    1. imitation(): DAgger on a scripted focus-fire teacher -> behaviour prior pi_0, then frozen.
    2. rl(): soft Q-learning with a KL(pi || pi_0) penalty of weight tau (G-learning, Fox et al.
       2016; soft Q-learning, Haarnoja et al. 2017):
           Q(o,a) <- r + gamma * V(o'),  V(o') = tau * log sum_a' pi_0(a'|o') exp(Q_targ(o',a')/tau)
       with n-step returns (the KL cost of intermediate actions included), a Polyak target network,
       a dueling head that starts at zero (first policy == pi_0) and tau annealed from 1.0 to 0.3.
       Acting: sample from pi ~ pi_0 exp(Q/tau). No epsilon-greedy, no mixer (not QMIX/VDN):
       cooperation comes from the team terms of the reward and the shared parameters.
    """

    def __init__(self, cfg, setting, seed, prior=None, q=None, work_dir='.'):
        self.cfg, self.setting, self.seed, self.work_dir = cfg, setting, seed, work_dir
        seed_everything(seed)
        c, hdim, sym = cfg['channels'], cfg['hidden'], cfg['symmetric']
        self.prior = (prior if prior is not None else Prior(c, hdim, sym)).to(DEVICE)
        self.q = (q if q is not None else SoftQNet(c, hdim, sym)).to(DEVICE)
        self.q_targ = copy.deepcopy(self.q).eval()
        self.tau = cfg['tau_start']
        self.actor = SoftQPolicy(self.prior, self.q, self.tau).to(DEVICE)   # what gets exported
        self.opt = torch.optim.Adam(self.q.parameters(), lr=cfg['lr'], eps=1e-5)
        self.league = L.make_league(device=DEVICE, seed=seed, **cfg['league'])    # never the base policy
        self.venv = L.ParallelBattleEnv(setting, n_envs=cfg['n_envs'], seed=seed,
                                        reward_args=cfg['reward_args'], max_cycles=cfg['max_cycles'])
        self.col = Collector(self.venv, self.league)
        self.replay = StepReplay(cfg['replay_steps'], self.col.K, self.col.N, DEVICE)
        self.teacher = L.HeuristicPolicy(cfg['teacher'], seed=seed + 7,
                                         target=cfg.get('teacher_target', 'lowest'))
        self.rng = np.random.default_rng(seed + 11)
        self.history, self.iteration, self.updates = [], 0, 0
        self.prior_frozen = prior is not None
        self.best_score, self.best_state, self.val_log = -1.0, None, []
        self._val_venv, self.ref_path = None, None
        self.t_start = time.monotonic()

    def close(self):
        self.venv.close()
        if self._val_venv is not None:
            self._val_venv.close()

    def _minutes(self):
        return (time.monotonic() - self.t_start) / 60

    def _recent(self, n=30):
        eps = self.col.episodes[-n:]
        if not eps:
            return float('nan'), float('nan')
        terms = L.episode_terms(eps)
        return float(np.mean([e['winner'] == 'red' for e in eps])), float(terms.mean())

    def set_tau(self, tau):
        self.tau = float(tau)
        self.actor.set_tau(self.tau)

    # ---------------------------------------------------------------------------------------
    def imitation(self, seconds):
        """DAgger: the teacher labels every visited state; at first it also drives most envs."""
        cfg, K, N = self.cfg, self.col.K, self.col.N
        opt = torch.optim.Adam(self.prior.parameters(), lr=cfg['bc_lr'], eps=1e-5)
        t0, it = time.monotonic(), 0
        while time.monotonic() - t0 < seconds:
            beta = 1.0 + (cfg['bc_beta_end'] - 1.0) * min(1.0, (time.monotonic() - t0) / seconds)
            X, Y = [], []
            for _ in range(cfg['bc_rollout']):
                x, m = self.col.out['x'], self.col.out['m']
                flat = x.reshape(K * N, 13, 13, 7)
                teach = self.teacher.act(flat).reshape(K, N)
                with torch.no_grad():
                    logits = self.prior(torch.as_tensor(flat, device=DEVICE))
                    student = torch.distributions.Categorical(logits=logits).sample().view(K, N).cpu().numpy()
                drive = self.rng.random(K) < beta
                live = m > 0
                X.append(x[live])
                Y.append(teach[live])
                self.col.step(np.where(drive[:, None], teach, student))
            X = torch.as_tensor(np.concatenate(X), device=DEVICE)
            Y = torch.as_tensor(np.concatenate(Y), device=DEVICE)
            agree = []
            for _ in range(cfg['bc_epochs']):
                perm = torch.randperm(len(X), device=DEVICE)
                for i in range(0, len(X), cfg['bc_minibatch']):
                    idx = perm[i:i + cfg['bc_minibatch']]
                    logits = self.prior(X[idx])
                    loss = F.nll_loss(F.log_softmax(logits, -1).clamp(min=-50.0), Y[idx])
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.prior.parameters(), 1.0)
                    opt.step()
                    agree.append((logits.argmax(-1) == Y[idx]).float().mean().item())
            it += 1
            win, term = self._recent()
            self.history.append(dict(phase='imitation', minutes=self._minutes(), env_steps=self.col.env_steps,
                                     bc_loss=loss.item(), bc_agree=float(np.mean(agree[-5:])),
                                     beta=beta, win=win, term=term, episodes=len(self.col.episodes)))
            if it % max(1, cfg['print_every'] // 2) == 0:
                h = self.history[-1]
                print(f"[{self.setting} BC] {h['minutes']:5.1f}m it={it} steps={h['env_steps']} "
                      f"loss={h['bc_loss']:.3f} agree={h['bc_agree']:.3f} beta={beta:.2f} term30={term:.3f}")

    def freeze_prior(self, copy_trunk=True):
        """Freeze pi_0; the Q-network starts from its convolutional features."""
        if copy_trunk and not self.prior_frozen:
            self.q.trunk.load_state_dict(self.prior.trunk.state_dict())
            self.q_targ.load_state_dict(self.q.state_dict())
        for p in self.prior.parameters():
            p.requires_grad_(False)
        self.prior.eval()
        self.prior_frozen = True
        self.opt = torch.optim.Adam(self.q.parameters(), lr=self.cfg['lr'], eps=1e-5)

    def add_reference(self):
        """Freeze the current policy as the 'reference' league opponent."""
        self.ref_path = save_policy(self.actor, os.path.join(self.work_dir, f'_ref_{self.setting}.pt'))
        self.league.add_snapshot(self.actor, name='reference')
        self.league.snapshots.remove('reference')
        self.league.members['reference'].kind = 'reference'

    # ---------------------------------------------------------------------------------------
    @torch.no_grad()
    def collect(self, T, use_prior):
        K, N, cfg = self.col.K, self.col.N, self.cfg
        kls, n_live = 0.0, 0.0
        for _ in range(T):
            out = self.col.out
            x, m = out['x'], out['m']
            xt = torch.as_tensor(x, device=DEVICE).view(K * N, 13, 13, 7)
            logp0 = F.log_softmax(self.prior(xt), -1)
            if use_prior:
                logp = logp0
            else:
                logp = F.log_softmax(logp0 + self.q(xt) / self.tau, -1)
            a = torch.distributions.Categorical(logits=logp).sample()
            klpen = (logp.gather(1, a[:, None]) - logp0.gather(1, a[:, None])).squeeze(1)
            new, losses = self.col.step(a.view(K, N).cpu().numpy())
            mt = torch.as_tensor(m, device=DEVICE)
            self.replay.add(xt.view(K, N, 13, 13, 7).half(), logp0.clamp(min=-60.0).view(K, N, -1).half(),
                            a.view(K, N).to(torch.uint8),
                            torch.as_tensor(shaped_reward(new, losses, m, cfg), device=DEVICE),
                            torch.as_tensor(done_flags(new, m), device=DEVICE).half(),
                            mt > 0, klpen.view(K, N).half())
            kls += float((klpen.view(K, N) * mt).sum())
            n_live += float(mt.sum())
        return kls / max(n_live, 1.0)

    def update(self):
        cfg, tau = self.cfg, self.tau
        b = self.replay.sample(cfg['batch_size'], cfg['n_step'], cfg['gamma'], tau)
        with torch.no_grad():
            qn = self.q_targ(b['obs_n'])
            z = (b['logp0_n'] + qn / tau).masked_fill(~self.q.mask(b['obs_n']), -1e9)
            y = b['G'] + b['boot'] * tau * torch.logsumexp(z, -1)
        q_all = self.q(b['obs'])
        q = q_all.gather(1, b['act'][:, None]).squeeze(1)
        loss = F.smooth_l1_loss(q, y, beta=cfg['huber_beta'])
        self.opt.zero_grad()
        loss.backward()
        gn = nn.utils.clip_grad_norm_(self.q.parameters(), cfg['max_grad_norm'])
        self.opt.step()
        with torch.no_grad():
            for p, pt in zip(self.q.parameters(), self.q_targ.parameters()):
                pt.lerp_(p, cfg['polyak'])
            legal = self.q.mask(b['obs'])
            spread = (q_all.masked_fill(~legal, float('-inf')).max(-1).values
                      - q_all.masked_fill(~legal, float('inf')).min(-1).values)
        self.updates += 1
        return dict(loss=loss.item(), q=q.mean().item(), target=y.mean().item(),
                    q_spread=spread.mean().item(), grad_norm=float(gn), batch=len(q))

    def rl(self, seconds, validate=True, tau_start=None, tau_end=None, prior_act_iters=None):
        cfg = self.cfg
        tau_start = cfg['tau_start'] if tau_start is None else tau_start
        tau_end = cfg['tau_end'] if tau_end is None else tau_end
        prior_iters = cfg['prior_act_iters'] if prior_act_iters is None else prior_act_iters
        if not self.prior_frozen:
            self.freeze_prior()
        t0 = time.monotonic()
        last_snap = last_val = t0
        iter_time, it0 = None, self.iteration
        while True:
            elapsed = time.monotonic() - t0
            if elapsed + (iter_time or 0.0) * 1.5 > seconds:
                break
            frac = min(1.0, elapsed / (seconds * cfg['tau_anneal_frac']))
            self.set_tau(tau_start * (tau_end / tau_start) ** frac)
            ti = time.monotonic()
            use_prior = self.iteration - it0 < prior_iters
            kl = self.collect(cfg['rollout_len'], use_prior)
            infos = []
            if self.replay.ready(cfg['n_step'], cfg['learn_after_steps']):
                infos = [self.update() for _ in range(cfg['updates_per_iter'])]
            info = {k: float(np.mean([d[k] for d in infos])) for k in infos[0]} if infos else {}
            self.iteration += 1
            dt = time.monotonic() - ti
            iter_time = dt if iter_time is None else 0.8 * iter_time + 0.2 * dt
            now = time.monotonic()
            if not use_prior and now - last_snap >= cfg['snapshot_every_min'] * 60:
                self.league.add_snapshot(self.actor)
                last_snap = now
            win, term = self._recent()
            self.history.append(dict(phase='rl', minutes=self._minutes(), env_steps=self.col.env_steps,
                                     episodes=len(self.col.episodes), win=win, term=term, tau=self.tau,
                                     kl=kl, acting='prior' if use_prior else 'soft-q', **info))
            if self.iteration % cfg['print_every'] == 0 and info:
                print(f"[{self.setting} SQL] {self._minutes():5.1f}m it={self.iteration} steps={self.col.env_steps} "
                      f"eps={len(self.col.episodes)} win30={win:.2f} term30={term:.3f} tau={self.tau:.2f} "
                      f"KL={kl:.3f} loss={info['loss']:.4f} Q={info['q']:+.2f} spread={info['q_spread']:.2f} "
                      f"({'prior' if use_prior else 'soft-q'}, {dt:.2f}s/it)")
            if (validate and not use_prior and now - last_val >= cfg['val_every_min'] * 60
                    and seconds - (now - t0) > 90):
                self.validate()
                last_val = time.monotonic()

    # ---------------------------------------------------------------------------------------
    def _matchups(self, candidates, episodes):
        """{(tau_scale, T): (mean term, {opponent: term})} of the current Q (red) on the validation seeds.
        GPU: all envs batched through the policy; CPU: worker processes."""
        if DEVICE.type != 'cuda':
            return self._matchups_workers(candidates, episodes)
        if self._val_venv is None:
            self._val_venv = L.ParallelBattleEnv(self.setting, n_envs=self.cfg['n_envs'], seed=99,
                                                 max_cycles=self.cfg['max_cycles'])
            self._val_venv.reset()
        seeds = L.validation_seeds(episodes, base=self.cfg['val_seed'])
        scores = {}
        try:
            for scale, t in candidates:
                self.actor.set_tau(self.tau * scale)
                terms = {}
                for i, name in enumerate(self.cfg['val_opponents']):
                    opp = parse_opponent(name, self.cfg['val_seed'] + i)
                    eps = play_batched(self._val_venv, self.actor, opp, seeds, t)
                    terms[name] = round(L.summarize(eps)['sb_term'], 3)
                scores[(scale, t)] = (float(np.mean(list(terms.values()))), terms)
        finally:
            self.actor.set_tau(self.tau)
        return scores

    def _matchups_workers(self, candidates, episodes):
        jobs, paths = {}, {}
        try:
            for scale in sorted({c[0] for c in candidates}):
                self.actor.set_tau(self.tau * scale)
                paths[scale] = save_policy(self.actor, os.path.join(self.work_dir, f'_val_{self.setting}_{scale:g}.pt'))
        finally:
            self.actor.set_tau(self.tau)
        for scale, t in candidates:
            for name in self.cfg['val_opponents']:
                jobs[f'{scale}|{t}|{name}'] = (dict(kind='torchscript', path=paths[scale], temperature=t),
                                               opponent_spec(name))
        seeds = L.validation_seeds(episodes, base=self.cfg['val_seed'])
        res = L.run_matchups(jobs, self.setting, seeds, n_workers=self.cfg['val_workers'], verbose=False)
        scores = {}
        for scale, t in candidates:
            terms = {name: round(L.summarize(res[f'{scale}|{t}|{name}'])['sb_term'], 3)
                     for name in self.cfg['val_opponents']}
            scores[(scale, t)] = (float(np.mean(list(terms.values()))), terms)
        return scores

    def validate(self):
        score, terms = self._matchups([(1.0, 1.0)], self.cfg['val_episodes'])[(1.0, 1.0)]
        self.val_log.append(dict(minutes=self._minutes(), iteration=self.iteration, score=score,
                                 terms=terms, tau=self.tau))
        tag = ''
        if self.best_state is None or score > self.best_score + self.cfg['val_margin']:
            self.best_score, tag = score, '  <- kept'
            self.best_state = (copy.deepcopy(self.q.state_dict()), self.tau)
        print(f"[{self.setting} VAL] {self._minutes():5.1f}m it={self.iteration} tau={self.tau:.2f} "
              f"score={score:.3f} terms {terms}{tag}")
        return score

    def finalize(self, seconds_left=float('inf')):
        """Validate the last Q, keep the best checkpoint, then pick the export (tau scale, temperature).
        Sets the exported policy's tau (self.tau stays the training value) and returns the temperature.
        Each step is skipped when the remaining budget cannot pay for it."""
        t0 = time.monotonic()
        if seconds_left > 30:
            self.validate()
        if self.best_state is not None:
            self.q.load_state_dict(self.best_state[0])
            self.set_tau(self.best_state[1])
        self.export_tau_scale = 1.0
        cands = [tuple(c) for c in self.cfg['export_candidates']]
        default = (1.0, 1.0)
        spent = time.monotonic() - t0
        if len(cands) < 2 or seconds_left - spent < 1.2 * len(cands) * max(spent, 10.0):
            return 1.0
        scores = self._matchups(cands, self.cfg['val_episodes'])
        bonus = lambda c: self.cfg['export_margin'] if c == default else 0.0
        best = max(cands, key=lambda c: scores[c][0] + bonus(c))
        self.export_tau_scale = best[0]
        self.actor.set_tau(self.tau * best[0])
        print(f"[{self.setting} EXPORT] tau={self.tau:.2f}; (tau scale, T) scores "
              f"{({f'{c[0]:g},{c[1]:g}': round(v[0], 3) for c, v in scores.items()})} -> {best}")
        return best[1]
