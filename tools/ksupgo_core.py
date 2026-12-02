# %% [network]
ALG_NAME = 'ksupgo'
ALG_FAMILY = 'policy-based'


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


class Actor(nn.Module):
    """obs (N,13,13,7) -> logits (N,21); illegal actions (from the local obs) get -1e9.

    symmetric=True makes the policy equivariant to the up/down flip of the world:
    logits(o)[a] = f(o)[a] + f(flip(o))[vflip(a)]. Hard maps are drawn uniformly in y, so a
    strategy that only works 'from the top' is an exploit of one opponent, not a skill.
    """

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
        z = self.head(self.trunk(obs))
        if self.symmetric:
            z = 0.5 * (z + self.head(self.trunk(obs.flip(1)))[:, self.vflip])
        return z.masked_fill(~self.mask(obs), -1e9)


class ExportActor(nn.Module):
    """What the .pt file contains: masked logits divided by the export temperature."""

    def __init__(self, actor, temperature=1.0):
        super().__init__()
        self.actor = actor
        self.inv_t = 1.0 / float(temperature)

    def forward(self, obs):
        return self.actor(obs) * self.inv_t


class Critic(nn.Module):
    """V(o_i, s): the agent's view + the global state pooled to 15x15 (training only)."""

    def __init__(self, c=32, hidden=256):
        super().__init__()
        self.local = Trunk(c, hidden)
        self.glob = nn.Sequential(
            nn.Conv2d(7, c, 3, padding=1), nn.ReLU(),
            nn.Conv2d(c, c, 3, stride=2), nn.ReLU(),                 # 15 -> 7
            nn.Flatten(), nn.Linear(c * 7 * 7, hidden), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def global_features(self, states):                               # (B,45,45,7) -> (B,hidden)
        return self.glob(F.avg_pool2d(states.permute(0, 3, 1, 2).contiguous(), 3))

    def forward(self, obs, gfeat):                                   # gfeat: one row per sample
        return self.head(torch.cat([self.local(obs), gfeat], 1)).squeeze(-1)


def save_policy(actor, path, temperature=1.0):
    module = ExportActor(copy.deepcopy(actor).cpu().eval(), temperature).eval()
    with torch.no_grad():
        traced = torch.jit.trace(module, torch.zeros(2, 13, 13, 7))
    torch.jit.save(traced, path)
    return path


# %% [algorithm]
KS_CFG = dict(
    # data collection
    n_envs=min(8, 2 * (os.cpu_count() or 2)), rollout_len=64, max_cycles=500,
    # network
    actor_channels=64, critic_channels=32, hidden=256, symmetric=True,
    # imitation warm start (DAgger on the scripted teacher)
    # teacher: hits the adjacent enemy with the HIGHEST HP (ablation, heuristic_study/: the target rule
    # matters little; 'highest' lost fewer units than the original 'lowest')
    teacher='aggressive', teacher_target='highest', bc_minutes=4.0, bc_rollout=32, bc_epochs=3, bc_beta_end=0.2, bc_lr=1e-3,
    # actor-critic
    gamma=0.98, lam=0.95, upgo_coef=1.0, rho_bar=1.0, epochs=2, minibatch=4096, target_kl=0.03,
    lr_actor=2.5e-4, lr_critic=5e-4, entropy_coef=0.005, max_grad_norm=1.0, critic_warmup_iters=3,
    ks_start=1.0, ks_end=0.3, ks_decay_frac=0.5,             # kickstarting weight schedule
    # rewards used for learning (environment rewards are left untouched)
    reward_args=dict(step_reward=0.0, dead_penalty=-5.0, attack_penalty=-0.01),
    reward_scale=0.2,       # env units -> kill +1, death -1, hit +0.04
    team_coef=0.1,          # every agent: +0.1 per enemy killed, -0.1 per team mate lost
    win_bonus=1.0,          # agents alive at the end: +1 win, -1 loss
    # league (the learner always plays red, as in Subtask B)
    # 'hold' is left out of training: the teacher already beats it, and a learner that does not
    # finish a static line plays 500-step games with a handful of survivors (wasted samples)
    league=dict(pfsp='hard', power=1.0, floor=0.05, max_snapshots=8, random=False,
                heuristics=('aggressive', 'zone'),
                heuristic_noises=(0.0, 0.3),        # noisy copies: easier opponents red can beat
                group_share={'heuristic': 0.5, 'snapshot': 0.33, 'reference': 0.17}),   # no base policy
    snapshot_every_min=3.0,
    # checkpoint selection on validation seeds (never the official ones). Hard maps differ a lot
    # from seed to seed: few episodes => picking the luckiest checkpoint, hence 16 and a margin.
    # 'reference' plays in the training league, so it is not a fair judge: validation uses the
    # two focus-fire heuristics only, on 32 maps (cheap when batched on the GPU)
    val_every_min=10.0, val_episodes=32, val_opponents=('aggressive', 'zone'),
    val_margin=0.03, val_seed=41_000_000, export_temperatures=(1.0, 1.5),
    val_workers=min(4, os.cpu_count() or 2),   # CPU-only evaluation; each worker loads torch
    print_every=5,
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
    out = venv.reset()                                   # every env has a live episode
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


@torch.no_grad()
def lambda_and_upgo(rew, done, alive, values, v_boot, gamma, lam):
    """GAE(lambda) advantages, lambda-returns and UPGO advantages, all (T,K,N).

    UPGO (AlphaStar) follows the sampled trajectory while the next action looked at least as good
    as the value estimate, and bootstraps from V otherwise: it only learns from better-than-expected
    continuations."""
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


class KSUPGO:
    """Kickstarted UPGO actor-critic with a PFSP league.

    1. imitation(): DAgger on a scripted focus-fire teacher written in this notebook.
    2. rl(): actor-critic. Policy gradient weighted by truncated importance ratios (IMPALA),
       advantage = GAE(lambda) + UPGO, kickstarting cross-entropy to the teacher with a decaying
       weight, entropy bonus, early stop of the epoch loop when KL(behaviour || current) > target.
       Critic V(o_i, s) uses the global state (CTDE). Opponents come from a league sampled with
       PFSP: heuristics, frozen snapshots of the learner and the frozen imitation policy. The staff
       base policy is never used for training, validation or initialisation.
    """

    def __init__(self, cfg, setting, seed, actor=None, critic=None, work_dir='.'):
        self.cfg, self.setting, self.seed, self.work_dir = cfg, setting, seed, work_dir
        seed_everything(seed)
        self.actor = actor if actor is not None else Actor(cfg['actor_channels'], cfg['hidden'], cfg['symmetric'])
        self.critic = critic if critic is not None else Critic(cfg['critic_channels'], cfg['hidden'])
        self.actor.to(DEVICE)
        self.critic.to(DEVICE)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=cfg['lr_actor'], eps=1e-5)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=cfg['lr_critic'], eps=1e-5)
        self.league = L.make_league(device=DEVICE, seed=seed, **cfg['league'])    # never the base policy
        self.venv = L.ParallelBattleEnv(setting, n_envs=cfg['n_envs'], seed=seed,
                                        reward_args=cfg['reward_args'], max_cycles=cfg['max_cycles'],
                                        return_state=True)
        self.col = Collector(self.venv, self.league)
        self.teacher = L.HeuristicPolicy(cfg['teacher'], seed=seed + 7,
                                         target=cfg.get('teacher_target', 'lowest'))
        self.rng = np.random.default_rng(seed + 11)
        self.history, self.iteration = [], 0
        self.best_score, self.best_state, self.val_log = -1.0, None, []
        self._val_venv, self.ref_path = None, None
        self.t_start = time.monotonic()

    def add_reference(self):
        """Freeze the current actor as the 'reference' opponent (league + validation)."""
        self.ref_path = save_policy(self.actor, os.path.join(self.work_dir, f'_ref_{self.setting}.pt'))
        self.league.add_snapshot(self.actor, name='reference')
        self.league.snapshots.remove('reference')           # never evicted with the snapshots
        self.league.members['reference'].kind = 'reference'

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

    # ---------------------------------------------------------------------------------------
    def imitation(self, seconds):
        cfg, K, N = self.cfg, self.col.K, self.col.N
        opt = torch.optim.Adam(self.actor.parameters(), lr=cfg['bc_lr'], eps=1e-5)
        t0, it = time.monotonic(), 0
        while time.monotonic() - t0 < seconds:
            beta = 1.0 + (cfg['bc_beta_end'] - 1.0) * min(1.0, (time.monotonic() - t0) / seconds)
            X, Y = [], []
            for _ in range(cfg['bc_rollout']):
                x, m = self.col.out['x'], self.col.out['m']
                flat = x.reshape(K * N, 13, 13, 7)
                teach = self.teacher.act(flat).reshape(K, N)
                with torch.no_grad():
                    logits = self.actor(torch.as_tensor(flat, device=DEVICE))
                    student = torch.distributions.Categorical(logits=logits).sample().view(K, N).cpu().numpy()
                drive = self.rng.random(K) < beta                      # teacher drives these envs
                live = m > 0
                X.append(x[live])
                Y.append(teach[live])
                self.col.step(np.where(drive[:, None], teach, student))
            X = torch.as_tensor(np.concatenate(X), device=DEVICE)
            Y = torch.as_tensor(np.concatenate(Y), device=DEVICE)
            agree = []
            for _ in range(cfg['bc_epochs']):
                perm = torch.randperm(len(X), device=DEVICE)
                for i in range(0, len(X), cfg['minibatch']):
                    idx = perm[i:i + cfg['minibatch']]
                    logits = self.actor(X[idx])
                    # clamp: a masked (-1e9) label would otherwise blow the loss up
                    loss = F.nll_loss(F.log_softmax(logits, -1).clamp(min=-50.0), Y[idx])
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.actor.parameters(), cfg['max_grad_norm'])
                    opt.step()
                    agree.append((logits.argmax(-1) == Y[idx]).float().mean().item())
            it += 1
            win, term = self._recent()
            self.history.append(dict(phase='imitation', minutes=self._minutes(), env_steps=self.col.env_steps,
                                     bc_loss=loss.item(), bc_agree=float(np.mean(agree[-5:])),
                                     beta=beta, win=win, term=term, episodes=len(self.col.episodes)))
            if it % cfg['print_every'] == 0:
                h = self.history[-1]
                print(f"[{self.setting} BC] {h['minutes']:5.1f}m it={it} steps={h['env_steps']} "
                      f"loss={h['bc_loss']:.3f} agree={h['bc_agree']:.3f} beta={beta:.2f} term30={term:.3f}")

    # ---------------------------------------------------------------------------------------
    def collect(self, T):
        cfg, K, N = self.cfg, self.col.K, self.col.N
        z = lambda *s, dt=torch.float32: torch.zeros(s, dtype=dt, device=DEVICE)
        b = dict(obs=z(T, K, N, 13, 13, 7, dt=torch.float16), act=z(T, K, N, dt=torch.long),
                 logp=z(T, K, N), teach=z(T, K, N, dt=torch.long), rew=z(T, K, N), done=z(T, K, N),
                 alive=z(T, K, N), states=z(T, K, 45, 45, 7, dt=torch.float16))
        for t in range(T):
            out = self.col.out
            x, m = out['x'], out['m']
            xt = torch.as_tensor(x, device=DEVICE).view(K * N, 13, 13, 7)
            with torch.no_grad():
                dist = torch.distributions.Categorical(logits=self.actor(xt))
                a = dist.sample()
                lp = dist.log_prob(a)
            teach = self.teacher.act(x.reshape(K * N, 13, 13, 7))
            new, losses = self.col.step(a.view(K, N).cpu().numpy())
            b['obs'][t] = xt.view(K, N, 13, 13, 7).half()
            b['act'][t], b['logp'][t] = a.view(K, N), lp.view(K, N)
            b['teach'][t] = torch.as_tensor(teach.reshape(K, N), device=DEVICE)
            b['rew'][t] = torch.as_tensor(shaped_reward(new, losses, m, cfg), device=DEVICE)
            b['done'][t] = torch.as_tensor(done_flags(new, m), device=DEVICE)
            b['alive'][t] = torch.as_tensor(m, device=DEVICE)
            b['states'][t] = torch.as_tensor(out['state'], device=DEVICE).half()
        last = self.col.out
        b['last_obs'] = torch.as_tensor(last['x'], device=DEVICE).view(K * N, 13, 13, 7)
        b['last_alive'] = torch.as_tensor(last['m'], device=DEVICE)
        b['last_state'] = torch.as_tensor(last['state'], device=DEVICE)
        return b

    def update(self, b, ks_w):
        cfg = self.cfg
        T, K, N = b['act'].shape
        states = torch.cat([b['states'].view(T * K, 45, 45, 7).float(), b['last_state']])
        sidx = torch.arange(T * K, device=DEVICE).view(T, K, 1).expand(T, K, N).reshape(-1)
        last_sidx = (T * K + torch.arange(K, device=DEVICE)).view(K, 1).expand(K, N).reshape(-1)
        obs_all = b['obs'].view(-1, 13, 13, 7)
        with torch.no_grad():
            gfeat = self.critic.global_features(states)
            values = torch.cat([self.critic(obs_all[i:i + 8192].float(), gfeat[sidx[i:i + 8192]])
                                for i in range(0, len(obs_all), 8192)]).view(T, K, N)
            v_boot = self.critic(b['last_obs'], gfeat[last_sidx]).view(K, N) * b['last_alive']
        adv, ret, upgo = lambda_and_upgo(b['rew'], b['done'], b['alive'], values, v_boot,
                                         cfg['gamma'], cfg['lam'])
        valid = (b['alive'].reshape(-1) > 0).nonzero().squeeze(1)
        A = (adv + cfg['upgo_coef'] * upgo).reshape(-1)[valid]
        A = (A - A.mean()) / (A.std() + 1e-8)
        obs, s_i = obs_all[valid], sidx[valid]
        act, logp_old = b['act'].reshape(-1)[valid], b['logp'].reshape(-1)[valid]
        teach, ret = b['teach'].reshape(-1)[valid], ret.reshape(-1)[valid]
        train_actor = self.iteration >= cfg['critic_warmup_iters']
        logs = []
        for epoch in range(cfg['epochs']):
            perm = torch.randperm(len(valid), device=DEVICE)
            kls = []
            for i in range(0, len(valid), cfg['minibatch']):
                idx = perm[i:i + cfg['minibatch']]
                o = obs[idx].float()
                logits = self.actor(o)
                logp_all = F.log_softmax(logits, -1)
                lp = logp_all.gather(1, act[idx, None]).squeeze(1)
                ratio = torch.exp(lp - logp_old[idx])
                w = ratio.clamp(max=cfg['rho_bar']).detach()             # truncated IS (IMPALA)
                pg = -(w * lp * A[idx]).mean()
                ent = torch.distributions.Categorical(logits=logits).entropy().mean()
                ks = F.nll_loss(logp_all.clamp(min=-50.0), teach[idx])  # kickstarting
                kl = (logp_old[idx] - lp).mean()
                if train_actor:
                    loss_a = pg - cfg['entropy_coef'] * ent + ks_w * ks
                    self.opt_a.zero_grad()
                    loss_a.backward()
                    nn.utils.clip_grad_norm_(self.actor.parameters(), cfg['max_grad_norm'])
                    self.opt_a.step()
                v = self.critic(o, self.critic.global_features(states)[s_i[idx]])
                loss_v = F.smooth_l1_loss(v, ret[idx])
                self.opt_c.zero_grad()
                loss_v.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), cfg['max_grad_norm'])
                self.opt_c.step()
                kls.append(kl.item())
                logs.append((pg.item(), loss_v.item(), ent.item(), ks.item(), kl.item()))
            if train_actor and np.mean(kls) > cfg['target_kl']:
                break
        pg, lv, ent, ks, kl = np.mean(logs, axis=0)
        return dict(pg=pg, v_loss=lv, entropy=ent, ks=ks, kl=kl, epochs=epoch + 1,
                    samples=len(valid), adv_upgo=float(upgo.abs().mean()))

    def rl(self, seconds, ks_start=None, ks_end=None, validate=True):
        cfg = self.cfg
        ks_start = cfg['ks_start'] if ks_start is None else ks_start
        ks_end = cfg['ks_end'] if ks_end is None else ks_end
        t0 = time.monotonic()
        last_snap = last_val = t0
        iter_time = None
        while True:
            elapsed = time.monotonic() - t0
            if elapsed + (iter_time or 0.0) * 1.2 > seconds:
                break
            frac = min(1.0, elapsed / (seconds * cfg['ks_decay_frac']))
            ks_w = ks_start + (ks_end - ks_start) * frac
            ti = time.monotonic()
            b = self.collect(cfg['rollout_len'])
            info = self.update(b, ks_w)
            self.iteration += 1
            dt = time.monotonic() - ti
            iter_time = dt if iter_time is None else 0.8 * iter_time + 0.2 * dt
            now = time.monotonic()
            if now - last_snap >= cfg['snapshot_every_min'] * 60:
                self.league.add_snapshot(self.actor)
                last_snap = now
            win, term = self._recent()
            self.history.append(dict(phase='rl', minutes=self._minutes(), env_steps=self.col.env_steps,
                                     episodes=len(self.col.episodes), win=win, term=term, ks_w=ks_w, **info))
            if self.iteration % cfg['print_every'] == 0:
                h = self.history[-1]
                print(f"[{self.setting} RL] {h['minutes']:5.1f}m it={self.iteration} steps={h['env_steps']} "
                      f"eps={h['episodes']} win30={win:.2f} term30={term:.3f} ks={ks_w:.2f} "
                      f"pg={info['pg']:+.3f} v={info['v_loss']:.3f} ent={info['entropy']:.2f} "
                      f"kl={info['kl']:.4f} ep={info['epochs']} ({dt:.1f}s/it)")
            if validate and now - last_val >= cfg['val_every_min'] * 60 and seconds - (now - t0) > 90:
                self.validate()
                last_val = time.monotonic()

    # ---------------------------------------------------------------------------------------
    def _val_opponents(self):
        opp = {}
        for i, name in enumerate(self.cfg['val_opponents']):
            if name == 'reference':
                if 'reference' in self.league:
                    opp[name] = self.league.members['reference'].policy
            else:
                opp[name] = L.HeuristicPolicy(name, seed=self.cfg['val_seed'] + i)
        return opp

    def _matchups(self, temperatures, episodes):
        """Score the current actor (red) against the validation opponents on the validation seeds,
        for each temperature: {T: (mean term, {opponent: term})}. On a GPU all envs are batched
        through the actor; on CPU, worker processes (one episode each) are faster."""
        if DEVICE.type != 'cuda':
            return self._matchups_workers(temperatures, episodes)
        if self._val_venv is None:
            self._val_venv = L.ParallelBattleEnv(self.setting, n_envs=self.cfg['n_envs'], seed=99,
                                                 max_cycles=self.cfg['max_cycles'])
            self._val_venv.reset()
        seeds = L.validation_seeds(episodes, base=self.cfg['val_seed'])
        scores = {}
        for t in temperatures:
            terms = {}
            for name, opp in self._val_opponents().items():
                opp.reseed(self.cfg['val_seed'])
                eps = play_batched(self._val_venv, self.actor, opp, seeds, t)
                terms[name] = round(L.summarize(eps)['sb_term'], 3)
            scores[t] = (float(np.mean(list(terms.values()))), terms)
        return scores

    def _matchups_workers(self, temperatures, episodes):
        path = save_policy(self.actor, os.path.join(self.work_dir, f'_val_{self.setting}.pt'))
        specs = {}
        for name in self.cfg['val_opponents']:
            if name == 'reference':
                if self.ref_path:
                    specs[name] = dict(kind='torchscript', path=self.ref_path)
            else:
                specs[name] = dict(kind='heuristic', mode=name)
        jobs = {f'{t}|{name}': (dict(kind='torchscript', path=path, temperature=t), spec)
                for t in temperatures for name, spec in specs.items()}
        seeds = L.validation_seeds(episodes, base=self.cfg['val_seed'])
        res = L.run_matchups(jobs, self.setting, seeds, n_workers=self.cfg['val_workers'], verbose=False)
        scores = {}
        for t in temperatures:
            terms = {name: round(L.summarize(res[f'{t}|{name}'])['sb_term'], 3) for name in specs}
            scores[t] = (float(np.mean(list(terms.values()))), terms)
        return scores

    def validate(self):
        score, terms = self._matchups([1.0], self.cfg['val_episodes'])[1.0]
        self.val_log.append(dict(minutes=self._minutes(), iteration=self.iteration, score=score, terms=terms))
        tag = ''
        if self.best_state is None or score > self.best_score + self.cfg['val_margin']:
            self.best_score, self.best_state, tag = score, copy.deepcopy(self.actor.state_dict()), '  <- kept'
        print(f"[{self.setting} VAL] {self._minutes():5.1f}m it={self.iteration} score={score:.3f} "
              f"terms {terms}{tag}")
        return score

    def finalize(self, seconds_left=float('inf')):
        """Validate the last policy, keep the best checkpoint, pick the export temperature.
        Each step is skipped when the remaining budget cannot pay for it."""
        t0 = time.monotonic()
        if seconds_left > 30:
            self.validate()
        if self.best_state is not None:
            self.actor.load_state_dict(self.best_state)
        temps = self.cfg['export_temperatures']
        spent = time.monotonic() - t0
        if len(temps) < 2 or seconds_left - spent < 1.5 * len(temps) * max(spent, 10.0):
            return 1.0 if 1.0 in temps else temps[0]
        scores = self._matchups(temps, self.cfg['val_episodes'])
        best = max(temps, key=lambda t: scores[t][0])
        print(f"[{self.setting} EXPORT] temperature scores {({t: round(v[0], 3) for t, v in scores.items()})} -> T={best:g}")
        return best
