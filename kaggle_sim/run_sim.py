"""Simulate a Kaggle run on local hardware: same notebook code, but the training budget is the NUMBER OF PPO
ITERATIONS Kaggle reaches in its wall-clock budget (Kaggle P100/T4 log: ~2.85 s/it).
usage: python run_sim.py <notebook smoke.py> <out_dir>   env: ITERS_EASY (315), ITERS_HARD (840), SKIP_EASY"""
import os, sys, time
src_path, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True); os.chdir(out_dir)
src = open(src_path, encoding="utf-8").read()
def rep(a, b):
    global src
    assert a in src, a
    src = src.replace(a, b)
rep("SMOKE_TEST = True", "SMOKE_TEST = False") if "SMOKE_TEST = True" in src else None
rep("SPEED_BENCH = True", "SPEED_BENCH = False") if "SPEED_BENCH = True" in src else None
rep("TRAINING_LIMIT_SECONDS = 60 * 60", "TRAINING_LIMIT_SECONDS = 10**9   # sim: budget is iterations")
rep("while elapsed() + (iter_time or 0.0) * 1.2 < budget_seconds:", "while it < ITER_BUDGET[setting]:")
if "            sampler.prog = elapsed() / budget_seconds\n" in src:     # v4 notebook: time progress -> iterations
    rep("            sampler.prog = elapsed() / budget_seconds\n", "            sampler.prog = it / ITER_BUDGET[setting]\n")
VARIANT = os.environ.get("VARIANT", "final")
MODS = VARIANT.split("+")[1:]; VARIANT = VARIANT.split("+")[0]   # e.g. "pfsp_curr+ap": base variant + modifiers
SEED_OFF = int(os.environ.get("SEED_OFF", "0"))
rep("TRAIN_SEEDS = {'easy': 123, 'hard': 456}", f"TRAIN_SEEDS = {{'easy': {123 + SEED_OFF}, 'hard': {456 + SEED_OFF}}}")
if VARIANT == "v1":            # random only, no snapshot selection (the gate never opens)
    rep("gate_entropy=1.0,", "gate_entropy=-1.0,")
elif VARIANT == "no_mask":     # actor without the action mask
    rep("return self.out(self.trunk(obs)).masked_fill(~self.mask(obs), -1e9)", "return self.out(self.trunk(obs))")
elif VARIANT == "no_attn":     # critic sees only the agent's own observation (IPPO-style CNN critic)
    rep("return self.v(self.encoder(tok, src_key_padding_mask=pad)).squeeze(-1)", "return self.v(tok).squeeze(-1)")
elif VARIANT == "no_combo":    # plain MAPPO reward / critic schedule
    rep("team_mix=0.5, time_coef=0.005, critic_every=4,", "team_mix=0.0, time_coef=0.0, critic_every=1,")
elif VARIANT == "mixed_early": # aggressive opponents from iteration 1 (before the phase transition)
    rep("gate_entropy=1.0, gate_min_iters=20", "gate_entropy=99.0, gate_min_iters=1")
elif VARIANT == "strong_gated":  # after the gate: also the strong heuristics (commander/crescent/lanchester)
    rep("self.pool = [RandomPolicy(seed=seed + 901)]", "self.pool = [RandomPolicy(seed=seed + 901)] + strong_pool(seed)")
    src = """import sys as _s; _s.path.insert(0, '/t/work'); import bz_league as _L
def strong_pool(seed):
    p = []
    for i, m in enumerate(('commander', 'crescent', 'lanchester')):
        for j, nz in enumerate((0.3, 0.0)):
            h = _L.HeuristicPolicy(m, seed=seed + 100 + 10 * i + j, noise=nz); h.name = f'{m}@{nz}'; p.append(h)
    return p
""" + src
elif VARIANT == "strong_late":  # gate -> aggr mix; STRONG_DELAY iterations later also the strong heuristics
    rep("            snap_score = float('nan')\n",
        "            if gate_it is not None and it == gate_it + STRONG_DELAY:\n"
        "                sampler.pool = sampler.pool + strong_pool(seed); print(f'[{setting}] it={it}: + strong heuristics', flush=True)\n"
        "            snap_score = float('nan')\n")
    src = "import os\nSTRONG_DELAY = int(os.environ.get('STRONG_DELAY', '200'))\n" + src
    src = """import sys as _s; _s.path.insert(0, '/t/work'); import bz_league as _L
def strong_pool(seed):
    p = []
    for i, m in enumerate(('commander', 'crescent', 'lanchester')):
        for j, nz in enumerate((0.3, 0.0)):
            h = _L.HeuristicPolicy(m, seed=seed + 100 + 10 * i + j, noise=nz); h.name = f'{m}@{nz}'; p.append(h)
    return p
""" + src
elif VARIANT in ("pfsp_curr", "pfsp_passive"):
    # pfsp_passive: like pfsp_curr, plus two PASSIVE opponents in the always-on pool (hold = stand still and
    # hit what is adjacent; greenhold = occupy the green zone and hold its edge) -> the learner must go and hunt.
    # after the gate: Random / aggr@0.5 / aggr@0.2 as in final. Strong heuristics are unlocked once the win rate
    # vs aggr@0.2 is >= UNLOCK_WIN (last WIN_WINDOW games); they start at noise 0.5. Per strong heuristic: win
    # rate >= STEP_WIN (last STRONG_WINDOW games at that level) -> noise -0.1; < BACK_WIN -> noise +0.1 (back-off,
    # max 0.8). Half of the games after unlocking go to the strong group, sampled PFSP-'var' (p(1-p) + 0.05).
    # When the curriculum gets harder the best-snapshot record is reset (scores at different levels differ).
    rep("    sampler = OpponentSampler(seed)\n", "    sampler = CurriculumSampler(seed)\n")
    rep("            snap_score = float('nan')\n",
        "            if gate_it is not None and sampler.update(col.episodes, it, setting):\n"
        "                best = dict(score=-1.0, state=None, it=None); n_eps_seen = len(col.episodes)\n"
        "            snap_score = float('nan')\n")
    curriculum = '''
import collections as _col, sys as _s
_s.path.insert(0, '/t/work'); import bz_league as _L
UNLOCK_WIN, STEP_WIN, BACK_WIN = 0.8, 0.6, 0.3
WIN_WINDOW, STRONG_WINDOW, STRONG_SHARE = 30, 20, 0.5
NOISE_START, NOISE_MAX, NOISE_STEP = 0.5, 0.8, 0.1
class CurriculumSampler(OpponentSampler):
    STRONG = ('commander', 'crescent', 'lanchester')
    def __init__(self, seed):
        super().__init__(seed)
        self.seed, self.unlocked, self.seen = seed, False, 0
        self.noise, self.strong, self.hist = {}, {}, {}
        if PASSIVE:
            for j, m in enumerate(('hold', 'greenhold')):
                h = _L.HeuristicPolicy(m, seed=seed + 300 + j); h.name = f'{m}@0.0'; self.pool.append(h)
    def _make(self, i, m):
        nz = round(self.noise[m], 1)
        h = _L.HeuristicPolicy(m, seed=self.seed + 100 + 10 * i + int(nz * 10), noise=nz); h.name = f'{m}@{nz}'
        self.hist[h.name] = _col.deque(maxlen=STRONG_WINDOW)          # fresh statistics for the new level
        self.strong[m] = h
    def _rate(self, name, n):
        h = self.hist.get(name)
        return float(np.mean(h)) if h is not None and len(h) >= n else None
    def __call__(self):
        if self.mixed and self.unlocked and self.rng.random() < STRONG_SHARE:
            names = list(self.strong)
            w = np.array([(lambda p: 0.25 if p is None else p * (1 - p))(self._rate(self.strong[m].name, 5)) + 0.05
                          for m in names])
            return self.strong[names[self.rng.choice(len(names), p=w / w.sum())]]
        return super().__call__()
    def update(self, episodes, it, setting):
        for e in episodes[self.seen:]:
            self.hist.setdefault(e['opp'], _col.deque(maxlen=WIN_WINDOW)).append(float(e['winner'] == 'red'))
        self.seen = len(episodes)
        harder = False
        if not self.unlocked:
            p = self._rate('aggr@0.2', WIN_WINDOW)
            if p is not None and p >= UNLOCK_WIN:
                self.unlocked = True
                for i, m in enumerate(self.STRONG):
                    self.noise[m] = NOISE_START; self._make(i, m)
                print(f'[curr {setting}] it={it}: win vs aggr@0.2 {p:.2f} -> unlock {[h.name for h in self.strong.values()]}', flush=True)
                harder = True
            return harder
        for i, m in enumerate(self.STRONG):
            old = self.strong[m].name; p = self._rate(old, STRONG_WINDOW)
            if p is None: continue
            if p >= STEP_WIN and self.noise[m] > 1e-6:
                self.noise[m] = max(0.0, self.noise[m] - NOISE_STEP); harder = True
            elif p < BACK_WIN and self.noise[m] < NOISE_MAX - 1e-6:
                self.noise[m] = min(NOISE_MAX, self.noise[m] + NOISE_STEP)
            else:
                continue
            self._make(i, m)
            print(f'[curr {setting}] it={it}: {old} win {p:.2f} -> {self.strong[m].name}', flush=True)
        return harder
'''
    curriculum = "PASSIVE = " + repr(VARIANT == "pfsp_passive") + chr(10) + curriculum
    if os.environ.get("CURR_TEST"):   # smoke test only: open everything at once, step every few games
        rep("gate_entropy=1.0, gate_min_iters=20", "gate_entropy=99.0, gate_min_iters=1")
        curriculum += "UNLOCK_WIN, STEP_WIN, BACK_WIN, WIN_WINDOW, STRONG_WINDOW = 0.0, 0.0, -1.0, 2, 2\n"
    i = src.index("def train_one_setting(")
    src = src[:i] + curriculum + "\n\n" + src[i:]
elif VARIANT == "big_actor":    # actor 64 channels / 256 hidden
    rep("channels=32, hidden=128,", "channels=64, hidden=256,")
elif VARIANT == "lr_anneal":    # actor+critic learning rate decays linearly to 0 over the iteration budget
    rep("            ti = time.monotonic(); it += 1\n",
        "            ti = time.monotonic(); it += 1\n"
        "            _f = max(0.0, 1.0 - (it - 1) / ITER_BUDGET[setting])\n"
        "            for _g in opt_a.param_groups: _g['lr'] = cfg['lr_actor'] * _f\n"
        "            for _g in opt_c.param_groups: _g['lr'] = cfg['lr_critic'] * _f\n")
elif VARIANT == "v3":        # MatDec_final_v3 unchanged (pass its smoke.py): checks async collection quality
    pass
elif VARIANT == "cmd_sched":
    # opponent schedule of the friend's MAPPO v16 (hard), WITHOUT their league self-play:
    #   progress p = it / ITER_BUDGET
    #   p < 0.06        : 40% Random, 60% commander @ noise 0.5
    #   0.06 <= p < 0.45: 15% Random, 85% commander, noise 0.35 -> 0.10 (linear)
    #   0.45 <= p < 0.80: 15% Random, 85% commander, noise 0.10 -> 0.00 (linear)
    #   p >= 0.80       : 15% Random, 85% commander @ 0.0
    # (their self-play share is replaced by Random here). No entropy gate, no in-training snapshot choice:
    # the last iteration is exported (selection is studied offline with snaps/, step S).
    rep("        return self.pool[self.rng.integers(len(self.pool))] if self.mixed else self.pool[0]\n",
        "        p = _PROG[0]\n"
        "        if self.rng.random() < (0.4 if p < 0.06 else 0.15):\n"
        "            return self.pool[0]\n"
        "        if p < 0.06: nz = 0.5\n"
        "        elif p < 0.45: nz = 0.35 + (0.10 - 0.35) * (p - 0.06) / 0.39\n"
        "        elif p < 0.80: nz = 0.10 * (1 - (p - 0.45) / 0.35)\n"
        "        else: nz = 0.0\n"
        "        nz = round(nz, 2)\n"
        "        if nz not in self.cmd:\n"
        "            h = _L.HeuristicPolicy('commander', seed=self.seed + 300 + len(self.cmd), noise=nz); h.name = f'commander@{nz}'\n"
        "            self.cmd[nz] = h\n"
        "        return self.cmd[nz]\n")
    rep("        self.mixed = False\n", "        self.mixed = False\n        self.cmd = {}; self.seed = seed\n")
    rep("            ti = time.monotonic(); it += 1\n",
        "            ti = time.monotonic(); it += 1\n"
        "            _PROG[0] = it / ITER_BUDGET[setting]\n")
    rep("gate_entropy=1.0,", "gate_entropy=-1.0,")
    src = "import sys as _s; _s.path.insert(0, '/t/work'); import bz_league as _L\n_PROG = [0.0]\n" + src
elif VARIANT == "v5_bastion":
    # MAT-Dec v5 candidate: commander schedule + defensive counter-attack heuristic ('bastion',
    # distinct from held-out hedgehog/zoneeco) to cure standoff against defensive opponents.
    # Fixes _PROG leak by storing self.prog per OpponentSampler instance (matching real notebook).
    # Noise reaches 0.0 at ZERO_AT (default 0.75) so Kaggle (~740 iters) still gets full-strength phase.
    # Combine with +adv0.05 or +adv to test bastion with/without the adv penalty.
    rep("        self.mixed = False\n",
        "        self.mixed = False\n"
        "        self.prog = 0.0; self.cmd = {}; self.bast = {}; self.seed = seed\n")
    rep("        return self.pool[self.rng.integers(len(self.pool))] if self.mixed else self.pool[0]\n",
        "        p = self.prog\n"
        "        if p < 0.06:\n"
        "            if self.rng.random() < 0.40: return self.pool[0]\n"
        "            nz = 0.5\n"
        "            use_bast = False\n"
        "        else:\n"
        "            r_share = 0.15 if p < _B_START else 0.10\n"
        "            b_share = 0.0 if p < _B_START else _B_SHARE\n"
        "            u = self.rng.random()\n"
        "            if u < r_share: return self.pool[0]\n"
        "            use_bast = (u < r_share + b_share)\n"
        "            if p < 0.45: nz = 0.35 + (0.10 - 0.35) * (p - 0.06) / 0.39\n"
        "            elif p < _Z_AT: nz = 0.10 * (1.0 - (p - 0.45) / max(1e-6, _Z_AT - 0.45))\n"
        "            else: nz = 0.0\n"
        "        nz = round(nz, 2)\n"
        "        if use_bast:\n"
        "            if nz not in self.bast:\n"
        "                h = _B.BastionPolicy(seed=self.seed + 500 + len(self.bast), noise=nz)\n"
        "                self.bast[nz] = h\n"
        "            return self.bast[nz]\n"
        "        if nz not in self.cmd:\n"
        "            h = _L.HeuristicPolicy('commander', seed=self.seed + 300 + len(self.cmd), noise=nz); h.name = f'commander@{nz}'\n"
        "            self.cmd[nz] = h\n"
        "        return self.cmd[nz]\n")
    rep("            ti = time.monotonic(); it += 1\n",
        "            ti = time.monotonic(); it += 1\n"
        "            sampler.prog = it / ITER_BUDGET[setting]\n")
    rep("gate_entropy=1.0,", "gate_entropy=-1.0,")
    src = (
        "import os as _os, sys as _s\n"
        "_s.path.insert(0, '/t/work'); _s.path.insert(0, '/t/v5_prep')\n"
        "import bz_league as _L, bastion as _B\n"
        "_B_SHARE = float(_os.environ.get('BASTION_SHARE', '0.20'))\n"
        "_B_START = float(_os.environ.get('BASTION_START', '0.20'))\n"
        "_Z_AT = float(_os.environ.get('ZERO_AT', '0.75'))\n"
    ) + src
elif VARIANT == "v5_timeout":
    # MAT-Dec v5 Direction 1: commander + bastion schedule with hard training max_cycles=200
    # and heavy terminal timeout penalty -2.0 * (blue_alive / n_blue) per alive red agent on Hard
    # when time runs out with enemies still alive (eval still runs at 500 steps).
    rep("        self.mixed = False\n",
        "        self.mixed = False\n"
        "        self.prog = 0.0; self.cmd = {}; self.bast = {}; self.seed = seed\n")
    rep("        return self.pool[self.rng.integers(len(self.pool))] if self.mixed else self.pool[0]\n",
        "        p = self.prog\n"
        "        if p < 0.06:\n"
        "            if self.rng.random() < 0.40: return self.pool[0]\n"
        "            nz = 0.5\n"
        "            use_bast = False\n"
        "        else:\n"
        "            r_share = 0.15 if p < _B_START else 0.10\n"
        "            b_share = 0.0 if p < _B_START else _B_SHARE\n"
        "            u = self.rng.random()\n"
        "            if u < r_share: return self.pool[0]\n"
        "            use_bast = (u < r_share + b_share)\n"
        "            if p < 0.45: nz = 0.35 + (0.10 - 0.35) * (p - 0.06) / 0.39\n"
        "            elif p < _Z_AT: nz = 0.10 * (1.0 - (p - 0.45) / max(1e-6, _Z_AT - 0.45))\n"
        "            else: nz = 0.0\n"
        "        nz = round(nz, 2)\n"
        "        if use_bast:\n"
        "            if nz not in self.bast:\n"
        "                h = _B.BastionPolicy(seed=self.seed + 500 + len(self.bast), noise=nz)\n"
        "                self.bast[nz] = h\n"
        "            return self.bast[nz]\n"
        "        if nz not in self.cmd:\n"
        "            h = _L.HeuristicPolicy('commander', seed=self.seed + 300 + len(self.cmd), noise=nz); h.name = f'commander@{nz}'\n"
        "            self.cmd[nz] = h\n"
        "        return self.cmd[nz]\n")
    rep("            ti = time.monotonic(); it += 1\n",
        "            ti = time.monotonic(); it += 1\n"
        "            sampler.prog = it / ITER_BUDGET[setting]\n")
    rep("    venv = ParallelEnvs(setting, cfg['n_envs'], seed, cfg['reward_args'], cfg['max_cycles'])\n",
        "    venv = ParallelEnvs(setting, cfg['n_envs'], seed, cfg['reward_args'], _TO_CYCLES if setting == 'hard' else cfg['max_cycles'])\n")
    rep("            stats = env.get_stats() if finished else None\n",
        "            stats = env.get_stats() if finished else None\n"
        "            to_pen = float(stats['blue_alive'] / float(stats['n_blue'])) if (setting == 'hard' and finished and stats['red_alive'] > 0 and stats['blue_alive'] > 0) else 0.0\n")
    rep("            conn.send(out)\n",
        "            out['to_pen'] = np.float32(to_pen)\n"
        "            conn.send(out)\n")
    rep("    r = r - cfg['time_coef'] * alive\n",
        "    r = r - cfg['time_coef'] * alive\n"
        "    r = r - _TO_COEF * out['to_pen'][:, None] * alive\n")
    rep("gate_entropy=1.0,", "gate_entropy=-1.0,")
    src = (
        "import os as _os, sys as _s\n"
        "_s.path.insert(0, '/t/work'); _s.path.insert(0, '/t/v5_prep')\n"
        "import bz_league as _L, bastion as _B\n"
        "_B_SHARE = float(_os.environ.get('BASTION_SHARE', '0.20'))\n"
        "_B_START = float(_os.environ.get('BASTION_START', '0.20'))\n"
        "_Z_AT = float(_os.environ.get('ZERO_AT', '0.75'))\n"
        "_TO_CYCLES = int(_os.environ.get('TO_CYCLES', '200'))\n"
        "_TO_COEF = float(_os.environ.get('TO_COEF', '2.0'))\n"
    ) + src
elif VARIANT == "v5_mixed_cresc":
    # MAT-Dec v5 Direction 2: Kaggle-proven mixed_early base (fast aggressive combat, never stalls)
    # + light late crescent injection on Hard (20% share for p >= 0.60: noise 0.2 -> 0.0 at p = 0.75)
    # with stage-wise best-checkpoint reset so exported actor reflects post-crescent training.
    rep("gate_entropy=1.0, gate_min_iters=20", "gate_entropy=99.0, gate_min_iters=1")
    rep("        self.mixed = False\n",
        "        self.mixed = False\n"
        "        self.prog = 0.0; self.is_hard = False; self.cresc = {}; self.seed = seed\n")
    rep("        return self.pool[self.rng.integers(len(self.pool))] if self.mixed else self.pool[0]\n",
        "        if self.mixed and self.is_hard and self.prog >= _C_START and self.rng.random() < _C_SHARE:\n"
        "            nz = _C_NOISE1 if self.prog < _C_ZERO_AT else 0.0\n"
        "            if nz not in self.cresc:\n"
        "                h = _L.HeuristicPolicy('crescent', seed=self.seed + 400 + len(self.cresc), noise=nz)\n"
        "                h.name = f'crescent@{nz}'\n"
        "                self.cresc[nz] = h\n"
        "            return self.cresc[nz]\n"
        "        return self.pool[self.rng.integers(len(self.pool))] if self.mixed else self.pool[0]\n")
    rep("    sampler = OpponentSampler(seed)\n",
        "    sampler = OpponentSampler(seed)\n"
        "    sampler.is_hard = (setting == 'hard')\n")
    rep("    n_eps_seen = 0\n",
        "    n_eps_seen = 0\n"
        "    _c_stage = 0\n")
    rep("            ti = time.monotonic(); it += 1\n",
        "            ti = time.monotonic(); it += 1\n"
        "            sampler.prog = it / ITER_BUDGET[setting]\n")
    rep("            snap_score = float('nan')\n",
        "            _new_stage = (2 if sampler.prog >= _C_ZERO_AT else (1 if sampler.prog >= _C_START else 0)) if setting == 'hard' else 0\n"
        "            if _new_stage > _c_stage:\n"
        "                _c_stage = _new_stage\n"
        "                best = dict(score=-1.0, state=None, it=None); n_eps_seen = len(col.episodes)\n"
        "                print(f'[MAT-Dec {setting}] it={it} p={sampler.prog:.2f}: crescent stage {_c_stage} -> reset best', flush=True)\n"
        "            snap_score = float('nan')\n")
    rep("                if len(window) >= cfg['snap_min_eps']:\n",
        "                if len(window) >= cfg['snap_min_eps'] and (_c_stage == 0 or sum(e['opp'].startswith('crescent') for e in window) >= 3):\n")
    src = (
        "import os as _os, sys as _s\n"
        "_s.path.insert(0, '/t/work')\n"
        "import bz_league as _L\n"
        "_C_START = float(_os.environ.get('CRESC_START', '0.60'))\n"
        "_C_ZERO_AT = float(_os.environ.get('CRESC_ZERO_AT', '0.75'))\n"
        "_C_SHARE = float(_os.environ.get('CRESC_SHARE', '0.20'))\n"
        "_C_NOISE1 = float(_os.environ.get('CRESC_NOISE1', '0.2'))\n"
    ) + src
elif VARIANT != "final":
    raise SystemExit("unknown VARIANT " + VARIANT)
for mod in MODS:
    if mod == "ap":
        # anti-passivity reward from the friend's MAPPO v16 report (hard-map coefficients):
        #  search: -0.002 per step for a healthy agent (own HP >= 0.79) that sees no enemy
        #  survival delta: +0.025 * dM / 9, M = red alive - blue alive (every alive agent, team-level signal)
        #  terminal margin: +0.5 * M_T / 81 at the end of the game (also at the 500-step limit)
        rep("            nxt, rew, terms, truncs, _ = env.step(actions)\n",
            "            nxt, rew, terms, truncs, _ = env.step(actions)\n"
            "            nalive = np.array(env.alive_counts(), np.float32)   # (red, blue) after the step, before reset\n")
        rep("            out.update(reward=reward, done=done, phi_next=phi_next, finished=finished, stats=stats)\n",
            "            out.update(reward=reward, done=done, phi_next=phi_next, finished=finished, stats=stats, nalive=nalive)\n")
        rep("    r = r - cfg['time_coef'] * alive\n",
            "    r = r - cfg['time_coef'] * alive\n"
            "    idle = (prev['x'][..., 6, 6, MY_HP] >= 0.79) & (phi == 0)\n"
            "    r = r - 0.002 * idle * alive\n"
            "    m0 = prev['m'].sum(1) - prev['mb'].sum(1)\n"
            "    m1 = out['nalive'][:, 0] - out['nalive'][:, 1]\n"
            "    r = r + (0.025 * (m1 - m0) / 9.0)[:, None] * alive\n"
            "    r = r + (0.5 * out['finished'].astype(np.float32) * m1 / 81.0)[:, None] * alive\n")
    elif mod == "feat":
        # actor input features of the friend's CompactMAPPOActor (actor only; the critic trunk is unchanged):
        #  killable = enemy with HP <= 0.21 (dies to one hit of 0.2), wounded = teammate with HP < 0.79,
        #  own status broadcast to 13x13: own HP, standing on red zone, standing on green zone  -> 7 + 5 = 12 channels
        rep("    def __init__(self, c, hidden):\n        super().__init__()\n        self.c1 = nn.Conv2d(7, c, 3, padding=1)\n",
            "    def __init__(self, c, hidden, feat=False):\n        super().__init__()\n        self.feat = feat\n"
            "        self.c1 = nn.Conv2d(12 if feat else 7, c, 3, padding=1)\n")
        rep("        x = obs.permute(0, 3, 1, 2).contiguous()\n        h = F.relu(self.c2(F.relu(self.c1(x))))\n",
            "        x = obs.permute(0, 3, 1, 2).contiguous()\n"
            "        if self.feat:\n"
            "            kill = ((obs[..., ENEMY] > 0) & (obs[..., ENEMY_HP] <= 0.21)).float()\n"
            "            wound = ((obs[..., MY_TEAM] > 0) & (obs[..., MY_HP] < 0.79)).float()\n"
            "            own = obs[:, 6, 6, :][:, [MY_HP, RED_ZONE, GREEN_ZONE]]\n"
            "            own = own[:, :, None, None].expand(-1, -1, 13, 13)\n"
            "            x = torch.cat([x, kill[:, None], wound[:, None], own], 1)\n"
            "        h = F.relu(self.c2(F.relu(self.c1(x))))\n")
        rep("        self.trunk = Trunk(c, hidden)\n", "        self.trunk = Trunk(c, hidden, feat=True)\n")
    elif mod.startswith("eng"):
        # step 4 'engage': penalise a STANDOFF, i.e. the team sees the enemy but nobody (either side) has
        # attacked for >= 8 steps. Diagnostic (v16_lessons/step4_engage): cmd_sched vs hedgehog has contact
        # 94-100% of steps, standoff 20-53%, nearest enemy ~3.2 cells away; v2 has standoff 0.
        # The old 'ap' search penalty fired on rear agents that see nothing, never on the front that holds.
        # eng = 0.01 per alive agent per standoff step (eng0.03 -> 0.03).
        c_eng = float(mod[3:] or 0.01)
        rep("    first = True\n", "    first = True\n    since = 0\n")
        rep("            nxt, rew, terms, truncs, _ = env.step(actions)\n",
            "            nxt, rew, terms, truncs, _ = env.step(actions)\n"
            "            att = any(int(a) >= 13 for n, a in zip(R, ar) if n in live) or \\\n"
            "                  any(int(a) >= 13 for n, a in zip(B, ab) if n in live)\n"
            "            since = 0 if att else since + 1\n"
            "            since_out = float(since)\n")
        rep("            if finished:                              # hết ván: tự reset, trả về obs đầu của ván mới\n",
            "            if finished:                              # hết ván: tự reset, trả về obs đầu của ván mới\n"
            "                since = 0\n")
        rep("            out.update(reward=reward, done=done, phi_next=phi_next, finished=finished, stats=stats)\n",
            "            out.update(reward=reward, done=done, phi_next=phi_next, finished=finished, stats=stats, since=since_out)\n")
        rep("    r = r - cfg['time_coef'] * alive\n",
            "    r = r - cfg['time_coef'] * alive\n"
            "    contact = ((prev['x'][..., ENEMY].sum((2, 3)) > 0) & (alive > 0)).any(1)\n"
            f"    r = r - {c_eng} * (contact & (out['since'] >= 8)).astype(np.float32)[:, None] * alive\n")
    elif mod.startswith("still") or mod.startswith("adv"):
        # step 5 (user's design): once the ENEMY has stood still for 6 steps, our agents that keep standing
        # still get a heavy individual penalty. Measured (step4_engage/check_still*.py): by ACTION nobody ever
        # 'stays' (our STAY 3-4%, hedgehog <80% STAY), so stillness is measured by POSITION over a 6-step window:
        #   enemy still : >= 80% of enemy agents alive over the window moved <= 1 cell (Chebyshev, net)
        #   still (A)   : our agent moved <= 1 cell net in the window AND did not attack in it
        #   adv   (B)   : our agent is not closer to its nearest enemy than 6 steps ago AND did not attack
        #                 (also catches circling around without closing in)
        # penalty c per agent per step (default 0.1 = 10x the time penalty), applied after team_mix (individual).
        # Positions come from the engine (privileged), used only for the training reward, never by the actor.
        import re as _re
        _m = _re.fullmatch(r"(still|adv2|adv)([\d.]*)", mod)
        c_still, kind = float(_m.group(2) or 0.1), _m.group(1)
        rep("    first = True\n",
            "    first = True\n"
            "    from collections import deque as _dq\n"
            "    _hist = _dq(maxlen=7)\n"
            "    _ri = np.array([int(n.split('_')[1]) for n in R]); _bi = np.array([int(n.split('_')[1]) for n in B])\n"
            "    nslot_r = len(R)\n"
            "    def _pos(h, nslot):\n"
            "        p = np.full((nslot, 2), np.nan); g = env.env\n"
            "        ids = np.asarray(g.get_agent_id(env.handles[h])) - (0 if h == 0 else nslot_r)\n"
            "        if len(ids): p[ids] = g.get_pos(env.handles[h])\n"
            "        return p\n")
        rep("            nxt, rew, terms, truncs, _ = env.step(actions)\n",
            "            nxt, rew, terms, truncs, _ = env.step(actions)\n"
            "            still_pen = np.zeros(len(R), np.float32)\n"
            "            if env.agents:\n"
            "                _hist.append((_pos(0, nslot_r)[_ri], _pos(1, len(B))[_bi], np.asarray(ar) >= 13))\n"
            "            if len(_hist) == 7:\n"
            "                (rp0, bp0, _), (rp1, bp1, _) = _hist[0], _hist[-1]\n"
            "                bv = ~np.isnan(bp0[:, 0]) & ~np.isnan(bp1[:, 0])\n"
            "                efrac = (np.abs(bp1 - bp0).max(1)[bv] <= 1).mean() if bv.any() else 0.0\n"
            "                rv = ~np.isnan(rp0[:, 0]) & ~np.isnan(rp1[:, 0])\n"
            "                att = np.any([h[2] for h in list(_hist)[1:]], 0)\n"
            "                if efrac >= 0.8 and rv.any():\n"
            + ("                    cond = np.abs(np.nan_to_num(rp1 - rp0, nan=99.0)).max(1) <= 1\n" if kind == "still" else
               "                    b0, b1 = bp0[~np.isnan(bp0[:, 0])], bp1[~np.isnan(bp1[:, 0])]\n"
               "                    d0 = np.abs(np.nan_to_num(rp0, nan=-999.0)[:, None] - b0[None]).max(2).min(1)\n"
               "                    d1 = np.abs(np.nan_to_num(rp1, nan=-999.0)[:, None] - b1[None]).max(2).min(1)\n"
               "                    cond = d1 >= d0\n"
               # adv2: an agent already within 2 cells that has not attacked for 6 steps also counts
               + ("                    cond = cond | (d1 <= 2)\n" if kind == "adv2" else ""))
            + "                    still_pen = (cond & rv & ~att).astype(np.float32)\n")
        rep("            if finished:                              # hết ván: tự reset, trả về obs đầu của ván mới\n",
            "            if finished:                              # hết ván: tự reset, trả về obs đầu của ván mới\n"
            "                _hist.clear()\n")
        rep("            out.update(reward=reward, done=done, phi_next=phi_next, finished=finished, stats=stats)\n",
            "            out.update(reward=reward, done=done, phi_next=phi_next, finished=finished, stats=stats, still_pen=still_pen)\n")
        rep("    r = r - cfg['time_coef'] * alive\n",
            "    r = r - cfg['time_coef'] * alive\n"
            f"    r = r - {c_still} * out['still_pen'] * alive\n"
            "    if __import__('os').environ.get('DEBUG_STILL') and out['still_pen'].sum() > 0:\n"
            "        print('STILL_PEN agents', int((out['still_pen'] * alive).sum()), 'of', int(alive.sum()), flush=True)\n")
    elif mod.startswith("etax"):
        # Per-step real-time enemy-alive tax: -c_e * (blue_alive / N_blue) per alive red agent.
        # prev['mb'] is already (K, 81) binary mask of alive blue agents -> zero extra env IPC/CPU.
        # Used only in training reward_fn; exported actor stays strictly local (13x13x7).
        c_etax = float(mod[4:] or 0.02)
        rep("    r = r - cfg['time_coef'] * alive\n",
            "    r = r - cfg['time_coef'] * alive\n"
            f"    r = r - {c_etax} * (prev['mb'].sum(1, keepdims=True) / max(1.0, float(prev['mb'].shape[1]))) * alive\n")
    elif mod == "snaps":   # no change: only a new run name (snapshots are always saved, see below)
        pass
    else:
        raise SystemExit("unknown modifier " + mod)
# always (does not change training): save the hard actor every 30 iterations -> snaps/hard_<it>.pt, so that
# checkpoint selection rules can be compared offline (the in-training score saturates at win=1).
if "            # ---------------- 5. log\n" in src:
    rep("            # ---------------- 5. log\n",
        "            if setting == 'hard' and it % 30 == 0:\n"
        "                os.makedirs('snaps', exist_ok=True)\n"
        "                with torch.no_grad():\n"
        "                    torch.jit.save(torch.jit.trace(copy.deepcopy(actor).cpu().eval(), torch.zeros(2, 13, 13, 7)), f'snaps/hard_{it}.pt')\n"
        "            # ---------------- 5. log\n")
print("VARIANT", VARIANT, "MODS", MODS, "SEED_OFF", SEED_OFF, flush=True)
ITER_BUDGET = {"easy": int(os.environ.get("ITERS_EASY", 315)), "hard": int(os.environ.get("ITERS_HARD", 840))}
if os.environ.get("SKIP_EASY"):
    ITER_BUDGET["easy"] = 1
print("ITER_BUDGET", ITER_BUDGET, flush=True)
t0 = time.time()
exec(compile(src, src_path, "exec"), {"__name__": "__main__", "ITER_BUDGET": ITER_BUDGET})
print(f"SIM DONE wall {time.time() - t0:.0f}s", flush=True)
