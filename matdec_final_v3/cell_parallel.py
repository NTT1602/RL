# === K MÔI TRƯỜNG SONG SONG (Bước 2) ===
# Mỗi env sống trong một process riêng. Mỗi bước: gửi action cho CẢ K process, rồi mới chờ kết quả
# -> K env chạy cùng lúc trên nhiều nhân CPU. (Chỉ để K env trong một list rồi lặp thì vẫn là tuần tự.)
import multiprocessing as mp

OBSTACLE, MY_TEAM, MY_HP, ENEMY, ENEMY_HP, RED_ZONE, GREEN_ZONE = range(7)


def _env_worker(conn, setting, seed, reward_args, max_cycles):
    """Chạy trong process con: giữ 1 env, chờ lệnh ('reset' | 'step' | 'close') qua pipe."""
    env = bz.parallel_env(setting, max_cycles=max_cycles, seed=seed, **reward_args)
    R, B = team_names(env, 'red'), team_names(env, 'blue')

    def pack(obs):                                   # dict quan sát -> mảng cố định 81 slot + mask sống
        live = set(env.agents)
        xr, mr = stack_obs(obs, R, live)
        xb, mb = stack_obs(obs, B, live)
        return dict(x=xr, m=mr, xb=xb, mb=mb)

    first = True
    while True:
        cmd, data = conn.recv()
        if cmd == 'reset':
            obs, _ = env.reset(seed=seed if first else None)   # lần đầu dùng seed, sau đó nối dòng random
            first = False
            conn.send(pack(obs))
        elif cmd == 'step':
            ar, ab = data
            live = set(env.agents)
            actions = {n: int(a) for n, a in zip(R, ar) if n in live}
            actions.update({n: int(a) for n, a in zip(B, ab) if n in live})
            nxt, rew, terms, truncs, _ = env.step(actions)
            reward = np.array([rew.get(n, 0.) for n in R], np.float32)
            done = np.array([float(terms.get(n, False) or truncs.get(n, False)) for n in R], np.float32)
            # số địch nhìn thấy ở quan sát kế tiếp (0 nếu đã chết) -> potential của shaping
            phi_next = np.array([nxt[n][..., ENEMY].sum() if n in nxt and not terms.get(n, False) else 0.
                                 for n in R], np.float32)
            finished = not env.agents
            stats = env.get_stats() if finished else None
            if finished:                              # hết ván: tự reset, trả về obs đầu của ván mới
                nxt, _ = env.reset()
            out = pack(nxt)
            out.update(reward=reward, done=done, phi_next=phi_next, finished=finished, stats=stats)
            conn.send(out)
        else:
            env.close()
            conn.close()
            return


class ParallelEnvs:
    """K env, mỗi env một process. Mọi mảng trả về có thêm chiều K ở đầu: x (K,81,13,13,7), m (K,81)..."""

    def __init__(self, setting, n_envs, seed, reward_args, max_cycles=500):
        ctx = mp.get_context('fork')                  # Kaggle/Linux: fork chạy được hàm định nghĩa trong notebook
        self.K, self.conns, self.procs = n_envs, [], []
        for k in range(n_envs):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_env_worker, daemon=True,
                            args=(child, setting, seed + 1000 * k, reward_args, max_cycles))
            p.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(p)

    def _gather(self):
        outs = [c.recv() for c in self.conns]         # chờ đủ K kết quả
        res = {key: np.stack([o[key] for o in outs]) for key in outs[0] if key != 'stats'}
        res['stats'] = [o.get('stats') for o in outs]
        return res

    def reset(self):
        for c in self.conns:
            c.send(('reset', None))
        return self._gather()

    def step(self, red_actions, blue_actions):        # (K, 81) mỗi bên
        for k, c in enumerate(self.conns):            # 1) gửi cho cả K...
            c.send(('step', (red_actions[k], blue_actions[k])))
        return self._gather()                          # 2) ...rồi mới nhận

    def close(self):
        for c in self.conns:
            try:
                c.send(('close', None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


class Collector:
    """K env + đối thủ riêng của từng env. step() đi một bước ở cả K env, ghi lại ván nào vừa xong."""

    def __init__(self, venv, sampler):
        self.venv, self.sampler = venv, sampler
        self.out = venv.reset()
        self.opp = [sampler() for _ in range(venv.K)]
        self.episodes, self.env_steps = [], 0
        self.t_opp = self.t_env = 0.0             # thời gian cộng dồn (v3: đo xem chậm ở đâu)

    def step(self, red_actions):
        prev = self.out
        t0 = time.monotonic()
        # v3: các env gặp CÙNG một đối thủ được gom lại, gọi act() một lần cho cả nhóm (heuristic đã vector hoá)
        K, N = prev['xb'].shape[:2]
        blue = np.zeros((K, N), dtype=np.int64)
        groups = {}
        for k, o in enumerate(self.opp):
            groups.setdefault(id(o), (o, []))[1].append(k)
        for o, ks in groups.values():
            blue[ks] = np.asarray(o.act(prev['xb'][ks].reshape(-1, 13, 13, 7))).reshape(len(ks), N)
        t1 = time.monotonic()
        out = self.venv.step(red_actions, blue)
        self.t_opp += t1 - t0
        self.t_env += time.monotonic() - t1
        for k in np.flatnonzero(out['finished']):     # ván ở env k xong: lưu kết quả, đổi đối thủ
            ep = dict(out['stats'][k]); ep['opp'] = getattr(self.opp[k], 'name', 'random')
            self.episodes.append(ep)              # nhớ đối thủ của ván (để chấm checkpoint)
            self.opp[k] = self.sampler()
        self.env_steps += self.venv.K
        self.out = out
        return prev, out


def reward_fn(prev, out, cfg):
    """Reward của kit + shaping 'tiến lại gần địch' (Bước 2) + 2 trick của combo1 (Bước 6)."""
    alive = prev['m']                                                   # (K,N) quân sống TRƯỚC bước
    phi = prev['x'][..., ENEMY].sum((2, 3))                             # số địch nhìn thấy trước bước
    r = out['reward'] + cfg['approach_coef'] * (cfg['gamma'] * out['phi_next'] - phi)
    r = r * alive
    # combo1 #1 - team_mix: nửa reward cá nhân, nửa trung bình đội (cùng env) -> quân học vì đội
    team = r.sum(1, keepdims=True) / np.maximum(alive.sum(1, keepdims=True), 1.0)
    r = (1 - cfg['team_mix']) * r + cfg['team_mix'] * team * alive
    # combo1 #2 - time_coef: phạt nhẹ mỗi bước còn sống -> không câu giờ, đánh nhanh cho xong
    r = r - cfg['time_coef'] * alive
    return r.astype(np.float32)


def done_flags(prev, out):
    """1 nếu quân chết/hết giờ ở bước này. Env nào vừa hết ván thì mọi quân còn sống đều done,
    để GAE không chảy từ ván cũ sang ván mới (env đã tự reset)."""
    alive, d, f = prev['m'], out['done'].copy(), out['finished']
    d[f] = np.maximum(d[f], alive[f])
    return (d * alive).astype(np.float32)
