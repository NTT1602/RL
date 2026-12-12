MATDEC_CFG = dict(
    # môi trường / rollout (Bước 2)
    n_envs=8, rollout_len=64, max_cycles=500,
    reward_args=dict(step_reward=0., dead_penalty=-1., attack_penalty=-0.02),
    approach_coef=0.05, gamma=0.98, lam=0.95,
    # mạng (Bước 3-4): actor NHỎ (actor lớn chậm hơn -> ít vòng hơn trong 60 phút -> tệ hơn)
    channels=32, hidden=128, critic_channels=16, d_model=64, n_heads=4, n_layers=2,
    # PPO (Bước 5): giữ mặc định MAPPO - mọi thử nghiệm lệch khỏi đây đều hại
    epochs=4, minibatch_envsteps=32, clip=0.2, value_clip=0.2,
    lr_actor=3e-4, lr_critic=5e-4, entropy_coef=0.01, max_grad_norm=1.0,
    agent_frac=0.25,          # actor chỉ học trên 25% quân mỗi minibatch: 81 quân chung policy -> mẫu rất giống nhau
    # combo1 (Bước 6)
    team_mix=0.5, time_coef=0.005, critic_every=4,
    # bản 60 phút (Bước 8)
    gate_entropy=1.0, gate_min_iters=20,   # entropy (trung bình trượt) < 1 => đã qua bước nhảy pha -> thêm heuristic
    snap_every=5, snap_min_eps=8,          # sau khi mở: mỗi 5 vòng chấm policy trên các ván gặp heuristic, giữ bản tốt nhất
    # v3 - tăng tốc: thu thập vòng sau (CPU, các process env) CHẠY SONG SONG với cập nhật vòng này (GPU).
    # Dữ liệu được sinh bởi policy cũ hơn 1 vòng; PPO đã lưu log-prob của policy sinh dữ liệu nên ratio + clip
    # vẫn đúng (giống APPO). False = chạy tuần tự như v2.
    async_collect=ASYNC_COLLECT,
    print_every=5,
)


@torch.no_grad()
def compute_gae(rew, done, alive, values, v_boot, gamma, lam):
    """Tất cả (T,K,N); v_boot (K,N) = V của quan sát sau bước cuối. Trả về (advantage, return)."""
    T = rew.shape[0]
    adv, last = torch.zeros_like(rew), torch.zeros_like(v_boot)
    for t in reversed(range(T)):
        v_next = v_boot if t == T - 1 else values[t + 1]
        nonterm = 1.0 - done[t]
        delta = rew[t] + gamma * nonterm * v_next - values[t]
        last = (delta + gamma * lam * nonterm * last) * alive[t]
        adv[t] = last
    return adv, adv + values


def collect_rollout(col, behavior, T, cfg, stop=None):
    """T bước ở cả K env bằng policy `behavior`. Trả về tensor CPU + thời gian từng phần.
    Chạy được trong thread phụ (v3): chỉ đụng tới col / behavior, không đụng actor đang được cập nhật."""
    tc = time.monotonic()
    K, N = col.out['x'].shape[:2]
    col.t_opp = col.t_env = 0.0
    t_act = 0.0
    obs_b = torch.zeros(T, K, N, 13, 13, 7, dtype=torch.float16)   # float16: đỡ RAM, obs chỉ là 0/1/HP
    act_b = torch.zeros(T, K, N, dtype=torch.long)
    lp_b, rew_b, done_b, alive_b = (torch.zeros(T, K, N) for _ in range(4))
    for t in range(T):
        if stop is not None and stop.is_set():
            return None
        xt = torch.as_tensor(col.out['x']).view(K * N, 13, 13, 7)
        ta = time.monotonic()
        with torch.no_grad():
            dist = torch.distributions.Categorical(logits=behavior(xt.to(DEVICE)))
            a = dist.sample()
            a_cpu, lp_cpu = a.view(K, N).cpu(), dist.log_prob(a).view(K, N).cpu()
        t_act += time.monotonic() - ta
        prev, new = col.step(a_cpu.numpy())
        obs_b[t] = xt.view(K, N, 13, 13, 7).half()
        act_b[t], lp_b[t] = a_cpu, lp_cpu
        rew_b[t] = torch.as_tensor(reward_fn(prev, new, cfg))
        done_b[t] = torch.as_tensor(done_flags(prev, new))
        alive_b[t] = torch.as_tensor(prev['m'])
    # quan sát sau bước cuối (để bootstrap V) - chụp lại ngay vì vòng sau sẽ đi tiếp từ đây
    last_x, last_m = col.out['x'].copy(), col.out['m'].copy()
    return dict(obs=obs_b, act=act_b, lp=lp_b, rew=rew_b, done=done_b, alive=alive_b, last_x=last_x, last_m=last_m,
                t_collect=time.monotonic() - tc, t_act=t_act, t_opp=col.t_opp, t_env=col.t_env)


def train_one_setting(setting, seed, budget_seconds, cfg=MATDEC_CFG, max_iters=None):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    seed_everything(seed)
    t0 = time.monotonic()
    elapsed = lambda: time.monotonic() - t0
    venv = ParallelEnvs(setting, cfg['n_envs'], seed, cfg['reward_args'], cfg['max_cycles'])
    sampler = OpponentSampler(seed)
    col = Collector(venv, sampler)
    K, T = cfg['n_envs'], cfg['rollout_len']
    N = col.out['x'].shape[1]; assert N == 81
    model = MATDec(cfg).to(DEVICE)
    actor, critic = model.actor, model.critic
    behavior = copy.deepcopy(actor).eval()          # bản sao actor mà bộ thu thập dùng (đồng bộ mỗi vòng)
    opt_a = torch.optim.Adam(actor.parameters(), lr=cfg['lr_actor'], eps=1e-5)
    opt_c = torch.optim.Adam(critic.parameters(), lr=cfg['lr_critic'], eps=1e-5)
    history, iter_time, it = [], None, 0
    ent_ema, gate_it = None, None
    best = dict(score=-1.0, state=None, it=None)      # checkpoint tốt nhất (chỉ chấm trên đối thủ heuristic)
    n_eps_seen = 0
    use_async = bool(cfg.get('async_collect', False))
    pool = ThreadPoolExecutor(max_workers=1) if use_async else None
    stop = threading.Event()

    def launch():                                    # copy trọng số mới nhất rồi bắt đầu thu thập vòng kế
        behavior.load_state_dict(actor.state_dict())
        return pool.submit(collect_rollout, col, behavior, T, cfg, stop)

    pending = launch() if use_async else None
    try:
        # dừng khi vòng tiếp theo (ước lượng) sẽ vượt ngân sách
        while elapsed() + (iter_time or 0.0) * 1.2 < budget_seconds:
            if max_iters is not None and it >= max_iters:
                break
            ti = time.monotonic(); it += 1
            # ---------------- 1. rollout: T bước, mỗi bước cả K env đi song song
            if use_async:
                batch = pending.result()             # chờ vòng thu thập đang chạy (thường đã xong)
                pending = launch()                   # ...và cho vòng sau chạy NGAY, song song với cập nhật bên dưới
            else:
                behavior.load_state_dict(actor.state_dict())
                batch = collect_rollout(col, behavior, T, cfg)
            t_wait = time.monotonic() - ti            # thời gian vòng lặp chính phải đứng chờ dữ liệu
            tu = time.monotonic()

            # ---------------- 2. đưa cả rollout lên GPU MỘT lần; critic chấm giá trị mọi bước -> GAE
            obs_g = batch['obs'].to(DEVICE)                                   # float16, ~100 MB
            act_g, lp_g = batch['act'].to(DEVICE), batch['lp'].to(DEVICE)
            rew_g, done_g, alive_g = batch['rew'].to(DEVICE), batch['done'].to(DEVICE), batch['alive'].to(DEVICE)
            flat_obs, flat_alive = obs_g.view(T * K, N, 13, 13, 7), alive_g.view(T * K, N)
            with torch.no_grad():
                values = torch.cat([critic(flat_obs[i:i + 64].float(), flat_alive[i:i + 64])
                                    for i in range(0, T * K, 64)]).view(T, K, N)
                m_last = torch.as_tensor(batch['last_m']).to(DEVICE)
                v_boot = critic(torch.as_tensor(batch['last_x']).to(DEVICE), m_last) * m_last
            adv, ret = compute_gae(rew_g, done_g, alive_g, values, v_boot, cfg['gamma'], cfg['lam'])
            live = alive_g > 0
            adv = (adv - adv[live].mean()) / (adv[live].std() + 1e-8)

            # ---------------- 3. PPO. Minibatch = các env-step NGUYÊN VẸN (critic cần thấy cả đội)
            Ns = max(1, int(round(N * cfg['agent_frac'])))
            f_act, f_lp, f_adv = act_g.view(T * K, N), lp_g.view(T * K, N), adv.view(T * K, N)
            f_ret, f_val = ret.view(T * K, N), values.view(T * K, N)
            logs, lv_logs, n_mb = [], [], 0
            for _ in range(cfg['epochs']):
                perm = torch.randperm(T * K, device=DEVICE)
                for i in range(0, T * K, cfg['minibatch_envsteps']):
                    rows = perm[i:i + cfg['minibatch_envsteps']]
                    o, al = flat_obs[rows].float(), flat_alive[rows]
                    # combo1 #3 - critic_every: critic chỉ học 1/4 minibatch -> vòng nhanh hơn, thêm vòng PPO
                    if n_mb % cfg['critic_every'] == 0:
                        v = critic(o, al)
                        v_old, r_ = f_val[rows], f_ret[rows]
                        v_clip = v_old + (v - v_old).clamp(-cfg['value_clip'], cfg['value_clip'])
                        lv = torch.max((v - r_) ** 2, (v_clip - r_) ** 2)       # value clipping: GIỮ
                        loss_v = (lv * al).sum() / al.sum().clamp(min=1.0)
                        opt_c.zero_grad(); loss_v.backward()
                        nn.utils.clip_grad_norm_(critic.parameters(), cfg['max_grad_norm'])
                        opt_c.step()
                        lv_logs.append(loss_v.detach())
                    n_mb += 1
                    # actor: lấy ngẫu nhiên 25% slot quân, giữ những quân còn sống
                    sub = torch.randperm(N, device=DEVICE)[:Ns]
                    sel = al[:, sub] > 0
                    if not bool(sel.any()):
                        continue
                    ob = o[:, sub][sel]
                    act = f_act[rows][:, sub][sel]
                    lp_old = f_lp[rows][:, sub][sel]
                    A = f_adv[rows][:, sub][sel]
                    logits = actor(ob)
                    logp = F.log_softmax(logits, -1).gather(1, act[:, None]).squeeze(1)
                    ratio = torch.exp(logp - lp_old)
                    pg = -torch.min(ratio * A, ratio.clamp(1 - cfg['clip'], 1 + cfg['clip']) * A).mean()
                    ent = torch.distributions.Categorical(logits=logits).entropy().mean()
                    opt_a.zero_grad(); (pg - cfg['entropy_coef'] * ent).backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), cfg['max_grad_norm'])
                    opt_a.step()
                    with torch.no_grad():
                        kl = (lp_old - logp).mean()
                    logs.append(torch.stack([pg.detach(), ent.detach(), kl]))   # đọc về CPU 1 lần cuối vòng
            logs = torch.stack(logs).cpu().numpy().tolist() if logs else []
            lv_logs = torch.stack(lv_logs).cpu().numpy().tolist() if lv_logs else []
            t_update = time.monotonic() - tu

            # ---------------- 4. bước nhảy pha -> mở đối thủ heuristic; chấm và giữ checkpoint tốt nhất
            if logs:
                ent_ema = float(np.mean([l[1] for l in logs])) if ent_ema is None else 0.8 * ent_ema + 0.2 * float(np.mean([l[1] for l in logs]))
            if gate_it is None and it >= cfg['gate_min_iters'] and ent_ema is not None and ent_ema < cfg['gate_entropy']:
                sampler.mixed, gate_it, n_eps_seen = True, it, len(col.episodes)
                print(f"[MAT-Dec {setting}] it={it} {elapsed()/60:.1f}min: entropy {ent_ema:.2f} < {cfg['gate_entropy']} "
                      f"-> thêm đối thủ {[p.name for p in sampler.pool[1:]]}", flush=True)
            snap_score = float('nan')
            if gate_it is not None and (it - gate_it) % cfg['snap_every'] == 0 and it > gate_it:
                window = [e for e in col.episodes[n_eps_seen:] if e['opp'] != 'random']
                if len(window) >= cfg['snap_min_eps']:
                    n_eps_seen = len(col.episodes)
                    win = np.mean([e['winner'] == 'red' for e in window])
                    dead = np.mean([e['red_deaths'] / e['n_red'] for e in window])
                    snap_score = float(win + 0.1 * (1 - dead))        # thắng là chính, ít chết là phụ
                    if snap_score >= best['score']:
                        best = dict(score=snap_score, state=copy.deepcopy(actor.state_dict()), it=it)

            # ---------------- 5. log
            dt = time.monotonic() - ti
            iter_time = dt if iter_time is None else 0.8 * iter_time + 0.2 * dt
            pg_, ent_, kl_ = np.mean(logs, 0) if logs else [float('nan')] * 3
            recent = col.episodes[-40:]
            live_v = values[live]
            history.append(dict(
                iteration=it, env_steps=col.env_steps, minutes=elapsed() / 60, episodes=len(col.episodes),
                win=float(np.mean([e['winner'] == 'red' for e in recent])) if recent else float('nan'),
                death_pct=float(np.mean([100 * e['red_deaths'] / e['n_red'] for e in recent])) if recent else float('nan'),
                loss=float(pg_), critic_loss=float(np.mean(lv_logs)) if lv_logs else float('nan'),
                entropy=float(ent_), kl=float(kl_),
                explained_var=float(1 - (ret[live] - live_v).var() / (ret[live].var() + 1e-8)),
                iter_sec=dt, collect_sec=batch['t_collect'], wait_sec=t_wait, update_sec=t_update,
                env_sec=batch['t_env'], opp_sec=batch['t_opp'], act_sec=batch['t_act'],
                mixed=sampler.mixed, snap_score=snap_score))
            if it % cfg['print_every'] == 0 or it == 1:
                h = history[-1]
                print(f"[MAT-Dec {setting}] it={it} {h['minutes']:.1f}min steps={h['env_steps']} eps={h['episodes']} "
                      f"win40={h['win']:.2f} death40={h['death_pct']:.1f}% ent={h['entropy']:.2f} "
                      f"kl={h['kl']:.4f} EV={h['explained_var']:.2f} | {dt:.2f}s/it: chờ dữ liệu {t_wait:.2f}s, "
                      f"cập nhật {t_update:.2f}s; thu thập {h['collect_sec']:.2f}s = env {h['env_sec']:.2f} "
                      f"+ đối thủ {h['opp_sec']:.2f} + actor {h['act_sec']:.2f} + khác", flush=True)
    finally:
        stop.set()                                   # dừng vòng thu thập đang chạy dở (nếu có) rồi mới tắt env
        if pending is not None:
            try:
                pending.result()
            except Exception:
                pass
        if pool is not None:
            pool.shutdown(wait=True)
        venv.close()                                 # luôn tắt process con, kể cả khi lỗi
    if best['state'] is not None:
        # bản cuối có thể tụt (vòng 4: một run 0.92 -> 0.61 ở checkpoint cuối) -> dùng bản tốt nhất đã chấm
        actor.load_state_dict(best['state'])
        print(f"MAT-Dec {setting}: dùng checkpoint vòng {best['it']} (điểm gặp heuristic {best['score']:.2f})")
    else:
        print(f"MAT-Dec {setting}: chưa qua bước nhảy pha / chưa đủ ván để chấm -> dùng bản cuối")
    print('MAT-Dec', setting, 'elapsed', round(elapsed(), 1), 'sec / iterations', it, '/ steps', col.env_steps,
          '/ final entropy', round(history[-1]['entropy'], 2) if history else None, '/ gate at iteration', gate_it)
    print_timing(setting, history, budget_seconds)
    return model, history, col.episodes


def print_timing(setting, history, budget_seconds=None):
    """Bảng thời gian trung bình mỗi vòng (bỏ 3 vòng đầu: khởi động CUDA, chưa có ván xong)."""
    h = history[3:] or history
    if not h:
        return
    m = lambda k: float(np.mean([a[k] for a in h]))
    s = m('iter_sec')
    print(f"[timing {setting}] {len(history)} vòng | {s:.2f} s/vòng | chờ dữ liệu {m('wait_sec'):.2f} | "
          f"cập nhật {m('update_sec'):.2f} | thu thập {m('collect_sec'):.2f} (env {m('env_sec'):.2f}, "
          f"đối thủ {m('opp_sec'):.2f}, actor {m('act_sec'):.2f})"
          + (f" | => {budget_seconds / s:.0f} vòng trong {budget_seconds / 60:.0f} phút" if budget_seconds and budget_seconds < 1e8 else ""),
          flush=True)
