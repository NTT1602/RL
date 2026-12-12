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


def train_one_setting(setting, seed, budget_seconds, cfg=MATDEC_CFG):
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
    opt_a = torch.optim.Adam(actor.parameters(), lr=cfg['lr_actor'], eps=1e-5)
    opt_c = torch.optim.Adam(critic.parameters(), lr=cfg['lr_critic'], eps=1e-5)
    history, iter_time, it = [], None, 0
    ent_ema, gate_it = None, None
    best = dict(score=-1.0, state=None, it=None)      # checkpoint tốt nhất (chỉ chấm trên đối thủ heuristic)
    n_eps_seen = 0
    try:
        # dừng khi vòng tiếp theo (ước lượng) sẽ vượt ngân sách
        while elapsed() + (iter_time or 0.0) * 1.2 < budget_seconds:
            ti = time.monotonic(); it += 1
            # ---------------- 1. rollout: T bước, mỗi bước cả K env đi song song
            obs_b = torch.zeros(T, K, N, 13, 13, 7, dtype=torch.float16)   # float16: đỡ RAM, obs chỉ là 0/1/HP
            act_b = torch.zeros(T, K, N, dtype=torch.long)
            lp_b, rew_b, done_b, alive_b = (torch.zeros(T, K, N) for _ in range(4))
            for t in range(T):
                xt = torch.as_tensor(col.out['x']).view(K * N, 13, 13, 7)
                with torch.no_grad():
                    dist = torch.distributions.Categorical(logits=actor(xt.to(DEVICE)))
                    a = dist.sample()
                prev, new = col.step(a.view(K, N).cpu().numpy())
                obs_b[t] = xt.view(K, N, 13, 13, 7).half()
                act_b[t], lp_b[t] = a.view(K, N).cpu(), dist.log_prob(a).view(K, N).cpu()
                rew_b[t] = torch.as_tensor(reward_fn(prev, new, cfg))
                done_b[t] = torch.as_tensor(done_flags(prev, new))
                alive_b[t] = torch.as_tensor(prev['m'])
            t_collect = time.monotonic() - ti

            # ---------------- 2. critic chấm giá trị mọi bước -> GAE
            flat_obs, flat_alive = obs_b.view(T * K, N, 13, 13, 7), alive_b.view(T * K, N)
            with torch.no_grad():
                values = torch.cat([critic(flat_obs[i:i + 64].float().to(DEVICE), flat_alive[i:i + 64].to(DEVICE)).cpu()
                                    for i in range(0, T * K, 64)]).view(T, K, N)
                m_last = torch.as_tensor(col.out['m'])
                v_boot = critic(torch.as_tensor(col.out['x']).to(DEVICE), m_last.to(DEVICE)).cpu() * m_last
            adv, ret = compute_gae(rew_b, done_b, alive_b, values, v_boot, cfg['gamma'], cfg['lam'])
            live = alive_b > 0
            adv = (adv - adv[live].mean()) / (adv[live].std() + 1e-8)

            # ---------------- 3. PPO. Minibatch = các env-step NGUYÊN VẸN (critic cần thấy cả đội)
            Ns = max(1, int(round(N * cfg['agent_frac'])))
            f_act, f_lp, f_adv = act_b.view(T * K, N), lp_b.view(T * K, N), adv.view(T * K, N)
            f_ret, f_val = ret.view(T * K, N), values.view(T * K, N)
            logs, lv_logs, n_mb = [], [], 0
            for _ in range(cfg['epochs']):
                perm = torch.randperm(T * K)
                for i in range(0, T * K, cfg['minibatch_envsteps']):
                    rows = perm[i:i + cfg['minibatch_envsteps']]
                    o, al = flat_obs[rows].float().to(DEVICE), flat_alive[rows].to(DEVICE)
                    # combo1 #3 - critic_every: critic chỉ học 1/4 minibatch -> vòng nhanh hơn, thêm vòng PPO
                    if n_mb % cfg['critic_every'] == 0:
                        v = critic(o, al)
                        v_old, r_ = f_val[rows].to(DEVICE), f_ret[rows].to(DEVICE)
                        v_clip = v_old + (v - v_old).clamp(-cfg['value_clip'], cfg['value_clip'])
                        lv = torch.max((v - r_) ** 2, (v_clip - r_) ** 2)       # value clipping: GIỮ
                        loss_v = (lv * al).sum() / al.sum().clamp(min=1.0)
                        opt_c.zero_grad(); loss_v.backward()
                        nn.utils.clip_grad_norm_(critic.parameters(), cfg['max_grad_norm'])
                        opt_c.step()
                        lv_logs.append(loss_v.item())
                    n_mb += 1
                    # actor: lấy ngẫu nhiên 25% slot quân, giữ những quân còn sống
                    sub = torch.randperm(N)[:Ns]
                    sel = al[:, sub] > 0
                    if sel.sum() == 0:
                        continue
                    ob = o[:, sub][sel]
                    act = f_act[rows][:, sub].to(DEVICE)[sel]
                    lp_old = f_lp[rows][:, sub].to(DEVICE)[sel]
                    A = f_adv[rows][:, sub].to(DEVICE)[sel]
                    logits = actor(ob)
                    logp = F.log_softmax(logits, -1).gather(1, act[:, None]).squeeze(1)
                    ratio = torch.exp(logp - lp_old)
                    pg = -torch.min(ratio * A, ratio.clamp(1 - cfg['clip'], 1 + cfg['clip']) * A).mean()
                    ent = torch.distributions.Categorical(logits=logits).entropy().mean()
                    opt_a.zero_grad(); (pg - cfg['entropy_coef'] * ent).backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), cfg['max_grad_norm'])
                    opt_a.step()
                    with torch.no_grad():
                        kl = (lp_old - logp).mean().item()
                    logs.append((pg.item(), ent.item(), kl))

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
                iter_sec=dt, collect_sec=t_collect, mixed=sampler.mixed, snap_score=snap_score))
            if it % cfg['print_every'] == 0 or it == 1:
                h = history[-1]
                print(f"[MAT-Dec {setting}] it={it} {h['minutes']:.1f}min steps={h['env_steps']} eps={h['episodes']} "
                      f"win40={h['win']:.2f} death40={h['death_pct']:.1f}% ent={h['entropy']:.2f} "
                      f"kl={h['kl']:.4f} EV={h['explained_var']:.2f} {dt:.0f}s/it (collect {t_collect:.0f}s)",
                      flush=True)
    finally:
        venv.close()                                             # luôn tắt process con, kể cả khi lỗi
    if best['state'] is not None:
        # bản cuối có thể tụt (vòng 4: một run 0.92 -> 0.61 ở checkpoint cuối) -> dùng bản tốt nhất đã chấm
        actor.load_state_dict(best['state'])
        print(f"MAT-Dec {setting}: dùng checkpoint vòng {best['it']} (điểm gặp heuristic {best['score']:.2f})")
    else:
        print(f"MAT-Dec {setting}: chưa qua bước nhảy pha / chưa đủ ván để chấm -> dùng bản cuối")
    print('MAT-Dec', setting, 'elapsed', round(elapsed(), 1), 'sec / iterations', it, '/ steps', col.env_steps,
          '/ final entropy', round(history[-1]['entropy'], 2) if history else None, '/ gate at iteration', gate_it)
    return model, history, col.episodes
