# === ĐỐI THỦ HEURISTIC CỦA NHÓM (tự viết, KHÔNG phải base policy -> được dùng để train) ===
# aggressive: có địch kề bên thì đánh con máu CAO nhất; không thì đi về phía địch gần nhất trong tầm nhìn;
# không thấy ai thì tiến về phía trước (+x, env đã lật quan sát của bên xanh).
# noise = tỉ lệ quân làm hành động hợp lệ ngẫu nhiên -> độ khó: aggr@0.5 dễ, aggr@0.2 khó hơn.
_GY, _GX = np.mgrid[-C:C + 1, -C:C + 1]                         # (dy, dx) của từng ô quan sát
_GD2 = (_GY ** 2 + _GX ** 2).astype(np.float64)
_MDY, _MDX = MOVE[:, 1].astype(np.float64), MOVE[:, 0].astype(np.float64)
_MR, _MC, _AR, _AC = C + MOVE[:, 1], C + MOVE[:, 0], C + ATT[:, 1], C + ATT[:, 0]
N_MOVES = len(MOVE_OFFSETS)
N_ACT = N_MOVES + len(ATTACK_OFFSETS)                           # 21


def legal_actions_np(obs):
    """(N,13,13,7) -> bool (N,21), cùng luật với ActionMask trong actor."""
    tgt = obs[:, _MR, _MC, :]
    move_ok = (tgt[..., OBSTACLE] <= 0) & (tgt[..., MY_TEAM] <= 0) & (tgt[..., ENEMY] <= 0)
    move_ok[:, STAY] = True
    return np.concatenate([move_ok, obs[:, _AR, _AC, ENEMY] > 0], axis=1)


class AggressivePolicy(Policy):
    def __init__(self, noise=0.0, seed=None):
        self.noise, self.rng, self.name = float(noise), np.random.default_rng(seed), f'aggr@{noise}'

    def act(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        n = len(obs)
        if n == 0:
            return np.zeros(0, np.int64)
        legal = legal_actions_np(obs)
        jit = self.rng.random((n, N_ACT)) * 1e-3                 # phá thế hoà ngẫu nhiên
        a = np.full(n, STAY, dtype=np.int64)
        # 1. đánh: ưu tiên địch máu cao nhất
        att_ok = legal[:, N_MOVES:]
        att_cost = np.where(att_ok, -obs[:, _AR, _AC, ENEMY_HP] + jit[:, N_MOVES:], np.inf)
        attacking = att_ok.any(1)
        a[attacking] = N_MOVES + att_cost[attacking].argmin(1)
        # 2. đi: về phía địch gần nhất, không thấy thì tiến +x
        d2 = np.where(obs[..., ENEMY] > 0, _GD2 + 1e-3 * self.rng.random((n, 2 * C + 1, 2 * C + 1)), np.inf)
        d2 = d2.reshape(n, -1)
        idx = d2.argmin(1)
        seen = np.isfinite(d2[np.arange(n), idx])
        ty = np.where(seen, _GY.ravel()[idx], 0.0)
        tx = np.where(seen, _GX.ravel()[idx], 2.0 * C)
        mv_cost = (ty[:, None] - _MDY[None]) ** 2 + (tx[:, None] - _MDX[None]) ** 2
        mv_cost = np.where(legal[:, :N_MOVES], mv_cost + jit[:, :N_MOVES], np.inf)
        free = ~attacking
        a[free] = mv_cost[free].argmin(1)
        # 3. nhiễu: một phần quân làm hành động hợp lệ ngẫu nhiên
        if self.noise > 0:
            pick = self.rng.random(n) < self.noise
            if pick.any():
                s = self.rng.random((int(pick.sum()), N_ACT))
                s[~legal[pick]] = -1.0
                a[pick] = s.argmax(1)
        return a


class OpponentSampler:
    """Gọi sampler() -> đối thủ cho một ván mới.
    Trước bước nhảy pha: luôn Random. Sau (mixed=True): chia đều Random / aggr@0.5 / aggr@0.2.
    (Vòng 3: cho gặp aggr TRƯỚC bước nhảy -> tụt 0.09; vòng 4: SAU bước nhảy -> tăng, aggr@0.1 0.75 -> 0.93.)"""
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed + 901)
        self.pool = [RandomPolicy(seed=seed + 901)] + [AggressivePolicy(nz, seed=seed + 17 + i)
                                                       for i, nz in enumerate(MIXED_NOISES)]
        self.mixed = False

    def __call__(self):
        return self.pool[self.rng.integers(len(self.pool))] if self.mixed else self.pool[0]
