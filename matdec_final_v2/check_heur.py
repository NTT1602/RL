import sys, numpy as np
src = open('/t/nb_final_v2/smoke.py', encoding='utf-8').read()
cut = src.index("train_easy_start")          # define everything, train nothing
exec(compile(src[:cut].replace("SMOKE_TEST = False", "SMOKE_TEST = True"), 'nb', 'exec'))
sys.path.insert(0, '/t/work'); import bz_league as L
# 1) same actions as bz_league aggressive/highest on real observations?
env = bz.parallel_env('hard', max_cycles=500, seed=5)
obs, _ = env.reset(seed=5)
ref = L.HeuristicPolicy('aggressive', target='highest', seed=0); mine = AggressivePolicy(0.0, seed=0)
agree = []; rp = RandomPolicy(seed=1)
for t in range(120):
    B = [a for a in env.agents if a.startswith('blue')]; R = [a for a in env.agents if a.startswith('red')]
    xb = np.stack([obs[a] for a in B]).astype(np.float32); xr = np.stack([obs[a] for a in R]).astype(np.float32)
    a1, a2 = ref.act(xb), mine.act(xb); agree.append((a1 == a2).mean())
    acts = {**dict(zip(B, a1)), **dict(zip(R, rp.act(xr)))}
    obs, *_ = env.step(acts)
    if not env.agents: break
print('action agreement with bz_league aggressive/highest: %.3f' % np.mean(agree))
# 2) strength: heuristic as RED vs Random and the reverse, 4 episodes each
print('mine aggr@0.0 (red) vs random :', fmt(evaluate(AggressivePolicy(0.0, seed=3), RandomPolicy(seed=4), 'hard', n_episodes=4, seed=777)))
print('mine aggr@0.2 (red) vs random :', fmt(evaluate(AggressivePolicy(0.2, seed=3), RandomPolicy(seed=4), 'hard', n_episodes=4, seed=777)))
print('random (red) vs mine aggr@0.2 :', fmt(evaluate(RandomPolicy(seed=4), AggressivePolicy(0.2, seed=3), 'hard', n_episodes=4, seed=777)))
