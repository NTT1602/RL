"""Trace & render overnight champions vs hard.zip (and vdn_hard) to diagnose remaining H2H gap."""
import sys
from pathlib import Path
import numpy as np
import torch
import battle_zones as bz

sys.path.insert(0, "/t/friend_policies")
from render_replays import render_match, load_pol

def trace_ep(name, r_path, b_path, seed=64_000_000):
    env = bz.parallel_env("hard", max_cycles=500)
    obs, _ = env.reset(seed=seed)
    R = [a for a in env.possible_agents if a.startswith("red")]
    B = [a for a in env.possible_agents if a.startswith("blue")]
    rp, bp = load_pol(r_path), load_pol(b_path)
    snaps = []
    for t in range(500):
        if not env.agents:
            break
        live = set(env.agents)
        xr = np.zeros((len(R), 13, 13, 7), np.float32)
        xb = np.zeros((len(B), 13, 13, 7), np.float32)
        for i, n in enumerate(R):
            if n in live: xr[i] = obs[n]
        for i, n in enumerate(B):
            if n in live: xb[i] = obs[n]
        ar, ab = rp(xr), bp(xb)
        act = {n: int(a) for n, a in zip(R, ar) if n in live}
        act.update({n: int(a) for n, a in zip(B, ab) if n in live})
        if t in (0, 15, 30, 60, 120, 200, 350):
            st = env.state()
            rc = np.argwhere(st[..., 1] > 0)
            bc = np.argwhere(st[..., 3] > 0)
            rm = rc.mean(0).round(1).tolist() if len(rc) else None
            bm = bc.mean(0).round(1).tolist() if len(bc) else None
            r_atk = sum(a >= 13 for n, a in zip(R, ar) if n in live)
            b_atk = sum(a >= 13 for n, a in zip(B, ab) if n in live)
            snaps.append(f"t={t}:R={len(rc)}@{rm}(a={r_atk}) B={len(bc)}@{bm}(a={b_atk})")
        obs, *_ = env.step(act)
    st = env.get_stats()
    print(f"[TRACE {name}] seed={seed} win={st['winner']} frames={st['frames']} R_k={st['red_kills']} R_d={st['red_deaths']}", flush=True)
    for s in snaps:
        print("  ", s, flush=True)

SP70 = "/t/qmix_pure_exp/v3b_sp70_etax014_o0/best_target.pt"
VDN1 = "/t/qmix_pure_exp/v3b_vdn_exp1_sp55_o0/best_target.pt"
LETH = "/t/qmix_pure_exp/v3b_combat_lethal_o0/best_target.pt"
HARD = "/t/friend_policies/friend_hard.pt"
VDN_R = "/t/friend_policies/vdn/vdn_hard.pt"

for name, rp, bp in [
    ("sp70_vs_hard", SP70, HARD),
    ("vdn1_vs_hard", VDN1, HARD),
    ("lethal_vs_hard", LETH, HARD),
    ("vdn1_vs_vdn_rival", VDN1, VDN_R),
]:
    trace_ep(name, rp, bp, seed=64_000_000)

out = Path("/t/friend_policies/replays_v3b")
render_match("QMIX_sp70", SP70, "Friend_hard.zip", HARD, out / "sp70_vs_hard.gif", seed=64_000_000)
render_match("VDN_exp1", VDN1, "Friend_hard.zip", HARD, out / "vdn1_vs_hard.gif", seed=64_000_000)
render_match("QMIX_lethal_0953", LETH, "Friend_hard.zip", HARD, out / "lethal_vs_hard.gif", seed=64_000_000)
render_match("VDN_exp1", VDN1, "Friend_VDN", VDN_R, out / "vdn1_vs_vdn_rival.gif", seed=64_000_000)
