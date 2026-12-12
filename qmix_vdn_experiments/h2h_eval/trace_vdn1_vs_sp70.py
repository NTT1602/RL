"""Detailed tactical trace: why vdn_exp1 beats sp70_qmix 100%, yet loses to mappo_hard while sp70_qmix beats mappo_hard."""
import sys
import numpy as np
import torch
import battle_zones as bz

sys.path.insert(0, "/t/friend_policies")
from render_replays import load_pol

SP70 = "/t/qmix_pure_exp/v3b_sp70_etax014_o0/best_target.pt"
VDN1 = "/t/qmix_pure_exp/v3b_vdn_exp1_sp55_o0/best_target.pt"
MAPPO = "/t/friend_policies/mappo/mappo_hard.pt"


def analyze_match(name: str, r_path: str, b_path: str, seeds=(64_000_000, 64_000_001, 64_000_002)):
    env = bz.parallel_env("hard", max_cycles=500)
    R = [a for a in env.possible_agents if a.startswith("red")]
    B = [a for a in env.possible_agents if a.startswith("blue")]
    rp, bp = load_pol(r_path), load_pol(b_path)

    print(f"\n==================== {name} ====================", flush=True)
    for si, seed in enumerate(seeds):
        obs, _ = env.reset(seed=seed)
        r_atk_tot = b_atk_tot = r_move_tot = b_move_tot = r_stay_tot = b_stay_tot = 0
        r_in_redz = b_in_redz = r_in_grnz = b_in_grnz = 0
        first_kill_r = first_kill_b = None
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
            act = {}
            ra_step = ba_step = 0
            for n, a in zip(R, ar):
                if n in live:
                    a = int(a)
                    act[n] = a
                    if a >= 13: r_atk_tot += 1; ra_step += 1
                    elif a == 6: r_stay_tot += 1
                    else: r_move_tot += 1
            for n, a in zip(B, ab):
                if n in live:
                    a = int(a)
                    act[n] = a
                    if a >= 13: b_atk_tot += 1; ba_step += 1
                    elif a == 6: b_stay_tot += 1
                    else: b_move_tot += 1

            st = env.state()
            rc = np.argwhere(st[..., 1] > 0)
            bc = np.argwhere(st[..., 3] > 0)
            if first_kill_r is None and len(bc) < 81:
                first_kill_r = t
            if first_kill_b is None and len(rc) < 81:
                first_kill_b = t

            # Zone channels: check ch5 (red_zone) / ch6 (green_zone) if available
            if st.shape[-1] >= 7:
                r_in_redz += int((st[..., 1] > 0).astype(int)[st[..., 5] > 0].sum())
                b_in_redz += int((st[..., 3] > 0).astype(int)[st[..., 5] > 0].sum())
                r_in_grnz += int((st[..., 1] > 0).astype(int)[st[..., 6] > 0].sum())
                b_in_grnz += int((st[..., 3] > 0).astype(int)[st[..., 6] > 0].sum())

            if si == 0 and t in (0, 10, 20, 35, 50, 75, 100, 150, 220, 320, 450):
                rx_mean = float(rc[:, 1].mean()) if len(rc) else -1
                ry_std = float(rc[:, 0].std()) if len(rc) else -1
                rx_std = float(rc[:, 1].std()) if len(rc) else -1
                bx_mean = float(bc[:, 1].mean()) if len(bc) else -1
                by_std = float(bc[:, 0].std()) if len(bc) else -1
                bx_std = float(bc[:, 1].std()) if len(bc) else -1
                r_hp = float(st[..., 2][st[..., 1] > 0].mean()) if len(rc) else 0
                b_hp = float(st[..., 4][st[..., 3] > 0].mean()) if len(bc) else 0
                # Also compute frontline (90th percentile x for Red, 10th percentile x for Blue)
                r_front = float(np.percentile(rc[:, 1], 90)) if len(rc) else -1
                b_front = float(np.percentile(bc[:, 1], 10)) if len(bc) else -1
                snaps.append(
                    f"  t={t:3d} | R:{len(rc):2d} hp={r_hp:.2f} x={rx_mean:4.1f}(front={r_front:4.1f},sx={rx_std:3.1f},sy={ry_std:3.1f}) atk={ra_step:2d} | "
                    f"B:{len(bc):2d} hp={b_hp:.2f} x={bx_mean:4.1f}(front={b_front:4.1f},sx={bx_std:3.1f},sy={by_std:3.1f}) atk={ba_step:2d}"
                )
            obs, *_ = env.step(act)

        gs = env.get_stats()
        rtot = max(1, r_atk_tot + r_move_tot + r_stay_tot)
        btot = max(1, b_atk_tot + b_move_tot + b_stay_tot)
        print(
            f"[seed={seed}] winner={gs['winner']:4s} frames={gs['frames']:3d} R_k={gs['red_kills']:2d} R_d={gs['red_deaths']:2d} | "
            f"1stKill R@{first_kill_r} B@{first_kill_b} | "
            f"R(atk={r_atk_tot/rtot*100:4.1f}% stay={r_stay_tot/rtot*100:4.1f}% rz={r_in_redz} gz={r_in_grnz}) | "
            f"B(atk={b_atk_tot/btot*100:4.1f}% stay={b_stay_tot/btot*100:4.1f}% rz={b_in_redz} gz={b_in_grnz})",
            flush=True,
        )
        if si == 0:
            for s in snaps:
                print(s, flush=True)
    env.close()


if __name__ == "__main__":
    analyze_match("RED=vdn_exp1 vs BLUE=sp70_qmix", VDN1, SP70)
    analyze_match("RED=sp70_qmix vs BLUE=vdn_exp1", SP70, VDN1)
    analyze_match("RED=vdn_exp1 vs BLUE=mappo_hard", VDN1, MAPPO, seeds=(64_000_000, 64_000_001))
    analyze_match("RED=sp70_qmix vs BLUE=mappo_hard", SP70, MAPPO, seeds=(64_000_000, 64_000_001))
