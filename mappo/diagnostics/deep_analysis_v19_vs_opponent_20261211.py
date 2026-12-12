"""Deep root-cause combat telemetry, temperature ablation, and keyframe rendering:
MAPPO v19_hard vs Opponent Group (opp_mappo_hard, opp_hard_zip, opp_vdn_hard).
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import battle_zones as bz
import numpy as np
import torch
from battle_zones.env import ATTACK_OFFSETS, MIRROR_ACTION, MOVE_OFFSETS, VIEW_RADIUS
from PIL import Image, ImageDraw

DIAGNOSTICS = Path(__file__).resolve().parent
OUTPUT = DIAGNOSTICS.parent
V19_HARD = OUTPUT / "v19_kaggle" / "mappo_hard.pt"
OPP_DIR = DIAGNOSTICS / "opponent_group_20261211"
REPLAY_DIR = DIAGNOSTICS / "replays_20261211"

OPPONENTS = {
    "opp_mappo_hard": OPP_DIR / "mappo" / "mappo_hard.pt",
    "opp_hard_zip": OPP_DIR / "hard.pt",
    "opp_vdn_hard": OPP_DIR / "vdn" / "vdn_hard.pt",
}

STAY_ACTION = MOVE_OFFSETS.index((0, 0))
MOVE_DX = np.array([dx for dx, _ in MOVE_OFFSETS], dtype=np.int32)
MOVE_DY = np.array([dy for _, dy in MOVE_OFFSETS], dtype=np.int32)
ATK_DX = np.array([dx for dx, _ in ATTACK_OFFSETS], dtype=np.int32)
ATK_DY = np.array([dy for _, dy in ATTACK_OFFSETS], dtype=np.int32)

# Grid coords relative to center (6, 6) in (13, 13) view
_GRID_Y, _GRID_X = np.mgrid[0:13, 0:13]
_REL_DY = _GRID_Y - VIEW_RADIUS
_REL_DX = _GRID_X - VIEW_RADIUS

TIMELINE_STEPS = (0, 10, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300, 500)
KEYFRAME_STEPS = (0, 15, 30, 50, 80, 120)


class ScaledTorchPolicy:
    def __init__(self, module, temperature=1.0, deterministic=False):
        self.m = module.eval()
        self.temp = float(temperature)
        self.det = deterministic

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        if len(obs) == 0:
            return np.zeros(0, dtype=np.int64)
        logits = self.m(torch.as_tensor(obs, dtype=torch.float32))
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        if self.det:
            return logits.argmax(-1).cpu().numpy()
        if self.temp != 1.0:
            logits = logits / self.temp
        return torch.distributions.Categorical(logits=logits).sample().cpu().numpy()


def team_names(env, team: str):
    return [a for a in env.possible_agents if a.startswith(team)]


def stack_obs(obs_dict, names, live):
    x = np.zeros((len(names), 13, 13, 7), dtype=np.float32)
    m = np.zeros(len(names), dtype=bool)
    for i, n in enumerate(names):
        if n in live:
            x[i] = obs_dict[n]
            m[i] = True
    return x, m


def pct(num, den):
    return None if den == 0 else round(100.0 * num / den, 2)


class TeamTelemetry:
    def __init__(self):
        self.total_steps = 0
        # No enemy visible
        self.no_enemy = 0
        self.no_enemy_adv = 0
        self.no_enemy_ret = 0
        self.no_enemy_stay = 0
        self.no_enemy_wasted_atk = 0
        self.open_no_enemy = 0
        self.open_adv = 0
        self.open_stay = 0
        # Enemy visible but not adjacent
        self.vis_nonadj = 0
        self.vis_close = 0
        self.vis_retreat = 0
        self.vis_stay = 0
        self.vis_wasted_atk = 0
        self.vis_healthy = 0
        self.vis_healthy_close = 0
        self.vis_healthy_retreat = 0
        self.vis_wounded = 0
        self.vis_wounded_close = 0
        self.vis_wounded_retreat = 0
        # Enemy adjacent
        self.adj = 0
        self.adj_atk = 0
        self.adj_hit = 0
        self.adj_retreat = 0
        self.adj_stay = 0
        self.adj_wounded = 0
        self.adj_wounded_atk = 0
        self.adj_wounded_retreat = 0
        self.adj_multi_hp = 0
        self.adj_focus_lowest = 0
        self.adj_killable_avail = 0
        self.adj_kill_shot = 0
        # Local Lanchester / cohesion when enemy visible
        self.combat_turns = 0
        self.sum_local_allies = 0.0
        self.sum_local_enemies = 0.0
        self.outnumbered_turns = 0
        self.local_advantage_turns = 0
        self.sum_allies_overall = 0.0
        # Zones
        self.on_green = 0
        self.on_red = 0
        self.wounded_total = 0
        self.wounded_on_green = 0
        self.wounded_on_red = 0
        # Action entropy / distribution
        self.action_counts = np.zeros(21, dtype=np.int64)
        # Multi-unit simultaneous focus-fire (global)
        self.total_valid_hits = 0
        self.total_unique_targets = 0
        self.hits_focused_2plus = 0
        self.hits_focused_3plus = 0

    def record_local(self, obs: np.ndarray, actions: np.ndarray, step: int):
        """obs: (K, 13, 13, 7) live agent obs (already mirrored for blue)."""
        k = len(obs)
        if k == 0:
            return
        self.total_steps += k
        for a in actions:
            self.action_counts[a] += 1

        my_hp = obs[:, VIEW_RADIUS, VIEW_RADIUS, 2]
        on_red = obs[:, VIEW_RADIUS, VIEW_RADIUS, 5] > 0.5
        on_green = obs[:, VIEW_RADIUS, VIEW_RADIUS, 6] > 0.5
        wounded = my_hp < 0.60

        self.on_green += int(on_green.sum())
        self.on_red += int(on_red.sum())
        self.wounded_total += int(wounded.sum())
        self.wounded_on_green += int((wounded & on_green).sum())
        self.wounded_on_red += int((wounded & on_red).sum())

        allies = obs[..., 1] > 0.5
        enemies = obs[..., 3] > 0.5
        enemy_hp = obs[..., 4]

        n_allies = allies.sum(axis=(1, 2))
        n_enemies = enemies.sum(axis=(1, 2))
        self.sum_allies_overall += float(n_allies.sum())

        adj_enemy = np.stack(
            [enemies[:, VIEW_RADIUS + dy, VIEW_RADIUS + dx] for dx, dy in ATTACK_OFFSETS], axis=1
        )
        adj_enemy_hp = np.stack(
            [enemy_hp[:, VIEW_RADIUS + dy, VIEW_RADIUS + dx] for dx, dy in ATTACK_OFFSETS], axis=1
        )
        has_enemy = n_enemies > 0
        has_adj = adj_enemy.any(axis=1)
        is_atk = actions >= 13
        move_idx = np.clip(actions, 0, 12)
        dx = np.where(is_atk, 0, MOVE_DX[move_idx])
        dy = np.where(is_atk, 0, MOVE_DY[move_idx])

        # Local Lanchester during combat visibility
        if has_enemy.any():
            ce = has_enemy
            self.combat_turns += int(ce.sum())
            self.sum_local_allies += float(n_allies[ce].sum())
            self.sum_local_enemies += float(n_enemies[ce].sum())
            self.outnumbered_turns += int((n_allies[ce] < n_enemies[ce]).sum())
            self.local_advantage_turns += int((n_allies[ce] > n_enemies[ce]).sum())

        # 1) No enemy visible
        ne = ~has_enemy
        if ne.any():
            cnt = int(ne.sum())
            self.no_enemy += cnt
            self.no_enemy_adv += int((ne & ~is_atk & (dx > 0)).sum())
            self.no_enemy_ret += int((ne & ~is_atk & (dx < 0)).sum())
            self.no_enemy_stay += int((ne & (actions == STAY_ACTION)).sum())
            self.no_enemy_wasted_atk += int((ne & is_atk).sum())
            if step < 20:
                self.open_no_enemy += cnt
                self.open_adv += int((ne & ~is_atk & (dx > 0)).sum())
                self.open_stay += int((ne & (actions == STAY_ACTION)).sum())

        # 2) Enemy visible, not adjacent
        vn = has_enemy & ~has_adj
        if vn.any():
            idxs = np.nonzero(vn)[0]
            self.vis_nonadj += len(idxs)
            for i in idxs:
                ey, ex = np.nonzero(enemies[i])
                d0 = np.min((ey - VIEW_RADIUS) ** 2 + (ex - VIEW_RADIUS) ** 2)
                a = int(actions[i])
                if a >= 13:
                    self.vis_wasted_atk += 1
                    continue
                if a == STAY_ACTION:
                    self.vis_stay += 1
                    if wounded[i]:
                        self.vis_wounded += 1
                    else:
                        self.vis_healthy += 1
                    continue
                ny = VIEW_RADIUS + MOVE_DY[a]
                nx = VIEW_RADIUS + MOVE_DX[a]
                d1 = np.min((ey - ny) ** 2 + (ex - nx) ** 2)
                if d1 < d0:
                    self.vis_close += 1
                elif d1 > d0:
                    self.vis_retreat += 1
                if wounded[i]:
                    self.vis_wounded += 1
                    if d1 < d0:
                        self.vis_wounded_close += 1
                    elif d1 > d0:
                        self.vis_wounded_retreat += 1
                else:
                    self.vis_healthy += 1
                    if d1 < d0:
                        self.vis_healthy_close += 1
                    elif d1 > d0:
                        self.vis_healthy_retreat += 1

        # 3) Enemy adjacent
        if has_adj.any():
            idxs = np.nonzero(has_adj)[0]
            self.adj += len(idxs)
            for i in idxs:
                a = int(actions[i])
                ehp = np.where(adj_enemy[i], adj_enemy_hp[i], 999.0)
                min_hp = float(ehp.min())
                valid_hps = adj_enemy_hp[i][adj_enemy[i]]
                has_diff_hp = (len(valid_hps) >= 2) and (valid_hps.max() - valid_hps.min() > 0.05)
                has_killable = min_hp <= 0.21
                if has_diff_hp:
                    self.adj_multi_hp += 1
                if has_killable:
                    self.adj_killable_avail += 1
                if wounded[i]:
                    self.adj_wounded += 1

                if a >= 13:
                    self.adj_atk += 1
                    if wounded[i]:
                        self.adj_wounded_atk += 1
                    ai = a - 13
                    if adj_enemy[i, ai]:
                        self.adj_hit += 1
                        target_hp = float(adj_enemy_hp[i, ai])
                        if has_diff_hp and target_hp <= min_hp + 1e-4:
                            self.adj_focus_lowest += 1
                        if has_killable and target_hp <= 0.21:
                            self.adj_kill_shot += 1
                elif a == STAY_ACTION:
                    self.adj_stay += 1
                else:
                    # Check if moving away from nearest adjacent enemy
                    ey, ex = np.nonzero(enemies[i])
                    d0 = np.min((ey - VIEW_RADIUS) ** 2 + (ex - VIEW_RADIUS) ** 2)
                    d1 = np.min((ey - (VIEW_RADIUS + MOVE_DY[a])) ** 2 + (ex - (VIEW_RADIUS + MOVE_DX[a])) ** 2)
                    if d1 > d0:
                        self.adj_retreat += 1
                        if wounded[i]:
                            self.adj_wounded_retreat += 1

    def record_global_focus(self, state: np.ndarray, team: str, env, actions_dict: dict):
        """Measure simultaneous multi-unit focus-fire using true grid positions."""
        # env.env.get_pos(handle) returns (N_alive, 2) as (x, y) or (row, col)?
        # Let's check directly against state!
        handle_idx = 0 if team == "red" else 1
        opp_ch = 3 if team == "red" else 1
        pos = env.env.get_pos(env.handles[handle_idx])  # shape (alive, 2)
        ids = env.env.get_agent_id(env.handles[handle_idx])
        target_hits = {}
        H, W = state.shape[:2]
        for (px, py), aid in zip(pos, ids):
            name = f"{team}_{aid}"
            if name not in actions_dict:
                continue
            a = actions_dict[name]
            if team == "blue" and env.mirror_blue:
                a = int(MIRROR_ACTION[a])
            if a < 13:
                continue
            dx, dy = ATTACK_OFFSETS[a - 13]
            # In MAgent2, pos is (x, y) or (row, col)? Let's check which cell matches team presence!
            # We verify once via state[py, px] vs state[px, py]
            own_ch = 1 if team == "red" else 3
            if 0 <= py < H and 0 <= px < W and state[py, px, own_ch] > 0.5:
                tx, ty = int(px + dx), int(py + dy)
            else:
                # pos is (row=y, col=x)
                tx, ty = int(py + dx), int(px + dy)
            if 0 <= ty < H and 0 <= tx < W and state[ty, tx, opp_ch] > 0.5:
                target_hits[(ty, tx)] = target_hits.get((ty, tx), 0) + 1

        if target_hits:
            self.total_unique_targets += len(target_hits)
            for cnt in target_hits.values():
                self.total_valid_hits += cnt
                if cnt >= 2:
                    self.hits_focused_2plus += cnt
                if cnt >= 3:
                    self.hits_focused_3plus += cnt

    def summary(self):
        return {
            "total_agent_steps": self.total_steps,
            "opening_advance_pct": pct(self.open_adv, self.open_no_enemy),
            "opening_stay_pct": pct(self.open_stay, self.open_no_enemy),
            "no_enemy_advance_pct": pct(self.no_enemy_adv, self.no_enemy),
            "no_enemy_retreat_pct": pct(self.no_enemy_ret, self.no_enemy),
            "no_enemy_stay_pct": pct(self.no_enemy_stay, self.no_enemy),
            "no_enemy_wasted_atk_pct": pct(self.no_enemy_wasted_atk, self.no_enemy),
            "vis_nonadj_close_gap_pct": pct(self.vis_close, self.vis_nonadj),
            "vis_nonadj_retreat_pct": pct(self.vis_retreat, self.vis_nonadj),
            "vis_nonadj_stay_pct": pct(self.vis_stay, self.vis_nonadj),
            "vis_nonadj_wasted_atk_pct": pct(self.vis_wasted_atk, self.vis_nonadj),
            "vis_healthy_close_pct": pct(self.vis_healthy_close, self.vis_healthy),
            "vis_healthy_retreat_pct": pct(self.vis_healthy_retreat, self.vis_healthy),
            "vis_wounded_close_pct": pct(self.vis_wounded_close, self.vis_wounded),
            "vis_wounded_retreat_pct": pct(self.vis_wounded_retreat, self.vis_wounded),
            "adj_attack_pct": pct(self.adj_atk, self.adj),
            "adj_hit_pct": pct(self.adj_hit, self.adj),
            "adj_aim_accuracy_pct": pct(self.adj_hit, self.adj_atk),
            "adj_retreat_pct": pct(self.adj_retreat, self.adj),
            "adj_stay_pct": pct(self.adj_stay, self.adj),
            "adj_wounded_atk_pct": pct(self.adj_wounded_atk, self.adj_wounded),
            "adj_wounded_retreat_pct": pct(self.adj_wounded_retreat, self.adj_wounded),
            "focus_lowest_hp_pct": pct(self.adj_focus_lowest, self.adj_multi_hp),
            "kill_shot_pct": pct(self.adj_kill_shot, self.adj_killable_avail),
            "multi_unit_attackers_per_target": (
                None if self.total_unique_targets == 0
                else round(self.total_valid_hits / self.total_unique_targets, 3)
            ),
            "multi_unit_focus_2plus_pct": pct(self.hits_focused_2plus, self.total_valid_hits),
            "multi_unit_focus_3plus_pct": pct(self.hits_focused_3plus, self.total_valid_hits),
            "mean_local_allies_in_combat": (
                None if self.combat_turns == 0 else round(self.sum_local_allies / self.combat_turns, 2)
            ),
            "mean_local_enemies_in_combat": (
                None if self.combat_turns == 0 else round(self.sum_local_enemies / self.combat_turns, 2)
            ),
            "local_lanchester_ratio": (
                None if self.sum_local_enemies == 0 else round(self.sum_local_allies / self.sum_local_enemies, 3)
            ),
            "outnumbered_combat_pct": pct(self.outnumbered_turns, self.combat_turns),
            "advantage_combat_pct": pct(self.local_advantage_turns, self.combat_turns),
            "mean_local_allies_overall": (
                None if self.total_steps == 0 else round(self.sum_allies_overall / self.total_steps, 2)
            ),
            "on_green_zone_pct": pct(self.on_green, self.total_steps),
            "on_red_zone_pct": pct(self.on_red, self.total_steps),
            "wounded_on_green_pct": pct(self.wounded_on_green, self.wounded_total),
            "wounded_on_red_pct": pct(self.wounded_on_red, self.wounded_total),
        }


def analyze_matchup(opp_name: str, seeds: list[int]):
    torch.set_num_threads(1)
    torch.manual_seed(seeds[0])
    np.random.seed(seeds[0])

    red_mod = torch.jit.load(str(V19_HARD), map_location="cpu").eval()
    blue_mod = torch.jit.load(str(OPPONENTS[opp_name]), map_location="cpu").eval()
    red_pol = ScaledTorchPolicy(red_mod, temperature=1.0, deterministic=False)
    blue_pol = ScaledTorchPolicy(blue_mod, temperature=1.0, deterministic=False)

    red_tel = TeamTelemetry()
    blue_tel = TeamTelemetry()

    timeline = {t: {"red_alive": [], "blue_alive": [], "red_hp": [], "blue_hp": [],
                    "red_x": [], "blue_x": [], "red_std": [], "blue_std": [],
                    "red_engaged": [], "blue_engaged": []} for t in TIMELINE_STEPS}
    first_contact = []
    first_red_loss = []
    first_blue_loss = []
    ep_stats = []

    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    keyframes = {}

    env = bz.parallel_env("hard", max_cycles=500)
    try:
        for idx, s in enumerate(seeds):
            obs, _ = env.reset(seed=s)
            R, B = team_names(env, "red"), team_names(env, "blue")
            step = 0
            fc = None
            frl = None
            fbl = None

            def snap_state(cur_step, cur_obs, cur_live):
                st = env.state()  # (45, 45, 7)
                r_mask = st[..., 1] > 0.5
                b_mask = st[..., 3] > 0.5
                r_alive = int(r_mask.sum())
                b_alive = int(b_mask.sum())
                r_hp = float(st[..., 2][r_mask].sum())
                b_hp = float(st[..., 4][b_mask].sum())
                ry, rx = np.nonzero(r_mask)
                by, bx = np.nonzero(b_mask)
                r_x = float(rx.mean()) if len(rx) else np.nan
                b_x = float(bx.mean()) if len(bx) else np.nan
                r_std = float(np.hypot(rx.std(), ry.std())) if len(rx) else np.nan
                b_std = float(np.hypot(bx.std(), by.std())) if len(bx) else np.nan
                r_eng = sum(1 for n in R if n in cur_live and (cur_obs[n][..., 3] > 0.5).any())
                b_eng = sum(1 for n in B if n in cur_live and (cur_obs[n][..., 3] > 0.5).any())
                tl = timeline[cur_step]
                tl["red_alive"].append(r_alive)
                tl["blue_alive"].append(b_alive)
                tl["red_hp"].append(r_hp)
                tl["blue_hp"].append(b_hp)
                tl["red_x"].append(r_x)
                tl["blue_x"].append(b_x)
                tl["red_std"].append(r_std)
                tl["blue_std"].append(b_std)
                tl["red_engaged"].append(r_eng)
                tl["blue_engaged"].append(b_eng)

            snap_state(0, obs, set(env.agents))
            if idx == 0 and 0 in KEYFRAME_STEPS:
                keyframes[0] = (bz.render_state(env.state(), cell=6), env.alive_counts())

            while env.agents:
                live = set(env.agents)
                xr, mr = stack_obs(obs, R, live)
                xb, mb = stack_obs(obs, B, live)
                ar, ab = red_pol.act(xr), blue_pol.act(xb)

                # Telemetry on live agents
                xr_live, ar_live = xr[mr], ar[mr]
                xb_live, ab_live = xb[mb], ab[mb]
                red_tel.record_local(xr_live, ar_live, step)
                blue_tel.record_local(xb_live, ab_live, step)

                if fc is None and ((xr_live[..., 3] > 0.5).any() or (xb_live[..., 3] > 0.5).any()):
                    fc = step

                actions = {n: int(a) for n, a, m in zip(R, ar, mr) if m}
                actions.update({n: int(a) for n, a, m in zip(B, ab, mb) if m})

                st_before = env.state()
                red_tel.record_global_focus(st_before, "red", env, actions)
                blue_tel.record_global_focus(st_before, "blue", env, actions)

                obs, *_ = env.step(actions)
                step += 1
                ra, ba = env.alive_counts()
                if frl is None and ra < 81:
                    frl = step
                if fbl is None and ba < 81:
                    fbl = step

                if step in TIMELINE_STEPS:
                    snap_state(step, obs, set(env.agents))
                if idx == 0 and step in KEYFRAME_STEPS:
                    keyframes[step] = (bz.render_state(env.state(), cell=6), env.alive_counts())

            st_final = env.get_stats()
            ep_stats.append(st_final)
            first_contact.append(fc if fc is not None else 500)
            first_red_loss.append(frl if frl is not None else 500)
            first_blue_loss.append(fbl if fbl is not None else 500)

            # Fill remaining timeline checkpoints with final state
            final_st = env.state()
            for t in TIMELINE_STEPS:
                if len(timeline[t]["red_alive"]) < idx + 1:
                    timeline[t]["red_alive"].append(st_final["red_alive"])
                    timeline[t]["blue_alive"].append(st_final["blue_alive"])
                    r_mask = final_st[..., 1] > 0.5
                    b_mask = final_st[..., 3] > 0.5
                    timeline[t]["red_hp"].append(float(final_st[..., 2][r_mask].sum()))
                    timeline[t]["blue_hp"].append(float(final_st[..., 4][b_mask].sum()))
                    timeline[t]["red_x"].append(np.nan)
                    timeline[t]["blue_x"].append(np.nan)
                    timeline[t]["red_std"].append(np.nan)
                    timeline[t]["blue_std"].append(np.nan)
                    timeline[t]["red_engaged"].append(0)
                    timeline[t]["blue_engaged"].append(0)
    finally:
        env.close()

    # Build 2x3 keyframe contact sheet for seed 0
    if keyframes:
        sample_img = next(iter(keyframes.values()))[0]
        h, w = sample_img.shape[:2]
        pad = 24
        sheet = Image.new("RGB", (3 * w + 4 * 8, 2 * (h + pad) + 3 * 8), (20, 20, 24))
        draw = ImageDraw.Draw(sheet)
        for slot, t in enumerate(KEYFRAME_STEPS):
            row, col = divmod(slot, 3)
            x0 = 8 + col * (w + 8)
            y0 = 8 + row * (h + pad + 8)
            if t in keyframes:
                arr, (ra, ba) = keyframes[t]
                label = f"t={t:3d} | v19(R)={ra:2d} vs {opp_name}(B)={ba:2d}"
                sheet.paste(Image.fromarray(arr), (x0, y0 + pad))
            else:
                last_t = max(keyframes.keys())
                arr, (ra, ba) = keyframes[last_t]
                label = f"t={t:3d} (ended@{last_t}) R={ra:2d} B={ba:2d}"
                sheet.paste(Image.fromarray(arr), (x0, y0 + pad))
            draw.text((x0 + 4, y0 + 5), label, fill=(235, 235, 240))
        sheet.save(REPLAY_DIR / f"keyframes_v19_vs_{opp_name}.png")

    tl_summary = {}
    for t in TIMELINE_STEPS:
        d = timeline[t]
        tl_summary[str(t)] = {
            k: (None if np.all(np.isnan(v)) else round(float(np.nanmean(v)), 2))
            for k, v in d.items()
        }

    return opp_name, {
        "episodes": len(seeds),
        "wins": sum(e["winner"] == "red" for e in ep_stats),
        "draws": sum(e["winner"] == "draw" for e in ep_stats),
        "losses": sum(e["winner"] == "blue" for e in ep_stats),
        "mean_len": round(float(np.mean([e["frames"] for e in ep_stats])), 1),
        "first_contact_step": round(float(np.mean(first_contact)), 1),
        "first_v19_loss_step": round(float(np.mean(first_red_loss)), 1),
        "first_opp_loss_step": round(float(np.mean(first_blue_loss)), 1),
        "v19_telemetry": red_tel.summary(),
        "opp_telemetry": blue_tel.summary(),
        "timeline": tl_summary,
    }


def run_temp_ablation_task(args):
    opp_name, temp_label, temp_val, det, seeds = args
    torch.set_num_threads(1)
    torch.manual_seed(seeds[0])
    np.random.seed(seeds[0])

    v19_mod = torch.jit.load(str(V19_HARD), map_location="cpu").eval()
    opp_mod = torch.jit.load(str(OPPONENTS[opp_name]), map_location="cpu").eval()
    v19_pol = ScaledTorchPolicy(v19_mod, temperature=temp_val, deterministic=det)
    opp_pol = ScaledTorchPolicy(opp_mod, temperature=1.0, deterministic=False)

    env = bz.parallel_env("hard", max_cycles=500)
    wins = draws = losses = kills = deaths = 0
    lengths = []
    try:
        for side in ("red", "blue"):
            red_p, blue_p = (v19_pol, opp_pol) if side == "red" else (opp_pol, v19_pol)
            for s in seeds:
                obs, _ = env.reset(seed=s)
                R, B = team_names(env, "red"), team_names(env, "blue")
                while env.agents:
                    live = set(env.agents)
                    xr, mr = stack_obs(obs, R, live)
                    xb, mb = stack_obs(obs, B, live)
                    ar, ab = red_p.act(xr), blue_p.act(xb)
                    actions = {n: int(a) for n, a, m in zip(R, ar, mr) if m}
                    actions.update({n: int(a) for n, a, m in zip(B, ab, mb) if m})
                    obs, *_ = env.step(actions)
                st = env.get_stats()
                lengths.append(st["frames"])
                if side == "red":
                    wins += st["winner"] == "red"
                    draws += st["winner"] == "draw"
                    losses += st["winner"] == "blue"
                    kills += st["red_kills"]
                    deaths += st["red_deaths"]
                else:
                    wins += st["winner"] == "blue"
                    draws += st["winner"] == "draw"
                    losses += st["winner"] == "red"
                    kills += st["blue_kills"]
                    deaths += st["blue_deaths"]
    finally:
        env.close()

    n = 2 * len(seeds)
    kill_pct = 100.0 * kills / (81 * n)
    death_pct = 100.0 * deaths / (81 * n)
    win_r, draw_r = wins / n, draws / n
    sb = 0.8 * (win_r + 0.5 * draw_r) + 0.2 * (kill_pct - death_pct + 100.0) / 200.0
    return opp_name, temp_label, {
        "episodes": n,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_pct": round(100.0 * win_r, 1),
        "kill_pct": round(kill_pct, 1),
        "death_pct": round(death_pct, 1),
        "kd": round(kills / max(1, deaths), 2),
        "mean_len": round(float(np.mean(lengths)), 1),
        "s_b": round(sb, 4),
    }


def main():
    t0 = perf_counter()
    tel_seeds = list(range(20261216, 20261216 + 15))
    temp_seeds = list(range(20261216, 20261216 + 10))
    temps = [
        ("T=1.0", 1.0, False),
        ("T=0.7", 0.7, False),
        ("T=0.5", 0.5, False),
        ("T=0.3", 0.3, False),
        ("greedy", 1.0, True),
    ]

    print("Running deep combat telemetry (3 matchups x 15 eps) + temperature ablation (15 x 20 eps)...", flush=True)
    telemetry_res = {}
    temp_res = {opp: {} for opp in OPPONENTS}

    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 4, 8)) as pool:
        tel_futs = [pool.submit(analyze_matchup, opp, tel_seeds) for opp in OPPONENTS]
        temp_futs = [
            pool.submit(run_temp_ablation_task, (opp, lbl, tv, det, temp_seeds))
            for opp in OPPONENTS
            for (lbl, tv, det) in temps
        ]
        for fut in tel_futs:
            opp, data = fut.result()
            telemetry_res[opp] = data
            print(f"  [telemetry] done v19_hard vs {opp}", flush=True)
        for fut in temp_futs:
            opp, lbl, data = fut.result()
            temp_res[opp][lbl] = data
            print(
                f"  [temp] {opp:15s} {lbl:6s} | W-D-L {data['wins']:2d}-{data['draws']:2d}-{data['losses']:2d} "
                f"| Kill {data['kill_pct']:5.1f}% Death {data['death_pct']:5.1f}% | K/D {data['kd']:4.2f} | S_B {data['s_b']:.4f}",
                flush=True,
            )

    out = {
        "elapsed_sec": round(perf_counter() - t0, 1),
        "telemetry": telemetry_res,
        "temperature_ablation": temp_res,
    }
    out_path = DIAGNOSTICS / "deep_analysis_v19_vs_opponent_20261211.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_path} in {perf_counter() - t0:.1f}s")

    # Print crisp comparison tables
    for opp in OPPONENTS:
        d = telemetry_res[opp]
        v, o = d["v19_telemetry"], d["opp_telemetry"]
        print(f"\n==================== v19_hard (Red) vs {opp} (Blue) ====================")
        print(f"Record: {d['wins']}-{d['draws']}-{d['losses']} | Len={d['mean_len']} | "
              f"1st contact={d['first_contact_step']} | 1st v19 loss={d['first_v19_loss_step']} | 1st opp loss={d['first_opp_loss_step']}")
        print(f"{'Metric':36s} | {'v19_hard':>10s} | {opp:>14s}")
        print("-" * 68)
        for k in (
            "opening_advance_pct", "opening_stay_pct",
            "no_enemy_advance_pct", "no_enemy_retreat_pct", "no_enemy_stay_pct", "no_enemy_wasted_atk_pct",
            "vis_nonadj_close_gap_pct", "vis_nonadj_retreat_pct", "vis_nonadj_stay_pct", "vis_nonadj_wasted_atk_pct",
            "vis_healthy_close_pct", "vis_healthy_retreat_pct", "vis_wounded_close_pct", "vis_wounded_retreat_pct",
            "adj_attack_pct", "adj_hit_pct", "adj_aim_accuracy_pct", "adj_retreat_pct",
            "adj_wounded_atk_pct", "adj_wounded_retreat_pct",
            "focus_lowest_hp_pct", "kill_shot_pct",
            "multi_unit_attackers_per_target", "multi_unit_focus_2plus_pct", "multi_unit_focus_3plus_pct",
            "mean_local_allies_in_combat", "mean_local_enemies_in_combat", "local_lanchester_ratio",
            "outnumbered_combat_pct", "advantage_combat_pct", "mean_local_allies_overall",
            "on_green_zone_pct", "on_red_zone_pct", "wounded_on_green_pct", "wounded_on_red_pct",
        ):
            print(f"{k:36s} | {str(v[k]):>10s} | {str(o[k]):>14s}")
        print("\nTimeline (alive & HP & centroid_x & spread & engaged):")
        print(f"{'Step':>4s} | {'v19_alv':>7s} {'opp_alv':>7s} | {'v19_hp':>6s} {'opp_hp':>6s} | "
              f"{'v19_x':>5s} {'opp_x':>5s} | {'v19_sd':>6s} {'opp_sd':>6s} | {'v19_eng':>7s} {'opp_eng':>7s}")
        for t in (0, 10, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300, 500):
            r = d["timeline"][str(t)]
            print(
                f"{t:4d} | {r['red_alive']:7.1f} {r['blue_alive']:7.1f} | "
                f"{r['red_hp']:6.1f} {r['blue_hp']:6.1f} | "
                f"{str(r['red_x']):>5s} {str(r['blue_x']):>5s} | "
                f"{str(r['red_std']):>6s} {str(r['blue_std']):>6s} | "
                f"{r['red_engaged']:7.1f} {r['blue_engaged']:7.1f}"
            )


if __name__ == "__main__":
    main()
