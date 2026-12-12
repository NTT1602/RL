"""Summarise the trick runs -> <runs>/summary.json, <runs>/combo.json and ../RESULTS.md.

Selection for the combo uses only the held-out ladder score (Random, aggressive heuristic at 50/20/10%
noise); the base-policy column is reported but never used to choose anything.

    MARGIN=0.02 python aggregate.py <runs_dir>
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
LADDER = ["random", "aggr@0.5", "aggr@0.2", "aggr@0.1"]
MARGIN = float(os.environ.get("MARGIN", "0.02"))

DESC = {
    "baseline": "MAT-Dec cơ bản (không trick)",
    "critic_sub": "critic chỉ học 1/4 minibatch",
    "state_token": "thêm token trạng thái toàn cục cho critic",
    "valuenorm": "chuẩn hoá giá trị (ValueNorm của MAPPO)",
    "epochs8": "8 epoch PPO thay vì 4",
    "lr_x3": "learning rate x3",
    "all_agents": "actor học trên 100% quân (thay vì 25%)",
    "time_penalty": "phạt thời gian 0.005/bước",
    "team_reward": "reward = 50% cá nhân + 50% trung bình đội",
    "entropy_decay": "hệ số entropy giảm tuyến tính 0.01 → 0",
    "self_play": "đối thủ: Random + bản sao của chính mình",
    "curriculum": "đối thủ: heuristic, nhiễu giảm dần khi thắng",
    "combo": "ghép các trick tốt ở giai đoạn 1",
}
DESC2 = {
    "baseline": "combo vòng 1 (team_mix 0.5, time_coef 0.005, critic_every 4)",
    "critic_every8": "critic chỉ học 1/8 minibatch",
    "small_critic": "critic nhỏ: d_model 32, 1 lớp attention",
    "epochs2": "2 epoch PPO thay vì 4",
    "valuenorm_slow": "ValueNorm với beta 0.999",
    "team_mix1": "reward = 100% trung bình đội",
    "time_x2": "phạt thời gian 0.01/bước",
    "mixed_opp": "đối thủ cố định: Random + aggr@0.5 + aggr@0.2",
    "anchored_self_play": "mixed_opp + bản sao của mình từ phút 10",
    "curriculum_fast": "curriculum nhanh: ngưỡng 0.6, cửa sổ 8, bước 0.2",
    "lam_0.9": "GAE lambda 0.9",
    "combo": "ghép các trick tốt ở giai đoạn 1 của vòng 2",
}
DESC3 = {
    "baseline": "combo vòng 1 (team_mix 0.5, time_coef 0.005, critic_every 4)",
    "lr_anneal": "learning rate giảm tuyến tính về 0",
    "kl_adaptive_lr": "lr actor tự chỉnh theo KL (mục tiêu 0.016, tối đa ×5)",
    "clip_0.3": "PPO clip 0.3 (thay vì 0.2)",
    "dual_clip": "dual-clip PPO, c = 3",
    "ent_0.003": "hệ số entropy 0.003 (thay vì 0.01)",
    "orth_init": "khởi tạo trực giao (gain √2) cho trunk",
    "no_value_clip": "bỏ value clipping",
    "huber_v": "loss critic Huber (δ = 1)",
    "gamma_0.99": "γ = 0.99 (thay vì 0.98)",
    "timeout_bootstrap": "hết giờ không phải trạng thái cuối: bootstrap bằng V",
    "mb64": "minibatch 64 env-step (thay vì 32)",
    "agent_frac_0.125": "actor học trên 12.5% quân (thay vì 25%)",
    "rollout_32": "rollout 32 bước (thay vì 64)",
    "timeout_pen": "phạt 0.5 cho mỗi quân còn sống khi hết giờ",
    "team_mix_0.25": "reward = 75% cá nhân + 25% đội",
    "team_mix_0.75": "reward = 25% cá nhân + 75% đội",
    "approach_x2": "hệ số shaping tiến lại gần địch × 2 (0.1)",
    "late_mixed": "Random 10 phút đầu, sau đó Random + aggr@0.5 + aggr@0.2",
    "random_hold": "đối thủ: Random + hàng phòng thủ đứng yên (hold@0.2)",
    "combo": "ghép các trick qua được bước xác nhận",
}
ROUND = int(os.environ.get("ROUND", "1"))
DESC = {1: DESC, 2: DESC2, 3: DESC3}[ROUND]
SCREEN_SEEDS = [int(s) for s in os.environ.get("SEEDS", "1,2,3,4").split(",")]
CONFIRM_SEEDS = [int(s) for s in os.environ.get("CONFIRM_SEEDS", "5,6,7,8").split(",")]
CONFIRM_K = int(os.environ.get("CONFIRM_K", "3"))


def ladder_on(r, seeds):
    return [r["ladder_by_seed"][s] for s in seeds if s in r["ladder_by_seed"]]


def delta_se(a, b):
    if not a or not b:
        return None, None
    d = float(np.mean(a) - np.mean(b))
    se = float(np.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b))) if len(a) > 1 and len(b) > 1 else None
    return d, se


def ms(v):
    return (float(np.mean(v)), float(np.std(v))) if v else None


def tail_mean(hist, key, n=3):
    vals = [x[key] for x in hist if x.get(key) is not None and x[key] == x[key]]
    return float(np.mean(vals[-n:])) if vals else None


def collect(runs):
    rows = {}
    for d in sorted(glob.glob(os.path.join(runs, "*_s*"))):
        hp, ep = os.path.join(d, "history.json"), os.path.join(d, "eval.json")
        if not (os.path.isdir(d) and os.path.exists(hp)):
            continue
        h = json.load(open(hp))
        trick = str(h["rung"])
        r = rows.setdefault(trick, dict(trick=trick, flags=h["flags"], seeds=[], ladder=[], aggr01=[], base=[],
                                        base_win=[], base_len=[], env_steps=[], iters=[], iter_sec=[], collect=[],
                                        update=[], entropy=[], ev=[], kl=[], clipfrac=[], extra=[],
                                        ladder_by_seed={}))
        hist = h["history"]
        r["seeds"].append(h["seed"])
        r["env_steps"].append(h["env_steps"])
        r["iters"].append(len(hist))
        for key, col in (("iter_sec", "iter_sec"), ("collect_sec", "collect"), ("update_sec", "update")):
            r[col].append(float(np.mean([x[key] for x in hist])))
        r["entropy"].append(tail_mean(hist, "entropy"))
        r["ev"].append(tail_mean(hist, "explained_var"))
        r["kl"].append(float(np.mean([x["kl"] for x in hist])))
        r["clipfrac"].append(float(np.mean([x["clipfrac"] for x in hist])))
        if h.get("league") and isinstance(h["league"], dict) and "noise" in h["league"]:
            r["extra"].append(f"noise cuối {h['league']['noise']:.1f}")
        if h.get("league") and isinstance(h["league"], dict) and h["league"].get("switched_at_min") is not None:
            r["extra"].append(f"đổi đối thủ phút {h['league']['switched_at_min']:.1f}")
        if "lr_actor" in hist[-1] and h["flags"].get("kl_target"):
            r["extra"].append(f"lr actor cuối {hist[-1]['lr_actor']:.1e}")
        if os.path.exists(ep):
            lad = json.load(open(ep))["ladder"]
            r["ladder"].append(float(np.mean([lad[o]["term"] for o in LADDER])))
            r["ladder_by_seed"][h["seed"]] = r["ladder"][-1]
            r["aggr01"].append(lad["aggr@0.1"]["term"])
            r["base"].append(lad["base"]["term"])
            r["base_win"].append(lad["base"]["win"])
            r["base_len"].append(lad["base"]["len_median"])
    return rows


def select_confirm(rows):
    """Round 3: the CONFIRM_K best tricks of the screen (ladder delta > 0 on the screening seeds)."""
    from matdec_tricks import ACTIVE as TRICKS
    b = rows.get("baseline")
    if not b or not ladder_on(b, SCREEN_SEEDS):
        return dict(tricks=[], deltas={}, reason="no baseline results")
    delta = {t: delta_se(ladder_on(r, SCREEN_SEEDS), ladder_on(b, SCREEN_SEEDS))[0]
             for t, r in rows.items() if t in TRICKS and t != "baseline" and ladder_on(r, SCREEN_SEEDS)}
    best = [t for t, d in sorted(delta.items(), key=lambda kv: -kv[1]) if d > 0][:CONFIRM_K]
    return dict(tricks=best, deltas=delta, seeds=CONFIRM_SEEDS,
                reason=f"the {CONFIRM_K} best screening deltas > 0, re-run with the baseline on fresh seeds")


def confirm_table(rows, conf):
    b = rows.get("baseline")
    out = {}
    for t in conf["tricks"]:
        r = rows.get(t)
        if not r or not b:
            continue
        out[t] = dict(screen=delta_se(ladder_on(r, SCREEN_SEEDS), ladder_on(b, SCREEN_SEEDS)),
                      fresh=delta_se(ladder_on(r, CONFIRM_SEEDS), ladder_on(b, CONFIRM_SEEDS)),
                      pooled=delta_se(ladder_on(r, SCREEN_SEEDS + CONFIRM_SEEDS), ladder_on(b, SCREEN_SEEDS + CONFIRM_SEEDS)),
                      n_fresh=len(ladder_on(r, CONFIRM_SEEDS)))
    return out


def select_combo_confirmed(rows, conf):
    """Round 3: confirmed tricks only (delta > 0 on the screening AND on the fresh seeds), best pooled first,
    at most one per exclusive group. None while the confirmation runs are not all evaluated."""
    from matdec_tricks import ACTIVE as TRICKS, ACTIVE_EXCLUSIVE as EXCLUSIVE
    if not conf["tricks"]:
        return dict(tricks=[], overrides={}, reason="no trick beat the baseline on the screening seeds")
    tab = confirm_table(rows, conf)
    b_fresh = ladder_on(rows["baseline"], CONFIRM_SEEDS)
    if len(b_fresh) < len(CONFIRM_SEEDS) or any(tab.get(t, {}).get("n_fresh", 0) < len(CONFIRM_SEEDS) for t in conf["tricks"]):
        return None
    ok = [t for t in sorted(tab, key=lambda t: -tab[t]["pooled"][0]) if tab[t]["screen"][0] > 0 and tab[t]["fresh"][0] > 0]
    chosen = []
    for t in ok:
        if not any(t in g and any(c in g for c in chosen) for g in EXCLUSIVE):
            chosen.append(t)
    ov = {}
    for t in chosen:
        ov.update(TRICKS[t])
    return dict(tricks=chosen, overrides=ov, confirm={t: {k: v for k, v in d.items()} for t, d in tab.items()},
                reason="delta > 0 on the screening seeds and on fresh seeds, best pooled first, one per exclusive group"
                if chosen else "no trick stayed better than the baseline on the fresh seeds")


def select_combo(rows):
    from matdec_tricks import ACTIVE as TRICKS, ACTIVE_EXCLUSIVE as EXCLUSIVE
    b = rows.get("baseline")
    if not b or not b["ladder"]:
        return dict(tricks=[], overrides={}, reason="no baseline results")
    base = np.mean(b["ladder"])
    delta = {t: float(np.mean(r["ladder"]) - base) for t, r in rows.items()
             if t in TRICKS and t != "baseline" and r["ladder"]}
    good = [t for t, d in sorted(delta.items(), key=lambda kv: -kv[1]) if d >= MARGIN]
    if len(good) < 2:
        good = [t for t, d in sorted(delta.items(), key=lambda kv: -kv[1]) if d > 0][:2]
    chosen = []
    for t in good:                                   # best first; drop a trick whose group is already taken
        if not any(t in g and any(c in g for c in chosen) for g in EXCLUSIVE):
            chosen.append(t)
    ov = {}
    for t in chosen:
        ov.update(TRICKS[t])
    return dict(tricks=chosen, overrides=ov, deltas=delta, margin=MARGIN,
                reason=f"ladder delta >= {MARGIN} (or the best two positive), one per exclusive group")


def fmt(x, nd=3):
    return "–" if x is None else f"{x[0]:.{nd}f} ± {x[1]:.{nd - 1}f}"


def main(runs):
    rows = collect(runs)
    conf = None
    if ROUND >= 3:
        cpath = os.path.join(runs, "confirm.json")
        if os.path.exists(cpath) and os.path.exists(os.path.join(runs, f"baseline_s{CONFIRM_SEEDS[0]}")):
            conf = json.load(open(cpath))                  # frozen once the confirmation runs have started
        else:
            conf = select_confirm(rows)
            json.dump(conf, open(cpath, "w"), indent=1)
        combo = select_combo_confirmed(rows, conf)         # None while the confirmation is not finished
    else:
        combo = select_combo(rows)
    cj = os.path.join(runs, "combo.json")
    if os.path.exists(os.path.join(runs, "combo_s1")) and os.path.exists(cj):   # frozen once stage 2 started
        combo = json.load(open(cj))
    elif combo is not None:
        json.dump(combo, open(cj, "w"), indent=1)
    combo = combo or dict(tricks=[], overrides={}, reason="đang chờ bước xác nhận")
    b = rows.get("baseline")
    b_l = b["ladder"] if b else []
    out, lines = [], []
    order = ["baseline"] + sorted([t for t in rows if t not in ("baseline", "combo")],
                                  key=lambda t: -np.mean(rows[t]["ladder"]) if rows[t]["ladder"] else 0) \
        + (["combo"] if "combo" in rows else [])
    for t in order:
        r = rows[t]
        d = se = None
        if b_l and r["ladder"] and t != "baseline":
            if ROUND >= 3 and t != "combo":                # same seeds for everyone: the screening seeds
                d, se = delta_se(ladder_on(r, SCREEN_SEEDS), ladder_on(b, SCREEN_SEEDS))
            else:
                d, se = delta_se(r["ladder"], b_l)
        s = dict(trick=t, n=len(r["seeds"]), ladder=ms(r["ladder"]), delta=d, delta_se=se, aggr01=ms(r["aggr01"]),
                 base=ms(r["base"]), base_win=ms(r["base_win"]), base_len=ms(r["base_len"]),
                 env_steps=ms(r["env_steps"]), iters=ms(r["iters"]), iter_sec=ms(r["iter_sec"]),
                 collect=ms(r["collect"]), update=ms(r["update"]), entropy=ms([x for x in r["entropy"] if x is not None]),
                 ev=ms([x for x in r["ev"] if x is not None]), kl=ms(r["kl"]), clipfrac=ms(r["clipfrac"]),
                 per_seed_ladder=[round(x, 3) for x in r["ladder"]], per_seed_base=[round(x, 3) for x in r["base"]],
                 extra=r["extra"])
        out.append(s)
    json.dump(out, open(os.path.join(runs, "summary.json"), "w"), indent=1)

    L = lines.append
    rnd = int(os.environ.get("ROUND", "1"))
    L("# Kết quả thí nghiệm trick cho MAT-Dec" + (f" — vòng {rnd}" if rnd > 1 else ""))
    L("")
    L(f"_Tự sinh bởi `aggregate.py` lúc {time.strftime('%Y-%m-%d %H:%M')} (giờ container, UTC). "
      "Cách đọc và mô tả từng trick: xem README.md._")
    L("")
    L("Mỗi trick bật **một mình** trên " + ("MAT-Dec cơ bản" if rnd == 1 else "baseline của vòng (xem dòng baseline)") + ", 20 phút CPU mỗi run (3 run song song), đánh giá 16 ván/đối thủ "
      "trên seed riêng. **Thang** = trung bình điểm S_B gặp Random, aggr@0.5, aggr@0.2, aggr@0.1. "
      "**Δ** = thang của trick − thang baseline; **SE** là sai số chuẩn của Δ — |Δ| < 2·SE thì chưa kết luận được. "
      "Cột **base** chỉ để báo cáo, không dùng để chọn."
      + (f" Ở vòng này Δ luôn so trên cùng seed sàng lọc {SCREEN_SEEDS} (combo: mọi seed); cột thang và n gồm cả seed xác nhận."
         if rnd >= 3 else ""))
    L("")
    L("| trick | mô tả | n | thang | Δ (SE) | aggr@0.1 | base | thắng base | env steps | vòng | s/vòng (thu thập / cập nhật) |")
    L("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in out:
        dd = "–" if s["delta"] is None else f"{s['delta']:+.3f}" + (f" ({s['delta_se']:.3f})" if s["delta_se"] else "")
        L(f"| {s['trick']} | {DESC.get(s['trick'], '')} | {s['n']} | {fmt(s['ladder'])} | {dd} | {fmt(s['aggr01'])} | "
          f"{fmt(s['base'])} | {fmt(s['base_win'], 2)} | {s['env_steps'][0]:.0f} | {s['iters'][0]:.0f} | "
          f"{s['iter_sec'][0]:.0f} ({s['collect'][0]:.0f} / {s['update'][0]:.0f}) |")
    L("")
    L("## Chẩn đoán hội tụ (3 vòng cuối)")
    L("")
    L("Entropy ban đầu ≈ 2.4 (gần đều trên ~11 hành động hợp lệ). EV = explained variance của critic (1 = hoàn hảo). "
      "KL và clipfrac là trung bình mỗi vòng PPO; KL rất nhỏ (< 0.01) nghĩa là bước cập nhật còn dè dặt.")
    L("")
    L("| trick | entropy cuối | EV cuối | KL TB | clipfrac TB | thang từng seed | base từng seed | ghi chú |")
    L("|---|---|---|---|---|---|---|---|")
    for s in out:
        L(f"| {s['trick']} | {fmt(s['entropy'], 2)} | {fmt(s['ev'], 2)} | {fmt(s['kl'], 4)} | {fmt(s['clipfrac'], 2)} | "
          f"{s['per_seed_ladder']} | {s['per_seed_base']} | {'; '.join(s['extra'])} |")
    L("")
    if conf is not None:
        L("## Xác nhận trên seed mới (chống winner's curse)")
        L("")
        L(f"Chọn {CONFIRM_K} trick có Δ dương lớn nhất ở bước sàng lọc (seed {SCREEN_SEEDS}), rồi chạy lại chúng "
          f"**cùng baseline** trên seed {CONFIRM_SEEDS}. Chọn trick tốt nhất trong ~19 trick bằng 4 seed thì gần như "
          "chắc chắn chọn trúng một trick gặp may, nên Δ trên seed mới mới là ước lượng không thiên lệch. "
          "Chỉ những trick có Δ > 0 trên **cả** seed sàng lọc lẫn seed mới mới được đưa vào ghép.")
        L("")
        if not conf["tricks"]:
            L(f"Không có trick nào để xác nhận: {conf.get('reason', '')}.")
        else:
            L("| trick | Δ sàng lọc (SE) | Δ seed mới (SE) | Δ gộp (SE) |")
            L("|---|---|---|---|")
            f2 = lambda x: "–" if x[0] is None else f"{x[0]:+.3f}" + (f" ({x[1]:.3f})" if x[1] else "")
            for t, d in confirm_table(rows, conf).items():
                L(f"| {t} | {f2(d['screen'])} | {f2(d['fresh']) if d['n_fresh'] else 'chưa chạy'} | {f2(d['pooled'])} |")
        L("")
    L("## Ghép trick (giai đoạn 2)")
    L("")
    if combo.get("tricks"):
        L(f"Đã chọn: **{', '.join(combo['tricks'])}** — quy tắc: {combo.get('reason', '')}.")
        L(f"Cấu hình ghép: `{json.dumps(combo['overrides'])}`.")
        if "combo" not in rows:
            L("")
            L("_Giai đoạn 2 chưa chạy xong._")
        else:
            L("")
            L("Lưu ý: combo được chọn dựa trên chính các seed đánh giá này, nên điểm của nó hơi lạc quan "
              "(winner's curse). Muốn chắc thì đánh giá lại trên seed khác.")
    else:
        L(f"Không ghép: {combo.get('reason', 'không có trick nào cải thiện')}.")
    open(os.path.join(os.path.dirname(os.path.abspath(runs)), "RESULTS.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
