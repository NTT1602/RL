"""Round 4 (long runs): learning-curve tables + figure from eval_t*.json / eval.json / history.json.

    python aggregate4.py <runs_dir>     -> <runs_dir>/../RESULTS.md and <runs_dir>/../curves.png
"""
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from matdec_tricks import TRICKS4  # noqa: E402

LADDER = ("random", "aggr@0.5", "aggr@0.2", "aggr@0.1")
DESC4 = {
    "baseline": "combo vòng 1 (team_mix 0.5, time_coef 0.005, critic_every 4)",
    "lr_anneal": "LR giảm tuyến tính về 0 trong 180 phút",
    "late_mixed60": "Random 60 phút đầu, sau đó Random + aggr@0.5 + aggr@0.2",
    "late_self60": "Random 60 phút đầu, sau đó Random + bản sao của chính mình (mỗi 10 phút, giữ 6)",
    "big_actor": "actor gấp đôi (64 kênh, hidden 256)",
}
COLORS = {"baseline": "#257de0", "lr_anneal": "#f47230", "late_mixed60": "#00b894",   # reference palette,
          "late_self60": "#f2a600", "big_actor": "#ee7fac"}                            # slots 1-5 in order
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def ladder_of(res):
    return float(np.mean([res[k]["term"] for k in LADDER]))


def collect(runs_dir):
    runs = {}
    for d in sorted(os.listdir(runs_dir)):
        rd = os.path.join(runs_dir, d)
        if not os.path.isdir(rd) or "_s" not in d:
            continue
        cfg, seed = d.rsplit("_s", 1)
        r = dict(cfg=cfg, seed=int(seed), points={}, hist=None)
        for f in os.listdir(rd):
            m = re.fullmatch(r"eval_t([\d.]+)\.json", f)
            if m or f == "eval.json":
                e = json.load(open(os.path.join(rd, f)))
                key = float(m.group(1)) if m else "final"
                r["points"][key] = dict(minutes=e["ckpt"]["minutes"], ladder=ladder_of(e["ladder"]),
                                        a01=e["ladder"]["aggr@0.1"]["term"], base=e["ladder"]["base"]["term"],
                                        base_win=e["ladder"]["base"]["win"], len_base=e["ladder"]["base"]["len_median"])
        hp = os.path.join(rd, "history.json")
        if os.path.exists(hp):
            r["hist"] = json.load(open(hp))
        runs[d] = r
    return runs


def ms(vals, nd=3):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "–"
    if len(vals) == 1:
        return f"{vals[0]:.{nd}f}"
    return f"{np.mean(vals):.{nd}f} ± {np.std(vals, ddof=1):.{max(nd - 1, 2)}f}"


def se_delta(a, b):
    if len(a) < 2 or len(b) < 2:
        return None
    return float(np.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b)))


def hist_at(h, minutes, key, window=3):
    """mean of a history metric over the `window` iterations closest to `minutes`."""
    rows = h["history"]
    if not rows:
        return None
    i = int(np.argmin([abs(x["minutes"] - minutes) for x in rows]))
    vals = [x[key] for x in rows[max(0, i - window + 1): i + 1] if x.get(key) is not None]
    return float(np.mean(vals)) if vals else None


def figure(runs, configs, keys, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("ladder", "Thang (Random, aggr@0.5/0.2/0.1)"), ("a01", "aggr@0.1"), ("base", "Gặp base (chỉ báo cáo)"),
              ("entropy", "Entropy policy (lúc train)"), ("explained_var", "EV của critic (lúc train)"),
              ("term40", "Điểm S_B 40 ván gần nhất (đối thủ lúc train)")]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), dpi=110)
    for ax, (key, title) in zip(axes.flat, panels):
        for c in configs:
            col = COLORS.get(c, "#666666")
            cr = [r for r in runs.values() if r["cfg"] == c]
            if key in ("ladder", "a01", "base"):
                lines = []
                for r in cr:
                    pts = sorted((p["minutes"], p[key]) for p in r["points"].values())
                    if pts:
                        x, y = zip(*pts)
                        ax.plot(x, y, color=col, lw=1, alpha=0.3)
                        lines.append(pts)
                # mean over seeds at each target (runs share the targets)
                xs, ys = [], []
                for k in keys:
                    vals = [r["points"][k] for r in cr if k in r["points"]]
                    if vals:
                        xs.append(np.mean([v["minutes"] for v in vals]))
                        ys.append(np.mean([v[key] for v in vals]))
                ax.plot(xs, ys, color=col, lw=2, marker="o", ms=5, label=f"{c} (n={len(cr)})")
            else:
                for i, r in enumerate(cr):
                    if not r["hist"]:
                        continue
                    rows = [x for x in r["hist"]["history"] if x.get(key) is not None]
                    x = np.array([q["minutes"] for q in rows])
                    y = np.array([q[key] for q in rows], dtype=float)
                    if len(y) >= 9:   # running mean over 9 iterations, the raw per-iteration values are noisy
                        y = np.convolve(y, np.ones(9) / 9, mode="valid")
                        x = x[4:-4]
                    ax.plot(x, y, color=col, lw=1.2, alpha=0.8, label=c if i == 0 else None)
        if key == "explained_var":
            ax.set_ylim(-0.2, 1.0)      # the first iterations are far below 0 and would squash the rest
        for v in (20, 60):
            ax.axvline(v, color=TEXT2, lw=0.8, ls=":")
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("phút", fontsize=9, color=TEXT2)
        ax.grid(True, color=GRID, lw=0.6)
        ax.tick_params(colors=TEXT2, labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#bbbbbb")
    axes.flat[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("MAT-Dec, vòng 4: đường học khi chạy dài (đường mảnh: từng seed; chấm: trung bình; vạch chấm: 20 và 60 phút)",
                 fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(runs_dir):
    runs = collect(runs_dir)
    configs = [c for c in TRICKS4 if any(r["cfg"] == c for r in runs.values())]
    targets = sorted({k for r in runs.values() for k in r["points"] if k != "final"})
    keys = targets + ["final"]
    head = [f"{k:g} ph" for k in targets] + ["cuối"]
    by = {c: [r for r in runs.values() if r["cfg"] == c] for c in configs}
    out = [f"# Kết quả MAT-Dec — vòng 4: chạy dài, đường học", "",
           f"_Tự sinh bởi `aggregate4.py` lúc {time.strftime('%Y-%m-%d %H:%M')} (giờ container, UTC). Thiết kế và dự đoán: "
           "[ROUND4.md](../ROUND4.md)._", "",
           "Mỗi run train 180 phút CPU (3 run song song, cùng lúc một tiến trình đánh giá chạy nền), lưu checkpoint "
           "mỗi 5 phút. Checkpoint đầu tiên sau mỗi mốc thời gian được đánh giá 16 ván/đối thủ trên seed riêng "
           "(cùng giao thức vòng 1–3). **Thang** = trung bình S_B gặp Random, aggr@0.5, aggr@0.2, aggr@0.1. "
           "Cột base chỉ để báo cáo. Giá trị là trung bình ± độ lệch chuẩn giữa các seed.", "",
           "![đường học](curves.png)", ""]

    def table(title, key, note=""):
        out.extend([f"## {title}", ""] + ([note, ""] if note else []))
        out.append("| cấu hình | n | " + " | ".join(head) + " |")
        out.append("|---|---|" + "---|" * len(head))
        for c in configs:
            cells = [ms([r["points"][k][key] for r in by[c] if k in r["points"]]) for k in keys]
            out.append(f"| {c} | {len(by[c])} | " + " | ".join(cells) + " |")
        out.append("")

    table("Thang theo thời gian", "ladder")
    table("aggr@0.1 theo thời gian", "a01", "Bậc khó nhất của thang, cũng là chỗ còn dư địa.")
    table("Gặp base theo thời gian (chỉ báo cáo)", "base")

    # convergence: paired (same run) change between a checkpoint and the final one
    out.extend(["## Đã hội tụ chưa?", "",
                "Thay đổi của thang từ một mốc đến checkpoint cuối, **trong cùng run** (ghép cặp theo seed), trung bình "
                "(SE). Gần 0 nghĩa là đường học đã phẳng từ mốc đó.", "",
                "| cấu hình | 20 ph → cuối | 60 ph → cuối | 90 ph → cuối | 120 ph → cuối | 150 ph → cuối |", "|---|---|---|---|---|---|"])
    for c in configs:
        cells = []
        for t in (20.0, 60.0, 90.0, 120.0, 150.0):
            d = [r["points"]["final"]["ladder"] - r["points"][t]["ladder"] for r in by[c]
                 if t in r["points"] and "final" in r["points"]]
            cells.append("–" if not d else (f"{np.mean(d):+.3f}" + (f" ({np.std(d, ddof=1) / np.sqrt(len(d)):.3f})" if len(d) > 1 else "")))
        out.append(f"| {c} | " + " | ".join(cells) + " |")
    out.append("")

    # final comparison
    out.extend(["## Checkpoint cuối so với baseline", "",
                "| cấu hình | mô tả | n | thang | Δ (SE) | aggr@0.1 | base | thắng base | env steps | vòng PPO | s/vòng |",
                "|---|---|---|---|---|---|---|---|---|---|---|"])
    bl = [r["points"]["final"]["ladder"] for r in by.get("baseline", []) if "final" in r["points"]]
    for c in configs:
        fin = [r["points"]["final"] for r in by[c] if "final" in r["points"]]
        lad = [p["ladder"] for p in fin]
        hs = [r["hist"] for r in by[c] if r["hist"]]
        if c == "baseline" or not lad or not bl:
            dl = "–"
        else:
            se = se_delta(lad, bl)
            dl = f"{np.mean(lad) - np.mean(bl):+.3f}" + (f" ({se:.3f})" if se is not None else "")
        its = [h["iterations"] for h in hs]
        sec = [np.mean([x["iter_sec"] for x in h["history"]]) for h in hs if h["history"]]
        steps = f"{int(np.mean([h['env_steps'] for h in hs]))}" if hs else "–"
        n_it = f"{int(np.mean(its))}" if its else "–"
        s_it = f"{np.mean(sec):.0f}" if sec else "–"
        out.append(f"| {c} | {DESC4.get(c, '')} | {len(fin)} | {ms(lad)} | {dl} | {ms([p['a01'] for p in fin])} | "
                   f"{ms([p['base'] for p in fin])} | {ms([p['base_win'] for p in fin], 2)} | {steps} | {n_it} | {s_it} |")
    out.append("")

    # training-side diagnostics over time
    out.extend(["## Chẩn đoán lúc train", "",
                "Trung bình 3 vòng PPO quanh mỗi mốc. term40 = điểm S_B 40 ván gần nhất gặp **đối thủ lúc train** "
                "(với late_* sau phút 60 là đối thủ khó hơn, nên không so trực tiếp với baseline được).", "",
                "| cấu hình | chỉ số | 20 ph | 60 ph | 120 ph | cuối |", "|---|---|---|---|---|---|"])
    for c in configs:
        hs = [r["hist"] for r in by[c] if r["hist"]]
        if not hs:
            continue
        for key, name in (("entropy", "entropy"), ("explained_var", "EV"), ("kl", "KL"), ("term40", "term40")):
            cells = []
            for t in (20, 60, 120, None):
                vals = [hist_at(h, h["history"][-1]["minutes"] if t is None else t, key) for h in hs]
                cells.append(ms(vals, 4 if key == "kl" else 3))
            out.append(f"| {c} | {name} | " + " | ".join(cells) + " |")
    out.append("")

    # every run
    out.extend(["## Từng run", "", "| run | " + " | ".join(head) + " | base cuối | vòng PPO |",
                "|---|" + "---|" * (len(head) + 2)])
    for name, r in sorted(runs.items(), key=lambda kv: (list(TRICKS4).index(kv[1]["cfg"]) if kv[1]["cfg"] in TRICKS4 else 99, kv[1]["seed"])):
        cells = [f"{r['points'][k]['ladder']:.3f}" if k in r["points"] else "–" for k in keys]
        fb = f"{r['points']['final']['base']:.3f}" if "final" in r["points"] else "–"
        out.append(f"| {name} | " + " | ".join(cells) + f" | {fb} | {r['hist']['iterations'] if r['hist'] else '–'} |")
    out.append("")

    parent = os.path.dirname(os.path.abspath(runs_dir))
    try:
        figure(runs, configs, keys, os.path.join(parent, "curves.png"))
    except Exception as e:  # noqa: BLE001 - the tables matter more than the figure
        out.append(f"_Không vẽ được đồ thị: {e!r}_")
    text = "\n".join(out) + "\n"
    open(os.path.join(parent, "RESULTS.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1])
