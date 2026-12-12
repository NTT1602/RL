"""Figures for the MAT-Dec report (KSE/IEEE format). Every number comes from files in this repo:
rl_ablation/summary.txt (ladder), matdec_tricks/round4/runs (180-min CPU runs), kaggle_sim/*/ (GPU sim, Kaggle budget)."""
import json, os, re, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))          # RL/RL
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
# validated categorical palette (dataviz reference), fixed order
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#7f7f7f"]
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e3e3e3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "lines.linewidth": 1.4, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf")); fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)
    plt.close(fig)


# ---------------- Fig. 2: pure-RL policy-gradient ladder (3 seeds x 20 min CPU)
rungs = ["PG0: actor-critic, đối thủ Random", "+ action mask", "+ league heuristic", "+ self-play",
         "+ reward S_B + phạt thời gian", "+ UPGO", "+ actor đối xứng", "+ kickstarting (imitation)"]
ladder = [0.024, 0.751, 0.629, 0.730, 0.582, 0.499, 0.525, 0.767]
ladder_sd = [0.00, 0.08, 0.03, 0.03, 0.11, 0.02, 0.12, 0.03]
base = [0.000, 0.915, 0.202, 0.687, 0.080, 0.056, 0.234, 0.777]
fig, ax = plt.subplots(figsize=(3.4, 2.5))
y = np.arange(len(rungs))[::-1]
ax.barh(y + 0.19, ladder, 0.36, xerr=ladder_sd, color=C[0], label="Thang heuristic (TB 4 đối thủ)",
        error_kw=dict(lw=0.8, capsize=1.5, ecolor=INK2))
ax.barh(y - 0.19, base, 0.36, color=C[1], label="Gặp base (chỉ báo cáo)")
ax.set_yticks(y); ax.set_yticklabels(rungs); ax.set_xlim(0, 1.0); ax.set_xlabel("Điểm S_B (term)")
ax.grid(axis="y", visible=False); ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7)
save(fig, "fig_ladder")

# ---------------- Fig. 3: phase transition
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3))
ax = axs[0]
for i, f in enumerate(sorted(glob.glob(f"{R}/matdec_tricks/round4/runs/baseline_s*/history.json"))):
    h = [a for a in json.load(open(f))["history"] if a.get("phase") == "rl"]
    e = np.array([a["entropy"] for a in h]); e = np.convolve(e, np.ones(5) / 5, "valid")
    ax.plot(np.arange(len(e)) + 5, e, color=C[0], lw=1.0, alpha=0.85, label="CPU, 180 phút (4 seed)" if i == 0 else None)
for i, r in enumerate(["final_o0", "final_o1000", "final_o2000"]):
    txt = open(f"{R}/kaggle_sim/{r}/train.log", encoding="utf-8").read()
    pts = [(int(a), float(b)) for a, b in re.findall(r"MAT-Dec hard\] it=(\d+) .*?ent=([\d.]+)", txt)]
    ax.plot(*zip(*pts), color=C[1], lw=1.0, alpha=0.85, label="GPU, ngân sách Kaggle (3 seed)" if i == 0 else None)
ax.axhline(1.0, color=INK2, ls="--", lw=0.8)
ax.text(830, 1.05, "ngưỡng gate = 1", ha="right", va="bottom", color=INK2, fontsize=7)
ax.set_xlim(0, 840); ax.set_ylim(0, 2.6); ax.set_xlabel("Vòng PPO"); ax.set_ylabel("Entropy của policy")
ax.set_title("(a) Bước nhảy pha theo số vòng cập nhật", fontsize=8); ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
ax = axs[1]
mins = [10, 20, 40, 60, 90, 120, 150]
for j, (cfg, lab) in enumerate([("baseline", "Chỉ Random (baseline)"), ("late_mixed60", "Thêm aggr@0.5/0.2 ở phút 60"),
                               ("late_self60", "Self-play ở phút 60")]):
    vals = []
    for m in mins:
        v = [json.load(open(f))["ladder"]["aggr@0.1"]["term"]
             for f in glob.glob(f"{R}/matdec_tricks/round4/runs/{cfg}_s*/eval_t{m}.json")]
        vals.append(np.mean(v) if v else np.nan)
    ax.plot(mins, vals, marker="o", ms=3, color=C[j], label=lab)
ax.axvline(60, color=INK2, ls=":", lw=0.8)
ax.set_xlabel("Phút train (CPU)"); ax.set_ylabel("Điểm gặp aggr@0.1"); ax.set_ylim(0, 1)
ax.set_title("(b) Thời điểm đưa đối thủ khó vào", fontsize=8); ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1)
save(fig, "fig_phase")

# ---------------- GPU-sim data
H = ["aggr@0.1", "teacher", "commander", "crescent", "lanchester", "hedgehog", "zoneeco"]
runs = {}
for f in glob.glob(f"{R}/kaggle_sim/*/eval.json"):
    r = os.path.basename(os.path.dirname(f)); d = json.load(open(f))
    if "hard|lanchester" in d:
        runs[r] = d
group = lambda v: sorted(r for r in runs if r.rsplit("_o", 1)[0] == v)
VAR = [("v1", "v1: chỉ Random"), ("strong_late", "strong_late"), ("no_attn", "− attention (critic)"),
       ("no_combo", "− combo1"), ("lr_anneal", "lr_anneal"), ("strong_gated", "strong_gated"),
       ("final", "v2 final"), ("no_mask", "− action mask"), ("big_actor", "big_actor"),
       ("pfsp_curr", "curriculum PFSP"), ("pfsp_passive", "PFSP + thụ động"),
       ("v3", "v3: thu thập async"), ("mixed_early", "mixed_early")]
VAR = [(v, l) for v, l in VAR if group(v)]
h7 = {v: [np.mean([runs[r]["hard|" + o]["term"] for o in H]) for r in group(v)] for v, _ in VAR}
json.dump({v: h7[v] for v, _ in VAR}, open(os.path.join(OUT, "h7.json"), "w"), indent=1)

# ---------------- Fig. 4: H7 per seed
fig, ax = plt.subplots(figsize=(3.4, 2.9))
order = sorted(VAR, key=lambda x: np.mean(h7[x[0]]))
for i, (v, lab) in enumerate(order):
    col = C[1] if v == "final" else C[0]
    ax.scatter(h7[v], [i] * len(h7[v]), s=14, color=col, zorder=3, edgecolor="white", linewidth=0.5)
    ax.plot([np.mean(h7[v])] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.2, zorder=4)
ax.axvline(np.mean(h7["final"]), color=C[1], ls="--", lw=0.8)
ax.set_yticks(range(len(order))); ax.set_yticklabels([l for _, l in order]); ax.grid(axis="y", visible=False)
ax.set_xlim(0, 1); ax.set_xlabel("H7 (chấm: từng seed; vạch: trung bình)")
save(fig, "fig_variants")

# ---------------- Fig. 5: per-opponent heatmap
SEL = [("v1", "v1: chỉ Random"), ("final", "v2 final"), ("strong_gated", "strong_gated"),
       ("mixed_early", "mixed_early"), ("pfsp_curr", "curriculum PFSP"),
       ("pfsp_passive", "PFSP + thụ động")]
OPPS = H + ["base"]
M = np.array([[np.mean([runs[r]["hard|" + o]["term"] for r in group(v)]) for o in OPPS] for v, _ in SEL])
fig, ax = plt.subplots(figsize=(3.4, 2.15))
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if M[i, j] > 0.6 else INK)
ax.set_xticks(range(len(OPPS))); ax.set_xticklabels(OPPS, rotation=35, ha="right")
ax.set_yticks(range(len(SEL))); ax.set_yticklabels([l for _, l in SEL]); ax.grid(False)
for s in ax.spines.values(): s.set_visible(False)
ax.axvline(len(H) - 0.5, color="white", lw=2)
save(fig, "fig_heatmap")
print("figs written; H7:", {v: [round(x, 3) for x in h7[v]] for v, _ in VAR})
