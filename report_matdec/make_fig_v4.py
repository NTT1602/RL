"""Fig. v4: H7 and hedgehog episode length of every simulated Hard run (Kaggle budget, 840 iterations),
from bz_work/kaggle_sim/<run>/eval.json (seed 64M, 20 episodes per opponent, sampled policy)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIM = os.environ.get("SIM", r"C:\Users\admin\bz_work\kaggle_sim")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs")
C0, INK, INK2, GRID = "#257de0", "#1f1f1f", "#5c5c5c", "#e3e3e3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.02})
H = ["aggr@0.1", "teacher", "commander", "crescent", "lanchester", "hedgehog", "zoneeco"]
V = [("v2", ["final_o0", "final_o1000", "final_o2000", "final+snaps_o0", "final+snaps_o2000"]),
     ("cmd_sched", ["cmd_sched_o0", "cmd_sched_o1000"]),
     ("+ap", ["cmd_sched+ap_o0", "cmd_sched+ap_o1000"]),
     ("+eng", ["cmd_sched+eng_o0", "cmd_sched+eng_o1000"]),
     ("+eng0.03", ["cmd_sched+eng0.03_o0", "cmd_sched+eng0.03_o1000"]),
     ("+still", ["cmd_sched+still_o0", "cmd_sched+still_o1000"]),
     ("+adv", ["cmd_sched+adv_o0", "cmd_sched+adv_o1000"]),
     ("v4 notebook", ["v4nb_o0", "v4nb_o1000"]),
     ("+adv2", ["cmd_sched+adv2_o0", "cmd_sched+adv2_o1000"])]
rows = []
for name, runs in V:
    d = [json.load(open(os.path.join(SIM, r, "eval.json"))) for r in runs]
    rows.append((name, [np.mean([x[f"hard|{h}"]["term"] for h in H]) for x in d],
                 [x["hard|hedgehog"]["length"] for x in d]))
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
y = np.arange(len(rows))[::-1]
for ax, k, lab in ((axs[0], 1, "H7 (TB term gặp 7 heuristic)"), (axs[1], 2, "Độ dài ván gặp hedgehog (bước)")):
    for yi, r in zip(y, rows):
        ax.scatter(r[k], [yi] * len(r[k]), s=18, color=C0, edgecolor="white", linewidth=0.6, zorder=3)
        ax.plot([np.mean(r[k])] * 2, [yi - 0.3, yi + 0.3], color=INK, lw=1.2, zorder=4)
    ax.set_xlabel(lab); ax.grid(axis="y", visible=False)
axs[0].set_yticks(y); axs[0].set_yticklabels([r[0] for r in rows])
axs[0].set_xlim(0.35, 1.0)
axs[1].axvline(150, color=INK2, ls="--", lw=0.8); axs[1].set_xlim(0, 520)
axs[1].text(155, y[-1] - 0.45, "ngưỡng 150 bước", color=INK2, fontsize=7, va="center")
fig.text(0.0, -0.10, "Mỗi chấm là một run (840 vòng, seed 64M, 20 ván/đối thủ); vạch đen là trung bình. "
         "Các biến thể '+...' đều chạy trên cmd_sched.", fontsize=6.5, color=INK2)
fig.savefig(os.path.join(OUT, "fig_v4.pdf")); fig.savefig(os.path.join(OUT, "fig_v4.png"), dpi=200)
for r in rows: print(f"{r[0]:12s} H7 {np.mean(r[1]):.3f} hh {np.mean(r[2]):.0f}")
