"""Summarize queue14 results vs key MAT-Dec baselines."""
import json
import os
import re
import numpy as np

H7 = ["aggr@0.1", "teacher", "commander", "crescent", "lanchester", "hedgehog", "zoneeco"]
RUNS = [
    "final_o0", "final_o1000", "final_o2000",
    "mixed_early_o0", "mixed_early_o1000", "mixed_early_o2000", "mixed_early_o3000",
    "cmd_sched_o0", "cmd_sched_o1000",
    "cmd_sched+adv_o0", "cmd_sched+adv_o1000",
    "v4nb_o0", "v4nb_o1000",
    "v5_bastion_o0", "v5_bastion_o1000",
    "v5_timeout_o0", "v5_timeout_o1000",
    "v5_mixed_cresc_o0", "v5_mixed_cresc_o1000",
]

hdr = (
    f"{'run':22s} | {'H7(s)':5s} {'H7(0)':5s} | {'rndL':4s} | "
    f"{'hh(s) w/L':9s} {'hh(0) w/L':9s} | {'cm(0)':5s} {'cr(0)':5s} {'la(0)':5s} {'ze(0)':5s} | "
    f"{'base(s) w/L':11s} {'base(0) w/L':11s}"
)
print(hdr)
print("-" * len(hdr))
for r in RUNS:
    p = f"/t/kaggle_sim/{r}/eval.json"
    if not os.path.exists(p):
        continue
    d = json.load(open(p))
    h7s = np.mean([d[f"hard|{k}"]["term"] for k in H7])
    has0 = f"hard0|{H7[0]}" in d
    h70 = np.mean([d[f"hard0|{k}"]["term"] for k in H7]) if has0 else float("nan")
    rndl = d["hard|random"]["length"]
    hhs = f"{int(round(100*d['hard|hedgehog']['win'])):3d}%/{d['hard|hedgehog']['length']:3.0f}"
    hh0 = f"{int(round(100*d['hard0|hedgehog']['win'])):3d}%/{d['hard0|hedgehog']['length']:3.0f}" if has0 else "n/a"
    cm0 = d["hard0|commander"]["term"] if has0 else d["hard|commander"]["term"]
    cr0 = d["hard0|crescent"]["term"] if has0 else d["hard|crescent"]["term"]
    la0 = d["hard0|lanchester"]["term"] if has0 else d["hard|lanchester"]["term"]
    ze0 = d["hard0|zoneeco"]["term"] if has0 else d["hard|zoneeco"]["term"]
    bs = f"{int(round(100*d['hard|base']['win'])):3d}%/{d['hard|base']['length']:3.0f}" if "hard|base" in d else "n/a"
    b0 = f"{int(round(100*d['hard0|base']['win'])):3d}%/{d['hard0|base']['length']:3.0f}" if "hard0|base" in d else "n/a"
    print(f"{r:22s} | {h7s:5.3f} {h70:5.3f} | {rndl:4.0f} | {hhs:9s} {hh0:9s} | {cm0:5.3f} {cr0:5.3f} {la0:5.3f} {ze0:5.3f} | {bs:11s} {b0:11s}")

print("\n=== Queue14 Training Log Milestones ===")
pat = re.compile(r"(crescent stage|dùng checkpoint|elapsed|it=(1|100|300|500|630|750|840) )")
for r in ("v5_timeout_o0", "v5_timeout_o1000", "v5_mixed_cresc_o0", "v5_mixed_cresc_o1000"):
    print(f"\n--- {r} ---")
    for line in open(f"/t/kaggle_sim/{r}.log", encoding="utf-8"):
        if pat.search(line):
            print(" ", line.rstrip())
