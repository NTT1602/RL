"""Aggregate completed & in-progress Pure-RL QMIX runs into a clean comparison table."""
import json
from pathlib import Path

ROOT = Path("/t/qmix_pure_exp")
H7_KEYS = ("aggr@0.1", "teacher", "commander", "crescent", "lanchester", "hedgehog", "zoneeco")


def main():
    print("Reference Real Kaggle T4 (A_value_based_qmix_pure.ipynb, 4-ep val, online):")
    print("  kaggle_q0  | H7=0.799 | aggr=0.957 tchr=0.812 cmd=0.627 cresc=0.797 lanch=0.932 hedg=0.621(444b) zone=0.847 | rand=100%/63b | base(RO)=100% d=17.3%/208b\n")

    header = f"{'run':20s} {'ckpt':11s} | {'H7':6s} | {'aggr':5s} {'tchr':5s} {'cmd':5s} {'cresc':5s} {'lanch':5s} {'hedg':11s} {'zone':5s} | {'rand':10s} | {'base(RO)':19s} | {'min':5s}"
    print(header)
    print("-" * len(header))

    for d in sorted(ROOT.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        ev_p = d / "eval.json"
        mt_p = d / "train_meta.json"
        if not ev_p.is_file():
            continue
        ev = json.load(open(ev_p))
        mt = json.load(open(mt_p)) if mt_p.is_file() else {}
        mins = mt.get("elapsed_min", 0.0)
        rows = ev["rows"]
        for ck, s in ev["summary"].items():
            ag = rows[f"{ck}|aggr@0.1"]["term"]
            tc = rows[f"{ck}|teacher"]["term"]
            print(
                f"{d.name:20s} {ck:11s} | {s['H7']:.4f} | "
                f"{ag:.3f} {tc:.3f} {s['cmd']:.3f} {s['cresc']:.3f} {s['lanch']:.3f} "
                f"{s['hedg']:.3f}({s['hedg_len']:3.0f}b) {s['zone']:.3f} | "
                f"{s['rand_win']*100:3.0f}%/{s['rand_len']:3.0f}b  | "
                f"{s['base_win_RO']*100:3.0f}% d={s['base_death_RO']*100:4.1f}%/{s['base_len_RO']:3.0f}b | "
                f"{mins:5.1f}"
            )


if __name__ == "__main__":
    main()
