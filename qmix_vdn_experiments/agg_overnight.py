"""Aggregate ALL QMIX/VDN local experiments (H7 + H2H vs mappo_hard, vdn_hard, hard.zip) -> overnight_summary.txt."""
import json
from pathlib import Path

ROOT = Path("/t/qmix_pure_exp")


def main():
    lines = []
    lines.append("=== OVERNIGHT QMIX / VDN LEADERBOARD (64M H7 20 ep/opp + H2H 10 ep/side) ===\n")
    hdr = (
        f"{'run':22s} {'ckpt':16s} | {'H7':6s} {'hedg':11s} {'base(RO)':19s} | "
        f"{'vs_mappo':8s} {'vs_vdn':7s} {'vs_hard':8s} | {'H2H_AVG':7s}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))

    records = []
    for d in sorted(ROOT.iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        ev_p = d / "eval.json"
        if not ev_p.is_file():
            continue
        ev = json.load(open(ev_p))
        h2h_all = ev.get("h2h_summary", {})
        for ck, s in ev.get("summary", {}).items():
            h = h2h_all.get(ck, {})
            wm = h.get("mappo_hard", {}).get("overall_win", None)
            wv = h.get("vdn_hard", {}).get("overall_win", None)
            wf = h.get("friend_hard", {}).get("overall_win", None)
            vals = [x for x in (wm, wv, wf) if x is not None]
            avg = sum(vals) / len(vals) if vals else -1.0
            records.append((avg, s["H7"], d.name, ck, s, wm, wv, wf))

    records.sort(key=lambda r: (r[0], r[1]), reverse=True)
    for avg, h7, name, ck, s, wm, wv, wf in records:
        sm = f"{wm*100:5.1f}%" if wm is not None else "   -  "
        sv = f"{wv*100:5.1f}%" if wv is not None else "   -  "
        sf = f"{wf*100:5.1f}%" if wf is not None else "   -  "
        sa = f"{avg*100:5.1f}%" if avg >= 0 else "   -  "
        lines.append(
            f"{name:22s} {ck:16s} | {h7:.4f} {s['hedg']:.3f}({s['hedg_len']:3.0f}b) "
            f"{s['base_win_RO']*100:3.0f}% d={s['base_death_RO']*100:4.1f}%/{s['base_len_RO']:3.0f}b | "
            f"{sm:8s} {sv:7s} {sf:8s} | {sa:7s}"
        )

    report = "\n".join(lines) + "\n"
    (ROOT / "overnight_summary.txt").write_text(report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
