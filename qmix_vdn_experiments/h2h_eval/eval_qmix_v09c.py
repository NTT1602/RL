"""Inspect & benchmark rival QMIX v09c (qmix_hard.pt) on 64M H7 + H2H vs our champions & rival models."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/t/work")
import numpy as np
import torch
import bz_league as L

FP = Path("/t/friend_policies")
V09C_HARD = str(FP / "qmix_v09c" / "qmix_hard.pt")
V09C_EASY = str(FP / "qmix_v09c" / "qmix_easy.pt")

H7_KEYS = ("aggr@0.1", "teacher", "commander", "crescent", "lanchester", "hedgehog", "zoneeco")

OPP = {
    "random": dict(kind="random"),
    "aggr@0.1": dict(kind="heuristic", mode="aggressive", noise=0.1),
    "teacher": dict(kind="heuristic", mode="aggressive", target="highest"),
    **{m: dict(kind="heuristic", mode=m) for m in L.HeuristicPolicy.STRONG_MODES},
    "base": dict(kind="torchscript", path="/t/policies/base_policy_hard.pt"),
}

H2H_OPPS = {
    # Our top 5 Value-Based champions
    "sp70_qmix": "/t/qmix_pure_exp/v3b_sp70_etax014_o0/best_target.pt",
    "vdn_exp1": "/t/qmix_pure_exp/v3b_vdn_exp1_sp55_o0/best_target.pt",
    "v4_qmix": "/t/qmix_pure_exp/v4_qmix_lethal_sp70_o0/best_target.pt",
    "lethal_0953": "/t/qmix_pure_exp/v3b_combat_lethal_o0/best_target.pt",
    "q0_base": "/t/qmix_pure_exp/q0_base_o0/best_online.pt",
    # Rival team models
    "mappo_hard": str(FP / "mappo" / "mappo_hard.pt"),
    "vdn_hard": str(FP / "vdn" / "vdn_hard.pt"),
    "friend_hard": str(FP / "friend_hard.pt"),
}


def inspect_pt(name: str, path: str) -> dict:
    m = torch.jit.load(path, map_location="cpu").eval()
    n_params = sum(p.numel() for p in m.parameters())
    with torch.no_grad():
        x = torch.zeros((4, 13, 13, 7), dtype=torch.float32)
        out = m(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        probs = torch.softmax(out, dim=-1)
        ent = float(-(probs * probs.clamp(min=1e-12).log()).sum(-1).mean())
        top1 = float(probs.max(-1).values.mean())
        lmin, lmax = float(out.min()), float(out.max())
        # Also probe random input so zero-input symmetry doesn't hide logit range
        torch.manual_seed(0)
        xr = torch.rand((16, 13, 13, 7), dtype=torch.float32)
        outr = m(xr)
        if isinstance(outr, (tuple, list)):
            outr = outr[0]
        pr = torch.softmax(outr, dim=-1)
        ent_r = float(-(pr * pr.clamp(min=1e-12).log()).sum(-1).mean())
        top1_r = float(pr.max(-1).values.mean())
        lmin_r, lmax_r = float(outr.min()), float(outr.max())

    code_lines = [line.strip() for line in m.code.strip().splitlines()[:8]]
    print(
        f"[INSPECT] {name:14s} | params={n_params:7d} | shape={tuple(out.shape)} | "
        f"zero_logit=[{lmin:.2f}, {lmax:.2f}] top1={top1:.3f} ent={ent:.3f} | "
        f"rand_logit=[{lmin_r:.2f}, {lmax_r:.2f}] top1={top1_r:.3f} ent={ent_r:.3f}",
        flush=True,
    )
    print("  code:", " | ".join(code_lines), flush=True)
    return dict(
        params=n_params,
        shape=list(out.shape),
        zero=dict(lmin=round(lmin, 3), lmax=round(lmax, 3), top1_p=round(top1, 4), ent=round(ent, 4)),
        rand=dict(lmin=round(lmin_r, 3), lmax=round(lmax_r, 3), top1_p=round(top1_r, 4), ent=round(ent_r, 4)),
        code=code_lines,
    )


def row(e) -> dict:
    return dict(
        term=round(float(L.episode_terms(e).mean()), 4),
        win=round(float(np.mean([x["winner"] == "red" for x in e])), 4),
        draw=round(float(np.mean([x["winner"] == "draw" for x in e])), 4),
        loss=round(float(np.mean([x["winner"] == "blue" for x in e])), 4),
        kill=round(float(np.mean([x["red_kills"] / x["n_blue"] for x in e])), 4),
        death=round(float(np.mean([x["red_deaths"] / x["n_red"] for x in e])), 4),
        length=round(float(np.mean([x["frames"] for x in e])), 1),
    )


def main():
    t0 = time.monotonic()
    print("=== 1. ARCHITECTURE & LOGIT INSPECTION ===", flush=True)
    insp = {
        "qmix_v09c_hard": inspect_pt("qmix_v09c_hard", V09C_HARD),
        "qmix_v09c_easy": inspect_pt("qmix_v09c_easy", V09C_EASY),
    }

    run_det = insp["qmix_v09c_hard"]["rand"]["top1_p"] < 0.99
    modes = ("stoch", "det") if run_det else ("stoch",)

    # 2. Full 64M H7 + random + base(RO) (20 eps/opp)
    print("\n=== 2. HARD 64M H7 BENCHMARK (20 eps/opp) ===", flush=True)
    seeds_20 = L.validation_seeds(20, base=64_000_000)
    h7_matchups = {}
    for o, s in OPP.items():
        h7_matchups[f"v09c|stoch|{o}"] = (dict(kind="torchscript", path=V09C_HARD), s)
        if run_det:
            h7_matchups[f"v09c|det|{o}"] = (dict(kind="torchscript", path=V09C_HARD, temperature=0.0), s)

    res_h7 = L.run_matchups(h7_matchups, "hard", seeds_20, n_workers=8, verbose=True)
    out_h7 = {k: row(e) for k, e in res_h7.items()}

    header = f"{'model':14s} {'mode':5s} | {'H7':6s} | {'aggr':5s} {'tchr':5s} {'cmd':5s} {'cresc':5s} {'lanch':5s} {'hedg':11s} {'zone':5s} | {'rand':10s} | {'base(RO)':19s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    summary_h7 = {}
    for mode in modes:
        h7 = float(np.mean([out_h7[f"v09c|{mode}|{k}"]["term"] for k in H7_KEYS]))
        ag = out_h7[f"v09c|{mode}|aggr@0.1"]["term"]
        tc = out_h7[f"v09c|{mode}|teacher"]["term"]
        cm = out_h7[f"v09c|{mode}|commander"]["term"]
        cr = out_h7[f"v09c|{mode}|crescent"]["term"]
        ln = out_h7[f"v09c|{mode}|lanchester"]["term"]
        hg = out_h7[f"v09c|{mode}|hedgehog"]
        zn = out_h7[f"v09c|{mode}|zoneeco"]["term"]
        rn = out_h7[f"v09c|{mode}|random"]
        bs = out_h7[f"v09c|{mode}|base"]
        summary_h7[mode] = dict(H7=round(h7, 4), aggr=ag, tchr=tc, cmd=cm, cresc=cr, lanch=ln, hedg=hg, zone=zn, rand=rn, base=bs)
        print(
            f"{'qmix_v09c':14s} {mode:5s} | {h7:.4f} | {ag:.3f} {tc:.3f} {cm:.3f} {cr:.3f} {ln:.3f} "
            f"{hg['term']:.3f}({hg['length']:3.0f}b) {zn:.3f} | "
            f"{rn['win']*100:3.0f}%/{rn['length']:3.0f}b  | "
            f"{bs['win']*100:3.0f}% d={bs['death']*100:4.1f}%/{bs['length']:3.0f}b",
            flush=True,
        )

    # 3. Head-to-Head (10 eps/side = 20 games/pair on 64M, official stoch inference)
    print("\n=== 3. HEAD-TO-HEAD (Hard, 10 eps/side = 20 games/pair on 64M, official stoch) ===", flush=True)
    seeds_10 = L.validation_seeds(10, base=64_000_000)
    v09c_spec = dict(kind="torchscript", path=V09C_HARD)
    h2h_matchups = {}
    for name, path in H2H_OPPS.items():
        opp_spec = dict(kind="torchscript", path=path)
        h2h_matchups[f"v09c_as_red|vs|{name}"] = (v09c_spec, opp_spec)
        h2h_matchups[f"v09c_as_blue|vs|{name}"] = (opp_spec, v09c_spec)

    res_h2h = L.run_matchups(h2h_matchups, "hard", seeds_10, n_workers=8, verbose=True)
    out_h2h = {k: row(e) for k, e in res_h2h.items()}

    h2h_summary = {}
    print(f"\n{'opponent':14s} | {'v09c_WIN':8s} {'DRAW':6s} {'OPP_WIN':8s} | {'v09c_RED':18s} | {'v09c_BLUE':18s} | {'avg_len':7s}", flush=True)
    print("-" * 95, flush=True)
    for name in H2H_OPPS:
        r = out_h2h[f"v09c_as_red|vs|{name}"]
        b = out_h2h[f"v09c_as_blue|vs|{name}"]
        # In b, opp is red and v09c is blue -> v09c wins when b['loss'], opp wins when b['win']
        v09c_win = 0.5 * (r["win"] + b["loss"])
        draw = 0.5 * (r["draw"] + b["draw"])
        opp_win = 0.5 * (r["loss"] + b["win"])
        avg_len = 0.5 * (r["length"] + b["length"])
        h2h_summary[name] = dict(
            v09c_win=round(v09c_win, 4),
            draw=round(draw, 4),
            opp_win=round(opp_win, 4),
            v09c_as_red=r,
            v09c_as_blue=dict(
                v09c_win=b["loss"],
                draw=b["draw"],
                opp_win=b["win"],
                v09c_kill=b["death"],
                v09c_death=b["kill"],
                length=b["length"],
            ),
            avg_len=round(avg_len, 1),
        )
        print(
            f"{name:14s} | {v09c_win*100:7.1f}% {draw*100:5.1f}% {opp_win*100:7.1f}% | "
            f"w={r['win']*100:4.0f}% k={r['kill']*100:4.1f}% d={r['death']*100:4.1f}% | "
            f"w={b['loss']*100:4.0f}% k={b['death']*100:4.1f}% d={b['kill']*100:4.1f}% | "
            f"{avg_len:6.1f}b",
            flush=True,
        )

    payload = dict(
        elapsed_sec=round(time.monotonic() - t0, 1),
        inspect=insp,
        h7_summary=summary_h7,
        h7_rows=out_h7,
        h2h_summary=h2h_summary,
        h2h_raw=out_h2h,
    )
    out_path = FP / "qmix_v09c" / "eval_v09c.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nDone in {payload['elapsed_sec']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
