"""Inspect & benchmark friend policies (mappo, vdn, friend_hard) on 64M H7 + head-to-head vs our QMIX q0_base."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "/t/work")
import numpy as np
import torch
import bz_league as L

FP = Path("/t/friend_policies")
Q0_PATH = "/t/qmix_pure_exp/q0_base_o0/best_online.pt"
H7_KEYS = ("aggr@0.1", "teacher", "commander", "crescent", "lanchester", "hedgehog", "zoneeco")

OPP = {
    "random": dict(kind="random"),
    "aggr@0.1": dict(kind="heuristic", mode="aggressive", noise=0.1),
    "teacher": dict(kind="heuristic", mode="aggressive", target="highest"),
    **{m: dict(kind="heuristic", mode=m) for m in L.HeuristicPolicy.STRONG_MODES},
    "base": dict(kind="torchscript", path="/t/policies/base_policy_hard.pt"),
}


def inspect_pt(name: str, path: str):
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
    print(f"[INSPECT] {name:14s} | params={n_params:7d} | shape={tuple(out.shape)} | logit=[{lmin:.2f}, {lmax:.2f}] | top1_p={top1:.3f} | ent={ent:.3f}", flush=True)
    # Show short code snippet of forward
    code = m.code.strip().splitlines()
    print("  code:", " | ".join(line.strip() for line in code[:8]), flush=True)


def row(e):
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
    models = {
        "mappo_hard": str(FP / "mappo" / "mappo_hard.pt"),
        "vdn_hard": str(FP / "vdn" / "vdn_hard.pt"),
        "friend_hard": str(FP / "friend_hard.pt"),
        "mappo_easy": str(FP / "mappo" / "mappo_easy.pt"),
        "vdn_easy": str(FP / "vdn" / "vdn_easy.pt"),
        "our_q0_hard": Q0_PATH,
    }
    print("=== 1. ARCHITECTURE & LOGIT INSPECTION ===", flush=True)
    for k, p in models.items():
        inspect_pt(k, p)

    seeds = L.validation_seeds(20, base=64_000_000)

    # 2. Full H7 + random + base(RO) for the 3 friend Hard models (official stoch; plus det for stochastic actors)
    print("\n=== 2. HARD 64M H7 BENCHMARK (20 eps/opp) ===", flush=True)
    matchups = {}
    hard_models = ["mappo_hard", "vdn_hard", "friend_hard"]
    for name in hard_models:
        p = models[name]
        for o, s in OPP.items():
            matchups[f"{name}|stoch|{o}"] = (dict(kind="torchscript", path=p), s)
            if name != "vdn_hard":  # vdn_hard already has top1_p=1.000 (tau=0.03)
                matchups[f"{name}|det|{o}"] = (dict(kind="torchscript", path=p, temperature=0.0), s)

    # 3. Head-to-head: our_q0_hard (red) vs each friend hard model (blue), AND reversed
    q0_spec = dict(kind="torchscript", path=Q0_PATH)
    for name in hard_models:
        f_spec = dict(kind="torchscript", path=models[name])
        matchups[f"H2H|our_q0_vs_{name}"] = (q0_spec, f_spec)
        matchups[f"H2H|{name}_vs_our_q0"] = (f_spec, q0_spec)

    # Friend vs friend (official stoch)
    matchups["H2H|mappo_vs_vdn"] = (dict(kind="torchscript", path=models["mappo_hard"]), dict(kind="torchscript", path=models["vdn_hard"]))
    matchups["H2H|mappo_vs_friend_hard"] = (dict(kind="torchscript", path=models["mappo_hard"]), dict(kind="torchscript", path=models["friend_hard"]))
    matchups["H2H|vdn_vs_friend_hard"] = (dict(kind="torchscript", path=models["vdn_hard"]), dict(kind="torchscript", path=models["friend_hard"]))

    res = L.run_matchups(matchups, "hard", seeds, n_workers=4, verbose=True)
    out = {k: row(e) for k, e in res.items()}

    # Print summary table
    header = f"{'model':14s} {'mode':5s} | {'H7':6s} | {'aggr':5s} {'tchr':5s} {'cmd':5s} {'cresc':5s} {'lanch':5s} {'hedg':11s} {'zone':5s} | {'rand':10s} | {'base(RO)':19s}"
    print(header, flush=True)
    print("-" * len(header), flush=True)
    summary = {}
    for name in hard_models:
        modes = ("stoch",) if name == "vdn_hard" else ("stoch", "det")
        for mode in modes:
            h7 = float(np.mean([out[f"{name}|{mode}|{k}"]["term"] for k in H7_KEYS]))
            ag = out[f"{name}|{mode}|aggr@0.1"]["term"]
            tc = out[f"{name}|{mode}|teacher"]["term"]
            cm = out[f"{name}|{mode}|commander"]["term"]
            cr = out[f"{name}|{mode}|crescent"]["term"]
            ln = out[f"{name}|{mode}|lanchester"]["term"]
            hg = out[f"{name}|{mode}|hedgehog"]
            zn = out[f"{name}|{mode}|zoneeco"]["term"]
            rn = out[f"{name}|{mode}|random"]
            bs = out[f"{name}|{mode}|base"]
            summary[f"{name}|{mode}"] = dict(H7=round(h7, 4), aggr=ag, tchr=tc, cmd=cm, cresc=cr, lanch=ln, hedg=hg, zone=zn, rand=rn, base=bs)
            print(
                f"{name:14s} {mode:5s} | {h7:.4f} | {ag:.3f} {tc:.3f} {cm:.3f} {cr:.3f} {ln:.3f} "
                f"{hg['term']:.3f}({hg['length']:3.0f}b) {zn:.3f} | "
                f"{rn['win']*100:3.0f}%/{rn['length']:3.0f}b  | "
                f"{bs['win']*100:3.0f}% d={bs['death']*100:4.1f}%/{bs['length']:3.0f}b",
                flush=True,
            )

    print("\n=== 3. HEAD-TO-HEAD (Hard, 20 eps on 64M, official stoch inference) ===", flush=True)
    h2h = {}
    for k, v in out.items():
        if k.startswith("H2H|"):
            h2h[k] = v
            print(
                f"  {k[4:]:28s} | red_win={v['win']*100:5.1f}% draw={v['draw']*100:4.1f}% loss={v['loss']*100:5.1f}% | "
                f"kill={v['kill']*100:5.1f}% death={v['death']*100:5.1f}% | len={v['length']:5.1f} | term={v['term']:.3f}",
                flush=True,
            )

    payload = dict(elapsed_sec=round(time.monotonic() - t0, 1), summary=summary, h2h=h2h, rows=out)
    with open(FP / "eval_friends.json", "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nDone in {payload['elapsed_sec']}s -> {FP / 'eval_friends.json'}", flush=True)


if __name__ == "__main__":
    main()
