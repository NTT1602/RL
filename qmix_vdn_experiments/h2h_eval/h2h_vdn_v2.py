"""Low-RAM single-process H2H evaluator for vdn_pure_v2_hard.pt vs rival team + our QMIX q0."""
import json
import time
from pathlib import Path
import numpy as np
import torch
import battle_zones as bz


def load_pol(path: str):
    m = torch.jit.load(path, map_location="cpu").eval()

    @torch.no_grad()
    def act(x: np.ndarray) -> np.ndarray:
        if len(x) == 0:
            return np.zeros(0, dtype=np.int64)
        logits = m(torch.as_tensor(x, dtype=torch.float32))
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        return torch.distributions.Categorical(logits=logits).sample().numpy()

    return act


def run_h2h(r_path: str, b_path: str, n_eps: int = 10, base_seed: int = 64_000_000):
    env = bz.parallel_env("hard", max_cycles=500)
    rp, bp = load_pol(r_path), load_pol(b_path)
    R = [a for a in env.possible_agents if a.startswith("red")]
    B = [a for a in env.possible_agents if a.startswith("blue")]
    stats = []
    for k in range(n_eps):
        obs, _ = env.reset(seed=base_seed + k)
        while env.agents:
            live = set(env.agents)
            xr = np.zeros((len(R), 13, 13, 7), np.float32)
            xb = np.zeros((len(B), 13, 13, 7), np.float32)
            for i, n in enumerate(R):
                if n in live:
                    xr[i] = obs[n]
            for i, n in enumerate(B):
                if n in live:
                    xb[i] = obs[n]
            ar, ab = rp(xr), bp(xb)
            act = {n: int(a) for n, a in zip(R, ar) if n in live}
            act.update({n: int(a) for n, a in zip(B, ab) if n in live})
            obs, *_ = env.step(act)
        stats.append(env.get_stats())
    env.close()
    return dict(
        win=round(float(np.mean([s["winner"] == "red" for s in stats])), 4),
        draw=round(float(np.mean([s["winner"] == "draw" for s in stats])), 4),
        loss=round(float(np.mean([s["winner"] == "blue" for s in stats])), 4),
        kill=round(float(np.mean([s["red_kills"] / s["n_blue"] for s in stats])), 4),
        death=round(float(np.mean([s["red_deaths"] / s["n_red"] for s in stats])), 4),
        length=round(float(np.mean([s["frames"] for s in stats])), 1),
    )


def main():
    t0 = time.monotonic()
    VDN2 = "/t/friend_policies/vdn_pure_v2_hard.pt"
    OPPS = {
        "friend_hard": "/t/friend_policies/friend_hard.pt",
        "vdn_hard": "/t/friend_policies/vdn/vdn_hard.pt",
        "mappo_hard": "/t/friend_policies/mappo/mappo_hard.pt",
        "our_q0": "/t/qmix_pure_exp/q0_base_o0/best_online.pt",
    }
    out = {}
    for name, path in OPPS.items():
        r_res = run_h2h(VDN2, path, n_eps=10)
        b_res = run_h2h(path, VDN2, n_eps=10)
        w_as_red = r_res["win"]
        w_as_blue = b_res["loss"]
        ov = 0.5 * (w_as_red + w_as_blue)
        out[name] = dict(overall_win=round(ov, 4), as_red=r_res, as_blue=b_res)
        print(
            f"[VDN_v2 vs {name:11s}] OVERALL={ov*100:5.1f}% | "
            f"as_RED: win={r_res['win']*100:5.1f}% kill={r_res['kill']*100:4.1f}% d={r_res['death']*100:4.1f}% len={r_res['length']:5.1f} | "
            f"as_BLUE: win={w_as_blue*100:5.1f}% (opp_k={b_res['kill']*100:4.1f}% opp_d={b_res['death']*100:4.1f}%) len={b_res['length']:5.1f}",
            flush=True,
        )
    Path("/t/friend_policies/h2h_vdn_v2.json").write_text(json.dumps(out, indent=2))
    print(f"Done in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
