"""Inspect and validate all v19 and opponent TorchScript policies."""

from pathlib import Path
import numpy as np
import torch
import battle_zones as bz


def main():
    env = bz.parallel_env("hard", max_cycles=500)
    obs, _ = env.reset(seed=20261216)
    red_obs = np.stack([obs[a] for a in env.agents if a.startswith("red_")]).astype(np.float32)
    x = torch.from_numpy(red_obs)
    env.close()

    root = Path("/mnt/c/Yuuki/code/RL/notebook_output")
    opp_dir = root / "diagnostics" / "opponent_group_20261211"
    models = {
        "v19_easy": root / "v19_kaggle" / "mappo_easy.pt",
        "v19_hard": root / "v19_kaggle" / "mappo_hard.pt",
        "opp_hard_zip": opp_dir / "hard.pt",
        "opp_mappo_easy": opp_dir / "mappo" / "mappo_easy.pt",
        "opp_mappo_hard": opp_dir / "mappo" / "mappo_hard.pt",
        "opp_vdn_easy": opp_dir / "vdn" / "vdn_easy.pt",
        "opp_vdn_hard": opp_dir / "vdn" / "vdn_hard.pt",
    }

    outputs = {}
    for name, path in models.items():
        m = torch.jit.load(str(path), map_location="cpu").eval()
        with torch.no_grad():
            y = m(x)
            y17 = m(x[:17])
            if isinstance(y, (tuple, list)):
                y = y[0]
            probs = torch.softmax(y, dim=-1)
            ent = -(probs * probs.clamp_min(1e-12).log()).sum(-1).mean().item()
            maxp = probs.max(dim=-1).values.mean().item()
            nparams = sum(p.numel() for p in m.parameters())
            outputs[name] = y
        print(
            f"{name:15s} | shape={tuple(y.shape)} y17={tuple(y17.shape)} dtype={y.dtype} "
            f"finite={torch.isfinite(y).all().item()} min={y.min().item():9.2f} max={y.max().item():7.2f} "
            f"ent={ent:.3f} maxp={maxp:.3f} params={nparams}"
        )

    diff = (outputs["opp_hard_zip"] - outputs["opp_mappo_hard"]).abs().max().item()
    print(f"\nmax |opp_hard_zip - opp_mappo_hard| = {diff:.6f}")


if __name__ == "__main__":
    main()
