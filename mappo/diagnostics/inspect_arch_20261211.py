"""Print TorchScript structure/modules of v19 and opponent models."""
from pathlib import Path
import torch

root = Path("/mnt/c/Yuuki/code/RL/notebook_output")
opp = root / "diagnostics" / "opponent_group_20261211"
paths = {
    "v19_hard": root / "v19_kaggle" / "mappo_hard.pt",
    "opp_mappo_hard": opp / "mappo" / "mappo_hard.pt",
    "opp_hard_zip": opp / "hard.pt",
    "opp_vdn_hard": opp / "vdn" / "vdn_hard.pt",
}
for name, p in paths.items():
    m = torch.jit.load(str(p), map_location="cpu")
    print(f"=== {name} ===")
    print(m.code)
    for k, v in m.named_parameters():
        print(f"  param {k}: {tuple(v.shape)}")
    for k, v in m.named_buffers():
        print(f"  buf   {k}: {tuple(v.shape)} = {v.flatten()[:6].tolist()}")
