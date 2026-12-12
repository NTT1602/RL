"""Run a supplied MAPPO v13 notebook on the local CUDA device."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from run_v12_gpu_20261207 import DIAGNOSTICS, ROOT, prepare_source


def validate_gpu_training(ns):
    import numpy as np
    import torch

    cfg, device = ns["MAPPO_CFG"], ns["DEVICE"]
    assert ns["NOTEBOOK_VERSION"] == 13 and not ns["SMOKE_TEST"]
    assert device.type == "cuda"
    for setting, seed in ns["TRAIN_SEEDS"].items():
        ns["seed_everything"](seed)
        episode_seeds = np.random.default_rng(seed)
        league = ns["CurriculumLeagueManager"](setting, seed + 900, commander_seed=seed + 17_051)
        with ns["SubprocBattleVecEnv"](setting, cfg) as vec:
            model = ns["MAPPO"](setting, value_norm_beta=cfg["value_norm_beta"]).to(device)
            optimizer = torch.optim.Adam([
                {"params": model.actor.parameters(), "lr": cfg["actor_lr_start"]},
                {"params": model.critic.parameters(), "lr": cfg["critic_lr_start"]},
            ], eps=1e-5)
            scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"])
            batch = ns["Rollout"]()
            opponent = ns["Opponent"]
            kinds = ("heur_aggressive", "heur_zone", "self_play_latest", "random")
            if setting == "hard":
                kinds = (*kinds, "heur_commander")
            opponents = {i: opponent(kinds[i % len(kinds)]) for i in range(ns["N_ENVS"])}
            resets = vec.reset({i: (policy, int(episode_seeds.integers(1, 2**31)))
                                for i, policy in opponents.items()})
            alive = np.stack([resets[i] for i in range(ns["N_ENVS"])])
            deadline = monotonic() + 180.0
            rollout = ns["collect_rollout"](vec, model, batch, opponents, alive, league, [],
                                            episode_seeds, lambda: 0.50, deadline, cfg)
            assert rollout is not None and batch.steps == ns["ROLLOUT_LEN"]
            metrics = ns["ppo_update"](model, optimizer, scaler, batch, *rollout, 0.50, deadline, cfg)
            assert metrics and optimizer.state and all(np.isfinite(x) for x in metrics.values())
            scripted = torch.jit.script(ns["freeze_actor"](model.actor).cpu())
            with torch.inference_mode():
                logits = scripted(torch.zeros((17, 13, 13, 7), dtype=torch.float32))
            assert logits.shape == (17, 21) and logits.dtype == torch.float32 and torch.isfinite(logits).all()
            print(f"PASS {setting} CUDA AMP PPO with {vec.n_envs} environments and TorchScript export",
                  flush=True)
        del batch, rollout, model, optimizer, scripted
        torch.cuda.empty_cache()


def notebook_script(notebook):
    parts = []
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        compile(source, f"cell_{index}", "exec")
        parts.extend((f"print('[Notebook cell {index}]', flush=True)", source))
        if index == 4:
            parts.append("assert DEVICE.type == 'cuda', 'CUDA is required for this local GPU run'")
        if index == 16:
            parts.extend(("from run_v13_local_gpu import validate_gpu_training",
                          "validate_gpu_training(globals())"))
    return "\n\n".join(parts) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("notebook", type=Path)
    source = cli.parse_args().notebook.resolve(strict=True)
    raw = source.read_bytes()
    code = notebook_script(json.loads(raw.decode("utf-8-sig")))
    staff = ROOT / "staff_base_policy/base_policy_hard.pt"
    if not staff.is_file():
        raise FileNotFoundError(staff)
    run = ROOT / "notebook_output" / f"v13_local_gpu_{datetime.now():%Y%m%d_%H%M%S}"
    run.mkdir()
    (run / source.name).write_bytes(raw)
    start = monotonic()
    print(f"Local run directory: {run}", flush=True)
    with TemporaryDirectory(prefix="mappo_v13_gpu_") as temporary:
        directory = Path(temporary)
        script = directory / "notebook_cells.py"
        script.write_text(code, encoding="utf-8")
        env = dict(os.environ, BZ_SRC=str(prepare_source(directory)), BZ_GIT="",
                   BASE_POLICY_PATH=str(staff), PYTHONPATH=str(DIAGNOSTICS),
                   PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with (run / "training.log").open("w", encoding="utf-8", buffering=1) as log:
            log.write(f"Notebook source: {source}\nSHA-256: {hashlib.sha256(raw).hexdigest()}\n")
            with subprocess.Popen([sys.executable, "-B", "-u", str(script)], cwd=run, env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  encoding="utf-8", errors="replace") as child:
                for line in child.stdout:
                    log.write(line)
                    print(line, end="", flush=True)
                if child.wait():
                    raise subprocess.CalledProcessError(child.returncode, child.args)
    out = run / "outputs"
    result = json.loads((out / "results_A.json").read_text(encoding="utf-8"))
    assert result["notebook_version"] == 13 and not result["smoke_test"]
    assert len(result["rows"]) == 6 and sum(row["episodes"] for row in result["rows"]) == 240
    assert 0.0 < result["training_seconds"] < 3600
    for name in ("mappo_easy.pt", "mappo_hard.pt", "mappo_training_curves.png"):
        assert (out / name).stat().st_size > 0
    print(f"Completed v13 in {run.name} after {monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
