"""Run the v12 notebook on the local CUDA device and archive its outputs."""

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile


DIAGNOSTICS = Path(__file__).resolve().parent
ROOT = DIAGNOSTICS.parents[1]
NOTEBOOK = ROOT / "magent-battle-zones-marl/A_policy_based.ipynb"


def verify_commander(ns):
    import battle_zones as bz
    import numpy as np

    from check_ntt1602_heuristics_20261207 import legal_actions, load_heuristics

    _, upstream = load_heuristics()
    mask = ns["action_mask_np"]
    checked = 0
    for setting in ("easy", "hard"):
        env = bz.parallel_env(setting, max_cycles=50)
        try:
            observations, _ = env.reset(seed=20263521)
            march = ns["make_heuristic"]("aggressive", seed=14, noise=0.0)
            policies = [
                (ns["make_heuristic"]("commander", seed=15, noise=noise),
                 upstream["HeuristicPolicy"]("commander", seed=15, noise=noise))
                for noise in (0.0, 0.075, 0.15, 0.30)
            ]
            while env.agents:
                actions = {}
                for side in ("red", "blue"):
                    agents = [name for name in env.agents if name.startswith(side)]
                    if not agents:
                        continue
                    batch = np.stack([observations[name] for name in agents])
                    for current, reference in policies:
                        np.testing.assert_array_equal(legal_actions(current, batch, mask), reference.act(batch))
                        checked += len(batch)
                    actions.update(zip(agents, map(int, march.act(batch))))
                observations, *_ = env.step(actions)
        finally:
            env.close()
    print(f"PASS Commander matches {checked} upstream decisions on real Easy and Hard observations", flush=True)


def verify_league(ns):
    import numpy as np
    from torch import nn

    replaced = 0
    for setting, seed in ns["TRAIN_SEEDS"].items():
        manager = ns["CurriculumLeagueManager"]
        reference = manager(setting, seed + 900, commander_seed=seed + 17_051)
        reference.commander_share = 0.0
        trial = manager(setting, seed + 900, commander_seed=seed + 17_051)
        oracle = np.random.default_rng(seed + 17_051)
        for progress in (0.0, 0.06, 0.25, 0.4499, 0.45, 0.70, 1.0):
            for league in (reference, trial):
                league.capture_if_due(nn.Identity(), progress)
            for _ in range(400):
                original, new = reference.sample(progress), trial.sample(progress)
                expected = original.kind
                if setting == "hard" and progress >= 0.45 and expected.startswith("heur_"):
                    if oracle.random() < 0.5:
                        expected = "heur_commander"
                        replaced += 1
                assert new.kind == expected and new.noise == original.noise
    assert replaced > 0
    print(f"PASS league sampling follows the paired experiment with {replaced} Commander replacements", flush=True)


def verify_cuda_update(ns):
    import numpy as np
    import torch

    device, cfg = ns["DEVICE"], ns["MAPPO_CFG"]
    assert device.type == "cuda" and ns["NOTEBOOK_VERSION"] == 12 and not ns["SMOKE_TEST"]
    seed = ns["TRAIN_SEEDS"]["hard"]
    episode_seeds = np.random.default_rng(seed)
    league = ns["CurriculumLeagueManager"]("hard", seed + 900, commander_seed=seed + 17_051)
    with ns["SubprocBattleVecEnv"]("hard", cfg) as vec:
        ns["seed_everything"](seed)
        model = ns["MAPPO"]("hard").to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr_start"], eps=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=cfg["amp"])
        batch = ns["Rollout"]()
        opponent = ns["Opponent"]
        opponents = {0: opponent("heur_commander"), 1: opponent("heur_commander", noise=0.15),
                     2: opponent("self_play_latest"), 3: opponent("heur_aggressive")}
        assignments = {i: (policy, int(episode_seeds.integers(1, 2**31)))
                       for i, policy in opponents.items()}
        alive = np.stack(list(vec.reset(assignments).values()))
        deadline = monotonic() + 100.0
        result = ns["collect_rollout"](vec, model, batch, opponents, alive, league, [],
                                       episode_seeds, lambda: 0.50, deadline, cfg)
        assert result is not None and batch.steps == ns["ROLLOUT_LEN"]
        metrics = ns["ppo_update"](model, optimizer, scaler, batch, *result, 0.50, deadline, cfg)
        assert metrics is not None and scaler.is_enabled() and all(np.isfinite(v) for v in metrics.values())
        torch.cuda.synchronize()
        print(f"PASS CUDA AMP PPO update with Commander on {torch.cuda.get_device_name()} "
              f"(peak allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB)", flush=True)
    del model, optimizer, batch, result
    torch.cuda.empty_cache()


def validate_before_training(ns):
    verify_commander(ns)
    verify_league(ns)
    verify_cuda_update(ns)


def prepare_source(directory):
    root = directory.resolve()
    with ZipFile(ROOT / "battle_zones.zip") as archive:
        for member in archive.infolist():
            if member.is_dir() or not member.filename.startswith("battle_zones/"):
                continue
            destination = (root / member.filename).resolve()
            if not destination.is_relative_to(root):
                raise ValueError(f"Unexpected path in Battle-Zones archive: {member.filename}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, destination.open("wb") as target:
                shutil.copyfileobj(source, target)
    return root / "battle_zones"


def render_script(notebook):
    body = []
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        compile(source, f"cell_{index}", "exec")
        body.extend((f"print('[Notebook cell {index}]', flush=True)", source))
        if index == 4:
            body.append("assert DEVICE.type == 'cuda', 'The local GPU is required for this run'")
        if index == 16:
            body.extend(("from run_v12_gpu_20261207 import validate_before_training",
                         "validate_before_training(globals())"))
    return "\n\n".join(body) + "\n"


def main():
    text = NOTEBOOK.read_text(encoding="utf-8-sig")
    notebook = json.loads(text)
    code = render_script(notebook)
    run = ROOT / "notebook_output" / f"v12_commander_local_gpu_{datetime.now():%Y%m%d_%H%M%S}"
    staff = ROOT / "staff_base_policy/base_policy_hard.pt"
    if not staff.is_file():
        raise FileNotFoundError(staff)
    run.mkdir()
    (run / "A_policy_based.ipynb").write_text(text, encoding="utf-8")
    print(f"Local run directory: {run}", flush=True)
    with TemporaryDirectory(prefix="mappo_v12_gpu_") as temporary:
        directory = Path(temporary)
        src = prepare_source(directory)
        script = directory / "notebook_cells.py"
        script.write_text(code, encoding="utf-8")
        env = dict(os.environ, BZ_SRC=str(src), BZ_GIT="", BASE_POLICY_PATH=str(staff),
                   PYTHONPATH=str(DIAGNOSTICS), PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        with (run / "training.log").open("w", encoding="utf-8", buffering=1) as log:
            with subprocess.Popen([sys.executable, "-B", "-u", str(script)], cwd=run, env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  encoding="utf-8", errors="replace") as child:
                for line in child.stdout:
                    log.write(line)
                    print(line, end="", flush=True)
                if child.wait():
                    raise subprocess.CalledProcessError(child.returncode, child.args)
    outputs = run / "outputs"
    content = json.loads((outputs / "results_A.json").read_text(encoding="utf-8"))
    assert content["notebook_version"] == 12 and not content["smoke_test"]
    assert len(content["rows"]) == 6 and sum(row["episodes"] for row in content["rows"]) == 240
    assert content["training_seconds"] < 3600
    assert content["training_opponent_episodes"]["hard"]["heur_commander"] > 0
    for name in ("mappo_easy.pt", "mappo_hard.pt", "mappo_training_curves.png"):
        assert (outputs / name).stat().st_size > 0
    print(f"Completed v12 in {run.name}", flush=True)


if __name__ == "__main__":
    main()
