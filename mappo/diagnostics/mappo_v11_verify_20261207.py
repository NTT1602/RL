"""Check the architecture ablation and run the notebook's CPU smoke budgets."""

import ast
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import battle_zones as bz
import numpy as np
import torch


OUTPUT = Path(__file__).resolve().parents[1]
REPO = OUTPUT.parent / "magent-battle-zones-marl"
NOTEBOOKS = {
    "v8": OUTPUT / "pfsp_kaggle_20261205/a-policy-based-heuristic.ipynb",
    "v10": OUTPUT / "pfsp_kaggle_v10/a-policy-based-heuristic.ipynb",
    "candidate": REPO / "A_policy_based.ipynb",
}


def code_cells(path):
    notebook = json.loads(path.read_text(encoding="utf-8-sig"))
    return {i: "".join(cell["source"]) for i, cell in enumerate(notebook["cells"])
            if cell["cell_type"] == "code"}


def model_module(label, cells, directory):
    model_source = next(code for code in cells.values() if "class MAPPOActor(nn.Module):" in code)
    settings_source = next(code for code in cells.values() if "class CurriculumLeagueManager:" in code)
    heuristic_source = next(code for code in cells.values() if "def action_mask_np(" in code)
    policy_source = next(code for code in cells.values() if "class TorchPolicy(Policy):" in code)
    if label == "candidate":
        source = [settings_source, model_source, cells[14], cells[16]]
    else:
        source = [model_source]
    seed_node = next(node for node in ast.parse(cells[4]).body
                     if isinstance(node, ast.FunctionDef) and node.name == "seed_everything")
    preamble = (
        "import math, random, time\n"
        "from pathlib import Path\n"
        "import battle_zones as bz\n"
        "import numpy as np\n"
        "import torch\n"
        "from torch import nn\n"
        "import torch.nn.functional as F\n"
        "DEVICE = torch.device('cpu')\n"
    )
    module_path = directory / f"mappo_check_{label}.py"
    module_path.write_text("\n\n".join([
        preamble, ast.get_source_segment(cells[4], seed_node), policy_source, heuristic_source, *source,
    ]), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(module_path.stem, module_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def reset_observations(setting):
    env = bz.parallel_env(setting)
    try:
        arrays = []
        for seed in range(20263100, 20263104):
            obs, _ = env.reset(seed=seed)
            arrays.append(np.stack([array for name, array in obs.items() if name.startswith("red")]))
        return torch.from_numpy(np.concatenate(arrays))
    finally:
        env.close()


def compare_architectures(old_v8, old_v10, current):
    current.seed_everything(123)
    easy = current.MAPPO("easy")
    current.seed_everything(123)
    reference_easy = old_v10.MAPPO()
    assert easy.state_dict().keys() == reference_easy.state_dict().keys()
    for key, tensor in easy.state_dict().items():
        torch.testing.assert_close(tensor, reference_easy.state_dict()[key], rtol=0, atol=0)

    current.seed_everything(456)
    hard = current.MAPPO("hard").actor.eval()
    current.seed_everything(456)
    reference_hard = old_v8.MAPPOActor().eval()
    for key, tensor in reference_hard.state_dict().items():
        torch.testing.assert_close(tensor, hard.state_dict()[key], rtol=0, atol=0)

    with torch.inference_mode():
        easy_obs = reset_observations("easy")
        torch.testing.assert_close(easy.actor(easy_obs), reference_easy.actor(easy_obs), rtol=0, atol=0)
        hard_obs = reset_observations("hard")
        logits = hard(hard_obs)
        torch.testing.assert_close(logits, reference_hard(hard_obs), rtol=0, atol=0)
        hard.temperature.fill_(0.55)
        legal = torch.from_numpy(current.action_mask_np(hard_obs.numpy()))
        scaled = hard(hard_obs)
        torch.testing.assert_close(scaled[legal], logits[legal] / 0.55)
        assert torch.all(scaled[~legal] == -1e4)
        hard.temperature.fill_(1.0)
        actors = [torch.jit.script(actor.eval()) for actor in (reference_easy.actor, hard)]
        for actor in actors:
            for _ in range(15):
                actor(hard_obs)
        timings = [[], []]
        for round_index in range(9):
            for i in (range(2) if round_index % 2 == 0 else reversed(range(2))):
                start = perf_counter()
                for _ in range(25):
                    actors[i](hard_obs)
                timings[i].append(1000 * (perf_counter() - start) / 25)
    stats = dict(batch=hard_obs.shape[0], cpu_threads=torch.get_num_threads(),
                 median_ms_v10=median(timings[0]), median_ms_candidate=median(timings[1]))
    print("PASS seeded Easy parity, v8 Hard parity at T=1, Hard temperature and legal mask", flush=True)
    print("Actor timing:", json.dumps(stats), flush=True)
    return stats


def main():
    torch.set_num_threads(2)
    cells = {label: code_cells(path) for label, path in NOTEBOOKS.items()}
    baseline, candidate = cells["v10"], cells["candidate"]
    assert baseline.keys() == candidate.keys() and len(candidate) == 13
    for index, code in candidate.items():
        compile(code, f"candidate_cell_{index}", "exec")
        if index not in (12, 16):
            assert code == baseline[index], index
    print(f"Battle-Zones {bz.__version__}, torch {torch.__version__}", flush=True)
    print("PASS all 13 code cells compile and evaluation matches v10", flush=True)

    with tempfile.TemporaryDirectory(prefix="mappo_v11_verify_") as tmp:
        directory = Path(tmp)
        modules = {label: model_module(label, code, directory) for label, code in cells.items()}
        current = modules["candidate"]
        timings = compare_architectures(modules["v8"], modules["v10"], current)
        current.SMOKE_TEST = True
        current.OUT_DIR = str(directory)
        exec(compile(candidate[18], "notebook_training_cell", "exec"), current.__dict__)
        exec(compile(candidate[20], "notebook_export_validation_cell", "exec"), current.__dict__)

        for setting in ("easy", "hard"):
            actor = torch.jit.load(str(current.RUN_DIR / f"mappo_{setting}.pt"), map_location="cpu")
            weights = torch.load(current.RUN_DIR / f"mappo_{setting}_state.pt",
                                 map_location="cpu", weights_only=True)
            assert actor.state_dict().keys() == {
                key.removeprefix("actor.") for key in weights if key.startswith("actor.")
            }
            for key, tensor in actor.state_dict().items():
                torch.testing.assert_close(tensor, weights[f"actor.{key}"], rtol=0, atol=0)
            assert current.histories[setting] and current.training_diagnostics[setting]["env_steps"] > 0
            assert all(np.isfinite(row["critic_loss"]) for row in current.histories[setting])
        print("PASS TorchScript parameters and buffers match both freshly trained checkpoints", flush=True)

        result = dict(
            benchmark=timings, training_seconds=current.train_seconds_used,
            training_seconds_by_setting=current.training_seconds_by_setting,
            training_diagnostics=current.training_diagnostics,
            training_opponent_episodes=current.training_opponent_episodes,
        )
    result_path = Path(__file__).with_name("mappo_v11_smoke_20261207.json")
    result_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {result_path.name}", flush=True)


if __name__ == "__main__":
    main()
