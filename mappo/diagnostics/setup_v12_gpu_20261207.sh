#!/usr/bin/env bash
set -euo pipefail

runtime="$HOME/.cache/rl_mappo_20261207_cuda"
python="$runtime/venv/bin/python"
test -c /dev/dxg
/usr/lib/wsl/lib/nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv

if [[ ! -x "$python" ]]; then
    python3 -m venv "$runtime/venv"
fi

echo "Installing PyTorch 2.11.0 with CUDA 13.0 in $runtime/venv"
"$python" -m pip install --disable-pip-version-check --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cu130 'torch==2.11.0+cu130'
"$python" -m pip install --disable-pip-version-check --no-cache-dir 'magent2==0.3.4' matplotlib ipython

"$python" -B - <<'PY'
import torch

assert torch.cuda.is_available(), "CUDA is unavailable in the WSL PyTorch runtime"
data = torch.randn(17, 7, 13, 13, device="cuda")
conv = torch.nn.Conv2d(7, 24, 3, padding=1).cuda()
with torch.autocast(device_type="cuda", dtype=torch.float16):
    logits = conv(data)
assert logits.dtype == torch.float16 and torch.isfinite(logits).all()
torch.cuda.synchronize()
print("CUDA preflight passed:", torch.__version__, torch.cuda.get_device_name(),
      "compute capability", torch.cuda.get_device_capability())
PY
