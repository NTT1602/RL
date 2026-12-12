set -euo pipefail

runtime="${RL_DIAGNOSTICS_RUNTIME:-$PWD/notebook_output/diagnostics/runtime}"
mkdir -p "$runtime"
python3 -m venv "$runtime/venv"
python="$runtime/venv/bin/python"

"$python" -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0'
"$python" -m pip install --no-cache-dir 'magent2==0.3.4' pillow

"$python" - "$runtime" <<'PY'
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

root = Path(sys.argv[1]).resolve()
with ZipFile('battle_zones.zip') as archive:
    for member in archive.infolist():
        if member.is_dir() or not member.filename.startswith('battle_zones/'):
            continue
        destination = (root / member.filename).resolve()
        if not destination.is_relative_to(root):
            raise ValueError(f'Archive entry outside workspace: {member.filename}')
        destination.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as source, destination.open('wb') as target:
            shutil.copyfileobj(source, target)
PY

"$python" -m pip install --no-cache-dir "$runtime/battle_zones"
"$python" -B -c 'import battle_zones as bz; env = bz.parallel_env("hard"); print(bz.__version__, len(env.reset(seed=26011)[0])); env.close()'
