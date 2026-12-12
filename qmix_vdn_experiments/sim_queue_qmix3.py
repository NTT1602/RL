"""QMIX v3 Phase-2 Heavy Self-Play + HFlip 360 Combat Symmetry experiment queue (conc=2, RAM-safe)."""
import os
import subprocess
import time
from pathlib import Path

ROOT = Path("/t/qmix_pure_exp")
CONC = 2

JOBS = [
    ("v3_sp70_hflip", 0),
    ("v3_sp80_etax014", 0),
]


def launch_job(variant: str, seed_off: int):
    name = f"{variant}_o{seed_off}"
    run_dir = ROOT / name
    log_path = ROOT / f"{name}.log"
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    cmd = (
        f"python -u {ROOT}/run_qmix_exp.py {variant} --seed-off {seed_off} --out-dir {run_dir} && "
        f"OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u {ROOT}/eval_qmix_v2.py {run_dir} --n-eps 20 --h2h-eps 10 --workers 4"
    )
    f = open(log_path, "w")
    p = subprocess.Popen(["bash", "-c", cmd], stdout=f, stderr=subprocess.STDOUT, env=env)
    print(f"[LAUNCH] {name} pid={p.pid} @ {time.strftime('%H:%M:%S')}", flush=True)
    return name, p, f, time.monotonic()


def main():
    pending = [(v, s) for v, s in JOBS if not (ROOT / f"{v}_o{s}" / "eval.json").is_file()]
    active = []
    print(f"=== QMIX V3 QUEUE START ({len(pending)} jobs, conc={CONC}) @ {time.strftime('%H:%M:%S')} ===", flush=True)

    while pending or active:
        while pending and len(active) < CONC:
            v, s = pending.pop(0)
            active.append(launch_job(v, s))
            time.sleep(3)

        time.sleep(15)
        still = []
        for name, p, f, t0 in active:
            rc = p.poll()
            if rc is None:
                still.append((name, p, f, t0))
            else:
                f.close()
                dt = (time.monotonic() - t0) / 60.0
                print(f"[FINISH] {name} rc={rc} in {dt:.1f}m @ {time.strftime('%H:%M:%S')}", flush=True)
        active = still

    print(f"=== QMIX V3 QUEUE DONE @ {time.strftime('%H:%M:%S')} ===", flush=True)


if __name__ == "__main__":
    main()
