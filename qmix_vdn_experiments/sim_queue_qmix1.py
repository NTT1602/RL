"""3-hour Pure-RL QMIX experiment queue (max 2 concurrent GPU runs in bzgpu).

Runs 6 Kaggle-calibrated Hard runs (316,000 env-steps each = exact Kaggle T4 budget)
in 3 priority-ordered waves of 2 concurrent runs, followed immediately by full 64M
H7 (20 eps/opp) + Random + base_policy (reporting-only) evaluation.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/t/qmix_pure_exp")
CONC = 2

# Priority-ordered 3-wave experiment plan:
# Wave 1: Exact Kaggle baseline (+ target EMA & 8-ep val) vs Clean (no etax, no self-play, noise->0@0.50, lr_end=1e-5)
# Wave 2: Off-policy/Symmetry (n_step=3, vflip_aug, tau=0.003, upd=3) vs Commander/Casualty Fix (approach anneal, cmd/cresc focus, iql=0.65)
# Wave 3: Full Combination (etax=0.0) vs Full Combination + Gentle Etax (etax=0.004 for anti-standoff vs hedgehog)
JOBS = [
    ("q0_base", 0),
    ("q1_clean", 0),
    ("q2_n3_vf", 0),
    ("q3_cmd_app", 0),
    ("q6_combo", 0),
    ("q7_combo_etax004", 0),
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
        f"python -u {ROOT}/eval_qmix.py {run_dir} --n-eps 20 --workers 8"
    )
    f = open(log_path, "w")
    p = subprocess.Popen(["bash", "-c", cmd], stdout=f, stderr=subprocess.STDOUT, env=env)
    print(f"[LAUNCH] {name} pid={p.pid} @ {time.strftime('%H:%M:%S')}", flush=True)
    return name, p, f, time.monotonic()


def main():
    pending = [(v, s) for v, s in JOBS if not (ROOT / f"{v}_o{s}" / "eval.json").is_file()]
    active = []
    print(f"=== QMIX QUEUE1 START ({len(pending)} jobs, conc={CONC}) @ {time.strftime('%H:%M:%S')} ===", flush=True)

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

    print(f"=== QMIX QUEUE1 DONE @ {time.strftime('%H:%M:%S')} ===", flush=True)
    subprocess.run(["python", "-u", str(ROOT / "agg_qmix.py")], check=False)


if __name__ == "__main__":
    main()
