"""sim_queue15.py - Fast 1-seed screening (2 runs, ~1.3h concurrent on RTX 3050):
Real-time per-step enemy-alive tax: -c_e * (blue_alive / 81) * alive on top of v5_bastion (25% bastion).
  1) v5_etax0.015_o0: c_e = 0.015  (V_stall = -(0.005+0.015)/0.02 = -1.00, matches dead_penalty)
  2) v5_etax0.025_o0: c_e = 0.025  (V_stall = -(0.005+0.025)/0.02 = -1.50, stronger push)
"""
from __future__ import annotations

import os
import subprocess
import time

HERE = "/t/kaggle_sim"
NB_V2 = "/t/nb_final_v2/smoke.py"
SIM_LOG = os.path.join(HERE, "sim_queue.log")

JOBS = [
    ("v5_etax0.015_o0", "v5_bastion+etax0.015", 0, NB_V2),
    ("v5_etax0.025_o0", "v5_bastion+etax0.025", 0, NB_V2),
]


def log(m: str) -> None:
    line = time.strftime("%H:%M:%S ") + m
    print(line, flush=True)
    with open(SIM_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    todo = [j for j in JOBS if not os.path.exists(f"{HERE}/{j[0]}/DONE")]
    log(f"queue15: {len(todo)} runs")
    running = []
    while todo or running:
        still = []
        for p, n in running:
            if p.poll() is None:
                still.append((p, n))
            else:
                log(f"finished {n} exit {p.returncode}")
        running = still
        try:
            conc = int(open(f"{HERE}/conc.txt").read().strip())
        except Exception:
            conc = 2
        while todo and len(running) < conc:
            name, v, off, nb = todo.pop(0)
            env = dict(
                os.environ,
                VARIANT=v,
                SEED_OFF=str(off),
                BASTION_SHARE="0.25",
                OMP_NUM_THREADS="2",
                MKL_NUM_THREADS="2",
                SKIP_EASY="1",
            )
            cmd = (
                f"python -u run_sim.py {nb} {HERE}/{name} > {HERE}/{name}.log 2>&1 && "
                f"touch {HERE}/{name}/DONE && "
                f"python -u eval_run.py {name} >> {HERE}/{name}.log 2>&1"
            )
            running.append((subprocess.Popen(cmd, shell=True, cwd=HERE, env=env), name))
            log("started " + name)
        time.sleep(30)

    log("QUEUE15 DONE")


if __name__ == "__main__":
    main()
