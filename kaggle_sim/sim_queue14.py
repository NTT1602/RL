"""sim_queue14.py - MAT-Dec v5 dual-direction screening queue:
  Direction 1 (v5_timeout):     commander + bastion with Hard training max_cycles=200
                                + terminal timeout penalty -2.0 * (blue_alive / 81).
  Direction 2 (v5_mixed_cresc): Kaggle-proven mixed_early base + light late crescent
                                (20% for p >= 0.60, noise 0.2 -> 0.0 at p >= 0.75)
                                with stage-wise best-checkpoint reset.

Runs 4 Hard jobs (2 concurrent via conc.txt, interleaved so both directions run immediately),
evaluates each on seed 64M via eval_run.py (both stochastic and argmax), and logs QUEUE14 DONE.
"""
from __future__ import annotations

import os
import subprocess
import time

HERE = "/t/kaggle_sim"
NB_V2 = "/t/nb_final_v2/smoke.py"
SIM_LOG = os.path.join(HERE, "sim_queue.log")

JOBS = [
    ("v5_timeout_o0", "v5_timeout", 0, NB_V2),
    ("v5_mixed_cresc_o0", "v5_mixed_cresc", 0, NB_V2),
    ("v5_timeout_o1000", "v5_timeout", 1000, NB_V2),
    ("v5_mixed_cresc_o1000", "v5_mixed_cresc", 1000, NB_V2),
]


def log(m: str) -> None:
    line = time.strftime("%H:%M:%S ") + m
    print(line, flush=True)
    with open(SIM_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> None:
    todo = [j for j in JOBS if not os.path.exists(f"{HERE}/{j[0]}/DONE")]
    log(f"queue14: {len(todo)} runs")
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

    log("QUEUE14 DONE")


if __name__ == "__main__":
    main()
