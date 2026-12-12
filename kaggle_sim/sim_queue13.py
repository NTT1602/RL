"""sim_queue13.py - MAT-Dec v5 screening queue: test defensive counter-attack opponent ('bastion')
with and without anti-standoff penalty 'adv0.05'.

Safely waits for QUEUE12 DONE before starting any GPU training so it NEVER interferes with queue12.
Runs 4 hard runs (2 concurrent via conc.txt, ~3h total), evaluates each on 64M via eval_run.py,
then runs eval_v5_steps.py (Step S on 66M + Kaggle-750-iter & T=1/0.7/argmax comparison).
"""
from __future__ import annotations

import os
import subprocess
import time

HERE = "/t/kaggle_sim"
NB_V2 = "/t/nb_final_v2/smoke.py"
SIM_LOG = os.path.join(HERE, "sim_queue.log")

JOBS = [
    ("v5_bastion_o0", "v5_bastion", 0, NB_V2),
    ("v5_bastion+adv0.05_o0", "v5_bastion+adv0.05", 0, NB_V2),
    ("v5_bastion_o1000", "v5_bastion", 1000, NB_V2),
    ("v5_bastion+adv0.05_o1000", "v5_bastion+adv0.05", 1000, NB_V2),
]


def log(m: str) -> None:
    line = time.strftime("%H:%M:%S ") + m
    print(line, flush=True)
    with open(SIM_LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _queue12_finished() -> bool:
    if not os.path.isfile(SIM_LOG):
        return False
    with open(SIM_LOG, encoding="utf-8") as f:
        return any(line.strip().endswith(" QUEUE12 DONE") and len(line.strip()) == 21 for line in f)


def wait_for_queue12() -> None:
    if _queue12_finished():
        return
    log("queue13: waiting for queue12 to finish...")
    while not _queue12_finished():
        time.sleep(30)
    log("queue13: queue12 finished -> starting v5 runs!")


def main() -> None:
    wait_for_queue12()

    todo = [j for j in JOBS if not os.path.exists(f"{HERE}/{j[0]}/DONE")]
    log(f"queue13: {len(todo)} runs")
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
            env = dict(os.environ, VARIANT=v, SEED_OFF=str(off),
                       OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", SKIP_EASY="1")
            cmd = (f"python -u run_sim.py {nb} {HERE}/{name} > {HERE}/{name}.log 2>&1 && "
                   f"touch {HERE}/{name}/DONE && "
                   f"python -u eval_run.py {name} >> {HERE}/{name}.log 2>&1")
            running.append((subprocess.Popen(cmd, shell=True, cwd=HERE, env=env), name))
            log("started " + name)
        time.sleep(30)

    # Run Step S + Kaggle-750-iter + temperature comparison across all 4 v5 runs + v4nb_o0
    eval_names = [j[0] for j in JOBS if os.path.exists(f"{HERE}/{j[0]}/DONE")]
    for extra in ("v4nb_o0", "v4nb_o1000"):
        if os.path.exists(f"{HERE}/{extra}/DONE"):
            eval_names.append(extra)
    if eval_names:
        cmd = "python -u /t/v5_prep/eval_v5_steps.py " + " ".join(eval_names) + " > /t/v5_prep/eval_v5_steps.log 2>&1"
        r = subprocess.run(cmd, shell=True)
        log(f"eval_v5_steps exit {r.returncode}")
    log("QUEUE13 DONE")


if __name__ == "__main__":
    main()
