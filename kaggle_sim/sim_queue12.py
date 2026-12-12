"""Queue 12: (1) the real v4 Kaggle notebook (nb_final_v4/smoke.py) simulated for 840 hard iterations, to check
it matches cmd_sched+adv; easy is v2 unchanged and skipped. (2) cmd_sched+adv2 (fix for the hedgehog standoff).
Each run is evaluated when it ends. Runs whose directory already exists are skipped."""
import os, subprocess, time
HERE = "/t/kaggle_sim"
NB_V2, NB_V4 = "/t/nb_final_v2/smoke.py", "/t/nb_final_v4/smoke.py"
# (run name, VARIANT, SEED_OFF, notebook)
JOBS = [("v4nb_o0", "final", 0, NB_V4), ("cmd_sched+adv2_o0", "cmd_sched+adv2", 0, NB_V2),
        ("cmd_sched+adv2_o1000", "cmd_sched+adv2", 1000, NB_V2), ("v4nb_o1000", "final", 1000, NB_V4)]
def log(m):
    with open(f"{HERE}/sim_queue.log", "a") as f: f.write(time.strftime("%H:%M:%S ") + m + "\n")
todo = [j for j in JOBS if not os.path.exists(f"{HERE}/{j[0]}")]
log(f"queue12: {len(todo)} runs")
running = []
while todo or running:
    still = []
    for p, n in running:
        if p.poll() is None: still.append((p, n))
        else: log(f"finished {n} exit {p.returncode}")
    running = still
    try: conc = int(open(f"{HERE}/conc.txt").read())
    except Exception: conc = 2
    while todo and len(running) < conc:
        name, v, off, nb = todo.pop(0)
        env = dict(os.environ, VARIANT=v, SEED_OFF=str(off), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", SKIP_EASY="1")
        cmd = (f"python -u run_sim.py {nb} {HERE}/{name} > {HERE}/{name}.log 2>&1 && touch {HERE}/{name}/DONE && "
               f"python -u eval_run.py {name} >> {HERE}/{name}.log 2>&1")
        running.append((subprocess.Popen(cmd, shell=True, cwd=HERE, env=env), name)); log("started " + name)
    time.sleep(30)
log("QUEUE12 DONE")
