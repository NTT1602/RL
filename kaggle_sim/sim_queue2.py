"""Queue v2: candidates for a stronger final first, then report ablations. Each run is evaluated when it ends.
Runs whose directory already exists (running or done elsewhere) are skipped."""
import os, subprocess, time
HERE = "/t/kaggle_sim"; NB = "/t/nb_final_v2/smoke.py"
JOBS = [("strong_gated", 0), ("strong_late", 0), ("big_actor", 0), ("lr_anneal", 0),
        ("strong_gated", 1000), ("strong_late", 1000), ("big_actor", 1000), ("lr_anneal", 1000),
        ("final", 2000), ("v1", 0), ("v1", 1000),
        ("no_mask", 0), ("no_attn", 0), ("no_combo", 0), ("mixed_early", 0),
        ("no_mask", 1000), ("no_attn", 1000), ("no_combo", 1000), ("mixed_early", 1000)]
def log(m):
    with open(f"{HERE}/sim_queue.log", "a") as f: f.write(time.strftime("%H:%M:%S ") + m + "\n")
todo = [j for j in JOBS if not os.path.exists(f"{HERE}/{j[0]}_o{j[1]}")]
log(f"queue2: {len(todo)} runs")
running = []
while todo or running:
    still = []
    for p, n in running:
        if p.poll() is None: still.append((p, n))
        else: log(f"finished {n} exit {p.returncode}")
    running = still
    try: conc = int(open(f"{HERE}/conc.txt").read())
    except Exception: conc = 2
    busy = sum(1 for d in os.listdir(HERE) if d.endswith(".log") and os.path.isdir(f"{HERE}/{d[:-4]}")
               and not os.path.exists(f"{HERE}/{d[:-4]}/eval.json") and d[:-4] not in [n for _, n in running]
               and time.time() - os.path.getmtime(f"{HERE}/{d}") < 600)   # runs of the first queue still going
    while todo and len(running) + busy < conc:
        v, off = todo.pop(0); name = f"{v}_o{off}"
        env = dict(os.environ, VARIANT=v, SEED_OFF=str(off), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        if v != "final": env["SKIP_EASY"] = "1"
        cmd = (f"python -u run_sim.py {NB} {HERE}/{name} > {HERE}/{name}.log 2>&1 && touch {HERE}/{name}/DONE && "
               f"python -u eval_run.py {name} >> {HERE}/{name}.log 2>&1")
        running.append((subprocess.Popen(cmd, shell=True, cwd=HERE, env=env), name)); log("started " + name)
    time.sleep(30)
log("QUEUE2 DONE")
