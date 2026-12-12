"""Run the Kaggle-simulation queue CONC at a time inside the GPU container, then evaluate everything."""
import os, subprocess, time, sys
HERE = "/t/kaggle_sim"; NB = "/t/nb_final_v2/smoke.py"
CONC = int(os.environ.get("CONC", "3"))
JOBS = [("final", 0, True), ("final", 1000, True), ("final", 2000, True)] + \
       [(v, off, False) for off in (0, 1000) for v in
        ("v1", "no_mask", "no_attn", "no_combo", "mixed_early", "strong_gated")]
def log(m):
    with open(f"{HERE}/sim_queue.log", "a") as f: f.write(time.strftime("%H:%M:%S ") + m + "\n")
running = []
todo = [j for j in JOBS if not os.path.exists(f"{HERE}/{j[0]}_o{j[1]}/DONE")]
log(f"{len(todo)} runs")
while todo or running:
    running = [(p, n) for p, n in running if p.poll() is None or log(f"finished {n} exit {p.returncode}")]
    try: CONC = int(open(f"{HERE}/conc.txt").read())
    except Exception: pass
    while todo and len(running) < CONC:
        v, off, easy = todo.pop(0); name = f"{v}_o{off}"
        env = dict(os.environ, VARIANT=v, SEED_OFF=str(off), OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
        if not easy: env["SKIP_EASY"] = "1"
        cmd = f"python -u run_sim.py {NB} {HERE}/{name} > {HERE}/{name}.log 2>&1 && touch {HERE}/{name}/DONE"
        running.append((subprocess.Popen(cmd, shell=True, cwd=HERE, env=env), name)); log("started " + name)
    time.sleep(20)
log("TRAINING DONE")
r = subprocess.run(f"python -u eval_sim.py > {HERE}/eval.log 2>&1", shell=True, cwd=HERE)
log(f"eval exit {r.returncode}"); log("ALL DONE")
