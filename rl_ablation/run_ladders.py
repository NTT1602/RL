"""Run every rung of both ladders for 3 seeds, CONC runs at a time, seed-major (seed 1 of every rung
first) so that partial results are already complete ladders. Finished runs are skipped (resumable).

    MINUTES=20 CONC=3 SEEDS=1,2,3 FAMILIES=pg,q python run_ladders.py <out_dir>
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs")
MINUTES = os.environ.get("MINUTES", "20")
CONC = int(os.environ.get("CONC", "3"))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "1,2,3").split(",")]
FAMILIES = os.environ.get("FAMILIES", "pg,q").split(",")
RUNGS = [int(r) for r in os.environ.get("RUNGS", "0,1,2,3,4,5,6,7").split(",")]


def log(msg):
    with open(os.path.join(OUT, "runner.log"), "a") as f:
        f.write(time.strftime("%H:%M:%S ") + msg + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = [(fam, r, s) for s in SEEDS for r in RUNGS for fam in FAMILIES
            if not os.path.exists(os.path.join(OUT, f"{fam}{r}_s{s}", "history.json"))]
    log(f"start: {len(jobs)} runs, {MINUTES} min each, {CONC} at a time")
    running = []
    while jobs or running:
        while jobs and len(running) < CONC:
            fam, r, s = jobs.pop(0)
            lf = open(os.path.join(OUT, f"{fam}{r}_s{s}.log"), "w")
            p = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "ablate.py"), fam, str(r), str(s), MINUTES, OUT],
                                 stdout=lf, stderr=subprocess.STDOUT)
            running.append((p, lf, f"{fam}{r}_s{s}"))
            log(f"started {fam}{r}_s{s}")
        time.sleep(10)
        for item in list(running):
            p, lf, tag = item
            if p.poll() is not None:
                lf.close()
                running.remove(item)
                log(f"finished {tag} (exit {p.returncode})")
    log("ALL RUNS DONE")


if __name__ == "__main__":
    main()
