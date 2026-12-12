"""Overnight pipeline 07->08/12: finish round 5 (seed 2) and run round 6, then evaluate both.

One queue, CONC trainings at a time (round 5 first). Finished runs (history.json) are skipped and
interrupted ones restart from scratch, so the script can simply be started again.
Afterwards eval_strong.py on round5/runs, then round6/runs (training-side selection, report incl. held-out).

    CONC=3 MIN5=180 MIN6=120 python overnight6.py      (inside the container, cwd /t/matdec_tricks)
"""
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from matdec_tricks import RUNS5, RUNS6  # noqa: E402

CONC = int(os.environ.get("CONC", "3"))
JOBS = [(5, os.path.join(HERE, "round5", "runs"), t, s, os.environ.get("MIN5", "180")) for t, s in RUNS5] + \
       [(6, os.path.join(HERE, "round6", "runs"), t, s, os.environ.get("MIN6", "120")) for t, s in RUNS6]
LOG = os.path.join(HERE, "round6", "overnight.log")


def log(msg):
    with open(LOG, "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def main():
    todo = []
    for rnd, out, t, s, mins in JOBS:
        d = os.path.join(out, f"{t}_s{s}")
        if os.path.exists(os.path.join(d, "history.json")):
            continue
        if os.path.isdir(d):
            shutil.rmtree(d)
            log(f"removed the partial run round{rnd}/{t}_s{s}")
        todo.append((rnd, out, t, s, mins))
    log(f"{len(todo)} trainings to do, CONC {CONC}")
    running = []
    while todo or running:
        while todo and len(running) < CONC:
            rnd, out, t, s, mins = todo.pop(0)
            os.makedirs(out, exist_ok=True)
            lf = open(os.path.join(out, f"{t}_s{s}.log"), "w")
            p = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "matdec_tricks.py"), t, str(s), mins, out],
                                 stdout=lf, stderr=subprocess.STDOUT, env=dict(os.environ, ROUND=str(rnd)))
            running.append((p, lf, f"round{rnd}/{t}_s{s}"))
            log(f"started round{rnd}/{t}_s{s} ({mins} min)")
        time.sleep(15)
        for item in list(running):
            p, lf, tag = item
            if p.poll() is not None:
                lf.close()
                running.remove(item)
                log(f"finished {tag} (exit {p.returncode})")
    log("TRAINING DONE")
    for rnd in (5, 6):
        out = os.path.join(HERE, f"round{rnd}", "runs")
        curve = "30,60,90,120,150" if rnd == 5 else "10,30,60,90"
        with open(os.path.join(HERE, f"round{rnd}", "eval_strong.log"), "w") as lf:
            r = subprocess.run([sys.executable, "-u", os.path.join(HERE, "eval_strong.py"), out], stdout=lf,
                               stderr=subprocess.STDOUT,
                               env=dict(os.environ, CURVE_MIN=curve, EPISODES="20", SEL_EPISODES="12", WORKERS="16"))
        log(f"eval round{rnd} exit {r.returncode}")
    log("ALL DONE")


if __name__ == "__main__":
    main()
