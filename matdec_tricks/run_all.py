"""Overnight pipeline (resumable - finished runs and evaluations are skipped):

  stage 1  every trick of TRICKS alone (baseline included), SEEDS seeds, MINUTES each, CONC at a time
  eval     rl_ablation/eval_ladders.py on every run (held-out ladder + base, reporting only)
  select   aggregate.py picks the tricks that raise the held-out *ladder* score (never the base score)
  stage 2  'combo' = those tricks together, COMBO_SEEDS seeds; eval; aggregate -> RESULTS.md

ROUND=3 adds a confirmation stage between screening and the combo (against the winner's curse):
  confirm  the CONFIRM_K best tricks of the screen (ladder delta > 0) and the baseline get CONFIRM_SEEDS
           fresh seeds; the combo then takes only tricks that are better on the screen seeds AND on the
           fresh seeds (aggregate.py writes confirm.json, then combo.json).

    MINUTES=20 CONC=3 SEEDS=1,2,3,4 COMBO_SEEDS=1,2,3,4,5,6 python run_all.py <runs_dir>
    ROUND=3 ... CONFIRM_SEEDS=5,6,7,8 EVAL_CONC=4 python run_all.py <runs_dir>

ROUND=4 (long runs, learning curves; see ROUND4.md): the runs of RUNS4, MINUTES each, CONC at a time, while
eval_curve.py evaluates checkpoints at the CURVE_MIN minutes with EVAL_CONC_LIVE workers (EVAL_CONC after the
training); then aggregate4.py.
    ROUND=4 MINUTES=180 CONC=3 EVAL_CONC_LIVE=1 EVAL_CONC=4 python run_all.py <runs_dir>
"""
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs"))
MINUTES = os.environ.get("MINUTES", "20")
CONC = int(os.environ.get("CONC", "3"))
SEEDS = [int(s) for s in os.environ.get("SEEDS", "1,2,3,4").split(",")]
COMBO_SEEDS = [int(s) for s in os.environ.get("COMBO_SEEDS", "1,2,3,4,5,6").split(",")]
CONFIRM_SEEDS = [int(s) for s in os.environ.get("CONFIRM_SEEDS", "5,6,7,8").split(",")]
EVAL_CONC = os.environ.get("EVAL_CONC", str(CONC))   # evaluation is not time-budgeted: more processes are fair
ROUND = int(os.environ.get("ROUND", "1"))
ONLY = os.environ.get("TRICKS")                      # e.g. TRICKS=baseline,valuenorm
RUN_SEEDS = os.environ.get("RUN_SEEDS")              # round 4: only these seeds of RUNS4 (smoke tests)
EVAL = os.path.join(HERE, "..", "rl_ablation", "eval_ladders.py")


def log(msg):
    with open(os.path.join(OUT, "runner.log"), "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")


def clear_partial(tags):
    """An interrupted run restarts from scratch: drop its old checkpoints and curve evaluations."""
    for tag in tags:
        d = os.path.join(OUT, tag)
        if os.path.isdir(d) and not os.path.exists(os.path.join(d, "history.json")):
            shutil.rmtree(d)
            log(f"removed the partial run {tag}")


def run_jobs(jobs):
    """jobs: list of (tag, argv). Runs CONC at a time, skipping tags that already have history.json."""
    jobs = [j for j in jobs if not os.path.exists(os.path.join(OUT, j[0], "history.json"))]
    clear_partial([j[0] for j in jobs])
    log(f"{len(jobs)} training runs to do")
    running = []
    while jobs or running:
        while jobs and len(running) < CONC:
            tag, argv = jobs.pop(0)
            lf = open(os.path.join(OUT, tag + ".log"), "w")
            running.append((subprocess.Popen([sys.executable, "-u"] + argv, stdout=lf, stderr=subprocess.STDOUT), lf, tag))
            log(f"started {tag}")
        time.sleep(10)
        for item in list(running):
            p, lf, tag = item
            if p.poll() is not None:
                lf.close()
                running.remove(item)
                log(f"finished {tag} (exit {p.returncode})")


def evaluate():
    base = os.environ.get("BASE_POLICY", "/t/policies/base_policy_hard.pt")
    if not os.path.exists(base):     # the evaluation would crash at the base opponent after all other work
        log(f"ERROR: base policy {base} not found - evaluation skipped")
        raise SystemExit(1)
    log("evaluating")
    with open(os.path.join(OUT, "eval.log"), "a") as lf:
        subprocess.run([sys.executable, "-u", EVAL, OUT], stdout=lf, stderr=subprocess.STDOUT,
                       env=dict(os.environ, CONC=EVAL_CONC, EPISODES=os.environ.get("EPISODES", "16")))
    log("evaluation done")


def round4(script):
    """Long runs + learning curves: eval_curve.py evaluates checkpoints while the training goes on."""
    from matdec_tricks import RUNS4
    base = os.environ.get("BASE_POLICY", "/t/policies/base_policy_hard.pt")
    if not os.path.exists(base):
        log(f"ERROR: base policy {base} not found")
        raise SystemExit(1)
    clear_partial([f"{t}_s{s}" for t, s in RUNS4])   # before the evaluator can see stale checkpoints
    flag = os.path.join(OUT, "TRAINING_DONE")
    if os.path.exists(flag):
        os.remove(flag)                   # a resumed pipeline may still have training to do
    with open(os.path.join(OUT, "eval.log"), "a") as lf:
        ev = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "eval_curve.py"), OUT],
                              stdout=lf, stderr=subprocess.STDOUT, env=dict(os.environ, EVAL_CONC=EVAL_CONC))
        log(f"curve evaluator started (pid {ev.pid})")
        run_jobs([(f"{t}_s{s}", [script, t, str(s), MINUTES, OUT]) for t, s in RUNS4
                  if (not ONLY or t in ONLY.split(",")) and (not RUN_SEEDS or str(s) in RUN_SEEDS.split(","))])
        open(flag, "w").close()
        log("training done - the evaluator now uses EVAL_CONC workers")
        ev.wait()
    log(f"curve evaluation done (exit {ev.returncode})" + ("" if ev.returncode == 0 else
        " - WARNING: some checkpoints were not evaluated, see eval.log; rerun eval_curve.py --once"))
    subprocess.run([sys.executable, os.path.join(HERE, "aggregate4.py"), OUT])
    log("ALL DONE")


def main():
    from matdec_tricks import ACTIVE as TRICKS
    os.makedirs(OUT, exist_ok=True)
    script = os.path.join(HERE, "matdec_tricks.py")
    if ROUND == 4:
        return round4(script)
    names = [t for t in TRICKS if not ONLY or t in ONLY.split(",")]
    run_jobs([(f"{t}_s{s}", [script, t, str(s), MINUTES, OUT]) for s in SEEDS for t in names])   # seed-major
    evaluate()
    subprocess.run([sys.executable, os.path.join(HERE, "aggregate.py"), OUT])
    if ROUND >= 3:
        conf = json.load(open(os.path.join(OUT, "confirm.json")))
        log(f"confirmation: {conf['tricks']} + baseline on seeds {CONFIRM_SEEDS}")
        if conf["tricks"]:
            run_jobs([(f"{t}_s{s}", [script, t, str(s), MINUTES, OUT])
                      for s in CONFIRM_SEEDS for t in ["baseline"] + conf["tricks"]])
            evaluate()
            subprocess.run([sys.executable, os.path.join(HERE, "aggregate.py"), OUT])
    combo_path = os.path.join(OUT, "combo.json")
    combo = json.load(open(combo_path)) if os.path.exists(combo_path) else None
    if combo and combo["overrides"]:
        log(f"stage 2: combo of {combo['tricks']}")
        ov = json.dumps(combo["overrides"])
        run_jobs([(f"combo_s{s}", [script, "combo", str(s), MINUTES, OUT, ov]) for s in COMBO_SEEDS])
        evaluate()
        subprocess.run([sys.executable, os.path.join(HERE, "aggregate.py"), OUT])
    else:
        log(f"stage 2 skipped: {combo.get('reason') if combo else 'no combo.json'}")
    log("ALL DONE")


if __name__ == "__main__":
    main()
