"""verify_v5_q14.py - Compile + dry-run patch check + 2-iter live smoke test for v5_timeout & v5_mixed_cresc."""
import os
import py_compile
import subprocess
import sys

for f in ("/t/kaggle_sim/run_sim.py", "/t/kaggle_sim/sim_queue14.py"):
    py_compile.compile(f, doraise=True)
print("py_compile OK")

run_sim_src = open("/t/kaggle_sim/run_sim.py", encoding="utf-8").read()
head, sep, _ = run_sim_src.partition('exec(compile(src, src_path, "exec")')
assert sep, "could not locate exec line"

for variant in ("v5_timeout", "v5_mixed_cresc"):
    env_old = os.environ.get("VARIANT")
    os.environ["VARIANT"] = variant
    ns = {}
    old_argv = sys.argv[:]
    old_cwd = os.getcwd()
    try:
        sys.argv = ["run_sim.py", "/t/nb_final_v2/smoke.py", f"/tmp/dryrun_{variant}"]
        exec(compile(head, "run_sim_dry", "exec"), ns)
        patched = ns["src"]
        compile(patched, f"patched_{variant}", "exec")
        if variant == "v5_timeout":
            assert "_TO_CYCLES" in patched and "_TO_COEF" in patched and "out['to_pen']" in patched
        else:
            assert "_C_START" in patched and "crescent stage" in patched
        print(f"dry-run patch & compile OK: {variant} ({len(patched)} chars)")
    finally:
        os.chdir(old_cwd)
        sys.argv = old_argv
        if env_old is None:
            os.environ.pop("VARIANT", None)
        else:
            os.environ["VARIANT"] = env_old

# Live 2-iter runtime smoke test (small TO_CYCLES=10 for v5_timeout so timeout definitely fires!)
smoke_cases = [
    ("v5_timeout", {"VARIANT": "v5_timeout", "SKIP_EASY": "1", "ITERS_HARD": "2", "TO_CYCLES": "10", "OMP_NUM_THREADS": "2"}),
    ("v5_mixed_cresc", {"VARIANT": "v5_mixed_cresc", "SKIP_EASY": "1", "ITERS_HARD": "2", "CRESC_START": "0.5", "CRESC_ZERO_AT": "1.0", "OMP_NUM_THREADS": "2"}),
]
for name, extra_env in smoke_cases:
    env = dict(os.environ, **extra_env)
    out_dir = f"/tmp/smoke_q14_{name}"
    r = subprocess.run(
        ["python", "-u", "/t/kaggle_sim/run_sim.py", "/t/nb_final_v2/smoke.py", out_dir],
        env=env,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        print(f"SMOKE FAILED {name}:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
        sys.exit(1)
    print(f"LIVE SMOKE OK {name}:")
    for line in r.stdout.splitlines():
        if any(k in line for k in ("VARIANT", "MAT-Dec hard", "crescent stage", "PASS TorchScript", "checkpoint")):
            print("  ", line)
