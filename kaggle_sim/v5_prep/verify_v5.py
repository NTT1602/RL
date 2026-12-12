"""verify_v5.py - Compile check + dry-run rep() check for v5_bastion & v5_bastion+adv0.05 + BastionPolicy self_test."""
import os
import py_compile
import sys

FILES = [
    "/t/kaggle_sim/run_sim.py",
    "/t/kaggle_sim/sim_queue13.py",
    "/t/v5_prep/bastion.py",
    "/t/v5_prep/check_bastion.py",
    "/t/v5_prep/eval_v5_steps.py",
]
for f in FILES:
    py_compile.compile(f, doraise=True)
print("py_compile OK for all 5 files")

sys.path.insert(0, "/t/v5_prep")
import bastion
bastion.self_test()

# Dry-run run_sim.py patching logic (stop right before exec)
run_sim_src = open("/t/kaggle_sim/run_sim.py", encoding="utf-8").read()
head, sep, _ = run_sim_src.partition('exec(compile(src, src_path, "exec")')
assert sep, "could not locate exec line in run_sim.py"

for variant in ("v5_bastion", "v5_bastion+adv0.05"):
    env_old = os.environ.get("VARIANT")
    os.environ["VARIANT"] = variant
    ns = {}
    old_argv = sys.argv[:]
    old_cwd = os.getcwd()
    try:
        sys.argv = ["run_sim.py", "/t/nb_final_v2/smoke.py", "/tmp/dryrun_v5"]
        exec(compile(head, "run_sim_dry", "exec"), ns)
        patched = ns["src"]
        compile(patched, f"patched_{variant}", "exec")
        assert "BastionPolicy" in patched
        if "adv0.05" in variant:
            assert "0.05 * out['still_pen']" in patched
        print(f"dry-run patch & compile OK: {variant} ({len(patched)} chars)")
    finally:
        os.chdir(old_cwd)
        sys.argv = old_argv
        if env_old is None:
            os.environ.pop("VARIANT", None)
        else:
            os.environ["VARIANT"] = env_old
