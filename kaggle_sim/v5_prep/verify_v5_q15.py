"""verify_v5_q15.py - Fast (<2s) compile, dry-run patch, and reward_fn unit check for v5_bastion+etax*."""
import os
import py_compile
import sys
import numpy as np

for f in ("/t/kaggle_sim/run_sim.py", "/t/kaggle_sim/sim_queue15.py"):
    py_compile.compile(f, doraise=True)
print("py_compile OK")

run_sim_src = open("/t/kaggle_sim/run_sim.py", encoding="utf-8").read()
head, sep, _ = run_sim_src.partition('exec(compile(src, src_path, "exec")')
assert sep

for variant, coef in (("v5_bastion+etax0.015", 0.015), ("v5_bastion+etax0.025", 0.025)):
    env_old = os.environ.get("VARIANT")
    os.environ["VARIANT"] = variant
    ns = {}
    old_argv, old_cwd = sys.argv[:], os.getcwd()
    try:
        sys.argv = ["run_sim.py", "/t/nb_final_v2/smoke.py", f"/tmp/dryrun_{variant}"]
        exec(compile(head, "run_sim_dry", "exec"), ns)
        patched = ns["src"]
        compile(patched, f"patched_{variant}", "exec")
        assert f"r = r - {coef} * (prev['mb'].sum(1, keepdims=True)" in patched
        # Extract & unit-test patched reward_fn directly with dummy arrays
        i0 = patched.index("def reward_fn(")
        i1 = patched.index("\n\ndef done_flags(")
        rns = {"np": np, "ENEMY": 3}
        exec(patched[i0:i1], rns)
        K, N = 2, 81
        prev = {
            "m": np.ones((K, N), np.float32),
            "mb": np.vstack([np.ones(N, np.float32), np.zeros(N, np.float32)]),
            "x": np.zeros((K, N, 13, 13, 7), np.float32),
        }
        prev["m"][0, 80] = 0.0  # one dead red agent
        out = {"reward": np.zeros((K, N), np.float32), "phi_next": np.zeros((K, N), np.float32)}
        cfg = {"approach_coef": 0.05, "gamma": 0.98, "team_mix": 0.5, "time_coef": 0.005}
        r = rns["reward_fn"](prev, out, cfg)
        assert r.shape == (K, N) and r.dtype == np.float32
        assert abs(r[0, 0] - (-(0.005 + coef))) < 1e-6, r[0, 0]
        assert abs(r[0, 80] - 0.0) < 1e-6, r[0, 80]       # dead red pays 0
        assert abs(r[1, 0] - (-0.005)) < 1e-6, r[1, 0]    # 0 blue alive -> only time_coef
        print(f"PASS {variant}: env0(81 blue)={r[0,0]:.4f}, dead={r[0,80]:.4f}, env1(0 blue)={r[1,0]:.4f}")
    finally:
        os.chdir(old_cwd)
        sys.argv = old_argv
        if env_old is None:
            os.environ.pop("VARIANT", None)
        else:
            os.environ["VARIANT"] = env_old
