import os, subprocess, sys
for v in ["strong_late", "big_actor", "lr_anneal", "strong_gated", "v1"]:
    code = open("run_sim.py").read().replace('exec(compile(src, src_path, "exec"),', 'compile(src, src_path, "exec"); print("COMPILED"); (lambda *a: None)(')
    code = code.replace('os.makedirs(out_dir, exist_ok=True); os.chdir(out_dir)', '')
    r = subprocess.run([sys.executable, "-c", code, "/t/nb_final_v2/smoke.py", "/tmp/x"], env=dict(os.environ, VARIANT=v),
                       capture_output=True, text=True)
    print(v, "OK" if "COMPILED" in r.stdout else "FAIL " + r.stderr[-300:])
sys.path.insert(0, "/t/work"); import bz_league as L, numpy as np
h = L.HeuristicPolicy("lanchester", seed=1, noise=0.3); h.name = "x"
print("strong heuristic acts:", h.act(np.zeros((81, 13, 13, 7), np.float32)).shape)
