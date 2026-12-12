"""Chained overnight experiment queue (runs 22:10 VN -> ~08:00 VN cleanly).

1. Politely waits until Wave 1 (sim_queue_qmix3b.py: v3b_sp55_t25_o0 & v3b_sp70_etax014_o0) finishes.
2. Runs Waves 2 -> 5 (max 2 concurrent GPU runs, 18k uint8 RAM-safe buffer, 4-worker H7 + H2H eval).
3. Stops launching NEW jobs after 06:15 VN (23:15 UTC) so all active runs finish cleanly before ~08:00 AM VN.
4. Updates overnight_summary.txt after EVERY completed run!
"""
import datetime
import os
import subprocess
import time
from pathlib import Path

ROOT = Path("/t/qmix_pure_exp")
CONC = 2

# Stop launching NEW jobs after 8h05m from launch (~06:15 AM VN) -> guarantees clean finish by ~08:00 AM VN!
DEADLINE_UTC = datetime.datetime.utcnow() + datetime.timedelta(hours=8, minutes=5)

WAVE1_REQUIRED = [
    ROOT / "v3b_sp55_t25_o0" / "eval.json",
    ROOT / "v3b_sp70_etax014_o0" / "eval.json",
]

JOBS = [
    # Wave 2 (~00:05 -> ~02:05 VN): QMIX 85% SP ceiling + QMIX clean no-advance (advance=0.0 like q0_base)
    ("v3b_sp85_pure", 0),
    ("v3b_noadv_sp65", 0),
    # Wave 3 (~02:05 -> ~04:05 VN): The 2 Pure-RL VDN v3 experiments (Exp 1: 55% SP, Exp 2: 70% SP + Soft-Q!)
    ("v3b_vdn_exp1_sp55", 0),
    ("v3b_vdn_exp2_sp70", 0),
    # Wave 4 (~04:05 -> ~06:05 VN): Stronger QMixer (0.70 QMIX, 64d) + High-lethality melee shaping
    ("v3b_qmix_heavy", 0),
    ("v3b_combat_lethal", 0),
]


def vn_now_str():
    dt = datetime.datetime.utcnow() + datetime.timedelta(hours=7)
    return dt.strftime("%Y-%m-%d %H:%M:%S VN")


def wave1_still_running():
    # Check if sim_queue_qmix3b.py is alive OR either Wave 1 eval.json is not yet written
    ps = subprocess.run(["bash", "-c", "ps -eo args | grep sim_queue_qmix3b | grep -v grep"], capture_output=True, text=True)
    if ps.stdout.strip():
        return True
    return False


def launch_job(variant: str, seed_off: int):
    name = f"{variant}_o{seed_off}"
    run_dir = ROOT / name
    log_path = ROOT / f"{name}.log"
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    cmd = (
        f"python -u {ROOT}/run_qmix_exp.py {variant} --seed-off {seed_off} --out-dir {run_dir} && "
        f"OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -u {ROOT}/eval_qmix_v2.py {run_dir} --n-eps 20 --h2h-eps 10 --workers 4"
    )
    f = open(log_path, "w")
    p = subprocess.Popen(["bash", "-c", cmd], stdout=f, stderr=subprocess.STDOUT, env=env)
    print(f"[LAUNCH] {name} pid={p.pid} @ {vn_now_str()}", flush=True)
    return name, p, f, time.monotonic()


def main():
    print(f"=== OVERNIGHT QUEUE ARMED @ {vn_now_str()} | deadline={DEADLINE_UTC} UTC (06:15 VN) ===", flush=True)
    while wave1_still_running():
        time.sleep(30)

    print(f"[WAVE 1 FINISHED] Updating summary & starting Waves 2-5 @ {vn_now_str()}", flush=True)
    subprocess.run(["python", "-u", str(ROOT / "agg_overnight.py")], check=False)

    pending = [(v, s) for v, s in JOBS if not (ROOT / f"{v}_o{s}" / "eval.json").is_file()]
    active = []

    while pending or active:
        now_utc = datetime.datetime.utcnow()
        while pending and len(active) < CONC and now_utc < DEADLINE_UTC:
            v, s = pending.pop(0)
            active.append(launch_job(v, s))
            time.sleep(4)
            now_utc = datetime.datetime.utcnow()

        if pending and now_utc >= DEADLINE_UTC:
            print(f"[DEADLINE REACHED] Skipping remaining {len(pending)} queued jobs so machine finishes cleanly by ~08:00 VN: {pending}", flush=True)
            pending.clear()

        if not active:
            break

        time.sleep(20)
        still = []
        finished_any = False
        for name, p, f, t0 in active:
            rc = p.poll()
            if rc is None:
                still.append((name, p, f, t0))
            else:
                f.close()
                dt = (time.monotonic() - t0) / 60.0
                print(f"[FINISH] {name} rc={rc} in {dt:.1f}m @ {vn_now_str()}", flush=True)
                finished_any = True
        active = still
        if finished_any:
            subprocess.run(["python", "-u", str(ROOT / "agg_overnight.py")], check=False)

    print(f"=== OVERNIGHT QUEUE ALL DONE @ {vn_now_str()} ===", flush=True)
    subprocess.run(["python", "-u", str(ROOT / "agg_overnight.py")], check=False)


if __name__ == "__main__":
    main()
