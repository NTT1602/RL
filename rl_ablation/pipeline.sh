#!/bin/bash
# overnight: all ladder runs (resumable), then held-out evaluation, then the summary
cd /t/rl_ablation
rm -f /t/rl_ablation/PIPELINE_DONE
MINUTES=20 CONC=3 SEEDS=1,2,3 FAMILIES=pg,q python -u run_ladders.py /t/rl_ablation/runs > /t/rl_ablation/runner_stdout.log 2>&1
CONC=3 EPISODES=16 python -u eval_ladders.py /t/rl_ablation/runs > /t/rl_ablation/eval.log 2>&1
python -u aggregate.py /t/rl_ablation/runs > /t/rl_ablation/summary.txt 2>&1
date > /t/rl_ablation/PIPELINE_DONE
