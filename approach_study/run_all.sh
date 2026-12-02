#!/bin/bash
cd /t/approach_study
export THREADS=10
for m in bc weighted coord aux_head combo; do python -u teach.py $m 10 >> run.log 2>&1; done
WORKERS=12 python -u evaluate.py 20 >> run.log 2>&1
echo "ALL DONE" >> run.log
