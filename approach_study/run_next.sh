#!/bin/bash
# 1) smoke tests of the updated notebooks (nothing else running)
for nb in smoke_A_value_based_prsql smoke_A_policy_based_ksupgo; do
  rm -rf /tmp/$nb && mkdir -p /tmp/$nb && cd /tmp/$nb && cp /t/work/$nb.ipynb . &&
  BASE_POLICY_PATH=/t/policies/base_policy_hard.pt timeout 1500 jupyter nbconvert --to notebook --execute --allow-errors \
     --ExecutePreprocessor.timeout=1500 $nb.ipynb --output ${nb}_out.ipynb > nb.log 2>&1
  echo "$nb EXIT $?" >> /t/approach_study/run_next.log; cp ${nb}_out.ipynb /t/work/ 2>/dev/null
done
# 2) passive-opponent imitation, same 10-minute budget as the other methods
cd /t/approach_study
export THREADS=10
for m in passive passive_w; do python -u teach.py $m 10 >> run_next.log 2>&1; done
# 3) evaluation on the same 20 maps, merged into results/eval.json
EVAL_METHODS=passive,passive_w EVAL_TEMPS=1 WORKERS=12 python -u evaluate.py 20 >> run_next.log 2>&1
echo "ALL DONE" >> run_next.log
