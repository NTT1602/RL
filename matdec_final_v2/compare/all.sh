cd /t/nb_final_v2/compare
bash run_one.sh v1 & bash run_one.sh v2 & wait
python -u eval_cmp.py > eval.log 2>&1; echo "EVAL EXIT $?" >> eval.log; echo ALL DONE >> eval.log
