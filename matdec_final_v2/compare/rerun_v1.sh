cd /t/nb_final_v2/compare && rm -rf v1 && mkdir -p v1 && cd v1
sed 's/^SMOKE_TEST = True/SMOKE_TEST = False/' /t/nb_final/smoke.py > smoke_v1.py
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u smoke_v1.py > train.log 2>&1; echo "TRAIN EXIT $?" >> train.log
cd .. ; while ! grep -q "TRAIN EXIT" v2/train.log; do sleep 30; done
python -u eval_cmp.py > eval.log 2>&1; echo "EVAL EXIT $?" >> eval.log; echo ALL DONE >> eval.log
