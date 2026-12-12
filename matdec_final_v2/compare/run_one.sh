# $1 = v1|v2 ; runs the notebook's training (15 easy + 40 hard min) in its own folder
set -e
cd /t/nb_final_v2/compare && mkdir -p $1 && cd $1
if [ "$1" = v1 ]; then SRC=/t/nb_final/smoke.py; else SRC=/t/nb_final_v2/smoke.py; fi
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -u $SRC > train.log 2>&1
echo "TRAIN EXIT $?" >> train.log
