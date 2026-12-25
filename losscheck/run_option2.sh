#!/bin/bash
# Option 2 only: L1B weight sweep on train data, weight choice, then L1 and L1B on the test set.
# Same job/marker scheme as run_all.sh; at most 2 parts in parallel (shared GPU).
cd /home/uday/VPTTA/WaveletMambaTTA_losses/L/losscheck
export OMP_NUM_THREADS=2 PATH=/home/uday/anaconda3/bin:$PATH
mkdir -p logs state
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say(){ echo "[$(date '+%F %T')] $*" >> status.log; }
job(){ tag=$(echo "$*" | tr ' ' _); [ -f state/$tag ] && return 0; python run.py "$@" > logs/$tag.log 2>&1 && { touch state/$tag; say "done $*"; } || say "FAILED $*"; }
export -f say job
say "option 2 started"
for s in 0 1 2; do echo "tune L1B $s 3"; done | xargs -P 2 -I{} bash -c 'job {}'
python select_weights.py > logs/select_weights.log 2>&1 && say "L1B weight: $(cat results/best_L1B.json)" || { say "FAILED select_weights"; exit 1; }
for a in L1 L1B; do for s in 0 1; do echo "test $a $s 2"; done; done | xargs -P 2 -I{} bash -c 'job {}'
say "option 2 finished"
