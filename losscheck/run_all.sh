#!/bin/bash
# Stages run one after another; the parts of one stage run in parallel (at most 2: the GPU is shared).
# A finished part leaves a marker in state/ and is skipped on a restart. Failures go to status.log.
cd /home/uday/VPTTA/WaveletMambaTTA_losses/L/losscheck
export OMP_NUM_THREADS=2 PATH=/home/uday/anaconda3/bin:$PATH
mkdir -p logs state
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say(){ echo "[$(date '+%F %T')] $*" >> status.log; }
job(){ tag=$(echo "$*" | tr ' ' _); [ -f state/$tag ] && return 0; python run.py "$@" > logs/$tag.log 2>&1 && { touch state/$tag; say "done $*"; } || say "FAILED $*"; }
export -f say job
say "started"
job check
printf "screen %s 5\n" 0 1 2 3 4 | xargs -P 2 -I{} bash -c 'job {}'
say "stage screen finished"
for a in L1A L1B L1C L1D; do for s in 0 1 2; do echo "tune $a $s 3"; done; done | xargs -P 2 -I{} bash -c 'job {}'
python select_weights.py > logs/select_weights.log 2>&1 && say "weights chosen: $(tail -1 logs/select_weights.log)" || say "FAILED select_weights"
for a in L1 LA LB LC LD L1A L1B L1C L1D; do for s in 0 1; do echo "test $a $s 2"; done; done | xargs -P 2 -I{} bash -c 'job {}'
say "stage test finished"
best=$(cat results/best_combination.txt)
for r in mamba linear; do for a in L1 $best; do for s in 0 1; do echo "refiner $a $r $s 2"; done; done; done | xargs -P 2 -I{} bash -c 'job {}'
say "stage refiner finished; all finished"
