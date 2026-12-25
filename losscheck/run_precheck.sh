#!/bin/bash
# Pre-checks only (Experiments 1 and 2 + gradient check). Stops afterwards; nothing else starts.
cd /home/uday/VPTTA/WaveletMambaTTA_losses/L/losscheck
export OMP_NUM_THREADS=2 PATH=/home/uday/anaconda3/bin:$PATH PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p logs state
say(){ echo "[$(date '+%F %T')] $*" >> status.log; }
job(){ tag=$(echo "$*" | tr ' ' _); [ -f state/$tag ] && return 0; python run.py "$@" > logs/$tag.log 2>&1 && { touch state/$tag; say "done $*"; } || say "FAILED $*"; }
export -f say job
say "pre-checks started (only the pre-checks; at most 2 parts at a time)"
printf "screen %s 5\n" 0 1 2 3 4 | xargs -P 2 -I{} bash -c 'job {}'
say "pre-checks finished"
