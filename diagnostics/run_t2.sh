#!/bin/bash
cd /home/uday/VPTTA/WaveletMambaTTA/diagnostics
export OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in 0 1; do /home/uday/anaconda3/bin/python t2_oracle_latent.py $s 2 > logs/t2_$s.log 2>&1 & done
wait
echo "T2 finished $(date '+%F %T')" >> logs/status.log
