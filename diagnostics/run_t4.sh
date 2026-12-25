#!/bin/bash
cd /home/uday/VPTTA/WaveletMambaTTA/diagnostics
export OMP_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in 0 1 2; do /home/uday/anaconda3/bin/python t4_supervised_refiner.py $s 3 > logs/t4_$s.log 2>&1 & done
wait
echo "T4 finished $(date '+%F %T')" >> logs/status.log
