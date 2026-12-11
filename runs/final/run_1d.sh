#!/bin/bash
# Final multi-seed runs, 1D benchmarks, with the configs as committed (CPU; 3 threads each).
export OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
cd "$(dirname "$0")/../.."
for s in 0 1 2 3 4; do
  python -W ignore -m braid.cli configs/allen_cahn1d.yaml seed=$s tag=ac_s$s --out runs/final/allen_cahn1d > logs/final_ac_s$s.log 2>&1 &
  python -W ignore -m braid.cli configs/bratu1d.yaml seed=$s tag=b1d_s$s --out runs/final/bratu1d > logs/final_b1d_s$s.log 2>&1 &
done
wait
python -W ignore scripts/evaluate_runs.py runs/final/allen_cahn1d/ac_s*.json runs/final/bratu1d/b1d_s*.json --refine > logs/final_1d_eval.log 2>&1
echo "final 1D runs finished"
