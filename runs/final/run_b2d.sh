#!/bin/bash
# Final multi-seed Bratu 2D runs on GPU 1, after the RB 3D float64 seeds (chain pid $1).
export OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
cd "$(dirname "$0")/../.."
while kill -0 "$1" 2>/dev/null; do sleep 60; done
for s in 0 1 2 3 4; do
  python -W ignore -m braid.cli configs/bratu2d.yaml seed=$s tag=b2d_s$s device=cuda:1 --out runs/final/bratu2d > logs/final_b2d_s$s.log 2>&1 &
done
wait
python -W ignore scripts/evaluate_runs.py runs/final/bratu2d/b2d_s*.json --refine > logs/final_b2d_eval.log 2>&1
echo "final Bratu 2D runs finished"
