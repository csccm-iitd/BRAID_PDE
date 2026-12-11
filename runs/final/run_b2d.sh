#!/bin/bash
# Bratu 2D, seeds 0-4 in parallel, then network and refined scores for every run.
#   bash runs/final/run_b2d.sh        (DEV defaults to cuda)
export OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
cd "$(dirname "$0")/../.."
mkdir -p logs
DEV=${DEV:-cuda}
for s in 0 1 2 3 4; do
  python -W ignore -m braid.cli configs/bratu2d.yaml seed=$s tag=b2d_s$s device=$DEV --out runs/final/bratu2d > logs/final_b2d_s$s.log 2>&1 &
done
wait
python -W ignore scripts/evaluate_runs.py runs/final/bratu2d/b2d_s*.json --refine > logs/final_b2d_eval.log 2>&1
echo "final Bratu 2D runs finished"
