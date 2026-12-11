#!/bin/bash
# Gibbs-temperature sensitivity, Bratu 1D: β × {0.25, 0.5, 2, 4} with γ/β fixed, 3 seeds (the final
# runs b1d_s0-2 are β × 1), then amortised and refined scores for every run.
#   bash runs/final/run_beta_sweep.sh
export OMP_NUM_THREADS=3 PYTHONUNBUFFERED=1
cd "$(dirname "$0")/../.."
mkdir -p logs
O=runs/final/beta_sweep
for x in 0.25 0.5 2 4; do
  b=$(python -c "print(0.05*$x)"); g=$(python -c "print(5.0*$x)")
  for s in 0 1 2; do
    python -W ignore -m braid.cli configs/bratu1d.yaml seed=$s objective.beta=$b objective.gamma=$g tag=x${x}_s$s --out $O > logs/beta_x${x}_s$s.log 2>&1 &
  done
done
wait
for x in 0.25 0.5 2 4; do
  python -W ignore scripts/refined_scores.py $O/x${x}_s0 $O/x${x}_s1 $O/x${x}_s2 > logs/beta_x${x}_scores.log 2>&1
done
python -W ignore scripts/refined_scores.py runs/final/bratu1d/b1d_s0 runs/final/bratu1d/b1d_s1 runs/final/bratu1d/b1d_s2 > logs/beta_x1_scores.log 2>&1
echo "beta sweep finished"
