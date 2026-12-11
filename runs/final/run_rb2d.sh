#!/bin/bash
# Rayleigh–Bénard 2D, seeds 0-2: Fourier×Chebyshev basis decoder with hard boundary constraints,
# float64, and a Gauss–Newton solve of each seeded branch on exact basis jets. The branch bias has
# nodes at Ra 4500/5000/5500, each solved there (continuation from 5000); the model is evaluated
# at the nodes and halfway between them (4750, 5250: not seeded).
#   bash runs/final/run_rb2d.sh [overrides]   (DEV defaults to cuda; SEEDS to "0 1 2", in parallel)
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
cd "$(dirname "$0")/../.."
mkdir -p logs
O=runs/final/rb2d
DEV=${DEV:-cuda}
H="model.bias_nodes=3 evaluate.params=[4500.0,4750.0,5000.0,5250.0,5500.0] dtype=float64 problem.hard_constraints=true problem.deflation=3.0 model.decoder_basis=[16,20] model.decoder_decay=0.5 objective.hypernet_l2=0 objective.beta=0.2 stages.seed_branches.newton.pressure_steps=8 stages.seed_branches.newton.steps=30 stages.seed_branches.newton.point_chunk=500 stages.train_joint.branch_expectation=exact stages.train_joint.params_per_step=4 stages.train_joint.steps=4000 stages.train_joint.lr=1.0e-4 stages.train_joint.lr_final=1.0e-5 stages.train_joint.resample_every=1"
for s in ${SEEDS:-0 1 2}; do
  python -W ignore -m braid.cli configs/rb2d.yaml device=$DEV seed=$s $H "$@" tag=rb2d_s$s --out $O > logs/final_rb2d_s$s.log 2>&1 &
done
wait
echo "rb2d finished"
