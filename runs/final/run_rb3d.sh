#!/bin/bash
# Rayleigh–Bénard 3D, seeds 0-2, in float64 (the (6,6,10) basis weights cancel, so float32
# Gauss–Newton fits rounding error). Gauss–Newton seeding with exact basis-jet Jacobians,
# symmetric points. Basis jets over chunks of 100 points and a lighter joint stage (2000 points,
# one parameter per step) let the three seeds run together on one 48 GB GPU. The branch bias has
# nodes at Ra 4500/5000/5500, each Gauss–Newton solved there (continuation from 5000); the model
# is evaluated at the nodes and halfway between them (4750, 5250: not seeded).
#   bash runs/final/run_rb3d.sh [overrides]   (DEV defaults to cuda; SEEDS to "0 1 2", in parallel)
export OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
cd "$(dirname "$0")/../.."
mkdir -p logs
O=runs/final/rb3d
DEV=${DEV:-cuda}
S="model.bias_nodes=3 evaluate.params=[4500.0,4750.0,5000.0,5250.0,5500.0] dtype=float64 problem.n_interior=4000 problem.symmetric_points=true model.decoder_basis=[6,6,10] model.decoder_decay=0.5 problem.deflation=3.0 objective.hypernet_l2=1.0e-3 stages.seed_branches.steps=500 stages.seed_branches.lbfgs.fit_steps=300 stages.seed_branches.lbfgs.physics_steps=0 stages.seed_branches.newton.pressure_steps=8 stages.seed_branches.newton.steps=30 stages.seed_branches.newton.point_chunk=100 stages.train_joint.lr=1.0e-5 stages.train_joint.lr_final=1.0e-6 stages.train_joint.params_per_step=1 stages.train_joint.n_interior=2000 stages.train_joint.lr_warmup=0.1 stages.train_joint.branch_expectation=exact stages.train_joint.resample_every=1 stages.train_joint.steps=2000"
run() { s=$1; shift; python -W ignore -m braid.cli configs/rb3d.yaml device=$DEV $S seed=$s "$@" tag=rb3d_s$s --out $O > logs/final_rb3d_s$s.log 2>&1; }
for s in ${SEEDS:-0 1 2}; do run $s "$@" & done
wait
echo "rb3d finished"
