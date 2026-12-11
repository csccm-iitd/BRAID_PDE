#!/bin/bash
# RB 2D references with Dedalus (Newton/NLBVP), plus checks against Wen, Goluskin & Doering (2022).
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."
MM="micromamba run -n dedalus python -u scripts/references/dedalus_rb2d.py"
for Ra in 4500 5000 5500; do
  $MM --Ra $Ra --L 4 --n 1 2 3 --Nx 64 --Nz 32 --out references/rb2d/Ra$Ra > logs/dedalus_Ra$Ra.log 2>&1 &
done
$MM --Ra 4500 5000 --L 2 --n 1 --Nx 32 --Nz 32 --out references/rb2d/check_wgd2022 > logs/dedalus_check.log 2>&1 &
$MM --Ra 5000 --L 2 --n 1 --Nx 48 --Nz 48 --out references/rb2d/check_resolution > logs/dedalus_res.log 2>&1 &
wait
echo "dedalus rb2d done"
