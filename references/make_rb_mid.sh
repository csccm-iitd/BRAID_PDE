#!/bin/bash
# Dedalus references between the bias nodes (Ra 4750, 5250), to test RB 2D/3D amortisation
# away from the parameters the branches are seeded at. The 1-roll state B and the 3D square
# cell are continued from their Ra = 5000 states (Newton from the neighbouring solution);
# 2 and 3 rolls start from the linear modes, as in make_rb2d.sh.
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."
PY="micromamba run -n dedalus python -u"
T=references/tmp_mid; mkdir -p $T logs
for Ra in 4750 5250; do
  ( $PY scripts/references/dedalus_rb2d.py --Ra $Ra --L 4 --n 2 3 --Nx 64 --Nz 32 --out $T/rb2d_$Ra
    $PY scripts/references/dedalus_rb2d.py --Ra $Ra --L 4 --n 1 --Nx 64 --Nz 32 --out $T/rb2d_b_$Ra \
        --guess references/rb2d/Ra5000/rb2d_Ra5000_L4_n1b.npz --tag rb2d_Ra${Ra}_L4_n1b ) > logs/dedalus_mid_rb2d_$Ra.log 2>&1 &
  $PY scripts/references/dedalus_rb2d.py --Ra $Ra --L 2 --n 1 --Nx 32 --Nz 32 --out $T/kpi_$Ra > logs/dedalus_mid_kpi_$Ra.log 2>&1 &
  $PY scripts/references/dedalus_rb3d.py --Ra $Ra --guess references/rb3d/square_Ra5000_L2_N16_Nz24.npz --out $T/rb3d_$Ra > logs/dedalus_mid_rb3d_$Ra.log 2>&1 &
done
wait
echo "dedalus mid references done (in $T; check, then move into references/)"
