#!/bin/bash
# Copy the web versions of the figures into docs/assets for the page.
set -e
cd "$(dirname "$0")/.."
mkdir -p docs/assets
for f in gibbs_landscape theory_curves bratu1d_bifurcation bratu2d_fields allen_cahn_branches error_indicator fold_behaviour \
         rb2d_rolls rb3d_patterns; do
  [ -f figures/${f}_web.png ] && cp figures/${f}_web.png docs/assets/${f}.png
done
echo "assets: $(ls docs/assets | wc -l) files"
