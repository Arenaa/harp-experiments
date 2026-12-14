#!/usr/bin/env bash
# Unpack traffic matrices and optima into HARP/ from data/*.tar.gz
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p HARP/traffic_matrices HARP/results

if [[ -f data/geant_traffic_matrices.tar.gz ]]; then
  tar -xzf data/geant_traffic_matrices.tar.gz -C HARP/traffic_matrices
  echo "unpacked GEANT traffic matrices"
else
  echo "missing data/geant_traffic_matrices.tar.gz (see README for Box download)"
fi

if [[ -f data/abilene_traffic_matrices.tar.gz ]]; then
  tar -xzf data/abilene_traffic_matrices.tar.gz -C HARP/traffic_matrices
  echo "unpacked Abilene traffic matrices"
else
  echo "missing data/abilene_traffic_matrices.tar.gz"
fi

if [[ -f data/results_optima.tar.gz ]]; then
  tar -xzf data/results_optima.tar.gz -C HARP
  echo "unpacked results/optima"
fi

echo "done. GEANT pkls: $(find HARP/traffic_matrices/geant -name 't*.pkl' 2>/dev/null | wc -l)"
echo "       Abilene pkls: $(find HARP/traffic_matrices/abilene -name 't*.pkl' 2>/dev/null | wc -l)"
