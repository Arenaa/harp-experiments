#!/usr/bin/env bash
# Remaining stress tests and metrics, GPU 0 only.
# Scale tests already finished and are skipped by run_stress.py.
set -eo pipefail

export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=16
export PYTHONUNBUFFERED=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO=$ROOT/HARP
LOGS=$ROOT/logs

if [[ -n "${CONDA_SH:-}" && -f "$CONDA_SH" ]]; then
  # shellcheck source=/dev/null
  source "$CONDA_SH"
  conda activate harp
  export PATH="$CONDA_PREFIX/bin:$PATH"
elif command -v conda >/dev/null 2>&1; then
  # shellcheck source=/dev/null
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate harp
  export PATH="$CONDA_PREFIX/bin:$PATH"
fi
hash -r

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGS/schedule.log"; }

cd "$REPO"
cp -a "$ROOT/checkpoints/HARP_geant_full.pkl" "$REPO/HARP_geant_pred_0_8sp.pkl"
cp -a "$ROOT/checkpoints/HARP_abilene_full.pkl" "$REPO/HARP_abilene_pred_0_8sp.pkl"

log "resume stress tests on GPU 0: hotspot, double-link, node"
python3 "$ROOT/run_stress.py" all 2>&1 | tee -a "$LOGS/stress.log"
date -Is > "$LOGS/stress.done"
log "stress tests done"

log "failure diagnosis and extra metrics"
python3 "$ROOT/run_diagnose.py" all 2>&1 | tee "$LOGS/diagnose.log"
date -Is > "$LOGS/diagnose.done"
log "queue finished"
