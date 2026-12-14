#!/usr/bin/env bash
# Launch follow-up experiments across 4 GPUs. Gurobi skipped.
set -eo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO=$ROOT/HARP
LOG=$ROOT/logs/followups
mkdir -p "$LOG"

# Optional: set CONDA_SH to your conda.sh if not on PATH already.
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
export PYTHONUNBUFFERED=1
hash -r
cd "$REPO"

cp -a "$ROOT/checkpoints/HARP_abilene_full.pkl" "$REPO/HARP_abilene_pred_0_8sp.pkl"
cp -a "$ROOT/checkpoints/HARP_geant_full.pkl" "$REPO/HARP_geant_pred_0_8sp.pkl"

echo "[$(date -Is)] launching followups" | tee -a "$LOG/launcher.log"

# GPU0: GEANT 2-week train + failure test
CUDA_VISIBLE_DEVICES=0 nohup python3 "$ROOT/run_followups.py" geant2w \
  >"$LOG/nohup_geant2w.log" 2>&1 &
PID0=$!
echo "geant2w pid $PID0"

# GPU1-3: extra seeds in parallel
CUDA_VISIBLE_DEVICES=1 nohup python3 "$ROOT/run_followups.py" abilene_seed1 \
  >"$LOG/nohup_abilene_seed1.log" 2>&1 &
PID1=$!
echo "abilene_seed1 pid $PID1"

CUDA_VISIBLE_DEVICES=2 nohup python3 "$ROOT/run_followups.py" abilene_seed2 \
  >"$LOG/nohup_abilene_seed2.log" 2>&1 &
PID2=$!
echo "abilene_seed2 pid $PID2"

CUDA_VISIBLE_DEVICES=3 nohup python3 "$ROOT/run_followups.py" geant_seed1 \
  >"$LOG/nohup_geant_seed1.log" 2>&1 &
PID3=$!
echo "geant_seed1 pid $PID3"

wait $PID0 $PID1 $PID2 $PID3
echo "[$(date -Is)] train stages finished" | tee -a "$LOG/launcher.log"

# RAU ablation failures with rescaling (uses existing norau ckpt)
CUDA_VISIBLE_DEVICES=0 nohup python3 "$ROOT/run_followups.py" norau_fail \
  >"$LOG/nohup_norau_fail.log" 2>&1 &
PIDN=$!
echo "norau_fail pid $PIDN"
wait $PIDN
echo "[$(date -Is)] norau_fail finished" | tee -a "$LOG/launcher.log"

# Full test-split single-link failures for original models
CUDA_VISIBLE_DEVICES=0 nohup python3 "$ROOT/run_followups.py" full_fail \
  >"$LOG/nohup_full_fail.log" 2>&1 &
PIDF=$!
echo "full_fail pid $PIDF"
wait $PIDF

echo "[$(date -Is)] all followups finished" | tee -a "$LOG/launcher.log"
python3 "$ROOT/run_followups.py" status | tee -a "$LOG/launcher.log"
