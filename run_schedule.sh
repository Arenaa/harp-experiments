#!/usr/bin/env bash
# One-GPU HARP queue. GPU 0 only.
# Reproduction first, then the stress tests from the proposal.
# Re-running this script skips stages whose marker file already exists.
set -eo pipefail

export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=16
export PYTHONUNBUFFERED=1
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO=$ROOT/HARP
LOGS=$ROOT/logs
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$ROOT/conda_pkgs}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$ROOT/pip_cache}"
export TMPDIR="${TMPDIR:-$ROOT/tmp}"
mkdir -p "$LOGS" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$TMPDIR" "$ROOT/checkpoints"

AB_TRAIN_END=12096
AB_VAL_END=14112
AB_TEST_END=16128
GE_TRAIN_END=8079
GE_VAL_END=9425
GE_TEST_END=10772
FAIL_N=200
LOOPS=3
HP="--epochs 100 --lr 0.007 --batch_size 32 --num_paths_per_pair 8 \
    --num_transformer_layers 2 --num_gnn_layers 3 \
    --num_mlp1_hidden_layers 1 --num_mlp2_hidden_layers 1"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOGS/schedule.log"; }

if [[ -n "${CONDA_SH:-}" && -f "$CONDA_SH" ]]; then
  # shellcheck source=/dev/null
  source "$CONDA_SH"
elif command -v conda >/dev/null 2>&1; then
  # shellcheck source=/dev/null
  source "$(conda info --base)/etc/profile.d/conda.sh"
fi

activate_harp() {
  conda activate harp
  export PATH="$CONDA_PREFIX/bin:$PATH"
  hash -r
}

mark() { date -Is > "$LOGS/$1.done"; }

if [[ ! -f "$LOGS/setup.done" ]]; then
  log "setup: conda env harp, torch 2.1 cu121, on GPU 0"
  if ! conda env list | awk '{print $1}' | grep -qx harp; then
    conda create -y -n harp python=3.10
  fi
  activate_harp
  python -m pip install --upgrade pip
  python -m pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121
  python -m pip install --no-index torch-scatter -f https://data.pyg.org/whl/torch-2.1.0+cu121.html
  python -m pip install -r "$REPO/requirements.txt" || {
    log "pinned requirements failed; installing compatible versions"
    python -m pip install "networkx==3.0" "numpy==1.24.4" "scipy==1.11.4" "torch_geometric==2.4.0" "tqdm==4.66.1"
  }
  python - << 'PY'
import torch, torch_scatter
from scipy.optimize import linprog
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
print("scatter", torch_scatter.__version__ if hasattr(torch_scatter, "__version__") else "ok")
print("highs", linprog([1], bounds=[(1, None)], method="highs").fun)
PY
  mark setup
  log "setup done"
else
  activate_harp
  log "setup already done"
fi

if [[ ! -f "$LOGS/data.done" ]]; then
  log "data: Abilene archive and GEANT traffic matrices"
  cd "$REPO/prepare_abilene"
  if [[ ! -f X01 ]]; then
    wget -c -O AbileneTM-all.tar "https://www.cs.utexas.edu/~yzhang/research/AbileneTM/AbileneTM-all.tar"
    tar -xvf AbileneTM-all.tar
    gunzip -f ./*.gz || true
  fi
  if [[ ! -f "$REPO/traffic_matrices/abilene/t100.pkl" ]]; then
    python3 prepare_abilene_harp.py
  fi
  cd "$REPO"
  geant_count=$(find traffic_matrices/geant -name 't*.pkl' -size +0c | wc -l)
  if [[ "$geant_count" -lt 1000 ]]; then
    mkdir -p "$ROOT/downloads"
    wget -c --content-disposition -O "$ROOT/downloads/geant_tm.bin" \
      "https://app.box.com/shared/static/shzgaxnt36org6dmu9q228kzk28numue?dl=1"
    python3 - << PY
import os, shutil, tarfile, zipfile
from pathlib import Path
root = Path(r"$ROOT")
src = root / "downloads/geant_tm.bin"
dest = root / "HARP/traffic_matrices/geant"
stage = root / "downloads/geant_unpack"
head = src.read_bytes()[:200]
if head.lstrip().startswith(b"<!") or head.lstrip().startswith(b"<html") or b"<!DOCTYPE" in head[:80]:
    raise SystemExit(f"GEANT download is HTML, not data: {head[:120]!r}")
if stage.exists():
    shutil.rmtree(stage)
stage.mkdir(parents=True)
if zipfile.is_zipfile(src):
    zipfile.ZipFile(src).extractall(stage)
elif tarfile.is_tarfile(src):
    tarfile.open(src).extractall(stage)
else:
    stage = src.parent
n = 0
dest.mkdir(parents=True, exist_ok=True)
for dirpath, _, files in os.walk(stage if stage.is_dir() else stage.parent):
    for name in files:
        if name.startswith("t") and name.endswith(".pkl"):
            shutil.copy2(os.path.join(dirpath, name), dest / name)
            n += 1
print("geant pkl files copied", n)
if n < 1000:
    raise SystemExit("GEANT unpack produced too few traffic matrices")
PY
  fi
  wc -l manifest/*.txt | tee -a "$LOGS/schedule.log"
  mark data
  log "data done"
else
  log "data already done"
fi

cd "$REPO"

if [[ ! -f "$LOGS/opt.done" ]]; then
  log "optimal MLU with HiGHS: Abilene 0-${AB_TEST_END}"
  python3 frameworks/highs_mlu.py --num_paths_per_pair 8 --opt_start_idx 0 \
      --opt_end_idx "$AB_TEST_END" --topo abilene --framework gurobi \
      2>&1 | tee "$LOGS/opt_abilene.log"
  log "optimal MLU with HiGHS: GEANT 0-${GE_TEST_END}"
  python3 frameworks/highs_mlu.py --num_paths_per_pair 8 --opt_start_idx 0 \
      --opt_end_idx "$GE_TEST_END" --topo geant --framework gurobi \
      2>&1 | tee "$LOGS/opt_geant.log"
  mark opt
  log "optimal MLU done"
else
  log "optimal MLU already done"
fi

if [[ ! -f "$LOGS/train_abilene.done" ]]; then
  log "train Abilene, 100 epochs, GPU 0"
  python3 run_harp.py --topo abilene --mode train $HP --num_for_loops $LOOPS \
      --train_clusters 0 --train_start_indices 0 --train_end_indices $AB_TRAIN_END \
      --val_clusters 0 --val_start_indices $AB_TRAIN_END --val_end_indices $AB_VAL_END \
      --framework harp --pred 0 --dynamic 0 2>&1 | tee "$LOGS/train_abilene.log"
  cp -a HARP_abilene_pred_0_8sp.pkl "$ROOT/checkpoints/HARP_abilene_full.pkl"
  mark train_abilene
  log "Abilene training done"
else
  log "Abilene training already done"
fi

if [[ ! -f "$LOGS/train_geant.done" ]]; then
  log "train GEANT, 100 epochs, GPU 0"
  python3 run_harp.py --topo geant --mode train $HP --num_for_loops $LOOPS \
      --train_clusters 0 --train_start_indices 0 --train_end_indices $GE_TRAIN_END \
      --val_clusters 0 --val_start_indices $GE_TRAIN_END --val_end_indices $GE_VAL_END \
      --framework harp --pred 0 --dynamic 0 2>&1 | tee "$LOGS/train_geant.log"
  cp -a HARP_geant_pred_0_8sp.pkl "$ROOT/checkpoints/HARP_geant_full.pkl"
  mark train_geant
  log "GEANT training done"
else
  log "GEANT training already done"
fi

if [[ ! -f "$LOGS/test.done" ]]; then
  log "intact test"
  cp -a "$ROOT/checkpoints/HARP_abilene_full.pkl" HARP_abilene_pred_0_8sp.pkl
  cp -a "$ROOT/checkpoints/HARP_geant_full.pkl" HARP_geant_pred_0_8sp.pkl
  python3 run_harp.py --topo abilene --mode test --num_paths_per_pair 8 --num_for_loops $LOOPS \
      --test_cluster 0 --test_start_idx $AB_VAL_END --test_end_idx $AB_TEST_END \
      --framework harp --pred 0 --dynamic 0 2>&1 | tee "$LOGS/test_abilene.log"
  python3 run_harp.py --topo geant --mode test --num_paths_per_pair 8 --num_for_loops $LOOPS \
      --test_cluster 0 --test_start_idx $GE_VAL_END --test_end_idx $GE_TEST_END \
      --framework harp --pred 0 --dynamic 0 2>&1 | tee "$LOGS/test_geant.log"
  mark test
  log "intact test done"
else
  log "intact test already done"
fi

if [[ ! -f "$LOGS/fail.done" ]]; then
  log "single-link failures, first ${FAIL_N} test matrices"
  cp -a "$ROOT/checkpoints/HARP_abilene_full.pkl" HARP_abilene_pred_0_8sp.pkl
  cp -a "$ROOT/checkpoints/HARP_geant_full.pkl" HARP_geant_pred_0_8sp.pkl
  python3 run_failures.py --topo abilene --num_paths_per_pair 8 --num_for_loops $LOOPS \
      --test_start_idx $AB_VAL_END --test_end_idx $((AB_VAL_END + FAIL_N)) \
      --pred 0 --test_cluster 0 2>&1 | tee "$LOGS/fail_abilene.log"
  python3 run_failures.py --topo geant --num_paths_per_pair 8 --num_for_loops $LOOPS \
      --test_start_idx $GE_VAL_END --test_end_idx $((GE_VAL_END + FAIL_N)) \
      --pred 0 --test_cluster 0 2>&1 | tee "$LOGS/fail_geant.log"
  mark fail
  log "single-link failures done"
else
  log "single-link failures already done"
fi

if [[ ! -f "$LOGS/ablation.done" ]]; then
  log "GEANT ablation, RAU off"
  python3 run_harp.py --topo geant --mode train $HP --num_for_loops 0 \
      --train_clusters 0 --train_start_indices 0 --train_end_indices $GE_TRAIN_END \
      --val_clusters 0 --val_start_indices $GE_TRAIN_END --val_end_indices $GE_VAL_END \
      --framework harp --pred 0 --dynamic 0 2>&1 | tee "$LOGS/train_geant_norau.log"
  cp -a HARP_geant_pred_0_8sp.pkl "$ROOT/checkpoints/HARP_geant_norau.pkl"
  HARP_OUT_TAG=norau python3 run_harp.py --topo geant --mode test --num_paths_per_pair 8 --num_for_loops 0 \
      --test_cluster 0 --test_start_idx $GE_VAL_END --test_end_idx $GE_TEST_END \
      --framework harp --pred 0 --dynamic 0 \
      2>&1 | tee "$LOGS/test_geant_norau_tagged.log"
  mark ablation
  log "ablation done; full GEANT checkpoint restored next"
else
  log "ablation already done"
fi

cp -a "$ROOT/checkpoints/HARP_geant_full.pkl" "$REPO/HARP_geant_pred_0_8sp.pkl"
cp -a "$ROOT/checkpoints/HARP_abilene_full.pkl" "$REPO/HARP_abilene_pred_0_8sp.pkl"

if [[ ! -f "$LOGS/stress.done" ]]; then
  log "stress tests: scale, hotspot, double-link, node"
  python3 "$ROOT/run_stress.py" all 2>&1 | tee "$LOGS/stress.log"
  mark stress
  log "stress tests done"
else
  log "stress tests already done"
fi

if [[ ! -f "$LOGS/diagnose.done" ]]; then
  log "failure diagnosis and extra metrics"
  python3 "$ROOT/run_diagnose.py" all 2>&1 | tee "$LOGS/diagnose.log"
  mark diagnose
  log "diagnosis done"
else
  log "diagnosis already done"
fi

log "queue finished"
