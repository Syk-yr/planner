#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "用法: bash scripts/data/prepare_dino_drift_frontier.sh"
  echo "默认复用现有全训练集 CRZR，训练缺少的折内 CRZR，按场景覆盖失效的候选与闭环标签。"
  echo "FRONTIER_STEP=dry-run 只检查计划，smoke 在独立目录检查四帧，fit 和 build 分步执行。"
  echo "CKPT、PDM_SOURCE_RUN、DINO_CACHE、PDM_METRIC_CACHE、FRONTIER_POOL_DIR、FRONTIER_READY_FILE 可覆盖路径。"
  echo "EPOCHS、BATCH_SIZE、NUM_WORKERS 控制折内训练。FRONTIER_PRODUCER=fold_0 可单独 fit。"
  exit 0
fi
if (( $# )); then echo "未识别的参数，请使用 --help" >&2; exit 2; fi
if [[ ${CONDA_DEFAULT_ENV:-} != plan && -f /home/syk/miniconda3/etc/profile.d/conda.sh ]]; then
  source /home/syk/miniconda3/etc/profile.d/conda.sh
  conda activate plan
fi
set -u
unset DINO_CPU_AFFINITY
export NAVSIM_DEVKIT_ROOT="$PWD" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$PWD/data}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$NAVSIM_EXP_ROOT/navsim}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$NAVSIM_EXP_ROOT/maps}"
export OMP_NUM_THREADS="${FRONTIER_OMP_THREADS:-1}" OPENBLAS_NUM_THREADS="${FRONTIER_BLAS_THREADS:-1}"
export NVIDIA_TF32_OVERRIDE=0
pool="${FRONTIER_POOL_DIR:-$NAVSIM_EXP_ROOT/frontier_pool}"
exec python -X faulthandler -m scripts.data.prepare_frontier_data \
  --step "${FRONTIER_STEP:-all}" --output "$pool" --ready-file "${FRONTIER_READY_FILE:-$pool/ready.txt}" \
  --checkpoint "${CKPT:-$NAVSIM_EXP_ROOT/ckpt/crzr_drift_ep19.ckpt}" \
  --metrics "${PDM_METRIC_CACHE:-$NAVSIM_EXP_ROOT/pdm_selector_metrics}" \
  --navsim-logs "${PDM_LOG_PATH:-$OPENSCENE_DATA_ROOT/navsim_logs/trainval}" \
  --folds "${FRONTIER_FOLDS:-3}" --epochs "${EPOCHS:-20}" --batch-size "${BATCH_SIZE:-4}" \
  --workers "${NUM_WORKERS:-4}" --device "${FRONTIER_DEVICE:-cuda}" \
  ${FRONTIER_PRODUCER:+--producer "$FRONTIER_PRODUCER"}
