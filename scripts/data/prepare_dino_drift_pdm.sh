#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export NAVSIM_DEVKIT_ROOT="$PWD"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NAVSIM_EXP_ROOT="/home/syk/planner/data"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$NAVSIM_EXP_ROOT/navsim}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$NAVSIM_EXP_ROOT/maps}"
export W4S_CKPT="${W4S_CKPT:-$NAVSIM_EXP_ROOT/ckpt/w4s_navsim_ep23.ckpt}"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "用法: $0"
  echo "先从 NAVSIM trainval 标注补齐缺失的 metric cache，再计算固定候选的 PDM 真值和教师目标。"
  echo "输入可通过 PDM_LOG_PATH、NUPLAN_MAPS_ROOT、DINO_CACHE、PDM_SOURCE_RUN、PDM_CHECKPOINT 设置。"
  echo "输出可通过 PDM_METRIC_CACHE、PDM_CACHE、PDM_READY_FILE 设置。PDM_METRIC_WORKERS 与 PDM_WORKERS 分别控制两步的进程数。"
  echo "PDM_TRAIN_LIMIT、PDM_VAL_LIMIT 用于准备子集。子集可指定单独的 PDM_CACHE 或 PDM_READY_FILE。"
  exit 0
fi
if (( $# )); then echo "未识别的参数，请使用 --help" >&2; exit 2; fi

if [[ ${CONDA_DEFAULT_ENV:-} != plan && -f /home/syk/miniconda3/etc/profile.d/conda.sh ]]; then
  source /home/syk/miniconda3/etc/profile.d/conda.sh
  conda activate plan
fi
set -u
unset DINO_CPU_AFFINITY
export OPENBLAS_NUM_THREADS="${PDM_BLAS_THREADS:-1}" OMP_NUM_THREADS="${PDM_OMP_THREADS:-1}"

source_run="${PDM_SOURCE_RUN:-$NAVSIM_EXP_ROOT/crzr_drift_ep20/2026.12.08.22.25.45}"
pool="${PDM_CACHE:-$NAVSIM_EXP_ROOT/crzr_pdm_pool}"
ready="${PDM_READY_FILE:-$pool/ready.txt}"
common=(--run-config "$source_run/code/hydra/config.yaml"
  --feature-cache "${DINO_CACHE:-$NAVSIM_EXP_ROOT/dino_w4s_cache_v1}"
  --metric-cache "${PDM_METRIC_CACHE:-$NAVSIM_EXP_ROOT/pdm_selector_metrics}"
  --val-manifest "${PDM_VAL_MANIFEST:-$PWD/scripts/training/splits/crzr_epoch12_val_512.txt}")
if [[ -n ${PDM_TRAIN_LIMIT:-} ]]; then common+=(--train-limit "$PDM_TRAIN_LIMIT"); fi
if [[ -n ${PDM_VAL_LIMIT:-} ]]; then common+=(--val-limit "$PDM_VAL_LIMIT"); fi

echo "[1/2] 检查并补齐 PDM metric cache"
python -X faulthandler -m navsim.agents.dino_drift.pdm_selector_metrics "${common[@]}" \
  --navsim-logs "${PDM_LOG_PATH:-$OPENSCENE_DATA_ROOT/navsim_logs/trainval}" \
  --map-root "$NUPLAN_MAPS_ROOT" --workers "${PDM_METRIC_WORKERS:-4}"

echo "[2/2] 准备候选、PDM 分项与教师目标"
mkdir -p -- "$(dirname -- "$ready")"
temporary=$(mktemp -- "$(dirname -- "$ready")/.pdm-ready.XXXXXXXX")
trap 'rm -f -- "$temporary"' EXIT
checkpoint=()
if [[ -n ${PDM_CHECKPOINT:-} ]]; then checkpoint=(--checkpoint "$PDM_CHECKPOINT"); fi
python -X faulthandler -m navsim.agents.dino_drift.pdm_pool_cache "${common[@]}" \
  --require-complete-metrics --teacher "$W4S_CKPT" --output "$pool" --ready-file "$temporary" \
  --workers "${PDM_WORKERS:-4}" --device "${PDM_DEVICE:-cuda}" "${checkpoint[@]}"
mv -fT -- "$temporary" "$ready"
echo "训练数据准备完成。索引文件 $ready"
