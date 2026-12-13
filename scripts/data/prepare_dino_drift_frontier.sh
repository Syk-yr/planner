#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export NAVSIM_DEVKIT_ROOT="$PWD"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
if [[ -z ${NAVSIM_EXP_ROOT:-} || ! -d ${NAVSIM_EXP_ROOT} ]]; then
  export NAVSIM_EXP_ROOT="/home/syk/planner/data"
else
  export NAVSIM_EXP_ROOT
fi
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$NAVSIM_EXP_ROOT/navsim}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$NAVSIM_EXP_ROOT/maps}"
export CKPT="${CKPT:-$NAVSIM_EXP_ROOT/ckpt/crzr_drift_ep19.ckpt}"
export W4S_CKPT="${W4S_CKPT:-$NAVSIM_EXP_ROOT/ckpt/w4s_navsim_ep23.ckpt}"
DINO_CACHE="${DINO_CACHE:-$NAVSIM_EXP_ROOT/dino_w4s_cache_v1}"
FRONTIER_POOL_DIR="${FRONTIER_POOL_DIR:-$NAVSIM_EXP_ROOT/frontier_pool}"
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtrain}"
FRONTIER_DEVICE="${FRONTIER_DEVICE:-cuda}"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "用法: $0"
  echo "一次性在严格 FP32 下离线预提取 Frontier 所需的冻结前端与冻结 Shepard 教师输出（memmap .npy，支持断点续提）。"
  echo "环境变量："
  echo "  NAVSIM_EXP_ROOT     实验与缓存根目录（默认 /home/syk/planner/data）"
  echo "  OPENSCENE_DATA_ROOT NAVSIM 日志根目录（默认 \$NAVSIM_EXP_ROOT/navsim）"
  echo "  NUPLAN_MAPS_ROOT    地图根目录（默认 \$NAVSIM_EXP_ROOT/maps）"
  echo "  CKPT                冻结源规划器权重（默认 \$NAVSIM_EXP_ROOT/ckpt/crzr_drift_ep19.ckpt）"
  echo "  W4S_CKPT            World4Scorer 教师权重（默认 \$NAVSIM_EXP_ROOT/ckpt/w4s_navsim_ep23.ckpt）"
  echo "  DINO_CACHE          已有像素+教师特征缓存目录（默认 \$NAVSIM_EXP_ROOT/dino_w4s_cache_v1）"
  echo "  FRONTIER_POOL_DIR   离线 Frontier 缓存输出目录（默认 \$NAVSIM_EXP_ROOT/frontier_pool）"
  echo "  FRONTIER_READY_FILE 就绪指针文件（默认 \$FRONTIER_POOL_DIR/ready.txt）"
  echo "  TRAIN_TEST_SPLIT    数据集划分（默认 navtrain）"
  echo "  BATCH_SIZE          提取批量大小（默认按显存自动选择：>=40GiB->24, >=24GiB->16, >=12GiB->8, <12GiB->4, CPU->2）"
  echo "  NUM_WORKERS         DataLoader 进程数（默认 min(6, nproc)，防止 31 GiB RAM/16 GiB /dev/shm 换页）"
  echo "  LIMIT_TRAIN / LIMIT_VAL  可选：仅提取前 N 条训练/验证样本用于冒烟测试"
  exit 0
fi
if (( $# )); then echo "未识别的参数，请使用 --help" >&2; exit 2; fi

# Query GPU VRAM via nvidia-smi and pick a safe FP32 pre-extraction batch size.
auto_frontier_extract_batch_size() {
  if [[ ${FRONTIER_DEVICE} != cuda* ]] || ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "2"
    return
  fi
  local mem_mib
  mem_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9')
  if [[ -z $mem_mib ]]; then
    echo "2"
    return
  fi
  if (( mem_mib >= 38912 )); then
    echo "24"
  elif (( mem_mib >= 22528 )); then
    echo "16"
  elif (( mem_mib >= 11776 )); then
    echo "8"
  else
    echo "4"
  fi
}

if [[ -z ${BATCH_SIZE:-} ]]; then
  BATCH_SIZE=$(auto_frontier_extract_batch_size)
  vram_mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9' || true)
  echo "[Frontier Pre-Extract] Auto-selected BATCH_SIZE=$BATCH_SIZE (device=$FRONTIER_DEVICE, VRAM=${vram_mib:-N/A} MiB)"
else
  echo "[Frontier Pre-Extract] Using override BATCH_SIZE=$BATCH_SIZE (device=$FRONTIER_DEVICE)"
fi

nproc_val=$(nproc 2>/dev/null || echo 4)
default_workers=$(( nproc_val < 6 ? nproc_val : 6 ))
NUM_WORKERS="${NUM_WORKERS:-$default_workers}"

if [[ ${CONDA_DEFAULT_ENV:-} != plan && -f /home/syk/miniconda3/etc/profile.d/conda.sh ]]; then
  source /home/syk/miniconda3/etc/profile.d/conda.sh
  conda activate plan
fi
set -u
unset DINO_CPU_AFFINITY
export OMP_NUM_THREADS="${FRONTIER_OMP_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${FRONTIER_BLAS_THREADS:-1}"

ready="${FRONTIER_READY_FILE:-$FRONTIER_POOL_DIR/ready.txt}"
mkdir -p -- "$(dirname -- "$ready")"
temporary=$(mktemp -- "$(dirname -- "$ready")/.frontier-ready.XXXXXXXX")
trap 'rm -f -- "$temporary"' EXIT

extra_args=()
if [[ -n ${LIMIT_TRAIN:-} ]]; then extra_args+=(--limit-train "$LIMIT_TRAIN"); fi
if [[ -n ${LIMIT_VAL:-} ]]; then extra_args+=(--limit-val "$LIMIT_VAL"); fi

echo "[Frontier Pre-Extract] CKPT=$CKPT"
echo "[Frontier Pre-Extract] W4S_CKPT=$W4S_CKPT"
echo "[Frontier Pre-Extract] DINO_CACHE=$DINO_CACHE -> FRONTIER_POOL_DIR=$FRONTIER_POOL_DIR (NUM_WORKERS=$NUM_WORKERS)"

python -X faulthandler -m navsim.agents.dino_drift.frontier_pool_cache \
  --checkpoint "$CKPT" \
  --teacher "$W4S_CKPT" \
  --feature-cache "$DINO_CACHE" \
  --output "$FRONTIER_POOL_DIR" \
  --ready-file "$temporary" \
  --train-test-split "$TRAIN_TEST_SPLIT" \
  --batch-size "$BATCH_SIZE" \
  --num-workers "$NUM_WORKERS" \
  --device "$FRONTIER_DEVICE" \
  "${extra_args[@]}"

mv -fT -- "$temporary" "$ready"
echo "Frontier FP32 离线缓存准备完成。索引文件 $ready"
