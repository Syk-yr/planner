#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  echo "用法: bash scripts/data/prepare_dino_drift_frontier.sh [Hydra 参数...]"
  echo "纯数据处理入口（经由 navsim/planning/script/run_dataset_caching.py），不执行模型训练。"
  echo "请先运行 bash scripts/training/run_dino_drift_training.sh crzr-folds 训练缺失的折内 CRZR。"
  echo "默认复用已有的有效数据（像素缓存、仿真缓存、val/calibration 池及校验通过的行），原位覆盖缺失或失效的数据。"
  echo "环境变量: FRONTIER_STEP=build|vision|w4s-scene|plan|smoke, FORCE_CACHE=false|true, FRONTIER_FOLDS=3, FRONTIER_PRODUCER_EPOCHS=20"
  echo "路径变量: NAVSIM_EXP_ROOT, OPENSCENE_DATA_ROOT, NUPLAN_MAPS_ROOT, W4S_CKPT, DINO_CACHE, CKPT, PDM_METRIC_CACHE, FRONTIER_POOL_DIR, FRONTIER_READY_FILE"
  exit 0
fi

if [[ ${CONDA_DEFAULT_ENV:-} != plan && -f /home/syk/miniconda3/etc/profile.d/conda.sh ]]; then
  source /home/syk/miniconda3/etc/profile.d/conda.sh
  conda activate plan
fi
set -u
unset DINO_CPU_AFFINITY

export NAVSIM_DEVKIT_ROOT="$PWD"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$PWD/data}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$NAVSIM_EXP_ROOT/navsim}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$NAVSIM_EXP_ROOT/maps}"
export W4S_CKPT="${W4S_CKPT:-$NAVSIM_EXP_ROOT/ckpt/w4s_navsim_ep23.ckpt}"
export OMP_NUM_THREADS="${FRONTIER_OMP_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${FRONTIER_BLAS_THREADS:-1}"
export NVIDIA_TF32_OVERRIDE=0

DINO_CACHE="${DINO_CACHE:-$NAVSIM_EXP_ROOT/dino_w4s_cache_v1}"
pool="${FRONTIER_POOL_DIR:-$NAVSIM_EXP_ROOT/frontier_pool}"
step="${FRONTIER_STEP:-build}"

exec python -X faulthandler "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_dataset_caching.py" \
  agent=dino_drift_agent \
  train_test_split=navtrain \
  worker=sequential \
  agent.builders_only=true \
  agent.config.architecture_mode=crzr \
  agent.config.supervision_mode=frontier_pdm \
  "agent.checkpoint_path='${CKPT:-$NAVSIM_EXP_ROOT/ckpt/crzr_drift_ep19.ckpt}'" \
  "agent.config.feature_cache_path='$DINO_CACHE'" \
  "agent.config.teacher_checkpoint_path='$W4S_CKPT'" \
  "agent.config.frontier_metric_cache_path='${PDM_METRIC_CACHE:-$NAVSIM_EXP_ROOT/pdm_selector_metrics}'" \
  "agent.config.frontier_ready_file='${FRONTIER_READY_FILE:-$pool/ready.txt}'" \
  "agent.config.frontier_folds=${FRONTIER_FOLDS:-3}" \
  "agent.config.frontier_producer_epochs=${FRONTIER_PRODUCER_EPOCHS:-20}" \
  "agent.config.frontier_step=$step" \
  "agent.config.frontier_device=${FRONTIER_DEVICE:-cuda}" \
  "experiment_name=frontier_pool_cache_${step}" \
  "cache_path='$pool'" \
  "navsim_log_path='${PDM_LOG_PATH:-$OPENSCENE_DATA_ROOT/navsim_logs/trainval}'" \
  "dataloader.params.num_workers=${NUM_WORKERS:-4}" \
  "force_cache_computation=${FORCE_CACHE:-false}" \
  "$@"
