#!/usr/bin/env bash
set -eo pipefail

if [[ -z ${NAVSIM_EXP_ROOT:-} || ! -d ${NAVSIM_EXP_ROOT} ]]; then
  export NAVSIM_EXP_ROOT="/home/syk/planner/data"
else
  export NAVSIM_EXP_ROOT
fi
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$NAVSIM_EXP_ROOT/navsim}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$NAVSIM_EXP_ROOT/maps}"
export W4S_CKPT="${W4S_CKPT:-$NAVSIM_EXP_ROOT/ckpt/w4s_navsim_ep23.ckpt}"
CKPT="${CKPT:-$NAVSIM_EXP_ROOT/ckpt/crzr_drift_ep19.ckpt}"
DINO_CACHE="${DINO_CACHE:-$NAVSIM_EXP_ROOT/dino_w4s_cache_v1}"
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtrain}"
EPOCHS="${EPOCHS:-20}"

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export NAVSIM_DEVKIT_ROOT="$PWD"
export PYTHONPATH="$NAVSIM_DEVKIT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

query_gpu_vram_mib() {
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9' || true
  fi
}

# Replay Frontier mode trains only the 3.51M pointwise final_selector (no frozen ViT/teacher on GPU).
# RTX 5070 Ti (16 GiB) 16-mixed benchmarks:
#   B=8:   8.38 ms/step (  955 samples/s), ~0.24 GiB reserved, 212,780 steps / 20 ep (launch-bound)
#   B=32:  8.55 ms/step ( 3741 samples/s), ~0.27 GiB reserved,  53,200 steps / 20 ep (EMA window ~0.38 ep)
#   B=64:  8.60 ms/step ( 7443 samples/s), ~0.32 GiB reserved,  26,600 steps / 20 ep (EMA window ~0.75 ep)
#   B=128: 8.67 ms/step (14759 samples/s), ~0.43 GiB reserved,  13,300 steps / 20 ep (EMA window ~1.50 ep)
# WarmupCosine scales by epoch (3 warmup / 20 total). TrainableEMA uses decay=min(0.999, (1+s)/(10+s))
# (~1,000-step window); B=64 gives 1,330 steps/ep (26,600 total, ~0.75-epoch EMA window) with ~0.5-0.8 GiB
# total VRAM, saturating GPU throughput without harming convergence at lr=2e-4.
# Override with BATCH_SIZE=8 for exact 1:1 optimizer step-count alignment with online B=8 training.
auto_frontier_replay_batch_size() {
  local mem_mib="$1"
  if [[ -z $mem_mib ]]; then
    echo "16"
  elif (( mem_mib >= 14000 )); then
    echo "64"
  elif (( mem_mib >= 7800 )); then
    echo "32"
  else
    echo "16"
  fi
}

# Online Frontier fallback runs frozen FP32 4-view DINOv2 ViT + CRZR + Shepard teacher each step.
auto_frontier_online_batch_size() {
  local mem_mib="$1"
  if [[ -z $mem_mib ]]; then
    echo "4"
  elif (( mem_mib >= 38912 )); then
    echo "16"
  elif (( mem_mib >= 22528 )); then
    echo "12"
  elif (( mem_mib >= 11776 )); then
    echo "8"
  else
    echo "4"
  fi
}

mode=frontier
if (( $# )) && [[ $1 != *=* ]]; then mode=$1; shift; fi
case "$mode" in
  pdm)
    exp_name="${EXP_NAME:-crzr_pdm_selector_ep${EPOCHS}}"
    BATCH_SIZE="${BATCH_SIZE:-256}"
    NUM_WORKERS="${NUM_WORKERS:-4}"
    mode_args=(agent.config.architecture_mode=crzr agent.config.supervision_mode=pdm_selector
      agent.config.online_teacher_mode=off agent.config.use_future_emb_loss=true agent.config.use_ema=true
      "agent.lr=${PDM_LR:-0.00005}"
      "agent.config.warm_up_epoch=${PDM_WARMUP_EPOCH:-1}"
      "agent.config.rank_loss_weight=${RANK_LOSS_WEIGHT:-0.5}"
      "agent.config.rank_temperature=${RANK_TEMPERATURE:-0.2}"
      "agent.config.pdm_failure_weight=${PDM_FAILURE_WEIGHT:-4.0}"
      "agent.config.pdm_prior_anchor_weight=${PDM_PRIOR_ANCHOR_WEIGHT:-0.5}"
      "agent.config.pdm_trunk_lr_multiplier=${PDM_TRUNK_LR_MULT:-0.1}"
      trainer.params.strategy=auto "++trainer.params.devices=1")
    ;;
  crzr)
    exp_name="${EXP_NAME:-crzr_drift_ep${EPOCHS}}"
    mode_args=(
      agent.config.architecture_mode=crzr
      agent.config.online_teacher_mode=score_student_only
      "agent.config.use_cached_teacher_scene=${USE_CACHED_TEACHER_SCENE:-true}"
      agent.config.use_future_emb_loss=true
      "agent.config.teacher_checkpoint_path='$W4S_CKPT'"
    ) ;;
  frontier)
    exp_name="${EXP_NAME:-dino_drift_frontier_ep${EPOCHS}}"
    mode_args=(
      agent.config.freeze_proposal_frontend=true
      "agent.config.use_cached_teacher_scene=${USE_CACHED_TEACHER_SCENE:-true}"
      "agent.config.teacher_checkpoint_path='$W4S_CKPT'"
    ) ;;
  baseline)
    exp_name="${EXP_NAME:-dino_drift_w4s_ep${EPOCHS}}"
    mode_args=(agent.config.architecture_mode=baseline
               agent.config.dedup_lat_scale=0 agent.config.positive_weight_mode=utility_softmax) ;;
  --help|-h)
    echo "用法: $0 [pdm|crzr|baseline|frontier] [Hydra 参数...]"
    echo "frontier 自动检测 \$NAVSIM_EXP_ROOT/frontier_pool/ready.txt：存在时走 FP32 离线回放（默认按显存选 BATCH_SIZE，16GiB->64；设 BATCH_SIZE=8 可与在线 1:1 步数对齐），设 USE_FRONTIER_POOL=0 可强制在线回退。"
    echo "先运行 scripts/data/prepare_dino_drift_frontier.sh 准备 Frontier 离线缓存，或 scripts/data/prepare_dino_drift_pdm.sh 准备 PDM 数据。"
    echo "默认 pdm 读取已准备的固定候选和 EMA 源权重，按 val/selected_pdms 选模。"
    echo "BATCH_SIZE 和 EPOCHS 设置训练批量和最多轮数。CKPT 可覆写 frontier 在线源权重。"
    echo "从本次 PDM 实验断点续训可设 PDM_RESUME=/path/to/last.ckpt。"
    exit 0 ;;
  *) echo "未知训练模式 $mode，请使用 --help" >&2; exit 2 ;;
esac

if [[ ${CONDA_DEFAULT_ENV:-} != plan ]] && [[ -f /home/syk/miniconda3/etc/profile.d/conda.sh ]]; then
  source /home/syk/miniconda3/etc/profile.d/conda.sh
  conda activate plan
fi
set -u
unset DINO_CPU_AFFINITY

if [[ $mode == pdm ]]; then
  pool="${PDM_CACHE:-$NAVSIM_EXP_ROOT/crzr_pdm_pool}"
  if [[ ${PDM_PREPARE_ONLY:-0} == 1 ]]; then
    echo "数据准备已移至 scripts/data/prepare_dino_drift_pdm.sh" >&2
    exit 2
  fi
  if [[ -n ${PDM_RESUME:-} ]]; then
    mode_args+=("ckpt_path='$PDM_RESUME'")
    DINO_CACHE="$pool"
  else
    ready="${PDM_READY_FILE:-$pool/ready.txt}"
    if [[ ! -s $ready ]]; then
      echo "找不到已准备的数据索引 $ready。请先运行 scripts/data/prepare_dino_drift_pdm.sh" >&2
      exit 2
    fi
    mapfile -t prepared < "$ready"
    if (( ${#prepared[@]} != 2 )) || [[ ! -f ${prepared[0]} || ! -f ${prepared[1]} ]]; then
      echo "索引 $ready 中的源 checkpoint 或候选清单缺失。请重新运行数据准备脚本。" >&2
      exit 2
    fi
    mode_args+=("agent.checkpoint_path='${prepared[0]}'")
    DINO_CACHE="${prepared[1]}"
  fi
  export OPENBLAS_NUM_THREADS="${PDM_BLAS_THREADS:-1}" OMP_NUM_THREADS="${PDM_OMP_THREADS:-1}"
elif [[ $mode == frontier ]]; then
  vram_mib=$(query_gpu_vram_mib)
  pool="${FRONTIER_POOL_DIR:-$NAVSIM_EXP_ROOT/frontier_pool}"
  ready="${FRONTIER_READY_FILE:-$pool/ready.txt}"
  if [[ ${USE_FRONTIER_POOL:-1} != 0 && -s $ready ]]; then
    mapfile -t prepared < "$ready"
    if (( ${#prepared[@]} != 2 )) || [[ ! -f ${prepared[0]} || ! -f ${prepared[1]} ]]; then
      echo "索引 $ready 中的源 checkpoint 或 Frontier 候选清单缺失。请重新运行 scripts/data/prepare_dino_drift_frontier.sh" >&2
      exit 2
    fi
    mode_args+=(
      "agent.checkpoint_path='${prepared[0]}'"
      trainer.params.strategy=auto
      "++trainer.params.devices=1"
    )
    DINO_CACHE="${prepared[1]}"
    if [[ -z ${BATCH_SIZE:-} ]]; then
      BATCH_SIZE=$(auto_frontier_replay_batch_size "$vram_mib")
    fi
    NUM_WORKERS="${NUM_WORKERS:-4}"
    export OPENBLAS_NUM_THREADS="${FRONTIER_BLAS_THREADS:-1}" OMP_NUM_THREADS="${FRONTIER_OMP_THREADS:-1}"
    echo "[Frontier Replay] manifest=$DINO_CACHE | VRAM=${vram_mib:-N/A} MiB | BATCH_SIZE=$BATCH_SIZE | NUM_WORKERS=$NUM_WORKERS" >&2
  else
    mode_args+=("agent.checkpoint_path='$CKPT'")
    if [[ -z ${BATCH_SIZE:-} ]]; then
      BATCH_SIZE=$(auto_frontier_online_batch_size "$vram_mib")
    fi
    nproc_val=$(nproc 2>/dev/null || echo 4)
    max_online_workers=$(( nproc_val < 8 ? nproc_val : 8 ))
    NUM_WORKERS="${NUM_WORKERS:-$max_online_workers}"
    export OPENBLAS_NUM_THREADS="${FRONTIER_BLAS_THREADS:-1}" OMP_NUM_THREADS="${FRONTIER_OMP_THREADS:-1}"
    echo "[Frontier Online] cache=$DINO_CACHE | VRAM=${vram_mib:-N/A} MiB | BATCH_SIZE=$BATCH_SIZE | NUM_WORKERS=$NUM_WORKERS" >&2
  fi
fi

BATCH_SIZE="${BATCH_SIZE:-64}"
NUM_WORKERS="${NUM_WORKERS:-$(nproc)}"
if [[ $NUM_WORKERS == 0 ]]; then mode_args+=(dataloader.params.prefetch_factor=null); fi

python -X faulthandler "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training.py" \
  agent=dino_drift_agent \
  agent.config.image_cache_codec=raw \
  "train_test_split=$TRAIN_TEST_SPLIT" \
  "experiment_name=$exp_name" \
  "cache_path='$DINO_CACHE'" \
  use_cache_without_dataset=true \
  force_cache_computation=false \
  "dataloader.params.batch_size=$BATCH_SIZE" \
  "dataloader.params.num_workers=$NUM_WORKERS" \
  "trainer.params.max_epochs=$EPOCHS" \
  "${mode_args[@]}" \
  "$@"
