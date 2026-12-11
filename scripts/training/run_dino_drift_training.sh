#!/usr/bin/env bash
set -eo pipefail

export NAVSIM_EXP_ROOT="/home/syk/planner/data"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$NAVSIM_EXP_ROOT/navsim}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$NAVSIM_EXP_ROOT/maps}"
export W4S_CKPT="${W4S_CKPT:-$NAVSIM_EXP_ROOT/ckpt/w4s_navsim_ep23.ckpt}"
DINO_CACHE="${DINO_CACHE:-$NAVSIM_EXP_ROOT/dino_w4s_cache_v1}"
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtrain}"
EPOCHS="${EPOCHS:-20}"

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export NAVSIM_DEVKIT_ROOT="$PWD"
export PYTHONPATH="$NAVSIM_DEVKIT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

mode=pdm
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
    mode_args=(agent.config.freeze_proposal_frontend=true
      "agent.config.use_cached_teacher_scene=${USE_CACHED_TEACHER_SCENE:-true}"
      "agent.config.teacher_checkpoint_path='$W4S_CKPT'")
    ;;
  baseline)
    exp_name="${EXP_NAME:-dino_drift_w4s_ep${EPOCHS}}"
    mode_args=(agent.config.architecture_mode=baseline
               agent.config.dedup_lat_scale=0 agent.config.positive_weight_mode=utility_softmax) ;;
  --help|-h)
    echo "用法: $0 [pdm|crzr|baseline|frontier] [Hydra 参数...]"
    echo "frontier 用 agent.checkpoint_path 指定已训练的源规划器，用 ckpt_path 恢复已有的逐候选评分器训练。"
    echo "默认 pdm 读取已准备的固定候选和 EMA 源权重，按 val/selected_pdms 选模。"
    echo "先运行 scripts/data/prepare_dino_drift_pdm.sh 准备数据。PDM_READY_FILE 或 PDM_CACHE 可指定已准备的数据。"
    echo "BATCH_SIZE 和 EPOCHS 设置训练批量和最多轮数。"
    echo "从本次 PDM 实验断点续训可设 PDM_RESUME=/path/to/last.ckpt。"
    exit 0 ;;
  *) echo "未知训练模式 $mode，请使用 --help" >&2; exit 2 ;;
esac
BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_WORKERS="${NUM_WORKERS:-$(nproc)}"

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
fi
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
