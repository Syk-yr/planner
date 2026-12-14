#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$PWD/data}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$NAVSIM_EXP_ROOT/navsim}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$NAVSIM_EXP_ROOT/maps}"
export W4S_CKPT="${W4S_CKPT:-$NAVSIM_EXP_ROOT/ckpt/w4s_navsim_ep23.ckpt}"
DINO_CACHE="${DINO_CACHE:-$NAVSIM_EXP_ROOT/dino_w4s_cache_v1}"
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtrain}"
export NAVSIM_DEVKIT_ROOT="$PWD"
export PYTHONPATH="$NAVSIM_DEVKIT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

mode=frontier
if (( $# )) && [[ $1 != *=* ]]; then mode=$1; shift; fi
case "$mode" in
  frontier)
    FRONTIER_ARCH="${FRONTIER_ARCH:-crzr_res}"
    case "$FRONTIER_ARCH" in
      wm_shared_vit|wm_dual_vit) EPOCHS="${EPOCHS:-8}" ;;
      *) EPOCHS="${EPOCHS:-10}" ;;
    esac ;;
  *) EPOCHS="${EPOCHS:-20}" ;;
esac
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
  crzr|crzr-folds)
    exp_name="${EXP_NAME:-crzr_drift_ep${EPOCHS}}"
    mode_args=(
      agent.config.architecture_mode=crzr
      agent.config.online_teacher_mode=score_student_only
      "agent.config.use_cached_teacher_scene=${USE_CACHED_TEACHER_SCENE:-true}"
      agent.config.use_future_emb_loss=true
      "agent.config.teacher_checkpoint_path='$W4S_CKPT'"
    ) ;;
  frontier)
    exp_name="${EXP_NAME:-dino_drift_frontier_${FRONTIER_ARCH}_ep${EPOCHS}}"
    case "$FRONTIER_ARCH" in
      pointwise)
        BATCH_SIZE="${BATCH_SIZE:-128}"
        f_lr="${FRONTIER_LR:-2e-4}"
        f_wd="${FRONTIER_WEIGHT_DECAY:-1e-4}"
        f_ema="${FRONTIER_EMA:-false}"
        f_regret="${FRONTIER_REGRET_WEIGHT:-0.0}"
        f_warm="${FRONTIER_WARMUP_EPOCH:-0}" ;;
      crzr_res)
        BATCH_SIZE="${BATCH_SIZE:-128}"
        f_lr="${FRONTIER_LR:-1e-4}"
        f_wd="${FRONTIER_WEIGHT_DECAY:-1e-2}"
        f_ema="${FRONTIER_EMA:-true}"
        f_regret="${FRONTIER_REGRET_WEIGHT:-1.5}"
        f_warm="${FRONTIER_WARMUP_EPOCH:-1}" ;;
      wm_shared_vit|wm_dual_vit)
        BATCH_SIZE="${BATCH_SIZE:-64}"
        f_lr="${FRONTIER_LR:-1e-4}"
        f_wd="${FRONTIER_WEIGHT_DECAY:-2e-3}"
        f_ema="${FRONTIER_EMA:-true}"
        f_regret="${FRONTIER_REGRET_WEIGHT:-1.5}"
        f_warm="${FRONTIER_WARMUP_EPOCH:-1}" ;;
      *) echo "未知 FRONTIER_ARCH=$FRONTIER_ARCH（可选 pointwise|crzr_res|wm_shared_vit|wm_dual_vit）" >&2; exit 2 ;;
    esac
    NUM_WORKERS="${NUM_WORKERS:-2}"
    mode_args=(
      agent.config.architecture_mode=crzr
      agent.config.supervision_mode=frontier_pdm
      "agent.config.frontier_arch=$FRONTIER_ARCH"
      "agent.config.use_ema=$f_ema"
      "agent.config.frontier_regret_weight=$f_regret"
      "agent.config.frontier_regret_temperature=${FRONTIER_REGRET_TEMP:-0.04}"
      "agent.config.frontier_ref_lr_multiplier=${FRONTIER_REF_LR_MULT:-0.1}"
      "agent.config.teacher_checkpoint_path='$W4S_CKPT'"
      "agent.lr=$f_lr"
      "agent.config.weight_decay=$f_wd"
      "agent.config.warm_up_epoch=$f_warm"
      "seed=${FRONTIER_SEED:-42}"
      trainer.params.precision=32-true
      trainer.params.gradient_clip_val=1.0
      trainer.params.strategy=auto
      "++trainer.params.devices=1"
    ) ;;
  baseline)
    exp_name="${EXP_NAME:-dino_drift_w4s_ep${EPOCHS}}"
    mode_args=(agent.config.architecture_mode=baseline
               agent.config.dedup_lat_scale=0 agent.config.positive_weight_mode=utility_softmax) ;;
  --help|-h)
    echo "用法: $0 [crzr|crzr-folds|frontier|pdm|baseline] [Hydra 参数...]"
    echo "所有训练模式均通过 navsim/planning/script/run_training.py 执行，不包含数据处理。"
    echo "  crzr-folds : 训练记录隔离的折内 CRZR（默认冻结 full 视觉骨干，仅训轻量 decoder+selector，自动复用已完成折并覆盖残缺折）。"
    echo "               支持 FREEZE_VISION=true|false、FRONTIER_POOL_DIR、CKPT、FRONTIER_FOLDS、FRONTIER_PRODUCER、EPOCHS、BATCH_SIZE、CRZR_FOLD_LR、NUM_WORKERS。"
    echo "  frontier   : 默认模式。读取 scripts/data/prepare_dino_drift_frontier.sh 准备的缓存训练评分器，并导出 frontier.ckpt。"
    echo "               支持 FRONTIER_ARCH=crzr_res|wm_shared_vit|wm_dual_vit|pointwise、FRONTIER_REGRET_WEIGHT、FRONTIER_EMA、EPOCHS、BATCH_SIZE、FRONTIER_LR、FRONTIER_SEED。"
    echo "  crzr       : 训练全量一阶段 CRZR 生成器。"
    echo "  pdm        : 读取 scripts/data/prepare_dino_drift_pdm.sh 准备的固定候选，按 val/selected_pdms 选模。"
    echo "  baseline   : 训练基础 DINO-Drift 模型。"
    exit 0 ;;
  *) echo "未知训练模式 $mode，请使用 --help" >&2; exit 2 ;;
esac

if [[ ${CONDA_DEFAULT_ENV:-} != plan ]] && [[ -f /home/syk/miniconda3/etc/profile.d/conda.sh ]]; then
  source /home/syk/miniconda3/etc/profile.d/conda.sh
  conda activate plan
fi
set -u
unset DINO_CPU_AFFINITY

if [[ $mode == crzr-folds ]]; then
  pool="${FRONTIER_POOL_DIR:-$NAVSIM_EXP_ROOT/frontier_pool}"
  ckpt="${CKPT:-$NAVSIM_EXP_ROOT/ckpt/crzr_drift_ep19.ckpt}"
  folds="${FRONTIER_FOLDS:-3}"
  freeze_vision="${FREEZE_VISION:-true}"
  if [[ $freeze_vision == true ]]; then
    BATCH_SIZE="${BATCH_SIZE:-128}"
    fold_lr="${CRZR_FOLD_LR:-4e-4}"
    fold_warmup="${CRZR_FOLD_WARMUP:-2}"
  else
    BATCH_SIZE="${BATCH_SIZE:-4}"
    fold_lr="${CRZR_FOLD_LR:-2e-4}"
    fold_warmup="${CRZR_FOLD_WARMUP:-3}"
  fi
  NUM_WORKERS="${NUM_WORKERS:-4}"
  export OMP_NUM_THREADS="${FRONTIER_OMP_THREADS:-1}" OPENBLAS_NUM_THREADS="${FRONTIER_BLAS_THREADS:-1}"
  export NVIDIA_TF32_OVERRIDE=0

  jobs_file=$(mktemp "${TMPDIR:-/tmp}/frontier-fold-jobs.XXXXXXXX")
  trap 'rm -f -- "$jobs_file"' EXIT
  python -X faulthandler - "$pool" "$DINO_CACHE" "$W4S_CKPT" "$ckpt" "$NAVSIM_EXP_ROOT" "$folds" "$EPOCHS" "${FRONTIER_PRODUCER:-}" "$freeze_vision" "$jobs_file" <<'PY'
import json, sys
from pathlib import Path
from navsim.agents.dino_drift.frontier_recording import prepare_fold_training_jobs, storage

pool, cache, teacher, ckpt, exp_root, folds, epochs, producer, freeze_vision, out = sys.argv[1:11]
jobs = prepare_fold_training_jobs(
    pool, cache, teacher, ckpt, exp_root, int(folds), int(epochs), producer or None,
)
if jobs and freeze_vision == "true":
    if not Path(ckpt).is_file():
        raise FileNotFoundError(f"freeze_vision=true requires full CRZR checkpoint: {ckpt}")
    plan = json.loads((Path(pool) / "plan.json").read_text())
    scene_path = Path(storage(pool, plan)["train"]["scene_tokens"])
    if not scene_path.is_file():
        raise FileNotFoundError(
            f"Missing cached train scene_tokens at {scene_path}. "
            "Run 'FRONTIER_STEP=vision bash scripts/data/prepare_dino_drift_frontier.sh' first."
        )
with open(out, "w", encoding="utf-8") as stream:
    for job in jobs:
        stream.write(json.dumps(job) + "\n")
PY

  if [[ ! -s "$jobs_file" ]]; then
    echo "所有 CRZR 生产者均已就绪，无需重复训练。"
    exit 0
  fi

  extra_args=()
  if [[ $NUM_WORKERS == 0 ]]; then extra_args+=(dataloader.params.prefetch_factor=null); fi

  while IFS= read -r line; do
    [[ -z "$line" ]] && continue
    name=$(python -c 'import json,sys; print(json.loads(sys.argv[1])["name"])' "$line")
    run_dir=$(python -c 'import json,sys; print(json.loads(sys.argv[1])["output_dir"])' "$line")
    train_logs=$(python -c 'import json,sys; print(",".join(json.loads(sys.argv[1])["train_logs"]))' "$line")
    fold_args=("agent.lr=$fold_lr" "agent.config.warm_up_epoch=$fold_warmup")
    if [[ $freeze_vision == true && $name != full ]]; then
      fold_args+=(
        agent.config.freeze_vision=true
        "agent.config.scene_tokens_cache_path='$pool'"
        "agent.checkpoint_path='$ckpt'"
      )
      echo "[$name] 通过 run_training.py 训练冻结视觉折内 Decoder (batch=$BATCH_SIZE, epochs=$EPOCHS) -> $run_dir"
    else
      fold_args+=(agent.config.freeze_vision=false)
      echo "[$name] 通过 run_training.py 训练全量折内 CRZR (batch=$BATCH_SIZE, epochs=$EPOCHS) -> $run_dir"
    fi
    python -X faulthandler "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training.py" \
      agent=dino_drift_agent \
      agent.config.image_cache_codec=raw \
      "train_test_split=$TRAIN_TEST_SPLIT" \
      "experiment_name=frontier_recording_${name}" \
      "output_dir='$run_dir'" \
      "cache_path='$DINO_CACHE'" \
      use_cache_without_dataset=true \
      force_cache_computation=false \
      "train_logs=[$train_logs]" \
      "val_logs=[]" \
      trainer.params.limit_val_batches=0 \
      trainer.params.strategy=auto \
      "++trainer.params.devices=1" \
      "dataloader.params.batch_size=$BATCH_SIZE" \
      "dataloader.params.num_workers=$NUM_WORKERS" \
      "trainer.params.max_epochs=$EPOCHS" \
      "${mode_args[@]}" \
      "${fold_args[@]}" \
      "${extra_args[@]}" \
      "$@"
    if [[ " $* " != *" --cfg "* ]]; then
      python -X faulthandler - "$pool" "$DINO_CACHE" "$W4S_CKPT" "$ckpt" "$folds" "$EPOCHS" "$name" <<'PY'
import sys
from pathlib import Path
from navsim.agents.dino_drift.frontier_recording import inspect_producer, plan_from_cache
from navsim.agents.dino_drift.pdm_pool_cache import file_digest

pool, cache, teacher, ckpt, folds, epochs, name = sys.argv[1:8]
groups = plan_from_cache(cache, int(folds))
full_sha = file_digest(ckpt) if name != "full" and Path(ckpt).is_file() else None
info = inspect_producer(pool, groups, name, epochs=int(epochs), teacher=teacher, cache=cache, full_sha256=full_sha)
if info is None:
    raise RuntimeError(f"Training completed for {name}, but no valid final-epoch EMA checkpoint was found.")
print(f"{name}: verified {info['checkpoint']} (freeze_vision={info['freeze_vision']}, sha256={info['sha256'][:12]})", flush=True)
PY
    fi
  done < "$jobs_file"
  exit 0
fi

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
  pool="${FRONTIER_POOL_DIR:-$NAVSIM_EXP_ROOT/frontier_pool}"
  ready="${FRONTIER_READY_FILE:-$pool/ready.txt}"
  if [[ ! -s $ready ]]; then
    echo "找不到已准备的 Frontier 数据索引 $ready。请先运行 bash scripts/data/prepare_dino_drift_frontier.sh" >&2
    exit 2
  fi
  mapfile -t prepared < "$ready"
  if (( ${#prepared[@]} != 2 )) || [[ ! -f ${prepared[0]} || ! -f ${prepared[1]} ]]; then
    echo "索引 $ready 中的源 checkpoint 或 manifest.json 缺失。请重新运行 bash scripts/data/prepare_dino_drift_frontier.sh" >&2
    exit 2
  fi
  if [[ -n ${FRONTIER_RESUME:-} ]]; then
    mode_args+=("ckpt_path='$FRONTIER_RESUME'")
  else
    mode_args+=("agent.checkpoint_path='${prepared[0]}'")
  fi
  DINO_CACHE="${prepared[1]}"
  mode_args+=("output_dir='${FRONTIER_OUTPUT_DIR:-$NAVSIM_EXP_ROOT/$exp_name}'")
  export OMP_NUM_THREADS="${FRONTIER_OMP_THREADS:-1}" OPENBLAS_NUM_THREADS="${FRONTIER_BLAS_THREADS:-1}"
  export NVIDIA_TF32_OVERRIDE=0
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
