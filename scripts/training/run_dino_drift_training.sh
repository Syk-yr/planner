#!/usr/bin/env bash
set -eo pipefail

export OPENSCENE_DATA_ROOT="/home/syk/planner/data/navsim"
export NUPLAN_MAPS_ROOT="/home/syk/planner/data/maps"
export NAVSIM_EXP_ROOT="/home/syk/planner/data/exp"
export W4S_CKPT="/home/syk/planner/data/ckpt/w4s_navsim_ep23.ckpt"
DINO_CACHE="${DINO_CACHE:-$NAVSIM_EXP_ROOT/dino_w4s_cache_v1}"
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtrain}"
BATCH_SIZE="${BATCH_SIZE:-16}"
EPOCHS="${EPOCHS:-20}"
# WebP 无损解码建议配 8~10 个 worker（12 个 E-core 下兼顾主进程与后台解码吞吐）。
NUM_WORKERS="${NUM_WORKERS:-8}"

# 默认绑定至稳定的 E-core（16-27），规避 i7-14700KF 高频核心（尤其 CPU 8-11）不稳定引发的 SIGSEGV。
export DINO_CPU_AFFINITY="${DINO_CPU_AFFINITY:-16-27}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export NAVSIM_DEVKIT_ROOT="$PWD"
export PYTHONPATH="$NAVSIM_DEVKIT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

run_pinned() {
  if [[ -n "${DINO_CPU_AFFINITY:-}" && "${DINO_CPU_AFFINITY}" != "all" ]] \
     && command -v taskset >/dev/null 2>&1 \
     && taskset -c "$DINO_CPU_AFFINITY" true >/dev/null 2>&1; then
    taskset -c "$DINO_CPU_AFFINITY" "$@"
  else
    "$@"
  fi
}

mode="${1:-crzr}"
if (( $# )); then shift; fi
case "$mode" in
  crzr)
    exp_name="${EXP_NAME:-crzr_drift_ep${EPOCHS}}"
    mode_args=(
      agent.config.architecture_mode=crzr
      agent.config.online_teacher_mode=score_student_only
      agent.config.use_future_emb_loss=true
      "agent.config.teacher_checkpoint_path='$W4S_CKPT'"
    ) ;;
  baseline)
    exp_name="${EXP_NAME:-dino_drift_w4s_ep${EPOCHS}}"
    mode_args=(agent.config.architecture_mode=baseline) ;;
  *)
    echo "用法: bash $0 [crzr|baseline] [Hydra 参数...]" >&2
    exit 2 ;;
esac

if [[ ${CONDA_DEFAULT_ENV:-} != plan ]] && [[ -f /home/syk/miniconda3/etc/profile.d/conda.sh ]]; then
  source /home/syk/miniconda3/etc/profile.d/conda.sh
  conda activate plan
fi
set -u

run_pinned python -X faulthandler "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training.py" \
  agent=dino_drift_agent \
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
