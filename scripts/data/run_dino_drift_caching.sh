#!/usr/bin/env bash
set -eo pipefail

# 本机默认路径，训练机可通过环境变量指定数据和权重。
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-/mnt/F/navsim}"  # 内含 navsim_logs/ 和 sensor_blobs/
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-/home/syk/workspace/Planner/dataset/nuplan/maps}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-/mnt/F}"
export W4S_CKPT="${W4S_CKPT:-/home/syk/workspace/planner-navsim/exp/ckpt/w4s_navsim_ep23.ckpt}"
FUTURE_PT="${FUTURE_PT:-/home/syk/workspace/planner-navsim/exp/ckpt/realized_future_emb_navtrain_f7_camf0.pt}"
DINO_CACHE="${DINO_CACHE:-$NAVSIM_EXP_ROOT/dino_w4s_cache_v1}"
IMAGE_CODEC="${IMAGE_CODEC:-raw}"  # 可选: raw | webp_lossless | jpeg95 | jpeg92

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export NAVSIM_DEVKIT_ROOT="$PWD"
export PYTHONPATH="$NAVSIM_DEVKIT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# 默认跑完整 World4Scorer 流程（pixels 阶段不再自动执行 repack，直接并行提取剩余未处理 log）。
mode="${1:-main}"
if (( $# )); then shift; fi
usage="用法: bash $0 [main|repack|pixels|w4s|future|drivor|snapshot|pdm|pdm-build|frontier] [Hydra 参数...]"
case "$mode" in
  main) stages=(pixels w4s future) ;;
  frontier) exec bash "$NAVSIM_DEVKIT_ROOT/scripts/data/prepare_dino_drift_frontier.sh" "$@" ;;
  repack|pixels|w4s|future|drivor|snapshot|pdm|pdm-build) stages=("$mode") ;;
  -h|--help) echo "$usage"; exit 0 ;;
  *) echo "$usage" >&2; exit 2 ;;
esac

if [[ ${CONDA_DEFAULT_ENV:-} != plan ]] && [[ -f /home/syk/miniconda3/etc/profile.d/conda.sh ]]; then
  source /home/syk/miniconda3/etc/profile.d/conda.sh
  conda activate plan
fi
set -u

case "$mode" in
  main|pixels|w4s|drivor|snapshot)
    DINO_PIXEL_ERRORS_FILE=$(mktemp "${TMPDIR:-/tmp}/dino-pixel-errors.XXXXXXXX")
    export DINO_PIXEL_ERRORS_FILE
    report_pixel_errors() {
      if [[ -s "$DINO_PIXEL_ERRORS_FILE" ]]; then
        LC_ALL=C sort -u -o "$DINO_PIXEL_ERRORS_FILE" -- "$DINO_PIXEL_ERRORS_FILE"
        printf '\n本次跳过的 pixels 异常样本（%d 个，日志名/场景 token；清单：%s）：\n' \
          "$(wc -l < "$DINO_PIXEL_ERRORS_FILE")" "$DINO_PIXEL_ERRORS_FILE"
        cat -- "$DINO_PIXEL_ERRORS_FILE"
      else
        rm -f -- "$DINO_PIXEL_ERRORS_FILE"
        if (( $1 == 0 )); then echo '本次未遇到 pixels 异常样本。'; fi
      fi
    }
    trap 'report_pixel_errors "$?"' EXIT ;;
esac

for stage in "${stages[@]}"; do
  case "$stage" in
    repack)  # 将已有缓存原地转换为 IMAGE_CODEC（默认 raw，无需读取原始传感器）
      options=("agent.config.image_cache_codec=$IMAGE_CODEC" agent.config.cache_teacher_targets=false "+repack_only=true") ;;
    pixels)  # 不做前置 repack，直接多进程并行提取剩余未处理 log 的四摄、标定、自车状态及 GT
      options=("agent.config.image_cache_codec=$IMAGE_CODEC" agent.config.save_calibration=true
        agent.config.cache_teacher_targets=false "+repack_existing=false") ;;
    w4s)     # 从已缓存的四摄（后台多线程预解码）在 GPU 上计算教师原生 64 条轨迹及六项分数
      options=("agent.config.image_cache_codec=$IMAGE_CODEC" agent.config.cache_features_enabled=false agent.config.teacher_type=world4scorer) ;;
    future)  # 按场景 token 多进程并行从已有官方 .pt 补写 +2s 监督
      options=(agent.config.architecture_mode=crzr agent.config.use_future_emb_loss=true
        agent.config.cache_features_enabled=false agent.config.cache_teacher_targets=false
        "agent.config.realized_future_emb_path='$FUTURE_PT'") ;;
    drivor)  # 可选，使用 DrivoR 教师
      options=("agent.config.image_cache_codec=$IMAGE_CODEC" agent.config.cache_features_enabled=false agent.config.teacher_type=drivor
        "agent.config.teacher_checkpoint_path='${DRIVOR_CKPT:?请设置 DrivoR 权重路径 DRIVOR_CKPT}'") ;;
    snapshot)  # 可选，使用 World4Scorer 给 baseline 学生快照打分
      options=("agent.config.image_cache_codec=$IMAGE_CODEC" agent.config.cache_features_enabled=false agent.config.cache_teacher_targets=false
        "agent.config.snapshot_checkpoint_path='${STUDENT_CKPT:?请设置学生权重路径 STUDENT_CKPT}'"
        "agent.config.snapshot_tag=${SNAPSHOT_TAG:?请设置该学生权重对应的 SNAPSHOT_TAG，例如 ep05}") ;;
    pdm)     # 可选，从已有训练缓存导入 pdm_refined_target_v3_8x0.5_k8.gz
      options=(agent.config.supervision_mode=offline_pdm agent.config.cache_features_enabled=false
        agent.config.cache_teacher_targets=false
        "agent.config.pdm_refined_cache_path='${PDM_PACKED:-$NAVSIM_EXP_ROOT/drift_training_cache_v2}'") ;;
    pdm-build)  # 从完整 NAVSIM 数据生成 PDM 标签及原 Drift 的前摄和 LiDAR 特征
      python -X faulthandler "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_dataset_caching.py" \
        agent=drift_agent train_test_split=navtrain \
        worker=sequential "cache_path='$DINO_CACHE'" force_cache_computation=false "$@"
      exit 0 ;;
  esac
  echo "[$stage] 写入 $DINO_CACHE (codec=$IMAGE_CODEC)"
  python -X faulthandler "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_dataset_caching.py" \
    agent=dino_drift_agent train_test_split=navtrain agent.builders_only=true \
    "experiment_name=dino_cache_$stage" "cache_path='$DINO_CACHE'" worker=sequential \
    force_cache_computation=false "${options[@]}" "$@"
done
