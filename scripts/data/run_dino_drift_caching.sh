#!/usr/bin/env bash
set -eo pipefail

# 服务器上的数据、地图、缓存输出和教师权重。
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-/home/syk/planner/data/navsim}"  # 内含 navsim_logs/ 和 sensor_blobs/
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-/home/syk/planner/data/maps}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-/home/syk/planner/data/exp}"
export W4S_CKPT="${W4S_CKPT:-/home/syk/planner/data/ckpt/w4s_navsim_ep23.ckpt}"
FUTURE_PT="${FUTURE_PT:-/home/syk/planner/data/ckpt/realized_future_emb_navtrain_f7_camf0.pt}"
DINO_CACHE="${DINO_CACHE:-$NAVSIM_EXP_ROOT/dino_w4s_cache_v1}"
IMAGE_CODEC="${IMAGE_CODEC:-webp_lossless}"  # 可选: webp_lossless | jpeg95 | jpeg92 | raw

# 默认绑定至稳定的 E-core（16-27），规避 i7-14700KF 高频核心（尤其 CPU 8-11）不稳定引发的 SIGSEGV。
export DINO_CPU_AFFINITY="${DINO_CPU_AFFINITY:-16-27}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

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

# 默认跑完整 World4Scorer 流程：pixels 阶段会先并行原地压缩已有缓存释放空间，再并行续跑剩余未处理 log。
mode="${1:-main}"
if (( $# )); then shift; fi
usage="用法: bash $0 [main|repack|pixels|w4s|future|drivor|snapshot|pdm|pdm-build] [Hydra 参数...]"
case "$mode" in
  main) stages=(pixels w4s future) ;;
  repack|pixels|w4s|future|drivor|snapshot|pdm|pdm-build) stages=("$mode") ;;
  -h|--help) echo "$usage"; exit 0 ;;
  *) echo "$usage" >&2; exit 2 ;;
esac

if [[ ${CONDA_DEFAULT_ENV:-} != plan ]] && [[ -f /home/syk/miniconda3/etc/profile.d/conda.sh ]]; then
  source /home/syk/miniconda3/etc/profile.d/conda.sh
  conda activate plan
fi
set -u

for stage in "${stages[@]}"; do
  case "$stage" in
    repack)  # 仅将已有缓存中的裸图像并行原地转换为 IMAGE_CODEC（无需读取原始传感器）
      options=("agent.config.image_cache_codec=$IMAGE_CODEC" agent.config.cache_teacher_targets=false "+repack_only=true") ;;
    pixels)  # 先原地转换已完成缓存释放磁盘，再多进程并行提取剩余未处理 log 的四摄、标定、自车状态及 GT
      options=("agent.config.image_cache_codec=$IMAGE_CODEC" agent.config.save_calibration=true agent.config.cache_teacher_targets=false) ;;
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
      run_pinned python navsim/planning/script/run_drift_caching.py train_test_split=navtrain \
        worker=sequential "cache_path='$DINO_CACHE'" force_cache_computation=false "$@"
      exit 0 ;;
  esac
  echo "[$stage] 写入 $DINO_CACHE (codec=$IMAGE_CODEC, affinity=$DINO_CPU_AFFINITY)"
  run_pinned python -X faulthandler -m navsim.agents.dino_drift.cache_by_log \
    agent=dino_drift_agent train_test_split=navtrain agent.builders_only=true \
    "experiment_name=dino_cache_$stage" "cache_path='$DINO_CACHE'" worker=sequential \
    "+cpu_affinity='$DINO_CPU_AFFINITY'" \
    force_cache_computation=false "${options[@]}" "$@"
done
