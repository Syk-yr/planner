export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="/home/syk/workspace/Planner/dataset/nuplan/maps"
export NAVSIM_EXP_ROOT="/home/syk/workspace/planner-navsim/exp"
export NAVSIM_DEVKIT_ROOT="/home/syk/workspace/planner-navsim"
export OPENSCENE_DATA_ROOT="/mnt/F/navsim"
export DRIFT_METRIC_CACHE="$NAVSIM_EXP_ROOT/metric_cache_navtrain"
export DRIFT_TRAIN_CACHE="$NAVSIM_EXP_ROOT/training_cache"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

python navsim/planning/script/run_drift_caching.py \
  train_test_split=navtrain \
  # navsim_log_path="$OPENSCENE_DATA_ROOT/navsim_logs/trainval" \
  # sensor_blobs_path="$OPENSCENE_DATA_ROOT/sensor_blobs/trainval" \
  # metric_cache_path="$DRIFT_METRIC_CACHE" \
  # cache_path="$DRIFT_TRAIN_CACHE" \
  # force_feature_computation=false \
  # force_cache_computation=false \
  worker=single_machine_thread_pool \
  worker.use_process_pool=true \
  worker.max_workers=24