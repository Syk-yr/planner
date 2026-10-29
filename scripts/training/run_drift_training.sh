#!/usr/bin/env bash
set -euo pipefail
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtrain}"

python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training.py" \
agent=drift_agent \
experiment_name=training_drift_agent \
"train_test_split=$TRAIN_TEST_SPLIT" \
split=trainval \
trainer.params.max_epochs=100 \
"cache_path=$NAVSIM_EXP_ROOT/training_cache/" \
use_cache_without_dataset=True \
force_cache_computation=False \
"$@"
