#!/usr/bin/env bash
set -euo pipefail
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtrain}"

python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training.py" \
--config-name=default_drift_training \
agent=drift_agent \
experiment_name=training_drift_agent \
"train_test_split=$TRAIN_TEST_SPLIT" \
"$@"
