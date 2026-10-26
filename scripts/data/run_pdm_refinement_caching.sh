#!/usr/bin/env bash
set -euo pipefail
TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtrain}"

# 1) Make sure the metric cache exists (run_pdm_score already needs it).
# 2) Generate PDM-refined trajectory labels for the same split.
python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_refinement_caching.py" \
"train_test_split=$TRAIN_TEST_SPLIT" \
worker=single_machine_thread_pool \
"refined_cache_path=${REFINED_CACHE_PATH:-$NAVSIM_EXP_ROOT/pdm_refined_cache}" "$@"

# 3) Register the labels in the training cache (new builder => new cache files).
#    Example for the Drift agent:
#    agent=drift_agent \
#    agent.config.pdm_refined_cache_path=$NAVSIM_EXP_ROOT/pdm_refined_cache \
#    agent.config.refined_supervision=multimodal \
#    force_cache_computation=true
