#!/usr/bin/env bash
set -euo pipefail
# TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtest}"
# : "${CHECKPOINT:?Set CHECKPOINT to a complete trained Drift checkpoint}"

# Match the checkpoint: default SegModeDecoder23; use is_seg_decoder=false for ModeDecoder23.

# python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py" \
# "train_test_split=$TRAIN_TEST_SPLIT" \
# agent=drift_agent \
# worker=single_machine_thread_pool \
# "agent.checkpoint_path=$CHECKPOINT" \
# agent.config.image_pretrained=false \
# experiment_name=drift_agent_pdm_selection "$@"


export CKPT=/home/syk/workspace/planner-navsim/exp/dino_drift_frontier_wm_dual_vit_ep8/lightning_logs/version_0/checkpoints/epoch03.ckpt
python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py" \
        train_test_split=navtest \
        agent=dino_drift_agent \
        worker=ray_distributed \
        worker.threads_per_node=16 \
        "agent.checkpoint_path=$CKPT" \
        agent.pdm_selection=false \
        agent.teacher_selection=false \
        experiment_name=frontier_recording_eval "$@"
