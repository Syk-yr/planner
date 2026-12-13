#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export NAVSIM_DEVKIT_ROOT="$PWD"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$PWD/exp}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

# Modes:
#   replay  (default): frontier_v13_replay_agent + frontier_v13_replay_context.ckpt (94.00585 raw-image navtest)
#   standard         : dino_drift_agent          + frontier_v13_w10a_c11_crzr_60_40.ckpt (93.99847 raw-image / 94.00585 replay)
MODE="${1:-replay}"
if [[ "$MODE" == "replay" || "$MODE" == "standard" ]]; then
  shift || true
else
  echo "Usage: $0 [replay|standard] [Hydra overrides ...]" >&2
  exit 2
fi

if [[ "$MODE" == "replay" ]]; then
  AGENT="${AGENT:-frontier_v13_replay_agent}"
  CKPT="${CHECKPOINT:-$NAVSIM_EXP_ROOT/frontier_crossfit/frontier_v13_replay_context.ckpt}"
  EXP_NAME="${EXP_NAME:-frontier_v13_replay_eval}"
else
  AGENT="${AGENT:-dino_drift_agent}"
  CKPT="${CHECKPOINT:-$NAVSIM_EXP_ROOT/frontier_opt_v3/frontier_v13_w10a_c11_crzr_60_40.ckpt}"
  EXP_NAME="${EXP_NAME:-frontier_v13_standard_eval}"
fi

TRAIN_TEST_SPLIT="${TRAIN_TEST_SPLIT:-navtest}"
WORKER="${WORKER:-sequential}"

python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py" \
  "train_test_split=$TRAIN_TEST_SPLIT" "agent=$AGENT" "worker=$WORKER" \
  "agent.checkpoint_path=$CKPT" agent.pdm_selection=false agent.teacher_selection=false \
  "experiment_name=$EXP_NAME" "$@"
