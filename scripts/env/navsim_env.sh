#!/usr/bin/env bash
# Source me:  source scripts/env/navsim_env.sh
#
# Points the stock NAVSIM variables at a stable workspace path
# ($HOME/navsim_workspace) that mirrors the DiffusionDrive checkout and the
# /mnt/e data tree, so the upstream commands keep working unchanged.
#
# Layout created by scripts/env/setup_navsim_workspace.sh:
#   $HOME/navsim_workspace/navsim                 -> /mnt/e/code/DiffusionDrive/navsim
#   $HOME/navsim_workspace/openscene/navsim_logs  -> /mnt/e/code/data/navsim_logs
#   $HOME/navsim_workspace/openscene/sensor_blobs -> /mnt/e/code/data/trainval_sensor_blobs
#   $HOME/navsim_workspace/maps                   -> /mnt/e/code/data/maps
#   $HOME/navsim_workspace/exp                    -> /mnt/e/code/data/exp

# The link points to the Python package, but entrypoints/PYTHONPATH need its parent.
export NAVSIM_DEVKIT_ROOT="$(dirname "$(readlink -f "$HOME/navsim_workspace/navsim")")"
export OPENSCENE_DATA_ROOT="$HOME/navsim_workspace/openscene"
export NUPLAN_MAPS_ROOT="$HOME/navsim_workspace/maps"
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NAVSIM_EXP_ROOT="$HOME/navsim_workspace/exp"

# The env also has an upstream "navsim 2.0.0" installed (from /mnt/e/code/navsim).
# Put the workspace checkout first on sys.path so the Drift / DiffusionDrive
# agents win.  Verify with:
#   python -c "import navsim; print(navsim.__file__)"
export PYTHONPATH="$NAVSIM_DEVKIT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# Drift caches, all under NAVSIM_EXP_ROOT.
export DRIFT_METRIC_CACHE="$NAVSIM_EXP_ROOT/metric_cache_navtrain"
export REFINED_CACHE_PATH="$NAVSIM_EXP_ROOT/pdm_refined_cache_v3"
export DRIFT_TRAIN_CACHE="$NAVSIM_EXP_ROOT/drift_training_cache_v2"
