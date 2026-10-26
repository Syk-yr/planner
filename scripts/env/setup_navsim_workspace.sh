#!/usr/bin/env bash
# Creates $HOME/navsim_workspace: symlinks (living on ext4) that expose the
# DiffusionDrive code checkout and the /mnt/e data tree under the paths the
# stock NAVSIM configs expect.  Re-runnable; existing links are replaced.
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-/mnt/e/code/data}"
CODE_ROOT="${CODE_ROOT:-/mnt/e/code/DiffusionDrive}"
WS="$HOME/navsim_workspace"

mkdir -p "$WS/openscene"

ln -sfn "$CODE_ROOT/navsim"                  "$WS/navsim"
ln -sfn "$DATA_ROOT/navsim_logs"             "$WS/openscene/navsim_logs"
ln -sfn "$DATA_ROOT/trainval_sensor_blobs"   "$WS/openscene/sensor_blobs"
ln -sfn "$DATA_ROOT/maps"                    "$WS/maps"
ln -sfn "$DATA_ROOT/exp"                     "$WS/exp"

echo "workspace: $WS"
ls -l "$WS" "$WS/openscene"
echo
echo "next:"
echo "  source $CODE_ROOT/scripts/env/navsim_env.sh"
echo "  python -c 'import navsim; print(navsim.__file__)'"
echo "  ls \"\$OPENSCENE_DATA_ROOT/sensor_blobs/trainval\" | head"
