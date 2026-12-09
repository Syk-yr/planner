#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
if [[ ${CONDA_DEFAULT_ENV:-} != plan && -f /home/syk/miniconda3/etc/profile.d/conda.sh ]]; then
  source /home/syk/miniconda3/etc/profile.d/conda.sh
  conda activate plan
fi
set -u
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
exec python -u -m navsim.agents.dino_drift.teacher_scene_cache \
  --cache "${DINO_CACHE:-$PWD/data/dino_w4s_cache_v1}" \
  --checkpoint "${W4S_CKPT:-$PWD/data/ckpt/w4s_navsim_ep23.ckpt}" \
  --batch-size "${BATCH_SIZE:-16}" --workers "${NUM_WORKERS:-12}" "$@"
