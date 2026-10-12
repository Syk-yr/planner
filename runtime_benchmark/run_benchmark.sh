#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/syk/workspace/Planner
PYTHON_BIN=/home/syk/miniconda3/envs/flow/bin/python
RESULT_BASE=${1:-$ROOT/runtime_benchmark/results}
RUN_ID=${2:-$(date "+%Y-%m-%d_%H-%M-%S")}
PLANNER_SELECTION=${3:-drift,flow,diffusion,pluto}
RESULT_DIR=$RESULT_BASE/$RUN_ID

mkdir -p "$RESULT_DIR" "$RESULT_DIR/nuplan"

export CUDA_VISIBLE_DEVICES=0
export HYDRA_FULL_ERROR=1
export NUPLAN_DEVKIT_ROOT=$ROOT/nuplan-devkit
export NUPLAN_DATA_ROOT=/mnt/F
export NUPLAN_MAPS_ROOT=$ROOT/dataset/nuplan/maps
export NUPLAN_EXP_ROOT=$RESULT_DIR/nuplan
export RUNTIME_BENCHMARK_RUN_ID=$RUN_ID
export RUNTIME_BENCHMARK_WARMUP=${RUNTIME_BENCHMARK_WARMUP:-10}
export RUNTIME_BENCHMARK_MEASUREMENTS=${RUNTIME_BENCHMARK_MEASUREMENTS:-80}
export RUNTIME_BENCHMARK_MAX_ITERATIONS=${RUNTIME_BENCHMARK_MAX_ITERATIONS:-91}
export PYTHONPATH=$ROOT:$ROOT/HDP-nuplan:$ROOT/Flow-Planner:$ROOT/Diffusion-Planner:$ROOT/pluto:$ROOT/nuplan-devkit:${PYTHONPATH:-}

nvidia-smi --query-gpu=timestamp,index,name,temperature.gpu,clocks.sm,clocks.mem,memory.used,utilization.gpu --format=csv > "$RESULT_DIR/gpu_before.csv"

SEARCH_PATH='[pkg://runtime_benchmark.config,pkg://hdp_nuplan.config,pkg://flow_planner.nuplan_simulation,pkg://diffusion_planner.config,pkg://nuplan.planning.script.config.common,pkg://nuplan.planning.script.experiments]'

run_one() {
    local label=$1
    local planner_config=$2
    export RUNTIME_BENCHMARK_LOG=$RESULT_DIR/$label.jsonl

    "$PYTHON_BIN" "$NUPLAN_DEVKIT_ROOT/nuplan/planning/script/run_simulation.py" \
        +simulation=closed_loop_reactive_agents \
        planner="$planner_config" \
        scenario_builder=nuplan \
        scenario_filter=runtime_val14_subset \
        simulation_time_controller=runtime_limited_step \
        experiment_name=runtime_benchmark \
        experiment_uid="runtime_benchmark/$RUN_ID/$label" \
        output_dir="$RESULT_DIR/nuplan/$label" \
        worker=sequential \
        distributed_mode=SINGLE_NODE \
        number_of_gpus_allocated_per_simulation=1 \
        number_of_cpus_allocated_per_simulation=1 \
        max_callback_workers=1 \
        disable_callback_parallelization=true \
        "callback={}" \
        run_metric=false \
        exit_on_failure=true \
        enable_simulation_progress_bar=false \
        verbose=false \
        hydra.searchpath="$SEARCH_PATH" \
        2>&1 | tee "$RESULT_DIR/$label.console.log"
}

IFS=',' read -r -a planner_labels <<< "$PLANNER_SELECTION"
for label in "${planner_labels[@]}"; do
    case "$label" in
        drift) run_one drift runtime_drift_planner ;;
        flow) run_one flow runtime_flow_planner ;;
        diffusion) run_one diffusion runtime_diffusion_planner ;;
        pluto) run_one pluto runtime_pluto_planner ;;
        *) printf 'Unknown planner: %s\n' "$label" >&2; exit 2 ;;
    esac
done

nvidia-smi --query-gpu=timestamp,index,name,temperature.gpu,clocks.sm,clocks.mem,memory.used,utilization.gpu --format=csv > "$RESULT_DIR/gpu_after.csv"

"$PYTHON_BIN" -m runtime_benchmark.summarize \
    "$RESULT_DIR" \
    --output-dir "$RESULT_DIR" \
    --expected-count-per-scenario "$RUNTIME_BENCHMARK_MEASUREMENTS"

printf '%s\n' "$RESULT_DIR"
