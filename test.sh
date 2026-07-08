#!/bin/bash
set -uo pipefail

###############################################
# 配置区
###############################################
SEARCH_PATTERN="run_simulation.py.*hyper_drift_planner"
TIMEOUT_SECONDS=15000
WAIT_INTERVAL=60
KILL_ORPHAN_RAY=true

SCRIPTS=(
    # "/home/syk/workspace/Planner/sim_hdp_runner_next.sh"
    "/home/syk/workspace/Planner/sim_hdp_runner_next1.sh"
    "/home/syk/workspace/Planner/sim_hdp_runner_next2.sh"
    # "/home/syk/workspace/Planner/sim_hdp_runner_next3.sh"
    # "/home/syk/workspace/Planner/sim_hdp_runner_next4.sh"
    # "/home/syk/workspace/Planner/sim_hdp_runner_next5.sh"
    # "/home/syk/workspace/Planner/sim_hdp_runner_next6.sh"
    # "/home/syk/workspace/Planner/sim_hdp_runner_next7.sh"
    # "/home/syk/workspace/Planner/sim_hdp_runner_next8.sh"
    # "/home/syk/workspace/Planner/sim_hdp_runner_next9.sh"
)

###############################################
# 工具函数
###############################################
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"
}

cleanup_ray() {
    log "Stopping Ray..."
    ray stop --force || true
    sleep 5

    if [ "${KILL_ORPHAN_RAY}" = true ]; then
        local orphan_count
        orphan_count=$(pgrep -fc "ray::" 2>/dev/null || echo "0")
        if [ "${orphan_count}" -gt 0 ]; then
            log "Killing ${orphan_count} orphan ray:: worker processes..."
            pkill -f "ray::" || true
            sleep 5
        fi
    fi
    log "Ray stopped."
}

###############################################
# 第一阶段：等待当前进程
###############################################
WAIT_PID=$(pgrep -f "${SEARCH_PATTERN}" | head -1 || true)

if [ -z "${WAIT_PID}" ]; then
    log "[WARNING] No running process matching '${SEARCH_PATTERN}' found."
    log "           Proceeding directly to the script queue."
else
    log "========== Waiting for current process =========="
    log "PID: ${WAIT_PID}"
    log "Script queue size: ${#SCRIPTS[@]}"

    while kill -0 "${WAIT_PID}" 2>/dev/null; do
        log "PID ${WAIT_PID} is still running, sleeping ${WAIT_INTERVAL}s..."
        sleep "${WAIT_INTERVAL}"
    done

    log "========== Current process (PID ${WAIT_PID}) finished =========="
fi

###############################################
# 第二阶段：顺序执行脚本队列
###############################################
TOTAL=${#SCRIPTS[@]}
CURRENT=0
FAILED=0

for SH in "${SCRIPTS[@]}"; do
    CURRENT=$((CURRENT + 1))
    BASENAME=$(basename "${SH}")
    log ""
    log "========== [${CURRENT}/${TOTAL}] ${BASENAME} =========="

    if [ ! -f "${SH}" ]; then
        log "[ERROR] Script not found, skipping: ${SH}"
        FAILED=$((FAILED + 1))
        continue
    fi

    cleanup_ray

    log "Starting at $(date '+%Y-%m-%d %H:%M:%S')..."
    START_EPOCH=$(date +%s)

    if [ "${TIMEOUT_SECONDS}" -gt 0 ]; then
        timeout "${TIMEOUT_SECONDS}" bash "${SH}"
        EXIT_CODE=$?
    else
        bash "${SH}"
        EXIT_CODE=$?
    fi

    END_EPOCH=$(date +%s)
    ELAPSED=$((END_EPOCH - START_EPOCH))
    ELAPSED_MIN=$((ELAPSED / 60))
    ELAPSED_SEC=$((ELAPSED % 60))

    if [ ${EXIT_CODE} -eq 0 ]; then
        log "[OK] ${BASENAME} finished successfully (${ELAPSED_MIN}m${ELAPSED_SEC}s)"
    elif [ ${EXIT_CODE} -eq 124 ]; then
        log "[ERROR] ${BASENAME} TIMED OUT after ${TIMEOUT_SECONDS}s"
        FAILED=$((FAILED + 1))
    else
        log "[ERROR] ${BASENAME} failed with exit code ${EXIT_CODE} (${ELAPSED_MIN}m${ELAPSED_SEC}s)"
        FAILED=$((FAILED + 1))
    fi
done

###############################################
# 第三阶段：最终清理与汇总
###############################################
cleanup_ray

log ""
log "========== Summary =========="
log "Total scripts:  ${TOTAL}"
log "Completed:      $((TOTAL - FAILED))"
log "Failed/Skipped: ${FAILED}"
log "End time:       $(date '+%Y-%m-%d %H:%M:%S')"

if [ "${FAILED}" -gt 0 ]; then
    exit 1
fi
exit 0
