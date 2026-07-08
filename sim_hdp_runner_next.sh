export CUDA_VISIBLE_DEVICES=0 # ,1,2,3,4,5,6,7
export HYDRA_FULL_ERROR=1

###################################
# User Configuration Section
###################################
# Set environment variables
export NUPLAN_DEVKIT_ROOT="/home/syk/workspace/Planner/interPlan/interplan"  # nuplan-devkit absolute path (e.g., "/home/user/nuplan-devkit")
export NUPLAN_MAPS_ROOT="/home/syk/workspace/Planner/dataset/nuplan/maps" # nuplan maps absolute path (e.g. "/data/nuplan-v1.1/maps")
export NUPLAN_EXP_ROOT="/mnt/F" # nuplan experiment absolute path (e.g. "/data/nuplan-v1.1/exp")

# Dataset split to use
# Options: 
#   - "test14-random"
#   - "test14-hard"
#   - "val14"
SPLIT="interplan10"  # e.g., "val14"
export NUPLAN_DATA_ROOT="/mnt/F" # "/home/syk/workspace/Planner/dataset/nuplan"  #"/home/syk/mini" #  "/home/syk/mini" #     nuplan dataset absolute path (e.g. "/data")
PACK=/home/syk/workspace/Planner/training_log/hyper-drift-planner-training/2026-05-28-segmode23_bridge_80safe_scorer
ARGS_FILE=${PACK}/args.json
CKPT_FILE=${PACK}/model_epoch_80_trainloss_0.0335.pth
SCORER_CKPT_FILE=${PACK}/scorer_epoch_30_trainloss_0.3032.pth

# Challenge type
# Options: 
#   - "closed_loop_nonreactive_agents"
#   - "closed_loop_reactive_agents"
CHALLENGE="default_interplan_benchmark"  # e.g., "closed_loop_nonreactive_agents"
###################################

PLANNER=hyper_drift_planner # hyper_diffusion_planner # 
BRANCH_NAME=${PLANNER}_interplan

if [ "$SPLIT" == "val14" ]; then
    SCENARIO_BUILDER="nuplan"
else
    SCENARIO_BUILDER="nuplan_challenge"
fi

echo "Processing $CKPT_FILE..."
FILENAME=$(basename "$CKPT_FILE")
FILENAME_WITHOUT_EXTENSION="${FILENAME%.*}"

EXPERIMENT=sim_interplan_pdm_closed
python $NUPLAN_DEVKIT_ROOT/planning/script/run_simulation.py \
    +simulation=default_interplan_benchmark \
    planner=$PLANNER \
    planner.${PLANNER}.config.args_file=$ARGS_FILE \
    planner.${PLANNER}.ckpt_path=$CKPT_FILE \
    planner.${PLANNER}.scorer_ckpt_path=$SCORER_CKPT_FILE \
    planner.${PLANNER}.enable_refine=false \
    planner.${PLANNER}.config.refine_fail_fast=true \
    planner.${PLANNER}.config.refine_log_interval=1 \
    planner.${PLANNER}.config.refine_initstable_time=0 \
    scenario_filter=interplan10 \
    experiment_name=$EXPERIMENT \
    experiment_uid=$PLANNER/$SPLIT/$BRANCH_NAME/${FILENAME_WITHOUT_EXTENSION}_$(date "+%Y-%m-%d-%H-%M-%S") \
    verbose=true \
    worker=ray_distributed \
    worker.threads_per_node=22 \
    distributed_mode='SINGLE_NODE' \
    number_of_gpus_allocated_per_simulation=0.15 \
    enable_simulation_progress_bar=true \
    hydra.searchpath="[\
        pkg://interplan.planning.script.config.simulation,\
        pkg://interplan.planning.script.experiments,\
        pkg://interplan.planning.script.config.common,\
        pkg://nuplan.planning.script.config.common,\
        pkg://nuplan.planning.script.config.simulation,\
        pkg://nuplan.planning.script.experiments,\
        pkg://hdp_nuplan.config \
    ]"