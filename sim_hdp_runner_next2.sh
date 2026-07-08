export CUDA_VISIBLE_DEVICES=0 # ,1,2,3,4,5,6,7
export HYDRA_FULL_ERROR=1

###################################
# User Configuration Section
###################################
# Set environment variables
export NUPLAN_DEVKIT_ROOT="/home/syk/workspace/Planner/nuplan-devkit"  # nuplan-devkit absolute path (e.g., "/home/user/nuplan-devkit")
export NUPLAN_MAPS_ROOT="/home/syk/workspace/Planner/dataset/nuplan/maps" # nuplan maps absolute path (e.g. "/data/nuplan-v1.1/maps")
export NUPLAN_EXP_ROOT="/mnt/F" # nuplan experiment absolute path (e.g. "/data/nuplan-v1.1/exp")

# Dataset split to use
# Options: 
#   - "test14-random"
#   - "test14-hard"
#   - "val14"
SPLIT="val14_one_scenatio"  # e.g., "val14"
export NUPLAN_DATA_ROOT="/mnt/F" # "/home/syk/workspace/Planner/dataset/nuplan"  #"/home/syk/mini" #  "/home/syk/mini" #     nuplan dataset absolute path (e.g. "/data")
PACK=/home/syk/workspace/Planner/training_log/hyper-drift-planner-training/2026-05-29-mode23_nodrift_fixedAnchor/model_epoch_60_trainloss_0.0283.pth
ARGS_FILE=/home/syk/workspace/Planner/training_log/hyper-drift-planner-training/2026-07-03-seg_noover_20/args.json
CKPT_FILE=/home/syk/workspace/Planner/training_log/hyper-drift-planner-training/2026-07-03-seg_noover_20/model_epoch_80_trainloss_0.0264.pth
SCORER_CKPT_FILE=/home/syk/workspace/Planner/training_log/hyper-drift-planner-training/2026-07-03-seg_noover_20/scorer_epoch_30_trainloss_0.3243.pth

# Challenge type
# Options: 
#   - "closed_loop_nonreactive_agents"
#   - "closed_loop_reactive_agents"
CHALLENGE="closed_loop_reactive_agents"  # e.g., "closed_loop_nonreactive_agents"
###################################

PLANNER=hyper_drift_planner # hyper_diffusion_planner # 
BRANCH_NAME=${PLANNER}_nuplan

if [ "$SPLIT" == "val14" ]; then
    SCENARIO_BUILDER="nuplan"
else
    SCENARIO_BUILDER="nuplan_challenge"
fi
SCENARIO_BUILDER="nuplan"
echo "Processing $CKPT_FILE..."
FILENAME=$(basename "$CKPT_FILE")
FILENAME_WITHOUT_EXTENSION="${FILENAME%.*}"

SCENARIO_TYPES=(
    # "starting_left_turn"
    # "starting_right_turn"
    # "starting_straight_traffic_light_intersection_traversal"
    # "stopping_with_lead"
    # "high_lateral_acceleration"
    # "high_magnitude_speed"
    # "low_magnitude_speed"
    # "traversing_pickup_dropoff"
    # "waiting_for_pedestrian_to_cross"
    # "behind_long_vehicle"
    # "stationary_in_traffic"
    # "near_multiple_vehicles"
    # "changing_lane"
    # "following_lane_with_lead"
    "val14_one_scenatio"
)

TOTAL_TYPES=${#SCENARIO_TYPES[@]}
CURRENT=0


python $NUPLAN_DEVKIT_ROOT/nuplan/planning/script/run_simulation.py \
    +simulation=$CHALLENGE \
    planner=$PLANNER \
    planner.${PLANNER}.config.args_file=$ARGS_FILE \
    planner.${PLANNER}.ckpt_path=$CKPT_FILE \
    planner.${PLANNER}.scorer_ckpt_path=null \
    planner.${PLANNER}.enable_refine=false \
    planner.${PLANNER}.render=true \
    planner.${PLANNER}.save_dir="/home/syk/workspace/Planner/vis" \
    planner.${PLANNER}.config.refine_fail_fast=true \
    planner.${PLANNER}.config.refine_log_interval=1 \
    planner.${PLANNER}.config.refine_initstable_time=0 \
    scenario_builder=$SCENARIO_BUILDER \
    scenario_filter=$SPLIT \
    experiment_uid=$PLANNER/$SPLIT/$BRANCH_NAME/${FILENAME_WITHOUT_EXTENSION}_$(date "+%Y-%m-%d-%H-%M-%S") \
    verbose=true \
    worker=ray_distributed \
    worker.threads_per_node=22 \
    distributed_mode='SINGLE_NODE' \
    number_of_gpus_allocated_per_simulation=0.15 \
    enable_simulation_progress_bar=true \
    hydra.searchpath="[pkg://hdp_nuplan.config.scenario_filter, pkg://hdp_nuplan.config, pkg://nuplan.planning.script.config.common, pkg://nuplan.planning.script.experiments]"