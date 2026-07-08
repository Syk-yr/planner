export CUDA_VISIBLE_DEVICES=0 # ,1,2,3,4,5,6,7
export HYDRA_FULL_ERROR=1

###################################
# User Configuration Section
###################################
# Set environment variables
export NUPLAN_DEVKIT_ROOT="/home/syk/workspace/Planner/nuplan-devkit"  # nuplan-devkit absolute path (e.g., "/home/user/nuplan-devkit")
export NUPLAN_DATA_ROOT="/home/syk/workspace/Planner/dataset/nuplan"  # nuplan dataset absolute path (e.g. "/data")
export NUPLAN_MAPS_ROOT="/home/syk/workspace/Planner/dataset/nuplan/maps" # nuplan maps absolute path (e.g. "/data/nuplan-v1.1/maps")

# Dataset split to use
# Options: 
#   - "test14-random"
#   - "test14-hard"
#   - "val14"
SPLIT="test14-random"  # e.g., "val14"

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

echo "Processing $CKPT_FILE..."
FILENAME=$(basename "$CKPT_FILE")
FILENAME_WITHOUT_EXTENSION="${FILENAME%.*}"
  
python /home/syk/workspace/Planner/HDP-nuplan/hdp_nuplan/data_process/get_db_type.py \
  --config-dir $NUPLAN_DEVKIT_ROOT/nuplan/planning/script/config/simulation \
  --config-name default_simulation \
  --out-dir /home/syk/mini/nuplan-v1.1/test_random_selected_dbs \
  --db-root /media/syk/f7a6d618-f9c4-4ac0-9a2d-8fc85befbb90/home/vci/dataset/nuplan \
  --delete-bad --delete-runtime-failed \
  --recursive \
  --integrity-mode fast \
  -- \
  +simulation=$CHALLENGE \
  scenario_builder=$SCENARIO_BUILDER \
  scenario_filter=$SPLIT \
  verbose=true \
  worker=ray_distributed \
  worker.threads_per_node=128 \
  distributed_mode='SINGLE_NODE' \
  number_of_gpus_allocated_per_simulation=0.15 \
  hydra.searchpath="[pkg://hdp_nuplan.config.scenario_filter,pkg://hdp_nuplan.config,pkg://nuplan.planning.script.config.common,pkg://nuplan.planning.script.experiments]"