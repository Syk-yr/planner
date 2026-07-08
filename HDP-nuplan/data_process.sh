###################################
# User Configuration Section
###################################
NUPLAN_DATA_PATH="/home/syk/mini/nuplan-v1.1/mini" # nuplan training data path (e.g., "/data/nuplan-v1.1/trainval")
NUPLAN_MAP_PATH="/home/syk/workspace/Planner/dataset/nuplan/maps" # nuplan map path (e.g., "/data/nuplan-v1.1/maps")
NUPLAN_TRAIN_JSON="/home/syk/workspace/Planner/HDP-nuplan/nuplan_mini.json"
NUPLAN_PREPROCESS_JSON="/home/syk/workspace/Planner/HDP-nuplan/preprocess_mini2.json"
TRAIN_SET_PATH="/home/syk/workspace/Planner/dataset/nuplan/preprocess_mini2" # preprocess training data
###################################
python /home/syk/workspace/Planner/HDP-nuplan/data_process_2.py \
--data_path $NUPLAN_DATA_PATH \
--map_path $NUPLAN_MAP_PATH \
--train_json $NUPLAN_TRAIN_JSON \
--preprocess_json $NUPLAN_PREPROCESS_JSON \
--save_path $TRAIN_SET_PATH \
--total_scenarios 1000000 \
--threads_per_node 24

