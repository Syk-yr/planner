###################################
# User Configuration Section
###################################
NUPLAN_DATA_PATH="/media/syk/f7a6d618-f9c4-4ac0-9a2d-8fc85befbb90/home/vci/dataset/nuplan" # nuplan training data path (e.g., "/data/nuplan-v1.1/trainval")
NUPLAN_MAP_PATH="/home/syk/workspace/Planner/dataset/nuplan/maps" # nuplan map path (e.g., "/data/nuplan-v1.1/maps")
NUPLAN_TRAIN_JSON="/home/syk/workspace/Planner/HDP-nuplan/train.json"
NUPLAN_PREPROCESS_JSON="/home/syk/workspace/Planner/HDP-nuplan/preprocess2.json"
TRAIN_SET_PATH="/home/syk/workspace/Planner/dataset/nuplan/preprocess2" # preprocess training data
###################################
python /home/syk/workspace/Planner/HDP-nuplan/data_process_2.py \
--data_path $NUPLAN_DATA_PATH \
--map_path $NUPLAN_MAP_PATH \
--train_json $NUPLAN_TRAIN_JSON \
--preprocess_json $NUPLAN_PREPROCESS_JSON \
--save_path $TRAIN_SET_PATH \
--total_scenarios 100000 \
--threads_per_node 24

