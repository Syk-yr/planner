###################################
# User Configuration Section
###################################
NUPLAN_DATA_PATH="/home/syk/workspace/Planner/dataset/nuplan/nuplan-v1.1/train_singapore" # nuplan training data path (e.g., "/data/nuplan-v1.1/trainval")
NUPLAN_MAP_PATH="/home/syk/workspace/Planner/dataset/nuplan/maps" # nuplan map path (e.g., "/data/nuplan-v1.1/maps")
NUPLAN_TRAIN_JSON="/home/syk/workspace/Planner/dataset/nuplan/data_json/train_singapore3.json"
NUPLAN_PREPROCESS_JSON="/home/syk/workspace/Planner/dataset/nuplan/data_json/train_s.json"
TRAIN_SET_PATH="/home/syk/workspace/Planner/dataset/nuplan/preprocess_singapore" # preprocess training data
###################################
python /home/syk/workspace/Planner/HDP-nuplan/data_process.py \
--data_path $NUPLAN_DATA_PATH \
--map_path $NUPLAN_MAP_PATH \
--train_json $NUPLAN_TRAIN_JSON \
--preprocess_json $NUPLAN_PREPROCESS_JSON \
--save_path $TRAIN_SET_PATH \
--total_scenarios 62500 \

