###################################
# User Configuration Section
###################################
NUPLAN_DATA_PATH="/home/syk/workspace/Hyper-Diffusion-Planner/dataset/nuplan-v1.1/trainval" # nuplan training data path (e.g., "/data/nuplan-v1.1/trainval")
NUPLAN_MAP_PATH="/home/syk/workspace/Hyper-Diffusion-Planner/dataset/maps" # nuplan map path (e.g., "/data/nuplan-v1.1/maps")
NUPLAN_TRAIN_JSON="/home/syk/workspace/Hyper-Diffusion-Planner/HDP-nuplan/nuplan_train_p2.json"
NUPLAN_PREPROCESS_JSON="/home/syk/workspace/Hyper-Diffusion-Planner/HDP-nuplan/nuplan_preprocess_j2.json"
TRAIN_SET_PATH="/home/syk/workspace/Hyper-Diffusion-Planner/dataset/preprocess_2" # preprocess training data
###################################
python /home/syk/workspace/Hyper-Diffusion-Planner/HDP-nuplan/data_process.py \
--data_path $NUPLAN_DATA_PATH \
--map_path $NUPLAN_MAP_PATH \
--train_json $NUPLAN_TRAIN_JSON \
--preprocess_json $NUPLAN_PREPROCESS_JSON \
--save_path $TRAIN_SET_PATH \
--total_scenarios 1000000 \

