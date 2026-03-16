###################################
# User Configuration Section
###################################
NUPLAN_DATA_PATH="/home/syk/workspace/Hyper-Diffusion-Planner/dataset/nuplan-v1.1/trainval" # nuplan training data path (e.g., "/data/nuplan-v1.1/trainval")
NUPLAN_MAP_PATH="/home/syk/workspace/Hyper-Diffusion-Planner/dataset/maps" # nuplan map path (e.g., "/data/nuplan-v1.1/maps")
TRAIN_SET_PATH="/home/syk/workspace/Hyper-Diffusion-Planner/dataset/proprocess_flow" # preprocess training data
NUPLAN_TRAIN_JSON="/home/syk/workspace/Hyper-Diffusion-Planner/dataset/data_json/nuplan_train_p6.json"
NUPLAN_PREPROCESS_JSON="/home/syk/workspace/Hyper-Diffusion-Planner/dataset/data_json/nuplan_preprocess.json"
###################################

python /home/syk/workspace/Hyper-Diffusion-Planner/Flow/data_process.py \
--data_path $NUPLAN_DATA_PATH \
--map_path $NUPLAN_MAP_PATH \
--save_path $TRAIN_SET_PATH \
--train_json $NUPLAN_TRAIN_JSON \
--preprocess_json $NUPLAN_PREPROCESS_JSON \
--total_scenarios 100000 \

