export CUDA_VISIBLE_DEVICES=0 # ,1,2,3,4,5,6,7

###################################
# User Configuration Section
###################################
RUN_PYTHON_PATH=/root/miniconda3/envs/plan/bin/python # python path (e.g., "/home/xxx/anaconda3/envs/hdp_nuplan/bin/python")

# Set training data path
TRAIN_SET_PATH='/root/yisu-data/preprocess' # preprocess data using data_process.sh
TRAIN_SET_LIST_PATH='/root/planner/HDP-nuplan/preprocess_mini.json' # json list of processed data
FILE_PATH='/root/planner/HDP-nuplan/normalization.json'
##########################

$RUN_PYTHON_PATH -m torch.distributed.run --nnodes 1 --nproc-per-node 1 --standalone /root/planner/HDP-nuplan/train_predictor.py \
--train_set  $TRAIN_SET_PATH \
--train_set_list  $TRAIN_SET_LIST_PATH \
--diffusion_model_type "x_start" \
--diffusion_supervision_type "x_start" \
--normalization_file_path $FILE_PATH \
--planner_type "drift" \
--batch_size 128 \
--resume_model_path "/root/planner/training_log/hyper-drift-planner-training/2026-03-26-11:08:52"
