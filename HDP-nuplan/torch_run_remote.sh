export CUDA_VISIBLE_DEVICES=0,1,2,3,4 #,5,6,7

###################################
# User Configuration Section
###################################
RUN_PYTHON_PATH=/root/miniconda3/bin/python # python path (e.g., "/home/xxx/anaconda3/envs/hdp_nuplan/bin/python")

# Set training data path
TRAIN_SET_PATH='/root/autodl-tmp/preprocess2' # preprocess data using data_process.sh
TRAIN_SET_LIST_PATH='/root/planner/HDP-nuplan/preprocess2.json' # json list of processed data
FILE_PATH='/root/planner/HDP-nuplan/normalization.json'
ACHOR_PATH='/root/planner/HDP-nuplan/hdp_nuplan/data_process/anchor_traj_20_3.pt' # anchor file path (optional, set to "" if not used)
##########################

$RUN_PYTHON_PATH -m torch.distributed.run --nnodes 1 --nproc-per-node 2 --standalone /root/planner/HDP-nuplan/train_predictor.py \
--train_set  $TRAIN_SET_PATH \
--train_set_list  $TRAIN_SET_LIST_PATH \
--anchor_path $ACHOR_PATH \
--num_modes 20 \
--diffusion_model_type "x_start" \
--diffusion_supervision_type "x_start" \
--normalization_file_path $FILE_PATH \
--planner_type "drift" \
--use_xy_drift_affinity True \
--use_bridge_prior False \
--drift_step_scale 0.05 \
--batch_size 512 \
--ddp True \
--train_scorer False \
--train_epochs 80 \
--scorer_type safety \
# --resume_model_path "/root/planner/training_log/hyper-drift-planner-training/2026-07-02-19:52:13"

# sleep 5

# $RUN_PYTHON_PATH -m torch.distributed.run --nnodes 1 --nproc-per-node 3 --standalone /root/planner/HDP-nuplan/train_predictor.py \
# --train_set  $TRAIN_SET_PATH \
# --train_set_list  $TRAIN_SET_LIST_PATH \
# --anchor_path $ACHOR_PATH \
# --num_modes 20 \
# --diffusion_model_type "x_start" \
# --diffusion_supervision_type "x_start" \
# --normalization_file_path $FILE_PATH \
# --planner_type "drift" \
# --batch_size 3072 \
# --ddp True \
# --train_scorer True \
# --train_epochs 30 \
# --scorer_type safety \
# --resume_model_path "/root/planner/training_log/hyper-drift-planner-training/2026-07-02-19:52:13"

# shutdown -h now