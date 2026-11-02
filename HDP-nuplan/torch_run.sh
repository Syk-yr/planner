export CUDA_VISIBLE_DEVICES=0 # ,1,2,3,4,5,6,7

###################################
# User Configuration Section
###################################
RUN_PYTHON_PATH=/home/syk/miniconda3/envs/flow/bin/python # python path (e.g., "/home/xxx/anaconda3/envs/hdp_nuplan/bin/python")

# Set training data path
TRAIN_SET_PATH='/home/syk/workspace/preprocess2' # preprocess data using data_process.sh
TRAIN_SET_LIST_PATH='/home/syk/workspace/Planner/HDP-nuplan/preprocess2.json' # json list of processed data
FILE_PATH='/home/syk/workspace/Planner/HDP-nuplan/normalization.json'
ACHOR_PATH='/home/syk/workspace/Planner/HDP-nuplan/hdp_nuplan/data_process/anchor_traj_20_2_astd.pt'
###################################

$RUN_PYTHON_PATH -m torch.distributed.run --nnodes 1 --nproc-per-node 1 --standalone /home/syk/workspace/Planner/HDP-nuplan/train_predictor.py \
--train_set  $TRAIN_SET_PATH \
--train_set_list  $TRAIN_SET_LIST_PATH \
--diffusion_model_type "x_start" \
--anchor_path $ACHOR_PATH \
--num_modes 20 \
--diffusion_supervision_type "x_start" \
--normalization_file_path $FILE_PATH \
--planner_type "drift" \
--batch_size 512 \
--ddp True \
--train_scorer True \
--train_epochs 30 \
--resume_model_path '/home/syk/workspace/Planner/training_log/hyper-drift-planner-training/hyper-drift-planner-training/2026-09-16-segmode25/model_epoch_80_trainloss_0.0216.pth'