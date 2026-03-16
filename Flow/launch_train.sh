export CUDA_VISIBLE_DEVICES=0 # ,1,2,3,4,5,6,7
export WANDB_API_KEY=null
export HYDRA_FULL_ERROR=1
export PROJECT_ROOT='/home/syk/workspace/Hyper-Diffusion-Planner/Flow'  # path to the repo
export SAVE_DIR='/home/syk/workspace/Hyper-Diffusion-Planner/training_log' # path to save training results
export TENSORBOARD_LOG_PATH='/home/syk/workspace/Hyper-Diffusion-Planner/training_log' # path to save tensorboard logs
export TRAINING_DATA='/home/syk/workspace/Hyper-Diffusion-Planner/dataset/preprocess' # path to the training data npz
export TRAINING_JSON='/home/syk/workspace/Hyper-Diffusion-Planner/Flow/train_set_list.json' # path to the training data list json
export TORCH_LOGS="dynamic,recompiles"

python -m torch.distributed.run --nnodes 1 --nproc-per-node 1 --standalone /home/syk/workspace/Hyper-Diffusion-Planner/Flow/flow_planner/trainer.py --config-name flow_planner_standard
