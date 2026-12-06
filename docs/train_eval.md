# DiffusionDrive Training and Evaluation

## 1. Cache dataset for faster training and evaluation
```bash
# cache dataset for training
python navsim/planning/script/run_dataset_caching.py agent=diffusiondrive_agent experiment_name=training_diffusiondrive_agent train_test_split=navtrain
python navsim/planning/script/run_drift_caching.py train_test_split=navtrain
  # navsim_log_path="$OPENSCENE_DATA_ROOT/navsim_logs/trainval" \
  # sensor_blobs_path="$OPENSCENE_DATA_ROOT/sensor_blobs/trainval" \
  # metric_cache_path="$DRIFT_METRIC_CACHE" \
  # cache_path="$DRIFT_TRAIN_CACHE" \
  # force_feature_computation=false \
  # force_cache_computation=false \
  # worker=single_machine_thread_pool \
  # worker.use_process_pool=true \
  # worker.max_workers=24
# cache dataset for evaluation
python navsim/planning/script/run_metric_caching.py train_test_split=navtest cache.cache_path=$NAVSIM_EXP_ROOT/metric_cache 
sensor_blobs_path=$OPENSCENE_DATA_ROOT/sensor_blobs/test
 
```

## 2. Training
If your training machine does not have network access, you should download the pretrained ResNet-34 model from [huggingface](https://huggingface.co/timm/resnet34.a1_in1k) and upload it to your training machine. You should also download the [clustered anchors](https://github.com/hustvl/DiffusionDrive/releases/download/DiffusionDrive_88p1_PDMS_Eval_file/kmeans_navsim_traj_20.npy)

Before starting training, ensure that you correctly set the `bkb_path` to the path of the downloaded pretrained ResNet-34 model. Additionally, set the `plan_anchor_path` to the path of the downloaded clustered anchors in the file located at `/path/to/DiffusionDrive/navsim/agents/diffusiondrive/transfuser_config.py`.

```bash
python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training.py \
        agent=diffusiondrive_agent \
        experiment_name=training_diffusiondrive_agent  \
        train_test_split=navtrain  \
        split=trainval   \
        trainer.params.max_epochs=100 \
        cache_path="${NAVSIM_EXP_ROOT}/training_cache/" \
        use_cache_without_dataset=True  \
        force_cache_computation=False 

#export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
#export NUPLAN_MAPS_ROOT="/home/syk/workspace/Planner/dataset/nuplan/maps"
#export NAVSIM_EXP_ROOT="/home/syk/workspace/planner-navsim/exp"
#export NAVSIM_DEVKIT_ROOT="/home/syk/workspace/planner-navsim"
#export OPENSCENE_DATA_ROOT="/mnt/F/navsim"
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="/root/autodl-tmp/maps"
export NAVSIM_EXP_ROOT="/root/planner_navsim/exp"
export NAVSIM_DEVKIT_ROOT="/root/planner_navsim"
export OPENSCENE_DATA_ROOT="/root/autodl-tmp"

python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training.py \
        agent=drift_agent \
        experiment_name=drift_agent_train  \
        train_test_split=navtrain  \
        split=trainval   \
        trainer.params.max_epochs=100 \
        cache_path="${OPENSCENE_DATA_ROOT}/training_cache/" \
        use_cache_without_dataset=True  \
        force_cache_computation=False 
```

## 3. Evaluation
You can use the following command to evaluate the trained model `export CKPT=/path/to/your/checkpoint.pth`, for example, you can download the our provided checkpoint from [huggingface](https://huggingface.co/hustvl/DiffusionDrive), and set `CKPT=/path/to/downloaded/huggingface_diffusiondrive_agent_ckpt/diffusiondrive_navsim_88p1_PDMS.pth`:
```bash
export CKPT=/home/syk/workspace/planner-navsim/exp/drift_agent_train/2026.11.01.18.01-updrit_bevloss/lightning_logs/version_0/checkpoints/epoch99-step66500.ckpt
python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py \
        train_test_split=navtest \
        agent=drift_agent \
        worker=ray_distributed \
        agent.checkpoint_path=$CKPT \
        agent.pdm_selection=true \
        experiment_name=drift_agent_eval
```

