# Drift 统一缓存

`run_dataset_caching.py agent=drift_agent agent.config.refined_supervision=multimodal` 用一次作业完成 metric → PDM refine → Drift 特征和标签缓存，复用原有统一缓存实现。
全量模式按日志分发，每个 worker 每次只加载一个日志；同一场景的 metric 和 refine 结果在内存中传递。
设置 `max_scenes` 的调试模式仍先发现 token，以保留全局样本上限。

最终保留两类输出：

- `metric_cache_path`：现有 NAVSIM metric 格式，用于 PDM 选择和评估，可复用之前生成的同一 split 缓存。
- `cache_path`：现有 Drift 特征、GT 和多轨迹正样本标签。训练使用 `CacheOnlyDataset`，每个 batch 不读取 metric 或原始 refine 缓存。

不写新的 `pdm_refined_target.gz` 中间文件。`refined_cache_path` 仅用于读取已有且配置、schema、metric 来源匹配的中间结果；目录不存在也可以运行。
保留旧三个入口。PDM 参数位于共享 `config/pdm_refinement/refiner/pdm_refiner.yaml`。
2026-10-26起只读取/生成v3质量协议标签，复用已有传感器与GT缓存；筛选要求见 `../common/PDM_REFINEMENT.md`。

## WSL 命令

以下沿用已有 metric 缓存位置，避免重新生成另一份。若实际缓存放在别处，只改对应变量。

```bash
source /home/syk/miniconda3/etc/profile.d/conda.sh
conda activate planner

export NAVSIM_DEVKIT_ROOT="/mnt/e/code/DiffusionDrive"
export PYTHONPATH="$NAVSIM_DEVKIT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="/mnt/e/code/data/maps"
export OPENSCENE_DATA_ROOT="/mnt/e/code/data"
export NAVSIM_EXP_ROOT="/mnt/e/code/data/exp"
export DRIFT_METRIC_CACHE="$HOME/navsim_workspace/metric_cache_navtrain"
export DRIFT_TRAIN_CACHE="$NAVSIM_EXP_ROOT/training_cache"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

cd "$NAVSIM_DEVKIT_ROOT"
python navsim/planning/script/run_dataset_caching.py \
  agent=drift_agent train_test_split=navtrain \
  experiment_name=caching_drift_native8 \
  navsim_log_path="$HOME/navsim_workspace/navsim_logs/trainval" \
  sensor_blobs_path="$OPENSCENE_DATA_ROOT/trainval_sensor_blobs/trainval" \
  +metric_cache_path="$DRIFT_METRIC_CACHE" \
  cache_path="$DRIFT_TRAIN_CACHE" \
  agent.config.refined_supervision=multimodal \
  agent.config.image_pretrained=false \
  force_cache_computation=false \
  worker=single_machine_thread_pool \
  worker.use_process_pool=true \
  worker.max_workers=2
```

该命令默认从 `$NAVSIM_EXP_ROOT/pdm_refined_cache_v3` 读取已有中间缓存；若旧文件位于其他位置，设置 `REFINED_CACHE_PATH=/实际路径`。
不需要提前生成独立 refine 文件；缺失部分自动生成。原 `run_drift_caching.py` 仍可兼容已有命令。
不要和原缓存作业同时写同一目录；可以等待旧作业结束，再复用它已写好的 metric 文件。

完成全部缓存后，复用 DiffusionDrive 的公共训练入口和配置：

```bash
python navsim/planning/script/run_training.py \
  agent=drift_agent \
  experiment_name=training_drift_agent \
  train_test_split=navtrain \
  split=trainval \
  trainer.params.max_epochs=100 \
  cache_path="$DRIFT_TRAIN_CACHE" \
  use_cache_without_dataset=True \
  force_cache_computation=False
```

默认启用GT-only、SegModeDecoder23。完成v3标签质量审核后追加 `agent.config.refined_supervision=multimodal`；普通解码器追加 `agent.config.is_seg_decoder=false`。
完整训练参数及双解码器说明见 [DRIFT.md](DRIFT.md)。
训练的 `pdm_refined_cache_path` 为原 builder 接口所需的配置项，默认回退为训练缓存路径；cache-only 模式不会打开独立 refine 目录。
训练命令沿用原 GPU 配置，仍需可用的 CUDA/PyTorch 环境。统一缓存本身只用 CPU。

## 复用与边界

- 新入口在每个训练样本目录写一个很小的 `drift_cache_manifest.json`，记录参数和日志/metric 来源。完成且签名一致的样本跳过计算。
- 签名只包含影响数据结果的配置。切换解码器或修改 loss/优化参数不触发重建；兼容的旧版本签名只升级 manifest。
- 已有旧训练缓存没有这个标记：特征和 GT 文件存在时保留，refine 标签重新确认/转换一次，再写标记。之后可完整跳过。
- 修改 `refiner.*` 后重跑新入口，只更新 refine 标签，保留相同配置的传感器特征和 GT。
- `force_cache_computation=true` 强制重建训练缓存；`force_feature_computation=true` 强制重建 metric 并重新 refine。
- 文件使用原训练格式，逐文件临时写入后替换。任何场景失败时作业最终报错，不宣称完整缓存成功。恢复运行可补齐失败场景。
- 传感器文件内容和处理代码版本没有逐文件哈希。替换原始传感器数据或修改特征算法后，应强制重建训练缓存或使用新目录。
- 合并保存 metric 索引，子集运行不会抹去原完整索引。不支持多个作业同时写同一缓存目录。
- 训练读取量本来就仅为训练缓存，收益主要是预处理少加载日志、少实例化模型、少写/读 refine 中间文件；不承诺固定加速倍数或空间比例。

## 验证

运行离线检查：

```bash
python -m unittest discover -s tests -p test_drift_unified_cache.py -v
```

开发验证另使用一个真实场景，与此前 WSL 三阶段生成的 14 项张量逐项比较，并检查再次运行完全跳过计算。
这不代表已验证全量吞吐、峰值内存或训练收敛。
