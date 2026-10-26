# 多样化 PDM refine 监督（schema v3）

PDM 生成、仿真与评分全部在离线阶段完成。训练只读缓存，推理不读取 GT 或 refine 标签。
相比单条 `refined_trajectory` 替代监督，v3 保存多条通过质量约束和距离去重的轨迹，用于 Drift 的多正样本吸引场。

## 生成与选择

1. 从 metric cache 的 centerline、当前状态、观测和限速构建 PDM 横向/纵向 proposals。
2. 在 GT 邻域加入时间缩放 `0.9/1.0/1.1` 和平滑横向偏移 `-0.5/0/0.5 m`；使用仿真结果进一步 refine。
3. PDMGenerator 默认返回 51 个状态，但只填充前 41 个 proposal 状态。拼接前截取同一 4 s 时域。
4. PDM 数组包含 t=0，采样索引为 `5,10,…,40`。这与 Drift 不含 t=0 的输出索引不同。
5. 仿真结果转为最终 float32、2 Hz 局部标签，重新经 NAVSIM 转换和跟踪；每条标签单独与相同的 cached PDM reference 配对评分。
   这样不会因为添加其他候选改变 progress 分母，保存的分数对应实际保存的轨迹。
6. 保存仿真的原生10Hz标签，并从同一条轨迹抽样2Hz输出。原生标签本身和2Hz输出的LQR/bicycle跟踪结果均要求no-at-fault-collision、drivable、TTC和driving-direction全通过。
   原标签速度/加速度从位置重建并转换到车辆坐标，不能使用NAVSIM转换器为LQR预留的零值。
   两者还要求与观测中所有对象无车身几何相交（不只无责任碰撞），最大车身角点跟踪误差≤0.5m。
   舒适性不是硬性否决条件，只保留为现有PDM加权评分项与原生标签诊断，不新增舒适性阈值。
   新增唯一物理质量参数`max_tracking_error`，单位m。平均XY GT偏差仍不超过2m。
7. 按 `PDM score - gt_deviation_weight * deviation` 排序，贪心选最多 8 条；与 GT 及已选轨迹的平均 XY 距离至少 0.25 m。
   GT 合格时，候选分数还需不低于 GT 加 `min_score_gain`。不合格 GT 不会通过分数门槛否决合格候选。

这些阈值控制标签质量和覆盖率，**不保证每个场景都有 8 条合格轨迹**。
没有合格 refine 的场景保留 GT、有效 mask 全 False；缺失 metric cache、缺失 refined 文件或错误 schema 则报错。
GT 作为原始示教始终保留，不等价于它也通过了 refine 的安全约束。
不将失败 proposal 自动作为 hard negatives；当前排斥场仍来自 drifting generator 分布，避免改变原始目标定义。

## 缓存格式

文件位置仍为 `refined_cache/{log}/{scene_token}/pdm_refined_target.gz`。

| 字段 | 语义 |
| --- | --- |
| `schema_version=3` | 拒绝旧格式及旧采样语义 |
| `quality_protocol` | 必须为 `native_dense_and_tracked_safety_v1`，旧缓存拒绝进入目标构建 |
| `interval_length=0.5`, `coordinate_frame=ego_rear_axle` | 时间与坐标契约 |
| `refined_trajectories [K,8,3]` | 可变数量的多样化合格轨迹 |
| `refined_trajectories_dense [K,40,3]`、`dense_interval_length=0.1` | 原生仿真轨迹；抽样必须与2Hz标签一致 |
| `refined_scores [K]`, `refined_deviations [K]`, `refined_sources [K]` | 每条标签的评分、偏差、来源 |
| `refined_trajectory [8,3]`, `refined_valid` | 单条替代监督兼容字段；valid=False 时保持原始 GT |
| `pdm_score`, `gt_pdm_score`, `gt_deviation`, `selected_source` | 单条选择诊断 |
| `num_candidates` | 去重筛选前的候选总数 |
| `refiner_config`, `metric_source`, `token` | 生成配置、来源文件路径/大小/修改时间、scene 标识 |

TargetBuilder 将 pool 填充到固定 K，生成 `refined_trajectories_valid`、`refined_trajectories_scores`；
Drift 额外获得 `refined_trajectories_drift [K,40,3]`，直接读取原生轨迹，不重新插值；不一致或缺失的dense标签报错。
builder 名称含 schema、输出采样、K 和 Drift 采样，避免混用旧训练缓存。
只使用完整训练缓存时，不必在训练机器再次挂载离线 refined 源目录；实际构建标签时才检查文件。

写缓存使用临时文件再替换；任务只跳过 schema、生成配置和 metric 来源均匹配的文件。
旧版、损坏或配置不同的文件会重新生成。worker 汇总使用 nuPlan `worker_map` 的扁平结果。
存在失败或缺失 metric cache 时任务最终报错，并保留已成功写出的文件供续跑。
日志输出新处理场景中的正样本总数和有正样本场景数；已有匹配缓存另计为 skipped。

## 执行顺序

以下命令在原有 NAVSIM Linux 环境执行，并确保训练/验证所需场景均有 metric cache。

```bash
# 1. 原有 metric cache
python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_metric_caching.py" \
  train_test_split=navtrain worker=single_machine_thread_pool

# 2. 生成 v3 多轨迹 refine 标签
export REFINED_CACHE_PATH="$NAVSIM_EXP_ROOT/pdm_refined_cache_v3"
bash scripts/data/run_pdm_refinement_caching.sh

# 3. 新的训练缓存
python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_dataset_caching.py" \
  agent=drift_agent train_test_split=navtrain \
  agent.config.image_pretrained=false \
  agent.config.refined_supervision=multimodal \
  agent.config.pdm_refined_cache_path="$REFINED_CACHE_PATH" \
  cache_path="$NAVSIM_EXP_ROOT/drift_training_cache_v2" force_cache_computation=true

# 4. 完成缓存质量审核后，显式启用多正样本监督
bash scripts/training/run_drift_training.sh \
  cache_path="$NAVSIM_EXP_ROOT/drift_training_cache_v2" use_cache_without_dataset=true \
  agent.config.refined_supervision=multimodal
```

若使用已有目录，请重跑离线 refine，再强制重建训练缓存；不能仅修改训练开关后复用旧标签。
`none/refined/mixed` 仍可用于消融；DiffusionDrive baseline 支持这三种单轨迹监督模式，
`multimodal` 专用于 Drift，不会把它伪装成 diffusion 的普通 MSE 监督。

## 验证与限制

`tests/test_drift_refinement.py` 使用真实 PDMGenerator、PDMSimulator、PDMScorer 和合成直路/空观测，
检查默认 51/41 状态拼接、0.5–4 s 时刻、候选多样性、与 `pdm_score()` 的逐条分数一致性以及缓存读写。
它不使用真实 nuPlan 地图或 NAVSIM 传感器数据；实际缓存覆盖率、计算成本和训练收益需要在真实数据上验证。
由于需要重新跟踪并逐条配对评分，v3 的离线生成比原来整批一次评分更贵；这是保证标签与评分语义一致的代价。

## 安全边界

v3是严格的离线伪标签过滤，不是安全证明。NAVSIM v1 metric cache的未来交通参与者来自日志回放；
默认不含完整交通灯几何/状态。已有红灯占用多边形会被接触检查拦截，但不能由缺失信息证明信号合规。
10Hz离散检查、原始2Hz观测插值、运动学模型误差和其他车的反应仍有限制。
GT示教也不自动获得refine安全认证。允许合法pool为空，不补足固定数量、不把失败candidate放进吸引场。
训练默认GT-only。v3标签只有显式启用multimodal才进入弱rec和漂移正样本；不对refine做强制一对一回归。
旧v2源缓存需重新筛选，新训练目标文件名带v3；外层`drift_training_cache_v2`目录可继续复用相机/LiDAR缓存。
缺少v3标签的场景不会被CacheOnlyDataset收录；审核时同时检查场景覆盖率，避免部分缓存造成样本偏置。
