# DiffusionDrive 编码 + HDP 双解码器

参数基准为 `DiscoRL/2026-10-15-refine_matched_seg_scorer/args.json`。
Drift 独立位于 `navsim/agents/drift/`，PDM目标组件位于 `navsim/agents/common/`。
本实现训练 planner，使用现有 PDM 评测函数选择候选；不迁移该文件的 scorer 训练阶段。
输入为相机、LiDAR（激光雷达）、驾驶指令和自车状态，另保留明确指定的地图路线条件。
不使用邻车真值矢量 Encoder，也没有毫米波雷达输入。

## 输入、编码与输出

相机拼接、LiDAR 直方图及 `status_feature` 直接使用 DiffusionDrive 的 feature builder。
Drift 使用本目录的 `DriftSceneEncoder` 和 `DriftBackbone`：多尺度传感器融合 →
8×8 BEV tokens + status token → 原 query Transformer → 31个256维 queries。
Drift 仅增加一个256→192线性投影，将这些 queries 作为场景 cross-attention 条件。
模块保持在模型根目录，既有 Drift checkpoint 的键名和初始化顺序不变。
Drift 不构造未使用的感知输出头/FPN；原 DiffusionDrive 仍保留它们。

恢复版本将所需的骨干、场景编码和学习率调度实现保留在 Drift 目录，
保证 `image_pretrained=false` 生效，不修改 DiffusionDrive 文件。
通用传感器配置和 feature builder 仍复用原实现，Drift 专用配置由 `DriftConfig` 声明。
运行源码对齐测试时可设置 `HDP_SOURCE_ROOT` 指向 nuPlan 源码目录；
缺少这份可选参考源码时只跳过对齐测试，不影响 Drift 运行。

| 数据 | 每个样本形状 | 含义 |
| --- | --- | --- |
| `camera_feature` | `[3,256,1024]` | 前方三相机拼图 |
| `lidar_feature` | `[1,256,256]` | LiDAR BEV 直方图 |
| `status_feature` | `[8]` | 4维指令、2维速度、2维加速度；与 DiffusionDrive 相同，不额外除20 |
| `route_lanes` | `[25,20,4]` | HDP 归一化的局部 `(x,y,dx,dy)` |
| `trajectory` | `[8,3]` | NAVSIM 0.5–4秒 GT `(x,y,heading)` |
| `trajectory_drift` | `[40,3]` | 同一 GT 插值到0.1–4秒 |
| `refined_trajectories_drift` | `[8,40,3]` | 原生10Hz仿真refine pool，带独立有效mask；不从2Hz重插值 |

路线使用原 HDP `RouteEncoder`，是输入侧明确保留的例外。
`AgentInput` 可直接提供 `route_lanes`，或提供 roadblock IDs、地图名和全局 rear-axle pose。
没有导航元数据会报错；明确为空的路线产生零路线条件。地图提取仅在需要时执行。
不使用 HDP 的矢量位姿扰动增强，避免传感器观测与 GT/refine 坐标不一致。

内部输出为归一化增量 `[dx,dy,cosθ,sinθ]`，mean=`[0,0,0,0]`、std=`[.5,.5,1,1]`。
逆归一化并累计位移后，输出40步物理轨迹 `prediction_all=[B,20,40,4]`；
抽取索引4、9、…、39，得到 `trajectory_candidates=[B,20,8,3]`。
4秒是对原8秒 HDP 的 NAVSIM 适配；2Hz 插值不意味着获得了真实10Hz观测。

## 双解码器与 prior

| 配置 | 解码器 | token | 一致性项 |
| --- | --- | --- | --- |
| `agent.config.is_seg_decoder=false` | ModeDecoder23 | 每个 mode/时间步一个 | 0 |
| `agent.config.is_seg_decoder=true`（默认） | SegModeDecoder23 | 每个 mode/分段一个 | 重叠段 L1 |

共同参数为20 modes、hidden192、depth3、heads6、dropout0.1。
分段长度20、重叠10，40步对应起点0/10/20的3段；线性拼接残差后加 full prior。
两者共用 matched loss、normalizer 和 prior，分段约束仅在分段模式启用。

`drift_assets/anchor_traj_20.pt` 是指定 `anchor_traj_20_3.pt` 的原始副本，包含20×80×4
anchor 及标准差；按 NAVSIM 截取前40步。`noise_std=.1` 仅在资产没有标准差时作为后备。
训练使用 anchor_gaussian2 和 bridge prior：λ∼U(.6,1)、bridge noise 系数.3、首轮启用，
沿用 HDP 隐含常数；低频 XY 噪声保持时间和为零及原始累计方差约束。
推理不构造 GT bridge，使用固定局部噪声，不读取 GT/refine 或消耗全局 RNG。
bridge 的训练/推理分布差异属于所选 HDP 方案，需通过实际评估判断影响。

## Loss（2026-10-26 修正）

GT 为原始示教；refine 仅为经过离线质量检查的可选伪标签。
令 `S={GT}∪valid_refine`，`d` 为归一化40×4增量状态的平均L1，`m*=argmin_m d(pred_m,GT)`：

```
target[m*] = GT
target[m] = argmin_{y in S} d(pred_m,y)  (m != m*)
L_rec = rec_weight * (0.95*d(pred[m*],GT) + 0.05/M*sum_m d(pred[m],target[m]))
L_total = L_rec + L_drift + L_consistency + 0.01*L_hybrid
```

每个 mode（包括 GT winner）均有0.05/M的监督质量；远距离不会因softmax权重接近零而失去回拉。
这里的 soft 指弱监督强度，不是把多条轨迹做软平均。目标选择 stop-gradient，单条完整轨迹作为目标。
GT winner始终回归GT；其余mode可靠近GT或可信refine，不强制给每条refine分配mode。
删除Hungarian refine覆盖约束以及`matched_gt_priority`开关。
只保留原有0.05弱监督预算，无新增rec温度/匹配权重/阈值。

漂移场保留原正样本权重：有refine时GT质量0.6、refine合计0.4；无refine时GT质量1。
所有modes仍参与漂移。漂移冲突投影现在使用完整rec梯度，包括所有mode的弱监督，
并固定已精确重建的L1坐标。它约束输出空间的局部方向，不能保证共享参数更新后全局不冲突。

`L_hybrid`仍只比较GT winner与GT：XY增量逆归一化、10步梯度窗口积分、XY平方误差。
普通decoder的consistency为0；分段decoder的重叠段L1乘0.1。
drift和rec在禁用autocast的FP32下计算；非有限有效标签、预测或loss均报错，padding不参与计算。

默认训练`refined_supervision=none`。审核新v3缓存后显式设`multimodal`，GT不被替换。
即使环境里设置了`REFINED_CACHE_PATH`，训练也不会自动启用refine。
验证记录oracle/all/worst-mode ADE；训练新增all/worst-mode support rec、refine使用比例及全mode监督比例。
有吸引力不等于保证所有轨迹安全或训练不会发散，仍需无GT bridge的真实数据验证。

## PDM 选择

`compute_trajectory_candidates(agent_input)` 仅生成候选；
`compute_trajectory(agent_input, metric_cache=..., simulator=..., scorer=...)` 调用现有PDM评分选择。
没有额外评分头、`mode_logits`、`loss_score`，也没有候选0后备选择。
缺metric cache明确报错；simulator/scorer可同时省略。每条候选与同一PDM reference配对评分，取最高分。

这是离线PDM选择：metric cache包含评测交通观测和地图。
原DiffusionDrive网络用分类logits选轨迹再做PDM评测，因此两者的选轨迹输入条件不相同。
仅提供AgentInput的test-server submission不能直接使用本离线选择接口。

## 配置清理与训练

删除迁移版的 `bev_token_grid`、重复自车编码、`abs_drift_gate_strength`、`drift_rec_ratio`、
`mode_refine_tau`、`mode_uniform_weight` 及非匹配rec/其他prior实验分支。
args中未被当前两种解码器使用的top-k、Seg25、邻车预测、scorer和矢量Encoder参数不迁移。
保留DiffusionDrive必要传感器/缓存配置及两种解码器，不新增评分器或loss调参体系。

训练沿用Lightning、AdamW和DiffusionDrive warmup-cosine调度：lr=5e-4、warmup5轮、总10轮、
seed3407、weight_decay=1e-4、image encoder学习率倍率0.5、最低lr=1e-6。
EMA每次优化器更新一次，衰减固定.999；梯度累积期间不会重复更新EMA。
默认每卡batch64、1设备、累积8次，有效全局batch512。启动日志显示实际四个数值。
累积batch不保证与单次512样本完全等价：BN和drift的batch尺度统计仍按micro-batch计算。

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate planner
export NAVSIM_DEVKIT_ROOT=/mnt/e/code/DiffusionDrive
export PYTHONPATH="$NAVSIM_DEVKIT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export NUPLAN_MAP_VERSION=nuplan-maps-v1.0
export NUPLAN_MAPS_ROOT=/mnt/e/code/data/maps
export OPENSCENE_DATA_ROOT=/mnt/e/code/data
export NAVSIM_EXP_ROOT=/mnt/e/code/data/exp
export DRIFT_TRAIN_CACHE="$NAVSIM_EXP_ROOT/drift_training_cache_v2"
cd "$NAVSIM_DEVKIT_ROOT"

# SegModeDecoder23：默认分段配置
bash scripts/training/run_drift_training.sh agent.config.is_seg_decoder=true

# ModeDecoder23：相同编码和loss，切换生成结构
bash scripts/training/run_drift_training.sh \
  agent.config.is_seg_decoder=false experiment_name=training_drift_mode23

# 两张卡保持有效global batch512：64 × 2 × 4
bash scripts/training/run_drift_training.sh \
  trainer.params.devices=2 trainer.params.accumulate_grad_batches=4

# 完整训练恢复；is_seg_decoder必须与保存时一致
bash scripts/training/run_drift_training.sh ckpt_path=/absolute/path/last.ckpt

# 原入口也可使用相同默认配置
python navsim/planning/script/run_training.py --config-name=default_drift_training
```

默认从统一训练缓存读取GT；显式启用multimodal后读取v3标签，不要求独立refine目录存在。
尚未生成训练缓存时使用 [UNIFIED_CACHING.md](UNIFIED_CACHING.md) 的统一流程。
只修改loss或切换解码器不重建传感器缓存；本次refine质量升级必须重建v3标签。
旧feature中的 `ego_status_feature` 被忽略，使用已存在的原始 `status_feature`。
未知旧配置或实际数据配置变化按既有逻辑重建相应数据。

## Checkpoint 与检查

`agent.checkpoint_path` 严格加载完整模型；`use_ema=true`时优先读取存在的 `ema_state_dict`。
`ckpt_path` 才是Lightning模型、优化器、scheduler、步数、EMA的完整恢复接口。
两种解码器不能互换完整checkpoint；anchor/标准差/normalizer必须与配置一致。
`agent.pretrained_path` 表示显式部分初始化，支持HDP解码器和DiffusionDrive编码器键名映射，
报告跳过/缺失参数，不覆盖当前anchor和normalizer。旧迁移模型需部分初始化后重新训练。
保持评估 `is_seg_decoder` 与训练一致：

```bash
CHECKPOINT=/absolute/path/planner.ckpt bash scripts/evaluation/run_drift.sh \
  agent.config.is_seg_decoder=true
python -m unittest discover -s tests -p 'test_drift_*.py' -v
```

对齐测试使用本仓库 `HDP-nuplan`，可通过 `HDP_SOURCE_ROOT` 指定另一份参考源码。
参考返回协议仅在测试内存中修正，未修改HDP原始文件。
CPU检查覆盖双解码器输出/相同probe梯度、独立验证的新rec梯度、传感器回传、PDM/refine、缓存、配置及EMA恢复。
单场景真实缓存检查仅验证读入、反传和优化更新；不代表长期训练、GPU/DDP或闭环安全验证。
