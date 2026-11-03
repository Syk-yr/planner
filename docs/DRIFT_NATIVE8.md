# Native 8-pose Drift migration (2026-10-31)

本次实现以本文和代码为准。`DRIFT_IO_LOSS.md` / `DRIFT.md` 中的 route 输入、40 点增量输出、GT bridge、关闭感知头等描述属于旧实现；保留这些历史文档，不覆盖用户已有修改。

## 输入与输出

- 特征和基础目标直接复用 DiffusionDrive 的 `TransfuserFeatureBuilder`、`TransfuserTargetBuilder`：三路前摄像头拼接、LiDAR BEV、8 维 ego status，以及原始轨迹、检测和 BEV 语义标签。模型不读取额外的 route polyline；原有 status 中的导航指令保留。HD map 仍用于离线标签、refine 和 PDM 评估。
- Backbone、BEV 融合、query decoder、检测头和语义头与 DD 对齐。Drift 保留自己的 DiT；通过 DD 的 `GridSampleCrossBEVAttention` 读取候选经过的 BEV 位置，并将 ego status 用作条件。Select 也读取最终候选的空间特征。
- 输出 `trajectory_candidates` / `prediction_all` 为 `[B,20,8,3]`，对应 0.5 至 4.0 秒的 `[x,y,heading]`；`mode_logits` 为 `[B,20]`，最终 `trajectory` 为最高分 mode 的 `[B,8,3]`。
- 保留旧 Drift anchor 的 20 个 mode 身份：先将完整 40 步增量积分，再取下标 4、9、…、39。不是截取前 8 步。旧增量噪声先验仍在完整 40 步上采样，随后转为原生位置；训练和推理均不混入 GT。
- heading 使用 DD 的 `pi*tanh(logit)` 输出形式，与 XY 一起使用 pose L1。漂移场只接收完整的 `8×2` XY，heading 不进入场的距离、核或力。
- seg 默认 `future_len=8, action_len=4, action_overlap=2`，形成三个重叠片段；非 seg 为 8 个时间 token。

## 损失：复用已有项，不增加独立目标

训练入口的默认总损失为：

```text
L = 1.0 * L_pose_L1
  + 0.05 * L_drift_XY
  + 6.0 * L_Select_focal
  + 0.1 * L_segment_consistency     # 仅 seg，沿用已有 overlap 约束
  + 10.0 * L_agent_class
  + 1.0 * L_agent_box
  + 14.0 * L_BEV_semantic
```

- `L_pose_L1` 对物理坐标下的 `[x,y,heading]` 求 L1 均值，复用 DD 的回归形式，保留 Drift 的回归权重和所有 mode 监督。固定 anchor 标签对应的 mode 绑定 human GT；其他 mode 按原生 XY ADE 匹配合法 GT/refine。沿用 `eps=0.1`，20 modes 时标签 mode 权重为 `.905`，其余 19 个 mode 共用 `.095`。对每个弱 mode，取到最近有效 GT/refine 的整轨迹 XY ADE（米），按 `max(1, ADE / 2)` 在每个场景内分配这笔权重；全部不超过 2 米时，每个弱 mode 仍为 `.005`。
- 不再训练 40 点插值 GT，也不再叠加旧 hybrid 积分损失。没有额外 heading、位置、曲率、速度或碰撞损失。保留旧 hybrid/表示转换函数仅供历史工具使用，当前模型不会调用 hybrid。
- `L_drift_XY` 保留现有概率加权漂移场、温度和数值归一化，仅将场的表示改为原生完整 XY。正样本池沿用 human GT `.6`、有效 refine 合计 `.4`；没有有效 refine 时全质量归 GT。
- Select 复用 DD 固定 anchor 与 GT 的平均 XY L2 标签规则、sigmoid focal（gamma=2、alpha=.25、mean）以及推理 argmax。权重保留 Drift 的 `trajectory_weight=12` 和 `trajectory_cls_weight=.5`，不是复制 DD 更大的默认权重。生成器和 anchor 仍属于 Drift，未引入 DD 的两级去噪回归。
- 检测 Hungarian 匹配、分类/box 损失和 BEV cross entropy 直接调用 DD 的 `transfuser_loss`。训练时把其 trajectory 项设为零，避免重复计入生成损失；验证时沿用 DD 对所选轨迹的 L1 与感知损失。

## 缓存与 checkpoint

新的训练文件名：

```text
transfuser_feature.gz
transfuser_target.gz
pdm_refined_target_v3_8x0.5_k8.gz    # multimodal 时需要
```

原始 DD 缓存的前两项可以直接共用。已有合规 `pdm_refined_target.gz` 可通过统一缓存入口重新打包为原生 8 点；仍检查 teacher 原生高频数据和安全协议，但不以高频插值 human GT 监督模型。

本地 `exp/trainig_cache` 的 94 个旧样本均保留了有限的原生 `[8,3]` GT，传感器 tensors 能供新模型推理；这 94 个样本均缺少 `transfuser_target.gz` 和完整感知标签，不能在默认开启感知监督时使用；关闭监督时可按下文重命名后读取旧缓存。开启监督时不能通过重命名或全零标签代替真实感知标签，应从原始场景重新生成 DD target。单有当前缓存无法还原完整地图语义标签。

从零训练使用预训练图像 backbone，`agent.checkpoint_path=null`、`agent.pretrained_path=null`、`ckpt_path=null`。结构和输出表示已变化，旧 40 点 Drift checkpoint 不可续训/评估；严格加载会报错。明确指定 `pretrained_path` 仍只代表部分参数初始化，不代表恢复训练。

## 原有入口保持不变

以下为 Linux 运行环境示例，需要已有 NAVSIM/nuPlan 依赖、地图和原始数据。先设置 `NAVSIM_DEVKIT_ROOT`、`NAVSIM_EXP_ROOT`、`OPENSCENE_DATA_ROOT`、`NUPLAN_MAPS_ROOT`；图像权重需要可下载，或通过现有 `bkb_path` 指定实际文件。

使用与 DD 相同的数据缓存入口生成共享特征、感知标签和多模态 refine：

```bash
python navsim/planning/script/run_dataset_caching.py \
  agent=drift_agent train_test_split=navtrain \
  experiment_name=caching_drift_native8 \
  cache_path="$NAVSIM_EXP_ROOT/training_native8" \
  force_cache_computation=false \
  agent.config.refined_supervision=multimodal \
  agent.config.image_pretrained=false
```

入口会复用或生成 metric cache，再生成并筛选 refine，将训练需要的全部标签写入 `cache_path`，不需要先生成独立的 `pdm_refined_target.gz`。默认 metric 路径为 `$NAVSIM_EXP_ROOT/metric_cache_navtrain`；如需指定已有 metric 目录，追加 `+metric_cache_path=/实际路径`。如有兼容的旧原始 refine 缓存，可设置 `REFINED_CACHE_PATH` 复用；不设置时缺失部分会自动生成。`image_pretrained=false` 仅影响缓存命令，训练仍可加载预训练 backbone。

```bash
python navsim/planning/script/run_training.py \
  agent=drift_agent train_test_split=navtrain split=trainval \
  experiment_name=training_drift_native8 \
  cache_path="$NAVSIM_EXP_ROOT/training_native8" \
  use_cache_without_dataset=true force_cache_computation=false \
  trainer.params.max_epochs=100 seed=3407 \
  agent.checkpoint_path=null agent.pretrained_path=null ckpt_path=null \
  agent.config.image_pretrained=true
```

上例默认 multimodal，因此必须先生成对应 refine 文件；仅 GT 对照需追加 `agent.config.refined_supervision=none`。非 seg 对照仅改 `agent.config.is_seg_decoder=false`，其余数据、权重、batch、更新步数保持一致。评分使用 `run_pdm_score.py`，将 `agent.checkpoint_path` 指向新训练的完整 checkpoint；默认依据 Select logits 选择，离线 PDM 重排可按下文单独启用。

## 验证范围

CPU 回归覆盖两种 decoder 的完整传感器前向/反向、全部参数有限梯度、Select 与 DD 标签/损失一致、真实 DD 编码器相同权重下的特征对照、缓存/EMA/checkpoint 和公共入口。额外使用两个真实缓存场景分别完成 seg/非 seg 推理 I/O 检查（随机模型，不能代表轨迹质量）。

本次不包含 GPU AMP/DDP、真实地图缓存生成、完整重训或闭环效果验证。Windows 测试环境仅允许导入 nuPlan 的 Unix 文件锁接口，真实地图锁若被调用会明确报错。训练后需要比较 selected/oracle/all/worst ADE、anchor-label 与 oracle 一致率、PDM 和漂移/回归梯度比例；较小的 drift 标量本身不证明分布改善。


## 复用不含感知标签的旧 Drift 缓存

设置 `agent.config.use_perception_supervision=false`，同时关闭检测头、BEV 语义头及其三个损失；保留传感器编码、空间 BEV 交互、Select 和轨迹损失。默认 `true` 保持原行为，使用真实感知标签与 10.0 / 1.0 / 14.0 权重。验证损失关闭时只计算所选轨迹 L1。

关闭监督时，先将兼容的旧缓存改为标准名称。只使用旧目标中的原始 8 点 `trajectory` 和 refine 的原生 8 点字段；40 点标签和 route 不参与模型。重命名不改变文件内容，也不添加感知标签，重命名后的旧缓存不能用于开启感知监督的训练。只有具备相应字段、采样、坐标与安全筛选协议的旧缓存才能使用。旧 checkpoint 仍不可续训。

以下 Linux 命令将三个文件改为标准名称；先备份缓存并停止训练或其他缓存写入程序。`mv -n` 不覆盖目标文件，完成后检查是否仍有旧文件；仅 GT 模式不执行第三条命令并使用 `agent.config.refined_supervision=none`。

```bash
CACHE_PATH="$NAVSIM_EXP_ROOT/trainig_cache"
find "$CACHE_PATH" -type f -name 'drift_feature_v2_25x20.gz' -exec sh -c 'for f; do mv -vn -- "$f" "${f%/*}/transfuser_feature.gz"; done' sh {} +
find "$CACHE_PATH" -type f -name 'drift_target_40x0.1.gz' -exec sh -c 'for f; do mv -vn -- "$f" "${f%/*}/transfuser_target.gz"; done' sh {} +
find "$CACHE_PATH" -type f -name 'pdm_refined_target_v3_8x0.5_k8_drift40x0.1.gz' -exec sh -c 'for f; do mv -vn -- "$f" "${f%/*}/pdm_refined_target_v3_8x0.5_k8.gz"; done' sh {} +
find "$CACHE_PATH" -type f \( -name 'drift_feature_v2_25x20.gz' -o -name 'drift_target_40x0.1.gz' -o -name 'pdm_refined_target_v3_8x0.5_k8_drift40x0.1.gz' \) -print
```

如最后一条仍输出路径，应检查是否有同名目标文件或文件权限问题。

```bash
python navsim/planning/script/run_training.py \
  agent=drift_agent train_test_split=navtrain split=trainval \
  experiment_name=training_drift_native8_legacy_cache \
  cache_path="$NAVSIM_EXP_ROOT/trainig_cache" \
  use_cache_without_dataset=true force_cache_computation=false \
  trainer.params.max_epochs=100 seed=3407 \
  agent.checkpoint_path=null agent.pretrained_path=null ckpt_path=null \
  agent.config.image_pretrained=true agent.config.use_perception_supervision=false
```

默认 multimodal 要求匹配的旧 refine 缓存；仅使用 GT 时追加 `agent.config.refined_supervision=none`。缓存数量按训练/验证日志过滤，以实际日志为准。开关会改变 checkpoint 结构，训练和评估加载必须使用相同设置。不要将两种设置的 checkpoint 直接用于严格续训。


## 离线 PDM 候选选择

默认 `agent.pdm_selection=false`，使用训练得到的 Select logits 选择轨迹。使用 `run_pdm_score.py` 时可追加 `agent.pdm_selection=true`，对每条候选使用相同 metric cache 和 PDM 参考轨迹逐一打分，选择最高分，分数相同选第一个。CSV 包含 `pdm_selection=True` 标记。启用开关不改变模型参数、checkpoint 或训练目标。

```bash
python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py" \
  train_test_split=navtest agent=drift_agent worker=ray_distributed \
  agent.checkpoint_path="$CKPT" agent.pdm_selection=true \
  experiment_name=drift_agent_eval_pdm_oracle
```

此选项读取 metric cache 中的环境与未来信息，是离线重排上界诊断，不代表仅凭传感器即可部署的选择器，也不代表持续重规划闭环表现。每场景需对全部候选逐一模拟评分，运行时间会增加。sensor-only submission 不支持该开关并会明确报错；直接调用 `compute_trajectory` 也不会静默退回 Select。比较不同选择器时，保持相同 checkpoint、数据、候选生成和 PDM 配置。
