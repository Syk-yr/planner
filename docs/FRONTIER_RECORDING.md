# Frontier 单视觉评分器与按驾驶记录重建数据

2026-12-14　·　数据与训练完全解耦，所有数据处理均通过 `navsim/planning/script/run_dataset_caching.py`，所有训练均通过 `navsim/planning/script/run_training.py`。

**本轮完成代码和本机小规模验证。尚未运行全量重建、训练或新模型 navtest。** 旧版 94.00585 分只属于 [v13 历史报告](FRONTIER_NAVTEST_REPORT.md)。新评分头需要重新训练，不能直接使用 v13 集成权重。

## 1. 计算图与删减依据

一次前向先由 CRZR 编码四张相机图像，得到 64 个**场景 token**。CRZR 的先验评分和解码器生成 20 条候选。新头对每条候选的 8 个 `(x,y,yaw)` 采样点做线性投影，将自车状态加入查询向量，通过两层独立的场景交叉注意力预测五项分数。部署只输出这 20 条候选中的一条。

| 旧设计 | 当前处理 | 依据 |
|---|---|---|
| W10、W11B、C11、CRZR 投票 | 单个 `FrontierScorer`，没有专家权重、分支开关和权重迁移逻辑 | 新头只拟合闭环后果，旧模型的分支贡献不能由零权重外推 |
| 第二个 ViT、64 条辅助轨迹、Shepard、RBF、v6 投影和 FP16 往返 | 全部从第二阶段移除，复用 CRZR 场景特征 | 重训后无需在新系统中近似旧回放的舍入 |
| 1194 维拼接与组内统计 | 使用轨迹、自车和场景，不读其他候选、CRZR 的集合潜变量或基础分数 | 输入层、交叉注意力、归一化和输出层都逐候选计算 |
| 六路残差、额外标量头、失败加权、教师 BCE、重复样本、遗憾项 | 一个五输出线性头与条件 BCE，按场景均匀采样，每轮一次 | 所有输出都直接进入决策，目标的统计含义见下节 |
| dev54 和测试回放选权 | 先按驾驶记录分折，val 只选训练轮次，冻结后才读 calibration 得分 | 新系统没有集成权重或按 token 改排序的逻辑 |

**边界。** CRZR 生成器的 Pass-1 仍依赖原有六路预测和共享的视觉模型。更改它会改变候选，无法单独归因于重排。原始 W4S 权重和教师目标仍用于 CRZR 训练，本轮按要求暂不处理其训练数据覆盖。第二阶段和部署都无需额外 W4S 网络。训练脚本的 frontier 模式直接训练闭环评分器。

**池不变性。** 固定图像特征、自车状态和某一条轨迹时，删除、添加、复制或重排其他轨迹不改变该条轨迹的数学评分。测试检查了有限精度下的容差。候选集合变动当然可能改变赢家，完全并列时沿用 `argmax` 的首项规则。此结论不涉及 CRZR 重新生成候选时的行为。

## 2. 目标与数值口径

记观测及当前候选为 `x`，`N,D` 分别为 NC、DAC，令 `G=ND`，`Z` 依次为 TTC、EP、舒适性。每场景对 20 条候选取平均。单条候选的损失为

```text
BCE(n, N) + N · BCE(d, D) + G · [BCE(t, TTC) + BCE(e, EP) + BCE(c, C)]
```

代码直接对 logits 使用 `binary_cross_entropy_with_logits`。对非负样本权重 w，总体风险的最优预测为 `E[wY|x] / E[w|x]`。因此在分母为正且函数类可实现时，

```text
n = E[N|x]      d = E[ND|x] / E[N|x]
qZ = E[ND·Z|x] / E[ND|x]
n·d·(5t + 5e + 2c)/12 = E[PDMS | x]
```

NC 为 0.5 时保留其数值。若门控期望为零，后续量在该条件下不可辨识，总收益为零。分母只出现在证明里，训练无须计算比值。该等式不保证有限样本、有限容量或分布偏移下的估计无偏。用验证集实测 Top-1 PDMS 选择轮次，不将 BCE 等同于列表遗憾。官方六列真值保留在数据文件中，训练只读取列 `[0,1,3,4,5]`，输出顺序为 NC、DAC、TTC、EP、C。

原 v13 的非对称权重、锚定和辅助损失改变了上述最优解。原始训练池的 `teacher_trajectories` 声明为 FP32，旧打包脚本将 W4S 视觉特征转为 FP16。回放入口对两种张量做量化的事实不足以证明所有历史训练锚点都来自 v6。新训练完全移除了这一依赖。

## 3. 数据协议

按日志名剥离最后两个数值区间，保留日期、时间和车辆编号作为记录 ID。沿用官方 navtrain 范围内的原始训练与验证边界。按记录场景数从多到少分配给当前最小的组，同数时使用字典序。分组只依赖键和计数。下表是本机完整扫描结果。三折 `plan.json` 的 SHA-256 为 `dc2899cac2642685c41f77298ed962b99636b03db892feaa7d20b490c58a7c24`。

| 数据组 | 场景 | 日志 | 原始记录 | 生成候选所用的 CRZR |
|---|---:|---:|---:|---|
| fold_0 | 28,410 | 313 | 34 | 仅训练 fold_1 与 fold_2 |
| fold_1 | 28,407 | 337 | 34 | 仅训练 fold_0 与 fold_2 |
| fold_2 | 28,292 | 328 | 33 | 仅训练 fold_0 与 fold_1 |
| val | 9,084 | 104 | 30 | 三折合计 85,109 场景的 full |
| calibration | 9,095 | 110 | 31 | 同一 full |
| 合计 | 103,288 | 1,192 | 162 | 五组记录与 token 两两无交集 |

- 三套折内生成器默认采用**冻结视觉方案（`FREEZE_VISION=true`）**：从已有 `full` CRZR EMA 加载并冻结 `vision + view_embedding`，随机初始化 `decoder + selector`，直接读取已缓存的 `scene_tokens.npy` 与轻量目标，在留出其余两折上独立训练（关闭验证，固定取末轮 EMA）。这既保证 85,109 条训练候选完全折外，又避免 3 折与 `full` 之间的视觉特征漂移，且把训练时间从约 4.6 天压缩到约 30 分钟。如需连同视觉 LoRA 一起重训，可显式设 `FREEZE_VISION=false`。现有 full 的训练范围为 978 个日志，训练样本 85,109，末轮保存未按验证成绩选权。
- 训练机已登记完整的像素、自车、GT、教师标签、未来监督与仿真缓存。原验证池的 18,179 行 FP32 特征和对应的 `frontier_opt_v3/val_all_*.npy` 闭环真值一起复用，仅补算审计索引。该池按批量 8 提取，单帧复算存在约 1e-5 的坐标差异。新提取使用批量 1。
- 折外生产者就绪后，原位改写 `frontier_pool` 内旧训练候选与特征及 `frontier_repair_20261212/train_{pdms,pdm_subscores}.npy`。按行分别核验特征和真值。更改仿真缓存只重算相关标签。旧实验的训练数组届时不再对应旧权重。存储路径见 `frontier_pool/storage.json`，首次登记依据见同目录 `origins.json`。本次登记没有更改旧数组。
- val 取实测 Top-1 PDMS 最大的轮次，并列取较早轮次。选定并严格重载后写 `frozen.json`，再在 calibration 上生成 `calibration.json`。本版没有可拟合的校准参数，故保留该组做冻结审计。不允许反复按审计结果回选。配对差为场景加权均分差，按整条记录成对有放回抽样 10,000 次，区间用 2.5% 和 97.5% 分位数，另报新增零分、挽回零分、分项和 oracle 差距。
- 三折模型比 full 少见约三分之一的训练数据，冻结生成器的特征也可能跨折漂移。必须看 full 产生的 val 和 calibration 结果。已有历史 navtest 反馈无法通过本轮重划消除，独立泛化结论需另用未触碰的记录。

## 4. 在训练机运行（训练与数据处理分离）

流程严格分为三步，所有数据处理只走 `navsim/planning/script/run_dataset_caching.py`，所有训练只走 `navsim/planning/script/run_training.py`：

```bash
ssh syk@222.27.81.100
cd /home/syk/planner

# 1. 训练冻结视觉的 3 折轻量 CRZR Decoder（纯训练；batch=128，不跑 ViT，总计约 30 分钟；自动复用 full 与已完成折，清理残缺 fold_0）
bash scripts/training/run_dino_drift_training.sh crzr-folds

# 2. 构建/更新 Frontier 数据集（纯数据处理；复用已有 scene_tokens、val/calibration 池与仿真缓存，仅解码折外候选并原位覆盖失效 train）
bash scripts/data/prepare_dino_drift_frontier.sh

# 3. 渐进式恢复并对比评分器（纯训练；全部严格 5 通道、FP32、无泄漏记录隔离，自动导出 frontier.ckpt 与 calibration.json）
# R1（单 ViT，CRZR 折外残差 + 期望 PDMS 遗憾 + EMA，约 3 分钟）
FRONTIER_ARCH=crzr_res bash scripts/training/run_dino_drift_training.sh frontier

# R2（单 ViT，CRZR 共享视觉 + 预训练 W4S 4 层世界模型评分头，约 8 分钟）
FRONTIER_ARCH=wm_shared_vit bash scripts/training/run_dino_drift_training.sh frontier

# R3（干净双 ViT，仅当 R2 在 val 未达目标时：先零 ViT 打包已有 FP32 W4S 视觉特征，再训练，约 10 分钟）
FRONTIER_STEP=w4s-scene bash scripts/data/prepare_dino_drift_frontier.sh
FRONTIER_ARCH=wm_dual_vit bash scripts/training/run_dino_drift_training.sh frontier
```

使用现有 `/home/syk/planner/data`，无需重跑像素缓存、W4S 缓存、仿真缓存、训练集 `scene_tokens` 提取或全训练集 CRZR。三套冻结视觉折内 Decoder 默认各 20 轮、`batch_size=128`、`lr=4e-4`（不跑 ViT，直接读 `scene_tokens.npy`）；评分头默认 10 轮、`batch_size=128`，严格 FP32 (`precision=32-true`)。新权重及审计报告输出到 `data/dino_drift_frontier_ep10/{frontier.ckpt,frozen.json,calibration.json}`。可选检查：`FRONTIER_STEP=plan bash scripts/data/prepare_dino_drift_frontier.sh`；新机器若缺少 `train/scene_tokens.npy`，可先执行 `FRONTIER_STEP=vision bash scripts/data/prepare_dino_drift_frontier.sh`。完成构建时才原子更新 `frontier_pool/ready.txt`。

## 5. 本机验证与正式评测

本机 Quadro RTX 6000，四路 1148×672，batch=1，关闭梯度。使用相同的 32 个 navtrain 验证场景，预热 5 次，计时前后同步 CUDA，不含图像解码、主机传输和仿真。旧版用本机留存的原始权重，新版仅用真实 CRZR 加随机初始化的评分头做结构测试，不能据此比较选轨质量。

| 指标 | 历史 v13 复现版 | 新版结构 |
|---|---:|---:|
| 模型参数 | 80,329,174 | 32,350,167 |
| 权重文件大小（十进制 MB） | 321.78 | 129.57 |
| 单帧前向中位数 | 491.01 ms | 261.04 ms |
| 单帧前向 P95 | 525.80 ms | 282.61 ms |
| PyTorch 峰值分配 | 642.24 MiB | 458.41 MiB |

- 32 个场景的 20 条候选与旧版坐标逐元素相同。新评分头共 1,657,093 个参数。4 个 smoke 场景在线与缓存的 logits、效用、选轨索引和轨迹最大绝对差均为 0，每帧视觉前向一次。80 条候选逐条调用 `pdm_score` 与批量标签的 PDMS 最大绝对差为 0，六项分数最大绝对差约 2.92×10⁻⁸。
- 本机证据在 `exp/frontier_cleanup/` 下的 `old_bench.json`、`new_bench.json`、`recording/plan.json`、`recording/pointwise.json` 和 `native_suite.log`。旧版代码留存于 `baseline_65546fc/`，原始权重未改。
- 全仓测试收集时，旧 `navsim.agents.drift` 的四个测试依赖缺失的 `drift_matched_loss`、`drift_targets`。三个相关测试文件在本机运行，17 项测试及 2 个子测试均通过。

**仅在训练与冻结审计完成后**，将训练产物放到本机 `exp/dino_drift_frontier_ep10/`，沿用本机环境。先核对 SHA，再做一次正式报告。勿用 navtest 修改轮次、权重、排序精度或并列规则。

```bash
RUN="$PWD/exp/dino_drift_frontier_ep10"
python -c 'import json, pathlib, sys; p=pathlib.Path(sys.argv[1]); print(json.loads((p/"frozen.json").read_text())["sha256"], p/"frontier.ckpt", sep="  ")' "$RUN" | sha256sum -c - &&
CHECKPOINT="$RUN/frontier.ckpt" bash scripts/evaluation/run_drift.sh
```
