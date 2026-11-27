# 四摄 DINOv2 Drift Planner 完整迁移方案

## 0. 方案定位与核心边界约束

本方案面向在现有仓库（`E:\code\planner`，基线提交 `5a4ed96`）中**新增**一个完全独立的四摄纯视觉规划器 `dino_drift`，其核心架构为：**四路环视核心相机（三前视 `L0/F0/R0` + 一后视 `B0`）经预训练 DINOv2（含 LoRA 微调与视角专属寄存器 token）预编码，接分段式 Drift 多模态轨迹生成解码器，并结合预训练多模态模型（`World4Scorer` 或 `DrivoR`）构建漂移场与轨迹质量评估器（无需在新规划器内构建 World Model）**。

参考代码基线：
- 当前仓库 `planner`（`5a4ed96`）：三前视拼接图 + LiDAR 柱状图 + ResNet34 TransFuser 骨干 + 分段 Drift 解码器 + 离线 PDM Refine 漂移场。
- `DrivoR`（`E:\code\DrivoR`，`fc6e5aa`）：四摄 DINOv2 ViT-S/14 reg4 + Q/V LoRA + 每相机 16 个可学习 scene tokens + 64 轨迹迭代解码 + 6 项 PDM 子指标直接评估器。
- `World4Scorer`（`E:\code\World4Scorer`，`7814310`）：沿用 `DrivoR` 全部四摄视觉骨干与 64 候选生成接口，升级共享预测器（训练期引入执行轨迹 +2s 前视 DINO 特征预测与外部高危候选库评分），NAVSIM-v1 达 `94.0 PDMS`（`w4s_navsim_ep23.ckpt`）。

### 三条硬性工程红线

1. **新旧 Agent 完全隔离、零相互依赖**：
   - 保留现有 `navsim/agents/drift/`、`navsim/agents/diffusiondrive/`、`navsim/agents/transfuser/` 原封不动。
   - 新增代码全部内聚在 `navsim/agents/dino_drift/` 下，仅依赖公共基类 `AbstractAgent`、`AbstractFeatureBuilder`、`AbstractTargetBuilder` 与 `navsim.common.*`，**严禁 `import` 任何 `navsim.agents.drift` 或 `diffusiondrive` 内部模块**（Drift 分段解码器、漂移场损失、学习率调度器、EMA 回调以及 `anchor_traj_20.pt` 锚点资产均在 `dino_drift` 内独立维护）。
2. **NAVSIM 三大公共入口代码零改动**：
   - `navsim/planning/script/run_dataset_caching.py`、`run_training.py`、`run_pdm_score.py`（含 `run_create_submission_pickle.py`、`dataset.py`、`agent_lightning_module.py`）**一行不改**。
   - `navsim/agents/dino_drift/` 之外唯一新增的文件是 Hydra 代理配置 `navsim/planning/script/config/common/agent/dino_drift_agent.yaml`。
3. **不引入在线模拟器或重型 World Model 到新规划器**：
   - 新规划器仅在视觉 token 空间完成轨迹生成与选轨评分，不构建未来视觉特征预测头，也不在训练时依赖 `MetricCache` 在线调用 `PDMSimulator`（避免 `DrivoR`/`World4Scorer` 训练期高昂的 CPU Ray 仿真瓶颈）。

---

## 1. 参考代码核查结论：DINOv2 + LoRA 与评估器机制

### 1.1 `DrivoR` 与 `World4Scorer` 的 DINOv2 + LoRA 微调机制（代码级核实）

经核对 `DrivoR` 与 `World4Scorer` 的 `layers/image_encoder/dinov2_lora.py` 及 `drivoR.yaml`，**两者使用了完全一致的四摄 DINOv2 + LoRA 视觉编码器（Driving on Registers）**：

| 模块维度 | 代码核实结果（`DrivoR` & `World4Scorer` 完全相同） | 迁移设计决策 |
|---|---|---|
| **基础视觉骨干** | `timm/vit_small_patch14_reg4_dinov2.lvd142m`（`embed_dim=384`，`12` 层 Block，`6` 头，`patch_size=14`，含 `1` 个 CLS + `4` 个 DINOv2 原生 register tokens） | 独立迁入 `dino_drift/image_encoder/dinov2_lora.py`，避免跨仓同名 `navsim` 包冲突 |
| **输入视角与分辨率** | 严格按 **`[cam_f0, cam_b0, cam_l0, cam_r0]`**（前、后、左前、右前）顺序输入 `W=1148, H=672`（即 `82×48 = 3936` 个 patch tokens/相机），关闭 LiDAR（`lidar_pc=[]`） | 严格保持 `[F0, B0, L0, R0]` 顺序，确保可无缝加载 W4S/DrivoR 预训练视角嵌入 |
| **视角专属寄存器（Scene Tokens）** | 外置可学习参数 `scene_embeds` 形状 `[1, 4, 16, 384]`（初始化 `randn * 1e-6`），在 `_pos_embed` 末尾拼接在每个相机 token 序列**最前端**（总长 `16 + 1 + 4 + 3936 = 3957`）；ViT 输出后**仅截取前 16 个 token**，过 `neck = Linear(384, 256)` 拼成 **`[B, 64, 256]`** | 完整保留该瓶颈压缩机制：将 `4×3936` 个像素块自适应汇聚为 `64` 个场景 token，替代昂贵的密集 BEV 网格 |
| **LoRA 微调方式** | **确实使用了 LoRA 微调（`use_lora=True, finetune=False, lora_rank=32`）**：首先冻结 ViT 全部原始参数（约 `21.7M`，含 `patch_embed`、`pos_embed`、原生 `reg_token`、`K` 投影、注意力 `proj`、MLP、`norm`）；随后在全部 12 个 Block 的 `attn.qkv` 上仅对 **Q**（前 384 维）和 **V**（后 384 维）并联无偏置低秩旁路 `Linear(384→32) + Linear(32→384)`（`A` 用 Kaiming 初始化，`B` 全零初始化，无额外缩放因子与 LayerNorm） | 原样迁移 `rank=32` Q/V LoRA；视觉侧可训练参数仅 **~0.71M**（LoRA `589,824` + `scene_embeds` `24,576` + `neck` `98,560`），学生视觉参数默认使用规划头学习率的 `0.5` 倍 |
| **训练期图像增强** | 编码器内集成 `GridMask(use_h=True, use_w=True, rotate=1, offset=False, ratio=0.5, mode=1, prob=0.7)`，仅在 `self.training=True` 时对四路图像生效 | 离线缓存保留未遮挡的 RGB 像素，由 `image_encoder/dinov2_lora.py` 在学生训练前向中施加 GridMask。教师始终读取原图。 |
| **学生视觉权重初始化** | 支持三种配置：① 仅加载官方 `vit_small_patch14_reg4_dinov2.lvd142m`（零初始化 LoRA）；② 从 `DrivoR` 预训练权重初始化视觉支路；③ **推荐默认**：从 `World4Scorer`（`w4s_navsim_ep23.ckpt`）加载基础 ViT + 已训 Q/V LoRA + `scene_embeds` + `neck` | 通过 `visual_init_mode: "dinov2" \| "drivor" \| "world4scorer"` 控制，校验加载键与相机顺序（若用②/③需记录与本地 `val_logs` 的重叠情况） |

### 1.2 新规划器评估器（Selector）双路线设计（无需构建 World Model）

`World4Scorer` 的核心改进是用 `SharedFuturePredictor` 预测候选轨迹对应的潜状态，并在训练期对真实执行轨迹施加 +2s 前视 DINO 特征预测损失。对于新的 `dino_drift` 规划器，**不需要构建该世界模型支路**，评估器可支持以下两种解耦结构（通过 `config.selector_type` 切换）：

| 对比维度 | 路线 A（主推默认）：`drivor_quality`（参考 DrivoR 的六项质量评估器） | 路线 B（基线对照）：`anchor_cls`（沿用 DiffusionDrive / 原 Drift 评估器） |
|---|---|---|
| **结构设计** | 学生将 `candidates.detach()` 的八步姿态编码为查询，默认用两层 Transformer 对候选做自注意力，并读取经 LayerNorm 的四摄场景 token。加入自车状态投影后，六个独立 MLP 分别输出一项评分。层数由 `selector_num_layers` 指定。 | 锚点分类对照使用模式特征和轨迹上下文，输入上下文的候选坐标执行 `detach()`。 |
| **选轨准则** | 按 NAVSIM-v1 官方对数效用聚合（FP32 稳定实现）：$U = \log\sigma(\ell_{\text{NC}}) + \log\sigma(\ell_{\text{DAC}}) + \log\big(5\sigma(\ell_{\text{TTC}}) + 5\sigma(\ell_{\text{EP}}) + 2\sigma(\ell_{\text{Comfort}})\big)$，取 $\arg\max_k U_k$（DDC 参与训练但 v1 排序权重为 0） | 直接取 $\arg\max_m \text{logits}_m$ |
| **训练监督** | 在配对候选集上对教师 6 项软概率做 `BCEWithLogitsLoss`（`candidates.detach()` 阻断向生成器的梯度，评分梯度直接优化评估器与四摄视觉骨干） | 以距人类 GT 8 点平均 XY 距离最近的无噪声固定 anchor 索引 `gt_anchor_indices` 为单热标签做 Sigmoid Focal Loss（权重 `12.0 × 0.5 = 6.0`） |
| **核心优劣** | **优势显著**：① 评价标准直接对齐闭环安全/合规/进度而非单纯模仿人类单模态 GT；② **无固定 mode 序号绑定**，同一套参数既可对教师 64 条轨迹做密集蒸馏，也可在推理时为学生 20 条轨迹打分；③ 为四摄视觉骨干提供关键的碰撞与可行驶区域边界负样本梯度 | **实现极简、无需教师评分也可训练**，但存在固有天花板：① 只能选“最像固定先验近邻”的模式，交互场景易漏掉安全让行/变道候选；② 缺少碰撞/越界显式监督，单靠模仿损失对纯视觉骨干约束较弱 |

---

## 2. 辅助损失的去留与迁移决策（重点问题一）

### 2.1 原 `DiffusionDrive` / `Drift` 与两个参考库的辅助损失全量盘点

1. **原 `Drift`（继承自 `DiffusionDrive`）为何必须加 BEV 与 3D/2D Agent 框损失？**
   - 原模型（`drift_model.py`、`drift_loss.py`）包含三项感知辅助损失：`bev_semantic_loss`（7 类 BEV 分割交叉熵，权重 `0.7`）、`agent_class_loss`（30 个查询框匈牙利匹配 BCE，权重 `0.5`）、`agent_box_loss`（5 维有向框 L1，权重 `0.05`）。
   - **根本原因**：原骨干用 ResNet34 融合前视与 LiDAR 柱状图生成显式米制网格 `bev_feature [B, 256, 64, 64]`（覆盖 `[-32m, 32m]^2`）和 `30` 个 `agents_query`，且 `drift_head.py` 在生成前后调用了两次 `GridSampleCrossBEVAttention(xy, bev_feature)` 按物理米制坐标双线性插值采样 BEV。若无密集 BEV 分割与框回归监督，该 `64×64` 特征图无法建立准确的米制空间对齐。
   - **为何四摄 DINOv2 新模型必须移除它们**：新模型无 LiDAR 点云、无显式 2D 米制 BEV 特征图（仅 `64` 个压缩寄存器 token），若强行引入 BEV 视角变换（LSS/BEVFormer）与地图光栅化标签，既违背 `DrivoR` 轻量寄存器范式，又大幅拖慢缓存与推理。

2. **`DrivoR` 与 `World4Scorer` 实际生效了哪些辅助损失？（澄清源码中的关闭分支）**
   - 经逐行核查 `DrivoR/navsim/agents/drivoR/drivoR.yaml`、`scorer.py`、`drivor_features.py` 与 `drivor_loss.py`：
     - 尽管 `DrivoRLoss` 构造函数保留了 `bev_semantic_weight`、`agent_class_weight`、`agent_box_weight`、`pred_ce_weight`、`pred_l1_weight`、`pred_area_weight` 等形参，但在发布配置中 **`bev_map: false, bev_agent: false, agent_pred: false, area_pred: false` 全部关闭**（事实上 `scorer.py:L98-105` 中开启 `bev_map` 或 `bev_agent` 会直接抛出 `NotImplementedError`，`DrivoRTargetBuilder:L219-220` 已注释掉 BEV 和框标签提取，`drivor_loss.py:L156-158` 中 `pred_ce/l1/area_loss` 硬编码为 `0`），多样性损失 `inter_weight=0.0` 与中间层权重 `prev_weight=0.0` 同样关闭。
     - **`DrivoR` 真正参与反向传播的损失只有两项**：
       1. **轨迹最小 L1 损失（含延长轨迹 `trajectory_long`）**：64 条候选中距 4s GT 最小 L1 + 距 5s 三次样条压缩重采样 8 点轨迹 `trajectory_long` 最小 L1（`long_trajectory_additional_poses=2`，用于鼓励更高进度候选）。
       2. **64 条候选的 6 项 PDM 子指标 BCE 损失（`final_score_loss`，权重 `1.0`）**：对 `proposals.detach()` 预测 `NC, DAC, DDC, TTC, EP, Comfort`。**关键机制在于**：由于轨迹坐标已 `detach`，该损失的梯度穿过交叉注意力**直接回传至四摄 DINOv2 LoRA、`scene_embeds` 和 `neck`**——在 `DrivoR` 中，**多轨迹安全/合规/进度评分损失本身就充当了替代 BEV 分割与 3D 检测的核心空间表征辅助损失**！
   - 核查 `World4Scorer`（`World4Scorer/navsim/agents/drivoR/drivor_model.py:L247-346`、`run_world4scorer.sh`）：
     - 在 `DrivoR` 上述两项损失外，新增了两项专门服务评分预测器的训练损失：
       1. `realized_future_loss`（权重 `1.0`）：用 GT 轨迹预测 +2s 前视相机冻结 DINOv2 特征的余弦距离。注意源码 `drivor_model.py:L264` 显式执行了 **`sf.detach()`**——该损失**完全不更新视觉骨干**，仅更新 `SharedFuturePredictor`。由于新规划器不构建 World Model，**此项无需迁移**。
       2. `clover_aux_loss`（权重 `0.5`）：每场景额外采样 16 条外部候选库轨迹（50% 为碰撞/越界负例）做 6 项子指标监督，使视觉 token 与评分头充分见识高危负样本边界。

### 2.2 新 `dino_drift` 规划器的损失替换与组合方案

综合以上代码事实，新规划器的辅助损失替换策略明确如下：

1. **彻底移除**：旧 `bev_semantic_loss`、`agent_class_loss`、`agent_box_loss` 及其对应的 `bev_semantic_map`、`agent_states`、`agent_labels` 数据提取。
2. **完整保留 Drift 生成器三项核心损失**（FP32 计算）：
   - **匹配姿态重建损失 $\mathcal{L}_{\text{rec}}$**（`rec_weight = 1.0`）：由 `gt_anchor_indices(fixed_anchor_xy, gt)` 确定距 GT 最近的无噪声固定 anchor 获得 `0.905` 权重并强制匹配人类 GT，其余 19 个弱模式共享 `0.095` 预算并在有效正样本池 `{GT} ∪ 教师正例` 中匹配最近邻，计算 `(x, y, heading)` L1。
   - **多温度漂移场损失 $\mathcal{L}_{\text{drift}}$**（`drift_weight = 0.05`）：在 16 维展平 XY 空间按温度 `(0.02, 0.05, 0.2)` 计算正样本吸引与 20 条生成轨迹间排斥的停止梯度目标 MSE。
   - **分段重叠一致性损失 $\mathcal{L}_{\text{consistency}}$**（`consistency_weight = 0.1`）：约束 `SegModeDecoder` 相邻段重叠步的 `(x, y, heading)` 一致性。
3. **迁入“多候选 6 项质量蒸馏损失 $\mathcal{L}_{\text{quality}}$”替代旧 BEV/Box 感知辅助损失**：
   - 使用 `TrajectoryQualitySelector` 对缓存中的 **64 条教师多模态轨迹**（天然同时包含高分合规轨迹与低分碰撞/越界轨迹，兼具 `DrivoR` 在线评分与 `World4Scorer` 负例库监督双重作用）预测 6 项子指标，与教师软概率 `sigmoid(teacher_logits.detach())` 计算 `BCEWithLogitsLoss`（默认权重 `quality_weight = 1.0`；可选叠加学生 20 条轨迹的在线/二阶段教师评分损失，与教师 64 条损失按组等权 `0.5 + 0.5` 平均）。
   - **即使在 `selector_type="anchor_cls"` 对照实验中**，仍可通过 `use_aux_quality_loss=True` 在训练期挂载该质量头作为纯辅助损失，防止纯模仿梯度下四摄视觉特征退化。
4. **不将 `trajectory_long` 直接混入 $\mathcal{L}_{\text{rec}}$ 的原因**：
   - Drift 生成器依赖物理 0.5–4.0s 等间隔锚点增量积分，若像 `DrivoR` 那样把 5.0s 压缩轨迹直接作为重建目标，会扭曲 4.0s 物理速度与舒适度标定；而预训练 `World4Scorer`/`DrivoR` 本身已用 `trajectory_long` 训出高进度候选，通过漂移场正样本池即可自然吸收高进度模式而不污染人类 GT 锚点物理尺度。

**总训练损失公式（主推 `drivor_quality` 模式）**：

$$\mathcal{L}_{\text{total}} = \lambda_{\text{rec}}\mathcal{L}_{\text{rec}} + \lambda_{\text{drift}}\mathcal{L}_{\text{drift}} + \lambda_{\text{cons}}\mathcal{L}_{\text{consistency}} + \lambda_{\text{qual}}\mathcal{L}_{\text{quality}}$$

默认系数：$\lambda_{\text{rec}}=1.0,\ \lambda_{\text{drift}}=0.05,\ \lambda_{\text{cons}}=0.1,\ \lambda_{\text{qual}}=1.0$。每组损失先对六个子指标 BCE 求和，再对场景和候选取均值。两组同时存在时，教师原生组和学生候选组各占一半。

---

## 3. 数据处理管线迁移（重点问题二：入口零改动）

### 3.1 四摄特征与标签构建器设计（对齐 `DrivoRFeatureBuilder` 并修复工程隐患）

`DrivoR` 与 `World4Scorer` 的 `drivor_features.py` 逐字节完全一致。在 `navsim/agents/dino_drift/dino_drift_features.py` 中迁移时，针对本仓 `Dataset` / `CacheOnlyDataset` / `AgentLightningModule` 契约做如下精确适配：

1. **传感器按需加载（`DinoDriftAgent.get_sensor_config`）**：
   ```python
   SensorConfig(
       cam_f0=[3], cam_l0=[3], cam_l1=False, cam_l2=False,
       cam_r0=[3], cam_r1=False, cam_r2=False, cam_b0=[3],
       lidar_pc=False,
   )
   ```
   标准 4 历史帧（索引 `0,1,2,3`）下仅读取当前帧（`t=0.0s`，索引 `3`）的 `F0, B0, L0, R0` 四路 RGB，完全跳过侧视/后侧视相机与 LiDAR 点云读取。

2. **特征构建器 `DinoDriftFeatureBuilder`（唯一缓存名 `dino_drift_feature_v1`）**：
   - **严格视角顺序与缺图报错**：显式按 `("cam_f0", "cam_b0", "cam_l0", "cam_r0")` 取 `agent_input.cameras[-1]`。**修复上游 `DrivoRFeatureBuilder:L85` 的静默跳过漏洞**（上游遍历 8 相机执行 `if cam.image is None: continue`，一旦四摄之一缺图会导致张量变 `[3,3,H,W]` 使 DataLoader `collate_fn` 崩溃或视角错位）：任一目标相机缺失立即抛出带相机名的异常。
   - **PIL 缩放对齐与 `uint8` 压缩缓存优化**：
     - 对每路图像使用与上游完全一致的 ` PIL.Image.fromarray(cam.image).resize((1148, 672))`（PIL 默认双三次插值），转换为 `[3, 672, 1148]`。
     - **关键磁盘优化**：上游 `DrivoR` 不落盘缓存（`cache_path=null`），直接返回 `float32` 占 `35.31 MiB/场景`（10.3 万场景约 `3.6 TB`）。本方案在 Builder 中保存 **`uint8` 像素张量 `image: [4, 3, 672, 1148]`**（未压缩 `8.83 MiB/场景`，经 `dataset.py` 的 `gzip(compresslevel=1)` 压缩后仅 **~3.5 MiB/场景**，全量 `navtrain` 约 `350 GB`，磁盘读取与 `pin_memory` 传输提速 4 倍）。
     - 在模型 GPU 前向入口统一执行：`x = (image.float() / 255.0 - mean) / std`（ImageNet `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`），与上游数值逐位对齐。
   - **自车状态对齐（`ego_status: [4, 11]` `float32`）**：
     - 遍历 `agent_input.ego_statuses`（4 帧历史），按上游顺序拼接 `[ego_pose(3), ego_velocity(2), ego_acceleration(2), driving_command(4)]` 得到 `[4, 11]`。
     - 默认取最新帧 `ego_status[:, -1]`（`[B, 11]`）同时喂给生成器状态投影与 `TrajectoryQualitySelector`；亦可通过开关切换 `full_history_status`（`[B, 44]`）。
   - **可选几何标定（默认开启，仅 `400 Bytes/场景`）**：
     - 同步保存按 `1148/W_orig, 672/H_orig` 缩放后的内参 `cam_K: [4, 3, 3]` 与外参逆矩阵 `lidar2cam: [4, 4, 4]`（`float32`），无需加载 LiDAR 点云即可供后续 3D 轨迹投影注意力消融复用同一份缓存。
   - **类型安全红线**：`features` 字典内**所有键值必须为固定形状的 `torch.Tensor`**（绝不可放入字符串 `"token"`，因为 `agent_lightning_module.py:L36` 使用 `next(iter(features.values())).shape[0]` 计算 `batch_size`）。

3. **标签构建器解耦拆分（支持单遍提取或 CPU/GPU 分步提取）**：
   - **`DinoDriftTargetBuilder`（缓存名 `dino_drift_target_v1`）**：从 `scene.get_future_trajectory(num_trajectory_frames=8)` 提取人类 GT `trajectory: [8, 3]`（`float32`）。
   - **`DinoDriftTeacherTargetBuilder`（缓存名 `dino_drift_teacher_w4s_v1` 或 `dino_drift_teacher_drivor_v1`）**：在离线构建漂移场模式下启用，从 `scene.get_agent_input()` 提取同一场景的四摄与 `ego_status`，交由进程内懒加载、冻结权重的 `TeacherAdapter` 前向推理，调用 [targets.py](../navsim/agents/dino_drift/targets.py) 的 `pack_world4scorer_targets`（去掉单样本 batch 维）返回：
     - `teacher_trajectories: [64, 8, 3]`（`float32`）
     - `teacher_subscore_logits: [64, 6]`（`float32`，固定列序 `NC, DAC, DDC, TTC, EP, Comfort`）
     - `teacher_selection_scores: [64]`（`float32`，NAVSIM-v1 对数效用）

### 3.2 三大公共入口零改动适配契约核对表

| 公共入口脚本（零修改） | 入口内部调用行为（已核查源码行号） | `DinoDriftAgent` 适配实现细节 |
|---|---|---|
| `run_dataset_caching.py` | 第 85 行仅当 `agent._target_ == "...DriftAgent"` 时跳转 `run_drift_caching.py`；其余 agent 均在 worker 内 `instantiate(cfg.agent)` 并调用 `Dataset(scene_loader, get_feature_builders(), get_target_builders(), cache_path)` | 1. 提供 `builders_only: bool = False` 配置项：为 `True` 时 `__init__` 不实例化学生 DINOv2 网络，节省缓存 worker 内存。<br>2. **关键避坑**：默认 `worker=ray_distributed_no_torch` 在 `worker_ray_no_torch.py:L49,158` 设 `num_gpus=0`，Ray 会强制注入 `CUDA_VISIBLE_DEVICES=""` 屏蔽 GPU！因此含 GPU 教师推理的缓存必须指定 `worker=sequential` 或 `worker=single_machine_thread_pool`（或先用 `ray_distributed_no_torch` 纯 CPU 高速缓存图像，再用 GPU worker 单独补齐教师 `.gz` 文件） |
| `run_training.py` + `AgentLightningModule` | 训练和验证都通过 `forward(features, targets)` 取得标量损失、`selected_l1`、`selected_ade` 与 `oracle_ade`。 | AdamW 分组控制视觉学习率和权重衰减，学习率随优化步预热和余弦退火。EMA 也以优化步计数，验证时临时切换至 EMA，之后恢复实时参数。 |
| `run_pdm_score.py` 与 `run_create_submission_pickle.py` | 每个 worker 通过 `initialize()` 加载学生权重，输出轨迹携带配置的 `trajectory_sampling`。 | 默认学生自选可用于提交。教师代选通过离线 `requires_scene` 接口评测，教师只使用传感器输入。PDM oracle 通过 `requires_metric_cache` 接口评测全部候选。这两种诊断模式均由原提交入口拦截。 |

---

## 4. 基于预训练多模态模型构建漂移场（重点问题三：在线 vs 离线与核心算法）

### 4.1 基本原理区分：正样本池提取 vs 漂移场实时计算

在原 Drift 规划器（`drift_loss.py` 中的 `official_drift_target`）中，漂移向量场 $V(\bar{y})$ 对学生当前预测的 $M=20$ 条轨迹（展平 XY 为 $\bar{y} \in \mathbb{R}^{B \times 20 \times 16}$）在多温度 $R \in \{0.02, 0.05, 0.2\}$ 下执行条件均值漂移：

$$F_R(\bar{y})_{b,i} = \underbrace{\sum_{p=1}^{C_p} \alpha^+_{b,i,p}(R)\,\tilde{y}^+_{b,p}}_{\text{对多模态正样本池 } y^+ \text{ 的吸引项}} - \underbrace{\sum_{j \neq i} \alpha^-_{b,i,j}(R)\,\tilde{y}_{b,j}}_{\text{学生 20 条候选之间的排斥项}}$$

- **重要前提**：由于排斥项以及吸引核距离 $\tilde{D}_{b,i,C_g+p}$ 均依赖学生**当前训练步实时生成的轨迹 $\bar{y}$**，**漂移场 $V(\bar{y})$ 本身永远必须在训练的每一个 step 在线动态重算**，不可静态缓存。
- **可由预训练 `World4Scorer` / `DrivoR` 替代的部分**：正是原先依赖 `MetricCache` + `PDMTrajectoryRefiner` 预先仿真筛选的多模态正样本池 $P_b = \{g_b\} \cup \{r_{b,1..K_{\text{pos}}}\}$ 及其吸引权重 $w^+_b$！预训练完成的 `World4Scorer` 或 `DrivoR` 直接从同一场景的四摄图像与自车状态输出 **64 条覆盖多车道/加减速模态的 8 步轨迹 `proposals [64, 8, 3]` 及其 6 项闭环质量预测 `pred_logit [64, 6]`**，天然具备替代 `PDM Refine` 的多模态分布建模与质量鉴别能力。

### 4.2 教师选型对比：`World4Scorer` vs `DrivoR`

- **接口完全统一**：由于 `World4Scorer` 直接构建在 `DrivoR` 的 `DrivoRModel` 之上，两者输入（`image [B,4,3,672,1148]`、`ego_status [B,4,11]`）与输出键名（`proposals [B,64,8,3]`、`pred_logit` 六项字典）100% 一致，`dino_drift/teacher_adapter.py` 可通过 `teacher_type: "world4scorer" | "drivor"` 同时兼容两者。
- **默认推荐 `World4Scorer`（`w4s_navsim_ep23.ckpt`）**：
  - `DrivoR` 的评分器仅在自身生成的候选上做单步判别训练；
  - `World4Scorer` 在训练期通过 +2s 未来特征锚定共享预测器，并额外引入 50% 碰撞/越界的外部候选库负例（`clover_aux_loss`），其安全子项（`NC, DAC, TTC`）对边界伪正例的抑制能力更强（NAVSIM-v1 `94.0` vs `93.7` PDMS，NAVSIM-v2 `91.4` vs `90.7` EPDMS），更适合作为漂移场安全正样本门控器。
  - *注*：使用 `World4Scorer` 权重时，其评分前向必须完整经过 `pos_embed → SharedFuturePredictor → + ego_token → Scorer` 链路。

### 4.3 训练中在线构建 vs 数据提取阶段离线构建保存：全方位对比与双模架构

| 评估维度 | 方案一：数据提取阶段离线运行教师并保存，训练时直接读取构场（**主推默认**） | 方案二：训练过程中每步在线前向教师模型构建漂移场（**可选支持**） |
|---|---|---|
| **教师推理次数** | 每个训练/验证场景**仅前向 1 次**（跨 20+ epochs 及所有超参消融实验完全复用） | 每个场景在每个 epoch 都重复跑一次完全相同的四摄 ViT + 4 层解码 + 4 层评分（20 epochs 重复计算 20 次） |
| **单卡显存占用** | **低**：训练 GPU 仅加载轻量学生模型，可开更大 `batch_size` | **高**：额外常驻 `35.5M` 教师参数及教师四路 `3957` token 注意力中间激活 |
| **训练吞吐** | 每步读取 `[B,64,8,3]` 候选，在学生设备上筛选和构场 | 每步额外编码一组全分辨率四摄图像。同一步内为原生候选和学生候选评分可共享这次教师编码。具体耗时和显存以目标 GPU 实测为准。 |
| **图像增强解耦** | **天然干净**：离线在无遮挡原图上提取最准的教师候选；训练时学生独立对输入图像施加 `GridMask(prob=0.7)` | 需在 `forward` 内将未增强原图与增强后图像分流分别喂给教师与学生 |
| **额外缓存体积** | **极小（可忽略）**：每场景 `[64,8,3] + [64,6] + [64]` float32 仅 **7.75 KB**，`navtrain` 10.3 万场景合计仅 **~800 MB**（不到四摄图像缓存体积的 **0.25%**！） | 0 MB |
| **正例筛选调参成本** | **零重缓存成本**：缓存保留**全部 64 条原始轨迹与 6 项 logits**，门控阈值、多样性半径、质量加权公式均在训练读取后实时计算，随时修改配置即可重训 | 同左 |
| **DDP / Checkpoint 纯净度** | 学生模型不含任何外部冻结子模块，无 DDP unused-params 或 `.ckpt` 体积膨胀问题 | 必须将教师封装在非 `nn.Module` 容器（如普通 Python 对象属性）中并使用 `@torch.no_grad()`（避开 `inference_mode` 张量与 autograd 混用报错），防止混入 `state_dict` |
| **独特适用场景** | **标准主力训练与全量消融实验** | ① 不落盘直接读原始 sensor blobs 训练（`cache_path=null`）；<br>② **On-policy 学生轨迹实时评分**：利用冻结教师的评分支路在线给学生当步生成的 20 条 `poses.detach()` 实时打 6 项软标签，消除 selector 训练/测试候选分布偏移 |

**工程架构决定**：
- **默认主路径（`supervision_mode = "offline_teacher"`）**。在 `run_dataset_caching.py` 中，`DinoDriftTeacherTargetBuilder` 为每个场景生成 `dino_drift_teacher_w4s_v1.gz`。训练时 `DinoDriftModel` 读取 `teacher_trajectories [B,64,8,3]` 与 `teacher_subscore_logits [B,64,6]`，通过 `teacher_positive_bank` 筛选正例，再用当步学生坐标构建漂移场。
- **可选在线扩展（`online_teacher_mode = "off" | "full_online" | "score_student_only"`）**：`TeacherAdapter` 同时提供非 `nn.Module` 注册的懒加载运行时封装：
  - `supervision_mode=online_teacher` 配合 `online_teacher_mode=off`，每步在线生成原生 64 条候选与六项评分。设置 `online_teacher_mode=full_online` 时，训练步同时为本组学生候选评分。
  - `score_student_only` 读取已缓存的原生候选，训练时在线给学生的 20 条候选补标。验证默认只计算原生组质量损失。需要与训练比较相同的两组损失时，设置 `validate_student_scores=true`。
- **兼容对照开关（`supervision_mode = "offline_pdm" | "gt_only"`）**：保留读取已有 `pdm_refined_target_v3_8x0.5_k8.gz` 或纯人类 GT 的分支，便于严格单变量消融“教师正例 vs PDM 正例”。

### 4.4 从教师 64 条多模态候选到漂移场正样本池的四步构建算法

训练每一步读取 `teacher_trajectories [B, 64, 8, 3]` 与 `teacher_subscore_logits [B, 64, 6]` 后，在 GPU 上（`@torch.no_grad()`）按以下四步构建正样本支持集 `positives [B, 1+R, 8, 3]`（$R = \texttt{max\_teacher\_positives} = 8$）与归一化权重 `weights [B, 1+R]`：

1. **运动学可行性硬门控（抑制神经网络偶发跳变）**：
   - 检查坐标与 logits 全有限；计算相邻 0.5s 步位移 $\Delta s_t = \|p_{t,:2} - p_{t-1,:2}\|_2$（含从原点 $(0,0)$ 到第 1 步 $t=0.5\text{s}$）及二阶差分加速度近似，剔除单步位移 $> 15.0\text{ m}$（`30 m/s`）或单步速度跳变 $> 6.0\text{ m/s}$（`12 m/s²`）的非物理异常轨迹。 起步时将首段平均速度与当前自车速度向量比较，使用同一速度跳变阈值。重建、分段重叠与选中轨迹 L1 使用包裹到 `[-π,π]` 的航向差。
2. **多子项安全置信度门控**：
   - 计算 $p = \sigma(\text{teacher\_subscore\_logits})$，要求同时满足：
     $$p_{\text{NC}} \ge \tau_{\text{nc}}\ (0.90),\quad p_{\text{DAC}} \ge \tau_{\text{dac}}\ (0.90),\quad p_{\text{TTC}} \ge \tau_{\text{ttc}}\ (0.80),\quad p_{\text{DDC}} \ge \tau_{\text{ddc}}\ (0.85)$$
   - *注*：不设死板的 `max_gt_deviation=2.0m` 硬截断（或设为宽松可配阈值如 `6.0m`），从而允许合规变道、路口减速让行等偏离人类单次记录但高安全高分的多模态行为进入漂移场！
3. **效用排序 + 贪心多样性 NMS**：
   - 对通过门控的候选按教师 NAVSIM-v1 效用分 $U_{b,k}$ 降序排列；
   - 以人类 GT $g_b$ 为初始已选集合，依次贪心选入最多 $R=8$ 条候选，要求新候选与 $g_b$ 及所有已选正样本的 **8 点平均 XY 欧氏距离均 $\ge d_{\min}=0.25\text{ m}$**。不足 $R$ 个槽位的无效位置用 $g_b$ 填充坐标但掩码 `valid=False`（防止 NaN 污染距离矩阵）。
4. **正样本质量加权分配（改进原 Drift 未利用分数的短板）**：
   - 若某场景筛选后 $n_b = 0$（无合格教师正例）：人类 GT 独占权重 $w^{\text{gt}}_b = 1.0$，其余槽位权重为 $0$（与原 Drift 回退行为一致，同时完整 64 条教师评分仍正常监督 selector）。
   - 若 $n_b > 0$：人类 GT 占主导质量 $w^{\text{gt}}_b = \gamma_{\text{gt}} = 0.6$，剩余 $1 - \gamma_{\text{gt}} = 0.4$ 支持两种分配策略（`positive_weight_mode`）：
     - `"uniform"`（对齐原 Drift 基线）：每个有效教师正例均分 $0.4 / n_b$；
     - `"utility_softmax"`（推荐增强）：按校准效用分配 $w^{\text{teach}}_{b,r} = 0.4 \cdot \frac{\exp((U_{b,r} - U_{b,\max}) / \tau_w)\,v_{b,r}}{\sum_{r'} \exp((U_{b,r'} - U_{b,\max}) / \tau_w)\,v_{b,r'}}$（默认 $\tau_w = 1.0$），使漂移场对更高质量的模式产生更强吸引。

---

## 5. 新规划器 `dino_drift` 完整架构与模块设计

### 5.1 端到端数据流图（训练与推理）

```mermaid
flowchart TD
    subgraph Data["1. 数据与离线缓存（入口 run_dataset_caching.py 不变）"]
        Raw["原始 Sensor Blobs + Scene"] --> FB["DinoDriftFeatureBuilder<br/>image uint8 [4,3,672,1148] (F0,B0,L0,R0)<br/>ego_status [4,11], cam_K, lidar2cam"]
        Raw --> TB["DinoDriftTargetBuilder<br/>GT trajectory [8,3]"]
        Raw --> TTB["DinoDriftTeacherTargetBuilder<br/>冻结 World4Scorer / DrivoR 一次前向<br/>teacher_trajectories [64,8,3]<br/>teacher_subscore_logits [64,6]"]
    end

    subgraph Backbone["2. 四摄视觉与状态编码（DinoDriftModel）"]
        FB --> Norm["GPU 归一化 (/255 + ImageNet)<br/>+ 训练期 GridMask(p=0.7)"]
        Norm --> DINO["共享 DINOv2 ViT-S/14 reg4<br/>冻结基础 ViT + Q/V LoRA(r=32)<br/>+ 每视角独立 scene_embeds [1,4,16,384]<br/>截取前 16 token + Linear(384→256)"]
        DINO --> ST256["四摄场景记忆 scene_tokens_256<br/>[B, 64, 256]"]
        FB --> EgoLatest["最新帧 ego_status[:, -1]<br/>[B, 11]"]
    end

    subgraph Gen["3. 分段 Drift 轨迹生成器（DinoDriftHead）"]
        Anchors["独立锚点资产 anchor_traj_20.pt<br/>[20, 40, 4] 10Hz 增量"] --> Prior["anchor_gaussian2 低频余弦噪声采样<br/>积分下采样得 prior_xy [B, 20, 8, 2]"]
        Prior --> PriorCA["PriorSceneCrossAttention<br/>（替代原 GridSampleCrossBEVAttention）<br/>prior_xy 查询 scene_tokens_256 → context [B,20,192]"]
        ST256 --> PriorCA
        ST256 --> Proj192["Linear(256→192)<br/>scene_tokens_192 [B,64,192]"]
        EgoLatest --> Ego192["Linear(11→192)<br/>status_encoding [B,192]"]
        PriorCA & Proj192 & Ego192 --> SegDec["SegModeDecoder（L=4, overlap=2, depth=3）<br/>adaLN-Zero 段内自注意力 + 四摄场景交叉注意力<br/>线性融合重叠段"]
        SegDec --> Poses["生成候选轨迹 trajectory_candidates<br/>[B, 20, 8, 3] (x, y, π·tanh(h))"]
    end

    subgraph Sel["4. 评估选轨与多任务损失（训练 / 推理）"]
        Poses -- "detach() [B,20,8,3]" --> QSel["TrajectoryQualitySelector（主推 drivor_quality）<br/>或 AnchorModeSelector（对照 anchor_cls）"]
        ST256 & EgoLatest --> QSel
        QSel --> FinalTraj["选中轨迹 trajectory [B, 8, 3]<br/>（推理直接输出）"]

        TTB --> Filter["四步正样本筛选 + 质量权重<br/>positives [B, 9, 8, 3], weights [B, 9]"]
        TB --> Filter
        Poses & Filter --> GenLoss["生成器损失（FP32）<br/>L_rec (1.0) + L_drift (0.05) + L_consistency (0.1)"]
        TTB & ST256 & EgoLatest --> QualLoss["六项质量蒸馏损失 L_quality (1.0)<br/>64 条教师候选 BCE（直接监督视觉 LoRA + Selector）"]
    end
```

### 5.2 关键结构替换细节：无米制 BEV 下的先验空间查询

原 `DriftDecoderBase._spatial_features(prior_xy, bev_feature)` 使用双线性插值在 `64×64` 米制 BEV 网格上按物理坐标采样。在新四摄模型中，没有 2D 米制 BEV 网格，设计两种轻量替代模块（通过 `prior_context_type` 配置）：

1. **`token_cross_attn`（默认主推，零标定依赖）**：
   - 归一化后的先验 XY 轨迹展平为 `[B,20,16]`，经 `Linear → GELU → Linear` 得到查询。交叉注意力分别归一化查询与场景 token。
   - 对带有相机视角位置编码的 `scene_tokens_256 [B, 64, 256]` 执行多头交叉注意力（`num_heads=4`）+ 残差投影 `Linear(256→192)`，输出模式专属场景上下文 `context [B, 20, 192]`。
2. **`cam_projective_attn`（可选几何增强消融，利用缓存的 `cam_K` 与 `lidar2cam`）**：
   - 将每条先验轨迹的 8 个后轴平面点 $(x_t, y_t, z=0, 1)$ 通过 `lidar2cam [B,4,4,4]` 与 `cam_K [B,4,3,3]` 投影至四路相机图像归一化平面 $(u, v)$ 及相机前方掩码 $z_{\text{cam}} > 0.1\text{ m}$，将每个候选在四路视角下的可见投影坐标编码拼接到查询向量中再与对应相机的 `16` 个 token 交互，显式注入多视角透视几何先验。

### 5.3 独立包目录规划（`navsim/agents/dino_drift/`）

所有新增与已实现文件完全自包含，与 `navsim/agents/drift/` 互不引用：

```text
navsim/
├── agents/
│   └── dino_drift/                          # 全新独立四摄规划器包（零外部 agent 依赖）
│       ├── __init__.py
│       ├── dino_drift_config.py             # 独立 @dataclass DinoDriftConfig（不继承 TransfuserConfig）
│       ├── dino_drift_agent.py              # DinoDriftAgent(AbstractAgent)：对接三大公共入口、优化器与权重加载
│       ├── dino_drift_model.py              # 串联四摄编码器、ego 编码、DinoDriftHead 与 Selector
│       ├── dino_drift_features.py           # DinoDriftFeatureBuilder, DinoDriftTargetBuilder, DinoDriftTeacherTargetBuilder
│       ├── training.py                      # 参数分组、逐优化步调度与训练/验证 EMA
│       ├── selector.py                      # 主路线的六项质量蒸馏与选轨
│       ├── targets.py                       # 教师打包、GT 固定锚点指派、安全筛选与正例权重
│       ├── teacher_adapter.py               # 独立封装冻结 World4Scorer / DrivoR 加载、离线打包推理与在线外部候选评分
│       ├── tests/test_migration.py          # 四摄缓存、正例筛选、训练梯度与学生候选补标回归
│       ├── assets/
│       │   └── anchor_traj_20.pt            # 独立拷贝维护 20 模态 10Hz 增量锚点资产（解除对 drift_assets 的路径依赖）
│       ├── image_encoder/
│       │   ├── __init__.py
│       │   └── dinov2_lora.py               # ViT-S/14 reg4、Q/V LoRA、视角 tokens、neck 与 GridMask
│       └── drift_decoder/
│           ├── __init__.py
│           ├── blocks.py                    # 分段切分与重叠线性融合
│           ├── transformer.py               # 条件化的分段和逐时刻解码器
│           ├── prior.py                     # 独立锚点、10 Hz 增量采样与 2 Hz 米制输出
│           ├── head.py                      # 先验查询四摄场景与轨迹生成
│           └── loss.py                      # 多温度漂移场与固定锚点匹配重建
└── planning/
    └── script/
        └── config/
            └── common/
                └── agent/
                    └── dino_drift_agent.yaml # 唯一新增的 Hydra agent 配置文件
```

### 5.4 Hydra 配置

运行配置以仓库中的 [dino_drift_agent.yaml](../navsim/planning/script/config/common/agent/dino_drift_agent.yaml) 为准。下面列出主路线与对照实验的参数。学生 checkpoint 可独立恢复整个视觉分支，使用官方 DINOv2 基础权重初始化时可用 `DINO_WEIGHTS` 指定本地文件。

```yaml
_target_: navsim.agents.dino_drift.dino_drift_agent.DinoDriftAgent
_convert_: 'all'

config:
  _target_: navsim.agents.dino_drift.dino_drift_config.DinoDriftConfig
  _convert_: 'all'

  trajectory_sampling:
    _target_: nuplan.planning.simulation.trajectory.trajectory_sampling.TrajectorySampling
    _convert_: 'all'
    time_horizon: 4
    interval_length: 0.5

  # 1. 四摄与 DINOv2 + LoRA 配置
  camera_names: ['cam_f0', 'cam_b0', 'cam_l0', 'cam_r0']
  image_size: [1148, 672]
  backbone_name: 'timm/vit_small_patch14_reg4_dinov2.lvd142m'
  dino_weights_path: ${oc.env:DINO_WEIGHTS,null}
  visual_init_mode: 'world4scorer'      # 'dinov2' | 'drivor' | 'world4scorer'
  visual_pretrained_ckpt: ${oc.env:W4S_CKPT,null}
  use_lora: true
  lora_rank: 32
  num_scene_tokens_per_cam: 16
  scene_dim: 256
  use_grid_mask: true
  ego_dim: 11
  full_history_status: false

  # 2. 分段 Drift 生成器配置
  hidden_dim: 192
  decoder_depth: 3
  num_heads: 6
  num_modes: 20
  is_seg_decoder: true
  action_len: 4
  action_overlap: 2
  prior_context_type: 'token_cross_attn' # 'token_cross_attn' | 'cam_projective_attn'

  # 3. 漂移场正样本来源与筛选配置
  supervision_mode: 'offline_teacher'    # 'offline_teacher' | 'online_teacher' | 'offline_pdm' | 'gt_only'
  online_teacher_mode: 'off'             # 'off' | 'full_online' | 'score_student_only'
  teacher_type: 'world4scorer'           # 'world4scorer' | 'drivor'
  teacher_checkpoint_path: ${oc.env:W4S_CKPT,null}
  cache_features_enabled: true
  cache_teacher_targets: true
  max_teacher_positives: 8
  gt_majority_mass: 0.6
  positive_weight_mode: 'utility_softmax' # 'uniform' | 'utility_softmax'
  gate_nc: 0.90
  gate_dac: 0.90
  gate_ttc: 0.80
  gate_ddc: 0.85
  min_pairwise_distance: 0.25

  # 4. 评估器（Selector）与损失权重
  selector_type: 'drivor_quality'        # 'drivor_quality' | 'anchor_cls'
  selector_num_layers: 2
  use_aux_quality_loss: null             # anchor_cls 的纯 GT/PDM 对照默认只使用分类头
  validate_student_scores: false         # 是否在验证阶段在线给学生候选补标
  rec_weight: 1.0
  drift_weight: 0.05
  consistency_weight: 0.1
  quality_weight: 1.0
  anchor_cls_weight: 6.0
  temperatures: [0.02, 0.05, 0.2]

  # 5. 训练优化参数
  train_epochs: ${oc.select:trainer.params.max_epochs,20}
  warm_up_epoch: null                    # 默认 min(3, train_epochs - 1)，按优化步执行
  visual_lr_multiplier: 0.5
  weight_decay: 1e-4
  use_ema: true

builders_only: false
pdm_selection: false
checkpoint_path: null
lr: 2e-4
```

---

## 6. 标准运行流程（三大入口零修改）

### 6.1 数据与教师漂移标签提取（`run_dataset_caching.py`）

先将 `W4S_CKPT` 设为发布的 `w4s_navsim_ep23.ckpt` 路径。默认配置用这个 checkpoint 提取教师标签和初始化学生视觉编码器。`DINO_WEIGHTS` 仅供显式选择 `visual_init_mode=dinov2` 且使用本地 timm 权重时设置。[World4Scorer 官方 NAVSIM 权重](https://huggingface.co/pei2333/World4Scorer/blob/main/weights/w4s_navsim_ep23.ckpt)

- **方式 A：单遍一体提取**（使用 `worker=sequential` 或 `single_machine_thread_pool` 保留进程 CUDA 可见性，一步生成四摄 `uint8` 像素、GT 与 World4Scorer 64 候选缓存）：
  ```bash
  python navsim/planning/script/run_dataset_caching.py \
    agent=dino_drift_agent \
    train_test_split=navtrain \
    experiment_name=dino_drift_cache \
    agent.builders_only=true \
    "agent.config.teacher_checkpoint_path=$W4S_CKPT" \
    worker=sequential \
    "cache_path=$NAVSIM_EXP_ROOT/dino_w4s_cache_v1" \
    force_cache_computation=false
  ```
- **方式 B：大规模集群 CPU / GPU 解耦高速两步提取（同样仅用原生 `run_dataset_caching.py`）**：
  1. **纯 CPU 多进程极速提取四摄图像与 GT**（关闭 `cache_teacher_targets`，跑满 32+ 核 `ray_distributed_no_torch`）：
     ```bash
     python navsim/planning/script/run_dataset_caching.py \
       agent=dino_drift_agent train_test_split=navtrain experiment_name=dino_img_cache \
       agent.builders_only=true agent.config.cache_teacher_targets=false \
       worker=ray_distributed_no_torch "cache_path=$NAVSIM_EXP_ROOT/dino_w4s_cache_v1" \
       force_cache_computation=false
     ```
  2. **GPU 单独补齐同一目录下的 `dino_drift_teacher_w4s_v1.gz`**（关闭 `cache_features_enabled`）：
     ```bash
     python navsim/planning/script/run_dataset_caching.py \
       agent=dino_drift_agent train_test_split=navtrain experiment_name=dino_teacher_cache \
       agent.builders_only=true agent.config.cache_features_enabled=false agent.config.cache_teacher_targets=true \
       "agent.config.teacher_checkpoint_path=$W4S_CKPT" \
       worker=sequential "cache_path=$NAVSIM_EXP_ROOT/dino_w4s_cache_v1" \
       force_cache_computation=false
     ```

### 6.2 模型训练（`run_training.py`）

```bash
python navsim/planning/script/run_training.py \
  agent=dino_drift_agent \
  train_test_split=navtrain \
  experiment_name=dino_drift_w4s_ep20 \
  "cache_path=$NAVSIM_EXP_ROOT/dino_w4s_cache_v1" \
  use_cache_without_dataset=true \
  force_cache_computation=false \
  dataloader.params.batch_size=16 \
  trainer.params.max_epochs=20
```

如需从第一个训练步同时监督学生自己的 20 条候选，在上面的命令中增加 `agent.config.online_teacher_mode=score_student_only` 并保留 `W4S_CKPT`。该配置直接复用本次重建的 64 条教师候选缓存，冻结教师每步只为学生的整组当前候选评分，无需已有学生 checkpoint。若希望训练期间只读取缓存，可采用下面的快照方式。

**给学生候选补标。** 取得学生 checkpoint 后，用同一个缓存目录和数据 split 再运行下列命令。worker 从已有缓存读取四摄像素与 ego，按场景写入独立的快照标签文件。每个标签文件包含 20 条学生轨迹和冻结教师对原组预测的六项 logits。继续训练时设置同一个 `agent.config.snapshot_tag=ep05`，教师原生组和学生快照组各贡献一半质量损失。快照标签要覆盖本轮训练与验证所使用的 log。更换学生 checkpoint 时使用新的快照名称，更换教师权重时使用独立的 `teacher_cache_tag` 或缓存目录。

```bash
python navsim/planning/script/run_dataset_caching.py \
  agent=dino_drift_agent train_test_split=navtrain experiment_name=dino_snapshot_ep05 \
  agent.builders_only=true agent.config.cache_features_enabled=false agent.config.cache_teacher_targets=false \
  agent.config.snapshot_tag=ep05 "agent.config.snapshot_checkpoint_path='$STUDENT_CKPT'" \
  "agent.config.teacher_checkpoint_path='$W4S_CKPT'" worker=sequential \
  "cache_path=$NAVSIM_EXP_ROOT/dino_w4s_cache_v1" force_cache_computation=false
```

用 `"ckpt_path='$STUDENT_CKPT'"` 恢复 Lightning 的优化器、调度器及 EMA。用 `"agent.checkpoint_path='$STUDENT_CKPT'"` 只初始化学生权重。内层引号保留 Lightning 默认文件名中的等号。 新版 checkpoint 用实时权重保存冻结视觉主干，EMA 仅保存可训练参数。旧版单层共享评分头 checkpoint 仍按其原结构严格加载。

### 6.3 轨迹评测与生成上界诊断（`run_pdm_score.py`）

```bash
# 1. 学生使用随包锚点生成候选，用自己的六项评分头选轨
python navsim/planning/script/run_pdm_score.py \
  agent=dino_drift_agent \
  train_test_split=navtest \
  experiment_name=dino_drift_eval \
  "agent.checkpoint_path='$STUDENT_CKPT'" \
  "metric_cache_path=$NAVSIM_EXP_ROOT/metric_cache"

# 2. 候选生成上界评测（复用现有 pdm_selection 分支测 20 条学生候选的 Oracle PDMS）
python navsim/planning/script/run_pdm_score.py \
  agent=dino_drift_agent \
  agent.pdm_selection=true \
  train_test_split=navtest \
  experiment_name=dino_drift_oracle_eval \
  "agent.checkpoint_path='$STUDENT_CKPT'" \
  "metric_cache_path=$NAVSIM_EXP_ROOT/metric_cache"
```

正式对比还可在学生自选命令上添加 `agent.teacher_selection=true` 并指定教师 checkpoint。该模式让教师在学生的同一组候选上选轨，三个模式都以官方 PDM 评测最终轨迹。

---

## 7. 实现与验收

### 7.1 已接入的代码

| 环节 | 当前实现 |
|---|---|
| 四摄与视觉 | 按 F0、B0、L0、R0 缓存 `uint8` 图像、ego 历史与可选标定。基础 ViT 冻结，Q/V LoRA、每视角 scene tokens、neck 和学生规划头参与训练。[特征构建](../navsim/agents/dino_drift/dino_drift_features.py) · [DINOv2 权重加载](../navsim/agents/dino_drift/image_encoder/dinov2_lora.py) |
| 轨迹生成 | 20 模态锚点独立随包分发。用学生当步的坐标和 GT、教师正例重算漂移场，并监督固定锚点重建和分段重叠。门控后没有教师正例的场景回退到 GT。[漂移解码](../navsim/agents/dino_drift/drift_decoder/head.py) · [正例池](../navsim/agents/dino_drift/targets.py) |
| 选轨 | 默认用新的六项质量头。原生教师组、学生快照组分别送入同一个 selector 计算组内蒸馏损失。也可让教师对当步学生候选评分。教师运行时独立于学生参数、优化器和 EMA。[学生模型](../navsim/agents/dino_drift/dino_drift_model.py) · [教师评分](../navsim/agents/dino_drift/teacher_adapter.py) |
| 训练和部署 | 由单独的 Hydra agent 接入现有缓存、训练和 PDM 入口。用训练后的学生 checkpoint 即可运行默认推理。EMA 只平均可训练参数，锚点和冻结的视觉权重保持原值。[NAVSIM 接口](../navsim/agents/dino_drift/dino_drift_agent.py) · [Hydra 配置](../navsim/planning/script/config/common/agent/dino_drift_agent.yaml) |

**真实四摄对齐。** 使用公开 navmini 场景 `0920187661745605` 的同步 F0、B0、L0、R0 原始图像、自车历史和标定，将发布的 `w4s_navsim_ep23.ckpt` 同时加载到上游 World4Scorer 和迁移版。两套特征构建器的全分辨率归一化像素与自车状态逐值一致。下表记录在 CPU FP32 上的最大绝对差。

| 对齐项目 | 结果 |
|---|---:|
| 64 个场景 token | `9.54e-7` |
| 64 条教师候选的姿态 `(x, y, heading)` | `3.81e-6` |
| 原生候选的六项 logits | `3.53e-5` |
| 同一组 20 条学生实际候选的六项 logits | `7.63e-6` |
| 教师原生组 top-1 | 两边均选中索引 `54` |

上一版单层评分头的初次验证结果如下。同一真实场景使用日志中后续八帧的人类轨迹构建 GT。默认门控保留 8 条教师正例，GT 吸引权重为 0.6。单独反传质量损失时，Q/V LoRA 中被检查的 V 分支、场景 token、neck 和 selector 均收到非零梯度，漂移解码器所有参数均与该项梯度断开。反传完整损失后，学生的 175 个可训练参数张量全部得到有限梯度。这些数值对应单个场景。

**初版原生入口联调。** 两个合成场景通过了缓存、全分辨率训练更新、验证及 PDM 评测。学生自选、教师代选和 PDM oracle 均返回有效轨迹。从原四摄缓存补写了两个学生快照标签文件，六个原文件保持原样。使用该快照恢复 Lightning checkpoint，在未提供教师权重的进程内从优化步 1 继续到步 2，并保存了 EMA。迁移、选轨和相关基线回归共 15 项通过。完整 navtrain/navtest 的生成上限和选轨差距仍需实测。[迁移回归](../navsim/agents/dino_drift/tests/test_migration.py) · [selector 回归](../tests/test_dino_drift_selector.py)

### 7.2 审查修复后的验证

| 检查 | 结果 |
|---|---|
| 正常训练与消融 | 30 项定向回归通过，覆盖六项 BCE 求和、GT/PDM 独立训练、在线教师调用、起步速度、航向周期、投影几何、EMA、学习率与提交入口。[训练及推理回归](../navsim/agents/dino_drift/tests/test_training_contracts.py) |
| World4Scorer 发布权重 | 在真实 token `0920187661745605` 上以原分辨率复核。CPU FP32 下，迁移版与原版的 64 条轨迹最大绝对差为 `3.81e-6`，六项 logits 最大差为 `3.53e-5`，均选择索引 54。该场景保留 8 条教师正例，新学生完整反向传播的 220 个可训练参数张量均获得有限梯度。 |
| 投影参考系 | 该真实 token 的 `lidar2ego` 是单位变换，四摄 `sensor2lidar_translation` 的高度约为 1.49–1.53 米。后轴地面点取 `z=0`，相机外参引入高度。用距相机前方 5 米的测试点单独核查了垂直投影。 |
| DrivoR 可选教师 | 两套实现加载同一组随机初始化参数，小分辨率下候选和六项 logits 最大绝对差分别为 `7.01e-7` 和 `3.88e-7`。此次对比检验前向运算，发布权重实测覆盖 World4Scorer。 |
| 缓存、续训和选轨 | 两个合成场景以 42×28 的四摄输入，从发布权重重采样位置编码后通过原生缓存、训练和验证。Lightning 从优化步 1 恢复到步 2，学生自选、教师代选和 PDM oracle 的两个 token 均返回有效结果。 |
| Checkpoint | 官方 World4Scorer 和本项目的新旧学生 checkpoint 均通过 `weights_only=True` 读取。旧版完整 EMA 的 354 个状态项逐项恢复；新版的 399 个实时状态项配合 220 个可训练参数的 EMA 逐项恢复。旧版单参数组优化器状态也已核对。 |

同分辨率的四摄缓存、64 条教师轨迹及其六项原始 logits 可直接复用。需要训练修订后的双层评分器时，从 `W4S_CKPT` 初始化新学生；指定旧学生 checkpoint 会选择与旧权重匹配的单层结构。完整 navtrain/navtest 的质量收益和目标 GPU 上的吞吐仍待实测。

### 7.3 端到端验收判据表

| 验收环节 | 对照与核查内容 | 通过标准 |
|---|---|---|
| **1. 依赖与入口隔离检查** | 静态扫描 `navsim/agents/dino_drift/` 的全部 import；`git diff navsim/planning/` | `dino_drift` 对 `drift`/`diffusiondrive`/`transfuser` **零引用**；`navsim/planning/script/` 与 `training/` 现有代码 **0 行改动** |
| **2. 单场景教师与特征对齐** | 同一真实 token 分别通过上游特征构建器和新缓存，比较归一化像素、场景 token、64 条候选及其六项评分 | 相机顺序为 `[F0,B0,L0,R0]`，归一化像素逐值一致，FP32 场景 token 最大绝对误差 `< 1e-4`。逐场景检查 top-1，在多场景评测中统计一致率，目标为 `> 99.5%`。 |
| **3. 正样本筛选与梯度流向验证** | 在小批量真实样本上检查正样本保留率、GT 回退率，以及反向传播各模块梯度范数 | 无 NaN/Inf；`L_quality` 对生成器参数梯度严格为 `0`、对 DINOv2 LoRA / `scene_embeds` / `neck` / `selector` 梯度非零；固定锚点重建赢家与选轨 argmax 完全解耦 |
| **4. 生成质量与选轨质量拆解评测** | 在 `navtest` 上用同一学生 checkpoint 对比：① 学生自主选轨 PDMS（Selected）；② 教师代选学生 20 候选 PDMS；③ 离线模拟器选轨 PDMS（Oracle）；④ 旧三前视+LiDAR `DriftAgent` 基线 | 拆解定位瓶颈：`Oracle PDMS` 衡量四摄视觉 + 教师漂移场的**生成上限**，`Oracle − Selected` 衡量 `TrajectoryQualitySelector` 的**选轨损失**；无教师推理满足实时单次前向耗时要求 |
