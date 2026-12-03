# 四摄 DINOv2 Drift Planner 技术报告

2026-11-25 · `DinoDriftAgent` · NAVSIM-v1 四秒多模态轨迹规划

学生从当前帧四路图像和自车状态出发，一次前向生成 20 条候选轨迹，再用独立的六项质量评分头选出一条。默认训练用 World4Scorer 的视觉权重初始化学生，再用它产生的候选及评分构造训练监督。部署时，学生自己完成从像素到轨迹的整个计算。[Agent 配置](../navsim/planning/script/config/common/agent/dino_drift_agent.yaml) · [学生前向](../navsim/agents/dino_drift/dino_drift_model.py#L34)

理解这套方法需要区分三个数量。**64** 是教师每场景生成和评分的轨迹数，完整保留以训练评分头。**最多 8** 是从这 64 条中筛出的教师正例数，它们与人类轨迹共同约束生成器。**20** 是学生自己的候选数，部署时只在这 20 条中选择。文中形状里的 $B$ 为批大小，姿态均按 `(x, y, heading)` 排列。[教师运行时](../navsim/agents/dino_drift/teacher_adapter.py#L104) · [正例池](../navsim/agents/dino_drift/targets.py#L52) · [学生评分头](../navsim/agents/dino_drift/selector.py#L88)

## 1. 从一个场景到最终轨迹

```mermaid
flowchart TD
    I["当前四路 RGB + 自车状态"] --> V["学生 DINOv2 + Q/V LoRA"]
    V --> S["64 个场景 token"]
    A["20 个轨迹锚点 + 低频扰动"] --> D["分段 Drift 解码器"]
    S --> D
    I -->|自车状态| D
    D --> P["20 条学生候选"]
    S --> Q["学生六项评分头"]
    I -->|自车状态| Q
    P -->|实际轨迹坐标| Q
    Q --> Y["按效用选出一条八步轨迹"]
    I -.-> T["冻结教师离线标注"]
    T --> N["64 条教师轨迹及配对的六项 logits"]
    N -->|完整候选组| LQ["质量蒸馏"]
    S --> LQ
    Q -.->|同一评分头的参数| LQ
    N -->|运动学、安全与多样性筛选| POS["最多 8 条教师正例"]
    GT["人类未来八步 GT"] --> G["生成监督"]
    POS --> G
    P --> G
```

同一场景有两种学习信号。生成器学习一组轨迹应覆盖哪些行为，评分头学习给定场景下一组实际轨迹各有多好。两者共享视觉特征。图中的教师、GT、正例筛选和损失计算均属于训练侧。旧三前视加 LiDAR 的 `DriftAgent` 使用原有路径。新 agent 在独立目录实现并注册到同一组 NAVSIM 入口。[模型组装](../navsim/agents/dino_drift/dino_drift_model.py) · [接口与传感器配置](../navsim/agents/dino_drift/dino_drift_agent.py#L109)

## 2. 数据处理与缓存

### 2.1 单场景的数据约定

| 字段 | 单场景形状与类型 | 来源和用途 |
|---|---|---|
| `image` | `[4,3,672,1148]`，uint8 | 当前帧的前、后、左前、右前，严格按 `F0/B0/L0/R0` 排列。每张 RGB 图分别用双三次插值缩放到宽 1148、高 672，再将通道放到空间维之前。 |
| `ego_status` | `[4,11]`，float32 | 四个历史时刻，每行依次为相对于当前后轴的姿态 3 维、速度 2 维、加速度 2 维和驾驶指令 4 维。默认学生与教师都取最后一行。学生可设 `full_history_status=true` 展平为 44 维，教师仍取 11 维。 |
| `cam_K`、`lidar2cam` | `[4,3,3]`、`[4,4,4]`，float32 | 默认随特征保存。按图像宽高缩放内参的前两行，将传感器给出的相机到 LiDAR 旋转和平移组成齐次矩阵后求逆。使用标定元数据即可计算，四摄 agent 不请求 LiDAR 点云。 |
| `trajectory` | `[8,3]`，float32 | 人类驾驶 GT。以当前自车后轴为局部坐标原点，记录未来 0.5、1.0、…、4.0 s 的姿态。位置单位为米，航向单位为弧度。 |
| `teacher_trajectories` | `[64,8,3]`，float32 | 冻结教师的原生候选，坐标系与采样时刻与 GT 一致。 |
| `teacher_subscore_logits`、`teacher_selection_scores` | `[64,6]`、`[64]`，float32 | 每条原生候选的六项原始 logits 及聚合对数效用。训练筛选根据六项 logits 重新计算门控和效用，可直接调整阈值。 |
| `student_trajectories`、`student_subscore_logits` | `[20,8,3]`、`[20,6]`，float32 | 可选。某次学生快照或当前训练步的候选，以及教师在同一组候选上给出的评分。 |

四帧历史中的相机传感器只请求索引 3，特征构建器读 `cameras[-1]`。因此视觉输入是四个同步视角，时间历史主要由自车状态承载。默认交叉注意力只读取视觉 token，但 `save_calibration=true` 时，原始图像进入特征构建器仍会读取标定。没有标定的传感器适配可在默认注意力模式下关闭该选项。投影注意力需要开启它。[特征与标签构建器](../navsim/agents/dino_drift/dino_drift_features.py#L16) · [NAVSIM 轨迹坐标变换](../navsim/common/dataclasses.py#L356) · [配置约束](../navsim/agents/dino_drift/dino_drift_config.py)

### 2.2 缓存内容及生命周期

缓存位于 `<cache_path>/<log_name>/<initial_token>/`。全分辨率默认写三个 gzip 压缩的字典。其中，`dino_drift_feature_v1.gz` 保存像素及自车特征，`dino_drift_target_v1.gz` 保存 GT，`dino_drift_teacher_w4s_v1.gz` 保存教师原生组。按原始张量计算，四张图共 9,257,472 字节，教师原生组三个张量共 7,936 字节。非默认尺寸在相关文件名加入 `_宽x高` 后缀，关闭标定时图像特征名再加 `_nocalib`。实际文件大小取决于压缩效果。缓存像素使训练阶段可重新施加图像增强并更新 LoRA。漂移场还依赖当步学生输出，训练时才计算。[缓存命名与生成](../navsim/agents/dino_drift/dino_drift_features.py) · [缓存序列化](../navsim/planning/training/dataset.py#L17)

- **一次提取。** 原生 `run_dataset_caching.py` 通过 `agent.builders_only=true` 创建构建器。一次生成图像、GT 和教师标签，学生网络无需实例化。可用 `worker=sequential` 使执行教师前向的进程可使用 GPU。
- **分两次提取。** 第一次设 `cache_teacher_targets=false`，由 CPU worker 并行读取图片。第二次设 `cache_features_enabled=false`、`cache_teacher_targets=true`，从相同目录读取像素和自车状态，补写教师标签。两次需指向相同的图像尺寸和标定设置。
- **学生快照补标。** 指定 `snapshot_checkpoint_path` 和 `snapshot_tag`，以评估模式生成 20 条学生候选并由教师整组评分。标签写入带 `_student_<tag>` 的单独文件。继续训练时引用同一 tag。更换教师权重应区分 `teacher_cache_tag` 或缓存目录。
- **训练样本覆盖。** 纯缓存模式按当前 agent 所需文件的交集索引 token。启用快照后，缺少快照的 token 会退出数据集。对比补标前后的效果，要核对训练、验证各自的 token 集。外部 PDM 缓存路径由 target builder 在数据提取时读取，纯缓存训练要求 PDM 文件已经位于当前 token 目录。[原生缓存入口](../navsim/planning/script/run_dataset_caching.py) · [构建器选择](../navsim/agents/dino_drift/dino_drift_agent.py#L110) · [缓存索引](../navsim/planning/training/dataset.py#L82)

## 3. 模型设计

### 3.1 四摄视觉编码器

1. 将 `[B,4,3,H,W]` 合为 `[4B,3,H,W]`，除以 255，按 ImageNet 的 RGB 均值 `[0.485,0.456,0.406]` 和标准差 `[0.229,0.224,0.225]` 归一化。学生训练前向以 0.7 概率施加 GridMask，同一次调用共享条带掩码。评估以及冻结教师读取未经遮挡的图像。
2. 四路相机共享 DINOv2 ViT-S/14-reg4。默认每张图有 $82\times48=3936$ 个 patch token，另有 1 个 CLS 和 4 个 DINO 原生 register。每个视角还在序列前端加入 16 个可学习 scene token。四个视角在这一阶段分别通过同一 ViT。
3. 经过 12 层 ViT 后只读每个视角的 16 个 scene token，做归一化并由 `neck` 从 384 维投影到 256 维。学生再加上可学习的视角嵌入，拼成 `[B,64,256]` 场景特征，供生成器和 selector 跨视角读取。
4. 原始 ViT 参数冻结，12 层自注意力各在 Q 和 V 上添加独立的 rank-32 低秩分支。K 沿用基础权重。官方 DINOv2 初始化时，每个分支的 A 矩阵采用 Kaiming 初始化，B 矩阵初始化为零。默认 World4Scorer 初始化则加载已训练的视觉主干、LoRA、scene token 和 neck，学生的生成器及评分头单独初始化。可选 `visual_init_mode=dinov2` 使用 timm 的官方基础模型，`drivor` 可加载 DrivoR 视觉权重。[图像预处理与 LoRA](../navsim/agents/dino_drift/image_encoder/dinov2_lora.py) · [视角融合](../navsim/agents/dino_drift/dino_drift_model.py#L15)

**默认新学生的参数规模。** 以下按标准分辨率、默认双层 selector 实例化后统计 `named_parameters()`，不计锚点等 buffer 和独立教师。

| 部分 | 参数总数 | 可训练参数数 |
|---|---:|---:|
| 四摄视觉编码器，含 LoRA、scene token、neck | 23,756,032 | 712,960 |
| 学生额外视角嵌入 | 1,024 | 1,024 |
| Drift 解码器，含先验场景查询 | 3,627,724 | 3,627,724 |
| 六项质量 selector | 3,767,814 | 3,767,814 |
| **合计** | **31,152,594** | **8,109,522（26.03%）** |

### 3.2 从锚点到 20 条轨迹

**先验。** 资产包含 20 个模式，每个模式有 40 个 10 Hz 增量和相应标准差。对标准化 XY 增量加入由三个低频余弦基表示的扰动，包含 XY 共享的乘性项以及两个轴各自的加性项。恢复到物理尺度后沿时间累加，取第 5、10、…、40 个位置，得到 `[B,20,8,2]`。训练时每次采样，评估时复用由固定种子生成的扰动。为 GT 分配重建模式时另取无噪声的固定锚点。[锚点采样与积分](../navsim/agents/dino_drift/drift_decoder/prior.py)

**场景条件。** 每条先验的八步 XY 经归一化并展平为 16 维，经 MLP 编码为查询。默认 `token_cross_attn` 以四头交叉注意力读取 64 个场景 token，输出每个模式 192 维的场景上下文。场景记忆另投影到 192 维，自车状态也投影到 192 维。可选的 `cam_projective_attn` 将后轴平面上 $z=0$ 的轨迹点投到四个相机，利用视野内投影坐标与可见性分别查询该相机的 16 个 token，再聚合可见视角。[先验场景查询](../navsim/agents/dino_drift/drift_decoder/head.py#L18)

**分段解码。** 每个模式的八个时间步按第 1–4、3–6、5–8 步切为三个重叠段。每段四个 XY 点展平后编码成**一个** 192 维 token，加上段位置编码和模式上下文。三个 DiT block 依次执行同一模式内的**段间自注意力**、对场景记忆的交叉注意力及前馈变换。默认六头，自车状态通过 adaLN 调制。最终每段输出四步、每步三个值。模型在线性融合重叠位置的残差后，输出 $x=x_{prior}+\Delta x$、$y=y_{prior}+\Delta y$、$\theta=\pi\tanh(h)$。新初始化的输出层为零，初始 XY 等于采样先验，初始预测航向为零。训练学习一步残差映射，推理只需一次生成器前向。关闭 `is_seg_decoder` 可使用整条轨迹解码分支。[分段 Transformer](../navsim/agents/dino_drift/drift_decoder/transformer.py#L118) · [分段融合](../navsim/agents/dino_drift/drift_decoder/blocks.py#L104) · [姿态输出](../navsim/agents/dino_drift/drift_decoder/head.py#L73)

### 3.3 六项质量 selector

评分头直接读取候选的实际姿态。每条轨迹的 `8×3` 个值展平成 24 维，经 `24→256→256` 的 MLP 得到查询。默认两层、四头 Transformer decoder 先让同一组的候选彼此注意，再读取归一化后的视觉场景记忆。加入自车投影后，六个独立的 `256→1024→1` MLP 分别产生下列 logits。候选组参与自注意力，所以教师 64 条和学生 20 条应各自成组完成标注与蒸馏。[评分头结构](../navsim/agents/dino_drift/selector.py#L50) · [冻结教师的整组评分](../navsim/agents/dino_drift/teacher_adapter.py#L121)

| 顺序 | 指标 | 在当前模型中的用途 |
|---:|---|---|
| 1 | NC，未发生自车有责碰撞 | 正例门控、蒸馏、排序乘性因子 |
| 2 | DAC，可行驶区域合规 | 正例门控、蒸馏、排序乘性因子 |
| 3 | DDC，行驶方向合规 | 正例门控、蒸馏，NAVSIM-v1 选轨权重为 0 |
| 4 | TTC，碰撞时间裕度合规 | 正例门控、蒸馏、排序加权项，权重 5 |
| 5 | EP，自车进度 | 蒸馏、排序加权项，权重 5 |
| 6 | Comfort，舒适性 | 蒸馏、排序加权项，权重 2 |

令 $p_j=\sigma(\ell_j)$。学生与教师都按下式聚合预测分数，学生返回效用最大的候选。实现以 FP32 的 `logsigmoid` 和 `logsumexp` 计算。$U$ 是排序用的预测对数效用，实际 PDMS 由评测器另行计算。[聚合公式](../navsim/agents/dino_drift/selector.py#L22) · [PDM 评测](../navsim/evaluate/pdm_score.py#L114)

$$
U=\log p_{NC}+\log p_{DAC}+\log(5p_{TTC}+5p_{EP}+2p_{Comfort}).
$$

## 4. 教师如何构造训练监督

离线教师使用无遮挡图像和最新自车状态，冻结参数、关闭梯度与自动混合精度。World4Scorer 用预训练的候选解码器产生 64 条轨迹，并沿用其冻结的 `future_predictor.predictor` 和六个评分头打分。学生只迁入视觉初始化和评分监督。学生模型中没有未来图像预测头，也没有对应的训练损失。切换 DrivoR 教师时，适配器改用 DrivoR 的评分注意力。两种教师都可以为外部提供的一整组学生轨迹打分。[教师生成与评分](../navsim/agents/dino_drift/teacher_adapter.py#L56)

每个训练步从缓存的全组恢复教师轨迹和 logits，按下列顺序筛选生成监督所用的正例。

1. **运动学检查。** 先校验轨迹与 logits 为有限值。从原点到首点、再到后续点，每 0.5 s 位移长度须 ≤15 m。相邻步平均速度向量之差的模须 ≤6 m/s。首步平均速度也与当前自车速度比较。使用速度向量可检出速度大小相近但方向突变的候选。
2. **安全门控。** 对教师 logits 取 sigmoid，要求 NC ≥0.90、DAC ≥0.90、DDC ≥0.85、TTC ≥0.80。EP 与 Comfort 通过排序效用发挥作用。
3. **按效用去重。** 从 GT 开始，按 $U$ 从高到低贪心选择。新候选与 GT、每个已选候选的八步平均 XY 欧氏距离都须 ≥0.25 m。至多选 8 条。无效槽用 GT 填充且权重为零。
4. **分配吸引权重。** 有教师正例时，GT 占 0.6，其余总计 0.4，默认按有效教师效用做温度 1.0 的 softmax。`uniform` 可将 0.4 均分。全部被过滤时，GT 权重为 1。无论本场景留下多少条正例，完整 64 条仍监督 selector。教师判断为低质量的候选由此仍能参与质量学习。通过门控表示符合教师的预测阈值，真实场景中的合规性和进度由独立评测检验。[筛选与权重](../navsim/agents/dino_drift/targets.py#L52)

## 5. 损失函数与梯度流向

默认六项 selector 的总损失由四项组成。下式各 $L$ 表示**未乘系数**的损失。实现写入日志的 `loss_rec`、`loss_drift`、`loss_consistency` 已乘各自系数，`loss_quality` 记录质量项原值，加入总损失时才乘 `quality_weight`。[损失汇总](../navsim/agents/dino_drift/dino_drift_model.py#L63)

$$
L = 1.0\,L_{rec} + 0.05\,L_{drift} + 0.1\,L_{consistency} + 1.0\,L_{quality}.
$$

### 5.1 重建决定每个模式模仿谁

对 20 条**无噪声固定锚点**与人类 GT 计算八步 XY 平均距离，最近的锚点索引指定该场景的主模式。主模式当前的学生输出强制匹配 GT，取得 0.905 的重建权重。其余 19 个学生输出按各自当前的 XY 到有效支持集的平均距离，分别匹配最近的 GT 或教师正例，共享 0.095 的权重。弱模式内部按 `max(1, 最近支持距离 / 2 m)` 比例分配，离所有支持都较远的模式会获得更多重建梯度。误差是八步的姿态 L1，航向差使用 `atan2(sin Δθ, cos Δθ)` 处理跨越 ±π 的情况。[主模式分配](../navsim/agents/dino_drift/targets.py#L32) · [重建与弱模式加权](../navsim/agents/dino_drift/drift_decoder/loss.py#L159)

这里有两套不同的权重。**0.905/0.095** 在学生的 20 个输出之间分配重建预算。**0.6/0.4** 在 GT 与教师支持之间分配漂移吸引质量。重建选择最近的有效支持时使用距离，教师 softmax 权重不直接乘在重建误差上。[匹配实现](../navsim/agents/dino_drift/drift_decoder/loss.py#L160)

### 5.2 漂移场约束整组候选分布

将每条轨迹的八步 XY 展平为 16 维向量。对学生候选 $g_i$，吸引端是带权的 GT 与教师正例，排斥端是本场景其余学生候选。程序先用当前批学生到学生及支持的加权平均距离计算尺度，再对三个温度 $R\in\{0.02,0.05,0.2\}$ 分别计算亲和度。在归一化距离 $d$ 下，正例 $p_j$ 的亲和度正比于 $w_j\exp(-d(g_i,p_j)/R)$。其他学生 $g_k$ 的亲和度正比于 $\exp(-d(g_i,g_k)/R)$，并屏蔽 $k=i$。每个温度的力等于两个加权中心之差，按该温度力的均方根归一化后相加。[漂移场计算](../navsim/agents/dino_drift/drift_decoder/loss.py#L71)

构场使用停止梯度的当前学生坐标，生成目标 $g_i^*$。训练用当前可导的 $g_i$ 回归该目标，即 `mean(((g - g_target) / scale_inputs)²)`。同一场景跨训练步可复用教师缓存。随学生位置改变的距离、亲和度与目标会重新计算。此项只作用于 XY，航向由重建和分段一致性监督。即使只剩 GT，学生候选间的排斥仍参与构场。[目标与回归](../navsim/agents/dino_drift/drift_decoder/loss.py#L106)

### 5.3 分段一致性约束同一时刻的两份预测

每对相邻段对两个重叠时刻各有一份预测。先按段恢复物理 XY 和航向，再对两份姿态求平均绝对误差，航向同样取包裹差。这项监督发生在融合前，因此能够约束融合后被遮蔽的段间分歧。默认重叠长度为 2，线性融合在两个重叠点对前段采用权重 `[1,0]`、后段采用 `[0,1]`。关闭分段或重叠时该损失为零。[一致性计算](../navsim/agents/dino_drift/drift_decoder/head.py#L84) · [融合权重](../navsim/agents/dino_drift/drift_decoder/blocks.py#L132)

### 5.4 质量蒸馏与选轨的关系

**默认 `offline_teacher + off` 下，当步学生生成的 20 条轨迹没有六项质量标签。** 单看一个场景，训练时同一个学生 scorer 会对两组轨迹各做一次前向。场景图像和自车状态相同，送进去的轨迹不同。

| 送入学生 scorer 的轨迹 | 学生输出 | 六项质量标签从哪里来 | 这些输出如何使用 |
|---|---|---|---|
| 学生当步生成的 20 条 | `[20,6]` 预测 logits | 默认没有 | 根据预测选轨、记录 `selected_ade` 等指标。这 20 条轨迹的坐标另受重建、漂移与分段一致性损失监督。 |
| 从缓存读出的 64 条教师轨迹 | `[64,6]` 预测 logits | 建缓存时，冻结教师已给自己生成的同一组 64 条打分，保存了 `teacher_subscore_logits [64,6]` | 把学生在第 k 条教师轨迹上的六项预测和缓存中第 k 条的六项软标签对齐，计算质量损失、更新 scorer。 |

例如，缓存中教师第 7 条轨迹的碰撞合规软分数，只用来监督学生 scorer **看到这条教师轨迹**时的碰撞合规预测。学生生成器第 7 条轨迹有自己的坐标，两组之间没有按编号或最近邻转移评分标签的步骤。GT 到轨迹的距离用于重建和几何指标，也不能给出碰撞、合规、进度等六项标签。推理时，训练好的同一组 scorer 参数读取学生的 20 条轨迹并预测分数，排名质量取决于它能否从教师候选泛化到学生候选。[学生候选前向](../navsim/agents/dino_drift/dino_drift_model.py#L41) · [教师候选前向及标签配对](../navsim/agents/dino_drift/selector.py#L112)

默认质量损失只包含教师组的 $L_{64}$。每条轨迹以对应教师六项 logits 的 sigmoid 为软目标计算 BCE，对六项指标**求和**后再对候选和场景取均值。开启 `score_student_only` 后，冻结教师在每个训练步读取学生当步生成的整组 20 条，另给出 `[20,6]` 标签，此时质量损失为 $0.5L_{64}+0.5L_{20}$。快照补标使用同一公式，其中 $L_{20}$ 对应缓存的那一版学生轨迹。重新建库时，未来每一步的学生候选尚未生成，离线可提前保存的是教师候选或已知快照的配对标签。[蒸馏公式](../navsim/agents/dino_drift/selector.py#L34) · [两组损失组合](../navsim/agents/dino_drift/dino_drift_model.py#L99)

| 监督 | 可接收直接梯度的部分 | 分配依据 |
|---|---|---|
| 重建、漂移、分段一致性 | 学生生成器及其共享视觉特征路径 | 固定锚点指定主模式，学生当步坐标决定最近支持及漂移目标 |
| 六项评分蒸馏 | 学生 selector、场景 token、neck、Q/V LoRA 和视角嵌入 | 同一候选组、同一轨迹位置上的教师软评分 |
| 冻结部分 | 原始 DINOv2 参数和教师参数均不更新 | 教师使用冻结推理，评分分支对候选坐标执行 `detach()` |

**重建赢家与最终选轨可以不同。** 人类只记录一种实际驾驶行为，生成器既要留下能还原该行为的候选，也要覆盖其他得到教师支持的行为。评分器则根据当前场景对整组候选排序。两者通过共享视觉特征、教师效用筛选以及对真实轨迹几何评分建立联系。默认离线训练只对教师原生 64 条轨迹蒸馏。学生生成的 20 条候选可能遵循不同的分布。当前代码可从第一个训练步让教师为学生 20 条在线补标，也可用学生快照补标。是否改善实际选轨，需要在同一组学生候选上测量。[梯度截断位置](../navsim/agents/dino_drift/selector.py#L100) · [选轨回归测试](../tests/test_dino_drift_selector.py)

原规划器的 BEV 分割、目标分类和框回归均未进入上述目标。学生也不使用未来图像特征重建、外部高危轨迹库损失或 5 s 压缩轨迹监督。实现另保留显式消融 `selector_type=anchor_cls`，用固定锚点标签的 sigmoid focal loss 训练分类头，默认系数 6、正类系数 0.25、指数 2。可以同时挂六项辅助蒸馏。该分支会改变选轨依据。[可选分类路径](../navsim/agents/dino_drift/dino_drift_model.py#L81)

## 6. 训练、验证与权重恢复

### 6.1 训练模式由两个开关共同决定

`supervision_mode` 控制生成器正例来源，`online_teacher_mode` 控制教师何时给候选打分。下表前四行使用默认六项 selector。

| 运行配置 | 生成器正例 | 质量监督 | 训练时的计算与数据 |
|---|---|---|---|
| 默认 `offline_teacher + off` | GT + 从缓存筛选的教师正例 | 仅教师原生 64 条有六项软标签，学生当步 20 条无质量标签 | 教师在建缓存时完成打分。训练时学生 scorer 在缓存的 64 条上计算质量 BCE，并用同一套参数给自己的 20 条预测分数。 |
| `offline_teacher + score_student_only` | 同默认 | 缓存 64 条 + 当步学生 20 条 | 冻结教师每个训练步只给当步学生候选评分。从第一步即可使用，可直接利用重建好的原生缓存。 |
| `offline_teacher + off + snapshot_tag` | 同默认 | 缓存 64 条 + 指定学生快照的 20 条 | 训练期从缓存读取两组标签，快照轨迹保持固定，与后续学生当步输出可能不同。 |
| `online_teacher + off` 或 `offline_teacher + full_online` | GT + 在线教师正例 | 前者只评教师 64 条。后者训练时还评当步学生 20 条 | 同一步需要两组标签时，共享一次教师图像编码，各自整组评分。在线评学生的模式默认只在训练阶段开启，`validate_student_scores=true` 可在验证时也开启。 |
| `offline_pdm` 或 `gt_only` | 前者使用 GT 加最多 8 个已有 PDM 正例，后者仅 GT | 六项 selector 继续需要原生教师标签。切换 `anchor_cls` 并关闭辅助质量监督可运行无教师对照 | PDM 正例均分 0.4。若研究正例来源，教师组设为 `positive_weight_mode=uniform`，两组固定同一 selector、token 集和训练配方。 |

在线学生打分和离线学生快照互斥。在线模式若验证时关闭学生补标，训练的质量损失是两组均值，验证的质量损失仅含教师原生组。比较训练和验证曲线时可直接查看 `quality_native`。快照模式在两种阶段都可读取其配对标签。[模式判定](../navsim/agents/dino_drift/dino_drift_config.py#L131) · [教师调度与损失组合](../navsim/agents/dino_drift/dino_drift_model.py#L59)

### 6.2 一个优化步

1. DataLoader 按 token 合并特征与目标。Lightning 将 `(features, targets)` 传给 agent。学生编码四摄，采样先验、生成 20 条轨迹并打分。
2. 从缓存或冻结教师取得当前配置所需标签。模型在关闭自动混合精度的区域内以 FP32 执行正例筛选、主模式匹配和漂移损失计算。质量 BCE 的 logits 和目标也转为 FP32。
3. Lightning 对总损失反向传播。AdamW 主学习率为 `2e-4`，视觉分支和额外视角嵌入乘 0.5，为 `1e-4`。通常对多维权重施加 `1e-4` 的 weight decay，偏置、一维参数及显式排除的嵌入不衰减。
4. 学习率按**优化步**更新，先预热后余弦退火。预热默认 `min(3, 训练轮数−1)` 轮，按每轮优化步换算。默认参数组的退火下限为规划头 `1e-6`、视觉组 `5e-7`。EMA 只平均可训练参数，每次优化步增加后，以 `min(0.999, (1+step)/(10+step))` 为衰减因子更新。验证期间临时切到 EMA，验证结束后恢复实时参数。[训练入口](../navsim/planning/script/run_training.py#L94) · [Lightning 日志与反向入口](../navsim/planning/training/agent_lightning_module.py#L20) · [优化器、调度与 EMA](../navsim/agents/dino_drift/training.py)

**训练配方与公共默认值。** 迁移方案的标准命令显式使用 batch size 16、20 epochs、纯缓存训练、关闭强制重算。仅指定 `agent=dino_drift_agent` 时，仓库公共训练配置仍给出 batch size 128、100 epochs、GPU、DDP、`16-mixed`，agent 的 `train_epochs` 会取 trainer 的轮数。复现实验应记录最终解析的 Hydra 配置。[公共训练默认值](../navsim/planning/script/config/training/default_training.yaml) · [原生入口运行示例](./DINO_DRIFT_MIGRATION.md)

### 6.3 日志如何解读

| 日志或评测量 | 回答的问题 |
|---|---|
| `support_count`、`gt_only_fraction` | 每个场景平均保留多少个非 GT 正例，有多少场景完全回退到 GT？ |
| `loss_rec`、`loss_drift`、`raw_drift`、`loss_consistency` | 各生成目标的尺度如何？`raw_drift` 是归一化漂移回归的未加权均方误差。 |
| `quality_native`、可选的 `quality_student`、`loss_quality` | selector 在教师原生轨迹和学生轨迹这两种分布上分别拟合得如何？ |
| `oracle_ade`、`selected_ade` | 20 条候选中距 GT 最近者，以及当前 selector 选中者，各自与 GT 相距多少米？两者都用八步平均 XY 欧氏距离。 |
| `all_mode_ade`、`worst_mode_ade`、`selected_l1` | 整组及最远模式的 GT 距离如何，选中轨迹的三维姿态误差如何？`selected_l1` 混合位置和包裹后的航向，不能按纯米制 ADE 解释。 |

训练记录中的几何指标用于解释拟合和候选覆盖。一个合规避让动作也可能比记录中的人类动作离 GT 更远，最终安全与进度收益仍需结合 PDM 指标。[指标计算](../navsim/agents/dino_drift/dino_drift_model.py#L112)

### 6.4 学生 checkpoint 的两种用法

用 `agent.checkpoint_path` 加载学生用于推理或作为新的训练起点。启用 EMA 且权重存在时，加载器会将其覆盖到实时状态。用顶层 `ckpt_path` 继续同一 Lightning 训练，恢复实时模型、优化器、调度器和 EMA 回调状态。新 checkpoint 的实时状态含冻结的视觉主干，单列的 EMA 只存可训练参数。加载器可识别旧版单层评分结构。[加载与旧版兼容](../navsim/agents/dino_drift/dino_drift_agent.py#L76) · [EMA 保存](../navsim/agents/dino_drift/training.py#L99)

评估与补快照时应沿用训练 run 的图像尺寸、selector 层数、历史状态输入等结构配置。加载器依当前配置构建学生。已有实测中，同一 checkpoint 在 `42×28` 与 `28×42` 两种尺寸下都能严格加载，两者的 patch 数相同而空间布局不同。视觉初始化消融还需显式指定权重文件。若环境中仍设有 `W4S_CKPT`，仅把 `visual_init_mode` 改为 `drivor` 可以继续加载 World4Scorer 的视觉参数。[权重路径默认值](../navsim/planning/script/config/common/agent/dino_drift_agent.yaml#L17) · [视觉初始化选择](../navsim/agents/dino_drift/dino_drift_model.py#L17)

## 7. 推理、提交与生成／选轨评估

在传感器推理接口中，`compute_trajectory(agent_input)` 复用同一四摄特征构建器，加 batch 维，进入 `eval()` 与无梯度前向。学生用固定评估扰动生成 `trajectory_candidates [B,20,8,3]`，再计算 `subscore_logits [B,20,6]`、`selection_scores [B,20]` 和 `selected_index [B]`。最终 `trajectory [B,8,3]` 就是对应索引的那条候选。NAVSIM 单场景接口将其封装为带采样信息的 `Trajectory`。`compute_trajectory_candidates` 可返回全部 20 条。[传感器推理接口](../navsim/agents/dino_drift/dino_drift_agent.py#L151)

| 评估模式 | 在学生的 20 条候选中由谁选择 | 使用条件与解释 |
|---|---|---|
| 学生自选 | 学生六项头 | 可部署模式。学生只读取传感器和自车输入。离线计算最终 PDMS 时，评测器另读 metric cache。 |
| `agent.teacher_selection=true` | 冻结 World4Scorer 对整组学生候选重新评分 | 诊断教师能否从同一候选组中选出更高 PDMS 的轨迹。需要教师权重，现有接口限定在提供 scene 的离线评估。 |
| `agent.pdm_selection=true` | PDM 模拟器和评分器逐条评测，取实测分最高者 | 使用 metric cache。每条轨迹与同一缓存参考配对，分数相同取第一条。得到这组候选在该评分规则下的 oracle 上界。 |

生成与选轨应在同一 checkpoint、相同有效 token、相同图像与锚点配置下对比。**Oracle PDMS** 描述生成器提供的最好候选。**Oracle PDMS − 学生自选 PDMS** 描述该候选集内仍可通过选轨获得的分数差。教师代选可帮助判断教师排序在学生候选上是否也存在误差。正式提交只接受传感器模式，两种诊断模式均由提交入口拦截。[PDM 调用路径](../navsim/planning/script/run_pdm_score.py#L85) · [逐候选 PDM 计算](../navsim/evaluate/pdm_score.py#L83) · [提交约束](../navsim/planning/script/run_create_submission_pickle.py#L30)

## 8. 验证证据与适用范围

| 证据 | 观测结果 | 能支持的判断 |
|---|---|---|
| 本报告复核，默认模型参数 | 31,152,594 个学生参数，其中可训练 8,109,522 个，分属 220 个可训练张量 | 给出标准分辨率、新版双层 selector 的训练规模。 |
| 本报告复核，已有合成验证 token `0000000200000003` | 读取已训练两步的学生 checkpoint 和 42×28 缓存，连续两次评估的全部候选最大绝对差为 0，学生选中索引 14（从 0 开始），输出逐值等于按顺序排列的第 15 条候选。该场景 64 条教师候选全部被正例筛选排除，含 GT 回退的总损失有限。 | 同时检查可重复推理、索引取轨和零教师正例回退。这个 token 的得分和正例数不能代表真实数据分布。 |
| 本报告复跑定向测试 | 迁移、训练契约、selector、弱模式加权和 PDM 选轨通过 | 覆盖候选与标签配对、梯度边界、投影、在线标签、EMA、调度和提交约束等代码行为（注：CRZR-Drift 增量规范详见 [CRZR-Drift 方案](./DINO_DRIFT_CRZR_DESIGN.md)）。[迁移测试](../tests/test_migration.py) · [训练契约测试](../tests/test_training_contracts.py) |
| 仓库已有真实场景对齐记录，navmini token `0920187661745605` | 全分辨率 CPU FP32 下，迁移教师与上游 World4Scorer 的 64 条轨迹最大绝对差为 `3.81e-6`，原生组六项 logits 最大差为 `3.53e-5`，两者均选中索引 54。该场景保留 8 条教师正例。 | 说明发布权重在这一真实样本上的教师迁移精度。此处引用既有验证记录。[原始验证记录](./DINO_DRIFT_MIGRATION.md#L477) |
| 本报告复核，两仓公开配置的 log 交集 | World4Scorer 公开训练配方选取 1,192 个 navtrain log。本地 navtrain 划入验证的 214 个 log 全部在该配方范围内。本地 navtest 的 136 个 log 与之交集为 0。 | 这是配置层面的 log 范围。发布 checkpoint 的逐样本训练历史仍未知。报告独立泛化结果宜采用 navtest。[教师训练配方](https://github.com/World4Scorer/World4Scorer/blob/7814310e0bd65c6e21f06b81eedfec2ac9a06aa9/scripts/training/run_world4scorer.sh#L28) · [教师 log 筛选](https://github.com/World4Scorer/World4Scorer/blob/7814310e0bd65c6e21f06b81eedfec2ac9a06aa9/navsim/planning/script/run_training_full.py#L43) · [本地验证划分](../navsim/planning/script/config/training/default_train_val_test_log_split.yaml) · [本地 navtest](../navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml) |

目前证据覆盖实现、局部梯度、单场景教师精度和原生接口。完整 navtrain 训练后的 navtest 自选、教师代选、oracle PDMS，与旧三摄加 LiDAR Drift 的同口径差值，以及目标 GPU 的全分辨率延迟和显存，仍待实测。World4Scorer 上游公布的整模型成绩也不能直接记为该学生的成绩。另据已有打包核查，常规 wheel 未收录默认锚点及 Hydra agent 配置。本报告的运行说明面向包含二者的源码工作区。[验收口径](./DINO_DRIFT_MIGRATION.md#L506) · [打包配置](../setup.py) · [锚点读取](../navsim/agents/dino_drift/drift_decoder/prior.py#L9)

## 附录　从缓存到评测的最小运行示例

以下为 Bash／WSL 语法，工作目录为仓库根目录。假定已按 NAVSIM 配置数据和地图路径，已导出指向本地 World4Scorer 发布权重的环境变量 `W4S_CKPT`，评测前 `STUDENT_CKPT` 指向训练得到的学生 checkpoint，`metric_cache` 对应 navtest。示例显式选择迁移训练配方。

```bash
# 1. 一次生成四摄、GT 和教师原生候选缓存
python navsim/planning/script/run_dataset_caching.py \
  agent=dino_drift_agent train_test_split=navtrain experiment_name=dino_cache \
  agent.builders_only=true worker=sequential force_cache_computation=false \
  "cache_path=$NAVSIM_EXP_ROOT/dino_w4s_cache_v1"

# 2. 默认离线教师训练
python navsim/planning/script/run_training.py \
  agent=dino_drift_agent train_test_split=navtrain experiment_name=dino_train \
  "cache_path=$NAVSIM_EXP_ROOT/dino_w4s_cache_v1" \
  use_cache_without_dataset=true force_cache_computation=false \
  dataloader.params.batch_size=16 trainer.params.max_epochs=20

# 3. 学生自选的 navtest PDMS
python navsim/planning/script/run_pdm_score.py \
  agent=dino_drift_agent train_test_split=navtest experiment_name=dino_selected \
  "agent.checkpoint_path='$STUDENT_CKPT'" worker=sequential \
  "metric_cache_path=$NAVSIM_EXP_ROOT/metric_cache"
```

第 2 步增加 `agent.config.online_teacher_mode=score_student_only` 即可从首步补当步学生标签。第 3 步分别增加 `agent.teacher_selection=true` 或 `agent.pdm_selection=true`，更换对应的 `experiment_name`，即可在相同评测集上得到另外两种结果。[训练与恢复命令](./DINO_DRIFT_MIGRATION.md#L414) · [评测配置](../navsim/planning/script/config/pdm_scoring/default_run_pdm_score.yaml)
