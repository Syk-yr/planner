# DINOv2Drift 的训练、推理与世界模型最终定稿方案

本文档在 NAVSIM 仓库 `planner-navsim` 分支（基准提交 `244ef5e`）现有实现诊断的基础上，锁定 **DINOv2Drift（CRZR 模式）** 的最终定稿修改规范。WM 指世界模型，GT 指人类实际驾驶轨迹。核心目标是在**不重算现有四份磁盘缓存、不增加部署期参数与教师依赖、不引入繁琐启发式规则**的前提下，同时实现：
1. **多模态合理轨迹覆盖**（对齐 nuPlan `ACDP` 的主辅重建结构：GT 与 $n$ 条可行教师轨迹一对一主覆盖 + 未匹配轨迹就近安全归拢 + Drift 局部排斥展开）；
2. **WM 未来预测能力双向迁移**（补齐前缀动力学初态、阶段一单候选解耦，并将在线教师 `World4Scorer` 已算出的 256 维候选表征蒸馏进学生，同时服务于轨迹生成条件与最终选轨）；
3. **轨迹选对选优与工程接口闭合**（三组质量蒸馏 + 组内排序 KL，训练/验证同名日志口径严格恒定，且向后兼容旧权重并自动剥离训练专用读出头）。

---

## 一、现状基线（`244ef5e`）与第一性原理瓶颈回顾

### 1. 现状推理与训练数据流

无参数执行 `bash scripts/training/run_dino_drift_training.sh` 默认运行 **CRZR**（传入 `baseline` 则运行无前置评分的单遍基线）：[训练脚本](../scripts/training/run_dino_drift_training.sh#L35) · [Agent 配置](../navsim/planning/script/config/common/agent/dino_drift_agent.yaml#L32)

1. **视觉与自车输入**：当前时刻前、后、左、右四幅图像经共享 DINOv2 ViT-S/14-reg4（冻结原始主干，训练 Q/V rank-32 LoRA、每视角 16 个场景 token、投影与视角嵌入）编码为 `[B, 64, 256]` 场景记忆，默认从 `World4Scorer` 初始化视觉权重；自车状态默认取缓存四帧中的当前帧 11 维向量。[输入构建](../navsim/agents/dino_drift/dino_drift_features.py#L33) · [视觉编码](../navsim/agents/dino_drift/image_encoder/dinov2_lora.py#L62)
2. **先验采样**：20 个 10 Hz（40 步）固定锚点在 XY 增量上施加 `Anchor-Gaussian-2` 低频乘加扰动，积分取样为 8 个 `0.5 s` 位姿，结合原锚点参考航向组成先验 $C_{20}^{(0)} \in \mathbb{R}^{B \times 20 \times 8 \times 3}$。[先验实现](../navsim/agents/dino_drift/drift_decoder/prior.py#L36)
3. **第一次评分（Pass 1）**：两阶段评估器在 `detach()` 坐标后按前四步编码 $Z^{(2\mathrm{s}),(0)}$、叠加后四步编码 $Z^{(4\mathrm{s}),(0)}$，读出 6 项整轨后果分数（`NC, DAC, DDC, TTC, EP, Comfort`）。[两阶段评分器](../navsim/agents/dino_drift/selector.py#L117)
4. **分段并行残差修正**：每条先验切为 `1–4`、`3–6`、`5–8` 三个四步重叠段，分别注入停止梯度的 $Z^{(2\mathrm{s}),(0)}$、$\frac{1}{2}(Z^{(2\mathrm{s}),(0)}+Z^{(4\mathrm{s}),(0)})$、$Z^{(4\mathrm{s}),(0)}$ 以及 6 项先验概率和本段归一化几何，输出残差线性融合后合成修正候选 $G = C_{20}^{(1)} \in \mathbb{R}^{B \times 20 \times 8 \times 3}$。[条件与残差解码](../navsim/agents/dino_drift/drift_decoder/head.py#L82)
5. **第二次评分选优（Pass 2）**：同一个评估器重新评估 $C_{20}^{(1)}$，按 NAVSIM-v1 对数效用选出最终执行轨迹：
   $$i^* = \arg\max_i\; p_{\mathrm{NC},i}\,p_{\mathrm{DAC},i}\big(5p_{\mathrm{TTC},i} + 5p_{\mathrm{EP},i} + 2p_{\mathrm{Comfort},i}\big).$$
   标准部署仅需学生权重与当前帧传感器输入。[模型前向](../navsim/agents/dino_drift/dino_drift_model.py#L36) · [评分聚合公式](../navsim/agents/dino_drift/selector.py#L22)

### 2. 现状实现存在的核心断层

| 维度 | 现状实现（`244ef5e`）的具体问题 | 定稿方案的解决方式 |
|---|---|---|
| **正例池构造** | 按各向同性八点平均 XY 距离 `>= 0.25 m` 去重并以 `utility_softmax` 赋权，8 个正例槽位易被同车道的微小速度抖动占满，挤出变道等异构可行轨迹。[正样本筛选](../navsim/agents/dino_drift/targets.py#L51) | 改为**场景共享对称尺度距离**（横向半车宽 `0.9 m` + 纵向相对最大行程 `10%` 保底 `1.0 m`）去重，并对入选可行轨迹**均匀赋权（`uniform`）**。 |
| **`L_rec` 与 `L_repair`** | 无噪固定锚点绑死 GT 独占 `0.905` 权重，其余 19 模式多对一找最近支撑共分 `0.095`，允许有价值的可行教师轨迹 **0 模式覆盖**；`0.5 * L_repair` 在固定匹配下与 `L_rec` 单候选坐标梯度余弦恒为 `1.000` 且被 `/20` 稀释，属于同向冗余加权。[匹配与修复](../navsim/agents/dino_drift/drift_decoder/loss.py#L165) | **删除 `L_repair`**；复现 `ACDP` 主辅结构：**`(1-eps)` 主覆盖分量 `L_cover` 一对一匈牙利匹配 GT + $n$ 条可行轨迹**，**`eps` 未匹配分量按先验就近拉向合规安全支撑集**（不再盲目拉向单一 GT）。 |
| **WM 未来表征与动力学** | 1) `ego_status` 在 $Z^{(2\mathrm{s})}, Z^{(4\mathrm{s})}$ 算完后才相加，阶段一推演不知当前车速与加速度；<br>2) 阶段一含跨候选自注意力，导致单 GT 未来监督（$K=1$）与双遍推理（$K=20$）算子不一致；<br>3) 在线教师明明已算出 4 层 `SharedFuturePredictor` 的 256 维候选表征 `q`，却只截取 6 个标量蒸馏，丢弃了高维动作条件表征。[条件表征](../navsim/agents/dino_drift/selector.py#L117) · [教师打分](../navsim/agents/dino_drift/teacher_adapter.py#L93) | 1) 将 `ego_projection` 前移至阶段一入口；<br>2) 阶段一改为单候选独立场景 `Cross-Attn + FFN`，阶段二保留跨候选交互；<br>3) 零额外前向导出在线教师的 256 维 `q`，新增独立计权的**整轨候选表征蒸馏 `loss_latent_distill`**。 |
| **验证口径与加载兼容** | `validate_student_scores=False` 时训练与验证的同名损失组成不同；加载器仅剥离 `future_readout_2s`。 | 拆分并锁定训练/验证共享日志键的恒定数学定义；加载器自适应新旧阶段一结构并在部署时同步剥离双训练读出头。 |

---

## 二、最终定稿修改规范（数学定义与逐文件接口）

### 1. 定稿总损失函数

删除冗余的 $L_{\mathrm{repair}}$（默认 `repair_weight = 0.0`）。记各项为**未乘外层权重前**的损失，CRZR 完整训练目标为：

$$
L = 1.0\,L_{\mathrm{rec}} + 0.05\,L_{\mathrm{drift}} + 0.1\,L_{\mathrm{overlap}}
  + 1.0\,L_{\mathrm{quality}} + 0.5\,L_{\mathrm{rank}} + 1.0\,L_{\mathrm{future\_2s}} + 0.5\,L_{\mathrm{latent\_distill}}.
$$

其中 $L_{\mathrm{drift}}$（八步 XY 多温度吸引—排斥均值漂移场）、$L_{\mathrm{overlap}}$（相邻分段重叠步位姿 L1 一致性）以及 [head.py](../navsim/agents/dino_drift/drift_decoder/head.py#L82) 的 `_segment_condition` 条件拼接逻辑均保持现状不变，不引入多余改动。

---

### 2. 正例池对称物理尺度去重与均匀赋权（[targets.py](../navsim/agents/dino_drift/targets.py#L51)）

1. **基础合规筛选**：对缓存的 64 条教师原生轨迹 $T_b \in \mathbb{R}^{64 \times 8 \times 3}$ 及对应六项 logits，保持现有的运动学步长／速度变化检查与四项安全门控（`NC >= 0.90, DAC >= 0.90, DDC >= 0.85, TTC >= 0.80`），得到场景 $b$ 的合规掩码 $\mathrm{eligible}_{b,k}$。
2. **场景共享对称去重尺度**（保证严格对称度量 $d_{\mathrm{sym},b}(p, q) \equiv d_{\mathrm{sym},b}(q, p)$，消除比较顺序依赖）：
   在当前自车后轴坐标系（$x$ 纵向、$y$ 横向）中，计算单场景共享纵向尺度 $L_{x,b}$ 与横向半车宽尺度 $L_y$：
   $$
   L_{x,b} = \max\!\Big(d_{\mathrm{lon,min}},\; r_{\mathrm{lon}} \cdot \max\!\big(\|g_{b,\mathrm{gt},8,xy}\|_2,\; \max_{k:\,\mathrm{eligible}_{b,k}} \|T_{b,k,8,xy}\|_2\big)\Big), \qquad L_y = d_{\mathrm{lat}},
   $$
   默认参数：$d_{\mathrm{lat}} = 0.9\text{ m}$，$r_{\mathrm{lon}} = 0.10$，$d_{\mathrm{lon,min}} = 1.0\text{ m}$（当该场景无合规教师候选时，内层最大值仅取 $\|g_{b,\mathrm{gt},8,xy}\|_2$；若配置设 $d_{\mathrm{lat}} = 0$ 则回退原各向同性欧氏阈值 `min_pairwise_distance`）。定义对称归一化距离：
   $$
   d_{\mathrm{sym},b}(p, q) = \frac{1}{8}\sum_{t=1}^8 \sqrt{\left(\frac{p_{t,x} - q_{t,x}}{L_{x,b}}\right)^2 + \left(\frac{p_{t,y} - q_{t,y}}{L_y}\right)^2}.
   $$
3. **贪心挑选与等权质量分配**：按教师综合效用从高到低至多挑选 $n \le 8$ 条与 GT 及已选轨迹均满足 $d_{\mathrm{sym},b} \ge 1.0$ 的可行教师轨迹 $\{p_{b,1}, \dots, p_{b,n}\}$。默认采用 `positive_weight_mode = "uniform"`：当 $n \ge 1$ 时，$w_{b,0} = 0.6$（GT），$w_{b,1..n} = 0.4 / n$；当 $n = 0$ 时，$w_{b,0} = 1.0$。

---

### 3. `L_rec` 主辅覆盖重构：一对一主覆盖 + 未匹配就近安全归拢（[loss.py](../navsim/agents/dino_drift/drift_decoder/loss.py#L133)）

对齐 nuPlan `ACDP` 的主辅重建思想，将 $L_{\mathrm{rec}}$ 拆为**主覆盖分量 $L_{\mathrm{cover}}$（占 $1 - \varepsilon$）**与**未匹配弱约束分量 $L_{\mathrm{unmatched}}$（占小系数 $\varepsilon$，默认 $\varepsilon = \text{relaxed\_wta\_eps} = 0.05$）**，不依赖任何在线跨组效用搜索或角度／距离截断超参：

1. **主覆盖分量 $L_{\mathrm{cover}}$（权重 $1 - \varepsilon = 0.95$）**：
   设单条预测 $g$ 与目标 $p$ 的八步三维位姿平均 L1 误差为 $e_{\mathrm{pose}}(g, p) = \frac{1}{24}\|\Delta_{\mathrm{pose}}(g, p)\|_1$（航向差按 `atan2(sin, cos)` 包裹）。在 `torch.no_grad()` 下构造代价矩阵 $C_{b,m,p} = e_{\mathrm{pose}}(g_{b,m}, p_{b,p})$：
   - **GT 优先绑定**：分配 $\alpha(b, 0) = \arg\min_{m \in \{1..20\}} C_{b,m,0}$；
   - **$n$ 条可行轨迹一对一匈牙利匹配**：当 $n \ge 1$ 时，在剩余模式 $\{m \neq \alpha(b,0)\}$ 与有效可行轨迹 $\{1,\dots,n\}$ 之间，以 $w_{b,p} C_{b,m,p}$ 为代价调用 `scipy.optimize.linear_sum_assignment` 求解一对一不重叠指派 $\alpha(b, 1), \dots, \alpha(b, n)$，确保每条入选可行轨迹都有唯一专属生成轨迹负责监督：
     $$
     L_{\mathrm{cover}} = \frac{1}{B}\sum_{b=1}^B \sum_{p=0}^{n} w_{b,p}\, e_{\mathrm{pose}}\!\big(g_{b,\alpha(b,p)},\, p_{b,p}\big).
     $$

2. **未匹配轨迹分量 $L_{\mathrm{unmatched}}$（小系数 $\varepsilon = 0.05$，简单明了）**：
   记未被主覆盖占用的剩余 $20 - (1 + n)$ 个模式集合为 $\mathcal{U}_b = \{1,\dots,20\} \setminus \{\alpha(b,0),\dots,\alpha(b,n)\}$。
   - **优化原版“全部拉向单一 GT”的缺陷**：若将未匹配轨迹统一拉向 GT，不仅会把邻近其他可行车道（如左变道 $p_{b,1}$）的锚点横跨车道线硬扯向直行 GT，还浪费了已通过四项安全门控的可行轨迹集。
   - **定稿规则**：按当步先验 $c^{(0)}_{b,m}$ 的八步平均 XY 距离，**就近匹配可行安全轨迹集 $\mathcal{P}_{b,\mathrm{safe}}$**（当 $n \ge 1$ 时只取已通过安全门控的可行教师轨迹 $\{p_{b,1},\dots,p_{b,n}\}$；仅当 $n = 0$ 无可行教师轨迹时回退为 $\{\mathrm{GT}\}$）：
     $$
     p^*_{b,m} = \arg\min_{p \in \mathcal{P}_{b,\mathrm{safe}}} d_{\mathrm{XY}}\!\big(c^{(0)}_{b,m},\, p\big), \qquad L_{\mathrm{unmatched}} = \frac{1}{B}\sum_{b=1}^B \frac{1}{|\mathcal{U}_b|}\sum_{m \in \mathcal{U}_b} e_{\mathrm{pose}}\!\big(g_{b,m},\, p^*_{b,m}\big),
     $$
     $$
     L_{\mathrm{rec}} = \lambda_{\mathrm{rec}}\Big((1 - \varepsilon) L_{\mathrm{cover}} + \varepsilon L_{\mathrm{unmatched}}\Big).
     $$
   - **机制自洽性**：
     - 顺应各锚点原有车道意图并稳定未匹配轨迹的三维姿态（尤其航向 $\psi$），配合 `0.05 * L_drift` 的排斥力在各安全支撑周围自然撑开局部多样性包络；
     - 因 $\mathcal{P}_{b,\mathrm{safe}}$ 已在源头剔除碰撞、越界与低 TTC 轨迹，风险先验结合 Pass-1 WM 条件输入会自然向同走廊内提前减速或安全避让的可行轨迹收敛；
     - **训练与离线验证 100% 运行同一公式**，无需任何额外在线教师打分。

---

### 4. 在线教师表征导出与评估器（WM）升级（[teacher_adapter.py](../navsim/agents/dino_drift/teacher_adapter.py#L93) · [selector.py](../navsim/agents/dino_drift/selector.py#L66)）

1. **零额外算力导出教师 256 维候选表征**：
   - 在 `ReferencePlanner.score(poses, scene, ego, return_latent=False)` 中，`q = self.future_predictor.out_norm(self.future_predictor.predictor(q, scene))`（`[B, K, 256]`）本来就是每次打分的必经中间张量（融合了上游 `+2 s` 真实视觉任务与反事实风险轨迹库 `clover_pack` 的整轨动作条件表征）。
   - `TeacherAdapter.label` 在线为学生 `prior_candidates`（20 条）和 `candidates`（20 条）评分时，顺带返回 `prior_teacher_latent` 与 `student_teacher_latent`（`[B, 20, 256]`）。离线缓存 `dino_drift_teacher_w4s_v1.gz` 的键值结构保持零改动。

2. **阶段一单候选独立编码 + 显式前移 `ego_status`，阶段二保留组内交互**：
   - **显式注入当前自车初态**：将 `ego_emb = self.ego_projection(ego_status)[:, None]` 前移至阶段一查询入口：$Q^{(1)} = \mathrm{MLP}_1(\mathrm{vec}(\mathrm{sg}(C_{1:4}))) + \mathrm{ego\_emb}$，使阶段一两秒表征 $Z^{(2\mathrm{s})}$ 与阶段二四秒表征 $Z^{(4\mathrm{s})}$ 均明确感知当前车速、加速度与导航指令（默认保持单帧 `full_history_status = False`，四帧历史仅作为独立可选配置开关）。
   - **阶段一去跨候选耦合**：将阶段一（`0.5–2.0 s`）由含跨候选 `self_attn` 的 `TransformerDecoderLayer` 替换为单候选独立 Pre-LN `CrossAttention + FFN`，使单条候选的 $Z^{(2\mathrm{s})}_{b,m}$ 不随陪同候选变化，彻底消除 `loss_future_2s`（$K=1$）与推理（$K=20$）的算子差异；`loss_on_gt_future` 在 `torch.no_grad()` 下同步传入停止梯度的 `ego_emb` 与 `memory`。
   - **阶段二保留组交互**：阶段二（`2.5–4.0 s`）保留 `nn.TransformerDecoderLayer`（含跨候选 `self_attn`），适配冻结教师含组内交互的六项评分蒸馏 `L_quality` 与最终候选组内排序损失 `L_rank`（默认保持 `rank_temperature = 1.0`）。

3. **整轨候选表征蒸馏 `loss_latent_distill`（与 `loss_future_2s` 独立命名计权）**：
   - 当 `latent_distill_weight > 0` 时，在 `TrajectoryQualitySelector` 中实例化**仅训练期存在**的无偏置线性读出头 $R_{\mathrm{lat}}: \mathbb{R}^{256} \to \mathbb{R}^{256}$（`self.latent_readout = nn.Linear(hidden_dim, 256, bias=False)`），在 FP32 下对先验组 $(0)$ 与最终候选组 $(1)$ 的 $Z^{(4\mathrm{s})}$ 计算余弦蒸馏损失：
     $$
     L_{\mathrm{latent\_distill}} = \frac{1}{2}\sum_{g \in \{(0),(1)\}} \frac{1}{B M}\sum_{b=1}^B \sum_{m=1}^M \left(1 - \frac{\langle R_{\mathrm{lat}}(Z^{(4\mathrm{s}),g}_{b,m}),\, \mathrm{sg}(q^{\mathrm{T},g}_{b,m})\rangle}{\max\!\big(\|R_{\mathrm{lat}}(Z^{(4\mathrm{s}),g}_{b,m})\|_2\,\|\mathrm{sg}(q^{\mathrm{T},g}_{b,m})\|_2,\, 10^{-8}\big)}\right).
     $$
   - 该项直接更新评估器两阶段主干、读出头 $R_{\mathrm{lat}}$ 及共享视觉可训参数，使 Pass-1 送入生成器的条件隐状态与 Pass-2 选轨隐状态同步承接教师的高维动作条件表征。

---

### 5. 训练／验证口径对齐与 Checkpoint 部署兼容（[dino_drift_model.py](../navsim/agents/dino_drift/dino_drift_model.py#L71) · [dino_drift_agent.py](../navsim/agents/dino_drift/dino_drift_agent.py#L82)）

1. **训练与验证日志键语义恒定**：
   - 训练与默认离线验证（`validate_student_scores = False`）**始终同公式计算并记录**：`loss_rec`（同时记录分项 `loss_rec_cover`、`loss_rec_unmatched`）、`loss_drift`、`loss_consistency`、`quality_native`、`loss_future_2s` 以及 `oracle_ade`、`selected_ade` 等几何诊断指标；
   - 仅当 `online_student == True`（训练期，或显式开启 `validate_student_scores = True` 的在线验证期）时，额外计算并汇入总损失：`quality_prior`、`quality_student`、`loss_rank`、`loss_latent_distill`。离线验证不读取任何在线专属字典键，且所有共享日志指标在训练与验证中定义 100% 一致。

2. **旧权重兼容与双训练读出头自动剥离**：
   - 在 `DinoDriftAgent._load_checkpoint` 中，通过检查 `state_dict` 是否包含旧版阶段一自注意力键 `"selector.scene_attention.0.self_attn.in_proj_weight"` 自动选择旧版或新版阶段一结构，并通过 `selector.ego_projection.weight.shape[1]`（`11` 或 `44`）自动对齐 `full_history_status`，确保历史 checkpoint 与新训练 checkpoint 均可 `strict=True` 加载；
   - 在非续训的评估与部署加载（`resume = False`）时，将 `("selector.future_readout_2s.weight", "selector.future_readout_2s.bias")` 与 `("selector.latent_readout.weight",)` 统一从模型权重及 `ema_state_dict` 中同步剥离，保持部署态零冗余参数。

---

## 三、改动文件清单与后续实验归因口径

| 文件路径 | 核心修改摘要 |
|---|---|
| [dino_drift_config.py](../navsim/agents/dino_drift/dino_drift_config.py) · [dino_drift_agent.yaml](../navsim/planning/script/config/common/agent/dino_drift_agent.yaml) | 默认设 `repair_weight=0.0`、`positive_weight_mode="uniform"`；新增对称去重参数（`dedup_lat_scale=0.9, dedup_lon_ratio=0.10, dedup_lon_min=1.0`）、`relaxed_wta_eps=0.05` 与 `latent_distill_weight=0.5`。 |
| [targets.py](../navsim/agents/dino_drift/targets.py) | `teacher_positive_bank` 改用场景共享对称尺度距离 $d_{\mathrm{sym},b} \ge 1.0$ 去重。 |
| [drift_decoder/loss.py](../navsim/agents/dino_drift/drift_decoder/loss.py) | 移除 `loss_repair`；`matched_trajectory_loss` 实现 `(1-eps) * L_cover`（GT + $n$ 条可行轨迹一对一匈牙利匹配）+ `eps * L_unmatched`（未匹配轨迹按先验就近拉向 $\mathcal{P}_{b,\mathrm{safe}}$）。 |
| [teacher_adapter.py](../navsim/agents/dino_drift/teacher_adapter.py) | `ReferencePlanner.score` 支持 `return_latent=True`；在线评估学生先验与最终候选时顺带返回 `prior_teacher_latent` 与 `student_teacher_latent`。 |
| [selector.py](../navsim/agents/dino_drift/selector.py) | 阶段一改为单候选独立 `CrossAttention + FFN` 并在入口显式注入 `ego_projection`；新增训练专用头 `latent_readout` 与 `loss_on_teacher_latents`。 |
| [dino_drift_model.py](../navsim/agents/dino_drift/dino_drift_model.py) · [run_dino_drift_training.sh](../scripts/training/run_dino_drift_training.sh) | 串联新版 `L_rec` 与 `loss_latent_distill`，对齐训练／离线验证日志键与启动脚本参数。 |
| [dino_drift_agent.py](../navsim/agents/dino_drift/dino_drift_agent.py) | `_load_checkpoint` 自适应新旧阶段一结构与 `ego` 维度，部署时同步剥离 `future_readout_2s` 与 `latent_readout`。 |

**实验验收与归因指标**（依托现有 [pdm_score.py](../navsim/evaluate/pdm_score.py#L83) 逐候选评测接口）：
1. **生成与选轨解耦评估**：在同一 `navtest`（零交集 136 个 log）上同时记录 **先验 Oracle PDMS**（起点）、**修正后 Oracle PDMS**（生成上限）与 **学生自选 Selected PDMS**（最终决策表现，差值反映选轨损失）。
2. **多模态覆盖与第一次评分归因**：统计场景内各可行支撑到最近生成候选的八步 XY 距离（检验一对一 `L_cover` 的覆盖改善）；对训好模型做场景内前置评分条件打乱／屏蔽检查，独立量化 Pass-1 WM 条件对风险修正的真实贡献。
