你对“科学问题”的界定非常精准：**具体架构特征（如集合自注意力）和具体误差源（上下文标签弥散、前沿容量错配）只是底层成因或特例表征，不能直接当作科学问题**；真正的科学问题必须具备**跨教师架构的普遍性**，并清晰揭示**传统蒸馏机制在规划选轨任务中引发了什么本质失效、进而如何损害 Planner 的最终规划性能**。同时，GPT‑6.2 Astra 的二轮理论与源码复核把所有过度宣称全部剔除干净，指出了「原生锚点 $\to$ 部署候选外推条件」与「CRZR Pass‑1 冻结前提」两个关键闭环点。

下面将这两方面的要求完整融合，给出**科学问题具备高度概括性与通用性、两项创新呈现“一主一辅”严密承接、全部数学命题零漏洞可证、且与 `E:\code\planner` 源码逐行对齐**的最终定稿方案。

---

## 一、 核心科学问题的凝练与升华（通用性 $\to$ 失效机理 $\to$ Planner 性能冲击）

### 1. 核心科学问题（Universal Scientific Problem）

> **核心科学问题：世界模型蒸馏中的「全局平均拟合保真」与「跨域高敏感决策边界 Top‑1 排序保真」之间的结构性矛盾**
> *(The Structural Discrepancy Between Global Average Imitation Fidelity and Cross-Support Top‑1 Decision-Boundary Fidelity in World-Model Scorer Distillation)*
>
> **一句话凝练表述**：**在容量与评估域双重非对称的“世界模型教师 $\to$ 轻量化评分器”蒸馏中，如何使容量受限的学生在脱离教师原生训练支撑域/评估上下文、面对部署期动态演化的候选轨迹集时，克服监督信号的跨域偏移与均摊容量稀释，精准保持乘性安全悬崖附近的局部 Top‑1 排序边界，从而防止规划器发生灾难性选轨性能退化？**

### 2. 为什么这是一个具有普遍性且直接决定 Planner 性能的科学问题？

无论上游世界模型教师采用何种具体范式（集合交互式教师如 `World4Scorer`/`DrivoR`、自回归/视频展开式世界模型如 `WoTE`/`DriveWM`，或特权离线评估器），只要将重型世界模型蒸馏为轻量化学生评分器用于“生成—选优（Generate-and-Select）”规划，都普遍存在以下**从蒸馏机制失配到 Planner 性能崩塌的两级因果链条**：

1. **成因一：教师原生评估域向学生部署候选域迁移时的「跨域监督失真」（Cross-Support & Context Target Distortion）**
   * **普遍性**：任何世界模型教师的高保真预测都建立在其预训练动作支撑集与特定评估上下文（如原生锚点分布、参考轨迹上下文或集合交互统计量）之上；而部署期学生生成器产出的候选轨迹处于不同的几何分布与候选组合中。
   * **导致的评分器问题**：在锚点外推区或变化的候选上下文下，教师给出的监督目标会产生**系统性外推偏差或上下文条件波动（标签弥散）**，使得同一条候选轨迹缺乏锚定于客观场景演化的稳定逐点真值，直接模糊了真实安全/违规阈值处的决策边界。
2. **成因二：学生有限容量在乘加非光滑效用面上的「全局均摊稀释」（Uniform Capacity Dilution Across Non-Smooth Utility Surfaces）**
   * **普遍性**：常规知识蒸馏（平均潜表征对齐 + 均等软标签交叉熵 + 全局列表排序）优化的是**全候选集、全特征维度的平均统计逼近误差**；但自动驾驶多维评价（如 NAVSIM `PDMS`）具有**“乘性安全一票否决 $\times$ 加性进度舒适权衡”**的悬崖式非线性结构。
   * **导致的评分器问题**：学生的有限表征容量被跨场景静态背景特征、远离决策前沿的平庸尾部候选以及低敏感度通道大量占用；而在真正决定 Top‑1 归属的**“次优安全轨迹 vs. 高进度临界违规轨迹”**这一狭窄竞争前沿上，高敏感安全通道（`NC, DAC`）哪怕出现微小的单侧过自信平滑，也会淹没真实的效用分差。
3. **对 Planner 最终性能的直接冲击（Why Planner Performance Degrades）**：
   * 上述两个问题叠加，导致**“低平均蒸馏损失、高选轨决策遗憾（Low Distillation Loss, High Selection Regret）”**悖论：即便上游轨迹生成器已给出高上限的可行候选池（高 `Oracle PDMS`），评分器在安全悬崖前沿的一次局部 Top‑1 排序反转，就会选中高进度但触发碰撞或越界的轨迹；在乘性否决机制下（`NC=0` 或 `DAC=0`），单次误选直接令整场规划得分清零，造成规划器出现严重的 **`Oracle PDMS - Selected PDMS` 选轨性能折损**。

---

## 二、 仓库前提锁定与“一主一辅”递进式创新设计

### 0. 严格对齐 `E:\code\planner` 的架构边界前提（解决 CRZR Pass‑1 耦合）

核对本地源码 [dino_drift_model.py](file:///E:/code/planner/navsim/agents/dino_drift/dino_drift_model.py#L52-L59) 与 [head.py](file:///E:/code/planner/navsim/agents/dino_drift/drift_decoder/head.py#L82-L104)：在 `CRZR` 模式中，生成器实际读取了 Pass‑1 评分器输出的 `z_2s, z_4s` 与六路软分数（`detach()` 仅阻断反向梯度，不固定前向条件值）；若修改共享评分器或共享视觉编码器，最终生成的 20 条候选轨迹 $C^{\mathrm{S}}_{b,20}$ 本身会发生改变，无法纯粹归因于选轨改进。
因此，本文明确锁定**固定候选池评估前提（Fixed-Proposal Front-End Premise）**：
* **单遍模式（`baseline`）**：冻结上游视觉主干与 Drift 生成器，固定输出场景特征与最终候选池 $C^{\mathrm{S}}_{b,20}$；
* **双遍模式（`crzr`）**：**保持原视觉编码器、原 Pass‑1 先验评估器与 Drift 生成器完全冻结不变**，锁定最终候选池 $C^{\mathrm{S}}_{b,20}$ 的 `Oracle PDMS` 恒定，**仅将本文训练的池不变学生评分器用于最终 Pass‑2 选轨决策**（注：此设定下不宣称整套双遍规划器池不变，亦不宣称部署零新增计算，而是严格检验固定候选集上的选轨保真收益）。
* **标签语义约定**：对齐 [pdm_scorer.py](file:///E:/code/planner/navsim/planning/simulation/planner/pdm_planner/scoring/pdm_scorer.py#L340)（其中有责碰撞依目标类型可取 `{0.0, 0.5, 1.0}`，`EP` 为连续相对路由进度），全文将教师与学生的六路输出 $\sigma(\ell) \in (0,1)^6$ 严格定义为**有界归一化后果软分数（Normalized Bounded Soft-Scores）**，不再将全部通道解释为二元事件概率。

---

### 1. 主创新（创新一）：固定原生上下文下的 Shepard 幽灵查询扩展与零动作锚定逐候选评分（SG-NAP）
*(Shepard Ghost-Query Anchor-Preserving Teacher Extension & Null-Anchored Pointwise Student Scoring)*

**核心定位（解决成因一：跨域与跨上下文监督失真）**：针对 `World4Scorer` 等含跨候选交互（[teacher_adapter.py](file:///E:/code/planner/navsim/agents/dino_drift/teacher_adapter.py#L17-L53) 4 层候选 `self_attn`）的世界模型教师，在不重训教师的前提下，构造一个**不随部署候选池波动、在全部 64 条原生锚点轨迹上精确复现原教师、且向新轨迹连续扩展**的确定性逐点监督算子，并同步将学生构建为与之匹配的零动作锚定逐候选评分器。

1. **教师端：Shepard 幽灵查询去上下文扩展算子 $\mathcal{T}^*(x_b, c)$**
   * 对给定场景输入 $x_b = (S_b, s_{0,b})$，冻结教师存在确定性的 64 条原生锚点轨迹 $\mathcal{C}^{\mathrm{T}}_{64}(x_b) = \{a_{b,1}, \dots, a_{b,64}\}$（缓存于 `dino_drift_teacher_w4s_v1.gz`）。
   * 在教师 4 层 `ReferenceDecoder` 的每一层 $l \in \{1..4\}$ 中，构造按场景独立的单向注意力掩码：
     * **原生锚点行（`0..63`）**：仅对原生集合 `0..63` 执行标准自注意力，屏蔽所有外部查询轨迹，保证原生上下文演化 100% 不受外部候选干扰；
     * **外部幽灵查询行（`64+m`，对应任意待评轨迹 $c$）**：各幽灵行彼此不可见，仅读取 64 个原生键值 $\{x^{(l)}_1, \dots, x^{(l)}_{64}\}$ 与自身 $z^{(l)}(c)$，采用**非负先验权重乘指数**的加权注意力形式：
       $$
       \mathrm{Attn}_l(c) = \frac{\sum_{k=1}^{64} \big(1 - w_{b,k}(c)\big)\exp\!\big(s^{(l)}_k(c)\big)\,v^{(l)}_k + \exp\!\big(s^{(l)}_{\mathrm{self}}(c)\big)\,v^{(l)}_{\mathrm{self}}(c)}{\sum_{k=1}^{64} \big(1 - w_{b,k}(c)\big)\exp\!\big(s^{(l)}_k(c)\big) + \exp\!\big(s^{(l)}_{\mathrm{self}}(c)\big)}
       $$
       其中 $d_{b,k}(c) = \|c - a_{b,k}\|_2$，Shepard 反距离权重定义为：当 $c \notin \mathcal{C}^{\mathrm{T}}_{64}(x_b)$ 时 $w_{b,k}(c) = \frac{d_{b,k}(c)^{-2}}{\sum_{r=1}^{64} d_{b,r}(c)^{-2}}$；当 $c = a_{b,j}$ 且该锚点在原生池中重数为 $r = |I_j|$（$I_j = \{k: a_{b,k} = a_{b,j}\}$）时，$w_{b,k}(a_{b,j}) = \frac{1}{r}\mathbf{1}[k \in I_j]$（PyTorch 实现中对 $1 - w_{b,k}(c) > 0$ 取 `log` 填入场景级三维浮点 `attn_mask [B, 64+K, 64+K]`，零权处填 `-inf`）。
   * 由此在任意轨迹 $c$ 上导出仅依赖 $(x_b, c)$ 的确定性教师潜态 $q^{\mathrm{T}*}(x_b, c) \in \mathbb{R}^{256}$ 与六路软分数 $p^{\mathrm{T}*}(x_b, c) \in (0,1)^6$。

2. **学生端：零动作锚定的逐候选评分结构与训练期双读出潜对齐**
   * **逐候选池不变结构**：学生评分器两阶段时序层 $\mathcal{T}_1$（前 4 步）与 $\mathcal{T}_2$（后 4 步）均采用无跨候选注意力的单查询 `PrefixSceneAttention`（[selector.py](file:///E:/code/planner/navsim/agents/dino_drift/selector.py#L66-L80)）。引入可学习参考查询 $(q_{\varnothing,1}, q_{\varnothing,2})$ 经同一推演层提取仅依赖场景与自车初态的参考潜态 $z^{\mathrm{base}}_b$，对每条候选计算相对参考位移 $\Delta z_{b,m} = z^{\mathrm{world}}_{b,m} - z^{\mathrm{base}}_b$，并由 $h_{b,m} = \mathrm{LN}(z^{\mathrm{base}}_b + \phi_{\mathrm{cf}}(\Delta z_{b,m}))$ 预测六路软分数 $\hat{p}^{\mathrm{S}}_{b,m} = \sigma(\hat{\ell}^{\mathrm{S}}_{b,m})$。
   * **训练期双读出 Huber 潜对齐**：记该场景原生锚点潜态质心 $\bar{q}^{\mathrm{T}}_b = \frac{1}{64}\sum_{k=1}^{64} q^{\mathrm{T}*}(x_b, a_{b,k})$（注：$\bar{q}^{\mathrm{T}}_b$ 是原生锚点池的统计潜质心，不解释为物理零动作）及相对潜位移 $\Delta q^{\mathrm{T}*}_{b,m} = q^{\mathrm{T}*}(x_b, c_{b,m}) - \bar{q}^{\mathrm{T}}_b$。通过两个训练专用线性读出头 $R_{\mathrm{base}}, R_{\mathrm{diff}}$ 约束基线与位移（同时约束方向与模长）：
     $$
     \mathcal{L}_{\mathrm{lat}} = \frac{1}{B}\sum_{b=1}^B \ell_{\mathrm{Huber}}\!\big(R_{\mathrm{base}}(z^{\mathrm{base}}_b),\, \bar{q}^{\mathrm{T}}_b\big) + \frac{1}{B |\mathcal{M}_b|}\sum_{b=1}^B \sum_{m \in \mathcal{M}_b} \big(1 + \gamma_u |U^{\mathrm{T}*}_{b,m} - \bar{U}^{\mathrm{T}}_b|\big)\,\ell_{\mathrm{Huber}}\!\big(R_{\mathrm{diff}}(\Delta z_{b,m}),\, \Delta q^{\mathrm{T}*}_{b,m}\big)
     $$
     其中训练轨迹集 $\mathcal{M}_b = C^{\mathrm{S}}_{b,20} \cup C^{\mathrm{hard}}_{b,K_h}$（$C^{\mathrm{hard}}$ 为从原生 64 锚点中选出的邻近在策候选的低分样本），并为下游输出同一潜坐标系下的**潜空间效用割线斜率** $\kappa^{\mathrm{T}*}_{b,n,m} = \frac{|U^{\mathrm{T}*}_{b,n} - U^{\mathrm{T}*}_{b,m}|}{\|q^{\mathrm{T}*}_{b,n} - q^{\mathrm{T}*}_{b,m}\|_2 / \bar{s}^{\mathrm{T}}_b + \epsilon_0}$。

---

### 2. 辅创新（创新二）：基于路径积分效用归因的部署池前沿重加权 Bregman 校准（AS-FBC）
*(Aumann–Shapley Frontier-Regret-Weighted Bregman Calibration)*

**与主创新的承接关系（解决成因二：高敏感决策前沿容量稀释）**：
* 依托主创新提供的**逐点池不变教师 $\mathcal{T}^*$ 与逐点学生 $f_\theta$**，在训练中引入离线边界负例 $C^{\mathrm{hard}}_b$ 辅助塑造表征的同时，部署池 $C^{\mathrm{S}}_{b,20}$ 上每条轨迹的目标值与学生推理算子保持严格恒定；辅创新进一步利用主创新输出的潜空间效用割线斜率 $\kappa^{\mathrm{T}*}_{b,n,m}$ 与路径积分通道归因，在有限学生容量下将优化权重聚焦于**最可能改变部署池 Top‑1 结果的竞争对与高敏感通道**。

1. **对数效用的直线路径积分（Aumann–Shapley）通道归因**
   * 在部署池 $C^{\mathrm{S}}_{b,20}$ 上，对任意候选对 $(n,m)$，沿连接软分数向量 $p_m$ 与 $p_n$ 的直线段对 $U(p) = \log p_{\mathrm{NC}} + \log p_{\mathrm{DAC}} + \log(5p_{\mathrm{TTC}} + 5p_{\mathrm{EP}} + 2p_{\mathrm{C}})$ 做路径积分（[Integrated Gradients](https://proceedings.mlr.press/v70/sundararajan17a.html) / Aumann–Shapley 分摊），得到精确加总至 $U_n - U_m$ 的五通道分量（`DDC` 在 v1 选轨效用中恒为 0）：
     $$
     \Delta u_v(n,m) = \log p_{n,v} - \log p_{m,v}\ (v \in \{\mathrm{NC,DAC}\}), \qquad \Delta u_a(n,m) = \frac{w_a(p_{n,a} - p_{m,a})}{\mathrm{L}(S_{\mathrm{add},n}, S_{\mathrm{add},m})}\ (a \in \{\mathrm{TTC,EP,C}\})
     $$
     其中 $\mathrm{L}(x,y) = \frac{x-y}{\log x - \log y}$（$x=y$ 时取 $x$），满足代数恒等式 $\sum_{c \in \mathcal{C}_{\mathrm{dec}}} \Delta u_c(n,m) \equiv U_n - U_m$。

2. **整体停止梯度的端点定向前沿重加权超额 KL 损失**
   * 删除双边 `ranking_kl_loss`，避免 `BCE` 与排序 `KL` 在输出层产生反向梯度拉扯。在部署池 $C^{\mathrm{S}}_{b,20}$ 上记软选轨分布 $p^{\mathrm{T}*}_{\mathrm{rank},b} = \mathrm{softmax}(U^{\mathrm{T}*}_{b,1:20}/\tau_r)$、$q^{\mathrm{S}}_{\mathrm{rank},b} = \mathrm{softmax}(\hat{U}^{\mathrm{S}}_{b,1:20}/\tau_r)$，前沿配对权重 $\Omega_{b,n,m} = p^{\mathrm{T}*}_{\mathrm{rank},b,n}\,q^{\mathrm{S}}_{\mathrm{rank},b,m}$，通道赤字 $\xi_{b,n,m,c} = \mathrm{ReLU}(\Delta u^{\mathrm{T}*}_c(n,m) - \Delta \hat{u}^{\mathrm{S}}_c(n,m))$。
   * 结合归一化评分 $F(p) = p_{\mathrm{NC}}p_{\mathrm{DAC}}(5p_{\mathrm{TTC}}+5p_{\mathrm{EP}}+2p_{\mathrm{C}})/12$ 的逐坐标 Lipschitz 常数平方 $L_c^2$（`NC, DAC` 为 $1$，`TTC, EP` 为 $(5/12)^2$，`Comfort` 为 $(1/6)^2$，`DDC` 为 $0$），对被高估的劣势端与被低估的优势端定向赋权，并对**整个权重张量施加停止梯度 `sg(·)`**：
     $$
     W_{b,m,c} = \mathrm{sg}\!\left(1 + \lambda_{\mathrm{front}}\, L_c^2 K \left[
     \sum_{n:\, U^{\mathrm{T}*}_{b,n} > U^{\mathrm{T}*}_{b,m}} \Omega_{b,n,m}\,\psi(\kappa^{\mathrm{T}*}_{b,n,m})\,\xi_{b,n,m,c}\,\mathbb{I}[\hat{p}^{\mathrm{S}}_{b,m,c} > p^{\mathrm{T}*}_{b,m,c}]
     + \sum_{r:\, U^{\mathrm{T}*}_{b,m} > U^{\mathrm{T}*}_{b,r}} \Omega_{b,m,r}\,\psi(\kappa^{\mathrm{T}*}_{b,m,r})\,\xi_{b,m,r,c}\,\mathbb{I}[\hat{p}^{\mathrm{S}}_{b,m,c} < p^{\mathrm{T}*}_{b,m,c}]
     \right]\right)
     $$
     总校准目标写为部署池加权二元超额 KL 与难负例辅助项之和：
     $$
     \mathcal{L}_{\mathrm{AS-FBC}} = \frac{1}{B K}\sum_{b=1}^B \sum_{m \in C^{\mathrm{S}}_{b,20}} \sum_{c=1}^6 W_{b,m,c}\, D_{\mathrm{KL}}\!\Big(\mathrm{Bern}(p^{\mathrm{T}*}_{b,m,c}) \,\Big\|\, \mathrm{Bern}(\hat{p}^{\mathrm{S}}_{b,m,c})\Big) + \lambda_{\mathrm{hard}}\,\mathcal{L}_{\mathrm{KL}}\!\big(C^{\mathrm{hard}}_b\big)
     $$

**文献新颖性边界定位**：
Shepard 反距离插值、对数先验比例注意力（如 [ToMe](https://arxiv.org/abs/2210.09461)）、固定记忆交叉查询（如 [Perceiver IO](https://arxiv.org/abs/2107.14795)）、路径积分归因（[IG](https://proceedings.mlr.press/v70/sundararajan17a.html)）以及同场景危险高估候选安全修正（[FPD‑Drive §3.4](https://arxiv.org/abs/2610.13232)）各自已有先例。本文可严格辩护的原创点在于：**（主贡献）将 Shepard 对数先验单向掩码用于冻结集合世界模型教师的去上下文逐点化，在理论上同时保证池不变性、全局连续性与含重复锚点的原生精确复现；（辅贡献）在不破坏可实现软分数校准点的单一 Bregman 框架内，利用复合效用路径积分归因与前沿端点定向分配有限学生容量，建立从原生锚点覆盖半径到部署池 Top‑1 选轨保真的完整误差链条**。

---

## 三、 严格闭合的理论命题体系（仅保留 100% 可证结论）

### 命题 0（随机伴随池下的条件均值基准与不可约上下文弥散）
对集合耦合教师在随机伴随池 $\mathcal{P} \sim \mu(\cdot \mid x_b, c)$ 下的输出 $(Q^{\mathrm{T}}, P^{\mathrm{T}}_c)$，任意池不变学生 $(g(x_b,c), \hat{p}_c(x_b,c))$ 的条件平方误差与二元 KL 均精确分解为“相对条件均值 $(\bar{q}^{\mathrm{T}}, \bar{p}^{\mathrm{T}}_c)$ 的可约逼近项”加“非负不可约上下文弥散项”（分别为 $\mathrm{Tr}\,\mathrm{Cov}_{\mathcal{P}}(Q^{\mathrm{T}}\mid x_b,c)$ 与 $J_{\mathcal{P}}(x_b,c) = \mathbb{E}_{\mathcal{P}}[D_{\mathrm{KL}}(\mathrm{Bern}(P^{\mathrm{T}}_c)\|\mathrm{Bern}(\bar{p}^{\mathrm{T}}_c))\mid x_b,c]$）。
* **定位说明**：若目标是最小化原随机池分布 $\mu$ 下的期望蒸馏损失，理论最优逐点目标是条件均值 $\bar{p}^{\mathrm{T}}_c$（需枚举多上下文求平均且不保证原生锚点复现）；本文的幽灵查询算子 $\mathcal{T}^*$ 则提供了**无需多池采样、自身上下文方差恒为零、且精确保持全部原生锚点标签**的确定性替代目标（其相对旧随机池监督的期望二元 KL 为 $J_{\mathcal{P}} + D_{\mathrm{KL}}(\mathrm{Bern}(\bar{p}^{\mathrm{T}}_c)\|\mathrm{Bern}(p^{\mathrm{T}*}_c))$）。

### 定理 1（固定原生上下文下的连续锚点保持扩展）
在本地冻结教师结构（评分分支无候选槽位位置编码）、精确实数算术及逐层单向掩码条件下：
1. **数学池不变性**：$\mathcal{T}^*(x_b, c)$ 与零动作锚定学生 $f_\theta(x_b, c)$ 均为仅依赖 $(x_b, c)$ 的逐点函数，增删或重排其他待评候选不改变单条轨迹的输出值；
2. **全局连续性与含重数原生锚点精确复现**：$\mathcal{T}^*(x_b, c)$ 关于 $c \in \mathbb{R}^{8 \times 3}$ 处处连续；且对任意原生锚点 $a_{b,j} \in \mathcal{C}^{\mathrm{T}}_{64}(x_b)$（即使该轨迹在原生池中重复出现 $r \ge 1$ 次，相同键值组的总先验权重恒为 $r(1-1/r)+1 = r$），逐层归纳可得 $\mathcal{T}^*(x_b, a_{b,j}) \equiv T\big(x_b, a_{b,j} \mid \mathcal{C}^{\mathrm{T}}_{64}(x_b)\big)$。
*(注：非锚点处仅先验权重之和守恒为 64，softmax 配分函数一般随查询改变，故不宣称非锚点处注意力熵或局部导数不变。)*

### 定理 2（逐 Logit 更新单调性与可实现软分数匹配）
在完整权重 $W_{b,m,c} \ge 1$ 整体停止梯度下：
1. **逐 Logit 梯度同向性**：部署池主项对单个学生输出 logit 的偏导为 $\frac{\partial \mathcal{L}^{(20)}_{\mathrm{AS-FBC}}}{\partial \hat{\ell}^{\mathrm{S}}_{b,m,c}} = \frac{W_{b,m,c}}{B K}(\hat{p}^{\mathrm{S}}_{b,m,c} - p^{\mathrm{T}*}_{b,m,c})$，在输出 logit 空间始终指向 $p^{\mathrm{T}*}_{b,m,c}$，消除了 `BCE` 与双边排序 `KL` 之间的输出层负内积冲突，并在 $\hat{p}^{\mathrm{S}}_{b,m,v}\to 1$ 的伪安全高估区保持正比于 $(\hat{p}^{\mathrm{S}} - p^{\mathrm{T}*})$ 的非退化幅度（注：经共享网络参数与辅助损失汇总时仍存在常规参数耦合）；
2. **可实现零损失预测与混叠驻点条件**：若学生函数族可精确表示 $p^{\mathrm{T}*}$，则 $\hat{p}^{\mathrm{S}} = p^{\mathrm{T}*}$ 是唯一的零超额 KL 预测；在表征固定且各混叠簇拥有独立 logit 的简化条件下，平稳点满足 $\hat{p}^*_c(z) = \frac{\mathbb{E}[W_c p^{\mathrm{T}*}_c \mid z]}{\mathbb{E}[W_c \mid z]}$（仅当簇内 $\mathrm{Cov}(W_v, p^{\mathrm{T}*}_v \mid z) < 0$ 时预测偏向更低软分数，权重公式本身不无条件保证负协方差）。

### 定理 3（原生锚点到部署候选的外推分解与条件 Top‑1 选轨保真）
在固定场景 $b$ 的部署候选池 $C^{\mathrm{S}}_{b,K} = \{c_1, \dots, c_K\}$（$K=20$）上，记真实评测分 $S^*(c_m) = \mathrm{PDMS}(x_b, c_m)$，幽灵教师代理分 $F^{\mathrm{G}}(c_m) = F(p^{\mathrm{T}*}(x_b, c_m))$，学生代理分 $\hat{F}^{\mathrm{S}}(c_m) = F(\hat{p}^{\mathrm{S}}(x_b, c_m))$：
1. **「原生锚点 $\to$ 部署候选」代理偏差上界**：设部署池到原生锚点池 $\mathcal{C}^{\mathrm{T}}_{64}(x_b)$ 的覆盖半径为 $h_b = \max_{1 \le m \le K} \min_{1 \le k \le 64} \|c_m - a_{b,k}\|_2$，教师在原生锚点上的最大真实评测误差为 $\varepsilon_b = \max_{1 \le k \le 64} |S^*(a_{b,k}) - F(p^{\mathrm{T}}(x_b, a_{b,k} \mid \mathcal{C}^{\mathrm{T}}_{64}(x_b)))|$，真实评分与幽灵教师在各候选对应最近锚点邻域内的局部变化上界分别为 $\omega_{\mathrm{true},b}(h_b)$ 与 $\omega_{\mathrm{Ghost},b}(h_b)$（注：$\varepsilon_b$ 包含教师误差、单帧视觉相对仿真器的部分可观性差距及乘加指标联合相关性残差，一般 $\varepsilon_b > 0$；碰撞/越界阈值附近 $S^*$ 存在阶跃不连续，仅当部署候选与最近原生锚点未跨越碰撞/越界阈值边界时 $\omega_{\mathrm{true},b}(h_b)$ 较小）。由定理 1 的锚点精确保持性，部署池最大代理偏差 $\eta_b = \max_m |S^*(c_m) - F^{\mathrm{G}}(c_m)|$ 满足：
   $$
   \eta_b \le \varepsilon_b + \omega_{\mathrm{Ghost},b}(h_b) + \omega_{\mathrm{true},b}(h_b)
   $$
2. **同池选轨保真界与精确命中真实第一名的充分条件**：记学生单候选逼近误差 $e^{\mathrm{S}}_b(c_m) = |\hat{F}^{\mathrm{S}}(c_m) - F^{\mathrm{G}}(c_m)| \le \sqrt{\frac{19}{16}\sum_{c=1}^6 D_{\mathrm{KL}}(\mathrm{Bern}(p^{\mathrm{T}*}_{b,m,c}) \| \mathrm{Bern}(\hat{p}^{\mathrm{S}}_{b,m,c}))}$，未加权池平均超额 KL 为 $D_{\mathrm{unif},b} = \frac{1}{K}\sum_{m=1}^K \sum_{c=1}^6 D_{\mathrm{KL}}(\mathrm{Bern}(p^{\mathrm{T}*}_{b,m,c}) \| \mathrm{Bern}(\hat{p}^{\mathrm{S}}_{b,m,c}))$；记教师最优 $i^* = \arg\max_m F^{\mathrm{G}}(c_m)$、真实最优 $i^{**} = \arg\max_m S^*(c_m)$、学生自选 $\hat{i} = \arg\max_m \hat{F}^{\mathrm{S}}(c_m)$。则：
   $$
   S^*(c_{i^{**}}) - S^*(c_{\hat{i}}) \le 2\eta_b + e^{\mathrm{S}}_b(c_{i^*}) + e^{\mathrm{S}}_b(c_{\hat{i}}) \le 2\eta_b + \sqrt{\frac{19 K\,D_{\mathrm{unif},b}}{8}}
   $$
   特别地，若部署池真实第一名与次优候选的分差 $\Delta^*_b = S^*(c_{i^{**}}) - \max_{m:\, S^*(c_m) < S^*(c_{i^{**}})} S^*(c_m)$ 满足裕度条件：
   $$
   \Delta^*_b > 2\Big(\eta_b + \max_{m \in C^{\mathrm{S}}_{b,K}} e^{\mathrm{S}}_b(c_m)\Big) \quad \Big(\text{或更紧的前沿条件 }\Delta^*_b > 2\eta_b + e^{\mathrm{S}}_b(c_{i^{**}}) + \max_{m \neq i^{**}} e^{\mathrm{S}}_b(c_m)\Big)
   $$
   则学生评分器**必然选中真实 `PDMS` 最优候选**（$S^*(c_{\hat{i}}) = S^*(c_{i^{**}})$）。
   *(方法论衔接说明：增大 $W$ 并不在代数上自动缩小最坏情况界 $\sqrt{19 K D_W / 8}$；上式揭示了选轨遗憾仅由前沿端点误差 $e^{\mathrm{S}}_b(c_{i^*}) + e^{\mathrm{S}}_b(c_{\hat{i}})$ 决定——在有限容量学生无法同时压低全部 $K$ 条候选误差的现实约束下，`AS-FBC` 将梯度预算集中分配给高 $L_c^2$ 的前沿失配端点以压低 $e^{\mathrm{S}}_b(c_{i^*}) + e^{\mathrm{S}}_b(c_{\hat{i}})$，从而能否在实际 `navtest` 上提升 `Selected PDMS` 构成逻辑严密、可证伪的实验假设。)*

---

## 四、 `E:\code\planner` 源码级改动清单与计算开销实况

| 模块文件 | 具体改动点（对齐本地真实接口） | 资源与开销实况（无虚标承诺） |
|---|---|---|
| [teacher_adapter.py](file:///E:/code/planner/navsim/agents/dino_drift/teacher_adapter.py#L17-L53) | 为 `ReferenceAttention`、`ReferenceBlock`、`ReferenceDecoder` 与 `ReferencePlanner.score` 逐层透传 `attn_mask`；因单头注意力 `nhead=1` 且各样本 Shepard 权重不同，按批构造形状为 `[B, 64+K, 64+K]` 的三维浮点掩码 | 复用教师发布权重、缓存原生轨迹 `dino_drift_teacher_w4s_v1.gz`（[targets.py](file:///E:/code/planner/navsim/agents/dino_drift/targets.py#L24-L28)）及匹配的 `teacher_scene_tokens`（免跑教师 ViT），但**训练期仍需在线执行 4 层 `(64+K)` 教师评分干路前向** |
| [selector.py](file:///E:/code/planner/navsim/agents/dino_drift/selector.py#L121-L163) | 将阶段二也改为单候选 `PrefixSceneAttention`，新增零动作参考参数 `q_null_1, q_null_2`、残差变换 $\phi_{\mathrm{cf}}$ 及训练专用头 `R_base, R_diff`；实现路径积分归因权重 `W`（整块置于 `torch.no_grad()`） | 部署期剥离 `R_base, R_diff` 与教师依赖；在冻结 `CRZR` Pass‑1 的对照设定下，Pass‑2 独立实例化该轻量池不变评分器（单次 Pass‑2 本身较原含自注意力层略轻，但双评估器设定下不宣称整模型总延迟零增量） |
| [dino_drift_model.py](file:///E:/code/planner/navsim/agents/dino_drift/dino_drift_model.py#L52-L59) | 增加 `freeze_proposal_frontend` 开关：锁死视觉、Pass‑1（若启用 CRZR）与 `DinoDriftHead` 的参数及 `eval()` 态，仅训练最终选轨 `selector` | 严格保证所有对比方法的部署 20 候选池 $C^{\mathrm{S}}_{b,20}$ 与 `Oracle PDMS` 完全一致，实验归因 100% 纯净 |