# CRZR-Drift：因果双阶段推演与零阶风险修复增量技术方案

2026-11-29 · `DinoDriftAgent`（`architecture_mode="crzr"`）· NAVSIM-v1 四秒多模态轨迹规划与选轨增量规范

本文档定义在现有四摄纯视觉规划器 `DinoDrift` 基线之上，将 `World4Scorer` 的未来预测监督与多指标结果判别能力同时引入**学生评分头（Selector）**与**分段漂移生成器（Drift Planner）**的最终定稿技术规范——**CRZR-Drift（Causal Rollout & Zero-Order Repair Drift）**。现有 v1 基线的迁移背景与已落地实现分别见 [迁移方案](./DINO_DRIFT_MIGRATION.md) 与 [基线技术报告](./DINO_DRIFT_TECHNICAL_REPORT.md)。

> [!IMPORTANT]
> **验证范围与科学口径声明**
> 本文档对应的 11 个生产／配置文件与 3 个测试集已在当前仓库落地，架构维度、精确参数与张量计数、前向不变性、混合精度反向传播、梯度归属边界、浮点数值行为及文件接口契约均已通过实机单测核验。本文档所证命题严格限定于**计算图结构与单步目标函数性质**；完整 `navtrain` 训练后在零交集 `navtest`（136 个 log）上的 `Oracle PDMS`、`Selected PDMS` 及推理时延收益属于待实测的实验假设，不在未运行完整训练前作性能承诺。

---

## 1. 方案定位、硬性边界与总体数据流

### 1.1 针对基线与前序草案解决的四个核心问题

在 [基线技术报告](./DINO_DRIFT_TECHNICAL_REPORT.md) 描述的默认实现中，学生网络已具备四摄 DINOv2+LoRA 编码器、20 模态分段 Drift 生成器与双层六项评分头（总参数 `31,152,594`），但仍存在四项结构与监督局限：

1. **世界预测监督缺失与事后动作泄漏**：基线学生评分头未使用 `World4Scorer` 的 `+2.0 s` 实测前视视觉特征监督；若直接像上游那样将完整 `4.0 s`（8 步）GT 轨迹输入评分器预测 `+2.0 s` 特征，后两秒动作（含人类对 2 秒时刻事件的反应）会泄漏进两秒读出。
2. **先验生成与风险诊断割裂**：基线生成器仅由单层 `PriorSceneCrossAttention` 读取场景特征，且无论先验锚点何种转向，零残差初始化下的输出航向均坍缩为 `0 rad`（`math.pi * tanh(0)`），未利用评分器的跨候选比较与风险判别信息。
3. **双遍共享评估器的梯度归属矛盾**：若先验诊断（Pass 1）简单冻结评估器参数，则先验候选组 $C_{20}^{(0)}$ 的评分损失无法更新评估器；若不截断直接把诊断张量送入生成器，则规划回归梯度会反向污染评估器权重。
4. **一阶教师坐标导数不可靠**：冻结教师仅受零阶分类／回归监督训练，满足值近似 $|T(g)-V(g)|\le\epsilon$ 并不蕴含一阶坐标导数近似 $\nabla_g T(g) \approx \nabla_g V(g)$（例如 $V(x)=x,\ T(x)=x-\epsilon\sin(\omega x)$ 在 $\epsilon\omega>1$ 时导数反向），且直接沿教师安全分梯度推轨迹会诱发减速停滞倾向。

**CRZR-Drift** 通过以下三个紧耦合模块解决上述问题，同时完整保留三条工程红线：
- **NAVSIM 公共入口零改动**：[run_dataset_caching.py](../navsim/planning/script/run_dataset_caching.py)、[run_training.py](../navsim/planning/script/run_training.py)、[run_pdm_score.py](../navsim/planning/script/run_pdm_score.py)、[run_create_submission_pickle.py](../navsim/planning/script/run_create_submission_pickle.py)、[dataset.py](../navsim/planning/training/dataset.py) 与 [agent_lightning_module.py](../navsim/planning/training/agent_lightning_module.py) 保持 **0 行修改**。
- **Agent 目录完全独立**：全部改动内聚于 `navsim/agents/dino_drift/` 及 [dino_drift_agent.yaml](../navsim/planning/script/config/common/agent/dino_drift_agent.yaml)，对 `drift`、`diffusiondrive`、`transfuser` 保持零引用，并通过配置开关向后兼容现有 `DinoDrift` v1 基线。
- **部署零教师与零辅助读出头依赖**：推理期完全移除冻结教师与 `+2.0 s` 视觉线性读出头 $R_{2\mathrm{s}}$，学生仅凭当前帧四摄图像与自车状态独立完成双遍推演与选轨。

### 1.2 端到端架构与训练监督流图

```mermaid
flowchart TD
    I["当前四路 RGB + 自车状态 s0"] --> V["学生四摄 DINOv2 + Q/V LoRA -> S0 [B,64,256]"]
    Prior["AnchorPrior 单次采样完整先验 C^(0) [B,20,8,3]"] --> W1["共享两阶段预测评估器 W_theta (Pass 1, 实时参数)"]
    V --> W1
    W1 -->|"hat_ell^(0) 保留参数梯度"| LBCE0["先验组同组蒸馏 L_bce(C^(0))"]
    W1 -->|"入口显式 sg(Z^(2s),(0), Z^(4s),(0), sigma(hat_ell^(0)))"| Cond["分段时域条件 MLP_seg -> [B,20,3,192]"]
    Prior -->|"归一化分段位姿特征 [B,20,3,16]"| Cond
    Cond --> Dec["SegModeDecoder + 自车系位姿残差合成 -> G = C^(1) [B,20,8,3]"]
    V -->|"scene_projection(S0)"| Dec
    Dec -->|"内部 detach 候选坐标"| W2["同一个 W_theta (Pass 2, 最终评分选优)"]
    V --> W2
    W2 --> Out["按 NAVSIM-v1 对数效用选出轨迹 [B,8,3]"]

    W2 -.->|"C_64^T 缓存 + C^(1) 在线教师标签 + GT 前四步"| LSel["模块一监督: L_fut(GT 前缀) + 三组 L_bce + L_rank(C^(1))"]
    Dec -.->|"可微候选 G + 教师同组零阶安全赤字 sg(w_viol)"| LPlan["模块三监督: L_rec + L_repair + L_drift + L_consistency"]
```

---

## 2. 模块一：两阶段前缀因果潜状态递推与对数域排序蒸馏

### 2.1 两阶段潜状态递推结构 $\mathcal{W}_\theta(C, S_0, s_0)$

对任意完整候选组 $C \in \mathbb{R}^{B \times K \times 8 \times 3}$（每步姿态为自车后轴局部系 `(x, y, heading)`），评估器首先在入口对候选坐标执行停止梯度 $\bar{C} = \mathrm{sg}(C)$，再沿时间维切分为前四步前缀 $\bar{C}_{1:4} \in \mathbb{R}^{B \times K \times 4 \times 3}$（对应 `0.5–2.0 s`，展平为 12 维）与后四步后缀 $\bar{C}_{5:8} \in \mathbb{R}^{B \times K \times 4 \times 3}$（对应 `2.5–4.0 s`，展平为 12 维）。记归一化场景记忆为 $M = \mathrm{LN}_{\mathrm{scene}}(P_{\mathrm{scene}}(S_0)) \in \mathbb{R}^{B \times 64 \times 256}$：

1. **阶段一（`0.5–2.0 s` 整组前缀编码与交互）**：
   $$
   Q^{(1)} = \mathrm{MLP}_1\!\big(\mathrm{vec}(\bar{C}_{1:4})\big) \in \mathbb{R}^{B \times K \times 256}, \qquad Z^{(2\mathrm{s})} = \mathrm{LN}_1\!\big(\mathrm{DecoderLayer}_0(Q^{(1)},\, M)\big) \in \mathbb{R}^{B \times K \times 256}.
   $$
2. **阶段二（`2.5–4.0 s` 后缀注入与四秒后果读出）**：
   $$
   Q^{(2)} = Z^{(2\mathrm{s})} + \mathrm{MLP}_2\!\big(\mathrm{vec}(\bar{C}_{5:8})\big) \in \mathbb{R}^{B \times K \times 256}, \qquad Z^{(4\mathrm{s})} = \mathrm{LN}_2\!\big(\mathrm{DecoderLayer}_1(Q^{(2)},\, M)\big) \in \mathbb{R}^{B \times K \times 256},
   $$
   $$
   \hat{\ell}^{\mathrm{S}}_{:,:,j} = \mathrm{Head}_j\!\big(Z^{(4\mathrm{s})} + P_{\mathrm{ego}}(s_0)_{:,\mathrm{None},:}\big), \quad j \in \{0, 1, 2, 3, 4, 5\}.
   $$

其中：
- $\mathrm{MLP}_1, \mathrm{MLP}_2$ 均为 `Linear(12, 256) -> GELU -> Linear(256, 256)`；
- $\mathrm{DecoderLayer}_0, \mathrm{DecoderLayer}_1$ 沿用 [selector.py](../navsim/agents/dino_drift/selector.py#L99-L103) 的四头 Pre-LN `TransformerDecoderLayer(d_model=256, nhead=4, dim_feedforward=1024, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)`；
- 六个独立头 `Head_j` 沿用 `Linear(256, 1024) -> ReLU -> Linear(1024, 1)`，列序严格固定为 `SUBSCORE_NAMES = (NC, DAC, DDC, TTC, EP, Comfort)`。因 `EP` 等指标在教师与模拟器中为 $[0,1]$ 区间连续有界子分而非二元事件概率，文中统一将 $\sigma(\hat{\ell}^{\mathrm{S}}) \in (0,1)^6$ 称为**六项有界预测子分**；
- $Z^{(2\mathrm{s})}$ 称为**整组前缀条件的候选两秒状态**；$Z^{(4\mathrm{s})}$ 受到完整四秒轨迹的六项结果监督（默认无 `+4.0 s` 实测视觉标签），故严格称为**四秒规划后果表征**，不宣称已验证其预测四秒真实视觉特征的准确性。

### 2.2 选择器三项训练目标

1. **前缀条件的 `+2.0 s` 实测视觉特征损失 $\mathcal{L}_{\mathrm{fut}}$**：
   在人类实际执行的单条 GT 轨迹组 $C_{\mathrm{gt}} = \{c_{\mathrm{gt}}\}$（$K=1$）上，先在 `torch.no_grad()` 下计算停止梯度的归一化场景记忆 $\bar{M}_b = \mathrm{sg}\!\big(\mathrm{LN}_{\mathrm{scene}}(P_{\mathrm{scene}}(S_{0,b}))\big)$（同时阻断对视觉骨干 $\theta_{\mathrm{vis}}$ 以及选择器内 $P_{\mathrm{scene}}, \mathrm{LN}_{\mathrm{scene}}$ 的梯度），再**仅运行阶段一**取得 $z^{(2\mathrm{s})}_{\mathrm{gt},b} = \mathrm{LN}_1\!\big(\mathrm{DecoderLayer}_0(\mathrm{MLP}_1(\mathrm{vec}(\mathrm{sg}(c_{\mathrm{gt},b,1:4}))),\, \bar{M}_b)\big) \in \mathbb{R}^{256}$，经训练专用线性读出头 $R_{2\mathrm{s}}: \mathbb{R}^{256} \to \mathbb{R}^{384}$ 预测 `+2.0 s`（OpenScene `frame 7`，当前帧为 `frame 3`）前视 `CAM_F0` 冻结官方 DINOv2 ViT-S/14-reg4 均值池化特征 $v^*_{t+2\mathrm{s},b} \in \mathbb{R}^{384}$。关闭自动混合精度，先将无效样本的目标槽位置零并校验有效输入全有限，再在 FP32 下带有效掩码 $m_b \in \{0, 1\}$ 计算余弦损失（设 $\epsilon = 10^{-8}$，见 [selector.py](../navsim/agents/dino_drift/selector.py#L156-L177)）：
   $$
   \hat{v}_{2\mathrm{s},b} = R_{2\mathrm{s}}\!\big(z^{(2\mathrm{s})}_{\mathrm{gt},b}\big), \qquad \mathcal{L}_{\mathrm{fut}} = \frac{1}{\max\!\big(\sum_{b=1}^B m_b,\, 1\big)}\sum_{b=1}^B m_b \left(1 - \frac{\langle \hat{v}_{2\mathrm{s},b},\, v^*_{t+2\mathrm{s},b}\rangle}{\max\!\big(\|\hat{v}_{2\mathrm{s},b}\|_2 \, \|v^*_{t+2\mathrm{s},b}\|_2,\, \epsilon\big)}\right).
   $$
   *注（可选 `+4.0 s` 扩展）*：[navtrain.yaml](../navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml#L3-L4) 要求 `num_history_frames=4, num_future_frames=10`（共 14 帧 `0..13`），场景窗口同时包含 `frame 7`（`+2.0 s`）与 `frame 11`（`+4.0 s`）。首版主路径仅使用官方预提脚本对应的 `frame 7` 特征；若后续研究需直接以视觉特征监督阶段二输出 $Z^{(4\mathrm{s})}$，须另行提取 `frame 11` 特征库并单独核对有效 token 覆盖率。

2. **多候选组同组六项子分蒸馏损失 $\mathcal{L}_{\mathrm{qual}}$**：
   复用 [selector.py](../navsim/agents/dino_drift/selector.py#L34-L48) 的 `distillation_loss`（FP32 下对六项 `binary_cross_entropy_with_logits` **先沿 6 项求和、再沿批与候选求均值**）。由于教师与学生均含组内候选自注意力，严禁跨组拼接或最近邻转移标签，分别在三个完整候选组上独立前向并配对蒸馏：
   - 离线缓存（或在线生成）的教师原生 64 候选组 $C_{64}^{\mathrm{T}}$；
   - 当步实际采样的学生先验 20 候选组 $C_{20}^{(0)}$；
   - 当步实际生成的学生最终 20 候选组 $G = C_{20}^{(1)}$。
   当启用当步学生在线教师评分时，三组标签取等权均值；当未触发在线学生评分时（如默认验证阶段 `validate_student_scores=False`，或仅用原生缓存的离线消融配置），自动回退为单组原生损失 `quality_native` 以保持验证口径一致：
   $$
   \mathcal{L}_{\mathrm{qual}} = \frac{1}{3}\Big(\mathcal{L}_{\mathrm{bce}}\!\big(C_{64}^{\mathrm{T}}\big) + \mathcal{L}_{\mathrm{bce}}\!\big(C_{20}^{(0)}\big) + \mathcal{L}_{\mathrm{bce}}\!\big(C_{20}^{(1)}\big)\Big) \quad (\text{未启用在线学生评分时回退为 }\mathcal{L}_{\mathrm{bce}}(C_{64}^{\mathrm{T}})).
   $$

3. **最终学生候选组的对数域列表效用排序损失 $\mathcal{L}_{\mathrm{rank}}$**：
   对最终生成的 20 条学生候选 $C_{20}^{(1)}$，校验输入全有限后，在 FP32 下由 [selector.py](../navsim/agents/dino_drift/selector.py#L22-L32) 的 `nav1_selection_scores` 分别计算学生预测对数效用 $\hat{U}^{\mathrm{S}}_b \in \mathbb{R}^K$ 与冻结教师对数效用 $U^{\mathrm{T}}_b \in \mathbb{R}^K$（$K = M = 20$）。给定温度 $\tau_r > 0$，实现（[selector.py](../navsim/agents/dino_drift/selector.py#L50-L63)）先减去组内最大值再除以 $\tau_r$（防止低温 $\tau_r \ll 1$ 时 $U/\tau_r$ 先行溢出 FP32 上限），直接在对数域计算：
   $$
   \ell^{(p)}_b = \mathrm{log\_softmax}\!\left(\frac{\mathrm{sg}(U^{\mathrm{T}}_b) - \max_j \mathrm{sg}(U^{\mathrm{T}}_{b,j})}{\tau_r}\right), \qquad \ell^{(q)}_b = \mathrm{log\_softmax}\!\left(\frac{\hat{U}^{\mathrm{S}}_b - \max_j \hat{U}^{\mathrm{S}}_{b,j}}{\tau_r}\right), \qquad p_{b,k} = \exp\!\big(\ell^{(p)}_{b,k}\big),
   $$
   $$
   \mathcal{L}_{\mathrm{rank}}\!\big(C_{20}^{(1)}\big) = \frac{\tau_r^2}{B}\sum_{b=1}^B \sum_{k=1}^K p_{b,k}\big(\ell^{(p)}_{b,k} - \ell^{(q)}_{b,k}\big),
   $$
   对应 `F.kl_div(log_q, log_p, reduction="batchmean", log_target=True) * (tau_r ** 2)`。

### 2.3 命题 1 与适用边界说明

> **命题 1（整组前缀后缀不变性、单查询梯度边界与对数域 KL 性质）**
> 1. **阶段一整组前缀不变性**：固定场景特征 $S_0$ 与整组 $K$ 条候选的前四步前缀 $C_{1:4} \in \mathbb{R}^{B \times K \times 4 \times 3}$，对任意后四步后缀扰动 $\Delta C_{5:8} \in \mathbb{R}^{B \times K \times 4 \times 3}$，阶段一输出在实数与 IEEE-754 浮点运算下均逐元素恒等：
>    $$Z^{(2\mathrm{s})}\!\big((C_{1:4},\, C_{5:8} + \Delta C_{5:8}),\, S_0\big) \equiv Z^{(2\mathrm{s})}\!\big((C_{1:4},\, C_{5:8}),\, S_0\big).$$
>    特别地，当 $K=1$ 时，$\hat{v}_{2\mathrm{s},b}$ 仅依赖单条人类轨迹前缀 $c_{\mathrm{gt},b,1:4}$ 与 $\bar{M}_b$，从结构上排除了后两秒轨迹 $c_{\mathrm{gt},b,5:8}$ 的信息通路。
> 2. **单候选未来损失的参数梯度边界**：在 $K=1$ 的 $\mathcal{L}_{\mathrm{fut}}$ 单项反传中，因输入记忆执行了 $\bar{M} = \mathrm{sg}(\mathrm{LN}_{\mathrm{scene}}(P_{\mathrm{scene}}(S_0)))$、阶段二未接入计算图、且单元素自注意力权重恒为 $\mathrm{softmax}([s_{11}]) = [1]$，在精确算术下 $\mathcal{L}_{\mathrm{fut}}$ 对视觉主干 $\theta_{\mathrm{vis}}$、场景投影及归一化（$P_{\mathrm{scene}}, \mathrm{LN}_{\mathrm{scene}}$）、阶段二与自车分支全部参数（$\mathrm{MLP}_2, \mathrm{DecoderLayer}_1, \mathrm{LN}_2, P_{\mathrm{ego}}, \mathrm{Head}_{0..5}$）以及 $\mathrm{DecoderLayer}_0$ 自注意力中 Q/K 投影切片的梯度均为 $\mathbf{0}$（浮点实现中自注意力反向可能残留约 $10^{-10}$ 量级舍入噪声，单测需使用绝对容差 `atol`）。上述自注意力 Q/K 跨候选比较能力与阶段二参数完全由 $K \ge 2$ 的 $\mathcal{L}_{\mathrm{qual}} + \mathcal{L}_{\mathrm{rank}}$ 训练。
> 3. **对数域 KL 的数值有界性与精确算术零梯度条件**：对任意有限效用向量 $U \in \mathbb{R}^K$ 与 $\tau_r > 0$，平移不变的 `log_softmax(U / tau_r)` 满足精确上下界：
>    $$\frac{\min_j U_j - \max_j U_j}{\tau_r} - \log K \le \mathrm{log\_softmax}\!\left(\frac{U}{\tau_r}\right)_k \le 0.$$
>    只要 $(\max_j U_j - \min_j U_j)/\tau_r$ 未溢出当前浮点最大有限表示范围（FP32 下约 $3.4 \times 10^{38}$），即使劣质候选的 $p_{b,k} = \exp(\ell^{(p)}_{b,k})$ 下溢为 `0.0`，对数域实现计算的仍是 `0.0 * 有限数 = 0.0`，从而消除了先算 `q = softmax` 下溢为零再取 `log(q) = -inf` 引发的 `NaN`。在**精确实数运算**下，样本 $b$ 的**整组梯度向量**满足：
>    $$\nabla_{\hat{U}^{\mathrm{S}}_b} \mathcal{L}_{\mathrm{rank}} = \frac{\tau_r}{B}(q_b - p_b) = \mathbf{0} \iff \hat{U}^{\mathrm{S}}_b - U^{\mathrm{T}}_b \in \mathrm{span}(\mathbf{1}_K).$$

> [!NOTE]
> **命题 1 的四项严格边界（验收与解释必读）**
> 1. **跨候选前缀耦合**：当 $K \ge 2$ 时，$\mathrm{DecoderLayer}_0$ 含组内候选自注意力。保持候选 $m$ 自身不变而改动同组其他候选 $m' \neq m$ 的**前四步前缀**，$Z^{(2\mathrm{s})}_{b,m}$ 仍会改变。
> 2. **后缀不变性的正确测试方法**：评估器入口对整个 $C$ 执行了 `detach()`，故无论前缀还是后缀，自动微分梯度 $\partial Z^{(2\mathrm{s})}/\partial C$ 恒为零。**代码验收必须固定整组 $C_{1:4}$、直接加性扰动 $C_{5:8}$ 并断言两次前向输出的 $Z^{(2\mathrm{s})}$ 逐元素一致**，同时验证最终 `subscore_logits` 会随 $C_{5:8}$ 改变。
> 3. **不可外推至生成轨迹前四步**：在模块二中，早段（`p=0`）同时接收由 $Z^{(4\mathrm{s}),(0)}$ 读出的六项先验子分 $\bar{s}^{(0)}_m$，且生成器 `DiTBlock` 允许三个时间段相互自注意；因此严格的后缀不变性仅属于评分器的 $Z^{(2\mathrm{s})}$，不外推到最终生成轨迹 $G$ 的前四个位姿（这与一次性联合规划完整 4 秒轨迹的目标一致）。
> 4. **FP32 极端负效用下溢边界**：对数域实现避免的是 `NaN`，不能消除有限精度下的尾部信息损失。例如在 FP32、$\tau_r = 1$ 下，若 $U^{\mathrm{T}}_b = [0, -120]$、$\hat{U}^{\mathrm{S}}_b = [0, -160]$，因 $\exp(-120)$ 与 $\exp(-160)$ 均低于 FP32 最小非规格化正数（约 $1.4 \times 10^{-45}$）而下溢为 `0.0`，$p_b$ 与 $q_b$ 均退化为 $[1, 0]$，此时有限精度下的 KL 值与梯度均为零，尽管两组效用之差并非常数向量。

---

## 3. 模块二：梯度闭合的双遍 `Diagnose-then-Drift` 与自车系位姿残差

### 3.1 单次先验采样与参考航向恢复

在 [prior.py](../navsim/agents/dino_drift/drift_decoder/prior.py#L36-L93) 中，独立锚点资产 `anchor_traj_20.pt` 存储了 20 个模态在 10 Hz（40 步）下的归一化 `(dx, dy, cos ψ, sin ψ)` 统计量。CRZR-Drift 在每次前向中**仅调用一次**先验采样 `sample_poses(B)`，避免 Pass 1 与轨迹解码使用两份不同随机噪声：

1. 对前两维归一化增量施加原有的 `Anchor-Gaussian-2` 低频余弦乘加扰动，反归一化并累加后在索引 `4:40:5`（对应 `0.5, 1.0, ..., 4.0 s`）取样得到物理位置 $(x^{(0)}, y^{(0)}) \in \mathbb{R}^{B \times 20 \times 8 \times 2}$；
2. 对原锚点的第 `2:4` 通道先按 `state_std[2:4]` 与 `state_mean[2:4]` 反归一化并在 `4:40:5` 取样，经单位化 $(\widehat{c}, \widehat{s}) = \mathrm{normalize}((\mathrm{cs}_x, \mathrm{cs}_y))$ 后由 $\psi^{(0)} = \mathrm{atan2}(\widehat{s}, \widehat{c}) \in [-\pi, \pi]$ 恢复八步**原锚点参考航向**（实测 `anchor_traj_20.pt` 在 `4.0 s` 处的弯道锚点 7 与锚点 12 分别保留 $+58.14^\circ$ 与 $-63.02^\circ$ 的先验朝向，而非置零）；
3. 拼成完整先验候选组 $C_{20}^{(0)} = (x^{(0)}, y^{(0)}, \psi^{(0)}) \in \mathbb{R}^{B \times 20 \times 8 \times 3}$。注意：由于随机扰动仅施加于 XY 增量，$\psi^{(0)}$ 表示该模态的参考航向，不宣称与当次加噪轨迹的瞬时速度切线严格重合；同时保留原有的无噪函数 `integrate_xy(mode_bank)` 供固定锚点 GT 主模式匹配 `gt_anchor_indices` 使用。

### 3.2 闭合梯度的 Pass-1 诊断与三段时域条件注入

给定编码后的四摄特征 $S_0 \in \mathbb{R}^{B \times 64 \times 256}$、自车状态 $s_0$ 与当步唯一采样的先验组 $C_{20}^{(0)}$：

1. **Pass 1（使用实时可训练参数 $\theta_W$ 做唯一一次先验评估）**：
   $$
   \big(Z^{(2\mathrm{s}),(0)},\, Z^{(4\mathrm{s}),(0)},\, \hat{\ell}^{(0)}\big) = \mathcal{W}_{\theta_W}\!\big(C_{20}^{(0)},\, S_0,\, s_0\big).
   $$
   - **评估器监督支路**：保留 $\hat{\ell}^{(0)}$ 的完整参数计算图，训练期直接送入 $\mathcal{L}_{\mathrm{bce}}(C_{20}^{(0)})$，正常更新 $\theta_W$ 与共享视觉骨干 $\theta_{\mathrm{vis}}$；
   - **生成器条件支路**：**在进入生成器条件映射前显式执行 `detach()`**：
     $$\bar{z}^{(2\mathrm{s})}_m = \mathrm{sg}\!\big(Z^{(2\mathrm{s}),(0)}_m\big), \qquad \bar{z}^{(4\mathrm{s})}_m = \mathrm{sg}\!\big(Z^{(4\mathrm{s}),(0)}_m\big), \qquad \bar{s}^{(0)}_m = \mathrm{sg}\!\big(\sigma(\hat{\ell}^{(0)}_m)\big) \in (0, 1)^6.$$

2. **分段时域条件融合（对应 `is_seg_decoder=True, action_len=4, action_overlap=2`）**：
   八步轨迹按起点 `starts = [0, 2, 4]` 切分为 $P=3$ 个四步重叠段：$p=0$（步 `1..4`，`0.5–2.0 s`）、$p=1$（步 `3..6`，`1.5–3.0 s`）、$p=2$（步 `5..8`，`2.5–4.0 s`）。
   - 定义段级潜表征条件：
     $$\tilde{z}_{m,0} = \bar{z}^{(2\mathrm{s})}_m, \qquad \tilde{z}_{m,1} = \frac{1}{2}\big(\bar{z}^{(2\mathrm{s})}_m + \bar{z}^{(4\mathrm{s})}_m\big), \qquad \tilde{z}_{m,2} = \bar{z}^{(4\mathrm{s})}_m.$$
     其中中段 $\tilde{z}_{m,1}$ 是兼顾前后两个时域表征的**可实现条件融合设计**，不声称其代数上等价于物理 `3.0 s` 世界状态。
   - 对先验 $c^{(0)}_m$ 的每步构造 4 维归一化几何特征 $\big(\mathrm{norm\_xy}(x^{(0)}_{m,t}, y^{(0)}_{m,t}),\, \cos\psi^{(0)}_{m,t},\, \sin\psi^{(0)}_{m,t}\big)$，按段切片展平为 $\phi^{\mathrm{seg}}_p(c^{(0)}_m) \in \mathbb{R}^{16}$。
   - 拼接 $256 + 6 + 16 = 278$ 维向量，经共享双层感知机 $\mathrm{MLP}_{\mathrm{seg}}$（`Linear(278, 256) -> GELU -> Linear(256, 192)`，替代原 `PriorSceneCrossAttention`）得到段级上下文：
     $$h_{m,p} = \mathrm{MLP}_{\mathrm{seg}}\!\Big(\big[\tilde{z}_{m,p} \;\big\|\; \bar{s}^{(0)}_m \;\big\|\; \phi^{\mathrm{seg}}_p(c^{(0)}_m)\big]\Big) \in \mathbb{R}^{B \times 20 \times 3 \times 192}.$$
   - 送入 `DriftTransformerSegMode` 时，主干分段输入 `z_seg` 保持原有的归一化先验 XY 切片 `[B, 20, 3, 4, 2]` 不变，仅将 [transformer.py](../navsim/agents/dino_drift/drift_decoder/transformer.py#L134) 中的 `x + mode_context[:, :, None]` 扩展为支持四维段级条件 `x + h` 逐段相加。

### 3.3 公共自车系位姿残差合成算子 $\oplus$

分段解码器输出残差 $r^{(p)}_{m,l} \in \mathbb{R}^3$（形状 `[B, 20, 3, 4, 3]`），经 `assemble_segments` 线性融合重叠步后得到八步残差 $\bar{r}_{m,t} = (\bar{r}_{m,t,x}, \bar{r}_{m,t,y}, \bar{r}_{m,t,\psi}) \in \mathbb{R}^3$。在**公共自车后轴坐标系**下的乘积流形 $\mathbb{R}^2 \times S^1$ 上定义位姿残差合成算子 $\oplus$（见 [head.py](../navsim/agents/dino_drift/drift_decoder/head.py#L18-L22)；位置残差直接在公共自车系相加，不含局部车体旋转矩阵 $R(\psi_0)$，故严格称为**公共自车系位姿残差合成**，不称 $SE(2)$ 群乘）：

$$
(x_0, y_0, \psi_0) \oplus (r_x, r_y, r_\psi) := \Big(x_0 + r_x,\; y_0 + r_y,\; \mathrm{wrap}_{\mathrm{id}}\big(\psi_0 + \pi\tanh(r_\psi)\big)\Big), \qquad \mathrm{wrap}_{\mathrm{id}}(\alpha) = \begin{cases} \alpha, & |\alpha| \le \pi, \\ \mathrm{atan2}(\sin\alpha, \cos\alpha), & |\alpha| > \pi. \end{cases}
$$

在主区间 $[-\pi, \pi]$ 内采用分段恒等分支 $\mathrm{wrap}_{\mathrm{id}}(\alpha) = \alpha$，可避免直接计算 $\mathrm{atan2}(\sin\psi_0, \cos\psi_0)$ 引入的约 1 ULP（$\sim 6\times 10^{-8}$）浮点三角舍入误差，保证零残差 $r = \mathbf{0}$ 时输出姿态与先验 $C_{20}^{(0)}$ **逐位恒等（`rtol=0, atol=0`）**且主区间内对 $\alpha$ 的导数精确为 `1`。分段重叠一致性损失 `overlap_loss`（融合前先对各段 `prior_poses` 切片应用 $\oplus$ 得到 `segment_poses`，再用 `pose_difference` 比较相邻段重叠步）与最终候选输出 $G = C_{20}^{(0)} \oplus \bar{r}$ **共用同一个 $\oplus$ 算子**。随后执行 **Pass 2**：将 $G$ 送入同一个 $\mathcal{W}_{\theta_W}(G, S_0, s_0)$ 预测最终六项 logits $\hat{\ell}^{(1)}$ 并按 `nav1_selection_scores` 选出最优轨迹。

### 3.4 命题 2 与默认参数规模核对

> **命题 2（双遍梯度归属闭合性、零门控打开时序与自车系零残差保姿性）**
> 1. **评估器与生成器梯度归属无矛盾**：Pass 1 输出 $\hat{\ell}^{(0)}$ 到 $\theta_W$ 与 $\theta_{\mathrm{vis}}$ 的参数梯度路径自第 0 步起连通；同时因进入 $\mathrm{MLP}_{\mathrm{seg}}$ 的 $(\bar{z}^{(2\mathrm{s})}, \bar{z}^{(4\mathrm{s})}, \bar{s}^{(0)})$ 与 Pass 2 入口的候选坐标均执行了 `detach()`，任意加权规划目标 $\mathcal{L}_{\mathrm{gen}} = \lambda_{\mathrm{rec}}\mathcal{L}_{\mathrm{rec}} + \lambda_{\mathrm{rep}}\mathcal{L}_{\mathrm{repair}} + \lambda_{\mathrm{drift}}\mathcal{L}_{\mathrm{drift}} + \lambda_{\mathrm{cons}}\mathcal{L}_{\mathrm{cons}}$ 对评估器专属参数 $\theta_W$ 的直接梯度恒为 $\mathbf{0}$。
> 2. **规划损失到视觉主干的门控打开时序**：$\mathcal{L}_{\mathrm{gen}}$ 通过 `DinoDriftHead.scene_projection(S_0)` 与各层 `DiTBlock.cross_attn` 连接共享视觉主干 $\theta_{\mathrm{vis}}$。注意结构上存在可微路径并不意味着第 0 或第 1 步梯度非零：由于 `FinalLayer.proj[-1]` 与 `DiTBlock.adaLN_modulation[-1]`（含交叉注意力门控 `gate_ca`）均采用零初始化（[blocks.py](../navsim/agents/dino_drift/drift_decoder/blocks.py#L31-L70)），第 0 步仅更新 `FinalLayer.proj[-1]`（对 $S_0$ 梯度为 $0$），第 1 步误差传入 `DiTBlock` 开始更新 `gate_ca` 投影但当步前向的 `gate_ca` 仍为 $0$（对 $S_0$ 梯度仍为 $0$）；自第 2 个优化步输出层与交叉注意力门依次离开零点后，规划损失可沿该路径与评分蒸馏损失共同更新 $\theta_{\mathrm{vis}}$。
> 3. **零残差保姿与局部角度可达性**：在 `FinalLayer` 零初始化（$r = \mathbf{0}$）下，恒有 $\Delta_{\mathrm{pose}}(c^{(0)} \oplus \mathbf{0}, c^{(0)}) = \mathbf{0}$（弯道锚点完整保留先验位置与参考航向），相邻段相等残差在公共先验位姿上给出零重叠误差；对任意满足 $|\mathrm{wrap}(\psi^* - \psi_0)| < \pi$ 的目标航向 $\psi^*$，存在唯一有限标量 $r_\psi = \mathrm{artanh}(\mathrm{wrap}(\psi^* - \psi_0)/\pi)$ 使得合成航向精确等于 $\psi^*$（模 $2\pi$）。

**默认配置下的精确参数规模对比**（`image_size=[1148, 672], num_modes=20, selector_num_layers=2, is_seg_decoder=True, prior_context_type="token_cross_attn"`，不计 buffer 与外部冻结教师）：

| 模块组件 | 基线 `DinoDrift` v1 | `CRZR-Drift`（部署态） | 参数增减与构成明细 |
|---|---:|---:|---|
| 四摄视觉编码器（含 Q/V LoRA、scene_embeds、neck） | 23,756,032（可训 712,960） | 23,756,032（可训 712,960） | `0`（完全一致） |
| 学生视角嵌入 `view_embedding` | 1,024 | 1,024 | `0`（完全一致） |
| 分段 Drift 解码器 `DinoDriftHead` | 3,627,724 | 3,364,812 | **`-262,912`**：移除 `PriorSceneCrossAttention`（`-383,680`），新增 `MLP_seg(278->256->192)`（`+120,768`） |
| 两阶段预测评估器 `TrajectoryQualitySelector` | 3,767,814 | 3,834,886 | **`+67,072`**：移除 24 维单编码器（`-72,192`），新增前／后缀双 12 维编码器（`+138,240`）与两层阶段 `LayerNorm(256)`（`+1,024`） |
| **部署态合计** | **31,152,594**（可训 **8,109,522**，220 张量／399 键） | **30,956,754**（可训 **7,913,682**，218 张量／397 键） | **部署净减 `-195,840`** |
| 训练专用 `+2.0 s` 读出头 $R_{2\mathrm{s}}$（`Linear(256, 384)`） | 0 | *训练态另含 98,688*（评分器小计 `3,933,574`） | 训练态总参数 `31,055,442`（可训 `8,012,370`，220 张量／399 键），部署时不实例化 |

*时延说明*：上表参数净减对应默认配置；由于 CRZR-Drift 在部署前向中新增了一次对 20 条先验候选的 Pass-1 评分调用，不能由参数量减少直接外推推理时延下降，实际端到端延迟以目标 GPU 实测为准。

---

## 4. 模块三：零阶风险加权的支撑集边界修复

### 4.1 设计动机：以同组零阶安全门控替代一阶教师坐标求导

在现有 [loss.py](../navsim/agents/dino_drift/drift_decoder/loss.py#L165-L180) 的 `matched_trajectory_loss` 中，固定锚点主模式 `gt_idx` 绑定人类 GT 并获得 $1 - \text{weak\_budget} = 0.905$（$M=20$ 时）的重建质量；其余 $M-1=19$ 个弱模式各自按平均 XY 距离匹配有效正样本支撑集 $\mathcal{P}_b = \{c_{\mathrm{gt},b}\} \cup \{p_{b,1..R}\}$ 中的最近邻 $p_{b,\nu_{b,m}}$，并按场景归一化分配剩余 `0.095` 的预算：
- 当 19 个弱模式到各自最近支撑的平均 XY 距离均 $\le 2.0\text{ m}$ 时，优先级均为 `1.0`，单模式重建权重仅为 $0.095 / 19 = 0.005$；若场景内存在远距弱模式（例如 1 个模式距支撑 `4.0 m`、其余 18 个距支撑 `1.0 m`），按场景归一化后近距与远距弱模式权重分别为 `0.00475` 与 `0.00950`，量级仍在 $10^{-2}$ 以下。
- 纯几何距离对场景风险盲视：向安全车道内偏移 `1.0 m` 与跨过路沿／擦碰邻车偏移 `1.0 m` 具有完全相同的几何距离，微弱的几何重建项对越界候选缺乏针对性的额外约束。

CRZR-Drift 摒弃对教师网络求坐标导数 $\nabla_g \ell^{\mathrm{T}}$ 以及跨语义边界混权重的潜空间核距离，直接复用冻结教师在**当步最终学生组 $G = C_{20}^{(1)}$** 上无梯度计算出的六项 logits $\ell^{\mathrm{T},(1)} \in \mathbb{R}^{B \times M \times 6}$，对安全子项未达阈值的候选选择性放大其朝向已匹配支撑目标 $p_{b,\nu_{b,m}}$ 的姿态 L1 回归权重。

### 4.2 零阶风险修复损失 $\mathcal{L}_{\mathrm{repair}}$ 定义

按名称索引 `SUBSCORE_NAMES` 中的三项核心安全指标 $\mathcal{S}_{\mathrm{safe}} = \{\mathrm{NC}, \mathrm{DAC}, \mathrm{TTC}\}$（对应张量最后一维的**第 `0, 1, 3` 列**，跳过第 `2` 列 `DDC`），复用配置中的门控阈值 $(\tau_{\mathrm{NC}}, \tau_{\mathrm{DAC}}, \tau_{\mathrm{TTC}})$（默认 `0.90, 0.90, 0.80`，要求 $\tau_{\Sigma} = \tau_{\mathrm{NC}} + \tau_{\mathrm{DAC}} + \tau_{\mathrm{TTC}} > 0$）。在 `torch.no_grad()` 下计算每个生成候选 $(b, m)$ 的归一化零阶安全赤字：

$$
\bar{w}_{b,m} = \mathrm{sg}\!\left(\frac{1}{\tau_{\Sigma}} \sum_{c \in \{\mathrm{NC},\, \mathrm{DAC},\, \mathrm{TTC}\}} \mathrm{ReLU}\!\Big(\tau_c - \sigma\!\big(\ell^{\mathrm{T},(1)}_{b,m,c}\big)\Big)\right) \in [0, 1].
$$

直接复用 `matched_trajectory_loss` 当步已算出的匹配索引 $\nu_{b,m}$（其中主模式 $\nu_{b,m^*_b} = 0$ 指向人类 GT）、匹配支撑姿态 $p^*_{b,m} = p_{b,\nu_{b,m}}$ 与逐模式姿态平均绝对误差 $e_{b,m} = \frac{1}{24}\|\Delta_{\mathrm{pose}}(g_{b,m}, p^*_{b,m})\|_1$，定义**未乘系数**的零阶修复损失：

$$
\mathcal{L}_{\mathrm{repair}}(G) = \frac{1}{B M}\sum_{b=1}^B \sum_{m=1}^M \bar{w}_{b,m}\, e_{b,m}.
$$

与原有未乘系数的重建损失 $\mathcal{L}_{\mathrm{rec}}(G) = \frac{1}{B}\sum_{b=1}^B \sum_{m=1}^M \mu_{b,m}\, e_{b,m}$ 加权合并为 $\lambda_{\mathrm{rec}}\mathcal{L}_{\mathrm{rec}}(G) + \lambda_{\mathrm{rep}}\mathcal{L}_{\mathrm{repair}}(G)$ 后，模式 $(b, m)$ 在当步的有效拉回系数等价于：

$$
a_{b,m} = \lambda_{\mathrm{rec}}\mu_{b,m} + \frac{\lambda_{\mathrm{rep}}}{M}\bar{w}_{b,m}.
$$

代码实现遵循现有 [loss.py](../navsim/agents/dino_drift/drift_decoder/loss.py#L180) 约定：返回的 `rec = rec_weight * (errors * mass).sum(1).mean()` 与 `loss_repair = repair_weight * (bar_w * errors).mean()` 均**已乘各自权重系数**，在 `dino_drift_model.py` 中分别记录日志并在 `total` 中直接相加一次（严禁二次乘 `repair_weight`）；若固定 GT 主模式 $m^*_b$ 的当步输出同样触发教师安全赤字（$\bar{w}_{b,m^*_b} > 0$），按上式它同样获得朝向人类 GT 的附加修复权重；当 $\lambda_{\mathrm{rep}} = 0$ 时，数值与梯度严格还原基线 `matched_trajectory_loss`。

### 4.3 定理 1 与前提边界核验

> **定理 1（教师坐标雅可比零依赖性、单步极小值与条件径向下界）**
> 固定当步停止梯度的门控权重 $\bar{w}_{b,m} \in [0, 1]$、支撑集匹配目标 $p^*_{b,m} = p_{b,\nu_{b,m}} \in \mathcal{P}_b$ 与场景归一化重建质量 $\mu_{b,m} > 0$，当 $\lambda_{\mathrm{rec}} > 0,\ \lambda_{\mathrm{rep}} \ge 0$ 时，单模式联合拉回目标 $\ell^{\mathrm{pull}}_{b,m}(g) = a_{b,m} \cdot \frac{1}{24}\|\Delta_{\mathrm{pose}}(g, p^*_{b,m})\|_1$ 满足：
> 1. **零阶导数免疫**：$\ell^{\mathrm{pull}}_{b,m}(g)$ 的前向与反向完全不计算教师对轨迹坐标的雅可比 $\partial \ell^{\mathrm{T}}/\partial G$；在所有坐标差非零且航向差不在 $\pm\pi$ 分支割线上的点处连续可微，且其在 $\mathbb{R}^8 \times \mathbb{R}^8 \times (-\pi, \pi]^8$（航向按模 $2\pi$ 等价）上的**唯一全局极小值点为匹配支撑目标 $g = p^*_{b,m}$**。
> 2. **安全合规候选零附加干扰**：若冻结教师判定候选 $g_{b,m}$ 在三项安全指标上均达到阈值（$\bar{w}_{b,m} = 0$），则 $a_{b,m} = \lambda_{\mathrm{rec}}\mu_{b,m}$，修复项对该候选的附加损失与附加梯度恒为 $\mathbf{0}$。
> 3. **给定支撑径向下界假设时的非零拉回性质**：**假设**某场景的有效正样本池 $\mathcal{P}_b$ 满足离原点平均半径下界 $D_{\min} := \min_{p \in \mathcal{P}_b}\frac{1}{8}\sum_{t=1}^8 \|p_{t,xy}\|_2 > 0$，则对任意满足 $\frac{1}{8}\sum_{t=1}^8 \|g_{\mathrm{stop},t,xy}\|_2 \le \delta < D_{\min}$ 的近原点停滞轨迹 $g_{\mathrm{stop}}$，由三角不等式有 $d_{\mathrm{XY}}(g_{\mathrm{stop}}, p^*_{b,m}) \ge D_{\min} - \delta > 0$ 且 $\|\Delta_{\mathrm{pose}}(g_{\mathrm{stop}}, p^*_{b,m})\|_1 \ge 8(D_{\min} - \delta)$，从而：
>    $$\ell^{\mathrm{pull}}_{b,m}(g_{\mathrm{stop}}) \ge \left(\lambda_{\mathrm{rec}}\mu_{b,m} + \frac{\lambda_{\mathrm{rep}}}{M}\bar{w}_{b,m}\right)\frac{D_{\min} - \delta}{3} > 0 = \ell^{\mathrm{pull}}_{b,m}(p^*_{b,m}).$$

> [!WARNING]
> **对防刹停能力与正例池规则的客观边界说明（禁止过度外推）**
> 1. **正例池本身不具备无条件正进度下界**：现有 [targets.py](../navsim/agents/dino_drift/targets.py#L52-L97) 的 `teacher_positive_bank` 执行运动学限幅、四项安全阈值（`NC, DAC, DDC, TTC`）和按 `nav1_selection_scores` 的贪心多样性筛选，**未设硬性 `EP` 下限**，且始终包含人类 GT（红灯等待等场景下 GT 本身静止；即便 GT 前进，在自车初速较低时，安全 logits 很高而 `EP` logit 极低的静止教师候选在规则上仍可能进入 $\mathcal{P}_b$）。
> 2. **平均半径不等于路线正向进度，安全停车候选无附加修复梯度**：定理 1 第 3 条仅在当前场景有效支撑满足 $D_{\min} > \delta$ 假设时成立，且 $D_{\min}$ 度量的是距自车起点的平均欧氏半径而非沿参考车道的有向进度；当某个停滞候选被教师判为安全（$\bar{w}_{b,m} = 0$）时，$\mathcal{L}_{\mathrm{repair}} = 0$，此时的拉回力全部来自原有的 $\mathcal{L}_{\mathrm{rec}}$。
> 3. **准确的机制定位**：模块三的实质作用是**彻底消除了沿教师一阶安全分梯度直接推轨迹减速的有害机制，并对教师判为安全违约的当步候选加强朝向匹配支撑目标的回归**；在非凸障碍物分布、多模态漂移排斥力并存及有限步参数更新下，它不保证单次梯度步必然单调提升进度、安全性或多模态覆盖率。

---

## 5. 总训练目标、数据缓存规范与标准运行流程

### 5.1 总损失函数与模块梯度路由矩阵

启用完整 CRZR-Drift（`supervision_mode="offline_teacher", online_teacher_mode="score_student_only", use_future_emb_loss=True`）时，单步总训练损失为：

$$
\mathcal{L}_{\mathrm{total}} = \underbrace{\lambda_{\mathrm{rec}}\mathcal{L}_{\mathrm{rec}} + \lambda_{\mathrm{rep}}\mathcal{L}_{\mathrm{repair}} + \lambda_{\mathrm{drift}}\mathcal{L}_{\mathrm{drift}} + \lambda_{\mathrm{cons}}\mathcal{L}_{\mathrm{cons}}}_{\text{规划端目标 }\mathcal{L}_{\mathrm{gen}}} + \underbrace{\lambda_{\mathrm{qual}}\mathcal{L}_{\mathrm{qual}} + \lambda_{\mathrm{rank}}\mathcal{L}_{\mathrm{rank}}\!\big(C_{20}^{(1)}\big) + \lambda_{\mathrm{fut}}\mathcal{L}_{\mathrm{fut}}\!\big(C_{\mathrm{gt},1:4}\big)}_{\text{世界推演与选轨蒸馏目标 }\mathcal{L}_{\mathrm{sel}}}.
$$

推荐默认超参数：$\lambda_{\mathrm{rec}} = 1.0,\ \lambda_{\mathrm{rep}} = 0.5,\ \lambda_{\mathrm{drift}} = 0.05,\ \lambda_{\mathrm{cons}} = 0.1,\ \lambda_{\mathrm{qual}} = 1.0,\ \lambda_{\mathrm{rank}} = 0.5\ (\tau_r = 1.0),\ \lambda_{\mathrm{fut}} = 1.0$。各损失项对模型参数子集的梯度可达性如下表所示：

| 损失项 | 生成器专属参数 $\theta_{\mathrm{dec}}$ | 评估器主干与六项头 $\theta_W$ | 未来读出头 $R_{2\mathrm{s}}$ | 共享视觉可训参数 $\theta_{\mathrm{vis}}$ | 冻结基础 ViT 与冻结教师 |
|---|---|---|---|---|---|
| $\mathcal{L}_{\mathrm{rec}} + \mathcal{L}_{\mathrm{repair}} + \mathcal{L}_{\mathrm{drift}} + \mathcal{L}_{\mathrm{cons}}$ | **更新** | `0`（Pass 1 输出与 Pass 2 坐标均 `detach`） | `0` | **门打开后更新**（第 0、1 步因双重零门控为 `0`） | `0` |
| $\mathcal{L}_{\mathrm{bce}}(C_{64}^{\mathrm{T}}) + \mathcal{L}_{\mathrm{bce}}(C_{20}^{(0)}) + \mathcal{L}_{\mathrm{bce}}(C_{20}^{(1)})$ | `0` | **自第 0 步起更新**（含两阶段全部层） | `0` | **自第 0 步起更新** | `0` |
| $\mathcal{L}_{\mathrm{rank}}(C_{20}^{(1)})$ | `0` | **更新**（按列表排序调整六项头与两阶段层） | `0` | **更新** | `0` |
| $\mathcal{L}_{\mathrm{fut}}(C_{\mathrm{gt},1:4})$ | `0` | **仅更新阶段一非 Q/K 参数**（$\mathrm{MLP}_1, \mathrm{DecoderLayer}_0\text{ 除自注意力 Q/K}, \mathrm{LN}_1$；$P_{\mathrm{scene}}, \mathrm{LN}_{\mathrm{scene}}$ 为 `0`） | **更新** | `0`（记忆输入显式 `no_grad` 截断） | `0` |

CRZR 模式在训练与验证日志中额外输出的监控标量包括：`loss_repair`、`repair_active_fraction`（$\bar{w}_{b,m}>0$ 的候选占比）、`repair_mean_weight`（$\bar{w}_{b,m}$ 均值）、在线学生评分激活时的 `quality_prior`、`quality_student`、`loss_rank`，以及启用未来监督时的 `loss_future_2s` 与 `future_valid_fraction`；`quality_native` 在所有阶段始终记录，便于在 `validate_student_scores=False` 时与验证集同口径对比。

### 5.2 独立未来特征缓存规范（100% 复用已有三份 `.gz` 缓存）

根据 [dataset.py](../navsim/planning/training/dataset.py#L99-L109)，`CacheOnlyDataset` 仅检查每个注册 builder 的 `<unique_name>.gz` 文件是否存在，不检查已有压缩包内部字典是否缺键。因此**严禁修改已有 `dino_drift_target_v1.gz` 的键结构**，采用独立文件增量扩展：

- **新增构建器与缓存阶段解耦规则**：`DinoDriftFutureEmbTargetBuilder` 唯一文件名固定为 `dino_drift_future_emb_v1.gz`。为避免在多进程图像／教师提取阶段让每个 worker 重复将约 `80 MB` 的特征字典加载进内存，`builders_only=True` 时仅在**纯未来特征补写通道**（`use_future_emb_loss=True, cache_features_enabled=False, cache_teacher_targets=False, snapshot_tag=None`）单独注册该构建器；**无论是从已有 v1 缓存增量升级，还是从零新建缓存，启用 `use_future_emb_loss=True` 训练前均须执行一次下方的无传感器 `dino_drift_future_emb_v1.gz` 提取命令**。
- **数据来源与校验**：从 `World4Scorer` 官方预计算脚本（[precompute_future_embeddings.py](https://github.com/World4Scorer/World4Scorer/blob/7814310e0bd65c6e21f06b81eedfec2ac9a06aa9/tools/precompute_future_embeddings.py)）生成的 `{initial_token: fp16[384]}` 字典文件按 `scene.scene_metadata.initial_token` 查找（进程级 `lru_cache` 只加载一次，并用 `copy=True` 切断大切片底层存储引用）：
  - 若命中且形状为 `(384,)`、转 FP16 后全元素有限、FP32 L2 范数 $> 10^{-6}$，写出 `{"future_emb_2s": emb.half().cpu(), "future_emb_valid": torch.tensor(True)}`；
  - 若缺失、溢出或范数退化，写出固定形状占位张量 `{"future_emb_2s": torch.zeros(384, dtype=torch.float16), "future_emb_valid": torch.tensor(False)}`。这样该 token 不会被 `CacheOnlyDataset` 丢弃，仍能正常参与其余全部损失训练（仅 $m_b = 0$ 跳过 $\mathcal{L}_{\mathrm{fut}}$）。
  - 单场景裸张量大小为 $384 \times 2 + 1 = 769\text{ B}$，含 pickle 与 gzip 头落盘约 `0.9–1.1 KiB/场景`，全量 `navtrain` 约 `100 MB`。补缓存完成后需核对训练集与验证集的收录 token 数及 `future_emb_valid` 为真的比例。
- **在线教师评分与快照互斥说明**：模块二的 $\mathcal{L}_{\mathrm{bce}}(C_{20}^{(0)})$、模块一的 $\mathcal{L}_{\mathrm{rank}}(C_{20}^{(1)})$ 及模块三的 $\mathcal{L}_{\mathrm{repair}}$ 门控均依赖**当步实时生成**的 $C_{20}^{(0)}$ 与 $G = C_{20}^{(1)}$，故标准训练配合 `supervision_mode="offline_teacher"` 与 `online_teacher_mode="score_student_only"`（若设 `supervision_mode="online_teacher"`，CRZR 的 `score_student_online` 会自动同步开启当步双组在线评分）；CRZR 配置禁止挂载静态学生快照 `snapshot_tag`，避免无先验标签的静态文件过滤有效缓存样本。

### 5.3 原生入口标准运行命令（零入口改动）

```bash
# 1. 在已有四摄+GT+教师 64 候选缓存目录中，零传感器极速补写 dino_drift_future_emb_v1.gz
python navsim/planning/script/run_dataset_caching.py \
  agent=dino_drift_agent train_test_split=navtrain experiment_name=crzr_future_emb_cache \
  agent.builders_only=true \
  agent.config.architecture_mode=crzr \
  agent.config.cache_features_enabled=false \
  agent.config.cache_teacher_targets=false \
  agent.config.use_future_emb_loss=true \
  "agent.config.realized_future_emb_path=$NAVSIM_EXP_ROOT/realized_future_emb_navtrain_f7_camf0.pt" \
  worker=ray_distributed_no_torch \
  "cache_path=$NAVSIM_EXP_ROOT/dino_w4s_cache_v1" \
  force_cache_computation=false

# 2. 启动 CRZR-Drift 训练（复用离线 64 候选缓存 + 在线为当步 C^(0) 与 G 独立打分）
python navsim/planning/script/run_training.py \
  agent=dino_drift_agent train_test_split=navtrain experiment_name=crzr_drift_ep20 \
  agent.config.architecture_mode=crzr \
  agent.config.online_teacher_mode=score_student_only \
  agent.config.use_future_emb_loss=true \
  "agent.config.realized_future_emb_path=$NAVSIM_EXP_ROOT/realized_future_emb_navtrain_f7_camf0.pt" \
  "agent.config.teacher_checkpoint_path=$W4S_CKPT" \
  "cache_path=$NAVSIM_EXP_ROOT/dino_w4s_cache_v1" \
  use_cache_without_dataset=true force_cache_computation=false \
  dataloader.params.batch_size=16 trainer.params.max_epochs=20

# 3. 零交集 navtest 部署态评测（无教师、无 R_2s；加 agent.pdm_selection=true 测同组 Oracle PDMS）
python navsim/planning/script/run_pdm_score.py \
  agent=dino_drift_agent train_test_split=navtest experiment_name=crzr_navtest_selected \
  agent.config.architecture_mode=crzr \
  "agent.checkpoint_path='$STUDENT_CKPT'" worker=sequential \
  "metric_cache_path=$NAVSIM_EXP_ROOT/metric_cache"
```

---

## 6. 增量代码实施蓝图（7 步、11 个文件）

实施范围严格限定在以下 **11 个现有生产／配置文件**，建议按依赖自底向上分 7 步落地；现有的 [targets.py](../navsim/agents/dino_drift/targets.py#L51)（正例池筛选与 GT 固定锚点分配）、[blocks.py](../navsim/agents/dino_drift/drift_decoder/blocks.py#L76)（`DiTBlock`、`FinalLayer` 与分段线性融合）、[training.py](../navsim/agents/dino_drift/training.py#L40)（参数分组优化器、步级预热余弦退火与可训练参数 EMA）及 [dinov2_lora.py](../navsim/agents/dino_drift/image_encoder/dinov2_lora.py) 无需修改可直接复用。

| 步骤 | 涉及文件与锚点位置 | 具体实施要求与防错契约 |
|---:|---|---|
| **1. 配置与版本开关** | [dino_drift_config.py](../navsim/agents/dino_drift/dino_drift_config.py#L70)<br>[dino_drift_agent.yaml](../navsim/planning/script/config/common/agent/dino_drift_agent.yaml#L61) | 1. 新增 `architecture_mode: str = "baseline"`（可选 `"baseline" \| "crzr"`），保持旧配置默认行为 100% 不变。<br>2. 新增 `use_future_emb_loss: bool = False`、`realized_future_emb_path: Optional[str] = None`、`future_loss_weight: float = 1.0`、`rank_loss_weight: float = 0.5`、`rank_temperature: float = 1.0`、`repair_weight: float = 0.5`。<br>3. `__post_init__` 校验：`use_future_emb_loss=True` 要求 `architecture_mode == "crzr"`；当 `architecture_mode == "crzr"` 时，强制要求 `selector_type == "drivor_quality"`、`selector_num_layers == 2`、`is_seg_decoder == True`、`action_len == 4`、`action_overlap == 2`、禁止设置 `snapshot_tag`；当 `repair_weight > 0` 时校验 `gate_nc + gate_dac + gate_ttc > 0`；校验 `rank_temperature > 0` 及各新损失权重有限非负；`score_student_online` 在 `crzr + full_online` 下自动激活当步学生打分。 |
| **2. 独立未来特征缓存与无传感器分支** | [dino_drift_features.py](../navsim/agents/dino_drift/dino_drift_features.py#L65)<br>[dino_drift_agent.py](../navsim/agents/dino_drift/dino_drift_agent.py#L123) | 1. 在 `dino_drift_features.py` 新增 `DinoDriftFutureEmbTargetBuilder(config)`，`get_unique_name()` 返回 `"dino_drift_future_emb_v1"`，按进程 PID `lru_cache` 懒加载一次 `realized_future_emb_path`，以 `copy=True` 独立拷贝 `(384,)` FP16 向量并校验有限性与范数，缺键或非法值返回零向量加 `future_emb_valid=False`。<br>2. 在 `dino_drift_agent.py:get_target_builders()` 中，训练阶段（`not builders_only`）在 `cfg.use_future_emb_loss` 为真时追加该构建器；缓存阶段（`builders_only=True`）仅在 `use_future_emb_loss and not cache_features_enabled and not cache_teacher_targets and not snapshot_tag` 时单独返回 `[DinoDriftFutureEmbTargetBuilder(cfg)]`，与图像／教师提取进程解耦。<br>3. `get_sensor_config()` 在上述纯补未来特征缓存通道下直接返回 `SensorConfig.build_no_sensors()`，无需提供 `feature_cache_path`。 |
| **3. 两阶段前缀因果评分器与对数域 KL** | [selector.py](../navsim/agents/dino_drift/selector.py#L50) | 1. `TrajectoryQualitySelector` 增加 `causal_rollout: bool = False` 与 `with_future_readout: bool = False`。<br>2. `causal_rollout=True` 时，用 `prefix_encoder(12->256->256)`、`suffix_encoder(12->256->256)`、`stage1_norm=LayerNorm(256)`、`stage2_norm=LayerNorm(256)` 替换单 `trajectory_encoder(24->256->256)`；`with_future_readout=True` 时创建 `future_readout_2s = nn.Linear(256, 384)`。<br>3. 新增 `forward_rollout(candidates, scene_tokens, ego_status)`：先对 `candidates.detach()` 切分 `[:, :, :4]` 与 `[:, :, 4:]`，依次算出 `z_2s`、`z_4s`、`subscore_logits`、`selection_scores`、`selected_index`、`trajectory` 并全部返回，兼容原 `forward` 返回键。<br>4. 新增 `loss_on_gt_future(gt_poses, scene_tokens, future_emb_2s, future_emb_valid)`：校验 `future_readout_2s` 存在与有效输入全有限，在 `torch.no_grad()` 下算出 `memory = scene_norm(scene_projection(scene_tokens.float()))`，仅执行阶段一与 `future_readout_2s` 在 FP32 下算掩码余弦损失。<br>5. 新增模块级函数 `ranking_kl_loss(student_logits, teacher_logits, temperature=1.0)`：校验形状与有限性，FP32 下调用 `nav1_selection_scores`，减组内最大值后用 `F.log_softmax` 与 `F.kl_div(..., reduction="batchmean", log_target=True) * (temperature ** 2)` 实现。 |
| **4. 完整先验姿态、三段注入与公共 $\oplus$ 合成** | [prior.py](../navsim/agents/dino_drift/drift_decoder/prior.py#L44)<br>[head.py](../navsim/agents/dino_drift/drift_decoder/head.py#L18)<br>[transformer.py](../navsim/agents/dino_drift/drift_decoder/transformer.py#L121) | 1. `AnchorPrior` 保留 `integrate_xy` 不变；新增 `sample_poses(batch) -> Tensor[B,M,8,3]`：一次调用 `self(batch)` 得到加噪 XY，同时对 `mode_bank[:, 4:40:5, 2:4]` 按 `state_std[2:4], state_mean[2:4]` 反归一化、单位化后由 `atan2` 取参考航向 $\psi^{(0)}$。<br>2. `head.py` 新增公共函数 `compose_pose_residual(base_poses, residual)`，对 $\tilde{\psi} = \psi_0 + \pi\tanh(r_\psi)$ 在 $|\tilde{\psi}|\le\pi$ 时采用恒等映射、超出时用 `atan2(sin, cos)` 包裹。CRZR 模式下在 `DinoDriftHead.__init__` 中实例化 `seg_condition_mlp = nn.Sequential(nn.Linear(278, 256), nn.GELU(), nn.Linear(256, 192))` 替代 `PriorSceneCrossAttention`；前向接收外部传入的 `prior_poses` 与 `prior_rollout`，在 `_segment_condition` 内对 `z_2s, z_4s, subscore_logits` 显式 `detach` 构造 `[B,M,3,192]` 条件，`segment_poses` 重叠损失与最终 `poses` 统一调用 `compose_pose_residual`。<br>3. `transformer.py` 第 134 行改为兼容三维模式级上下文 `[B,M,H]` 与四维段级上下文 `[B,M,P,H]`：`x = x + (mode_context[:, :, None] if mode_context.ndim == 3 else mode_context)`。 |
| **5. 教师单次视觉编码与双组独立评分** | [teacher_adapter.py](../navsim/agents/dino_drift/teacher_adapter.py#L124) | 扩展 `TeacherAdapter.label(features, *, candidates=None, prior_candidates=None, native=True)`：<br>1. 保持 `@torch.no_grad()`、`eval()` 与 `autocast(enabled=False)`，每步仅对无遮挡原图做 **1 次** `model.vision` 与 `model.hist_encoding`。<br>2. 当同时传入 `prior_candidates`（$C_{20}^{(0)}$）与 `candidates`（$G = C_{20}^{(1)}$）时，**分别作为两个独立的 `[B, 20, 8, 3]` 候选组调用 `model.score`**（**严禁沿候选维拼成 `[B, 40, 8, 3]`** 以免跨组自注意力串扰），分别写出 `prior_subscore_logits` 与 `student_subscore_logits`。<br>3. 保留原有 `score_external_candidates` 与单组调用签名兼容旧路径与 `teacher_selection=True`。 |
| **6. 零阶风险修复并入匹配损失** | [drift_decoder/loss.py](../navsim/agents/dino_drift/drift_decoder/loss.py#L133) | 扩展 `matched_trajectory_loss(..., teacher_student_logits=None, repair_weight=0.0, safety_gates=(0.90, 0.90, 0.80))`：<br>1. 直接复用第 169–180 行已算出的 `nearest`、`targets`、`mass` 与 `errors`（`[B, M]`）。<br>2. 当 `repair_weight > 0` 且提供了 `teacher_student_logits [B, M, 6]` 时，在 `torch.no_grad()` 下显式取列索引 `[0, 1, 3]`（对应 `NC, DAC, TTC`）计算 $\bar{w}_{b,m} \in [0, 1]$，算出 `loss_repair = repair_weight * (violation * errors).mean()`，并在 `info` 中记录 `loss_repair`、`repair_active_fraction` 与 `repair_mean_weight`。<br>3. 当 `repair_weight == 0` 或未提供教师 logits 时，`loss_repair` 为零标量，原返回值与梯度保持逐位兼容。 |
| **7. 串联双遍模型、损失汇总与三代权重加载** | [dino_drift_model.py](../navsim/agents/dino_drift/dino_drift_model.py#L36)<br>[dino_drift_agent.py](../navsim/agents/dino_drift/dino_drift_agent.py#L78) | 1. `DinoDriftModel.forward` 在 `architecture_mode == "crzr"` 时按 **视觉编码 -> 单次采样 $C_{20}^{(0)}$ -> Pass 1（保留 $\hat{\ell}^{(0)}$ 梯度）-> 内部 `detach` 构造三段条件生成 $G$ -> Pass 2 选轨** 顺序执行；训练／开启在线验证时校验 `teacher` 非空并一次调用 `teacher.label` 取回 `prior_subscore_logits` 与 `student_subscore_logits`，汇总已乘系数的规划项 `rec + loss_repair + drift + consistency` 与 `quality_weight * loss_quality + rank_loss_weight * loss_rank + future_loss_weight * loss_future_2s`，逐项写入日志字典（始终保留 `quality_native` 供训练／验证同口径对比）。<br>2. `DinoDriftAgent._load_checkpoint` 自动识别三类结构键：① 旧单层 `legacy`（`decoder.context.query.weight`）、② 双层 `baseline`（`selector.trajectory_encoder.0.weight`）、③ 双阶段 `crzr`（`selector.prefix_encoder.0.weight`）；默认 `architecture_mode="baseline"` 可自动升级加载 `crzr` 权重，若显式指定 `architecture_mode="crzr"` 而传入 `baseline` 权重则立即抛出 `ValueError` 防误评。`resume=True` 续训时自动按权重键保留 `future_readout_2s` 与 EMA；纯部署推理（`use_future_emb_loss=False`）时，**在执行 `ema.keys() == learned` 完整性比对与 `load_state_dict(raw, strict=True)` 之前**，先从 `raw` 与 `ema` 中剔除显式的 `selector.future_readout_2s.{weight,bias}` 键，其余全部权重与锚点 buffer 维持 `strict=True` 严格校验。 |

---

## 7. 代码契约与实证验收方案

### 7.1 自动化回归契约矩阵（对应 `tests/` 下 3 个测试集，已通过）

实施完成后，在不改动公共评测脚本的前提下，由以下三个测试文件覆盖全部契约断言：

| 测试文件 | 已覆盖并通过的代码契约与边界断言 |
|---|---|
| [test_dino_drift_selector.py](../tests/test_dino_drift_selector.py#L95) | 1. **整组前缀不变性与后缀敏感性**：固定 $S_0$ 与整组 20 条候选的前四步 $C_{1:4}$，随机替换后四步 $C_{5:8}$，断言两次前向的 `z_2s` 逐元素相等，而 `z_4s` 与 `subscore_logits` 显著变化；固定候选 `0` 不变、修改候选 `1` 的前四步，验证 `z_2s[:, 0]` 因组内自注意力而变化。<br>2. **`L_fut` 梯度隔离与异常防呆**：反传 `loss_on_gt_future`，断言 `scene_tokens.grad`、`scene_projection`、`scene_norm`、`suffix_encoder`、`DecoderLayer_1`、`ego_projection` 及六个 `subscore_heads` 梯度全为 `None`，`DecoderLayer_0.self_attn` 的 Q/K 切片梯度满足 `atol=1e-7` 为零，而 `prefix_encoder`、`stage1_norm` 与 `future_readout_2s` 梯度非零有限；`future_emb_valid=False` 时损失严格为 `0`（允许被屏蔽行含 `NaN`），而有效行含 `NaN` 或未启用 `with_future_readout` 时立即抛出 `ValueError`。<br>3. **候选置换等变性与对数域 KL**：验证 20 候选任意置换下 `z_2s, z_4s, subscore_logits, selection_scores` 等变且选中轨迹不变；验证常差向量 $\hat{U}^{\mathrm{S}} = U^{\mathrm{T}} + c\mathbf{1}$ 梯度接近零、极端负效用（如 `[0, -1000]`）下 `ranking_kl_loss` 有限无 `NaN`，且任意 `NaN/±Inf` 非有限输入立即抛出 `ValueError`。 |
| [test_training_contracts.py](../tests/test_training_contracts.py#L175) | 1. **配置防呆与双遍梯度归属闭合**：验证 `baseline + use_future_emb_loss=True`、`crzr + snapshot_tag`（无论 `repair_weight/rank_loss_weight` 是否为零）等非法组合抛出 `ValueError`；单独反传先验组 `L_bce(C^(0))`，断言 `selector` 两阶段参数与 `vision` LoRA 均收到非零梯度；单独反传纯规划损失，断言 `selector` 全部参数梯度严格为 `None`。<br>2. **双重零门控打开时序**：在新建 CRZR 模型上连续执行 3 步纯规划优化，验证第 0、1 步 `scene_tokens` 规划路径梯度为零，第 2 步起变为非零有限值。<br>3. **弯道零残差逐位保姿与主区间梯度**：验证自定义均值方差锚点反归一化航向恢复、主区间零残差逐位相等（`rtol=0, atol=0`）、跨 $\pm\pi$ 接缝包裹与导数一致，且 `overlap_loss == 0`。<br>4. **模块三修复边界**：验证 `repair_weight=0` 时损失与梯度逐位还原基线；验证安全合规候选（$\bar{w}_{b,m}=0$）无附加修复梯度；验证静止支撑及列索引 `[0, 1, 3]` 精确映射且总损失只加一次。 |
| [test_migration.py](../tests/test_migration.py#L139) | 1. **纯未来特征缓存补写与隔离**：验证 `builders_only=True, cache_features_enabled=False, cache_teacher_targets=False, use_future_emb_loss=True` 且不设 `feature_cache_path` 时，`get_sensor_config()` 请求零传感器、仅输出 `dino_drift_future_emb_v1.gz`、单进程只读一次特征库、已有三份 `.gz` 字节不变，且图像／教师提取通道不混入未来特征构建器。<br>2. **教师单次视觉双组独立评分**：验证 `TeacherAdapter.label` 对同一批图像仅调用 1 次 `vision` 与 `hist_encoding`，并对 $C_{20}^{(0)}$ 与 $G$ 作为两个独立 20 候选组分别调用 `score`（与单组独立调用一致，拒绝 40 候选混组偏差）。<br>3. **三代 Checkpoint、防降级误评与无教师部署**：验证旧单层、基线双层、新版 CRZR 三种 checkpoint 自动识别严格加载，且显式 `architecture_mode="crzr"` 拒绝误加载 `baseline` 权重；验证带 `future_readout_2s` 与 `ema_state_dict` 的 Lightning checkpoint 既能 `resume=True` 完整续训，也能在无教师部署模式下剥离读出头并使用 EMA 权重推理。 |

### 7.2 零混淆实验归因矩阵（面向 `navtest` 实测阶段）

如 [基线技术报告](./DINO_DRIFT_TECHNICAL_REPORT.md#L228) 所核实，`World4Scorer` 公开权重训练覆盖了本地 `navtrain` 划出的全部 214 个验证 log，故所有实质性方法收益对比必须在零交集的 **`navtest`（136 个 log）** 上，固定同一批缓存、同一随机种子与 20 epochs 训练配方按增量梯队评测：

| 实验编号 | 配置增量（相对 `DinoDrift` v1） | 主要检验假设 | 核心观测指标 |
|---|---|---|---|
| **E0（基线）** | `architecture_mode=baseline` + `score_student_only` | 建立包含当步学生 20 候选在线六项 BCE 的强基线，排除离线 `64 -> 20` 分布偏移干扰 | `Oracle PDMS`、`Selected PDMS`、选轨遗憾 $\Delta_{\mathrm{sel}} = \mathrm{Oracle} - \mathrm{Selected}$ |
| **E1（模块一）** | 在 E0 上启用两阶段前缀因果评分器 + $\mathcal{L}_{\mathrm{fut}}$（`+2.0 s`）+ $\mathcal{L}_{\mathrm{rank}}$（同一组候选固定重评与端到端各测一次） | 验证前缀视觉预测监督与对数域列表排序能否独立压低选轨遗憾 $\Delta_{\mathrm{sel}}$ | 固定候选集上的 $\Delta_{\mathrm{sel}}$ 变化、`Selected PDMS` |
| **E2（模块一+二）** | 在 E1 上启用完整先验航向 + 双遍分段对口 `Diagnose-then-Drift` + 自车系残差合成 $\oplus$（设 $\lambda_{\mathrm{rep}}=0$） | 验证推理期先验风险诊断与航向保姿残差能否抬高生成器候选质量上限 | `Oracle PDMS`、先验越界候选修正后 `DAC/NC` 恢复率、单帧 GPU 延迟 |
| **E3（完整 CRZR-Drift）** | 在 E2 上启用零阶风险门控支撑集修复 $\mathcal{L}_{\mathrm{repair}}$（$\lambda_{\mathrm{rep}}=0.5$） | 验证同组零阶安全赤字加权能否进一步减少弱模式越界／擦碰且不伤进度与多模态覆盖 | `Oracle PDMS`、`Selected PDMS`、子项 `NC / DAC / TTC / EP / Comfort` 拆解 |
