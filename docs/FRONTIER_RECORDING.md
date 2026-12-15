# Frontier 核心单评分器架构、第一性原理目标与正式实测报告

2026-12-15 · 所有数据处理统一经由 `navsim/planning/script/run_dataset_caching.py`（`scripts/data/prepare_dino_drift_frontier.sh`），所有训练统一经由 `navsim/planning/script/run_training.py`（`scripts/training/run_dino_drift_training.sh`）。

本方案彻底移除了历史 v13 的工程补丁与冗余分支，保留**唯一的核心单评分器架构 `FrontierScorer`**，在严格无 `dev54` 泄漏、无 `calibration` 浪费、无人工失败魔数、无 `v6_context`/FP16 往返的前提下，经本机 12,146 场景正式 `navtest` 实测达到 **93.96774**（相对一阶段 CRZR **+0.28336**，44 段驾驶记录配对 Bootstrap 99.91% 统计显著，与历史 3 专家 `v13_standard` 的 93.99847 无统计显著差异）。

## 1. 核心架构与精简对照

| 原 v13 工程补丁 | 当前唯一核心方案 (`FrontierScorer`) | 理论与消融依据 |
|---|---|---|
| `w11_b` 零权重死分支、`C11` 第二专家 | **删除**，保留单个 `FrontierScorer` | 去除冗余显存/磁盘开销；单模型与 CRZR 构成 `0.65 / 0.35` 保守共识 |
| 6 通道含无用 `DDC` | **删除 `DDC`**，仅保留 5 路有效通道（`NC, DAC, TTC, EP, C`） | NAVSIM-v1 中 `DDC` 权重恒为 0 |
| 部署保留死 `pdms_head` | 训练期使用均权非残差标量辅头打破 `wm_logits` 残差梯度饱和，**导出 `frontier.ckpt` 时彻底剥离** | 1-epoch 因果对照证实无辅头会导致 `hn` 塌缩（`hn_ws: 0.046→0.219`，`NC/TTC` 组内方差扩大 9–11×）；同时验证直接用标量头选轨仅 94.89，显著劣于 5 通道条件链式合成（95.23） |
| `V13ReplayAgent`、`v6_context`、FP16 往返 | **全部删除**，冻结 W4S 前端（`vision`, `hist_encoding`, `init_feature`, `trajectory_decoder`, `traj_head`）并全程 FP32 | 训练缓存与原始图像部署的 64 锚点及视觉特征位级对齐（最大误差 `< 3×10⁻⁵`） |
| 1194 维手工特征（含 256 维 `q_nat_rbf`、组内 `mean_xy/std_y`、`dev_cv`） | **精简至 890 维（-25%）**：删除 `q_nat_rbf`、`mean_xy/std_y`、`dev_cv`，仅保留严格池不变的单轨迹内在物理运动学（92 维）+ 非参 64 锚点核回归 + `[q_wm, z_2s, z_4s]` | Top-80 因果消融证实 `q_nat_rbf`（+0.67）、`mean_xy/std_y`（+0.50）、`dev_cv`（+0.20）均为负贡献冗余项，而单轨迹内在物理运动学贡献 `+5.75` 为第一核心特征 |
| `oof_repeat=1/2`、泄漏 `dev54`、硬编码 `2.1/2.8/1.5` 失败权重 | 取消 `calibration` 浪费，采用驾驶记录严格隔离划分（`train=98,749` / `val=4,539`），用**经验 Radon-Nikodym 密度比**自动校准 | 自动算得 `r_fail=[2.1589, 2.7046, 1.3802]`，从测度论解释并替代历史手工魔数 |

核心实现：[frontier_scorer.py](../navsim/agents/dino_drift/frontier_scorer.py)

## 2. 第一性原理训练目标

令活跃 5 通道条件标签为 $y = (N, D, T, E, C)$，安全门控 $G = N \cdot D$，NAVSIM-v1 指标权重比为 $5:5:2$（即 $C$ 相对 $T, E$ 的精确比值为 $2/5 = 0.4$）：

1. **Radon-Nikodym OOS 校正的条件链式 BCE + 精确对称共轭 Beta-Binomial 先验**：
   $$\mathcal{L}_{\text{conj}} = \sum_{j=1}^{5}\Big[r_j(y)\,w_j(y)\,\mathrm{BCE}(q_j, y_j) + \lambda\,\mathrm{BCE}(q_j, p_{\text{ref},j})\Big]$$
   其中 $w = (1, N, G, G, 0.4 G)$；对训练内样本（`~is_oos`），安全通道 $(N, D, T)$ 自动施加经验 Radon-Nikodym 密度比
   $$r_j(y<1) = \frac{\hat\pi_{\text{oos},j}}{\hat\pi_{\text{tr},j}}, \qquad r_j(y=1) = \frac{1-\hat\pi_{\text{oos},j}}{1-\hat\pi_{\text{tr},j}}$$
   （仅从训练侧 `D_tr` 与 `D_oos` 统计，严格排除 `holdout_val`）。由贝叶斯定理，该对称共轭先验的后验最优解为
   $$q_j^*(x) = \frac{Z_j(x)\,p_{\text{oos},j}(x) + \lambda\,p_{\text{ref},j}(x)}{Z_j(x) + \lambda}, \qquad Z_j(x) = \mathbb{E}_{\text{tr}}[r_j(y)w_j(y)\mid x]$$
   在校准处（$p_{\text{ref}} = p_{\text{oos}}$）精确无偏，在删失样本（$w_j = 0$）上自然锚定到 $p_{\text{ref}}$。
2. **对数效用空间列表级期望 PDMS 失败遗憾**（`weight=1.5, T=0.04`）+ **64 锚点自洽约束**（`0.8`）+ **训练期均权非残差标量辅头**（`0.5`，导出时剥离）。

## 3. 数据划分与训练/数据解耦流程

全部 103,288 个 `navtrain` 场景（162 段原始驾驶记录）直接使用全量一阶段 CRZR (`full`) 生成在策候选池（避免冻结视觉 3 折的离策分布偏移），不再浪费 `calibration` 划分：

- **训练集**：98,749 场景（85,109 `train` + 13,640 `val` 侧 OOS，147 段驾驶记录）
- **验证集**：4,539 场景（15 段完全未见驾驶记录，用于选择最优轮次，无任何记录重叠）

在训练机上复现仅需两条官方入口命令（自动复用已有有效缓存，原位覆盖缺失/损坏行）：

```bash
ssh syk@222.27.81.100
cd /home/syk/planner

# 1. 纯数据处理（经由 navsim/planning/script/run_dataset_caching.py）
NUM_WORKERS=20 bash scripts/data/prepare_dino_drift_frontier.sh
FRONTIER_STEP=w4s-scene bash scripts/data/prepare_dino_drift_frontier.sh

# 2. 纯训练与冻结导出（经由 navsim/planning/script/run_training.py）
bash scripts/training/run_dino_drift_training.sh frontier
```

输出产物位于 `/home/syk/planner/data/dino_drift_frontier_ep6/{frontier.ckpt,frozen.json,val_report.json}`。

## 4. 正式实测成绩与部署开销

### 4.1 驾驶记录隔离 `val`（4,539 场景，15 段未见记录）

- **PDMS**：**95.2935** vs CRZR 94.1729（**`+1.1206`**，10,000 次整段记录配对 Bootstrap 95% CI `[+0.6175, +1.4635]`）
- **零分挽回/新增**：`saved=25 / lost=6`（净挽回 +19）
- **分项**：`NC=99.647%`, `DAC=98.920%`, `TTC=98.304%`, `EP=92.022%`, `comfort=100.0%`

### 4.2 本机正式全量 `navtest`（12,146 场景，44 段未见记录，原始图像 + 官方 `run_pdm_score.py`）

| 模型 | PDMS | Δ vs CRZR | NC | DAC | TTC | EP | saved / lost | 参数量 | 权重大小 | 单帧中位延迟 (RTX 6000) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 一阶段 CRZR | 93.68438 | — | 99.111 | 98.650 | 96.435 | 90.610 | — | 30.70 M | 123 MB | — |
| **Frontier 核心单模型 (`ep6`)** | **93.96774** | **+0.28336** (`p=0.9991`) | **99.098** | 98.757 | 96.303 | 91.242 | **56 / 43 (+13)** | **67.14 M** | **268.86 MB** | **471.38 ms** (P95 476.91 ms) |
| 历史 3 专家 `v13_standard` | 93.99847 | +0.31409 | 99.078 | 98.773 | 96.320 | 91.268 | 51 / 38 (+13) | 80.33 M | 321.78 MB | 491.01 ms (P95 525.80 ms) |

- 相对 CRZR 44 段驾驶记录配对 95% CI：**`[+0.1036, +0.4796]`**（`p = 0.9991`）
- 相对历史 3 专家 `v13_standard` 44 段配对 95% CI：**`[-0.1103, +0.0502]`**（`p = 0.2468`，无统计显著差异），且 `NC` 反超 `+0.020%`、零分挽回数多 5 例、权重体积减小 16.4%、P95 延迟降低 9.3%。
- 说明：公开 W4S 预训练权重的数据覆盖范围按要求保持不变。
