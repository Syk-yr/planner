# Frontier 单视觉骨干 + 单解码器架构与正式实测报告

2026-12-16 · 所有数据处理统一经由 `navsim/planning/script/run_dataset_caching.py`（`scripts/data/prepare_dino_drift_frontier.sh`），所有训练统一经由 `navsim/planning/script/run_training.py`（`scripts/training/run_dino_drift_training.sh`）。

本阶段彻底移除了部署期的第二套 W4S 视觉骨干（`ref.vision`，`-22.7M`）、第二套 64 锚点轨迹解码器（`trajectory_decoder + traj_head`，`-6.2M`）、Shepard 锚点流形启发式、`SetFusionHead` + `kin(92)` 追速捷径，以及训练-测试失配的 `0.65/0.35` 硬编码共识；**测试期严格单视觉骨干 + 单轨迹解码器**，离线教师**仅为 `World4Scorer`（`w4s_navsim_ep23.ckpt`）**。

## 1. 一阶段 CRZR 续训核查

远端 `crzr_drift_ep30` 从 `crzr_drift_ep19.ckpt`（`93.68438`）将 `max_epochs` 从 20 延长至 30 续训，由于 `WarmupCosine` 在 Epoch 20 将学习率从 `1e-6` 抬升 54× 至 `5.4e-5`，Epoch 20 在本机全量 12,146 场景正式 `navtest` 上降至 **93.55672**（`-0.12767`，`NC/DAC/TTC/EP` 全线下降）。已停掉远端续训进程，锁定 **`crzr_drift_ep19.ckpt`（93.68438，20 候选 Oracle 98.12158）** 作为唯一一阶段生成器。

## 2. 单视觉骨干 + 单解码器 `FrontierScorer` 架构

核心实现：[frontier_scorer.py](../navsim/agents/dino_drift/frontier_scorer.py)

部署期前向仅包含两步轻量模块（总参数 **37.2M**，相对双 ViT `67.14M` 减少 **44.6%**；权重 **148.99 MB**；RTX 6000 单帧中位延迟 **238–241 ms**，较双 ViT `471.38 ms` 提速 **~2.0×**；原始图像与缓存特征 FP32 最大差 **`0.00e+00`**）：

1. **`SceneAdapter`（`0.68M` 参数，1 层 64-token 寄存器混合 Transformer）**：
   - CRZR 与 World4Scorer 共享冻结的 DINOv2-S/14 基座，仅存在通道旋转与每相机 16 寄存器的槽位重排。
   - 仅用 1 层跨 token 自注意力 + 训练侧闭式 Ridge 初始化，在完全未见的 4,539 场景（15 段驾驶记录）上即可将 CRZR 单视觉骨干的 `S_crzr` 对齐到 `S_w4s`，达到 **$R^2 = 0.9769, \cos = 0.9898$**（每相机独立线性投影 `PerViewTokenMix_1L` 可达 $R^2 = 0.9783, \cos = 0.9904$）。
2. **`_WorldModelTrunk`（`5.5M` 参数，20 候选直接打分）**：
   - 初始化自 World4Scorer 的 `pos_embed + 4层 future_predictor + 5 路活跃分项头（NC, DAC, TTC, EP, C）`，**无 `vision`、无 `trajectory_decoder`、无 `traj_head`、无 64 锚点**，直接对 CRZR 生成的 20 条候选做 `20×20` 注意力打分。
   - 训练期使用唯一离线教师 `World4Scorer`（仅存于 `_train_refs`，导出时完全不写入 `frontier.ckpt`）提供 `S_w4s` 视觉表征、`q_wm` 世界模型隐态和 5 通道 `ref_logits` 监督，并配合：
     - **Radon-Nikodym OOS 校正的对称共轭 Beta-Binomial 条件链式 BCE**（精确 `5:5:2` 权重 `w = (1, NC, G, G, 0.4G)`）
     - **均衡列表级期望 PDMS 遗憾**（覆盖全部 100% 场景，安全失败场景权重 `1.0`、全安全纯 EP 场景权重 `0.25`）
     - **FPD-Drive SASC 安全间隔损失**（PDMS 加权的 safe vs unsafe 成对间隔）
     - **训练期单层标量辅头 `aux_head`**（打破饱和 logit 梯度塌缩，导出 `frontier.ckpt` 时彻底剥离）
   - 训练与测试执行**100% 同一前向公式**（`consensus_weight = 1.0`，零 train-test mismatch）。

## 3. 正式全量 `navtest` 实测（12,146 场景，44 段未见记录，原始 RGB 图像）

| 模型 | 部署架构 | 参数量 / 权重 | RTX 6000 中位延迟 | 隔离 `val` (4,539) | **正式 `navtest` PDMS** | Δ vs CRZR (`p`) | NC | DAC | TTC | EP | saved / lost |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 一阶段 CRZR (`ep19`) | 1 ViT + 1 Dec | 30.70M / 123 MB | ~230 ms | 94.1729 | 93.68438 | — | 99.111 | 98.650 | 96.435 | 90.610 | — |
| CRZR 续训 (`ep20`) | 1 ViT + 1 Dec | 30.70M / 123 MB | ~230 ms | — | 93.55672 | -0.12767 | 99.082 | 98.534 | 96.427 | 90.451 | — |
| 双 ViT 参考 (`ep6`) | 2 ViT + 2 Dec | 67.14M / 269 MB | 471.38 ms | 95.2935 | 93.96774 | +0.28336 (`0.999`) | 99.098 | 98.757 | 96.303 | 91.242 | 56 / 43 (+13) |
| **`stage_a_pure_wm_b25`** | **1 ViT + 1 Dec** | **37.20M / 149 MB** | **~238 ms** | 94.9387 | **93.92181** | **+0.23743 (`0.991`)** | 99.066 | 98.749 | 96.188 | **91.268** | **63 / 55 (+8)** |
| `stage_a_v5_sasc1_swa` | **1 ViT + 1 Dec** | **37.20M / 149 MB** | **~238 ms** | **95.0509** | **93.90915** | **+0.22477 (`0.981`)** | 99.028 | **98.781** | **96.303** | 91.100 | 62 / 53 (+9) |
| `stage_a_pure_wm_c80` | **1 ViT + 1 Dec** | **37.20M / 149 MB** | **~239 ms** | 94.8452 | **93.88304** | **+0.19866 (`0.981`)** | **99.078** | 98.749 | 96.221 | 91.166 | 51 / 45 (+6) |

- 所有单视觉骨干 + 单解码器版本均严格超过 `93.86` 下限；最佳版本 **`stage_a_pure_wm_b25`（93.92181）** 相比 CRZR 提升 **`+0.23743`**（44 段记录配对 95% CI `[+0.0432, +0.4380]`，`p = 0.9914`），与双 ViT 参考模型（93.96774）仅差 `-0.04593`（`p = 0.3286`，统计无显著差异），且在 11,844 个双方非零场景上已反超双 ViT `+0.0082`、`EP` 反超 `+0.026`，同时参数量减少 44.6%、推理速度提升 ~2×。
- 实证上限定位：在**冻结一阶段 CRZR 视觉编码器（仅 64 个模仿学习寄存器）+ 固定 20 候选池**的前提下，单 ViT（93.92）乃至双 ViT + 3 专家 `v13_standard`（93.998）均收敛在 `~93.92–94.00` 区间。要进一步突破 `94.1 → 95.0`，必须打破上游冻结视觉与 20 候选池瓶颈（在闭环 PDM + 未来特权监督下端到端微调单 ViT LoRA 并扩展闭环校准后的候选支撑集，如 FPD-Drive / CLOVER 路线）。

## 4. 复现命令

```bash
ssh syk@222.27.81.100
cd /home/syk/planner

# 1. 纯数据处理（经由 navsim/planning/script/run_dataset_caching.py，自动复用有效缓存）
NUM_WORKERS=20 bash scripts/data/prepare_dino_drift_frontier.sh
FRONTIER_STEP=w4s-scene bash scripts/data/prepare_dino_drift_frontier.sh

# 2. 纯训练与导出（经由 navsim/planning/script/run_training.py）
bash scripts/training/run_dino_drift_training.sh frontier
```
