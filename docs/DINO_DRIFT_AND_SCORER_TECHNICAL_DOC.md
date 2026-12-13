# DINO-Drift (CRZR) 从零训练与第二阶段 Scorer 单独训练技术文档

> 适用代码仓库：`/home/syk/workspace/planner-navsim`（分支 `planner-navsim`，提交 `33b0f06`）  
> 核心代码目录：`navsim/agents/dino_drift/`  
> 关联实验记录：
> - 第一阶段从 `ep0` 训练：`/home/syk/workspace/planner-navsim/exp/crzr_drift_ep20/2026.12.08.22.25.45`
> - `navtest` Oracle 上界评测：`/home/syk/workspace/planner-navsim/exp/crzr_drift_ep20_val/2026.12.11.14.28.04`

---

## 一、全局训练范式与三种配置模式对比

当前 `planner-navsim` 中的 `DinoDriftAgent` 是一个面向 NAVSIM-v1（未来 4.0s、0.5s 间隔、8 个自车局部系位姿 `(x, y, heading)`）的**纯四摄（F0/B0/L0/R0）+ 自车状态**端到端多模态轨迹生成与评分选轨规划器。

在 `scripts/training/run_dino_drift_training.sh` 与 `DinoDriftConfig` 中，主要包含以下三种核心训练配置（以及 `offline_pdm`、`gt_only`、`online_teacher`、`anchor_cls` 等消融开关）：

| 维度 | 1. `baseline`（单遍生成基线） | 2. `crzr`（Stage 1：从 `ep0` 双遍因果联合训练） | 3. `pdm`（Stage 2：冻结视觉与 Planner 单独训 Scorer） |
|---|---|---|---|
| **启动子命令** | `run_dino_drift_training.sh baseline` | `run_dino_drift_training.sh crzr` | `run_dino_drift_training.sh pdm`（**当前脚本无参默认**） |
| **`architecture_mode`** | `baseline` | `crzr` | `crzr` |
| **`supervision_mode`** | `offline_teacher` | `offline_teacher` | `pdm_selector` |
| **`online_teacher_mode`** | `off` | `score_student_only` | `off` |
| **权重初始化来源** | `World4Scorer` 视觉权重（`w4s_navsim_ep23.ckpt`），解码器与评分器从零初始化 | `World4Scorer` 视觉权重（`w4s_navsim_ep23.ckpt`），解码器与评分器从零初始化 | 第一阶段 `crzr_drift_ep20` 的 **EMA 权重**（`agent.checkpoint_path`） |
| **可训练模块** | 视觉 LoRA/scene_embeds/neck/view_emb + 解码器 + 双层评分器（`8.11M` 可训） | 视觉 LoRA/scene_embeds/neck/view_emb + 分段解码器 + 双阶段因果评分器 + 双训练读出头（约 `8.00M` 可训） | **仅 Pass-2 `selector`（含双训练读出头，约 `4.00M` 可训）**；`vision`、`decoder`、Pass-1 `prior_selector` 全部冻结且强制 `.eval()` |
| **推理计算流** | 采样 20 锚点 XY -> `PriorSceneCrossAttention` -> 分段解码器一步生成 20 轨迹 -> 评分器一次打分选优 | 采样 20 锚点 `(x,y,ψ)` -> **Pass-1 评分诊断** -> `MLP_seg` 注入潜状态与先验风险 -> 分段解码器保姿残差修正 -> **Pass-2 评分选优** | `fixed_candidates`（冻结视觉 + 冻结 `prior_selector` Pass-1 + 冻结解码器，FP16 产出固定 20 候选） -> **精调后的 Pass-2 `selector` 打分选优** |
| **正样本池去重与权重** | 各向同性欧氏距离 `>= 0.25m`（`dedup_lat_scale=0`），`utility_softmax` 赋权 | 场景共享对称尺度（横向 `0.9m`、纵向 `max(1.0m, 0.1*max_travel)`），`uniform` 等权（GT `0.6`，教师均分 `0.4`） | 不训生成器，直接消费离线缓存中固定 20 条候选轨迹的真实 PDM 仿真子分与总分 |
| **生成端损失** | 固定锚点绑死 GT（`0.905`）+ 19 弱模式最近邻（`0.095`）+ `0.05*L_drift` + `0.1*L_consistency` | 一对一匈牙利主覆盖 `0.95*L_cover` + 先验就近安全归拢 `0.05*L_unmatched` + `0.05*L_drift` + `0.1*L_consistency` | 无（生成器完全冻结） |
| **评分与世界模型损失** | 仅教师原生 64 候选软标签蒸馏 `BCE_64` | 三组软标签 `(BCE_64 + BCE_prior20 + BCE_final20)/3` + `0.5*L_rank` + `1.0*L_future_2s` + `0.5*L_latent_distill` | 真值安全 BCE（`NC,DAC,TTC`）+ 安全掩码真值 `EP` BCE + `0.5*L_rank_pdm`（真值 PDMS KL）+ `0.1*L_teacher_aux`（`DDC,Comfort`）+ `0.5*L_latent_distill` + `1.0*L_future_2s` |
| **数据读取与选模策略** | `CacheOnlyDataset` 读 `.gz` 像素与教师缓存，默认按周期保存 checkpoint | `CacheOnlyDataset` 读 `.gz` 像素/GT/教师/未来特征/教师视觉 token 缓存 | `FixedPoolDataset` 读预计算的 `.npz` 候选池（无需过视觉主干与模拟器），验证 `batch_size=1` 按 **`val/selected_pdms` 最大化** Top-1 选模 + `EarlyStopping(patience=5)` |

> **关键代码变更提醒**：在提交 `33b0f06`（`2026-12-11 12:58`）之后，`scripts/training/run_dino_drift_training.sh` 的无参默认模式已从 `crzr` 改为 `pdm`。因此**从 `ep0` 开始训练完整模型时，必须显式传入 `crzr` 参数**。

---

## 二、`navtest` 测试高分（`0.9812`）异常归因与变量合规性审计

针对基于 `exp/crzr_drift_ep20/2026.12.08.22.25.45/.../epoch=19-step=425560.ckpt`（即 `exp/ckpt/dino_drift_ep19.ckpt`，MD5 校验一致：`7e0283be65c2872f296fec8f342a9c35`）在 `exp/crzr_drift_ep20_val/2026.12.11.14.28.04` 中跑出 **`0.981216`** 超高分的问题，代码与数据审计结论如下：

### 2.1 核心结论

1. **训练阶段（`crzr_drift_ep20`）完全合规，无任何测试集数据或违规未来变量泄漏。**
2. **测试阶段（`crzr_drift_ep20_val`）引入了严禁用于常规传感器推理评测的诊断开关 `agent.pdm_selection=true`。** 该开关在评测选轨时直接调用了 `metric_cache_navtest` 中的**测试集真值未来环境信息**，对模型生成的 20 条候选轨迹逐条做闭环真值仿真并取最高分（即评测的是 **20 模态生成上界 `Oracle PDMS@20`**，完全跳过了模型的学习型 `TrajectoryQualitySelector` 选轨头）。

### 2.2 测试阶段引入真值变量的完整证据链

1. **评测参数配置记录**：
   - `exp/crzr_drift_ep20_val/2026.12.11.14.28.04/code/hydra/overrides.yaml` 与 `scripts/evaluation/run_drift.sh` 中明确传入了 `agent.pdm_selection=true`。
   - 注：评测命令虽未显式传 `agent.config.architecture_mode=crzr`，但 `DinoDriftAgent._load_checkpoint()`（`dino_drift_agent.py:92-112`）通过检查权重键 `"selector.prefix_encoder.0.weight"` 自动将架构修正为 `"crzr"` 并加载了 `ema_state_dict`，因此候选轨迹生成本身无架构错配。
2. **代码分支切换与真值变量注入**：
   - `pdm_selection=true` 将 `agent.requires_metric_cache` 设为 `True`（`dino_drift_agent.py:59`）。
   - 在 `navsim/planning/script/run_pdm_score.py:85-89` 中，评测器跳过常规传感器接口 `agent.compute_trajectory(agent_input)`，转而执行：
     ```python
     _, pdm_result, _ = select_pdm_trajectory(
         metric_cache, agent.compute_trajectory_candidates(agent_input),
         simulator.proposal_sampling, simulator, scorer,
     )
     ```
   - `select_pdm_trajectory`（`navsim/evaluate/pdm_score.py:108-136`）对全部 20 条候选轨迹逐条运行 `pdm_score(metric_cache, ...)`，在**决定选哪条轨迹**时直接使用了 `MetricCache`（`metric_cache.py:22-32`）中的三类评测真值：
     - `metric_cache.observation`：未来 4.0 秒（40 步 × 0.1s）所有周围交通参与者的真实历史与未来边界框轨迹（真值碰撞 `NC` 与 `TTC` 判定）；
     - `metric_cache.drivable_area_map`、`centerline`、`route_lane_ids`：高精地图可行驶区域与真实路线中心线（真值 `DAC`、`DDC` 与 `EP` 判定）；
     - `metric_cache.trajectory`：在真值环境上运行的 PDM-Closed 参考轨迹（真值 `EP` 归一化分母）；
     最后通过 `best_idx = int(scores.argmax())` 直接挑出实测 PDMS 最高的一条轨迹。
   - 官方提交打包入口 `navsim/planning/script/run_create_submission_pickle.py:33-35` 对此有硬性拦截：一旦检测到 `agent.requires_metric_cache == True` 会立即抛出 `ValueError`。
3. **日志与 CSV 结果实锤**：
   - Worker 日志（`exp/crzr_drift_ep20_val/2026.12.11.14.28.04/logs/*__run_pdm_score.log` 第 2 行）均输出告警：`PDM candidate selection uses metric-cache observations; results include offline reranking.`
   - 结果表 `2026.12.11.15.23.28.csv` 中全部 12,146 个测试场景均包含 `pdm_selection = True` 列，各项子分均值达到典型 Oracle 上界特征：`NC=0.9990, DAC=0.9978, TTC=0.9943, Comfort=1.0000, EP=0.9638, DDC=0.9793, Score=0.9812`。

### 2.3 训练阶段逐项合规性核验结果

| 核验项 | 代码与数据核验结果 | 是否存在泄漏 |
|---|---|---|
| **训练/测试划分交集** | `crzr_drift_ep20` 的 `navtrain`（训练 85,109 + 验证 18,179）与 `navtest`（136 个 log、12,146 个 token）比对：**Log 交集 = 0，Token 交集 = 0** | **无泄漏** |
| **传感器特征构建器** | `DinoDriftFeatureBuilder` 仅读取当前帧（`cameras[-1]`）四路 RGB、静态相机内外参与历史 4 帧 `ego_status [4,11]`（`full_history_status=false` 仅取当前帧 11 维 `[pose, vel, acc, command]`），无未来帧或真值障碍物输入 | **无泄漏** |
| **`+2s` 实测视觉特征库** | `realized_future_emb_navtrain_f7_camf0.pt`（103,288 个 token）与 `navtest` Token **交集 = 0**；仅在训练/验证 `loss_on_gt_future` 旁路中使用（对 `scene_tokens` 与 `ego_status` 执行 `torch.no_grad()`），推理加载时 `future_readout_2s` 权重被自动剥离 | **无泄漏** |
| **冻结教师权重与视觉缓存** | `w4s_navsim_ep23.ckpt` 基于 `navtrain` 训练（与 `navtest` 136 个 log 零交集）；`teacher_scene_tokens` 仅在 `targets is not None` 时加速在线打分，推理期 `TeacherAdapter` 完全不实例化，`latent_readout` 权重在部署加载时同步剥离 | **无泄漏** |
| **先验锚点资产** | `anchor_traj_20.pt` 为固定 20 模态增量统计量，推理期使用固定常数种子 `Generator().manual_seed(0)` 生成的 `eval_noise` | **无泄漏** |

**工程意义**：`0.9812` 证明了第一阶段 `crzr_drift_ep20` 的 **20 模态轨迹生成器具备极高的有效候选上限（`Oracle PDMS@20 = 98.12%`，验证集 `val/oracle_ade` 亦达到 `0.2556 m`）**；要测得模型真实的闭环自选分数（`Selected PDMS`），需在评测时保持默认 `agent.pdm_selection=false`。`Oracle PDMS@20` 与 `Selected PDMS` 之间的差值（Oracle Regret）正是第二阶段单独训练 `pdm_selector` 的直接优化目标。

---

## 三、阶段一：从 `ep0` 开始训练 `dino_drift`（CRZR 模式）技术方案

### 3.1 架构与算法设计

```mermaid
flowchart TD
    Img["当前帧四路 RGB [B,4,3,672,1148]"] --> Vision["DINOv2 ViT-S/14-reg4 (冻结主干 + Q/V rank-32 LoRA + 每相机16个 scene token + view_embedding)"]
    Vision --> Scene["场景记忆 S0 [B,64,256]"]
    Ego["当前帧自车状态 s0 [B,11]"] --> Sel1
    Prior["AnchorPrior 单次采样带航向先验 C^(0) [B,20,8,3]"] --> Sel1["Pass-1: TrajectoryQualitySelector (因果两阶段)"]
    Scene --> Sel1
    Sel1 -->|"sg(z_2s, z_4s, sigmoid(logits^(0)))"| Cond["分段时域条件 MLP_seg (278 -> 256 -> 192)"]
    Prior -->|"归一化分段几何 (x,y,cosψ,sinψ)"| Cond
    Cond --> Dec["DriftTransformerSegMode (3层 DiT, 3个重叠4步段) + 保姿残差合成 ⊕"]
    Scene --> Dec
    Ego --> Dec
    Dec --> Cand["最终候选轨迹组 C^(1) [B,20,8,3]"]
    Cand -->|"detach 候选坐标"| Sel2["Pass-2: 同一个 TrajectoryQualitySelector"]
    Scene --> Sel2
    Ego --> Sel2
    Sel2 --> Out["按 NAVSIM-v1 对数效用 U 选出最优轨迹 [B,8,3]"]
```

1. **四摄视觉编码器（`FourViewEncoder`）**：
   - 输入 `cam_f0, cam_b0, cam_l0, cam_r0`（统一双三次缩放到宽 `1148`、高 `672`，训练期以 `0.7` 概率施加共享条带 `GridMask`）。
   - 主干为冻结的 `vit_small_patch14_reg4_dinov2.lvd142m`，在 12 层自注意力的 `Q` 和 `V` 上挂载 `rank=32` 的 LoRA，每路相机前置 `16` 个可学习 `scene_embeds`，经 `neck (384 -> 256)` 投影并叠加相机视角嵌入 `view_embedding [1,4,1,256]`，拼成 `[B, 64, 256]` 场景记忆。默认从 `w4s_navsim_ep23.ckpt` 加载全部 `226` 个视觉张量初始化。
2. **单次带航向锚点采样（`AnchorPrior.sample_poses`）**：
   - 对 20 个 10Hz（40 步）锚点增量施加 `Anchor-Gaussian-2` 低频余弦基乘加扰动，积分取 `0.5s..4.0s` 八步 XY，并结合原锚点参考航向 $\psi^{(0)}$ 组成 $C^{(0)} \in \mathbb{R}^{B \times 20 \times 8 \times 3}$。
3. **双阶段因果预测评分器（`TrajectoryQualitySelector`）**：
   - **阶段一（`0.5–2.0s` 单候选解耦编码）**：前 4 步位姿（12 维）经 `prefix_encoder` 后直接加上 `ego_projection(s0)`，通过不含跨候选自注意力的 `PrefixSceneAttention`（Pre-LN `CrossAttention + FFN`）查询场景记忆得到 $Z^{(2\mathrm{s})} \in \mathbb{R}^{B \times K \times 256}$，保证单候选前缀特征不受同组其他候选或后 4 步影响。
   - **阶段二（`2.5–4.0s` 跨候选交互与六项头）**：$Z^{(2\mathrm{s})} + \mathrm{suffix\_encoder}(C_{5:8})$ 经含跨候选 Self-Attention 的 `TransformerDecoderLayer` 得到 $Z^{(4\mathrm{s})}$，由 6 个独立 MLP 头（`256 -> 1024 -> 1`）预测 `(NC, DAC, DDC, TTC, EP, Comfort)` logits，并按对数效用选轨：
     $$U = \log \sigma(\ell_{\mathrm{NC}}) + \log \sigma(\ell_{\mathrm{DAC}}) + \log\!\big(5\sigma(\ell_{\mathrm{TTC}}) + 5\sigma(\ell_{\mathrm{EP}}) + 2\sigma(\ell_{\mathrm{Comfort}})\big).$$
4. **Pass-1 条件注入与分段保姿残差解码（`DinoDriftHead`）**：
   - 8 个时间步按起点 `[0, 2, 4]` 切为 3 个长度 `4`、重叠 `2` 的时间段，分别绑定停止梯度的 $[Z^{(2\mathrm{s}),(0)},\, \frac{1}{2}(Z^{(2\mathrm{s}),(0)}+Z^{(4\mathrm{s}),(0)}),\, Z^{(4\mathrm{s}),(0)}]$（256 维）、6 项先验子分概率（6 维）与本段归一化先验几何（16 维），拼成 `278` 维经 `seg_condition_mlp` 送入 3 层 `DriftTransformerSegMode`。
   - 重叠残差线性融合后，在公共自车系合成最终候选：$x = x_0 + r_x,\; y = y_0 + r_y,\; \psi = \mathrm{wrap}_{\mathrm{id}}(\psi_0 + \pi\tanh(r_\psi))$（零残差初始化时严格保持弯道锚点位置与航向）。
5. **总训练损失函数**：
   $$L_{\mathrm{total}} = 1.0\,L_{\mathrm{rec}} + 0.05\,L_{\mathrm{drift}} + 0.1\,L_{\mathrm{consistency}} + 1.0\,L_{\mathrm{quality}} + 0.5\,L_{\mathrm{rank}} + 1.0\,L_{\mathrm{future\_2s}} + 0.5\,L_{\mathrm{latent\_distill}}$$
   - **正例池构造**：GT 恒入池；缓存的 64 条教师轨迹经运动学过滤（步长 $\le 15\text{m}$、速度向量跳变 $\le 6\text{m/s}$）与安全门控（`NC>=0.90, DAC>=0.90, DDC>=0.85, TTC>=0.80`），按场景共享对称尺度（横向 $L_y=0.9\text{m}$，纵向 $L_x=\max(1.0\text{m}, 0.1\max\|T_{8,xy}\|_2)$）贪心去重至多保留 $n \le 8$ 条；GT 权重 `0.6`，$n$ 条教师正例等权均分 `0.4`（`uniform`）。
   - **$L_{\mathrm{rec}}$**：`(1 - 0.05) * L_cover + 0.05 * L_unmatched`（`L_cover` 先将最近生成模式绑给 GT，再用匈牙利算法为 $n$ 条教师正例一对一分配独立模式；未匹配模式在 `L_unmatched` 中按先验就近拉向合规教师正例集）。
   - **$L_{\mathrm{drift}}$ & $L_{\mathrm{consistency}}$**：三温度 `(0.02, 0.05, 0.2)` 吸引—排斥均值漂移场损失与相邻分段重叠步位姿 L1 一致性损失。
   - **$L_{\mathrm{quality}}$ & $L_{\mathrm{rank}}$ & $L_{\mathrm{latent\_distill}}$ & $L_{\mathrm{future\_2s}}$**：教师原生 64 候选（离线缓存）+ 学生先验 20 候选（在线教师打分）+ 学生最终 20 候选（在线教师打分）三组 BCE 均值；最终 20 候选对数效用列表 KL（$\tau=1.0$）；先验与最终两组 $Z^{(4\mathrm{s})}$ 对在线教师 256 维 `future_predictor` 表征的余弦蒸馏；GT 前 4 步 $Z^{(2\mathrm{s})}_{\mathrm{GT}}$ 对 `+2.0s` 实测前视 DINOv2 384 维特征的余弦回归。

### 3.2 `crzr_drift_ep20/2026.12.08.22.25.45` 精确训练配置

该实验在 `navtrain`（训练 `85,109` 样本 / 验证 `18,179` 样本）上从 `ep0` 完整训练 20 轮（单卡 `batch_size=4`，每轮 `21,278` 步，总计 `425,560` 步）。其 Hydra 覆盖项与关键解析参数如下：

```yaml
# Hydra CLI Overrides (exp/crzr_drift_ep20/2026.12.08.22.25.45/code/hydra/overrides.yaml)
agent: dino_drift_agent
train_test_split: navtrain
experiment_name: crzr_drift_ep20
cache_path: /home/syk/planner/data/dino_w4s_cache_v1
use_cache_without_dataset: true
force_cache_computation: false
dataloader.params.batch_size: 4          # 多卡或大显存可调至 16（总有效 batch 改变时注意步数变化）
dataloader.params.num_workers: 28
trainer.params.max_epochs: 20
agent.config.image_cache_codec: raw
agent.config.architecture_mode: crzr
agent.config.online_teacher_mode: score_student_only
agent.config.use_cached_teacher_scene: true
agent.config.use_future_emb_loss: true
agent.config.teacher_checkpoint_path: /home/syk/planner/data/ckpt/w4s_navsim_ep23.ckpt
```

核心默认超参数（由 `dino_drift_agent.yaml` 与 `default_training.yaml` 解析生效）：

| 参数分类 | 关键字段与取值 | 说明 |
|---|---|---|
| **视觉与输入** | `image_size=[1148, 672]`, `use_lora=true`, `lora_rank=32`, `num_scene_tokens_per_cam=16`, `scene_dim=256`, `use_grid_mask=true`, `ego_dim=11`, `full_history_status=false` | 四摄 ViT-S/14-reg4 + 当前帧 11 维自车状态 |
| **解码器与先验** | `hidden_dim=192`, `decoder_depth=3`, `num_heads=6`, `num_modes=20`, `is_seg_decoder=true`, `action_len=4`, `action_overlap=2` | 20 模态、3 段重叠 DiT 解码器 |
| **正例筛选与去重** | `supervision_mode=offline_teacher`, `max_teacher_positives=8`, `gt_majority_mass=0.6`, `positive_weight_mode=uniform`, `gate_nc=0.9`, `gate_dac=0.9`, `gate_ddc=0.85`, `gate_ttc=0.8`, `dedup_lat_scale=0.9`, `dedup_lon_ratio=0.1`, `dedup_lon_min=1.0` | 场景共享物理尺度对称去重 |
| **损失权重** | `rec_weight=1.0`, `relaxed_wta_eps=0.05`, `drift_weight=0.05`, `temperatures=[0.02, 0.05, 0.2]`, `consistency_weight=0.1`, `quality_weight=1.0`, `rank_loss_weight=0.5`, `rank_temperature=1.0`, `future_loss_weight=1.0`, `latent_distill_weight=0.5` | 完整 7 项 CRZR 联合损失 |
| **优化器与调度** | `agent.lr=2e-4`, `visual_lr_multiplier=0.5`（视觉组 `1e-4`）, `weight_decay=1e-4`, `warm_up_epoch=3`, `use_ema=true`, `trainer.params.precision=16-mixed` | 步级 Warmup + Cosine 退火（下限 `1e-6`/`5e-7`）+ 可训练参数 EMA |

> **实测收敛参考（`2026.12.08.22.25.45` TensorBoard）**：`train/loss_epoch` 从 `2.6655` 降至 `1.4101`；验证集离线总损失 `val/loss_offline_epoch` 从 `1.7371` 降至 `1.4739`，`val/oracle_ade_epoch` 从 `0.3465 m` 降至 **`0.2556 m`**，`val/quality_native_epoch` 从 `0.9405` 降至 `0.8164`，`val/loss_future_2s_epoch` 从 `0.1307` 降至 `0.0692`。

---

## 四、阶段二：冻结视觉和 Planner 单独训练 Scorer（`pdm_selector` 模式）技术方案

### 4.1 设计动机与双遍冻结解耦机制

第一阶段 `crzr_drift_ep20` 的评分器完全依赖 `World4Scorer` 教师软标签蒸馏，未直接接触真实闭环碰撞、可行驶区域越界与路线进度判定；而在双遍 CRZR 架构中，**Pass-1 评分器的输出直接作为分段解码器的输入条件**。若直接微调共享评分器，Pass-1 条件的变化会导致解码器生成的 20 条轨迹漂移，从而使预计算的真实 PDM 仿真标签失配。

为此，阶段二（`supervision_mode="pdm_selector"`）通过 `DinoDriftModel.enable_fixed_pool()`（`dino_drift_model.py:41-53`）实现了严格的无漂移解耦：

1. **从 Stage 1 EMA 权重热启动**：加载 `crzr_drift_ep20` checkpoint 中的 `ema_state_dict`（缺失 EMA 会报错拒绝启动），并保留第一阶段已训好的 `future_readout_2s` 与 `latent_readout` 权重。
2. **固化 Pass-1 诊断器，仅放开 Pass-2 选轨器**：
   - 执行 `self.prior_selector = deepcopy(self.selector)` 将 Pass-1 先验评估器独立拷贝保存；
   - 对整个模型执行 `self.requires_grad_(False)`，随后仅对 `self.selector.requires_grad_(True)` 解冻；
   - 重写 `model.train()`：训练期强制保持 `self.vision.eval()`、`self.decoder.eval()`、`self.prior_selector.eval()`，彻底关闭视觉 `GridMask`、解码器 `Dropout` 并锁定先验评估噪声 `eval_noise (seed=0)`。
   - **推理一致性保证**：无论离线建池还是线上 `navtest` 部署，`fixed_candidates()` 均在 `torch.autocast(dtype=torch.float16)` 下由冻结的 `(vision, prior_selector, decoder)` 产出逐位一致的 20 条候选轨迹，再交由精调后的 `self.selector` 进行最终打分与选轨。

### 4.2 真实 PDM 监督信号与防退化损失设计（`pdm_selector.py`）

离线建池脚本 `pdm_pool_cache.py` 对每个场景的固定 20 条候选调用 `score_pdm_candidate_group`（`pdm_score.py:24-47`），在真实 `PDMSimulator + PDMScorer` 中获取每条候选的 6 项仿真结果 `pdm_subscores [20, 6]` 与综合得分 `pdms [20]`。单步训练总损失为：

$$L_{\mathrm{pdm}} = \lambda_{\mathrm{qual}}\big(L_{\mathrm{NC}} + L_{\mathrm{DAC}} + L_{\mathrm{TTC}} + L_{\mathrm{EP}}\big) + \lambda_{\mathrm{rank}}\,L_{\mathrm{rank\_pdm}} + \lambda_{\mathrm{aux}}\,L_{\mathrm{teacher\_aux}} + \lambda_{\mathrm{lat}}\,L_{\mathrm{latent\_distill}} + \lambda_{\mathrm{fut}}\,L_{\mathrm{future\_2s}}$$

1. **三项安全真值加权 BCE（`NC, DAC, TTC`，列索引 `[0, 1, 3]`）**：
   - 直接拟合二值/有界仿真真值，对失败候选（`safety == 0`）施加权重 `pdm_failure_weight`（默认 `1.0`，可按需上调以强化避碰/防越界惩罚）。
2. **条件进度真值 BCE（`EP`，列索引 `4`）**：
   - 仅在同时满足无责碰撞与可行驶区域合规（`NC * DAC > 0`）的候选上计算 `EP` 的 BCE，避免碰撞/冲出道路的无效候选干扰进度头学习。
3. **真实 PDMS 组内列表排序 KL（`loss_rank_pdm`）**：
   - 仅在候选集存在分数差异（`max(pdms) > min(pdms)`）的信息场景上计算 `KL(softmax(log(pdms)/τ) || softmax(U_student/τ)) * τ^2`（`rank_loss_weight=0.5, rank_temperature=1.0`）。
   - 计算 `U_student` 时对第 6 列 `Comfort` 执行 `.detach()`（`rank_logits = cat(logits[..., :5], logits[..., 5:].detach())`），防止排序梯度在仿真舒适度恒接近 1 时扭曲舒适度头。
4. **三项教师与未来特征防遗忘正则**：
   - `loss_teacher_aux`（权重 `pdm_aux_weight=0.1`）：用冻结教师软概率继续监督 `DDC` 与 `Comfort`（列索引 `[2, 5]`）；
   - `loss_latent_distill`（权重 `latent_distill_weight=0.5`）：继续维持先验组与最终组 $Z^{(4\mathrm{s})}$ 对教师 256 维潜表征的余弦对齐；
   - `loss_future_2s`（权重 `future_loss_weight=1.0`）：继续维持阶段一 $Z^{(2\mathrm{s})}_{\mathrm{GT}}$ 对 `+2.0s` 实测视觉特征的余弦预测。

### 4.3 阶段二单独训练 Scorer 参数配置清单

```yaml
# Hydra CLI Overrides (由 scripts/training/run_dino_drift_training.sh pdm 生成)
agent: dino_drift_agent
train_test_split: navtrain
experiment_name: crzr_pdm_selector_ep20
agent.checkpoint_path: <crzr_pdm_pool/sources/epoch-19-step-425560-<sha256>.ckpt>
cache_path: <crzr_pdm_pool/<identity_hash>/sets/<manifest_hash>.json>
use_cache_without_dataset: true
force_cache_computation: false
agent.config.image_cache_codec: raw
agent.config.architecture_mode: crzr
agent.config.supervision_mode: pdm_selector
agent.config.online_teacher_mode: off
agent.config.use_future_emb_loss: true
agent.config.use_ema: true
agent.lr: 1e-4                           # 较第一阶段减半 (PDM_LR=0.0001)
agent.config.quality_weight: 1.0
agent.config.pdm_failure_weight: 1.0     # 安全失败样本权重 (PDM_FAILURE_WEIGHT)
agent.config.pdm_aux_weight: 0.1         # DDC + Comfort 教师软标签权重
agent.config.rank_loss_weight: 0.5       # 真值 PDMS 组内 KL 权重 (RANK_LOSS_WEIGHT)
agent.config.rank_temperature: 1.0
agent.config.latent_distill_weight: 0.5
agent.config.future_loss_weight: 1.0
agent.config.pdm_patience: 5             # EarlyStopping 容忍轮数
dataloader.params.batch_size: 32         # 训练 batch=32；代码自动强制验证集 val batch_size=1
dataloader.params.num_workers: 4
trainer.params.max_epochs: 20
trainer.params.strategy: auto
++trainer.params.devices: 1
```

> **选模、监控与训练结束判定机制**：
> 1. **自动早停（主终止条件，`dino_drift_agent.py:253-261`）**：验证集固定为 `scripts/training/splits/crzr_epoch12_val_512.txt`（512 个 `val_logs` 场景，由 `run_training.py:116` 强制设 `batch_size=1` 并由 `TrainableEMA` 切换为 EMA 权重评测）。Lightning 自动挂载 `EarlyStopping(monitor="val/selected_pdms", mode="max", patience=config.pdm_patience)`（默认 `pdm_patience=5`）：每轮验证后若 `val/selected_pdms` 连续 **5 个 epoch** 未刷新历史最高值，立即自动停止训练。
> 2. **最大轮数兜底（`run_dino_drift_training.sh:10,99`）**：若早停未触发，达到 `trainer.params.max_epochs`（默认 `EPOCHS=20`，即跑完 `epoch=19`）时停止训练。
> 3. **最优权重保存与有效性判据（`pdm_selector.py:67-82`、`agent_lightning_module.py:57-65`）**：`ModelCheckpoint` 仅保留 `val/selected_pdms` 最高的 Top-1 权重 `epoch=XX-pdms=0.XXXXX.ckpt` 及 `last.ckpt`。训练有效应满足峰值 `val/selected_pdms_gain > 0`（即 `val/selected_pdms > val/source_selected_pdms`），同时关注 `val/avoidable_zero_rate` 与 `val/{nc,dac,ttc}_high_score_on_failure` 下降。

### 4.4 `pdm_selector_metrics` 与 `crzr_pdm_pool` 的核心区别

| 对比维度 | `/home/syk/planner/data/pdm_selector_metrics`（实测 31 GB） | `/home/syk/planner/data/crzr_pdm_pool`（实测 7.1 GB） |
|---|---|---|
| **本质定位** | **与模型无关**的场景闭环仿真真值环境缓存（`MetricCache`） | **与特定源 Checkpoint 强绑定**的固定 20 候选池与监督训练数据集 |
| **生成与消费阶段** | 第一步前半段 `pdm_selector_metrics.py` 从 `navsim_logs/trainval` + `maps` 构建；仅供 `pdm_pool_cache.py` 仿真打分读取，**第二步训练期完全不读** | 第一步后半段 `pdm_pool_cache.py` 结合冻结 Stage-1 EMA 模型、冻结教师与 `pdm_selector_metrics` 构建；**是第二步 `FixedPoolDataset` 训练/验证唯一读取的数据源** |
| **目录与文件结构** | `<log>/<scenario_type>/<token>/metric_cache.pkl`（XZ 压缩对象，1,142 个 log 共 85,621 场景） | `ready.txt` + `sources/epoch-19-...-<sha256>.ckpt` + `<identity_hash>/sets/<manifest_hash>.json` + `<identity_hash>/<log>/<token>-<stamp>.npz` |
| **内部存储字段** | `ego_state`、未来 4s 周围真值动态框 `observation`、可行驶区域 `drivable_area_map`、`centerline`、`route_lane_ids`、PDM-Closed 参考 `trajectory` | `scene_tokens (64,256)`、`ego_status (4,11)`、固定候选 `trajectory_candidates / prior_candidates (20,8,3)`、真值 `pdm_subscores (20,6)` 与 `pdms (20,)`、教师双组潜表征 `(20,256)`、`teacher_aux_prob (20,2)`、GT `trajectory (8,3)`、`future_emb_2s (384,)` |
| **跨实验复用范围** | **跨任意模型永久复用**：更换第一阶段 checkpoint 时无需重算 | **同源模型调参永久复用**：改 `BATCH_SIZE`、`PDM_LR`、损失权重时直接跳过第一步；仅更换 Stage-1 源 checkpoint 或教师权重时需重跑第一步生成新 `<identity_hash>` 子目录 |

---

## 五、完整运行命令手册（缓存构建、两阶段训练与合规评测）

以下所有命令均在仓库根目录 `/home/syk/workspace/planner-navsim` 及 `conda activate plan` 环境下执行。请根据实际机器磁盘挂载位置设置顶层环境变量（单机本地示例使用 `/home/syk/workspace/planner-navsim/exp`，训练服务器默认 `/home/syk/planner/data`）。

### 5.0 环境变量初始化

```bash
cd /home/syk/workspace/planner-navsim
conda activate plan

export NAVSIM_DEVKIT_ROOT="$PWD"
export PYTHONPATH="$NAVSIM_DEVKIT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# 按实际机器路径设置（以下以本地工作区 + 数据盘为例）
export NAVSIM_EXP_ROOT="/home/syk/workspace/planner-navsim/exp"
export OPENSCENE_DATA_ROOT="/mnt/F/navsim"                        # 内含 navsim_logs/ 与 sensor_blobs/
export NUPLAN_MAPS_ROOT="/home/syk/workspace/Planner/dataset/nuplan/maps"
export W4S_CKPT="$NAVSIM_EXP_ROOT/ckpt/w4s_navsim_ep23.ckpt"
export FUTURE_PT="$NAVSIM_EXP_ROOT/ckpt/realized_future_emb_navtrain_f7_camf0.pt"
export DINO_CACHE="/mnt/F/dino_w4s_cache_v1"                      # 第一阶段四摄特征与教师缓存目录
```

---

### 5.1 阶段一前置：构建 `dino_w4s_cache_v1` 训练缓存（首次运行需执行）

```bash
# 1) 提取四摄像素 (raw)、标定、自车状态 + 人类 GT + World4Scorer 原生 64 候选缓存 + +2s 未来视觉特征缓存
DINO_CACHE="$DINO_CACHE" FUTURE_PT="$FUTURE_PT" IMAGE_CODEC=raw \
  bash scripts/data/run_dino_drift_caching.sh main

# 2) 预提取冻结教师的四摄视觉 token (dino_drift_scene_v1_world4scorer_1148x672_<sha>.gz)，大幅加速在线教师打分
DINO_CACHE="$DINO_CACHE" W4S_CKPT="$W4S_CKPT" BATCH_SIZE=16 NUM_WORKERS=12 \
  bash scripts/training/cache_teacher_scene_tokens.sh
```

---

### 5.2 阶段一：从 `ep0` 开始训练 `dino_drift`（CRZR 模式）

**方式 A：通过封装脚本启动（注意必须显式传入 `crzr`）**

```bash
# 注意：run_dino_drift_training.sh 内部硬编码了 NAVSIM_EXP_ROOT="/home/syk/planner/data"；
# 若在其他路径运行，可通过环境变量覆盖 DINO_CACHE / W4S_CKPT 并在尾部追加 output_dir 覆盖，或直接使用下方方式 B 原生命令。
DINO_CACHE="$DINO_CACHE" W4S_CKPT="$W4S_CKPT" BATCH_SIZE=4 EPOCHS=20 NUM_WORKERS=28 \
  bash scripts/training/run_dino_drift_training.sh crzr
```

**方式 B：等价原生 `run_training.py` 命令（完全复现 `crzr_drift_ep20/2026.12.08.22.25.45`，路径完全可控）**

```bash
python -X faulthandler "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_training.py" \
  agent=dino_drift_agent \
  agent.config.image_cache_codec=raw \
  train_test_split=navtrain \
  experiment_name=crzr_drift_ep20 \
  "cache_path='$DINO_CACHE'" \
  use_cache_without_dataset=true \
  force_cache_computation=false \
  dataloader.params.batch_size=4 \
  dataloader.params.num_workers=28 \
  trainer.params.max_epochs=20 \
  agent.config.architecture_mode=crzr \
  agent.config.online_teacher_mode=score_student_only \
  agent.config.use_cached_teacher_scene=true \
  agent.config.use_future_emb_loss=true \
  "agent.config.teacher_checkpoint_path='$W4S_CKPT'"
```

*断点续训*：在命令末尾追加 `"ckpt_path='/path/to/crzr_drift_ep20/.../checkpoints/epoch=XX-step=YYYYYY.ckpt'"`（完整恢复实时权重、优化器、步级余弦调度器与 EMA 状态）。

---

### 5.3 阶段二：从 `crzr_drift_ep20` 冻结视觉与 Planner 单独训练 Scorer（`syk@222.27.81.100` 实机路径）

在训练服务器 `syk@222.27.81.100` 上，代码根目录为 `/home/syk/planner`，实验与数据根目录为 `/home/syk/planner/data`（且当前 `/home/syk/planner/data/pdm_selector_metrics` 与 `/home/syk/planner/data/crzr_pdm_pool/ready.txt` 已构建完毕）。

```bash
cd /home/syk/planner
source /home/syk/miniconda3/etc/profile.d/conda.sh
conda activate plan

# 第一步：补齐 trainval metric cache，并用冻结的 crzr_drift_ep20 EMA 权重导出固定 20 候选池与真实 PDM 标签
# （注：若 /home/syk/planner/data/crzr_pdm_pool/ready.txt 已对应当前源 ckpt 构建完成，重训调参时可跳过此步；即便重复执行也会做哈希校验秒级跳过）
PDM_SOURCE_RUN="/home/syk/planner/data/crzr_drift_ep20/2026.12.08.22.25.45" \
PDM_CHECKPOINT="/home/syk/planner/data/crzr_drift_ep20/2026.12.08.22.25.45/lightning_logs/version_0/checkpoints/epoch=19-step=425560.ckpt" \
PDM_LOG_PATH="/home/syk/planner/data/navsim/navsim_logs/trainval" \
NUPLAN_MAPS_ROOT="/home/syk/planner/data/maps" \
DINO_CACHE="/home/syk/planner/data/dino_w4s_cache_v1" \
W4S_CKPT="/home/syk/planner/data/ckpt/w4s_navsim_ep23.ckpt" \
PDM_METRIC_CACHE="/home/syk/planner/data/pdm_selector_metrics" \
PDM_CACHE="/home/syk/planner/data/crzr_pdm_pool" \
  bash scripts/data/prepare_dino_drift_pdm.sh

# 第二步：冻结 vision + decoder + Pass-1 prior_selector，单独训练 Pass-2 Scorer
PDM_CACHE="/home/syk/planner/data/crzr_pdm_pool" \
BATCH_SIZE=32 EPOCHS=20 PDM_LR=0.0001 RANK_LOSS_WEIGHT=0.5 PDM_FAILURE_WEIGHT=1.0 \
  bash scripts/training/run_dino_drift_training.sh pdm
```

---

### 5.4 `navtest` 标准评测命令（严格区分真实部署分数与诊断上界）

无论是评测第一阶段的 `epoch=19-step=425560.ckpt` 还是第二阶段精调后的 `epoch=XX-pdms=0.XXXXX.ckpt`，`DinoDriftAgent._load_checkpoint` 均会自动识别单池/双池结构并加载 EMA 权重。

#### 1. 真实传感器闭环选轨评测（**Selected PDMS — 正式汇报与提交口径，严禁开 `pdm_selection`**）

```bash
export EVAL_CKPT="/home/syk/workspace/planner-navsim/exp/crzr_drift_ep20/2026.12.08.22.25.45/lightning_logs/version_0/checkpoints/epoch=19-step=425560.ckpt"
# 若评测第二阶段 Scorer 权重，替换为：
# export EVAL_CKPT="/path/to/crzr_pdm_selector_ep20/.../checkpoints/epoch=XX-pdms=0.XXXXX.ckpt"

python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py" \
  train_test_split=navtest \
  agent=dino_drift_agent \
  worker=ray_distributed \
  "agent.checkpoint_path='$EVAL_CKPT'" \
  agent.pdm_selection=false \
  agent.teacher_selection=false \
  "metric_cache_path='$NAVSIM_EXP_ROOT/metric_cache_navtest'" \
  experiment_name=crzr_drift_ep20_navtest_selected
```

#### 2. 诊断评测模式（仅用于归因分析，不可作为模型最终测试分数）

```bash
# [诊断 A] 20 模态生成器真值上界 (Oracle PDMS@20 —— 即 2026.12.11.14.28.04 跑出 0.9812 的模式)
python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py" \
  train_test_split=navtest \
  agent=dino_drift_agent \
  worker=ray_distributed \
  "agent.checkpoint_path='$EVAL_CKPT'" \
  agent.pdm_selection=true \
  "metric_cache_path='$NAVSIM_EXP_ROOT/metric_cache_navtest'" \
  experiment_name=crzr_drift_ep20_navtest_oracle

# [诊断 B] 冻结 World4Scorer 教师代选分数 (Teacher-Selected PDMS，检验教师自身在学生候选上的选轨上限)
python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py" \
  train_test_split=navtest \
  agent=dino_drift_agent \
  worker=ray_distributed \
  "agent.checkpoint_path='$EVAL_CKPT'" \
  "agent.config.teacher_checkpoint_path='$W4S_CKPT'" \
  agent.teacher_selection=true \
  "metric_cache_path='$NAVSIM_EXP_ROOT/metric_cache_navtest'" \
  experiment_name=crzr_drift_ep20_navtest_teacher_rerank
```
