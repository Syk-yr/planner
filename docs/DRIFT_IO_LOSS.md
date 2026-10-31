# Drift Planner 输入输出、模块结构与 Loss 计算全解

本文按当前代码整理（`navsim/agents/drift/`），覆盖：完整输入输出张量与语义、各模块的模型结构、
张量形状的逐级变化、以及每一部分 loss 的精确计算过程。

与 [DRIFT.md](DRIFT.md) 的分工：DRIFT.md 记录设计取舍与历史结论，本文只描述**代码现在做了什么**，
并用公式对齐实现。凡是 DRIFT.md 与代码不一致的地方，在文末「已知不一致」中列出。

---

## 0. 一页概览

```
camera_feature ─┐
lidar_feature ──┼─→ DriftBackbone (TransFuser 融合) ─→ BEV [B,512,8,8]
status_feature ─┘                                            │
                                                             ├─→ 65 tokens (64 BEV + 1 status)
route_lanes ─→ RouteEncoder ─→ y [B,192] (adaLN 条件)        │
                                                             ↓
                                    TransformerDecoder(3 层, d=256) ← 65 tokens
                                                             ↓
                                              31 queries ─→ Linear(256→192)
                                                             ↓
                                              scene_tokens [B,31,192]  (cross-attn 的 K/V)
                                                             │
anchor bank [20,40,4] ─→ anchor_gaussian2 prior ─────────────┤
        (训练时再叠加 GT bridge)                              ↓
                                        DriftTransformer (3 × DiT, d=192)
                                                             ↓
                                             residual [B,20,40,4]
                                                             ↓  prior + residual
                                          pred_all [B,20,40,4] (归一化增量)
                                                             ↓  反归一化 + cumsum
                                          物理轨迹 [B,20,40,4] (x,y,cos,sin)
                                                             ↓  抽 index 4,9,…,39
                                          trajectory_candidates [B,20,8,3]
                                                             ↓  argmax(mode_logits)
                                                  trajectory [B,8,3]
```

* 生成方式是 **单步 residual 回归**（无扩散去噪链）：一次前向即得到 20 条候选。
* 内部时间分辨率 **10 Hz × 40 步 = 4 s**（`drift_dt=0.1`, `future_len=40`）；对外输出 **2 Hz × 8 步**。
* 只训练三个可学习部分：传感器/场景编码器、Drift 生成器（小 DiT）、模式选择头（focal 分类）。
  没有检测头、BEV 语义头、FPN（`detect_boxes=False`, `use_bev_semantic=False`）。

---

## 1. 输入

### 1.1 传感器配置

`DriftAgent.get_sensor_config()` → `SensorConfig.build_front_sensors(include=[3])`：

| 字段 | 取值 | 含义 |
| --- | --- | --- |
| `cam_f0`, `cam_l0`, `cam_r0` | `[3]` | 只加载 history 第 3 帧（当前帧）的前/左前/右前三相机 |
| `lidar_pc` | `[3]` | 当前帧 LiDAR |
| 其余 6 路相机 | `False` | 不加载 |

### 1.2 feature builder（`DriftFeatureBuilder`，缓存名 `drift_feature_v2_25x20`）

| key | 每个样本形状 | 计算方式 | 语义 |
| --- | --- | --- | --- |
| `camera_feature` | `[3,256,1024]` | 三相机裁剪后横向拼接 → `cv2.resize(1024,256)` → `ToTensor()` | RGB 值域 **[0,1]，无 ImageNet 均值方差归一化** |
| `lidar_feature` | `[1,256,256]` | `x,y ∈ [-32,32] m`，4 px/m，256×256 直方图，单点计数截断到 5 后 `/5` | 高于 `0.2 m` 的点云 BEV 密度图，值域 [0,1] |
| `status_feature` | `[8]` | `concat(driving_command[4], ego_velocity[2], ego_acceleration[2])` | 4 维驾驶指令（one-hot 量级原始值，不除 20）+ 2 维速度 + 2 维加速度 |
| `route_lanes` | `[25,20,4]` | `extract_route_lanes(...)` 得 `(x,y,dx,dy)`，再 `(x - [10,0,0,0]) / [20,20,20,20]`，padding 点强制置 0 | 自车系下导航中心线；25 条 lane × 20 点 × 4 通道 |

路线来源：`AgentInput.route_lanes` 直接给出，或由 `route_roadblock_ids + route_map_name + route_ego_pose`
在 `_get_route_feature` 中现算；两者都没有则报错，**显式空路线**（`roadblock_ids=[]`）生成全零路线。
`RouteEncoder` 只用前 4 个通道。

### 1.3 target builder

`DriftTargetBuilder`（缓存名 `drift_target_40x0.1`）：

| key | 形状 | 含义 |
| --- | --- | --- |
| `trajectory` | `[8,3]` | NAVSIM 原生 0.5 s 间隔 GT，`(x,y,heading)`，自车 rear-axle 系 |
| `trajectory_drift` | `[40,3]` | 同一条 GT 用 `interpolate_trajectory` 线性插值到 0.1 s，`heading` 先 `unwrap` 再回卷到 `(-π,π]` |

`PDMRefinedTargetBuilder`（缓存名 `pdm_refined_target_v3_8x0.5_k8_drift40x0.1`，仅在
`use_refine and refined_supervision=='multimodal'` 时加入）：

| key | 形状 | 含义 |
| --- | --- | --- |
| `refined_trajectory_drift` | `[40,3]` | 被选中的 PDM 精修轨迹，**原生 10 Hz**（非 2 Hz 插值） |
| `refined_trajectories_drift` | `[8,40,3]` | 最多 8 条通过质量筛选的候选池（原生 10 Hz） |
| `refined_trajectories_valid` | `[8]` (bool) | 每条候选是否有效；**无效槽位权重恒为 0** |

缓存有严格校验（schema v3、`quality_protocol`、坐标系、dense/2Hz 时间戳一致性），不匹配直接抛错。

### 1.4 内部状态表示（本文所有 loss 的公共语言）

GT / 预测统一表示为**归一化后的 10 Hz 增量状态**

```
u_0 = (x_0, y_0),     u_t = (x_t - x_{t-1}, y_t - y_{t-1})       t = 1..39
feat_t = (u_t, cos ψ_t, sin ψ_t)                    ∈ R^4
z_t = (feat_t - state_mean) / state_std             state_mean=(0,0,0,0), state_std=(.5,.5,1,1)
```

* `u` 是**每 0.1 s 的位移**（米），`cos/sin` 是该时刻朝向；归一化后 xy 的“1.0”对应 0.5 m/step，即 5 m/s。
* 反解（`drift_features_to_trajectory`，全程可导）：
  `feat = z*std + mean`，`(x,y) = cumsum(u)`，朝向保持 `(cos,sin)` 原样 → 物理轨迹 `[...,40,4]`。
* 朝向转角度（`xycs_to_xyh`）：`ψ = atan2(sin, cos)`。
* 降采样（`make_output_indices(8, 0.5, 0.1)`）：`step=5`，取 index `[4,9,14,19,24,29,34,39]`
  → 对应 0.5,1.0,…,4.0 s 的 8 个位姿。

---

## 2. 场景编码器（`DriftBackbone` + `DriftSceneEncoder`）

### 2.1 结构与形状流

| 阶段 | 模块 | 输入 → 输出 | 说明 |
| --- | --- | --- | --- |
| 图像骨干 | `timm resnet34(features_only)` | `[B,3,256,1024]` → 4 个尺度 `64/128/256/512` ch | ImageNet 预训练（`image_pretrained`） |
| LiDAR 骨干 | `timm resnet34(in_chans=1)` | `[B,1,256,256]` → 4 个尺度 `64/128/256/512` ch | 从随机初始化训练 |
| 尺度对齐 | `lidar_channel_to_img[i]`, `img_channel_to_lidar[i]` | 1×1 Conv 双向通道映射 | 让两支在同一宽度上相加 |
| 融合 | `GPT` × 4（每尺度一个） | 图像 `AdaptiveAvgPool→8×32` + LiDAR `→8×8` = **320 tokens** | 2 层 self-attention transformer（`n_layer=2,n_head=4`），加可学习位置编码 + dropout 0.1 |
| 尺度 4 输出 | `fused_features = lidar_features` | `[B,512,8,8]` | `transformer_decoder_join=True` 时直接取 LiDAR 分支的融合特征 |
| FPN | 不构建 | `upscale = None` | `detect_boxes/use_bev_semantic=False`，`top_down` 相关层不存在 |

### 2.2 场景 token 化

```
bev        = [B,512,8,8]
tokens     = Conv1x1(512→256)(bev).flatten → [B,64,256]
status     = Linear(8→256)(status_feature) → [B,1,256]
keyval     = cat([tokens, status], 1) + Embedding(65,256).weight → [B,65,256]
```

`keyval_embedding` 的 65 个位置 = 8²+1，会断言 BEV 必须是 8×8（改输入分辨率会报错）。

### 2.3 query 解码

```
query  = Embedding(31,256).weight 广播到 batch            → [B,31,256]     (1 个 ego query + 30 个 agent query)
scene  = TransformerDecoder(d_model=256, nhead=8, ffn=1024, 3 层, dropout=0)(query, keyval)
scene_tokens = Linear(256→192)(scene)                     → [B,31,192]
```

* 31 个 token 全部作为后面 DiT **cross-attention 的 key/value**，所以 30 个 agent query 虽无对应监督，
  仍通过注意力参与条件构造（继承 DiffusionDrive 的结构，未删除以保持 checkpoint 键名）。
* `_scene_projection` 只是逐 token 的 256→192 线性映射，让宽度与 `hidden_dim=192` 对齐。

> 规模量级：两个 ResNet-34 编码器约 4.3×10⁷ 参数，是整个网络的主要容量；后面所有 Drift 模块都在
> 192 维小空间里运行（分段生成器约 3×10⁶ 量级，选择头约 7.5×10⁴）。

---

## 3. 路线编码器（`RouteEncoder`，纯 MLP-Mixer）

输入 `[B,25,20,4]`，输出**一个** `[B,192]` 条件向量：

| 步骤 | 计算 | 输出 |
| --- | --- | --- |
| 掩码 | 某点 4 通道全 0 → 该点无效；整条 lane 全无效 → 该 lane 无效；整样本无有效点 → `mask_b` | `[B,25,20]` |
| 打点 | `reshape(B, 500, 4)`，只保留 `~mask_b` 的样本 | `[Bv,500,4]` |
| 逐点升维 | `Mlp(4→64→64)` | `[Bv,500,64]` |
| 点→token | `Mlp(500→32→32)` 作用在转置后的点维上 | `[Bv,32,64]` |
| Mixer | `tokens_mlp(32→32)`（跨 32 个 token）+ `channels_mlp(64→64)`（跨通道），各带 pre-LN 残差 | `[Bv,32,64]` |
| 池化 | 对 32 个 token 取均值 → `Mlp(64→192→192)` | `[Bv,192]` |
| 无效样本 | `mask_b` 的位置填 0 | `[B,192]` |

该向量经 `cond_proj = LayerNorm → Linear(192) → SiLU → Linear(192)` 得到 DiT 的 adaLN 条件 `y`。

---

## 4. Prior：anchor 先验与 GT bridge

### 4.1 anchor 库

`mode_bank: [20,40,4]`：20 条聚类得到的候选轨迹（增量形式），资产 `drift_assets/anchor_traj_20.pt`
（20×80×4，按 40 步截断）。`mode_bank_std: [20,40,4]`：资产里的 `anchor_std`，**没有则填常数
`noise_std=0.1`**。三者（`mode_bank/mode_bank_std/state_mean/state_std`）是 **buffer**，加载 checkpoint
时会逐元素校验与配置一致，不一致直接报错。

### 4.2 `anchor_gaussian2` 采样（训练/推理都用）

对每条 anchor `a ∈ R^{T×2}`（xy）与逐点标准差 `σ ∈ R^{T×2}`：

```
basis[k,t] = cos(π k (t+0.5)/T),  k=0,1,2,  按列做单位化       # 3 个低频 DCT 基
ε ~ N(0,1)^{B×M×3×3}                                          # 推理时用固定种子 0 的 buffer
z = ε @ basis                     → [B,M,T,3]                 # z0 乘性, z1/z2 分别给 x/y 加性

q_energy   = sqrt(Σσ² / Σa²)                                  # 噪声半径 / anchor 半径
axis_limit = σ / |a|              （|a|<1e-6 时为 +inf）
q          = clamp(min(q_energy, min_axis axis_limit), 0, 0.25)

mul_std = q * a
add_std = sqrt(clamp(σ² - mul_std², min=0))
scale   = clamp(1 + q * z0, 0.25, 1.75)                        # xy 共用的乘性因子
a'      = a + a*(scale-1) + add_std * z_add
prior   = [a', normalize(anchor[cos,sin])]                     # 朝向通道只做归一化，不加噪
```

要点：
* 乘性项保证“噪声随轨迹尺度缩放”，加性项补足剩余方差，二者合起来 `Var(Δ) = σ²`（逐轴精确）；
* `q ≤ 0.25` 与 `scale ∈ [0.25,1.75]` 双重限幅，避免把 anchor 拉飞；
* **朝向不扰动**，只把 `(cos,sin)` 重归一化到单位圆。

### 4.3 GT bridge（**仅训练**，`use_bridge_prior=True`）

```
λ ~ U(0.6, 1.0)  (每样本一个标量)
noise = lowfreq_bridge_noise(prior, σ)
prior = λ*prior + (1-λ)*gt_norm            # GT 广播到 20 个 mode
prior = prior + 0.3*sqrt(λ(1-λ)) * noise
use_bridge = rand(B,1,1,1) < 0.2           # 每样本 20% 概率启用，否则用原 prior
```

`lowfreq_bridge_noise` 的构造（保证“低频、终端不漂、中间不发散”）：

1. 先把 `σ²` 沿时间做 11 帧滑动平均（`window=min(11, T 为偶则 T-1)`，replicate padding）再开方 → 包络 `σ̃`；
2. 与 4.2 相同的 3 个余弦基，`ε ~ N(0,1)^{B×M×4×3}`，`noise = (ε@basis) * σ̃`；
3. xy 去均值 → `Σ_t noise_xy(t) = 0`（增量求和为零，等价于终点不产生随机漂移）；
4. 位置方差约束：令 `A[t,k] = σ̃_xy(t)·basis[k,t]` 再去时间均值（线性映射：系数 → 零均值增量序列），
   `colored_var(t) = Σ_k (cumsum_t A)²`，`iid_var(t) = Σ_{s≤t} σ_raw(s)²`，
   取**单一标量增益** `g = sqrt(min_t iid_var(t)/colored_var(t))`，用它缩放整段噪声，
   使任意时刻的累计位置方差都不超过原本 iid 高斯噪声；
5. heading 噪声保持原样（`cos/sin` 在后续被重归一化）。

推理时完全不构造 bridge，也不消耗全局 RNG。

---

## 5. 生成器：`DriftTransformer` / `DriftTransformerSegMode`

### 5.1 公共的 DiT block

```
adaLN:  (shift, scale, gate) × 3组 = Linear(192 → 9*192) ∘ SiLU (y)
x ← x + gate_msa  ⊙ MSA( modulate(LN1(x)) )            # 自注意力
x ← x + gate_mca  ⊙ MCA( modulate(LN2(x)), scene )      # 场景 cross-attention
x ← x + gate_mlp  ⊙ MLP( modulate(LN3(x)) )             # GELU(tanh) 4 倍隐层
modulate(x, s, b) = x*(1+s) + b
```

注意力与 MLP 的 dropout 固定 0.1（`DiTBlock` 内部的常量，构造参数 `dropout` 实际未被使用）。

### 5.2 `ModeDecoder23`（`is_seg_decoder=false`）：每个 (mode, 时间步) 一个 token

| 步骤 | 计算 | 形状 |
| --- | --- | --- |
| 输入 | prior | `[B,20,40,4]` |
| 嵌入 | `Mlp(4→512→192)` + 可学习时间步嵌入 `Embedding(40,192)` | `[B,20,40,192]` |
| 3 × DiT | 自注意力在**每个 mode 内部跨 40 个时间步**；cross-attention 的 query 是 `[B, 20*40, 192]`，key/value 是 `[B,31,192]` | `[B,20,40,192]` |
| 输出层 | `FinalLayer`: adaLN(192→2*192) + `LN → Linear(192→768) → GELU → LN → Linear(768→4)` | `[B,20,40,4]` |
| 选择特征 | 最后一块隐状态在时间维取均值 | `[B,20,192]` |

`pred_all = prior + Δ`。

### 5.3 `SegModeDecoder23`（**默认**）：每个 (mode, 分段) 一个 token

* `action_len=20, action_overlap=10` → `stride=10` → `P=(40-20)//10+1=3` 段，起点 `[0,10,20]`，
  覆盖 `[0,20) [10,30) [20,40)`；配置层校验 `0 ≤ overlap < action_len ≤ future_len` 且分段必须正好铺满。
* 先 `segmentize_full_modes` 把 prior 切成 `[B,20,3,20,4]`；每个分段展平成 80 维：
  `Mlp(80→512→192)` + **分段正弦位置编码** `segment_pe ∈ R^{1×3×192}`（non-persistent buffer）。
* 3 × DiT：自注意力在**每个 mode 内部跨 3 个分段**；cross-attention query `[B, 20*3, 192]` → key/value `[B,31,192]`。
* 输出 `FinalLayer → [B,20,3,80] → [B,20,3,20,4]`，选择特征为 3 个分段隐状态的均值 `[B,20,192]`。
* **只在残差上拼装**（不是拼装完整轨迹）：

```
Δ_seg [B,20,3,20,4] --assemble_segments--> Δ [B,20,40,4] --(+ prior)--> pred_all
```

`assemble_segments`（`method='linear'`）在重叠区做线性交叉淡化：
段首权重 `linspace(1,0,10)`、段尾权重 `linspace(0,1,10)`，前一段末 10 步与后一段首 10 步权重和为 1，
再除以权重和 → 凸组合。`average` 模式未被配置使用。

### 5.4 选择头（`TrajectorySelectionHead`）

```
branch = Linear(192→192) → ReLU → LayerNorm(192) → Linear(192→192) → ReLU → LayerNorm(192) → Linear(192→1)
末层 bias 初始化为 logit(0.01) = -log(0.99/0.01) ≈ -4.595
logits = branch(mode_features)   → [B,20]
```

选中的轨迹 `trajectory = candidates[argmax(logits)]`。

---

## 6. 输出

### 6.1 训练时（`DriftModel.forward`，`self.training=True`）

| key | 形状 | 含义 |
| --- | --- | --- |
| `trajectory_candidates` | `[B,20,8,3]` | 20 条候选，2 Hz `(x,y,heading)` |
| `prediction_all` | `[B,20,40,4]` | 全部候选的 10 Hz 物理状态 `(x,y,cos,sin)` |
| `mode_logits` | `[B,20]` | 选择头 logit |
| `trajectory` | `[B,8,3]` | **argmax(logits)** 选中的轨迹（训练时也不用 GT 选） |
| `loss` | 标量 | 反向传播用总损失（见第 7 节） |
| 其余 | 标量/索引 | 各项分损失与诊断量（见 7.9） |

`prediction_for_hybrid`、`matched_positive_idx`、`matched_gt_idx` 是中间量，前者被 pop 用于 hybrid，
后两者中 `matched_positive_idx` 被 pop（hybrid 用它 gather 目标），`matched_gt_idx` 保留在输出里
（形状 `[B]`，不是 0 维，因此不会被 Lightning 记录）。

### 6.2 推理时（`self.training=False`）

只返回 `trajectory_candidates`、`prediction_all`、`mode_logits`、`trajectory`；
不计算任何 loss，不读 GT/refine，prior 噪声是固定 buffer（同 batch 内所有样本共享同一噪声）。

### 6.3 Agent 对外接口

| 方法 | 返回 |
| --- | --- |
| `compute_trajectory(agent_input)` | 1 条 `Trajectory`（argmax logit），8 个 0.5 s 位姿 |
| `compute_trajectory_candidates(agent_input)` | 20 条 `Trajectory` 列表 |
| `requires_metric_cache = False` | 选择过程不需要 metric cache / PDM 分数 |

---

## 7. Loss 详解

### 7.0 组成与权重

设 `rec_weight=1.0`、`drift_weight=0.05`、`consistency_weight=0.1`、
`planning_hybrid_loss=0.01`、`selection_weight = trajectory_weight × trajectory_cls_weight = 12 × 10 = 120`：

```
L = L_rec + L_drift + L_consistency + 120 · L_focal + 0.01 · L_hybrid
```

（`L_rec / L_drift / L_consistency` 已各自含自己的权重。）所有 rec/drift/hybrid 计算都在
`torch.autocast(enabled=False)` 的 FP32 下进行；出现非有限值一律抛异常而不是静默跳过。

### 7.1 正样本库与权重（`_drift_positive_bank`）

```
S = [GT] ∪ {refined_r : valid_r = True}
μ_GT   = 0.6                      （样本至少有一个有效 refine 时）
μ_ref  = 0.4 / n_valid            （均分给有效 refine）
            若该样本没有有效 refine：μ_GT = 1, 其余 0
```

无效 refine 槽位在进入计算前被替换成 GT（防止 NaN 污染），但权重为 0。

### 7.2 匹配（stop-gradient，`matched_trajectory_loss`）

度量 `d(x,y) = mean_{t,k} |x_{t,k} - y_{t,k}|`（对 40 步 × 4 维取平均 L1）。

```
cost[m,p] = d(pred_m, S_p)                       # [B,20,P]，无效正样本置 +inf
m*        = gt_idx                               # 固定 anchor Select 标签（7.6）
nearest[m] = argmin_p cost[m,p]；强制 nearest[m*] = 0
target_m   = S_{nearest[m]}
w[m] = 0.1/20 (ε/M = 0.005)；w[m*] += 1-ε = 0.9   # Σ_m w = 1
```

### 7.3 `L_rec`（重建 / 弱监督全部 mode）

```
L_rec = rec_weight · (1/B) Σ_b Σ_m w_m · d(pred_m, target_m)
```

即 GT winner 的权重 `1-ε+ε/M = 0.905`、其余 19 个 mode 各 `ε/M = 0.005`（`Σ_m w_m = 1`）。
`0.905 : 0.005` 的比例使 GT winner 主导，同时保证**每个 mode 都有非零回拉梯度**（不会被 softmax 权重淹没）。
目标选择整体 `no_grad`、`positives.detach()`，所以只有 `pred` 一端有梯度。

解析梯度（诊断用，`rec_grad`）：`∂L/∂pred = sign(pred-target) · w · rec_weight/(40·4)`。

### 7.4 `L_drift`（漂移场 / mean-shift 回归）

**(a) 升到物理轨迹空间**：`φ = flatten(drift_features_to_trajectory(pred))` → `[B,20,160]`
（`S = 40×4 = 160`，含 `x,y,cos,sin` 四个通道的完整物理量）。

**(b) 正样本权重归一化**：`ŵ = μ / Σμ`（`Σ_p ŵ_p = 1`）；无效正样本的 `dist` 保留但不加权。

**(c) 全局尺度**（`scale`）：`dist[m,p] = ||gen_m - y_p||₂`（`y_p` 为第 p 条正样本的物理轨迹；`cdist` 实现，clamp_min 1e-4，避免 `‖x‖²+‖y‖²-2⟨x,y⟩` 的抵消误差），

```
scale = Σ_{m,p} dist[m,p] · w_p / ( (M + 1) · M )      # M 个 mode 权重 1、正样本合计权重 1
σ_in  = max(scale / sqrt(160), 1e-3)                   # 每维距离尺度
```

**(d) 中心化**（只为数值精度；场本身平移不变）：`o = mean_m gen`，`g = (gen - o)/σ_in`，
`q = (φ_pos - o)/σ_in`，`d̃ = dist / max(scale,1e-3)`。

**(e) 多温度亲和力**（`R ∈ {0.02, 0.05, 0.2}`）：

```
a_p  = softmax_p( -d̃[m,p]/R + log ŵ_p )          # 对正样本的吸引亲和力（log 域归一化，防止全远时权重为 0）
b_n  = softmax_{n≠m}( -d̃[m,n]/R )                # 对其它生成样本的排斥亲和力（自身置 -inf）
F_R  = Σ_p a_p q_p  -  Σ_n b_n g_n               # 引力 - 斥力
F_R ← F_R / sqrt(mean(F_R²) + 1e-8)              # 每个温度各自归一化到单位 RMS，消除温度带来的幅值差异
F    = Σ_R F_R                                   # 3 个温度叠加
```

**(f) 损失**：

```
target = gen.detach() + F · σ_in
diff   = (gen - target)/σ_in = -F                # 数值上恰好等于 -F
L_drift = drift_weight · mean(F²)                # = 0.05 · mean(F²)
```

含义：
* 这是一个**尺度无关的回归**：`mean(F²)` 只取决于归一化力的幅值，整体平移/缩放轨迹不改变损失量级；
* 三个温度各自单位化，因此损失量级约 `O(3×drift_weight) ≈ 0.15`，不会因轨迹绝对尺度爆炸；
* 场是 one-step 的（没有迭代去噪），所以“漂移”在这里体现为**单步就把 20 条候选推向 GT/refine 支撑集、
  同时互相排斥**的回归目标，而不是多步采样过程；
* 算法完全 `no_grad`（`official_drift_target` 内部 `with torch.no_grad()`），梯度只来自 (f) 的回归项。

**(g) 诊断**：`scale`、`scale_inputs`、每个温度的 `loss_R = mean(F_R²)`、
`normalized_force_rms_R`、`mode_force_rms_median_R`、`mode_force_weak_fraction_R`（力 < 1e-3 的 mode 占比）、
`feature_energy_distance = max(2·cross - mean(dist_gen) - within_positive, 0)`。

**(h) 梯度诊断**：`grad = 2·diff·drift_weight/(M·S·σ_in)`，若启用轨迹空间漂移则再做累计积分的伴随
（`xy` 分量 `flip→cumsum→flip`，heading 分量不变，最后乘 `state_std`），得到增量坐标下的等效力。
注意它按**单样本**约定（不含 `1/B`），只用于下方的余弦/比值诊断。

### 7.5 `L_consistency`（仅分段解码器）

相邻分段在重叠区的分段轨迹一致性（对象是 `pred_seg_all = prior_seg + Δ_seg`，**不是**拼装后的完整轨迹）：

```
L_consistency = consistency_weight · mean_{b,m,p} | pred_seg[:, :, p, -10:, :] - pred_seg[:, :, p+1, :10, :] |
              = 0.1 · ...
```

`P=3` 时有 2 对相邻段，各自对 (时间×通道) 取平均 L1，再在 2 对和 (b,m) 上取平均。
`ModeDecoder23` 该值为 0。

### 7.6 `L_focal`（模式选择）

标签（`trajectory_selection_loss`，唯一支持 `selection_label_source='anchor'`）：

```
anchor_xy[m] = subsample( cumsum(anchor_increment) )[..., :2]      # 固定、未加噪的 anchor 的 8 个 0.5 s 位置
dist[m]      = mean_t || GT_2Hz[t,:2] - anchor_xy[m,t] ||₂
label        = argmin_m dist[m]                                    # one-hot，stop-gradient
```

损失（`py_sigmoid_focal_loss`，`γ=2, α=0.25`，对 `B×M` 取均值）：

```
p   = sigmoid(logit)
pt  = p·(1-y) + (1-p)·y
w   = (α·y + (1-α)(1-y)) · pt^γ
L_focal = mean_{b,m} BCEWithLogits(logit, y) · w
L_cls   = 120 · L_focal
```

标签只用「固定 anchor 与原始 2 Hz GT 的几何距离」，**不使用当前预测、GT/refine 匹配结果或 PDM 分数**。

### 7.7 `L_hybrid`（所有 mode 的累计 XY 回归）

在 `drift_model.forward` 中独立计算：

```
targets[m] = hybrid_targets[matched_idx[m]]        # GT 或最近 refine 的物理 10 Hz 位姿 [B,20,40,3]
P = detached_integral( (pred*std + mean)[..., :2], window=10 )
e[m] = mean_t || P[m,t] - targets[m,t,:2] ||²
L_hybrid = 0.5 · mean_b e[m*] + 0.5 · mean_{b,m} e[m]
L_total += 0.01 · L_hybrid
```

`detached_integral` 的作用：位置 `P_t = Σ_{s≤t} u_s`，但只对**最近 10 步增量**保留梯度
（`cumsum - past + past.detach()`），既覆盖完整 4 s 位置，又把反传窗口限制在 1 s。
按 `gt_weight=0.5, M=20` 折算成每个 mode 的有效质量：GT winner `0.525`，其余每个 `0.025`。

### 7.8 总损失（前向顺序）

```
head 内:  L1 = L_rec + L_drift + L_consistency + 120·L_focal
model:    L  = L1 + 0.01·L_hybrid
```

`L1` 同时写进 `out['ego_planning_loss']`（detach）便于对比；`L_hybrid` 的原值写进
`out['ego_planning_hybrid_loss']`，加权值写进 `out['loss_hybrid']`。

### 7.9 验证损失（`DriftAgent.compute_loss` 的 eval 分支）

验证不计算训练 loss，只回归“选中轨迹”：

```
L_val = trajectory_weight · mean | trajectory - GT_2Hz |      # 12 · L1(8×3)，逐元素平均
```

诊断量：`selected_ade`、`all_mode_heading_error`（角度误差取 `atan2(sin,cos)`）、`oracle_ade`、
`all_mode_ade`、`worst_mode_ade`（后三者都是 8 点 ADE）。

### 7.10 日志 key 清单

训练时 Lightning 记录所有 **0 维** 输出张量（`AgentLightningModule._step` 对每个 key 逐个 `self.log`）：

| 组 | key |
| --- | --- |
| 总/分项 | `loss`, `loss_ego_rec`, `loss_drift`, `loss_consistency`, `loss_selection_cls`, `loss_hybrid`, `ego_planning_loss`, `ego_planning_hybrid_loss` |
| 重建匹配 | `matched_gt_rec`, `matched_gt_oracle_gap`, `matched_gt_nonoracle_fraction`, `rec_gt_contribution`, `rec_support_contribution`, `all_mode_support_rec`, `worst_mode_support_rec`, `rec_refine_mode_fraction`, `rec_supervised_mode_fraction`, `matched_rec_output_grad_norm` |
| 漂移场 | `raw`/`raw_drift`, `projected_raw`, `effective_weight`/`drift_weight`, `scale`, `scale_inputs`/`drift_scale_inputs`, `loss_0.02`, `loss_0.05`, `loss_0.2`, `normalized_force_rms_*`, `mode_force_rms_median_*`, `mode_force_weak_fraction_*`, `feature_energy_distance` |
| 梯度诊断 | `output_grad_norm`, `output_grad_rec_ratio`, `rec_grad_cosine(_before)`, `gt_rec_grad_cosine(_before)`, `projection_fraction`, `retained_grad_norm_ratio` |
| 选择 | `selection_focal_loss`, `selection_label_accuracy`, `selection_anchor_oracle_agreement`, `selection_label_oracle_agreement`, `selection_label_ade`, `selection_label_oracle_ade_gap` |
| refine 统计 | `refine_valid_count`, `refine_active_fraction`, `refine_gt_mass`, `refine_total_mass` |
| 轨迹精度 | `oracle_ade`, `all_mode_ade`, `worst_mode_ade`（训练时为 10 Hz 40 点；验证时为 8 点） |

注意：`projection_fraction` 恒为 0、`retained_grad_norm_ratio` 恒为 1、`projected_raw ≡ raw`，
是历史字段的保留名（当前实现**没有**梯度冲突投影）；两个 `*_agreement` 指标在固定 anchor 标签下恒相等。

---

## 8. 关键超参数（`DriftConfig`）

| 参数 | 值 | 作用 |
| --- | --- | --- |
| `future_len` / `drift_dt` | 40 / 0.1 | 内部 10 Hz × 4 s |
| `trajectory_sampling` | `time_horizon=4, interval=0.5` | 对外 8 个位姿 |
| `num_modes` | 20 | anchor 数 = 候选数 |
| `hidden_dim` / `num_heads` | 192 / 6 | DiT 宽度（head_dim 32） |
| `decoder_depth` | 3 | DiT 层数 |
| `encoder/decoder_drop_path_rate` | 0.1 | 仅路由编码器实际使用（DiT 内部 dropout 是硬编码 0.1） |
| `route_num` / `lane_len` | 25 / 20 | 路线张量形状 |
| `noise_std` | 0.1 | 资产缺 `anchor_std` 时的兜底标准差 |
| `temperatures` | (0.02, 0.05, 0.2) | 漂移场温度 |
| `rec_weight` / `drift_weight` | 1.0 / 0.05 | 见 7.0 |
| `consistency_weight` | 0.1 | 分段一致性 |
| `planning_hybrid_loss` / `planning_hybrid_gt_weight` | 0.01 / 0.5 | hybrid 外层权重与 winner 质量 |
| `trajectory_weight` / `trajectory_cls_weight` | 12 / 10 | 分类 120 倍、验证 L1 12 倍 |
| `is_seg_decoder` | true | 默认分段生成器 |
| `action_len` / `action_overlap` | 20 / 10 | 3 段，步长 10 |
| `max_refined_trajectories` | 8 | refine 候选池容量 |
| `image_pretrained` | true | 图像骨干用 ImageNet 权重 |
| 优化 | AdamW, lr 5e-4, wd 1e-4, image encoder ×0.5 | `WarmupCosLR`：warmup 5 epoch，min_lr 1e-6，cos 到总 epoch 数 |
| EMA | `use_ema=True`, decay 0.999 | 每个 optimizer step 更新一次；`mode_bank/mode_bank_std/state_mean/state_std` 每步强制回写，保持精确 |

配置在 `__post_init__` 中做了硬性校验（如 `drift_dt==0.1`、`interval==0.5`、
`future_len == horizon/dt`、`hidden_dim % num_heads == 0`、分段必须铺满、`0 < warm_up_epoch < train_epochs`、
`selection_label_source` 只能是 `anchor`、不能开检测/语义头等）。

---

## 9. Checkpoint 兼容

* `checkpoint_path`：严格加载（`strict=True`），必须与当前 `is_seg_decoder` 一致，
  且 `mode_bank/anchor_std/normalizer` 必须与配置逐元素一致，否则报错。
* `pretrained_path`：部分初始化，会剥掉 `agent./module.` 前缀、把 `_transfuser_model.` 映射为 `_model.`、
  把 HDP 的 `decoder.decoder.` 映射为 `_model._head.`，丢弃其他 `decoder.*`（HDP 矢量编码器）；
  同时**跳过** `mode_bank/mode_bank_std/state_mean/state_std`，保证 anchor 与归一化永远来自本次配置。
* EMA 在保存时写入 `ema_state_dict`（键加 `_model.` 前缀），加载时优先读取。

---

## 10. 已知不一致 / 注意点

1. **`docs/DRIFT.md` 第 81–82 行已过时**：文中“漂移冲突投影现在使用完整 rec 梯度并固定已精确重建的
   L1 坐标”描述的是旧实现；当前 `matched_trajectory_loss` 已无任何投影，`projection_fraction` 恒为 0。
2. **三个测试文件引用了已删除的模块**：`tests/test_drift_rec_support.py`、`tests/test_drift_hybrid_loss.py`、
   `tests/test_drift_hdp_alignment.py` 仍 `from navsim.agents.drift.drift_matched_loss import ...`
   （以及 `project_drift_conflicts`），但当前实现只在 `drift_loss.py` 中提供 `matched_trajectory_loss`。
   这些用例会在 import 阶段失败，需要更新导入路径或删除投影相关断言。
3. `DiTBlock.__init__` 的 `dropout` 参数未被使用（注意力 0.1、MLP 0.1 都是硬编码），
   因此改 `decoder_drop_path_rate` 不会改变 DiT 内部 dropout。
4. `RouteEncoder` 在 batch 全部无有效路线时依赖空 batch 上的 `Mlp`/`mean` 仍能运行（返回零向量），
   但这是边界路径，实际训练中应由 target/feature 校验先行拦截。
5. 训练 bridge prior 与推理固定噪声 prior 的分布差异是刻意保留的方案，不是 bug，但会带来
   train/test prior 不一致，需要靠实际闭环指标判断影响。