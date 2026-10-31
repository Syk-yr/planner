# DiffusionDrive Planner 输入输出、模块结构与 Loss 计算全解

本文按当前代码整理（`navsim/agents/diffusiondrive/`），覆盖：完整输入输出张量与语义、
各模块的模型结构、张量形状的逐级变化、以及每一部分 loss 的精确计算过程。

入口对应关系：

| 角色 | 代码 |
| --- | --- |
| 配置 | `navsim/planning/script/config/common/agent/diffusiondrive_agent.yaml` + `transfuser_config.py` |
| Agent | `transfuser_agent.py`（`TransfuserAgent`，lr **6e-4**） |
| 模型 | `transfuser_model_v2.py`（`V2TransfuserModel`） |
| 骨干 | `transfuser_backbone.py`（`TransfuserBackbone`） |
| 头 | `TrajectoryHead` / `AgentHead` / `_bev_semantic_head` |
| Loss | `transfuser_loss.py` + `modules/multimodal_loss.py`（`LossComputer`） |

> 注意仓库里还有一套旧 `navsim/agents/transfuser/`（`agent=transfuser_agent`），那是纯 TransFuser baseline，
> 不是本文的 DiffusionDrive。两者的 feature/target 缓存名相同，见 §10。

---

## 0. 一页概览

```
camera_feature ─┐
lidar_feature ──┼─→ TransfuserBackbone → 融合后 stage4 LiDAR 特征 [B,512,8,8]
status_feature ─┘                            │            │
                                             │            └─→ FPN top-down → p3 [B,64,64,64]
                                             ↓                                   │
                              Conv1x1(512→256) → 64 tokens(+status=65)            │
                                             ↓                                   │
                              TransformerDecoder(3 层, 256) on 31 queries         │
                                             ↓                                   │
                     ┌───────────────────────┴─────────┐                         │
              ego query [B,1,256]              agents query [B,30,256]            │
                     │                                 │                         │
                     │                    AgentHead → 30 个框 / 30 个 logit        │
                     ↓                                                           │
   ┌─────────────────────────────────────────────────────────────────────────────┘
   │  cross-BEV: 64 tokens(256) 上采样→64×64 ⧺ p3(64) = 320 ch → Linear→256 → [B,256,64,64]
   ↓
 TrajectoryHead（DiffusionDrive 主干）
   anchor [20,8,2] ─→ norm_odo ─→ +截断噪声(t∈[0,50)) ─→ denorm ─→ "当前轨迹点"
                                        ↓                              │
                          正弦位置编码 + 2 层 CustomTransformerDecoder ←─┘
                          （grid-sample cross-BEV + agent + ego + FFN + 时间调制）
                                        ↓
                          每层输出 poses_reg [B,20,8,3] + poses_cls [B,20]
                                        ↓
                   训练：两层 loss 分别计算并相加；argmax 选轨迹
                   推理：2 步 DDIM 迭代，argmax 选轨迹 → trajectory [B,8,3]
```

* 与 Drift 的根本差别：DD 是**真扩散**（截断的 DiffusionDrive 变体），推理需要 2 次前向；
  Drift 是单步 residual 回归。
* 时间分辨率 **2 Hz × 8 步 = 4 s**（`trajectory_sampling: 4s / 0.5s`），轨迹直接以米为单位，
  **没有** Drift 那样的 10 Hz 增量归一化。
* 训练时**只有被选中的那一个 mode** 有回归梯度，其余 19 个 mode 仅由分类 loss 约束。

---

## 1. 输入

### 1.1 传感器配置（`TransfuserAgent.get_sensor_config`）

```python
SensorConfig.build_all_sensors(include=[3])   # 8 路相机 + LiDAR，只取 history 第 3 帧（当前帧）
```

**注意**：`build_all_sensors` 会打开全部 8 路相机，而 feature builder 实际只使用
`cam_f0 / cam_l0 / cam_r0` + `lidar_pc`，其余 5 路（`cam_l1/l2/r1/r2/b0`）被加载后丢弃。

### 1.2 features（`TransfuserFeatureBuilder`，缓存名 `transfuser_feature`）

| key | 每个样本 | 计算 | 语义 |
| --- | --- | --- | --- |
| `camera_feature` | `[3,256,1024]` | `cam_l0[28:-28, 416:-416]` ⧺ `cam_f0[28:-28]` ⧺ `cam_r0[28:-28, 416:-416]` → `cv2.resize(1024,256)` → `ToTensor()` | 前向三相机拼接 RGB，值域 **[0,1]，无 ImageNet 归一化** |
| `lidar_feature` | `[1,256,256]` | x,y∈[-32,32] m、4 px/m 的 256×256 直方图；单像素计数截断 5，再 `/5`；只保留 `z > 0.2 m` 的点（`use_ground_plane=False`） | BEV 点云密度，[0,1] |
| `status_feature` | `[8]` | `concat(driving_command[4], ego_velocity[2], ego_acceleration[2])` | 原始量纲，未做额外缩放 |

### 1.3 targets（`TransfuserTargetBuilder`，缓存名 `transfuser_target`）

| key | 形状 | 计算与含义 |
| --- | --- | --- |
| `trajectory` | `[8,3]` | `scene.get_future_trajectory(8).poses`，自车 rear-axle 系 0.5 s 间隔 GT `(x,y,heading)`，单位米/弧度 |
| `agent_states` | `[30,5]` | 只取 `name=="vehicle"` 且中心落在 [-32,32]² 内的框；按到自车距离排序取前 30；`(x, y, heading, length, width)`，不足补 0 |
| `agent_labels` | `[30]` (bool) | 该槽位是否真实存在框 |
| `bev_semantic_map` | `[128,256]` | 6 类 + 背景（0）的 BEV 语义栅格；`bev_pixel_size=0.25 m`，覆盖 **x∈[0,32] m（车前向半幅）× y∈[-32,32] m**，即 128×256 像素（`_coords_to_pixel` 中 x 不加偏移、y 加 +128，之后 `rot90[::-1]` 转成 (x,y) 轴序） |

`bev_semantic_map` 的类别定义（`TransfuserConfig.bev_semantic_classes`）：
1 road(polygon)、2 walkways、3 centerline(linestring)、4 static objects、5 vehicles、6 pedestrians。
target 由 `torch.Tensor(...)` 保存，因此缓存里是 **float32**，loss 里才 `.long()`。

---

## 2. 骨干（`TransfuserBackbone`）

结构与 Drift 的 `DriftBackbone` 完全同源，差异只在开关：

| 阶段 | 模块 | 输入 → 输出 |
| --- | --- | --- |
| 图像编码 | `timm resnet34(features_only)`，**硬编码 `pretrained=True`**（无开关） | `[B,3,256,1024]` → 4 尺度 64/128/256/512 ch |
| LiDAR 编码 | `timm resnet34(in_chans=1, pretrained=False)` | `[B,1,256,256]` → 4 尺度 64/128/256/512 ch |
| 通道对齐 | `lidar_channel_to_img[i]` / `img_channel_to_lidar[i]`（1×1 Conv） | 双向映射 |
| 逐尺度融合 | `GPT` × 4（`n_layer=2, n_head=4, block_exp=4`） | 图像池化到 8×32=256 tokens + LiDAR 池化到 8×8=64 tokens，共 **320 tokens**，加可学习位置编码，2 层自注意力 |
| 融合结果 | `fused_features = lidar stage4`（`transformer_decoder_join=True`） | `[B,512,8,8]` |
| FPN | `top_down`：`c5_conv(512→64)` → `upsample(×2)` → `up_conv5` → `upsample2(64,64)` → `up_conv4` | `p3 = [B,64,64,64]` |

返回 `(p3, [B,512,8,8], None)`。`detect_boxes/use_bev_semantic` 都为 True，所以 **FPN 与语义头都存在**
（这是 Drift 关掉的部分）。

---

## 3. 场景编码与 cross-BEV 构造

```python
bev_tokens  = Conv1x1(512→256)(bev).flatten(-2,-1).permute → [B,64,256]
status      = Linear(8→256)(status_feature)                → [B,1,256]
keyval      = cat([bev_tokens, status], 1) + Embedding(65,256)  → [B,65,256]
query_out   = TransformerDecoder(3 层, d=256, 8 头, ffn=1024)(31 queries, keyval) → [B,31,256]
traj_query, agents_query = query_out.split([1,30], dim=1)
```

31 个 query = 1 个 ego query + 30 个 agent query，都由 `Embedding(31,256)` 初始化。

**cross-BEV 特征图**（轨迹头专用的高分辨率 BEV）：

```
coarse = keyval[:, :-1]                    # [B,64,256]，即加了位置编码的 BEV token
coarse = coarse → [B,256,8,8] → bilinear 上采样 → [B,256,64,64]
fine   = p3                                # [B,64,64,64]
bev    = cat([coarse, fine], dim=1)        # [B,320,64,64]
bev    = bev_proj(bev)                     # Linear(320→256) + ReLU + LayerNorm → [B,256,64,64]
```

`bev_proj = linear_relu_ln(256, 1, 1, 320)`：输入维度 320、输出 256、1 个 Linear/ReLU/LN 单元。
这就是 `GridSampleCrossBEVAttention` 的 value 来源。

**BEV 语义头** `_bev_semantic_head(p3)`：
`Conv3x3(64→64)` → ReLU → `Conv1x1(64→7)` → `Upsample((128,256))` → `[B,7,128,256]`。

---

## 4. 轨迹头（DiffusionDrive 主体）

### 4.1 anchor 与「截断扩散」

`plan_anchor: [20,8,2]`，来自 `np.load(config.plan_anchor_path)`（kmeans 得到的 20 条 NAVSIM 轨迹），
注册为 `requires_grad=False` 的 `nn.Parameter`（会进 state_dict）。**只有 x,y 两个通道**。

**训练**（`forward_train`）：

```python
anchor   = plan_anchor.repeat(B)                       # [B,20,8,2]  米
odo      = norm_odo(anchor)                            # → [-1,1] 归一化空间
t        ~ Uniform{0,…,49}                             # 每样本独立，只用前 50 个扩散步
noisy    = scheduler.add_noise(odo, randn_like(odo), t)# √ᾱ_t·x0 + √(1-ᾱ_t)·ε
noisy    = denorm_odo(clamp(noisy, -1, 1))             # 回米制 → 「当前轨迹点」
```

`add_noise` 的 `ᾱ_t` 来自 `DDIMScheduler(num_train_timesteps=1000, beta_schedule="scaled_linear",
prediction_type="sample")`。**这是"截断扩散"**：模型只见过 t<50 的低噪声区间（ᾱ≈0.999 → 噪声幅度 <3%）。

**推理**（`forward_test`，2 步）：

```python
scheduler.set_timesteps(1000)
roll_timesteps = [10, 0]                       # round(arange(0,2)*10)[::-1]
img = add_noise(norm_odo(anchor), noise, t=8)  # 只在 t=8 加噪声
for k in [10, 0]:
    pts        = denorm(clamp(img))
    poses_reg  = decoder(pts, k)               # 一次完整前向
    x_start    = norm_odo(poses_reg[..., :2])
    img        = scheduler.step(x_start, k, img).prev_sample   # DDIM, η=0
```

因为 `prediction_type="sample"`，`step` 把 `x_start` 当作 `x0` 预测；
`t=0` 那一步的 `prev_sample` 就等于 `x0`，所以**最终输出就是第 2 次前向的结果**，
`roll_timesteps` 的实际作用是把「加噪 anchor → 第一次预测 → 第二次预测」串成两轮精修。
（首步在 t=10 上做 DDIM，但 sample 是 t=8 加噪得到的，两者差 2 步；属于实现细节上的小不一致。）

### 4.2 归一化 `norm_odo` / `denorm_odo`

逐轴仿射映射到 [-1,1]：

```
x:     (x + 1.2) * 2 / 56.9 - 1        ⇄   (z + 1)/2 * 56.9 - 1.2
y:     (y + 20)  * 2 / 46   - 1        ⇄   (z + 1)/2 * 46   - 20
head:  (h + 2)   * 2 / 3.9  - 1        ⇄   (z + 1)/2 * 3.9  - 2
```

覆盖范围：x∈[-1.2, 55.7] m、y∈[-20, 26] m、heading∈[-2, 1.9] rad。
由于 anchor 只有 2 通道，**heading 那一支在这条流水线里是死代码**（切片 `[...,2:3]` 为空）。
作用：把扩散状态限制在 [-1,1]，便于 `clamp` 与 DDIM 的数值稳定。

### 4.3 轨迹点 → 特征

```python
pos_embed = gen_sineembed_for_position(pts, hidden_dim=64)   # 用 x,y；heading 不参与
          # 32 维 sin/cos 编码给 x、32 维给 y → [B,20,8,64] → flatten(-2) → [B,20,512]
feat      = plan_anchor_encoder(pos_embed)                   # Linear(512→256)+ReLU+LN → Linear(256→256)
```

`sineembed` 细节：`dim_t = 10000^(2*(i//2)/32)`，`pos_x = x*2π/dim_t`，再 `stack(sin(偶数位), cos(奇数位))`
→ 每轴 32 维；`pos = cat(pos_y, pos_x)`。

### 4.4 时间步嵌入

```python
t_emb = SinusoidalPosEmb(256)(t)          # 128 个频率，sin/cos 各半 → [B,256]
t_emb = Linear(256→1024) → Mish → Linear(1024→256) → [B,1,256]
```

### 4.5 两层 `CustomTransformerDecoderLayer`

`CustomTransformerDecoder(diff_decoder, num_layers=2)`，每层是 deepcopy 的同构模块。
**重要**：层间 `traj_feature` **不递进**——两层接收同一个 `plan_anchor_encoder` 输出，
只有网格采样/残差基准用的轨迹点会更新（`traj_points = layer_output_xy.detach()`）。

单层数据流（`B,20` = mode 数）：

| # | 子模块 | 计算 | 形状 |
| --- | --- | --- | --- |
| 1 | `cross_bev_attention`（`GridSampleCrossBEVAttention`） | 见下 | `[B,20,256]` |
| 2 | `cross_agent_attention` | `traj` 作 query，30 个 agent query 作 K/V，dropout(0.1)，**加残差** | `[B,20,256]` |
| 3 | `norm1` | LayerNorm | |
| 4 | `cross_ego_attention` | `traj` 作 query，ego query（1 个 token）作 K/V，dropout，**加残差** | `[B,20,256]` |
| 5 | `norm2` | LayerNorm | |
| 6 | `ffn` | `Linear(256→1024) → ReLU → Linear(1024→256)`，**没有残差**，只做 `norm3(ffn(x))` | `[B,20,256]` |
| 7 | `time_modulation` | `Mish → Linear(256→512)` 得 `(scale, shift)`，`x ← x*(1+scale)+shift`（只在 time_embed 上条件化） | `[B,20,256]` |
| 8 | `task_decoder` | 见 4.6 | `[B,20,8,3]`, `[B,20]` |

**`GridSampleCrossBEVAttention`（第 1 步）**：

```
grid_x = pts_x / 32, grid_y = pts_y / 32          # BEV 半幅 32 m → [-1,1]
grid   = stack([grid_y, grid_x])                  # grid_sample 的 (x,y) 对应 (w,h)，故交换
w      = softmax(Linear(256→8)(queries), dim=-1)   # 每个 mode 在 8 个轨迹点上的权重
value  = ReLU(Conv3x3(256→256)(bev))               # [B,256,64,64]
s      = grid_sample(value, grid, bilinear, zeros) # [B,256,20,8]
out    = (w * s).sum(-1) → permute → [B,20,256] → output_proj
return dropout(out) + queries                      # 自带残差
```

`attention_weights` 权重/偏置初始化为 0（初始均匀取 8 点平均），`output_proj` 用 xavier。
含义：每个候选轨迹沿自己的 8 个定位点在 BEV 特征图上**双线性采样**，并按可学习权重聚合，
等价于「按轨迹走向去读那条走廊上的场景特征」。

### 4.6 层内任务头（`DiffMotionPlanningRefinementModule`）

```python
plan_cls = (linear_relu_ln(256,1,2) → Linear(256→1))(x).squeeze(-1)   # [B,20]，末层 bias=logit(0.01)
delta    = (Linear(256→256) → ReLU → Linear(256→256) → ReLU → Linear(256→24))(x)
         → reshape [B,20,8,3]
poses_xy      = delta[..., :2] + 当前轨迹点          # 残差回归，基准是本层输入的点
poses_heading = tanh(delta[..., 2]) * π              # 角度硬约束到 (-π,π)
```

每层都**独立**输出一组 `(poses_reg, poses_cls)`，并被**独立监督**（见 §7.2）。
第 2 层的 `Δ` 是相对**第 1 层输出**的修正，因此两层构成"粗→细"的级联精修。

### 4.7 选择规则

```python
mode = poses_cls[-1].argmax(-1)                  # 只看最后一层的 logits
trajectory = poses_reg[-1][:, mode]              # [B,8,3]
```

训练与推理一致：都用最后一层 logits 的 argmax 选轨迹（训练时也不用 GT 选）。
但 label 用的是**固定 anchor** 与 GT 的距离（§7.2），二者不是同一个量。

---

## 5. Agent 头与语义头

| 头 | 结构 | 输出 |
| --- | --- | --- |
| `AgentHead` | `Linear(256→1024) → ReLU → Linear(1024→5)`；`xy ← tanh(·)*32`，`heading ← tanh(·)*π` | `agent_states [B,30,5]` |
| 同上 | `Linear(256→1)` | `agent_labels [B,30]`（logits，未 sigmoid） |
| `_bev_semantic_head` | 见 §3 | `bev_semantic_map [B,7,128,256]` |

---

## 6. 输出字典

| 阶段 | key | 形状 | 含义 |
| --- | --- | --- | --- |
| 两者 | `bev_semantic_map` | `[B,7,128,256]` | BEV 语义 logits |
| 两者 | `agent_states` | `[B,30,5]` | 预测框（米/弧度） |
| 两者 | `agent_labels` | `[B,30]` | 存在性 logits |
| 训练 | `trajectory` | `[B,8,3]` | 最后一层 argmax 选出的轨迹 |
| 训练 | `trajectory_loss` | 标量 | 两层 LossComputer 之和（**未乘 12**） |
| 训练 | `trajectory_loss_dict` | dict | `trajectory_loss_0` / `trajectory_loss_1` |
| 推理 | `trajectory` | `[B,8,3]` | 2 步 DDIM 后最后一层的 argmax 轨迹 |

`TrajectoryHead.forward` 用 `self.training` 分流，所以**验证阶段走 `forward_test`**，
输出里没有 `trajectory_loss*`，`transfuser_loss` 会自动回退到 `F.l1_loss` 分支（§7.7）。

**评测链路**：`TransfuserAgent` 没有 `requires_metric_cache`、也没有 `compute_trajectory_candidates`，
于是 `run_pdm_score.py` 走 `AbstractAgent.compute_trajectory(agent_input)`
（只前向一次、`predictions["trajectory"].squeeze(0).numpy()`），
再对这条**唯一**轨迹做 PDM 打分——**没有候选重排**，也不读取 metric cache 做选择。

---

## 7. Loss 详解

### 7.0 总览

```python
loss = 12.0 * trajectory_loss        # config.trajectory_weight
     + 20.0 * diffusion_loss         # config.diff_loss_weight   —— 恒为 0
     + 10.0 * agent_class_loss       # config.agent_class_weight
     +  1.0 * agent_box_loss         # config.agent_box_weight
     + 14.0 * bev_semantic_loss      # config.bev_semantic_weight
```

其中 `trajectory_loss = Σ_{l=0,1} [10·L_focal^(l) + 8·L_L1^(l)]`（`LossComputer` 内部已带
`trajectory_cls_weight=10`、`trajectory_reg_weight=8`），所以轨迹项实际权重是 `12×10=120`
（分类）与 `12×8=96`（回归）。

`diffusion_loss` 项：`transfuser_loss` 只在 `"diffusion_loss" in predictions` 时取用，
而 `V2TransfuserModel` 从不产生该 key → **这一项恒为 0**，`diff_loss_weight` 是历史残留。

### 7.1 轨迹 label 分配（`LossComputer`）

对每一层、每个样本：

```
dist[m] = mean_t || GT[t,:2] - plan_anchor[m,t,:2] ||₂      # [B,20]，逐点 L2 再对 8 点取平均
m*      = argmin_m dist[m]                                   # [B]
best    = poses_reg[b, m*]                                   # [B,8,3]
one_hot = scatter(1, m*)                                     # [B,20]，不反传
```

关键点：label 只由**固定、未加噪的 anchor** 与 GT 的几何距离决定，
与当前预测、扩散噪声、层序号都无关 → 两层的分类标签**完全相同**。
`plan_anchor` 是米制原始锚点（不是网络输出），因此标签在整个训练过程中不变。

### 7.2 回归损失 `L_L1`

```
L_L1 = F.l1_loss(best_reg, GT)      # [B,8,3] 逐元素平均（x,y,heading 一起算）
reg_loss = 8.0 * L_L1
```

**只有 `best` 这一个 mode 参与**：`torch.gather` 之后梯度只流回被选中的 mode，
其余 19 个 mode 的回归输出**没有梯度**。这是 DiffusionDrive 与 Drift 最本质的差异之一
（Drift 用 ε/M 的弱监督覆盖所有 mode）。

heading 已在层内被 `tanh*π` 约束到 `(-π, π)`，与 GT 同区间；但两者在 ±π 附近分别取到 +π/−π 时，
L1 仍会产生接近 `2π` 的跳变误差，且模型无法输出 `|θ| ≥ π`。
另外 `x,y` 是**绝对米制坐标**（不是增量），所以该项数值量级随车速/场景尺度变化，
与 Drift 的归一化 L1（按 0.5 m/step 归一）不可直接比较。

### 7.3 分类损失 `L_focal`

```python
loss_cls = 10.0 * py_sigmoid_focal_loss(poses_cls, one_hot, gamma=2.0, alpha=0.25, reduction="mean")
```

逐元素展开（`p = sigmoid(logit)`，`y ∈ {0,1}`）：

```
pt = p·(1-y) + (1-p)·y
w  = (α·y + (1-α)(1-y)) · pt^γ              # γ=2, α=0.25
l  = BCEWithLogits(logit, y) · w
L_focal = mean_{b,m} l                       # 对 B×20 取平均（20 个负类全参与）
```

末层 bias 初始化为 `logit(0.01) = -log(0.99/0.01) ≈ -4.595`，即初始时 20 个 mode 都预测 ~1% 的选中概率。

`py_sigmoid_focal_loss` 是 mmdet 的原版实现：`pt` 变量在源码里其实是 `(1-pt)`，
所以代码用 `pt.pow(gamma)`（注释已说明），与标准 focal loss 等价。

### 7.4 每层损失合并

```python
for idx, (poses_reg, poses_cls) in enumerate(zip(poses_reg_list, poses_cls_list)):
    trajectory_loss = LossComputer(poses_reg, poses_cls, targets, plan_anchor)
    trajectory_loss_dict[f"trajectory_loss_{idx}"] = trajectory_loss
    ret_traj_loss += trajectory_loss
```

两层**等权相加**，再在 `transfuser_loss` 里乘 `trajectory_weight=12`。
由于第 2 层的残差基准是第 1 层的输出（`traj_points` 被替换），
两层 loss 相加等价于对"粗预测"和"细预测"同时施压。

### 7.5 Agent 检测损失（Hungarian 匹配，`_agent_loss`）

**(a) 代价矩阵**（`no_grad`）：

```
ce_cost[b, pred_j, gt_i] = (1 - gt_valid[i]) · logit_j + softplus(-logit_j)   # = BCE(logit_j, gt_valid[i])
l1_cost[b, pred_j, gt_i] = gt_valid[i] · (|gt_x - pred_x| + |gt_y - pred_y|)  # 只用中心点 xy
cost                     = 10 · ce_cost + 1 · l1_cost                         # 复用 agent_class/box_weight
```

**(b) 匹配**：`scipy.optimize.linear_sum_assignment` 逐样本求解（cost 先 `.cpu()`）。
30 个 GT 槽位（含 padding 的无效槽）对 30 个预测做**满射排列**，所以每个预测都会分到一个标签。

**(c) 分类损失**：

```
ce_loss = mean over (B, 30) of BCEWithLogits(pred_logit[matched], gt_valid[matched])
```

标签来自匹配到的 GT 槽位：匹配到真实框是正类（1），匹配到 padding 槽是负类（0）。
因此"背景抑制"是靠 padding 槽隐式完成的，**没有额外的 no-object 项**。

**(d) 框回归损失**：

```
l1 = |Δx| + |Δy| + |Δθ| + |Δl| + |Δw|          # 5 维 L1 求和
l1_loss = Σ_matched (l1 · gt_valid) / max(Σ gt_valid, 1)
```

即按**真实目标数**归一化，匹配到 padding 槽的预测（`gt_valid=0`）不贡献梯度。
注意 `num_gt_instances=0` 时被置成 1 以避免除零。

### 7.6 BEV 语义损失

```
bev_semantic_loss = F.cross_entropy(pred [B,7,128,256], gt [B,128,256].long())
loss += 14 · bev_semantic_loss
```

标准多类交叉熵，对 B×128×256 个像素取平均；背景类 0 也参与（占绝大多数像素）。

### 7.7 验证阶段

`predictions` 里没有 `trajectory_loss` → 用

```
trajectory_loss = F.l1_loss(predictions["trajectory"], targets["trajectory"])   # [B,8,3] 逐元素
loss = 12·trajectory_loss + 10·agent_cls + 1·agent_box + 14·bev_ce
```

注意验证用的是 **2 步 DDIM 采样得到的轨迹**（`forward_test` 内有 `torch.randn`），
所以每次调用结果不同，val loss 本身带采样噪声；而训练 loss 是对 2 层各自的输出求和，
两者**不可直接比较**。

### 7.8 日志 key

`AgentLightningModule._step` 会记录 `transfuser_loss` 返回的每个标量
（外加 `trajectory_loss_dict` 展开的两项）：

| key | 是否含权重 |
| --- | --- |
| `loss` | 总和（含 12/10/1/14） |
| `trajectory_loss` | 含 ×12 |
| `trajectory_loss_0` / `trajectory_loss_1` | **不含** ×12（只含层内 10/8） |
| `diffusion_loss` | 恒 0 |
| `agent_class_loss` / `agent_box_loss` / `bev_semantic_loss` | 各含 10 / 1 / 14 |

---

## 8. 超参与训练设置

| 项 | 值 | 说明 |
| --- | --- | --- |
| `trajectory_sampling` | 4 s / 0.5 s → 8 poses | |
| `num_poses` / `ego_fut_mode` | 8 / 20（`ego_fut_mode` 在 `TrajectoryHead` 里**硬编码 20**） | |
| `tf_d_model` / `tf_d_ffn` / `tf_num_layers` / `tf_num_head` | 256 / 1024 / 3 / 8 | decoder 与传播宽度 |
| `num_bounding_boxes` | 30 | agent query 数 |
| 图像/LiDAR 分辨率 | 256×1024 / 256×256 | |
| `bev_features_channels` | 64 | FPN 通道 |
| `bev_pixel_size` / 语义图尺寸 | 0.25 m / 128×256 | |
| 扩散 | 1000 步 `scaled_linear`，训练只用 t<50，推理 2 步 | |
| loss 权重 | 12 / 10 / 8 / 20(未用) / 10 / 1 / 14 | 见 §7 |
| 优化 | AdamW，lr **6e-4**，wd 1e-4，image encoder lr×0.5 | `WarmupCosLR(lr, min_lr=1e-6, epochs=100, warmup_epochs=3)` |
| 回调 | `TransfuserCallback` | 可视化逻辑全部被注释掉，实际是空实现 |

规模量级（≈）：两个 ResNet-34 约 4.3×10⁷、4 个 GPT 融合块约 0.9×10⁷、query decoder 约 2.4×10⁶、
轨迹头两层约 4×10⁶，整网约 **6×10⁷**。

---

## 9. 与 Drift 的对照

| 维度 | DiffusionDrive | Drift |
| --- | --- | --- |
| 生成方式 | **截断扩散** + DDIM 2 步迭代 | 单步 residual 回归（无去噪链） |
| 时间分辨率 | 2 Hz × 8 = 4 s，米制 | 10 Hz × 40 = 4 s，归一化增量 `(dx,dy,cos,sin)` |
| 先验 | kmeans anchor `[20,8,2]`，加噪 | anchor_gaussian2（+ 训练期 GT bridge） |
| 场景条件 | 31 query + **64×64 cross-BEV 网格采样** | 31 query（cross-attn），无网格采样 |
| 生成器 | 2 层 `CustomTransformerDecoderLayer`（256 宽） | 3 层 DiT（192 宽），含分段变体 |
| 回归监督 | **只有 anchor-nearest 一个 mode** | 全部 20 个 mode（ε/M 弱监督） |
| 分类监督 | focal，权重 120 | focal，权重 120（同源）|
| 额外损失 | agent 检测 + BEV 语义 | 漂移场 + 分段一致性 + hybrid 累计 XY |
| 轨迹选择 | 最后一层 logits argmax | 选择头 logits argmax |
| 评测 | 单条轨迹直接打分（无候选） | 同样单条打分，但可选 `compute_trajectory_candidates` |
| 输入 | 8 路相机（用 3 路）+ LiDAR | 3 路相机 + LiDAR + 路线 |

两者共享：TransFuser 骨干、65 token 场景编码、256 维 query decoder、fixed-anchor 的 focal 分类分支
（`linear_relu_ln(·,1,2)` + bias=logit(0.01) + `py_sigmoid_focal_loss`）、`trajectory_weight=12`。

---

## 10. 已知问题 / 注意点

1. **`plan_anchor_path` 是别人机器上的绝对路径**
   （`/home/users/bencheng.liao/.../kmeans_navsim_traj_20.npy`），仓库内没有任何 `.npy`，
   `diffusiondrive_agent.yaml` 也没有覆盖它 → 直接用默认配置实例化 `TrajectoryHead` 会 `np.load` 失败。
2. **图像骨干硬编码 `pretrained=True`**（无 `image_pretrained` 开关，异常分支仍强制 true），
   离线环境需要 `bkb_path` 或本地 timm 缓存；Drift 才补上了 `image_pretrained` 配置项。
3. **`DiffMotionPlanningRefinementModule` 的零初始化从未生效**：构造参数 `if_zeroinit_reg=True`，
   但函数体第一件事就是 `self.if_zeroinit_reg = False`，所以回归分支不是零初始化。
4. **FFN 没有残差**：`traj_feature = norm3(ffn(traj_feature))`，与标准 Transformer 不同。
5. **层间特征不递进**：2 层 decoder 接收同一个 `traj_feature`，只有 `traj_points` 被更新。
6. **`norm_odo/denorm_odo` 的 heading 分支是死代码**（anchor 只有 2 通道；若给 3 通道，
   `poses_reg[...,:2] + noisy` 会直接广播报错）。
7. **推理的扩散步不一致**：加噪在 t=8，第一步 DDIM 在 t=10；且 `forward_test` 每次调用都
   `torch.randn`，评测结果不可复现（无固定噪声）。
8. **`ego_fut_mode=20` 与 `step_num=2`、`timesteps` 上限 50 都是硬编码**，不随 config 变化。
9. **`diffusion_loss` 项恒 0**，`diff_loss_weight=20` 与 `TrajectoryHead.diff_loss_weight=2.0`
   都是残留；`ConditionalUnet1D` 被 import 但从未实例化。
10. **缓存名与旧 TransFuser baseline 完全相同**（两边都是 `"transfuser_feature"` / `"transfuser_target"`，
    且 target 的四个 key 与实现逐行一致），因此 `agent=diffusiondrive_agent` 与 `agent=transfuser_agent`
    会命中同一份缓存、不会重复计算——但也意味着两者无法分目录管理，改其中任一个 target 逻辑都要清缓存。
11. **评测无候选重排**：`TransfuserAgent` 未实现 `requires_metric_cache` 与
    `compute_trajectory_candidates`，`run_pdm_score.py` 只对单条轨迹打分。
12. **`AbstractAgent.compute_trajectory` 不把 features 搬到模型 device**，
    且 `.numpy()` 要求 CPU 张量 —— DD 的评测路径实际上只能在 CPU 上跑；
    另外它用默认 `TrajectorySampling`（4 s / 0.5 s）构造 `Trajectory`，与配置一致所以没暴露问题。
13. **`WarmupCosLR`（DD 版）在 param group 没有 `lr_scale` 时直接返回统一 lr**，
    会丢掉 `paramwise_cfg` 里 `image_encoder: lr_mult=0.5` 设置的分组学习率；
    Drift 版本改成了 `lr * base_lr / self.lr`（`modules/scheduler.py` vs `drift_scheduler.py`）。
14. **`build_all_sensors(include=[3])` 加载 8 路相机只用 3 路**，缓存 I/O 有明显浪费。