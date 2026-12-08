# DINOv2Drift / CRZR 定稿方案

本方案用于修改 `planner-navsim` 分支上基于提交 `244ef5e` 的 DINOv2Drift。人类驾驶轨迹（GT）和全部入选的可行教师轨迹共同构成主要重建监督，每条正例各自匹配一条生成轨迹。其余生成轨迹只接受小权重的 GT 回归。候选条件下的未来表征同时用于轨迹生成和最终选轨。

## 1. 一次解码，两次评分

| 顺序 | 输入与输出 |
|---|---|
| 场景编码与先验采样 | 当前四摄经 DINOv2 得到场景 token；默认使用当前 11 维自车状态。采样 $M=20$ 条锚点先验，每条含未来 4 秒的 8 个 $(x,y,\psi)$。 |
| 第一次评分 | 学生评分器对先验组输出每模式的前两秒表征 $z_2$、整轨表征 $z_4$ 和六项质量分数。 |
| 轨迹修正 | 分段解码器读取先验几何、场景、自车状态以及第一次评分的条件，一次并行生成 20 条修正轨迹。三个重叠段沿用 $z_2,(z_2+z_4)/2,z_4$，各段附加同一先验的六项概率。 |
| 第二次评分 | 同一个学生评分器对修正后的整组候选重新打分，按现有 NAVSIM-v1 效用取最高分，返回一条八点轨迹。 |

生成器输入端延续现有 `detach()` 边界。WM 提供候选在当前场景下的预测后果，生成器通过场景对应的轨迹目标学习使用这些条件。训练无需比较教师原生组与学生先验组的效用，也无需构造 84 条的联合评分组。[模型前向](../navsim/agents/dino_drift/dino_drift_model.py#L36) · [生成器条件](../navsim/agents/dino_drift/drift_decoder/head.py#L82)

## 2. 正样本池与对称去重

GT 始终入池。对教师原生的 64 条轨迹，沿用当前运动学检查，以及无责任碰撞 NC、可行驶区域 DAC、行驶方向 DDC、碰撞时间 TTC 的教师预测概率门槛 0.90、0.90、0.85、0.80。对通过门控的候选按教师效用从高到低贪心选择。与 GT 和每条已选支撑的距离都达到 1 时才入池。

同一场景内所有比较使用相同尺度。按正文口径，$T_{b,k,8,xy}$ 表示场景 $b$ 中第 $k$ 条原生教师轨迹的终点，坐标轴取当前自车纵向和横向。

$$
L_{x,b}=\max\!\left(1.0\ {\rm m},\ 0.1\max_k\|T_{b,k,8,xy}\|_2\right),
\qquad L_y=0.9\ {\rm m}.
$$

$$
d_b(p,q)=\frac18\sum_{t=1}^{8}
\sqrt{\left(\frac{p_{t,x}-q_{t,x}}{L_{x,b}}\right)^2+
      \left(\frac{p_{t,y}-q_{t,y}}{L_y}\right)^2}.
$$

该距离对交换 $p,q$ 对称，用于剔除几何近似的轨迹。实际教师支撑数 $R$ 至多为 $\min(8,M-1)$，同时遵守配置中更小的 `max_teacher_positives`。重建主覆盖和 Drift 共用这组正例权重：当 $R>0$，GT 占 0.6，$R$ 条教师轨迹各占 $0.4/R$；$R=0$ 时 GT 占 1。使用 `positive_weight_mode=uniform`。四项安全门控只应用于教师候选，代表教师的预测判定。[正样本构造](../navsim/agents/dino_drift/targets.py#L51)

## 3. 重建监督：一对一正例主覆盖与未匹配轨迹的弱 GT 回归

**主覆盖 `loss_rec_cover`。** 对场景 $b$，正例集合 $\mathcal P_b$ 含 GT 和全部 $R_b$ 条入选教师轨迹。先按未扰动固定锚点到 GT 的八点 XY 平均距离确定 `gt_idx`，将该模式留给 GT。然后用 ACDP `match_positives` 的矩形匈牙利指派，在剩余模式中为每条有效教师正例分配一个独立模式，最小化生成轨迹到所分配正例的加权位姿误差总和。只在有效正例上做离散指派，停止指派梯度，实际回归用被选中的生成轨迹计算。ACDP 原函数按当前预测代价选 GT 模式；本方案的适配点是预先保留已经确认的固定锚点 `gt_idx`。[NAVSIM 的 GT 编号](../navsim/agents/dino_drift/targets.py#L31)

记 $\alpha(b,p)$ 为分配给正例 $p$ 的生成模式，$e(g,p)=\|\Delta_{\rm pose}(g,p)\|_1/24$ 为八个 $(x,y,\psi)$ 位姿的平均 L1，航向差回绕到主值区间。记录的基础覆盖损失为

$$
L_{\rm cover}=\frac{\lambda_{\rm rec}}{B}\sum_{b=1}^{B}
\sum_{p\in\mathcal P_b:\, w_{b,p}>0} w_{b,p}\,e(g_{b,\alpha(b,p)},p).
$$

**弱 GT 回归 `loss_rec_unmatched`。** 令 $\mathcal U_b$ 为该场景中未分给任何有效正例的模式。把它们各自到同一条人类 GT 的误差取平均，再对场景取平均。空集合对本项贡献零。

$$
L_{\rm unmatched}=\frac{\lambda_{\rm rec}}{B}\sum_{b=1}^{B}
\frac{\sum_{m\in\mathcal U_b}e(g_{b,m},{\rm GT}_b)}
     {\max(1,|\mathcal U_b|)},\qquad
L_{\rm rec}=(1-\varepsilon)L_{\rm cover}+\varepsilon L_{\rm unmatched}.
$$

默认采用 ACDP 的 `relaxed_wta_eps=0.05`，$\lambda_{\rm rec}=1$。例如 $M=20,\ R_b=4$ 时，5 条已匹配轨迹合占 95%：GT 对应模式占 57%，四条可行教师轨迹对应的模式各占 9.5%。剩余 15 条平分 5% 的弱 GT 回归，每条约 0.33%。这样，即使某条可行变道支撑离人类 GT 很远，也会有一条生成轨迹对它接受主覆盖监督。

弱项的作用是给未匹配模式一个温和的位姿约束。它会把这些模式往同一条 GT 拉，所以小系数只在未匹配集合上使用。$R_b=0$ 时仅 GT 占用一个模式，其余模式均参与弱项；全部模式均已匹配时按上述公式仅保留 $(1-\varepsilon)L_{\rm cover}$。训练与离线验证使用相同公式。移除 `loss_repair`，全轨 XY Drift 和相邻段重叠一致性沿用现有实现。

## 4. 评分器与两种未来监督

- **学生阶段一。** 每条候选独立编码前四个位姿，在查询端加入当前自车状态嵌入，对共享场景进行交叉注意力，再经前馈层和归一化得到 $z_2$。同场景、同自车状态、同前缀应得到相同的 $z_2$，不受其他候选或自身后四点影响。新结构在入口注入 ego 一次；旧 checkpoint 仍按旧结构前向。
- **学生阶段二。** 将 $z_2$ 与后四点编码相加，保留当前跨候选交互及场景注意力，得到 $z_4$，由六个头预测 NC、DAC、DDC、TTC、进度和舒适性。先验和最终候选共享评分器，分别以各自完整候选组运行。
- **真实未来监督。** 单独用人类 GT 前四点、场景记忆与对应 ego 得到 $z_2^{GT}$。训练头 `future_readout_2s` 预测真实记录中 `+2 s` 的 384 维视觉特征；仅有效标签参与余弦损失。此支路对场景记忆和投影后的 ego 停止梯度，更新前缀分支及读出头。
- **教师整轨表征蒸馏。** 在线 World4Scorer 在原有两次分组打分时，分别返回 20 条先验及 20 条最终候选的六项 logits 和 256 维 $q^T$。取 `future_predictor.out_norm` 输出、即教师加 ego 前的表征。学生用同一个训练专用的无偏置 `latent_readout: Linear(256,256)` 从各组 $z_4$ 预测对应组 $q^T$，候选顺序一一对应，教师冻结。这一步复用现有教师前向和图像编码。$q^T$ 是整轨候选表征，真实的未来视觉标签只用于前一项。

[学生评分器与 GT 读出](../navsim/agents/dino_drift/selector.py#L117) · [教师表征及分组](../navsim/agents/dino_drift/teacher_adapter.py#L93)

## 5. 总损失与训练、验证、部署口径

下式的 $L_{\rm rec}$ 已包含第 3 节的主覆盖与未匹配弱项，每个权重只应用一次。

$$
L_{\rm train}=L_{\rm rec}+0.05L_{\rm drift}+0.1L_{\rm overlap}
+L_{\rm quality}+0.5L_{\rm rank}+L_{\rm future,2s}+0.5L_{\rm latent}.
$$

其中 $L_{\rm quality}$ 是教师原生 64 条、学生先验 20 条、学生最终 20 条的三组软标签 BCE 的算术平均；$L_{\rm rank}$ 只对最终候选做组内效用 KL，温度为 1.0。$L_{\rm latent}$ 是先验组和最终组各自的平均余弦误差再取算术平均。默认 `repair_weight=0`、`latent_distill_weight=0.5`、`full_history_status=false`。本方案适用于训练脚本的 CRZR 路径；baseline 和旧架构有各自的加载与训练路径。[损失入口](../navsim/agents/dino_drift/dino_drift_model.py#L79) · [训练脚本](../scripts/training/run_dino_drift_training.sh#L35)

| 运行方式 | 计算及日志 |
|---|---|
| 默认 CRZR 训练 | 离线读取教师原生组和真实未来标签；冻结教师在线评分两组学生候选。计算完整训练目标，记录基础 `loss_rec_cover`、基础 `loss_rec_unmatched` 及合成的 `loss_rec`。另记三组 BCE、`loss_rank`、`loss_future_2s` 和 `loss_latent_distill`。 |
| 默认离线验证 | 按训练定义记录上述三项重建指标，并计算 `loss_drift`、`loss_consistency`、`quality_native`、启用的真实未来项及几何 ADE。未来标签全无效时沿用掩码归约并记录有效比例。离线汇总单列，便于比较有相同标签的训练和验证分量。 |
| 显式在线验证 | 启用 `validate_student_scores=true` 且提供相应标签时，按训练定义计算学生先验与最终组 BCE、排名和潜表征项。 |
| 部署 | 仅执行学生视觉编码、先验评分、一次轨迹修正和最终评分。按已有聚合公式选择最高效用轨迹。 |

## 6. 代码落点与验收

| 位置 | 实施内容 |
|---|---|
| [targets.py](../navsim/agents/dino_drift/targets.py) | 按场景共享尺度去重，限制有效支撑数，将教师正例的总权重均分给入选轨迹。 |
| [loss.py](../navsim/agents/dino_drift/drift_decoder/loss.py) | 固定 GT 模式，为全部有效教师正例分配不同的生成模式。主覆盖使用正例权重，弱项平均未匹配模式到 GT 的误差。按第 3 节组合两项，移除旧 `loss_repair`。 |
| [teacher_adapter.py](../navsim/agents/dino_drift/teacher_adapter.py) | 在线 World4Scorer 按需返回两组候选表征，保留原分组与磁盘缓存格式。 |
| [selector.py](../navsim/agents/dino_drift/selector.py) | 新版独立前缀、ego 前移、真实未来与整轨教师表征的独立读出。 |
| [dino_drift_model.py](../navsim/agents/dino_drift/dino_drift_model.py) | 接入两个在线组的表征、损失权重和缺少在线标签时的验证分支。 |
| [Python 配置](../navsim/agents/dino_drift/dino_drift_config.py) 与 [Hydra 配置](../navsim/planning/script/config/common/agent/dino_drift_agent.yaml) | 同步新版 CRZR 默认值，含 `relaxed_wta_eps=0.05`、独立前缀和整轨蒸馏；基本 Agent 配置继续支持 baseline。 |
| [dino_drift_agent.py](../navsim/agents/dino_drift/dino_drift_agent.py#L82) | 根据 checkpoint 构建相应阶段一与读出头；完整续训恢复对应模型、优化器和 EMA。部署加载同时处理实时权重及 EMA 中的 `future_readout_2s` 和 `latent_readout`，严格加载推理所需参数。 |

验收以实现行为为准：

1. 在零支撑、一条支撑、八条支撑及 $M<20$ 的案例中，GT 模式固定，每条有效教师轨迹在主覆盖中对应一个互不重复的非 GT 模式。复核第 3 节的 20 模式、4 支撑权重示例；已匹配模式不重复进入弱项，零权重填充槽不占用模式，未匹配集合为空时弱项为零。
2. 交换任意两条轨迹不改变同场景去重距离。候选的其他组员或轨迹后缀发生变化时，新版第一阶段对相同前缀的输出保持一致。
3. 教师对两组候选各自评分一次并返回配对表征；真实未来监督和教师潜表征监督分别计权、分别记录。默认离线验证无需在线标签即可完成。
4. 旧 CRZR 可以按原结构严格加载，新版可完整续训；同一权重切换为只含部署参数的评估模型后，对同一输入得到一致的最终候选、评分与选中索引。

本文件规定待实现的结构、监督和接口。几何去重表示轨迹差异，教师门控表示预测合规；该方法通过条件生成学习修正，并未给每条先验施加“修正后效用必须提高”的约束。
