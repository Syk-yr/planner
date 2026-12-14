# Frontier v13 历史实验与原图全量验证

2026-12-13　·　dino_drift　·　NAVSIM navtest

**历史结果的适用范围**　以下原图结果对应提交 `65546fc`。当前仓库已移除 v13 双视觉集成和复现入口。新模型、重建命令和本机验证见 [Frontier 单视觉评分器](FRONTIER_RECORDING.md)。新评分器尚无重训后的 PDMS 成绩。

旧复现入口原图均分 **94.00584657**，比一阶段 CRZR 高 0.32146 分，比原 frontier 高 0.48402 分。与标准 v13 的差为 +0.00737 分，按驾驶记录重采样的 95% 配对区间为 [−0.00132, +0.02697]。单个场景的贡献超过整个差值。观察过 navtest 回放后才确定复现路径。旧权重元数据中的 `zero_navtest_tuning` 无法证明整轮实验与测试反馈隔离。以下数字用于回顾已观察样本，不能用来判断复现路径改善了泛化，也不能继续据此调参。

当时在远端训练、调试和打包，在本机运行测试。评分网络来自 `frontier_opt_v3`。下列文件保存在本机实验目录，未纳入 Git。

| 交付项 | 路径或值 |
|---|---|
| 正式入口 | `agent=frontier_v13_replay_agent` |
| 单文件权重 | `/home/syk/workspace/planner-navsim/exp/frontier_crossfit/frontier_v13_replay_context.ckpt` |
| 权重 SHA-256 | `d38fe8388908f17a3435d4e2c241ac68fee1b059e9472a485663ddef6711e6ff` |
| 正式逐场景结果 | [official_full.csv](../exp/frontier_crossfit/v13_context_official/official_full.csv) |
| 配对明细与统计 | [四组结果逐场景对齐](../exp/frontier_crossfit/v13_context_official/paired.csv) · [各项分解和区间](../exp/frontier_crossfit/v13_context_official/paired_summary.json) |
| 测试组成 | [24 个分组及有效数](../exp/frontier_crossfit/v13_context_official/verified_parts.csv) · [权重与场景清单](../exp/frontier_crossfit/v13_context_official/manifest.json) |
| 部署身份核对 | [权重核对](../exp/frontier_crossfit/v13_context_identity.json) · [实现和配置的 SHA-256](../exp/frontier_crossfit/v13_context_source.sha256) |

## 1. 同一批场景上的变化

各版本取原 CRZR 测试的唯一有效 token 集合。每条记录取 0–1 计分，排除汇总行后计算所有场景的算术平均值乘 100。原始图像的两轮正式复核均由 `run_pdm_score.py` 执行。按完整日志切成 24 组，外层 4 路并行，组内 sequential。每轮覆盖同样的 136 个日志、44 段原始驾驶记录、12,146 个有效场景，重复、遗漏和失败数均为 0。各分组和完整 CSV 已逐项对齐。

| 模型和口径 | 得分 | 相对 CRZR |
|---|---:|---:|
| 一阶段 CRZR，原始验证 | 93.68438 | — |
| 二阶段 pdm_selector，epoch03 | 93.63442 | −0.04996 |
| 二阶段 pdm_selector，last | 93.61624 | −0.06814 |
| 二阶段 frontier，epoch19 | 93.52183 | −0.16255 |
| 并行 v13，固定候选回放 | 94.00585 | +0.32147 |
| 同一 v13，原始部署入口重新读取图像 | 93.99847 | +0.31409 |
| **历史复现入口，正式原图全量** | **94.00585** | **+0.32146** |

`crzr_pdm_select` 的 98.12158 分是事后逐候选评测得到的上限。它读取评测场景的 metric cache，对每条候选模拟后再选最高分。部署模型仅使用四路当前 RGB 图像与自车状态选轨，两个选择开关均为 false。评测程序在选轨后用场景数据计算分数。

| 正式原图分项，均值 × 100 | CRZR | 原 frontier | 复现版 | 复现版相对 CRZR |
|---|---:|---:|---:|---:|
| 无责任碰撞 NC | 99.11082 | 99.06142 | 99.09024 | −0.02058 |
| 可行驶区域合规 DAC | 98.64976 | 98.44393 | 98.77326 | +0.12350 |
| 自车进度 EP | 90.60985 | 90.65779 | 91.24319 | +0.63335 |
| 碰撞时间合规 TTC | 96.43504 | 96.27038 | 96.36094 | −0.07410 |
| 舒适性 C | 100.00000 | 100.00000 | 100.00000 | 0 |
| 行驶方向合规 DDC | 97.94583 | 98.00346 | 97.94994 | +0.00412 |

改善主要来自进度和可行驶区域。NC 为零的场景从 103 个增至 106 个，TTC 为零从 433 个增至 442 个。DAC 为零从 164 个降至 149 个。不同失败原因可能发生在同一场景。

## 2. 二阶段为何会落后

这次评测的逐轨迹公式为 `S = NC × DAC × (5 × TTC + 5 × EP + 2 × C) / 12`。按每行原始分项重算，结果与正式 CSV 的最大绝对误差小于 4×10⁻¹⁶。DDC 在这次配置中单独记录。任一乘法门为零，整条轨迹的实际收益就归零。模型如果把危险轨迹的 NC 或 DAC 估为接近 1，仅数个百分点的预期进度差就能改变排序。

原 frontier 在冻结候选生成器后，主要拟合教师的六项软目标及潜变量。两个问题会直接影响最终决策。

- **蒸馏会复制高置信误判。** 对一项二元分数，忽略共同归一化，教师 KL 对学生 logit 的直接梯度为 `w × (p学生 − p教师)`，真实标签为 0 时 BCE 的梯度为 `p学生`。训练池中有 5,777 个候选实际越界且学生预测 DAC 超过 0.9。两种直接梯度的均值分别为 0.00681 和 0.95988。2,532 例的蒸馏梯度甚至会继续抬高合规预测。这只衡量该损失项的梯度。详见 [梯度统计](../exp/frontier_transfer/direct_gradient.json)。
- **各分项预测相乘会忽略相关性。** 令 `G = NC × DAC`、`U = (5 TTC + 5 EP + 2 C) / 12`。在给定观测和候选后，`E[GU] = E[G]E[U] + Cov(G,U)`，G 本身也包含相关项。分别估计边际均值再相乘容易错估近似并列候选的联合收益。对二阶段，直接检验换轨新增零分、挽回零分及双方均非零时的净收益，更容易定位误差。

| 相对一阶段的总分贡献 | 原 frontier | 复现版 |
|---|---:|---:|
| 一阶段非零，换轨后为零 | 68 例，−0.49702 | 37 例，−0.25440 |
| 一阶段为零，换轨后非零 | 38 例，+0.27334 | 51 例，+0.36709 |
| 双方均非零 | 11,813 例，+0.06113 | 11,844 例，+0.20877 |
| 总计，按未舍入值计算 | −0.16255 | +0.32146 |

原 frontier 在双方均非零时确有收益，但新增零分的损失超过了这部分收益和挽回的收益之和。复现版总零分从 CRZR 的 265 例降至 251 例。

## 3. 失败案例与反例

以下候选从 0 编号。前四个场景的原始 CRZR 和 frontier 均生成同一组 20 条候选，逐坐标最大绝对差为 0。候选编号取自单独的推理回放和原图探针，正式逐场景 CSV 用于核对实测分数。

| 场景 token | CRZR | 原 frontier | 复现版 | 失分机制 |
|---|---|---|---|---|
| `480f8beca45f53cd` | 13，满分 | 5，零分 | 13，满分 | 5 号在 3.7 秒越界。原 frontier 给它的 DAC 为 0.98726，且进度更高，效用仅比 13 号高 0.00000162。 |
| `8aa8e3e16c035d5e` | 4，满分 | 16，零分 | 16，零分 | 16 号在 3.7 秒发生责任碰撞。教师也选 16。原 frontier 预计进度提升约 0.050，复现版仍给 16 号约 0.99546 的 NC。 |
| `eed801b1cd035275` | 6，零分 | 1，满分 | 1，满分 | 6 号发生碰撞。原 frontier 愿意放弃一部分预测进度，选到更安全的 1 号。 |
| `cfa1a5ff80355988` | 4，零分 | 5，满分 | 5，满分 | 原 frontier 对两条候选的 NC 都高于 0.9998，却仍选对 5 号。硬性禁止近似并列时换轨会丢失这次修复。 |

[越界回放图](../exp/frontier_repair_20261212/cases/480f8beca45f53cd_replay.png) · [碰撞回放图](../exp/frontier_repair_20261212/cases/8aa8e3e16c035d5e_replay.png) · [原始候选的教师与学生预测](../exp/frontier_repair_20261212/cases/candidates.csv) · [复现版原图探针](../exp/frontier_crossfit/v13_context_official/probe_candidates.csv)

## 4. 历史复现版本如何选轨

1. CRZR 用图像和自车状态生成 20 条候选，每条包含 8 个位置与航向采样点。辅助分支生成的 64 条轨迹为评分提供邻域信息，最终输出仍取自前述 20 条。
2. 并行实验中 W10 结合 W4S 视觉、辅助轨迹邻域与 CRZR 的 2 秒和 4 秒预测特征。C11 使用 CRZR 场景、运动学特征、潜变量和基础分数。六个分项分别在 logit 空间融合，W10 占 60%，C11 占 20%，一阶段 CRZR 占 20%，再按上述计分结构选轨。
3. 原回放的辅助轨迹来自 v6 自车历史投影，而原 v13 正式入口改用了 v13 的历史投影。两版视觉网络 226 个状态项相同，历史投影的权重和偏置不同。固定视觉特征后改变这一步，12,146 例中 28 例改变了选轨。
4. 复现版随权重保存 v6 投影的 3,072 个标量，仅用于 FP32 辅助轨迹生成。视觉特征与辅助轨迹分别按原回放精度做 FP16 往返，v13 评分分支仍用自己的自车编码。v13 原有 1,127 个状态项逐项一致。原图输入在运行时计算这些特征，无需按场景读取回放预测。远端先在 4,336 个开发场景核对该路径，再在本机原图全量评测。

注意区分回放精度和训练缓存。该版本的 `frontier_pool_cache.py` 按 FP32 保存 `teacher_trajectories`，`prepare_frontier_v13_data.py` 将 W4S 场景特征转为 FP16。复现入口对两者都做往返量化。此处的回放记录不能证明历史 W10 的所有训练锚点都来自 v6 或都按 FP16 存储。

**对分差影响最大的场景为 `819d4bdcb0855118`。** 原 v13 正式入口选择 9 号，驶出可行驶区域得到 0 分。复现版选择 17 号，得 1 分。复现版中两条预测效用只差约 0.00000834。该例为均分贡献 +0.00823 分，其余 12,145 例的差值按原 12,146 例分母合计贡献 −0.00086 分，所以两次正式原图结果相差 +0.00737 分。见 [14 个变化场景](../exp/frontier_crossfit/v13_context_official/changes_from_original.csv)。

与原并行回放相比，复现版均分低 0.00000461 分，零分场景集合相同。64 个原图探针中 63 个选轨与回放一致。唯一分项差异超过 0.0001 的场景为 `31cda9ad4b8257b9`。正式入口下候选 2 和 19 的预测效用相同，选到 2 号，回放选择 19 号。实测总分从 0.96271586 变为 0.96215731。见 [差异明细](../exp/frontier_crossfit/v13_context_official/differences.csv)。

## 5. 评分头交叉拟合的边界

远端对 85,109 个训练场景按 101 段原始驾驶记录分成三折，随机初始化基础分项头，用没有参与该头拟合的记录产生预测，训练换轨收益模型。将 18,179 个开发场景按原始驾驶记录分成校准组 A（9,504）与审计组 B（8,675）。第二组实验在 A 内再按记录分折，学习四种收益和代价的校正。下表的测试列均为固定候选回放。

| 方案 | 开发 B | 本机 navtest |
|---|---:|---:|
| 第一组，训练内预测 inside | 96.23729 | 93.74299 |
| 第一组，折外预测 gain | 96.13849 | 93.75325 |
| 第二组，未经校准的 prior | 95.94538 | 93.94395 |
| 第二组，有限校正 nested | 95.96405 | 93.87165 |
| 第二组，全量校正 calibrated | 95.99540 | 93.76366 |

第一组的折外训练只带来约 0.01025 分测试增益。第二组中，增加校正强度使开发分上升，测试分反而降低。上一轮 risk 方案的新增零分预计累计损失为 7.62，实际为 85.34。交叉拟合能检查基础头的训练内偏差，但冻结编码器经历过哪些数据也会影响结论。

CRZR 的训练清单覆盖 978 个日志。W4S 的公开训练流程合并了训练和开发日志，覆盖 103,288 个可用场景，训练步数与权重记录相符。这提示本次开发集可能已参与 W4S 训练。并行 v13 的开发划分中，54 个开发日志分属 35 段原始驾驶记录，其中 32 段也出现在对应训练侧。原始驾驶记录相同的片段会共享场景信息。复现版构建前已看到并行回放结果，原图全量复核使用同一套 navtest。以上成绩证明了这次测试的实际表现，对其他数据的泛化仍需独立验证。

相对 CRZR，按原始驾驶记录分组重采样的 95% 配对增益区间为 +0.14332 到 +0.49639 分。相对原 v13 的区间为 −0.00132 到 +0.02697 分，包含零。区间描述对应的分数差，且未校正多次模型比较。复现路径的直接作用是恢复原计算流程。

当时提出的后续假设优先针对 `8aa8` 一类教师和学生共同漏检的碰撞。可用训练侧闭环 NC、DAC 对高置信误判候选做显式监督，增加与一阶段安全轨迹的成对排序约束。按整段驾驶记录隔离基础预测和风险校准训练，用冻结的观测编码器未见过的驾驶记录复核新增零分代价、挽回收益及 TTC 的变化。该方案尚待验证。

## 6. 复现历史结果

本机已单独留存旧版源码。下面的命令仅用于复现旧结果。实验实际采用分片运行，每组的原命令和版本信息保存在 `part_*/run_*/command.json` 与 `code/hydra/`。此处省去每组的日志筛选，并给复测使用单独的实验名称。需使用包含 `frontier_v13_replay_agent` 的项目版本，匹配文件见 [版本清单](../exp/frontier_crossfit/v13_context_source.sha256)。

```bash
cd /home/syk/workspace/planner-navsim/exp/frontier_cleanup/baseline_65546fc
export PYTHONPATH="$PWD" NAVSIM_DEVKIT_ROOT="$PWD"
export NAVSIM_EXP_ROOT=/home/syk/workspace/planner-navsim/exp
export OPENSCENE_DATA_ROOT=/mnt/F/navsim
export NUPLAN_MAPS_ROOT=/home/syk/workspace/Planner/dataset/nuplan/maps
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/home/syk/miniconda3/envs/plan/bin/python -u navsim/planning/script/run_pdm_score.py \
  train_test_split=navtest \
  agent=frontier_v13_replay_agent \
  agent.checkpoint_path=/home/syk/workspace/planner-navsim/exp/frontier_crossfit/frontier_v13_replay_context.ckpt \
  agent.pdm_selection=false agent.teacher_selection=false \
  worker=sequential experiment_name=frontier_crossfit/verify_from_images
```

训练及调试根目录为远端 `/home/syk/planner`。本机留存了[评分分支和权重来源](../exp/frontier_crossfit/v13_identity.json)、[训练与开发划分](../exp/frontier_crossfit/scope.json)、[首组配对结果](../exp/frontier_crossfit/paired_summary.json)和[第二组配对结果](../exp/frontier_crossfit/nested/paired_summary.json)。正式结果文件的 SHA-256 为 `f55a6215ba7919c15031016fc3805291207b4f7b7e1b9ab04444c12f617bf7cc`。
