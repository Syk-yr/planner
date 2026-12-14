# Frontier 单视觉评分器与按驾驶记录重建数据

2026-12-14　·　当前入口为 `DinoDriftAgent`、`prepare_frontier_data` 和 `train_frontier`。

**本轮完成代码和本机小规模验证。尚未运行全量重建、训练或新模型 navtest。** 旧版 94.00585 分只属于 [v13 历史报告](FRONTIER_NAVTEST_REPORT.md)。新评分头需要重新训练，不能直接使用 v13 集成权重。

## 1. 计算图与删减依据

一次前向先由 CRZR 编码四张相机图像，得到 64 个**场景 token**。CRZR 的先验评分和解码器生成 20 条候选。新头对每条候选的 8 个 `(x,y,yaw)` 采样点做线性投影，将自车状态加入查询向量，通过两层独立的场景交叉注意力预测五项分数。部署只输出这 20 条候选中的一条。

| 旧设计 | 当前处理 | 依据 |
|---|---|---|
| W10、W11B、C11、CRZR 投票 | 单个 `FrontierScorer`，没有专家权重、分支开关和权重迁移逻辑 | 新头只拟合闭环后果，旧模型的分支贡献不能由零权重外推 |
| 第二个 ViT、64 条辅助轨迹、Shepard、RBF、v6 投影和 FP16 往返 | 全部从第二阶段移除，复用 CRZR 场景特征 | 重训后无需在新系统中近似旧回放的舍入 |
| 1194 维拼接与组内统计 | 使用轨迹、自车和场景，不读其他候选、CRZR 的集合潜变量或基础分数 | 输入层、交叉注意力、归一化和输出层都逐候选计算 |
| 六路残差、额外标量头、失败加权、教师 BCE、重复样本、遗憾项 | 一个五输出线性头与条件 BCE，按场景均匀采样，每轮一次 | 所有输出都直接进入决策，目标的统计含义见下节 |
| dev54 和测试回放选权 | 先按驾驶记录分折，val 只选训练轮次，冻结后才读 calibration 得分 | 新系统没有集成权重或按 token 改排序的逻辑 |

**边界。** CRZR 生成器的 Pass-1 仍依赖原有六路预测和共享的视觉模型。更改它会改变候选，无法单独归因于重排。原始 W4S 权重和教师目标仍用于 CRZR 训练，本轮按要求暂不处理其训练数据覆盖。第二阶段和部署都无需额外 W4S 网络。旧的 `run_dino_drift_training.sh frontier` 是独立的教师蒸馏实验，与这里的闭环训练入口分开。

**池不变性。** 固定图像特征、自车状态和某一条轨迹时，删除、添加、复制或重排其他轨迹不改变该条轨迹的数学评分。测试检查了有限精度下的容差。候选集合变动当然可能改变赢家，完全并列时沿用 `argmax` 的首项规则。此结论不涉及 CRZR 重新生成候选时的行为。

## 2. 目标与数值口径

记观测及当前候选为 `x`，`N,D` 分别为 NC、DAC，令 `G=ND`，`Z` 依次为 TTC、EP、舒适性。每场景对 20 条候选取平均。单条候选的损失为

```text
BCE(n, N) + N · BCE(d, D) + G · [BCE(t, TTC) + BCE(e, EP) + BCE(c, C)]
```

代码直接对 logits 使用 `binary_cross_entropy_with_logits`。对非负样本权重 w，总体风险的最优预测为 `E[wY|x] / E[w|x]`。因此在分母为正且函数类可实现时，

```text
n = E[N|x]      d = E[ND|x] / E[N|x]
qZ = E[ND·Z|x] / E[ND|x]
n·d·(5t + 5e + 2c)/12 = E[PDMS | x]
```

NC 为 0.5 时保留其数值。若门控期望为零，后续量在该条件下不可辨识，总收益为零。分母只出现在证明里，训练无须计算比值。该等式不保证有限样本、有限容量或分布偏移下的估计无偏。用验证集实测 Top-1 PDMS 选择轮次，不将 BCE 等同于列表遗憾。官方六列真值保留在数据文件中，训练只读取列 `[0,1,3,4,5]`，输出顺序为 NC、DAC、TTC、EP、C。

原 v13 的非对称权重、锚定和辅助损失改变了上述最优解。原始训练池的 `teacher_trajectories` 声明为 FP32，旧打包脚本将 W4S 视觉特征转为 FP16。回放入口对两种张量做量化的事实不足以证明所有历史训练锚点都来自 v6。新训练完全移除了这一依赖。

## 3. 数据协议

按日志名剥离最后两个数值区间，保留日期、时间和车辆编号作为记录 ID。沿用官方 navtrain 范围内的原始训练与验证边界。按记录场景数从多到少分配给当前最小的组，同数时使用字典序。分组只依赖键和计数。下表是本机完整扫描结果。三折 `plan.json` 的 SHA-256 为 `dc2899cac2642685c41f77298ed962b99636b03db892feaa7d20b490c58a7c24`。

| 数据组 | 场景 | 日志 | 原始记录 | 生成候选所用的 CRZR |
|---|---:|---:|---:|---|
| fold_0 | 28,410 | 313 | 34 | 仅训练 fold_1 与 fold_2 |
| fold_1 | 28,407 | 337 | 34 | 仅训练 fold_0 与 fold_2 |
| fold_2 | 28,292 | 328 | 33 | 仅训练 fold_0 与 fold_1 |
| val | 9,084 | 104 | 30 | 三折合计 85,109 场景的 full |
| calibration | 9,095 | 110 | 31 | 同一 full |
| 合计 | 103,288 | 1,192 | 162 | 五组记录与 token 两两无交集 |

- 每套生成器从相同 W4S 初始化独立训练，关闭验证和旧 CRZR 热启动，按预先固定的最后一轮取 EMA。核验实际 Hydra 日志清单、训练轮次、模型和配置哈希。仅在一个已看过全训练集的模型上重分索引不能产生真正折外预测。
- 逐场景 FP32 提取与在线部署共用 `fixed_candidates`，一次保存场景特征、自车状态、候选、闭环真值和仅供审计的 CRZR 选择编号。特征提取固定 batch=1。一阶段优化器沿用原有训练精度，二阶段训练、缓存的输入和部署前向使用 FP32。不同硬件、内核和批量不承诺逐比特一致。
- 每个场景用同一组 20 条候选做闭环仿真，EP 按候选与参考轨迹逐对归一化。像素缓存和场景 metric cache 可跨生成器复用。生成器变动后须重算受影响的候选及其真值。每行文件路径与生成器 SHA、像素及 metric 文件大小和时间戳绑定，完成一行再原子发布。全量新增行数据约 7.2 GB，不含 CRZR 权重、基础缓存及文件系统开销。
- 清单校验要求 navtrain 完整覆盖。若缓存缺样本，应回到原始场景补齐。不同实验使用不同输出目录。构建中断可以重复执行 build。已完成并有 `producer.json` 的训练任务可以复用，未完成的 CRZR 训练目录不会被静默覆盖。
- val 取实测 Top-1 PDMS 最大的轮次，并列取较早轮次。选定并严格重载后写 `frozen.json`，再在 calibration 上生成 `calibration.json`。本版没有可拟合的校准参数，故保留该组做冻结审计。不允许反复按审计结果回选。配对差为场景加权均分差，按整条记录成对有放回抽样 10,000 次，区间用 2.5% 和 97.5% 分位数，另报新增零分、挽回零分、分项和 oracle 差距。
- 三折模型比 full 少见约三分之一的训练数据，冻结生成器的特征也可能跨折漂移。必须看 full 产生的 val 和 calibration 结果。已有历史 navtest 反馈无法通过本轮重划消除，独立泛化结论需另用未触碰的记录。

## 4. 训练机重建命令

下列命令使用项目记录的训练机目录。先把当前源码同步到相应仓库。以下长任务本轮均未启动。已有完整的 `dino_w4s_cache_v1` 时可以直接使用。

```bash
cd /home/syk/planner
source /home/syk/miniconda3/etc/profile.d/conda.sh
conda activate plan
export NAVSIM_DEVKIT_ROOT="$PWD" PYTHONPATH="$PWD"
export NAVSIM_EXP_ROOT="$PWD/data"
export OPENSCENE_DATA_ROOT="$NAVSIM_EXP_ROOT/navsim"
export NUPLAN_MAPS_ROOT="$NAVSIM_EXP_ROOT/maps"
export W4S_CKPT="$NAVSIM_EXP_ROOT/ckpt/w4s_navsim_ep23.ckpt"
export FUTURE_PT="$NAVSIM_EXP_ROOT/ckpt/realized_future_emb_navtrain_f7_camf0.pt"
export DINO_CACHE="$NAVSIM_EXP_ROOT/dino_w4s_cache_v1"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NVIDIA_TF32_OVERRIDE=0
DATA="$NAVSIM_EXP_ROOT/frontier_recording_k3"
RUN="$NAVSIM_EXP_ROOT/frontier_pointwise_seed42"
```

仅在需要从头构建像素、原生教师标签和未来监督时执行下一段。默认读 `navsim_logs/trainval` 和 `sensor_blobs/trainval`，要求已提供 W4S 和未来嵌入文件。切换新缓存目录前检查磁盘空间。

```bash
export DINO_CACHE="$NAVSIM_EXP_ROOT/dino_w4s_cache_recording"
bash scripts/data/run_dino_drift_caching.sh main
```

先检查所有记录边界和训练配置，再执行重建。dry-run 会输出各折训练日志数，预期为 665、641、650 和 978。

```bash
python -m scripts.data.prepare_frontier_data --step dry-run --output "$DATA" --folds 3
python -m scripts.data.prepare_frontier_data --step all --output "$DATA" \
  --folds 3 --epochs 20 --batch-size 4 --workers 4 \
  --metrics "$NAVSIM_EXP_ROOT/pdm_selector_metrics"
python -m scripts.training.train_frontier --data "$DATA" --output "$RUN" \
  --epochs 10 --batch-size 128 --lr 2e-4 --weight-decay 1e-4 --seed 42 --workers 2
```

如需按任务调度，可将上面的 `--step all` 拆开。两种执行方法选一种。缺失的场景 metric cache 会在 build 阶段从日志与地图补建。

```bash
for producer in fold_0 fold_1 fold_2 full; do
  python -m scripts.data.prepare_frontier_data --step fit --output "$DATA" \
    --folds 3 --epochs 20 --batch-size 4 --workers 4 --producer "$producer" || exit 1
done
python -m scripts.data.prepare_frontier_data --step build --output "$DATA" \
  --folds 3 --epochs 20 --workers 4 --metrics "$NAVSIM_EXP_ROOT/pdm_selector_metrics"
```

数据产物为 `plan.json`、`producers/*/producer.json`、`cache/` 和 `manifest.json`。训练产物为 `protocol.json`、`frontier.ckpt`、`frozen.json` 和 `calibration.json`。训练时需要数据目录下的 full 权重。部署只需要单个 `frontier.ckpt`。

## 5. 本机验证与正式评测

以下为本机无需全量重训的验证。smoke 只取 val 的四个场景和既有 CRZR 检查数据流，不会产出可训练的全量清单。

```bash
cd /home/syk/workspace/planner-navsim
source /home/syk/miniconda3/etc/profile.d/conda.sh
conda activate plan
export PYTHONPATH="$PWD" NAVSIM_DEVKIT_ROOT="$PWD" NAVSIM_EXP_ROOT="$PWD/exp"
export OPENSCENE_DATA_ROOT=/mnt/F/navsim NUPLAN_MAPS_ROOT=/home/syk/workspace/Planner/dataset/nuplan/maps
export DINO_CACHE=/mnt/F/dino_w4s_cache_v1 W4S_CKPT="$PWD/exp/ckpt/w4s_navsim_ep23.ckpt"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export FRONTIER_TEST_CRZR="$PWD/exp/ckpt/dino_drift_ep19.ckpt"
export FRONTIER_TEST_W4S="$W4S_CKPT" FRONTIER_TEST_CACHE="$DINO_CACHE"
CHECK="$PWD/exp/frontier_cleanup/recording"
python -m scripts.data.prepare_frontier_data --step dry-run --output "$CHECK"
python -m scripts.data.prepare_frontier_data --step smoke --output "$CHECK" \
  --smoke-ckpt "$FRONTIER_TEST_CRZR" --metrics "$PWD/exp/metric_cache_navtrain" --workers 2
export FRONTIER_TEST_SMOKE="$CHECK/smoke.json"
python -m pytest -q tests/test_frontier_recording.py tests/test_dino_drift_frontier_replay.py tests/test_dino_drift_pixel_cache.py
```

本机 Quadro RTX 6000，四路 1148×672，batch=1，关闭梯度。使用相同的 32 个 navtrain 验证场景，预热 5 次，计时前后同步 CUDA，不含图像解码、主机传输和仿真。旧版用本机留存的原始权重，新版仅用真实 CRZR 加随机初始化的评分头做结构测试，不能据此比较选轨质量。

| 指标 | 历史 v13 复现版 | 新版结构 |
|---|---:|---:|
| 模型参数 | 80,329,174 | 32,350,167 |
| 权重文件大小（十进制 MB） | 321.78 | 129.57 |
| 单帧前向中位数 | 491.01 ms | 261.04 ms |
| 单帧前向 P95 | 525.80 ms | 282.61 ms |
| PyTorch 峰值分配 | 642.24 MiB | 458.41 MiB |

- 32 个场景的 20 条候选与旧版坐标逐元素相同。新评分头共 1,657,093 个参数。4 个 smoke 场景在线与缓存的 logits、效用、选轨索引和轨迹最大绝对差均为 0，每帧视觉前向一次。80 条候选逐条调用 `pdm_score` 与批量标签的 PDMS 最大绝对差为 0，六项分数最大绝对差约 2.92×10⁻⁸。
- 本机证据在 `exp/frontier_cleanup/` 下的 `old_bench.json`、`new_bench.json`、`recording/plan.json`、`recording/pointwise.json` 和 `suite.log`。旧版代码留存于 `baseline_65546fc/`，原始权重未改。
- 全仓测试收集时，旧 `navsim.agents.drift` 的四个测试依赖缺失的 `drift_matched_loss`、`drift_targets`。上面三个相关测试文件在本机运行，16 项测试及 2 个子测试均通过。

**仅在训练与冻结审计完成后**，将训练产物放到本机 `exp/frontier_pointwise_seed42/`，沿用本机环境。先核对 SHA，再做一次正式报告。勿用 navtest 修改轮次、权重、排序精度或并列规则。

```bash
RUN="$PWD/exp/frontier_pointwise_seed42"
python -c 'import json, pathlib, sys; p=pathlib.Path(sys.argv[1]); print(json.loads((p/"frozen.json").read_text())["sha256"], p/"frontier.ckpt", sep="  ")' "$RUN" | sha256sum -c - &&
CHECKPOINT="$RUN/frontier.ckpt" bash scripts/evaluation/run_drift.sh
```
