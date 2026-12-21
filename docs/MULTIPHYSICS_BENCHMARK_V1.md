# ORI 多物理场统一对照实验 V1

批准项为 1A、2A、3C、4D、5B、6B、7B、8C、9A、10C、11C、12C。

## 实验矩阵

G 表示 GeoTransolver，I 表示 ISLA。后缀在两种骨干间统一，历史 2800 对应此处的 I3。

|后缀|温度到结构|流热界面交换|界面损失权重|用途|
|---|---|---|---|---|
|0|无|关|0|三域独立|
|1|预测，局部及全局|关|0|顺序耦合 A0|
|3|预测，局部及全局|开|0.05|双向耦合 A3|
|loss|同 1|关|0.05|A1|
|exchange|同 1|开|0|A2|
|local|仅局部预测温度|关|0|体场编码消融|
|oracle|真实温度，局部及全局|关|0|上游误差诊断，排除出排名|
|fluid / thermal / structural|无|关|0|分别优化、独立选权重的单域基线|

六个主模型另与逐节点均值、背压线性插值、逐变量 POD 比较。POD 在训练快照上拟合，case006 选秩。单域模型单独报告参数量。主模型及消融按实际可训练参数搜索宽度，目标 500000，允许 ±5%。固定深度 2、四头和相同切片配置。每个训练重复只使用 seed 42。

## 数据与评分

ORI case001–005 训练、006 选权重、007 测试。每域采样 32768 点并合并 4096 个配对界面点，每 patch 采样 256 面并补齐配对面。统一预处理一次，保存节点 ID、坐标、标签、面中心、法向、面积、边界类别、温度映射和校验值。两骨干共享面表、界面门控交换、稀疏温度映射及体场切片。Geo 用面表生成几何上下文，ISLA 直接编码面。界面位置通过配对顶点对应到 Geo 节点及 ISLA 相邻面。

训练集逐通道标准化，有限标签参与均方误差，逐域平均后相加。所有多域检查点按相同的验证监督损失选择。仅训练时按矩阵加入壁温差除以 100 K 后的均方。AdamW、初始学习率 0.001、权重衰减 0.0001、5% 预热、余弦衰减、梯度裁剪 1、FP32。每轮五步。25 轮初筛，六个核心模型从头训练 400 轮。仅按验证集在各骨干三个主模型内选优，再开展全网格容量验证和训练。历史 case007 已用于探索，解释泛化时需考虑这一点。

评估逐场 MAE、RMSE、相对 L2、速度向量、峰值及 P95、界面温差、映射覆盖、工况差场、训练时间、推理时间和显存。相同训练步数和相同 GPU 时间均记录验证曲线。单种子结果只代表一次训练。全网格阶段使用全部节点、有效配对和边界面，先检查单卡容量。独占节点内每卡一个独立实验。

## 集群操作

默认每节点 8 卡，训练节点独占。仓库和运行目录须在共享文件系统。各节点使用相同的 Python、PyTorch、matplotlib 和项目版本。沿用 MP_DATA_ROOT、MP_VENV、MP_PYTHON、MP_MODULE。可通过 MP_CPU_PARTITION 指定预处理和报告的 CPU 分区。

|阶段|并发作业|单作业节点|峰值 GPU|
|---|---:|---:|---:|
|预处理和报告|1|1 CPU|0|
|标准容量探针 G3、I3|2|1|16|
|25 轮初筛|1|2|16|
|400 轮主实验|6|1|48|
|全网格 G3、I3 容量探针|2|2|32|
|全网格各骨干优胜者|2|2|32|

初筛在节点间通过共享目录原子领取 20 个独立任务，先排 ISLA。每卡一个 worker，空闲后领取下一个任务。队列按作业号和重启次数隔离。探针、主实验与全网格采用 Slurm 数组，每个数组元素训练一个模型。每节点一个 torchrun 启动器，每卡一个进程。按流体节点分片，Geo 跨卡归约切片统计量，ISLA 复制边界并分片查询。传热、结构和界面复制，梯度全局求和前按进程数归一，输出按流体原生顺序重组。扩展到多个节点仍需单卡容纳复制部分。并发上限取决于分区及配额。

在仓库根目录分阶段提交，使用全新运行目录。

```bash
run=runs/benchmark_ori/standard_01
bash scripts/submit_benchmark.sh "$run" screen
# 初筛确认后
bash scripts/submit_benchmark.sh "$run" core
# 可与 core 并行
full=runs/benchmark_ori/full_01
bash scripts/submit_benchmark.sh "$full" full-probe
# core 和全网格容量验证均通过后
bash scripts/submit_benchmark.sh "$full" full "$run"
```

screen 依次提交预处理、探针、初筛、汇总。其他阶段也按 afterok 依赖生成报告。核心数组下标 0–5 对应 G0、I0、G1、I1、G3、I3。全网格数组下标 0、1 对应 G、I 的验证集优胜者。可用 MP_SCREEN_NODES、MP_CORE_NODES、MP_CORE_PARALLEL、MP_FULL_NODES 和 MP_PROBE_NODES 调整资源。双节点单模型主实验可用 MP_CORE_NODES=2 MP_CORE_PARALLEL=3 保持峰值 48 卡，先用 MP_PROBE_NODES=2 测试。MP_PAIRS 控制每块查询对数，默认 1048576。单次查询仍需读取全部保留面。按实测调整 MP_SCREEN_TIME、MP_CORE_TIME、MP_FULL_TIME。

同一阶段中断后以相同参数重新提交，恢复最近完整轮次，跳过已有 summary.json 的组。一次只运行一个同名阶段。各组输出 history.json、best.pt、last.pt、summary.json 与预测。阶段目录输出 REPORT.md、fields.csv、response.csv、interface.csv、efficiency.csv、pod_ranks.csv 和收敛及投影图。可用 python -m mpgeo.benchmark report "$run" --stage core 重建报告。场表使用七工况相同节点 ID、坐标差不超过 1 μm、标签有效的交集。界面另列有效配对数。差场使用 001−005、006−002、007−背压最近训练工况。单域参考每域单独分配约 50 万参数，G0/I0 三域合计约 50 万。
