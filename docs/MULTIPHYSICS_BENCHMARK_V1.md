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

## 第二阶段并行实验 Geo400 与 Tree25

所有 GPU 实验在 Slurm 集群运行。复用第一阶段 Standard 的 manifest.json 和 prepared 目录。两个训练作业分别独占一个八卡节点，每个模型用一张卡。Geo400 同时运行四个模型，Tree25 同时运行六个模型。两组无相互依赖，各自以 afterok 触发 CPU 报告。作业排队由集群调度决定。

```bash
cd ~/Projects/multiphysics-geotransolver
git pull --ff-only
bash scripts/submit_geo_tree.sh runs/benchmark_ori/standard_01
```

- geo400 训练 G0、G1、G3、Glocal 各 400 轮。从 seed 42 初始化，按 400 轮重新计算预热和余弦调度。
- tree25 使用相同 I3 架构，各训练 25 轮。T0 为完整读取。T1 每次前向建树，θ=1。T2、T3、T4、T5 按工况和域缓存树，θ 依次为 0.25、0.5、1、2。T1 与 T4 比较缓存开销。以 T0 为精度与耗时参照。验证集选择配置，case007 仅作报告。
- 第一阶段数据保留六类边界标签。按类别构建 KDTree，每叶最多 32 面，同类不同 patch 可能进入同一叶。近场展开，远场按面积聚合面中心、法向、Key 和 Value。缓存只存静态几何和查询索引，Key 和 Value 每次重新聚合。每个查询的最近面取自原始面表。查询按读取长度排序后分块，再恢复节点顺序。
- 各阶段的 worker-*.log、history.json、summary.json 和报告均在同名子目录。tree25/efficiency.csv 额外记录 case006 在各自最佳权重下的单次前反向时间、实际平均及最大读取数量（不含填充）、相对完整读取的归一化输出和梯度误差。训练总时间包含首次构建树的成本。标准分块预算为 1048576，可通过 MP_PAIRS 调整。MP_STAGE_TIME 默认 24 小时。

## Geo400 原生流体域推理

在集群使用原 Standard 目录及同一版本 Data_TH。需要 manifest.json、prepared 下的 ORI_case006/007.npz 及 geo400 四组的 best.pt、settings.json、summary.json 和两个工况的预测 NPZ。

```bash
mkdir -p logs
sbatch --job-name=geo-native scripts/benchmark.sbatch native runs/benchmark_ori/standard_01
```

一个独占八卡节点按原始节点顺序分片，跨卡归约每层 GALE 切片。复用训练时的归一化统计、采样边界面、传热节点和配对界面。仅流体体域扩展至 4,911,626 个节点。核对原始节点坐标、边界特征和标签，按原始 ID 重映射界面。评估 case006 验证和 case007 测试。输出在 geo400_native/<job_id>/。预留约 3 GiB 磁盘空间。

fields.csv 的 sample_original 来自原采样预测，native_on_sample 为全网格前向在相同 ID 上的误差，native_remaining 为该工况采样集外节点误差，native_all 为完整网格误差。速度向量按三分量联合计算相对 L2，MAE 和 RMSE 使用向量误差的模。timing.csv 记录单次前向及汇总时间和各卡峰值中的最大值。每个模型、工况的 NPZ 含原生节点 ID、物理量名称和预测。complete.json 在评分完成后生成。

## ISLA 双节点数值一致性

在集群仓库根目录运行 `bash scripts/submit_isla_parity.sh runs/benchmark_ori/standard_01`。
θ=1 和 θ=2 独立提交。每个双节点 16 卡作业依赖同 θ 的单卡参考作业。均使用独占节点、I3、原 Standard 数据、seed 42 和前三个训练工况各一次 AdamW 更新。测试三域预测、含界面项的损失、裁剪前梯度、更新后参数和参数增量。温度映射前使用可微全局归约重组传热预测，结构温度切片在全局归约。边界编码和界面隐状态在各 rank 复制。结果位于提交脚本打印的目录，回传两个 JSON 即可。超过任一阈值会写出诊断并使对应作业失败。

### ISLA 第二阶段性能测试

在集群仓库根目录运行 `bash scripts/submit_isla_perf.sh runs/benchmark_ori/standard_01`。
复用 Standard 数据及 Tree25 的单卡计时。数组运行 I0、I1、I3、Ilocal 与 θ=1、2 的组合，各 5 轮、25 次更新。每组独占两节点 16 卡，默认八组并发。可用 MP_ISLA_PERF_PARALLEL 调整数组并发数。数组成功后自动生成 CPU 汇总，回传提交脚本打印目录中的 performance.csv、各组 history.json 和 summary.json。

首轮与第 2–5 轮分开计时。各计时分项取对应 rank 的最大值，分项可能来自不同 rank。显式梯度归约单独计时，损失、界面、温度映射及体场切片中的通信计入各自前反向。轮次计时包含训练和验证，排除检查点写盘。性能模式会同步设备以分段计时，外推 400 轮仅作资源估算。只有 I3 的两组有匹配的 Tree25 单卡速度参考，单卡历史计时和本轮分段计时存在口径差异。

### ISLA400 正式对照

执行 `bash scripts/submit_isla400.sh runs/benchmark_ori/standard_01`。八组各独占两节点 16 卡，默认最多八组并发，训练作业时限默认两小时。可用 MP_ISLA400_PARALLEL 和 MP_ISLA400_TIME 调整。沿用 Standard 切分，从 seed 42 初始化，各训练 400 轮、2000 次更新。关闭性能实验的分段同步计时。验证监督损失选出最佳检查点，保留 25、100、200、400 轮权重和续训权重。各组完成后由 CPU 作业汇总原采样网格结果。在同一个结果目录续训时，将提交脚本打印的目录作为第二个参数，先确认上一批作业已经退出。

ISLA400 的 CPU 汇总成功后会在运行目录旁生成同名 .tar.gz。归档包含 Markdown、CSV、图和八组 history.json、summary.json。日志会打印 Return archive 路径。

### 流体共有场容量对照

在集群运行 `bash scripts/submit_mean_field.sh runs/benchmark_ori/standard_01`。
GPU 作业独占一个八卡节点，六组各用一张卡并发。CPU 作业预处理并在训练完成后自动打包。
目标是 case001–005 在相同原生节点 ID 上的逐点均值。沿用 case001 的 Standard 流体节点、边界面和固定条件向量，另均匀抽取 32768 个未用于本实验优化的节点。六组使用相同监督场、训练集归一化、损失和 400 次 AdamW 更新。单步使用整张训练均值场。

GA、IA 是各骨干的两层基础宽度。GB、IB 将宽度加倍。GC、IC 改为四层并按可训练参数量匹配 B。ISLA 使用 θ=1 的缓存树。Geo 额外节点评分复用上下文节点产生的每层切片，不将额外节点放入切片聚合。评估最后一次更新后的权重。每组报告 context 和 heldout 逐场误差、训练曲线、参数量和耗时。回传作业打印的 Return archive 路径。归档排除训练数据和权重。

### 共有场实验 2 与 3

运行 `bash scripts/submit_mean_scale.sh runs/benchmark_ori/standard_01`。
CPU 准备同一份 ORI case001–005 节点均值。两条 GPU 作业链分别跑 MPGeo-Lite 与 ISLA，各先做最大监督量与最大切片数的一次更新探针，再在独占八卡节点上并发运行五组，每组一张 GPU、2000 次完整监督集 AdamW 更新。实验 2 固定 128 slices，扫描 36831、131072、524288 点。实验 3 固定 131072 点，扫描 64、128、256 slices。共享 131072 点和 128 slices 的配置。宽度均为 128，深度均为四层，Geo 八头，ISLA θ=1 缓存树。报告统一留出 32768 点。

Geo 每次更新用原始 Standard 采样节点重算切片，再用相同切片解码监督与留出节点。额外查询点不参与切片聚合。ISLA 保持 Standard 流体边界面。两者对查询分块并重计算激活，按所有监督元素的单一均方损失更新。几何指标当前使用 FSI 顶点及其他节点分类，气膜孔和内腔需要额外的区域标注。默认时限为 24 小时，可用 MP_MEAN_SCALE_TIME 调整。两链成功后自动输出 fields.csv、capacity.csv、训练历史及同名回传归档。探针和训练日志分别保留在输出目录。

### G0 全量均值场单节点探针

执行 `bash scripts/submit_g0_full_probe.sh runs/benchmark_ori/standard_01`。
CPU 作业由五个训练工况生成三域逐节点均值并核对节点 ID、坐标和边界特征。
GPU 作业独占一个八卡节点，三域均分片，使用 G0 的 Standard 边界面与归一化。三个独立分支依次前反向，之后做一次全局梯度归约及 AdamW 更新。各层使用全局切片和激活重计算。
默认两次预热、五次计时，报告每步最慢 rank 的耗时、各卡峰值 allocated 显存、每个输出变量的有限标签数和按 2000 步外推的 GPU·h。回传脚本打印的 probe.json，若失败也回传作业日志。

全量 G0 训练可复用探针目录。执行 `sbatch --job-name=g0-full-4000 --time=01:30:00 scripts/benchmark.sbatch g0-full-train "$root" "$probe" --steps 4000`。余弦学习率以 6000 步为周期，从同目录的 train/last.pt 恢复时只增加目标步数。训练每 100 步保存优化状态，在 400、1000、2000、4000 和 6000 步按实际到达的里程碑保存权重及原生网格均值场评分。回传 train/training.json。评估使用全量监督均值场。

### G0 第 4000 步空间诊断

执行 `bash scripts/submit_g0_diagnostics.sh "$root" "$probe"`，其中 probe 为含 prepared.json 和 train/step-4000.pt 的目录。GPU 作业复用三域原生节点分片和全局切片。CPU 作业在全量有限标签上评分，输出按真实应力、应变分位数分组的误差和平方误差占比，以及真实与预测最高 1% 节点重叠率、峰值位置距离及 Pearson 相关系数。图为原生坐标的中心薄层点投影，真值与预测共用色标，速度误差图显示误差向量的模，其他图为带符号误差。查看提交脚本和汇总日志中的 Return archive 路径。归档包含 CSV、JSON 与 PNG，分片预测数组保留在集群目录。

全量 G0 的独立 12000 步实验使用 `bash scripts/submit_g0_full_12000.sh "$root" "$probe"`。每次提交创建新的 train-12000 目录，从 seed 42 初始化，初始学习率 0.001，按 12000 步做余弦衰减。新增 8000、10000 和 12000 步评分。默认时限三小时，可用 MP_G0_TIME 调整。若要恢复中断作业，给原 Slurm 入口传入相同的 --steps 12000 --schedule-steps 12000 --run-name 及原目录名称。

### B 完整 GeoTransolver 结构单域探针

提交 `bash scripts/submit_geo_structural_probe.sh "$root" "$probe" ../turbine-surrogate`。复用已准备的结构网格和均值标签。使用完整 Portable Base（宽 128、四层、八头、64 slices），按坐标半径 0.05 和 0.25 搜索至多 8 和 32 个邻居。独占单节点八卡，沿用原版域并行的全网格坐标参考和局部节点分片。首次前向建立空间邻域索引，之后复用缓存。探针执行两次预热与五次稳态更新并记录峰值显存及按 4000 步外推的 GPU·h。用具备 PyTorch 的 Python 3.10 或以上环境，回传 probe.json。正式训练待容量与吞吐验证。

### 完整 GeoTransolver 流体与传热单域对照

用 `bash scripts/submit_geo_full_domains.sh probe "$root" "$probe" ../turbine-surrogate` 提交两个独立八卡节点探针。复用同一原生三域均值场目录。两个域各做 7 次更新，首两步预热，稳态计时用后五步。CPU 归档作业在两探针成功后打包两个 probe.json。使用与结构 B 一致的 Base 宽 128、四层、八头、64 slices 和两尺度邻域，按域分别建立缓存。

确认容量、吞吐和集群作业时限以后，运行 `MP_GEO_DOMAIN_TIME=HH:MM:SS bash scripts/submit_geo_full_domains.sh train "$root" "$probe" ../turbine-surrogate "$probe_output"`。每域独占八卡，训练 4000 步，复用对应探针的邻域缓存，沿用结构 B 的 100 步预热及 6000 步余弦日程。每 100 步写续训状态，里程碑计算全量均值场逐变量指标。流体另外报告速度向量误差。归档包含两域的 training.json。已有结构 B 保留作为第三个独立分支。耦合对照需要逐工况训练入口。

### 完整 GeoTransolver 逐工况 ORI 全网格

在集群运行 `bash scripts/submit_geo_cases.sh "$root" "$probe" ../turbine-surrogate`。CPU 作业沿已有三域全网格核验七工况坐标、边界类别及结构节点顺序，再准备原始逐工况标签。每个域从 seed 42 初始化完整 Base。case001–005 每轮各做一次更新，400 轮共 2000 次更新。case006 的归一化监督损失选权重，最终评分同时报告 case006 与 case007 的全场、相对于 case002 的差场，以及训练均值与背压插值。各域独立训练，无场间信息交换。

默认流体和传热各独占 2 节点 16 卡，结构独占 1 节点 8 卡。使用域分片保留每步一个完整工况。可用 MP_GEO_FLUID_NODES、MP_GEO_THERMAL_NODES、MP_GEO_STRUCT_NODES 修改节点数。MP_GEO_CASES_TIME 控制每组 Slurm 时限，默认三小时。设 MP_GEO_FULL_PROBE_DIR 为完整流体及传热探针目录可复用其邻域缓存。作业每轮存档，第四个参数可指定已有运行目录恢复，需保持域、节点数和轮数一致。自动返回包含 cases.json 和三域 training.json 的压缩包。

### ORI 出口背压响应对照

运行 `bash scripts/submit_geo_pressure_response.sh "$data" "$root" "$probe" ../turbine-surrogate`。data 为含 cases.json 的 geo_cases 逐工况目录。沿用其原生标签和几何邻域缓存。六组分域独立训练，默认每个方法各用 16 卡流体、16 卡传热、8 卡结构。MP_GEO_FLUID_NODES、MP_GEO_THERMAL_NODES 和 MP_GEO_STRUCT_NODES 可调。每个实验验证七工况只有出口背压变化，输入使用相对于训练背压区间归一化的一维背压。
均值残差使用训练均值作为固定参考，400 轮共 2000 次更新。锚定残差使用 case002 真值参考并令残差等于归一化背压差乘网络输出，400 轮共 1600 次非零更新。残差标准差只从各自训练工况计算。case006 选权重，case007 做测试。报告逐场和相对于 case002 的差场指标及背压插值基线。自动压缩两种方法的报告，若已有逐工况直接预测报告也一并打包。时限及轮数可用 MP_GEO_CASES_TIME 和 MP_GEO_CASES_EPOCHS 配置。

### ORI POD 系数残差

执行 `bash scripts/submit_pod_residual.sh "$data"`。data 为包含 cases.json 及七工况全域逐场标签的 geo_cases 目录。CPU 作业在五个训练工况的公共有限节点上分块累积快照内积，逐变量计算 POD，无需写出完整模态场。
使用背压区间内的三个内部工况构造留一残差。每折先对其余训练工况重新拟合 POD，再用背压插值预测本折留出工况，将差场投影到最终训练 POD 基底。两端压力工况参与最后的 POD 基底和插值，但不生成外推训练残差。小型单输入 MLP 预测系数修正。case006 相对 case002 的差场平方误差用于选择逐场秩和修正强度，强度候选为 0、0.25、0.5、1。零强度允许回退到 POD。case007 只做评估。
归档包含逐场和速度向量的绝对场与差场指标及所选配置。使用真值的 oracle_projection 只衡量所选混合模型秩能表达多少，不能用于推理。CPU 作业的 Return archive 日志给出回传路径。
