# MultiPhysics GeoTransolver

基于 `MultiPhysics_GeoTransolver_v2.md` 的独立 PyTorch 原型。工程入口参考 `turbine-surrogate` 的 YAML 配置、训练、预测和检查点组织。模型实现参考该项目 GALE 中的 Physics Slicing、自注意力、几何交叉注意力和门控融合，可单独安装运行。

## 运行真实数据示例

从项目根目录执行。已有包含项目依赖的 Python 环境可以直接运行下面的模块命令。

```bash
python -m pip install -e .
python -m mpgeo prepare --config configs/data_th_smoke.yaml
python -m mpgeo train --config configs/data_th_smoke.yaml
python -m mpgeo predict --config configs/predict.yaml
python -m unittest discover -s tests -v
```

`configs/data_th_smoke.yaml` 用 ORI 两个工况训练、一个验证、一个测试。保留各自网格的节点坐标和原始节点 ID，分别随机采样，并额外保留配对界面点。工况依据表格的精确 Pa 数值读取，按相同出口背压的工况编号划分数据。训练按完整算例逐步更新，只由训练集估计输出归一化统计，选取验证损失最低的检查点。`configs/data_th_ori.yaml` 给出 ORI 七工况、加大采样和 CUDA 训练的起始配置。可修改 `geometries` 为 `[ORI, GE_E3, TLW]`。

结果位于 `runs/data_th_smoke/`，包含切分清单、预处理缓存、最佳检查点、逐轮损失、各域物理量预测、逐变量 MAE/相对 L2、界面温差和映射覆盖率。推理也可在同一配置中通过 `inference.split` 批量处理数据集。使用 `inference.cases` 时可直接输入自己的准备文件，输出的单位和字段顺序从检查点恢复。

## 当前实现

- 流体与传热各自编码坐标、已知 BC 和边界类别，分别 Slicing。每层 GALE 更新物理 token，以静态几何 token 作交叉注意力，再由动态的真实界面点特征构建中介 token，双向更新并 Deslice。配置 `model.coupling: independent` 可关闭中介交换作对照。几何上下文目前来自分域坐标和边界特征池化。若 CFX 两侧 PointList 的长度或顺序不同，加载器只在已命名的两侧 FSI patch 内保留坐标差不超过 1 μm 的顶点匹配，并记录候选匹配率。
- 固体温度通过固定稀疏算子传到独立结构网格。Data_TH 使用带截止距离的 KNN/IDW，保留最近点距离和覆盖掩码。结构分支接收映射温度及有效性，有预组装压力算子时也接收由预测压力生成的节点力。训练梯度可通过这些算子回传。
- 有共同积分点面积及热流标签时，界面头可学习热流密度（流体到固体为正），两侧积分功率逐对取反。该恒等式适用于输入积分点的热交换。界面温差有独立损失，体域能量残差和由温度场重建的通量留待后续验证。
- Data_TH 的 CFX 文件使用 `SpeciesDensity` 原字段名。DPF 等效应力与等效弹性应变基于 SOLID187 单元角点连接，取共享节点算术平均，缺少角点结果的节点通过 NaN 掩码排除。等效场因此是节点实验基线，应力峰值可能受平均影响。当前配方未使用界面面积、热流标签、结构约束、材料文件或求解器压力传递算子。
- Data_TH 的自带例程验证采样尺度的固定几何工况流程。全网格显存、跨孔洞温度插值、非共形界面传递、拓扑约束几何邻域、真实 FEM 载荷、完整应力/位移和能量精度仍需单独对照。对实际工程 FEM，可直接使用推理导出的带节点 ID 的温度与已组装节点力。

## 准备文件约定

用 NumPy NPZ 保存一个稳态工况。使用同一坐标系，建议 SI 制。数组索引从零开始，`*_id` 保存网格自身的节点编号。结构体节点顺序由输入文件决定。

| 数组 | 形状及内容 |
|---|---|
| `conditions` | 全局已知条件向量，与 YAML 的 `condition_scales` 同顺序。Data_TH 顺序为进口总压、进口总温、出口背压、冷却温度、前缘/叶盆/尾缘/轮缘/轮毂流量占比 |
| `{fluid,thermal,structural}_xyz` | 每域各自的 `[N,3]` 节点坐标 |
| `{fluid,thermal,structural}_features` | `[N,C]` 已知局部特征，可使用 `[N,0]`。Data_TH 流体及热域使用六类边界多热编码，依次为 FSI、冷却入口、主流入口、出口、周期面、其他边界 |
| `{fluid,thermal,structural}_y` | 可选 `[N,F]` 标签，按配置字段顺序，缺失用 NaN。流体静压在第 4 列、静温第 5 列，固体温度第 1 列。推理可省略标签 |
| `{fluid,thermal,structural}_measure` | 可选 `[N]` 正体积或集总权重，用于 Slicing 和监督权重 |
| `interface_f`, `interface_t` | 等长 `[J]` 的流体、传热界面点索引，每对对应同一物理位置 |
| `interface_area`, `interface_normal`, `interface_heat_flux` | 可选 `[J]` 正面积、`[J,3]` 共用法向、`[J,1]` 热流标签。热流标签需配面积。热流模型应使用配对的热流监督训练 |
| `temperature_indices`, `temperature_weights` | `[N_m,K]` 热域索引和插值权重，目标行权重和为 1 或为 0（未覆盖），可自行导入形函数插值 |
| `pressure_source`, `pressure_target`, `pressure_coefficients` | 可选 `[E]` 流体索引、`[E]` 结构索引及 `[E,3]` 签名矢量面积系数。乘上对应物理压力后向目标节点累加，单位 N |

自定义数据可在配置的 `data.prepared` 目录放置 `splits.json`（`train`、`val`、`test` 的文件名列表）。按父 CHT 工况分组。配置可设置 `schema.force_scale` 和 `schema.flux_scale`，分别对应典型节点力和热流密度尺度。对压力输入，应按求解器的压力基准、法向和积分约定提供稀疏算子，并独立检查合力和力矩。

## AI-CHT + FEM

`python -m mpgeo fem --config configs/fem.yaml` 支持小规模均匀各向同性线性热弹性参考算例。FEM 输入 NPZ 包含 `xyz[N,3]`、`node_id[N]`（与预测的结构节点逐项一致）、`tetra[E,4]`（线性四面体连接）、`fixed[N,3]`（布尔型零位移自由度约束）以及可选的 `force[N,3]`（预测未提供节点力时必填）。该入口要求完整体域温度覆盖。输出位移、约束反力以及单元常应力和工程应变，分量顺序为 xx、yy、zz、xy、yz、zx。Data_TH 原结构网格是二次单元，此参考 FEM 的验证使用线性四面体热膨胀解析算例。

## Slurm 集群冒烟测试

在本机开发、提交并推送。集群端从项目根目录拉取代码，创建日志目录后直接提交。

```bash
cd "$HOME/Projects/multiphysics-geotransolver"
git pull --ff-only
mkdir -p logs
sbatch scripts/cluster_smoke.sbatch
```

脚本按 `turbine-surrogate/scripts/slurm_gpu_probe.sh` 的方式申请单节点单卡，默认加载 `conda-py31010/3.10.10`，设备为 `cuda:0`。计算节点上若存在 `$HOME/venvs/turbine-metax`，脚本默认复用该环境。可用 `MP_VENV=/path/to/venv sbatch scripts/cluster_smoke.sbatch`。也可用 `MP_MODULE`、`MP_PYTHON` 或 `MP_DEVICE` 覆盖相应默认值。`MP_PYTHON` 优先选择指定解释器。未选择虚拟环境时，脚本依次尝试模块提供的 `python` 和 `python3`，并记录实际解释器路径。

数据默认从 `$HOME/Dataset/Data_TH` 读取，可用 `MP_DATA_ROOT` 覆盖。每个作业在 `runs/cluster_smoke/<job_id>/` 生成独立配置，执行预处理、一轮训练和留出工况推理。日志位于 `logs/mpgeo_smoke_<job_id>.out` 和 `logs/mpgeo_smoke_<job_id>.err`。验收时查看训练和验证损失是否有限，以及是否生成 `training/best.pt` 和 `prediction/ORI_case007.metrics.json`。

## ORI 上的 GeoTransolver 对照实验

从项目根目录提交。脚本默认读取同级 `$HOME/Projects/turbine-surrogate` 中的 portable PyTorch GeoTransolver。如果原项目位于其他目录，提交时设置 `MP_TURBINE_ROOT`。计算节点 Python 环境需要包含该 portable 后端依赖，如 `einops`。

```bash
cd "$HOME/Projects/multiphysics-geotransolver"
git pull --ff-only
mkdir -p logs
sbatch scripts/cluster_ori_baseline.sbatch
```

单卡作业顺序训练三组模型，每组 25 轮。一次预处理为三组共享同一份节点采样，固定 seed=42、训练工况 case001–005、验证 case006、测试 case007，使用相同输入字段、结构分支、损失权重、优化器和验证选模规则。每域最多先均匀采样 8192 个节点，再在流体和传热域加入最多 1024 个匹配界面点。两种原型使用相同骨干宽度和层数；三组的参数量会单独记录。

| 模式 | 流体和固体传热骨干 |
|---|---|
| `legacy_geo` | 两域各使用一个来自 turbine-surrogate 的 portable GeoTransolver，域间无界面 token |
| `independent` | 分域 GALE 原型，关闭界面 token |
| `interface` | 同一分域 GALE 原型，开启界面 token |

三组均保留同样的界面温差损失和后接结构分支。比较 `legacy_geo` 与 `independent` 可以考察骨干差异；比较 `independent` 与 `interface` 可以考察界面交换的增量效果。结果为单 seed 的留出工况对照。

输出在 `runs/ori_baseline/<job_id>/`，其中 `field_comparison.csv` 包含逐字段 MAE、RMSE、相对 L2、界面温差和采样固体温度峰值误差，`training_comparison.csv` 包含最佳验证轮次、参数量、优化步数、训练耗时和 CUDA 峰值已分配显存。原版骨干路径和两个仓库的提交记录在 `provenance.json`。日志为 `logs/mpgeo_ori_<job_id>.{out,err}`。

历史 Rotor37 沐曦 GeoTransolver 400 轮实验的压力 RMSE 为 1666.6 Pa（见 turbine-surrogate 的 `reports/metax_long_20261112_analysis/REPORT.md`）。该历史实验使用不同数据、样本量和训练预算。ORI 上的排名使用本节三个模型的同口径结果。
