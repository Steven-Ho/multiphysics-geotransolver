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

所有包含训练的 Slurm 作业都使用节点独占模式，在脚本头部声明 `#SBATCH --exclusive`。新增训练脚本时也在 Slurm 指令中声明该选项。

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

从项目根目录直接提交。默认运行两个多物理场原型，并参考 turbine-surrogate 已归档的 ORI 整域结果。

```bash
cd "$HOME/Projects/multiphysics-geotransolver"
git pull --ff-only
mkdir -p logs
sbatch scripts/cluster_ori_baseline.sbatch
```

每组 25 轮，采用历史 ORI 划分：case001–005 训练、case006 验证、case007 测试。当前原型每域先采样最多 8192 个节点，再在流体和传热域加入最多 1024 个匹配界面点。两个原型使用相同配置，仅切换 `independent` 和 `interface`。原项目的历史训练保留自己的原生整域网格和训练预算。

turbine-surrogate 的 `docs/data_th_ori_s1_analysis.md` 记录了原生 4,911,626 个流体节点上的结果。CR15 迁移版和随机初始化版在 case006 的速度向量相对 L2 分别为 24.86% 和 28.15%，两组训练均以 400 轮为预算。该报告未包含 case007 的原版测试结果。其 `docs/data_th_geotransolver_finetuning_plan.md` 记录的全域背压插值 case007 参考值为速度向量 7.6937%、静压 0.5705%、静温 3.0331%（相对 L2）。采样模型的绝对误差与整域历史指标分别报告。

输出在 `runs/ori_baseline/<job_id>/`：

- `flow_reference_comparison.csv` 在采样节点上报告 case006 和 case007 的速度向量相对 L2、静压和静温误差，并给出同一评估节点上的背压插值结果和节点覆盖率。插值使用夹住目标背压的两个训练工况，依据原生节点 ID 对齐。
- `backpressure_response.csv` 按历史报告口径计算 case001−case005、case006−case002 的速度差场相对 L2、幅值比和方向余弦。
- `field_comparison.csv` 给出验证与测试工况的各域误差。 `training_comparison.csv` 包含参数量、训练时间、最佳验证轮次、优化步数和 CUDA 峰值已分配显存。

若也要用当前方案重训 portable GeoTransolver，可提交 `sbatch scripts/cluster_ori_baseline.sbatch --include-legacy`。默认从 `$HOME/Projects/turbine-surrogate` 读取源码，可用 `MP_TURBINE_ROOT` 覆盖。该可选组用于比较骨干差异，历史整域结果仍按其原设置解释。

## 与历史 ORI 的原生流体网格对齐

历史整域实验使用 ORI 每工况原生 4,911,626 个流体节点。先在集群上提交单卡容量探针，再决定正式实验的资源和实现。

```bash
mkdir -p logs
sbatch scripts/cluster_ori_full_probe.sbatch
```

探针逐工况核验完整的原生流体节点 ID（1 至 4,911,626），用 `case001` 做一次全参数更新，用 `case006` 做一次全流体域验证。固体传热和结构仍分别采样 8192 点，传热域额外保留最多 1024 个配对界面点，历史训练只有流体域。结果位于 `runs/ori_full_probe/<job_id>/`，成功后 `interface/training/summary.json` 包含峰值 CUDA 已分配显存。当前模型使用单进程、单设备。若容量不足，后续需实现分块重计算或流体域并行，再运行正式的同网格实验。

## ORI 单节点 8 卡域并行与参数量对照

用 8 个进程在同一个作业中训练**单个模型**，随后切换到下一组配置。流体原生网格沿节点顺序分片，每张卡处理一片。每个流体 Slicing 层在卡间汇总权重分母和加权特征分子，再更新共享 token；界面只交换配对位置的流体隐状态。传热与结构采样域在每张卡上复制。全域损失每工况仍做一次优化器更新，预测按原生流体节点顺序重组。

```bash
cd "$HOME/Projects/multiphysics-geotransolver"
git pull --ff-only
mkdir -p logs
sbatch scripts/cluster_ori_domain_8gpu.sbatch --capacity-probe
```

容量探针通过后提交正式 25 轮对照：

```bash
sbatch scripts/cluster_ori_domain_8gpu.sbatch
```

脚本默认加载集群已有的 PyTorch 环境，为两组保留原有 ORI 切分和全流体网格。`MP_EPOCHS` 可覆盖正式训练轮数。每个作业单独写入 `runs/ori_domain_8gpu/<作业号>/`。训练汇总记录流体域进程数以及各卡中最大的 CUDA 峰值已分配显存。正式作业还会输出原有的流场误差和背压响应表。

| 模型 | 隐藏宽度 | 层数 | 可训练参数 |
|---|---:|---:|---:|
| 历史 ORI GeoTransolver base | 128 | 4 | 800,233 |
| `independent` | 76 | 3 | 824,614 |
| `interface` | 60 | 3 | 801,993 |

新两组通过调整隐藏宽度接近历史参数预算。由于宽度不同，这组比较衡量接近参数预算下两个配置的表现；相同宽度的纯耦合开关消融使用之前的配置。

本地数值验证可运行：

```bash
PYTHONPATH="$PWD" python -m torch.distributed.run --standalone --nproc-per-node=2 tests/domain_parallel_parity.py
```

## ORI 基线训练与评估

在集群提交 V0/V1/V3/V4 和工况级 QoI 对照：

```bash
MP_EPOCHS=2 bash scripts/submit_ori_baselines.sh   # 先验证整条链路
bash scripts/submit_ori_baselines.sh               # 正式运行，各 400 epoch
```

脚本沿用单节点独占的单 GPU ORI 作业，默认每域采样最多 8192 点，
流体和传热额外保留匹配界面点。所有组复用一次预处理，使用 case001–005
训练、case006 选最佳检查点、case007 做最终测试。用 `MP_SAMPLE_NODES`
调整采样预算。加 `--include-legacy` 可增加 portable GeoTransolver 对照。
作业写入 `runs/ori_baseline/<job_id>/`。2 轮作业只检查流程，正式结果
以各组 400 轮检查点为准。

| 组 | 实现 |
|---|---|
| V0 `independent` | 分域骨干，温度单向映射到结构，无流热 token 交换 |
| V1 `shared_mesh` | 拼接三域节点与域标识，共享 GALE 和分域输出头 |
| V3 `direct_slice` | 流热 token 直接双向 Cross-Attention，结构继续走固定映射 |
| V4 `interface` | 界面中介 token，结构继续走固定映射 |
| `qoi_mlp` / `qoi_train_mean` | 工况向量直接预测 QoI，与训练集均值比较 |

场模型使用相同宽度、深度、种子及训练轮数。耦合模块和骨干共享会改变参数量，
用 `training_comparison.csv` 同时报告参数、训练耗时和显存。采样对照与全域作业分开报告。

- `field_comparison.csv` 和 `flow_reference_comparison.csv` 报告逐场误差及背压插值参照。
- `backpressure_response.csv` 报告背压差场误差、幅值比和方向余弦。
- `qoi_comparison.csv` 比较热域最高温度、热域温度 P95、结构等效应力 P95。
  场模型和 QoI MLP 使用同一组有效参考节点。这里的分位数为采样节点分位数。
  QoI MLP 只用训练工况拟合输出归一化，用验证工况选择检查点。
  QoI MLP 每轮做一次全工况批更新，场模型每训练工况做一次更新。

### ORI 全节点基线对照

```bash
MP_EPOCHS=2 bash scripts/submit_ori_full_baselines.sh   # 集群容量与端到端检查
bash scripts/submit_ori_full_baselines.sh               # 正式运行，各 400 epoch
```

四组在同一个独占的单节点 8 卡作业中串行训练评估，统一使用宽度 48、深度 2。
流体使用全部原生节点，传热与结构也保留全部节点。流体按原生顺序分片，传热
与结构在每卡复制。界面耦合仍使用最多 1024 个配对点。共享网格模型在每层
Slicing 汇总各卡的加权特征和权重分母，复制域每卡按进程数的倒数计权，
使全局 token 中每个固体节点的总权重为 1。推理按原生节点顺序重组流体预测。
结果位于 `runs/ori_domain_8gpu/<job_id>/`。

### ORI 单流体原生网格对照

在集群的 `turbine-surrogate` 仓库中，复用 Data_TH 的训练入口。以下命令使用随机初始化、seed 42、400 轮，按 case006 的速度向量相对 L2 选权重，并导出 case007 的分片预测。预处理目录和作业输出目录请指向集群上的实际路径。

```bash
mkdir -p logs
DATA_TH_STAGE=fit DATA_TH_GPUS=8 DATA_TH_PREPARED="$ori_prepared" DATA_TH_FIT_OUTPUT="$geo_run" \
  sbatch --gres=gpu:8 scripts/slurm_data_th.sh --schemes ORI --nodes 0 --epochs 400 \
    --init random --lr 0.001 --roles --seed 42 --no-early-stop --test
```

作业完成后，在 MPGeo 仓库中评分。默认使用 2776 的 `independent` 预测，可用
`--mpgeo-modes independent shared_mesh` 加入其他已导出全场预测的模式。

```bash
python scripts/compare_ori_fluid.py \
  --mpgeo-run runs/ori_domain_8gpu/2776 --turbine-root ../turbine-surrogate \
  --turbine-prepared "$ori_prepared" --geo-run "$geo_run" \
  --output runs/ori_domain_8gpu/2776/case007_fluid_comparison.csv
```

POD 复用 `turbine-surrogate` 的 Data_TH snapshot POD，以 case001–005 拟合模态，
对模态系数做背压线性插值，用 case006 的速度向量误差选择秩。满秩 POD 在数值精度内
等价于原场背压插值。四组结果均用同一原生节点参考速度和无权重相对 L2，CSV
输出速度向量及 X/Y/Z 四项，值为比率。评分入口检查两个项目的原生网格和速度
标签一致，并检查 GeoTransolver 分片无遗漏或重复。默认集群训练依赖
`slurm_data_th.sh` 所需的环境和 CR15 源检查点元数据。

### ORI 热域和结构域独立基线

单域 GALE 分别预测热域温度及结构等效应力、等效塑性应变，仅输入该域的
坐标、已知边界标签和工况。两域分别训练和选权重，结构模型不输入其他模型
预测的温度或压力。GALE 复用 2776 `independent` 的宽度、深度、注意力头数和
各域 token 数，训练使用 2776 已准备的节点。POD 从原始 ORI 训练工况的对应节点
拟合模态，在背压维度线性插值系数，按变量在 case006 选择秩。case007 的有效节点
和参考值统一使用 2776 预处理结果。温度峰值误差以该评分网格为准。

在 MPGeo 集群 checkout 中执行以下命令。已有 ORI 数据路径可通过 `MP_DATA_ROOT` 覆盖。

```bash
cd "$HOME/Projects/multiphysics-geotransolver"
mkdir -p logs
export MP_DATA_ROOT="${MP_DATA_ROOT:-$HOME/Dataset/Data_TH}"
export TURBINE_VENV="${TURBINE_VENV:-$HOME/venvs/turbine-metax}"

sbatch --job-name=mpgeo-ori-solids --gres=gpu:1 --cpus-per-task=4 \
  --mem=64G --time=04:00:00 --output=logs/mpgeo_ori_solids_%j.out \
  --wrap='module load conda-py31010/3.10.10 && source "$TURBINE_VENV/bin/activate" && python -m scripts.compare_ori_solids \
    --data "$MP_DATA_ROOT" --mpgeo-run runs/ori_domain_8gpu/2776 \
    --output runs/ori_domain_8gpu/2776/solid_baselines'
```

结果为 `solid_baselines/case007_solid_comparison.csv`，并保存两域各自的最佳 GALE
权重。可以用 `--domain thermal` 或 `--domain structural` 单独运行一个域，使用不同
输出目录分别保留 CSV。要加入其他已导出的 MPGeo 模式，可传
`--mpgeo-modes independent shared_mesh`。

## MP-ISLA 单卡实验

参见 [MP-ISLA V1 设计](docs/MP_ISLA_V1.md)。保留默认 GeoTransolver 入口。ISLA 使用专用预处理目录，旧 NPZ 需要重新 prepare。集群在仓库根目录执行，先验证小样本，再按实测资源调整正式作业时限和内存。

```bash
mkdir -p logs
MP_RECIPE=data_th_isla_smoke sbatch scripts/cluster_smoke.sbatch

# 确认冒烟作业通过后，三个单卡作业各自写入独立的 job_id 目录
for mode in independent sequential cht; do
  MP_RECIPE=data_th_isla_ori MP_COUPLING="$mode" MP_EPOCHS=25 \
    sbatch --time=24:00:00 --mem=64G scripts/cluster_smoke.sbatch
done
```

数据目录通过 MP_DATA_ROOT 覆盖。输出在 runs/cluster_smoke/<job_id>。核对 training/summary.json、prediction/ORI_case007.metrics.json 和对应 NPZ。默认脚本保留节点独占。可用 `MP_TEST_DEVICE=cuda python -m unittest discover -s tests -v` 运行合成测试，无需 Data_TH。

首版采用宽度 48、两层、独立工况编码、直接笛卡尔输出，界面在每层切片前交换。骨干复用 turbine-surrogate Portable ISLA 的 PyTorch 切片和边界核，来源及许可证在 mpgeo/isla/。三域各自的 *_boundary 数组每行依次为面中心 xyz、单位法向、面积、六维类别。boundary_f/t 将配对顶点映射到各自一个相邻三角面，重复消息取平均。CFX 采用命名 TRI_3、QUAD_4 或 MIXED 面片及原始绕序，结构采用角点外表面。采样按每个 patch 至多 64 个随机面，再补足配对面。设 boundary_per_patch 为 null 可保留全部面，须先核验资源。切片按保留面的面积加权，采样会改变各区域相对权重。查询采用最近保留面中心的距离和法向，未计算闭合网格有符号距离。query_chunk_pairs 控制分块，单个查询仍需读取全部保留面。

I0 independent 和 I1 sequential 的界面温差权重须设为 0，脚本自动处理。I0 导出映射温度用于诊断，结构分支不读取该值。I2 cht 默认启用预测温度和双向界面交换。I3 full 要求自备含 pressure_source、pressure_target、pressure_coefficients 的 NPZ，输入压力须已符合载荷基准。原始 Data_TH 转换不会生成该算子。I3 请直接使用预制目录和 train / predict 入口。首版仅验证直接联合训练，分阶段训练、Oracle、热流守恒、原生全网格和多卡性能仍属后续实验。

## ORI 统一多物理场 Benchmark

[实验矩阵、评分口径及集群运行步骤](docs/MULTIPHYSICS_BENCHMARK_V1.md)。在仓库根目录用 `bash scripts/submit_benchmark.sh runs/benchmark_ori/standard_01` 提交预处理、容量探针和 25 轮初筛。
