# ProCAI-MPP 运行指南

[English README](../README.md) · [模型代码](../Models/) · [测试](../tests/)

以下命令都在仓库根目录运行。已有结构编码器权重时，直接从下游数据准备开始。需要重新预训练时再准备 PCQM4Mv2。

## 快速开始

按下文准备好环境、权重和数据后，首次使用 FreeSolv 时运行 `bash scripts/run.sh prepare Freesolv`。已有匹配的特征缓存时可直接微调。

```bash
# 快速检查，使用两个随机种子，每个种子训练两轮
python run_finetune.py --dataset Freesolv --epoch 2 --iterate 2

# 使用默认配置微调已经准备好的 FreeSolv
python run_finetune.py --dataset Freesolv

# 首次运行其他数据集时，完成预处理和微调
bash scripts/run.sh pipeline BACE
```

输入表格或特征提取方法发生变化时，请运行 `bash scripts/run.sh prepare 数据集名` 重新生成指纹、构象和分子图。从头预训练时，请重新生成 PCQM 分块和所需的骨架词表。单元测试无需下载数据，缺少权重时会跳过对应测试。

## 1. 准备环境和权重

下面以 Linux、Python 3.8 和 CUDA 12.1 为例。超算上已有可用环境时，激活该环境并运行检查即可。计算节点需能访问相同的 Python 路径、项目和数据目录。

```bash
conda create -n procai-mpp python=3.8 -y
conda activate procai-mpp
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install torch-scatter==2.1.2 --only-binary=:all: \
  -f https://data.pyg.org/whl/torch-2.2.1+cu121.html
python -m pip install -r requirements.txt
python -c "import torch, torch_geometric, torch_scatter, rdkit, jarvis; print(torch.__version__, torch.cuda.is_available())"
```

ProCAI 几何编码器由本项目提供，公开发布包 `ProCAI-MPP-encoder.zip` 仅包含这一份权重。两份 SMILES-Transformer 权重来自 [PremuNet](https://github.com/A-Gentle-Cat/PremuNet#pretrain)。按其预训练章节的说明下载所需文件，放入仓库根目录下的 `model_weight/`。常规流程只需要分子指纹权重，启用 `--atom_features` 时再下载原子特征权重。

| `model_weight/` 下的文件 | 来源 | 用途 |
| --- | --- | --- |
| `ProCAI_pham16_asgrg_hierarchical_cam_2_as_sg_phy.pth` | ProCAI-MPP | 预训练几何编码器，用于初始化微调模型 |
| `trfm_12_23000.pkl` | PremuNet | 生成 1024 维分子指纹，使用 `--not_pretrain` 时仍需此文件 |
| `trfm_new_ds_lr5_20_50000.pkl` | PremuNet | 可选的原子特征缓存，仅在 `fingerprints 数据集名 --atom_features` 时使用 |

假设编码器压缩包在仓库上一级目录，且分子指纹权重已放好。在仓库根目录执行以下命令。

```bash
unzip ../ProCAI-MPP-encoder.zip
grep -v 'trfm_new_ds_lr5_20_50000.pkl' weights.sha256 | sha256sum -c -
python -m unittest discover -s tests -v
```

如果已放好全部三份文件，可用 `sha256sum -c weights.sha256` 一次校验。仅使用可信来源的模型和缓存。

## 2. 放置下游数据

八个下游基准来自 [MoleculeNet](https://moleculenet.org/)，预训练结构来自 [PCQM4Mv2](https://ogb.stanford.edu/docs/lsc/pcqm4mv2/)。可直接从 MoleculeNet 获取下游数据并按本节的 CSV 说明整理，也可使用下面的 OGB 下载脚本。

### 使用 OGB 发布的 MoleculeNet 表格

选择在线下载或离线导入。默认处理全部 8 个数据集。下面只用 ESOL 演示，去掉 `--dataset ESOL` 即可处理全部。

```bash
# 联网下载
python prepare_data.py --download --dataset ESOL

# 已有 OGB 压缩包或解压目录时，使用此命令导入
python prepare_data.py --source /path/to/ogb --dataset ESOL

# 只校验已经导入的文件
python prepare_data.py --dataset ESOL
```

默认目标为 `dataset/`，可使用 `--dataset_dir` 或环境变量 `DATASET_DIR` 指定其他目录。导入程序读取 [OGB 官方目录](https://snap.stanford.edu/ogb/data/graphproppred/csv_mol_download/) 对应的原始文件，核验后统一大小写。例如 `tox21/` 导入为 `TOX21/`。每个数据集只需 `mapping/mol.csv.gz` 和 `split/scaffold/` 下的 `train.csv.gz`、`valid.csv.gz`、`test.csv.gz`。现有文件内容不同时会停止，防止覆盖。

默认微调使用当前程序生成的骨架划分。加 `--ogb_split` 才使用原始 OGB 行号，已过滤的行会被排除，保留的行不会重新分配。训练目录中的 `scaffold_split.json` 记录本次实际划分。也可用 `--split_file` 指定自己的 JSON，两者不能同时使用。

### 自己准备 CSV

自备 CSV 可直接执行第 3 节的预处理，无需运行 OGB 导入程序。


从 [MoleculeNet](https://moleculenet.org/) 准备带表头的 CSV。**前几列放标签，紧接着放 SMILES**。先移走排在前面的编号、分子名称等列。分类标签使用 0 和 1，缺失值留空或填 -1。回归标签可以是负数。示例中数据集名的大小写与代码一致。

| 任务 | 数据集目录名和命令参数 | 标签列数 | 指标 |
| --- | --- | ---: | --- |
| 分类 | `BBBP`、`BACE` | 1 | ROC-AUC |
| 分类 | `clintox` | 2 | ROC-AUC |
| 分类 | `TOX21` | 12 | ROC-AUC |
| 分类 | `sider` | 27 | ROC-AUC |
| 回归 | `ESOL`、`Freesolv`、`Lipophilicity` | 1 | RMSE |

例如 `dataset/ESOL/raw/ESOL.csv` 表头可用 `logS,smiles`，`dataset/clintox/raw/clintox.csv` 可用 `CT_TOX,FDA_APPROVED,smiles`。文件名与目录名一致。已有 `dataset/<名称>/mapping/mol.csv.gz` 的数据也可以读，`mapping/` 优先于 `raw/`，同一数据集请保留一份输入。更换输入或改变行序后，重新执行 `prepare`。

## 3. 先在计算节点试跑

```bash
# 只预览所有命令
DRY_RUN=1 bash scripts/run.sh pipeline ESOL --epoch 1 --iterate 1

# 一次完成数据准备和单轮微调
bash scripts/run.sh pipeline ESOL --epoch 1 --iterate 1

# 复用已处理的数据，运行正式配置
bash scripts/run.sh finetune ESOL
```

正式配置采用终稿表 3、表 4 的主要参数。结构编码器含 2 个 CAI 块，隐藏维度 512。PHAM 使用 16 个原型和秩 8，ASGRG 使用 4 个头、Top-K 8、距离尺度 4 Å。两个指纹来源默认同时启用。微调使用 Adam，学习率 0.0001，批量大小 32，训练 100 轮，独立运行 5 次。

| 命令中的阶段名 | 对应程序或顺序 | 输出 |
| --- | --- | --- |
| `fingerprints` | `pretrains_data.py` | SMILES 指纹、传统指纹和行序缓存 |
| `conformers` | `generate_finetune_conformer.py` | RDKit 构象与对应 SMILES |
| `graphs` | `finetune_data_process.py` | `procai_graphs.pt`、`scaffold_split.json` |
| `prepare` | 依次执行上述三个阶段 | `dataset/<名称>/processed/` |
| `finetune` | `run_finetune.py` 调用 `downstream_finetune.py` | `runs/<名称>/<时间>/` |
| `pipeline` | `prepare` 后接 `finetune` | 同上，附加参数传给微调程序 |

构象生成默认使用 1 个工作线程，每个分子最多尝试嵌入 5000 次。可用 `CPUS=4` 并行处理，保留输入次序与逐行随机种子。若仅为检查程序，可在独立数据目录用 `MMFF_ATTEMPTS=20 CPUS=4 bash scripts/run.sh pipeline BBBP --epoch 1 --iterate 1`。减少尝试次数可能增加被过滤的样本。正式运行前须按默认设置重新执行 `prepare`。参数保存在 `processed/conformer_settings.json` 和本次运行的划分文件中。

例如只重新生成构象和图，可按顺序运行 `bash scripts/run.sh conformers ESOL` 和 `bash scripts/run.sh graphs ESOL`。请避免多个作业同时写同一数据集的缓存。

### 数据集配置与顺序运行

配置文件保存在 [configs/](../configs/)，命令行参数优先。配置中的 `dataset` 必须和命令匹配。下面的批处理命令适合已经分配好资源的计算节点。`evaluate_all.sh` 不传阶段名时只微调，需已建好缓存。

```bash
# 显示最终配置，不启动训练
python run_finetune.py --dataset BBBP --print_config

# 仅预览八个数据集的完整流程
DRY_RUN=1 bash evaluate_all.sh pipeline

# 只运行两个数据集，先预处理再微调
DATASETS="ESOL Freesolv" bash evaluate_all.sh pipeline --epoch 1 --iterate 1

# 全部数据已准备好时，按官方划分顺序微调
bash evaluate_all.sh finetune --ogb_split
```

### 评估与输出文件

每个数据集默认独立训练 5 次，每次 100 轮。程序随机抽取 5 个不同的种子，各次训练共用同一份数据划分和预先生成的构象。

每轮先计算验证指标。分类任务在验证集 ROC-AUC 提高时保存权重，回归任务在验证集 RMSE 降低时保存权重。分数相同时保留较早的一轮。随后计算并记录测试指标。训练结束后，程序重新加载选中的权重，在完整测试集上评估一次。

打开 `runs/<数据集>/<时间>/`。每次启动都会新建目录，`results.json` 在每个种子训练完成后更新。

| 文件 | 查看内容 |
| --- | --- |
| `config.json` | `seed_mode` 默认是 `random`，`seeds` 记录本次实际抽取的全部种子 |
| `scaffold_split.json` | 各次训练共用的划分及构象设置 |
| `seed_<种子>.csv` | 每轮一行，依次为轮次、训练损失、验证指标和测试指标 |
| `seed_<种子>.pth` | 根据验证指标选出的完整预测模型参数 |
| `results.json` | 每个种子的 `best_epoch` 为选中轮次，`validation` 为该轮验证成绩，`test` 为重新加载权重后的测试成绩。汇总字段 `mean` 和 `std` 仅使用各次的 `test` |

每个种子训练 100 轮时，测试集共评估 101 次。前 100 次的分数仅用于记录，只有第 101 次的结果计入跨种子的均值和标准差。使用 `--schedule_method reduce` 时，调度器根据验证指标调整学习率。日志中的 ROC-AUC 以 0 到 1 的比例表示，换算为百分数时均值和标准差都乘 100。回归任务按整个测试集计算 RMSE。标准差使用 `ddof=0`。

如需重跑，在相同的训练配置下把 `config.json` 的种子列表传给 `--seeds`，例如 `python run_finetune.py --dataset Freesolv --seeds 57 13`。该列表优先于 `--iterate` 和 `--seed`。指定 `--seed 42 --iterate 3` 则按 42、43、44 顺序训练。默认随机模式下，`--print_config` 只显示种子生成方式，实际种子在训练启动时生成。

## 4. 在 CentOS / Slurm 提交

在登录节点激活环境后，使用 `submit.sh`。它会创建 `log/`、打印参数并通过 `sbatch` 提交 `job.slurm`。原有服务器用户名、家目录和 GPU 编号不需要写进代码。GPU 由调度器分配。

```bash
export PYTHON="$(command -v python)"
export PARTITION=gpu
export DATASET_DIR="$PWD/dataset"
export WEIGHT_DIR="$PWD/model_weight"

# 预览，不占用资源
DRY_RUN=1 bash scripts/submit.sh pipeline ESOL --epoch 1 --iterate 1

# 实际提交单个数据集，一次完成准备和微调
bash scripts/submit.sh pipeline ESOL
squeue -u "$USER"
```

八个数据集全部就绪时选一种方式执行。首次运行可用 `pipeline-all`，已有缓存可用 `finetune-all`。只建缓存可用 `prepare-all`。默认每种批量命令提交八个作业。设置 `DATASETS="ESOL Freesolv"` 可限定提交范围。

```bash
DRY_RUN=1 bash scripts/submit.sh pipeline-all
bash scripts/submit.sh finetune-all
```

| 环境变量 | 默认值和作用 |
| --- | --- |
| `PARTITION`、`ACCOUNT` | 默认分区为 `gpu`，账户未设置时沿用站点默认值 |
| `CPUS`、`GRES` | PCQM 预处理默认 10 个 CPU，其余作业默认 1 个 CPU。预训练、微调及连续流程使用 `gpu:1` |
| `TIME_LIMIT`、`MEM` | 可按站点要求指定，例如 `TIME_LIMIT=24:00:00 MEM=64G` |
| `DATASET_DIR`、`PCQM_ROOT` | 默认 `dataset` 和其下的 `pcqm4m`，支持共享存储绝对路径 |
| `WEIGHT_DIR`、`PYTHON` | 默认 `model_weight` 和当前环境的 Python |
| `AFTER_OK` | 依赖作业号，前序成功后才执行 |
| `WITH_GAP`、`CHUNK_SIZE` | 默认 1 和 30000，分别控制 PCQM 的 GAP 过滤及每块分子数 |
| `MMFF_ATTEMPTS` | 每个分子最多尝试嵌入的次数，默认 5000 |
| `DRY_RUN` | 设为 1 时仅打印命令 |

标准输出和错误分别写入 `log/<作业名>-<作业号>.out` 和 `.err`。分区、时限和账户要求因站点而异。若 CPU 作业需要另一个分区，可仅为该次命令设置 `PARTITION=cpu`。

## 5. 可选的自监督预训练

将 [PCQM4Mv2](https://ogb.stanford.edu/docs/lsc/pcqm4mv2/) 的训练集结构解压至 `$PCQM_ROOT/raw/pcqm4m-v2-train.sdf`。GAP 过滤默认读取 `$PCQM_ROOT/homolumogap_map.pkl`，缺少时通过 OGB 构建。计算节点无外网时，先准备好映射或完整 OGB 数据。全程设置 `WITH_GAP=0` 可跳过此过滤，保留的分子可能变化。

```bash
export PCQM_ROOT="$PWD/dataset/pcqm4m"
export WITH_GAP=1
bash scripts/submit.sh preprocess
# 把 12345 替换成上一条命令返回的作业号
AFTER_OK=12345 bash scripts/submit.sh vocab
# 把 12346 替换成 vocab 的作业号
AFTER_OK=12346 bash scripts/submit.sh pretrain --output_model_file saved_model/ProCAI_full.pth
# 待预训练成功，使用新权重。此处假设 ESOL 已完成 prepare
bash scripts/submit.sh finetune ESOL --input_model_weight saved_model/ProCAI_full.pth
```

`preprocess` 调用 `data_process.py`，生成带 21 维边特征的分块和内部 70/30 划分。`vocab` 调用 `build_scaffold_vocab.py` 生成预训练骨架词表，只有附加的 `sca` 目标依赖它。该词表与下游划分文件用途不同。`pretrain` 调用 `pretrain_procai.py`，默认批量大小 128、学习率 0.0002、6 轮，启用 `--tasks as sg phy`，分别对应掩码原子建模、三维去噪、理化性质回归。每轮保存编码器，最后一轮使用指定文件名。重复预训练请改用新的输出文件名。

## 6. 消融与结果检查

```bash
# 随机初始化结构编码器，单独测试一种指纹
bash scripts/submit.sh finetune TOX21 --not_pretrain --fingerprints transformer
bash scripts/submit.sh finetune TOX21 --not_pretrain --fingerprints traditional

# 切换融合方法或关闭距离先验
bash scripts/submit.sh finetune BACE --fusion concat
bash scripts/submit.sh finetune BACE --not_pretrain --no_dist_prior

# 预览批量消融。去掉 DRY_RUN=1 后提交
DRY_RUN=1 bash scripts/sweep.sh prototypes
DRY_RUN=1 bash scripts/sweep.sh objectives
DRY_RUN=1 bash scripts/sweep.sh schedules BBBP --epoch 200
```

`prototypes` 分别运行 4、8、16、32 个原型，`objectives` 运行三种单目标和三种双目标组合，`schedules` 比较固定学习率与余弦退火。每项独立申请资源。默认输出名区分原型和任务，批量运行时不要给多个任务传入相同的 `--output_model_file`。改变原型数或模型结构后，需要匹配的预训练权重，也可用 `--not_pretrain` 从随机初始化开始。
