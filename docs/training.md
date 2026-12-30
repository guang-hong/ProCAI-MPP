# Training guide

[Project overview](../README.md) · [MoleculeNet setup](#downstream-csv-format) · [Pretraining](#self-supervised-pretraining) · [Slurm](#slurm-submission) · [Implementation notes](#implementation-notes)

Use the repository root as your working directory. Run the CPU checks with `python -m unittest discover -s tests -v`. Two tests skip if their checkpoints are unavailable.

## Installation

The local checks used Python 3.8, PyTorch 2.2.1 with CUDA 12.1, PyG 2.6.1 and RDKit 2024.03.5. The following is a Linux environment recipe. Select matching PyTorch and torch-scatter wheels for your CPU or CUDA build.

```bash
conda create -n procai-mpp python=3.8 -y
conda activate procai-mpp
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install torch-scatter==2.1.2 --only-binary=:all: \
  -f https://data.pyg.org/whl/torch-2.2.1+cu121.html
python -m pip install -r requirements.txt
python -c "import torch, torch_geometric, torch_scatter, rdkit, jarvis; print(torch.__version__, torch.cuda.is_available())"
```

For a CPU-only environment use `https://download.pytorch.org/whl/cpu` and `https://data.pyg.org/whl/torch-2.2.1+cpu.html` in the first two pip commands. Training accepts `--device cpu`, `--device cuda` or `--device auto`.

## Weights and input data

Download `ProCAI-MPP-encoder.zip` from the authors or the [project releases](https://github.com/guang-hong/ProCAI-MPP/releases) when available. Place it in the parent directory. From the repository root, run the following command.

```bash
unzip ../ProCAI-MPP-encoder.zip
```

Obtain the SMILES-Transformer checkpoints separately from the [PremuNet pretraining section](https://github.com/A-Gentle-Cat/PremuNet#pretrain). Copy the required files into `model_weight/`. Only the molecular fingerprint checkpoint is needed for standard preparation.

| Path under `model_weight/` | Source | Used by |
| --- | --- | --- |
| `ProCAI_pham16_asgrg_hierarchical_cam_2_as_sg_phy.pth` | ProCAI-MPP | Initialize the geometric encoder for fine-tuning |
| `trfm_12_23000.pkl` | PremuNet | Compute molecular fingerprints |
| `trfm_new_ds_lr5_20_50000.pkl` | PremuNet | Cache optional atom features via `fingerprints DATASET --atom_features` |

```bash
# Check both default files, plus the atom checkpoint if installed.
if [ -f model_weight/trfm_new_ds_lr5_20_50000.pkl ]; then
  sha256sum -c weights.sha256
else
  grep -v 'trfm_new_ds_lr5_20_50000.pkl' weights.sha256 | sha256sum -c -
fi
```

Only load trusted weights and caches. The encoder checkpoint contains no downstream prediction head. Random initialization (`--not_pretrain`) skips the ProCAI checkpoint. The standard preparation step still uses the molecular SMILES-Transformer.

### Downstream CSV format

For the [OGB distributions](https://snap.stanford.edu/ogb/data/graphproppred/csv_mol_download/) of the eight MoleculeNet tasks, use one of these commands. The first two install the original molecular tables and scaffold indices. The last one checks previously installed data without downloading anything. Append `--dataset ESOL Freesolv` to restrict the operation.

```bash
python prepare_data.py --download
python prepare_data.py --source /path/to/ogb
python prepare_data.py
```

The import accepts the original ZIP files or extracted OGB directories. Files are matched against [pinned checksums](../configs/ogb.json) and never replaced if their contents differ. The raw data directory is separate from the model repository in many cluster installations. Use `export DATASET_DIR=/path/to/dataset` for the importer and Bash scripts. Direct training commands accept `--dataset_dir`.

#### Custom input tables

Skip the OGB importer for custom data. Use the following layout.


Prepare the [MoleculeNet](https://moleculenet.org/) tables in the layout below. File and directory names are case-sensitive. Each CSV has a header, **the numeric target columns first and the SMILES column next**. Reorder source tables if needed. Drop leading index, name and ID columns. The loader also accepts `mapping/mol.csv.gz` inside a dataset folder. Mapping tables take precedence over `raw/`. Keep just one version per dataset.

```text
dataset/
  ESOL/raw/ESOL.csv
  BBBP/raw/BBBP.csv
  clintox/raw/clintox.csv
  pcqm4m/raw/pcqm4m-v2-train.sdf    # only for self-supervised training
```

| CLI name | Targets before SMILES | Metric |
| --- | ---: | --- |
| `BBBP`, `BACE` | 1 | ROC-AUC |
| `clintox` | 2 | ROC-AUC |
| `TOX21` | 12 | ROC-AUC |
| `sider` | 27 | ROC-AUC |
| `ESOL`, `Freesolv`, `Lipophilicity` | 1 | RMSE |

An ESOL header can be `logS,smiles`. ClinTox can use `CT_TOX,FDA_APPROVED,smiles`. Classification labels are 0 or 1. Blank entries and -1 indicate missing classification labels. Negative regression values are valid. Keep the original row order when reusing split files.

## Fine-tuning

`run_finetune.py` reads the YAML file for the selected dataset (for example, [ESOL.yaml](../configs/ESOL.yaml)). Explicit CLI options have priority. Use `--config path/to/file.yaml` for a different file. Each YAML declares its own dataset, and a conflicting `--dataset` raises an error. Use `--print_config` to inspect settings without training. The [configuration guide](../configs/README.md) lists the supported fields.

```bash
python run_finetune.py --dataset ESOL --epoch 1 --print_config
bash scripts/run.sh finetune ESOL --ogb_split
DATASETS="ESOL Freesolv" bash evaluate_all.sh pipeline --iterate 1 --epoch 1
```

By default, training uses the generated scaffold partition. To compare to methods using OGB indices, pass `--ogb_split`. This requires the four unmodified OGB files per dataset, preserves their CSV row assignments and removes only rows excluded by graph preparation. Training checks input identity, index coverage and scaffold separation. The run folder records the split actually used. `--ogb_split` and `--split_file` are mutually exclusive.


```bash
# Prepare one dataset. This runs fingerprints, conformers and graphs in order.
bash scripts/run.sh prepare BBBP

# Use the supplied encoder with five freshly drawn seeds.
bash scripts/run.sh finetune BBBP

# Specify an exact list of seeds or test random encoder initialization.
bash scripts/run.sh finetune BBBP --seeds 42 43 44 45 46
bash scripts/run.sh finetune BBBP --not_pretrain --fingerprints traditional --iterate 1
```

To run or debug an individual stage, the equivalent Python entry points are below.

```bash
python pretrains_data.py --dataset BBBP
python generate_finetune_conformer.py --dataset BBBP --mode MMFF
python finetune_data_process.py --dataset BBBP
python run_finetune.py --dataset BBBP --epoch 100 --batch_size 32 --iterate 5
```

Conformer generation defaults to one worker and up to 5,000 embedding attempts per molecule. Set `CPUS=4` to use four RDKit workers. The input order and per-row seeds stay fixed. For a quick pipeline check, `MMFF_ATTEMPTS=20 CPUS=4 bash scripts/run.sh pipeline BBBP --epoch 1 --iterate 1` limits embedding attempts. This can discard more molecules and change the split. Use a separate `DATASET_DIR` or rerun preparation with default settings before comparing models. New preprocessing runs save `conformer_settings.json` and propagate those settings to the split recorded for each run.

Preparation creates `dataset/<name>/processed/procai_graphs.pt` and `scaffold_split.json`. The JSON records zero-based CSV data-row IDs for `train`, `valid`, `test` and `skipped`. Invalid SMILES, unusable conformers, unlabeled rows and unusable graphs are excluded. Rebuild all caches after a table change. Use `--split_file FILE` to load a compatible split. Custom splits must keep each scaffold in a single partition. Generated splits include the SHA-256 of the input file. When the input is still available, training checks it against the cache. If a split lacks a checksum, confirm the row order independently. The default partition keeps whole Bemis–Murcko scaffolds together and targets 80/10/10.

### Evaluation and output files

Each invocation samples `--iterate` distinct 32-bit seeds from the operating system's random source. The default is five. All runs share the same split and cached conformers. Use `--seeds 57 13` to replay an exact list or `--seed 42 --iterate 3` to run seeds 42, 43 and 44. The configuration preview shows the seed mode. The actual draw happens when training starts.

Each experiment creates `runs/<name>/<timestamp>/` with the following files.

| File | Contents |
| --- | --- |
| `config.json` and `scaffold_split.json` | Effective settings, the full seed list and the shared split |
| `seed_<N>.csv` | One row per epoch with training loss, validation score and test score |
| `seed_<N>.pth` | The full prediction model from the epoch with the best validation score |
| `results.json` | One entry per completed seed with `best_epoch`, the selected `validation` score and a fresh `test` score for the reloaded checkpoint |

Each seed trains for the full epoch budget. Classification selects the highest validation ROC-AUC, averaged over tasks with both classes. Regression selects the lowest validation RMSE, computed over the entire partition. Ties retain the earliest epoch. The checkpoint decision precedes that epoch's test evaluation. The optional plateau scheduler uses validation scores.

For 100 epochs each seed produces 100 CSV rows and 101 test evaluations. Training ends by reloading the selected checkpoint and evaluating it again on the whole test partition. Only this fresh score (`runs[].test`) contributes to `mean` and the population standard deviation `std` (ddof = 0). Keep training and hyperparameter choices independent of the per-epoch test logs.

## Self-supervised pretraining

Skip this stage when using the supplied encoder. Obtain the [PCQM4Mv2 training structures](https://ogb.stanford.edu/docs/lsc/pcqm4mv2/) and place the uncompressed SDF at `dataset/pcqm4m/raw/pcqm4m-v2-train.sdf`. The default uses the original gap-based filter. It reads `homolumogap_map.pkl` in the PCQM root or builds it with OGB. Prepare OGB data ahead of time if compute nodes are offline. Set `WITH_GAP=0` for **all** three stages to run without the map. That changes the retained samples.

```bash
bash scripts/run.sh preprocess
bash scripts/run.sh vocab
bash scripts/run.sh pretrain --output_model_file saved_model/ProCAI_full.pth
bash scripts/run.sh finetune BBBP --input_model_weight saved_model/ProCAI_full.pth
```

The preprocessing script streams the SDF into chunks and creates an internal 70/30 train/held-out partition with seed 5. This partition is independent of downstream scaffold splitting. The vocabulary is optional for the main three losses and required for the additional `sca` ablation. `as` denotes masked atom modeling, `sg` denotes denoising and `phy` denotes physicochemical regression. The default is `--tasks as sg phy`. Only the structure encoder transfers to the second stage. Each epoch saves an encoder state under `saved_model/` by default. Set a fresh output filename when repeating a run.

| Setting | Pretraining | Fine-tuning |
| --- | --- | --- |
| Epochs / batch size | 6 / 128 | 100 / 32 |
| Optimizer / learning rate | Adam / 0.0002 | Adam / 0.0001 for both encoders, fusion and head |
| Objective | MAM + denoising MSE + 0.5 × property MSE | BCE with logits or MSE |

## Slurm submission

Activate the environment, use a shared filesystem and set the partition to match your site. `DRY_RUN=1` prints commands without submitting jobs. Submit only the stages you need.

```bash
export PARTITION=gpu
export DATASET_DIR="$PWD/dataset"
export PYTHON="$(command -v python)"
DRY_RUN=1 bash scripts/submit.sh pipeline ESOL --iterate 1 --epoch 1
bash scripts/submit.sh pipeline ESOL --iterate 1 --epoch 1
# Once caches exist for all eight datasets
bash scripts/submit.sh finetune-all
```

`pipeline-all` submits eight independent jobs including preparation. `finetune-all` reuses prepared data. Each training job requests one GPU. See [the script guide](../scripts/README.md) for resource overrides, dependencies and ablations. Avoid writing the same dataset caches concurrently.

## Model map

| Paper component | Python entry point |
| --- | --- |
| Full predictor | [ProCAIMPP](../Models/procai_mpp.py) |
| Geometric structure encoder | [ProCAI](../Models/procai.py) |
| Prototype-guided HyperNetwork Adaptive Modulation | [PHAM](../Models/pham.py) |
| Chemistry-aware interaction block | [CAIBlock](../Models/cai_block.py) |
| Hierarchical chemistry-aware modulation | [HierarchicalCAM](../Models/hierarchical_cam.py) |
| Adaptive sparse global relational graph | [ASGRG](../Models/asgrg.py) |
| Fingerprint encoder | [FingerprintEncoder](../Models/fingerprint.py) |
| Dual-token self-attention | [DualTokenSelfAttention](../Models/fusion.py) |
| Auxiliary heads | [PretrainingHeads](../Models/decoder.py) |

The default encoder has two CAI blocks, hidden width 512, 16 PHAM prototypes, rank 8, four ASGRG heads, top-k 8 and distance scale 4 Å. The fingerprint input combines 1,024 SMILES-Transformer values with 2,513 MACCS, ErG, PubChem and ECFP values. Use `python pretrain_procai.py --help` and `python run_finetune.py --help` for options.

## Implementation notes

Rebuild the molecular features when the input table or preprocessing changes. For ESOL, run `bash scripts/run.sh prepare ESOL`. Regenerate PCQM chunks and any scaffold vocabulary when pretraining from scratch.

- Scaffold assignments depend on input order, the RDKit version and which molecules yield valid conformers. The seed list and split files from the reported experiments were unavailable.
- Following Eq. (41), the fusion module averages the two updated tokens and applies a linear transformation, GELU and layer normalization.
- SMILES-Transformer position indices advance over tokens. The optional atom cache also accounts for the initial BEG token. Added hydrogens have no sequence tokens and receive zero vectors.
- The graph builder distinguishes RDKit hybridization states and aromatic bonds. The two type-based length features come from a lookup table. These values are proxies. Conformer distances enter the inverse-distance features separately.
- The pretraining initializer preserves zero-initialized CAM and ASGRG modulation outputs. Element targets use zero-based class IDs. Fine-tuning keeps the final partial training batch on FreeSolv.
- The `attention` and `multiHeadAttention` options are for ablation experiments. The former normalizes over a single key, so its output is independent of the fingerprint query. The latter mixes heads instead of attending over structure tokens. Neither is the default dual-token model.
- RMSE is computed over the full partition. Feature preparation uses evaluation mode for the fingerprint encoder and skips molecules without usable conformers. PyG batches account for the node offsets of masked atoms. The reported scores have not been independently reproduced.
- The supplied encoder was trained with different feature extraction and initialization settings. It can initialize the structure encoder for fine-tuning. To train with the settings described here, run pretraining and specify the resulting checkpoint with `--input_model_weight`. Architecture changes require matching weights or `--not_pretrain` for random initialization.
