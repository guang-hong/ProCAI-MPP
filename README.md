# ProCAI-MPP

**Prototype-Guided and Chemistry-Aware Geometric Interaction for Drug Molecular Property Prediction**

[Training guide](docs/training.md) · [中文运行指南](scripts/README.md) · [Dataset configurations](configs/) · [Reported results](benchmark_results.csv) · [Weights](#model-weights)

ProCAI-MPP predicts molecular properties from a molecular graph, 3D coordinates and fingerprints. The ProCAI encoder learns how an atom's chemical environment changes its representation. A second encoder processes SMILES-Transformer and classical fingerprints. Two-token self-attention combines the resulting molecular vectors for classification or regression.

![ProCAI-MPP architecture showing geometric pretraining, the fingerprint branch and dual-token fusion](assets/overview.png)

## Installation

Run commands from the project root. These commands target Linux with CUDA 12.1. The [installation notes](docs/training.md#installation) include CPU wheel links.

```bash
conda create -n procai-mpp python=3.8 -y
conda activate procai-mpp
python -m pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install torch-scatter==2.1.2 --only-binary=:all: \
  -f https://data.pyg.org/whl/torch-2.2.1+cu121.html
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests run on CPU. Tests that require missing checkpoints are skipped.

## Datasets

We use [MoleculeNet](https://moleculenet.org/) for downstream evaluation and [PCQM4Mv2](https://ogb.stanford.edu/docs/lsc/pcqm4mv2/) for geometric pretraining. The command below downloads the [OGB distribution of ESOL](https://snap.stanford.edu/ogb/data/graphproppred/csv_mol_download/), including the molecular table and scaffold split indices.

```bash
python prepare_data.py --download --dataset ESOL
```

Omit `--dataset ESOL` to fetch all eight. On an offline machine use `python prepare_data.py --source /path/to/ogb` with previously downloaded ZIP files or extracted folders. The importer verifies the molecular tables and scaffold indices. You can also supply [custom CSV tables](docs/training.md#custom-input-tables).

| Dataset name on the command line | Targets per molecule | Metric |
| --- | ---: | --- |
| `BBBP`, `BACE` | 1 | ROC-AUC |
| `clintox`, `sider`, `TOX21` | 2, 27, 12 | ROC-AUC |
| `ESOL`, `Freesolv`, `Lipophilicity` | 1 | RMSE |

ProCAI-MPP generates downstream conformers locally with RDKit. You can skip the PCQM4Mv2 download when using the pretrained ProCAI encoder.

## Model weights

1. **Geometric encoder.** Obtain `ProCAI-MPP-encoder.zip` from the authors or the [project releases](https://github.com/guang-hong/ProCAI-MPP/releases) when available. Extract it in the repository root. The archive contains only the ProCAI encoder. Keep the exact filename `model_weight/ProCAI_pham16_asgrg_hierarchical_cam_2_as_sg_phy.pth` on case-sensitive systems.
2. **SMILES-Transformer.** Follow the [PremuNet pretrained weight instructions](https://github.com/A-Gentle-Cat/PremuNet#pretrain) and place `trfm_12_23000.pkl` in `model_weight/`. Standard preprocessing requires this file even with `--not_pretrain`. Add `trfm_new_ds_lr5_20_50000.pkl` only if you use `--atom_features`.

See [checkpoint paths and verification](docs/training.md#weights-and-input-data). Fine-tuning trains a prediction head for the selected dataset.

## Fine-tuning

Prepare molecular features, run one epoch to check the setup, then use the full [ESOL configuration](configs/ESOL.yaml).

```bash
bash scripts/run.sh prepare ESOL
bash scripts/run.sh finetune ESOL --epoch 1 --iterate 1
bash scripts/run.sh finetune ESOL
```

The default split groups retained molecules by scaffold. Add `--ogb_split` to preserve the official OGB assignments after filtering. Each experiment saves the configuration, random seeds, data split, training logs, checkpoints and `results.json` in `runs/<dataset>/<timestamp>/`. See [evaluation and output files](docs/training.md#evaluation-and-output-files).

For all eight datasets on one machine, run the following sequence. `evaluate_all.sh` runs the datasets sequentially. [Slurm submission](docs/training.md#slurm-submission) launches separate jobs.

```bash
python prepare_data.py --download
bash evaluate_all.sh prepare
bash evaluate_all.sh finetune
```

Use `DATASETS="ESOL Freesolv"` for a subset or `DRY_RUN=1` for a command preview. Set `CPUS=4` for parallel conformer generation. A full run defaults to 100 epochs, batch size 32 and five distinct random seeds. CLI flags override the dataset YAML. Inspect the resolved settings with `python run_finetune.py --dataset ESOL --print_config`.

## Pretraining

To train your own encoder, place `pcqm4m-v2-train.sdf` under `dataset/pcqm4m/raw/` and follow the [PCQM4Mv2 setup](docs/training.md#self-supervised-pretraining) for the gap map. The three default tasks are masked atom modeling, coordinate denoising and physicochemical property regression.

```bash
bash scripts/run.sh preprocess
bash scripts/run.sh pretrain --output_model_file saved_model/ProCAI_full.pth
bash scripts/run.sh finetune ESOL --input_model_weight saved_model/ProCAI_full.pth
```

## Paper and code

Guanghong Liu, Chunyan Tang, Wenfeng Du, Xinyi Deng, Jinxiong Zhang and Cheng Zhong. *ProCAI-MPP: Prototype-Guided and Chemistry-Aware Geometric Interaction for Drug Molecular Property Prediction*. Manuscript.

The [model map](docs/training.md#model-map) links each component to its implementation. The [benchmark CSV](benchmark_results.csv) contains the values reported in Tables 5 and 6 of the manuscript. ROC-AUC is given as a percentage in the tables and a fraction in training logs. The supplied encoder was trained with different preprocessing settings. Read the [implementation notes](docs/training.md#implementation-notes) before comparing new runs with those values.

## Acknowledgments and license

We thank the [PremuNet](https://github.com/A-Gentle-Cat/PremuNet) authors for making the pretrained SMILES-Transformer checkpoints available. We used the [SMILES Transformer](https://github.com/DSPsleeporg/smiles-transformer) implementation as the basis for our sequence encoder. We also acknowledge [PyBioMed](https://github.com/gadsbyfly/PyBioMed) for the PubChem fingerprint implementation and [DeepChem](https://github.com/deepchem/deepchem) for the scaffold splitting algorithm.

The downstream benchmarks come from [MoleculeNet](https://moleculenet.org/). The [Open Graph Benchmark](https://ogb.stanford.edu/docs/graphprop/) provides the downloadable benchmark tables, scaffold splits and the [PCQM4Mv2](https://ogb.stanford.edu/docs/lsc/pcqm4mv2/) dataset used to pretrain ProCAI.

Original project code is distributed under the [MIT license](LICENSE). See the [third-party notices](THIRD_PARTY.md) for code, data and checkpoint sources.
