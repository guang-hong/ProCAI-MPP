# Third-party notices

The project license applies to original contributions. Keep the upstream notices with redistributed code.

| Local component | Source | License text |
| --- | --- | --- |
| [PubChem fingerprint calculation](FeatureDefine/pubchemfp.py) | [PyBioMed](https://github.com/gadsbyfly/PyBioMed) via the adaptation attributed to charleshen in the file header | [BSD 3-Clause](LICENSES/PyBioMed.txt) |
| [Scaffold grouping](finetune/splitters.py) | [DeepChem scaffold splitter](https://github.com/deepchem/deepchem/blob/master/deepchem/splits/splitters.py) | [MIT](LICENSES/deepchem.txt) |
| [Sequence model](pretrain_trfm.py) and [tokenization](Utils/Smiles2token.py) | Based on the [SMILES Transformer](https://github.com/DSPsleeporg/smiles-transformer) implementation by Shion Honda and contributors | [MIT](LICENSES/smiles-transformer.txt) |

The weights archive and external datasets are distributed separately from this source tree. The software notices above do not establish redistribution rights for checkpoint files or datasets.

## Checkpoint provenance

We obtained both pretrained SMILES-Transformer checkpoints through [PremuNet](https://github.com/A-Gentle-Cat/PremuNet#pretrain). The [SMILES Transformer](https://github.com/DSPsleeporg/smiles-transformer) code attribution above refers to the implementation. The [weight checksums](weights.sha256) identify the exact files used by ProCAI-MPP.

| Checkpoint | Source | Role |
| --- | --- | --- |
| `ProCAI_pham16_asgrg_hierarchical_cam_2_as_sg_phy.pth` | ProCAI-MPP authors | Geometric encoder pretrained on PCQM4Mv2 |
| `trfm_12_23000.pkl` | PremuNet | Molecular fingerprints for standard preprocessing |
| `trfm_new_ds_lr5_20_50000.pkl` | PremuNet | Optional atom features with `--atom_features` |

The public `ProCAI-MPP-encoder.zip` package contains only the first file. Obtain the two Transformer checkpoints from the upstream project as needed.

## Datasets

- [MoleculeNet](https://moleculenet.org/) provides the eight downstream benchmarks. The [OGB distribution](https://snap.stanford.edu/ogb/data/graphproppred/csv_mol_download/) supplies the tables and optional scaffold indices imported by `prepare_data.py`. See [custom CSV input](docs/training.md#custom-input-tables) for tables obtained directly from MoleculeNet.
- [PCQM4Mv2](https://ogb.stanford.edu/docs/lsc/pcqm4mv2/) provides training structures for ProCAI pretraining.

The source package contains no raw datasets or pretrained weights.
