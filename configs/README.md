# Fine-tuning configurations

Select a YAML file by dataset name. The loader rejects mismatched dataset names, unknown parameters and invalid values. CLI flags override YAML fields for one run. The resolved settings are written to the run's `config.json`.

```bash
python run_finetune.py --dataset BBBP --print_config
python run_finetune.py --config configs/ESOL.yaml --epoch 1 --iterate 1 --print_config
```

| Dataset | Tasks | Metric |
| --- | ---: | --- |
| [BBBP](BBBP.yaml) | 1 | ROC-AUC |
| [BACE](BACE.yaml) | 1 | ROC-AUC |
| [clintox](clintox.yaml) | 2 | ROC-AUC |
| [sider](sider.yaml) | 27 | ROC-AUC |
| [TOX21](TOX21.yaml) | 12 | ROC-AUC |
| [ESOL](ESOL.yaml) | 1 | RMSE |
| [Freesolv](Freesolv.yaml) | 1 | RMSE |
| [Lipophilicity](Lipophilicity.yaml) | 1 | RMSE |

The initial settings are shared across datasets. Edit the `train` section for per-dataset experiments.

| Keys | Meaning |
| --- | --- |
| `epoch`, `batch_size` | Training epochs and molecules per batch |
| `iterate` | Number of independent runs. The default is five distinct random seeds per launch |
| `seed` (optional) | Add this key or use `--seed N` for consecutive seeds starting at N. An explicit `--seeds` list overrides both settings |
| `lr_1d_feat`, `lr_2d_feat`, `lr_pred` | Learning rates for the fingerprint encoder, geometric encoder and fusion/prediction layers |
| `weight_decay_1d`, `weight_decay_2d`, `weight_decay_pred` | Adam weight decay for the same groups |
| `dropout_1d`, `dropout_2d`, `fusion_dropout` | Dropout probabilities for the two encoders and fusion block |

Task counts and metrics come from [the dataset definitions](../Utils/load_utils.py). Architecture and ablation options are listed by `python run_finetune.py --help`. [ogb.json](ogb.json) records SHA-256 checksums of the [Stanford archives](https://snap.stanford.edu/ogb/data/graphproppred/csv_mol_download/) and the four files imported for each dataset.
