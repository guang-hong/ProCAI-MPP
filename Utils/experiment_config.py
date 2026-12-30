"""Load the per-dataset fine-tuning defaults without mutating global state."""

import argparse
import math
from pathlib import Path

import yaml

from Utils.load_utils import TASKS

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
POSITIVE_INTS = {"epoch", "batch_size", "iterate"}
RATES = {"lr_1d_feat", "lr_2d_feat", "lr_pred"}
DECAYS = {"weight_decay_1d", "weight_decay_2d", "weight_decay_pred"}
DROPOUTS = {"dropout_1d", "dropout_2d", "fusion_dropout"}


def read_config(path):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"dataset", "train"}:
        raise ValueError(f"{path} must contain dataset and train sections.")
    name, train = data["dataset"], data["train"]
    if not isinstance(name, str) or name not in TASKS or not isinstance(train, dict):
        raise ValueError(f"Invalid dataset name or training section in {path}.")
    for key, value in train.items():
        if key in POSITIVE_INTS:
            valid = type(value) is int and value > 0
        elif key == "seed":
            valid = type(value) is int and 0 <= value < 2**32
        elif key in RATES | DECAYS | DROPOUTS:
            valid = type(value) in (int, float) and math.isfinite(value) and value >= 0
            if key in RATES:
                valid = valid and value > 0
            if key in DROPOUTS:
                valid = valid and value < 1
        else:
            raise ValueError(f"Unknown training setting {key!r} in {path}.")
        if not valid:
            raise ValueError(f"Invalid {key} in {path}: {value!r}.")
    return name, train


def apply_config(parser, argv):
    # Inspect only the selectors first. argparse then applies all explicit CLI overrides.
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument("--dataset", choices=list(TASKS))
    selector.add_argument("--config", type=Path)
    options, _ = selector.parse_known_args(argv)
    selected = options.dataset or "ESOL"
    path = options.config or CONFIG_DIR / f"{selected}.yaml"
    try:
        name, defaults = read_config(path)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    if (options.config is None or options.dataset is not None) and name != selected:
        parser.error(f"{path} configures {name}, but the selected dataset is {selected}.")
    parser.set_defaults(dataset=name, config=path, **defaults)
