"""Read the label-first MoleculeNet tables used by the training scripts."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

# The cache key identifies fingerprints with position indices along the token sequence.
FP_CACHE_KEY = "tsfm_fp_sequence"
TASKS = {
    "BBBP": 1,
    "BACE": 1,
    "clintox": 2,
    "sider": 27,
    "TOX21": 12,
    "ESOL": 1,
    "Freesolv": 1,
    "Lipophilicity": 1,
}
REGRESSION = {"ESOL", "Freesolv", "Lipophilicity"}


def dataset_args(parser):
    parser.add_argument("--dataset_dir", type=Path, default=Path("dataset"))
    parser.add_argument("--dataset", choices=list(TASKS), default="ESOL")


def input_path(root, name):
    folder = root / name
    candidates = [
        folder / sub
        for sub in (
            "mapping/mol.csv.gz",
            "mapping/mol.csv",
            f"mapping/{name}.csv",
            "raw/mol.csv",
            f"raw/{name}.csv",
        )
    ]
    path = next((p for p in candidates if p.is_file()), None)
    if not path:
        raise FileNotFoundError(f"Expected {candidates[-1]} or {candidates[0]}. See README for CSV layout.")
    return path


def table_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_table(root, name):
    path = input_path(root, name)
    frame = pd.read_csv(path)
    count = TASKS[name]
    if frame.empty or frame.shape[1] < count + 1:
        raise ValueError(f"{path} must have {count} label columns followed by SMILES.")
    labels = frame.iloc[:, :count].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32, copy=True)
    if name not in REGRESSION:
        labels[labels == -1] = np.nan
        if not np.isin(labels[~np.isnan(labels)], [0, 1]).all():
            raise ValueError("Classification labels must be 0, 1, blank or -1 for missing.")
    smiles = frame.iloc[:, count].fillna("").astype(str).str.strip().tolist()
    print(f"Read {len(smiles)} rows from {path}")
    return smiles, labels
