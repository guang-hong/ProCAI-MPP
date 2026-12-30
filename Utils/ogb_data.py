"""Integrity checks and zero-based indices for the Stanford OGB MoleculeNet archives."""

import csv
import gzip
import hashlib
import json
from pathlib import Path

MANIFEST = json.loads((Path(__file__).resolve().parents[1] / "configs/ogb.json").read_text(encoding="utf-8"))
PARTS = ("train", "valid", "test")
TABLE = "mapping/mol.csv.gz"


def verify_payload(name, payload):
    for relative, expected in MANIFEST[name]["files"].items():
        if hashlib.sha256(payload[relative]).hexdigest() != expected:
            raise ValueError(f"{name}/{relative} differs from the reference OGB file. Check the source.")


def read_payload(folder, name):
    payload = {key: (folder / key).read_bytes() for key in MANIFEST[name]["files"]}
    verify_payload(name, payload)
    return payload


def ogb_split(folder, name, table_sha256, retained):
    """Drop only rows excluded during preparation. Never reassign an OGB row to another set."""
    if table_sha256 != MANIFEST[name]["files"][TABLE]:
        raise ValueError("OGB indices require the original mapping/mol.csv.gz with unchanged row order.")
    payload = read_payload(folder, name)
    rows = {}
    for key in PARTS:
        text = gzip.decompress(payload[f"split/scaffold/{key}.csv.gz"]).decode("utf-8")
        rows[key] = [int(row[0]) for row in csv.reader(text.splitlines())]
    indices = [i for part in rows.values() for i in part]
    if sorted(indices) != list(range(len(indices))) or not retained.issubset(indices):
        raise ValueError("Invalid OGB split coverage.")
    return {
        "dataset": name,
        "index": "zero-based CSV data row",
        "source": "OGB scaffold",
        "table_sha256": table_sha256,
        "skipped": sorted(set(indices) - retained),
        **{k: [i for i in v if i in retained] for k, v in rows.items()},
    }
