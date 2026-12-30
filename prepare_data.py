"""Fetch or import the eight OGB benchmark tables and their official scaffold indices."""

import argparse
import hashlib
import io
import os
import urllib.request
import zipfile
from pathlib import Path

from Utils.load_utils import TASKS, read_table
from Utils.ogb_data import MANIFEST, read_payload, verify_payload

BASE_URL = "https://snap.stanford.edu/ogb/data/graphproppred/csv_mol_download/"


def from_archive(name, data):
    if hashlib.sha256(data).hexdigest() != MANIFEST[name]["archive"]:
        raise ValueError(f"{name}: archive differs from the pinned OGB download.")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        payload = {key: archive.read(f"{name.lower()}/{key}") for key in MANIFEST[name]["files"]}
    verify_payload(name, payload)
    return payload


def collect(name, source=None):
    archive = name.lower() + ".zip"
    if source is None:
        url = BASE_URL + archive
        print(f"Downloading {url}", flush=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            return from_archive(name, response.read())
    # The published archives use lowercase names. Existing installations often use mixed case.
    for label in dict.fromkeys([name, name.lower(), "ogbg-mol" + name.lower(), "ogbg_mol" + name.lower()]):
        folder = source / label
        if (folder / "mapping/mol.csv.gz").is_file():
            return read_payload(folder, name)
    if (source / archive).is_file():
        return from_archive(name, (source / archive).read_bytes())
    raise FileNotFoundError(f"Expected {source / archive} or {source / name / 'mapping/mol.csv.gz'}")


def install(root, name, payload):
    verify_payload(name, payload)
    folder = root / name
    for relative, data in payload.items():
        path = folder / relative
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Refusing to replace {path}. Choose a fresh --dataset_dir.")
    if not (folder / "mapping/mol.csv.gz").exists():
        others = [folder / "raw" / "mol.csv", folder / "raw" / f"{name}.csv",
                  folder / "mapping/mol.csv", folder / "mapping" / f"{name}.csv"]
        if any(p.exists() for p in others) or (folder / "processed").exists():
            raise FileExistsError(f"{folder} already contains other data. Use a fresh --dataset_dir.")
    for relative, data in payload.items():
        path = folder / relative
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--source", type=Path, help="Folder containing OGB ZIP files or extracted datasets")
    mode.add_argument("--download", action="store_true", help="Fetch official OGB ZIP files via HTTPS")
    parser.add_argument("--dataset_dir", type=Path, default=Path(os.environ.get("DATASET_DIR", "dataset")))
    parser.add_argument("--dataset", nargs="+", choices=list(TASKS), default=list(TASKS))
    args = parser.parse_args()
    total = 0
    for name in dict.fromkeys(args.dataset):
        if args.download or args.source is not None:
            install(args.dataset_dir, name, collect(name, args.source))
        read_payload(args.dataset_dir / name, name)
        smiles, labels = read_table(args.dataset_dir, name)
        print(f"{name}: {len(smiles)} molecules, {labels.shape[1]} targets, OGB files verified")
        total += len(smiles)
    print(f"Verified {total} rows in {args.dataset_dir}")


if __name__ == "__main__":
    main()
