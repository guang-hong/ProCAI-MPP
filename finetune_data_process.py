"""Join fingerprints, conformers and labels by row and export the scaffold split."""

import argparse
import json
import pickle

import numpy as np
import torch
from rdkit import Chem
from tqdm import tqdm

from finetune.loader import mol_to_graph_data_obj_simple
from finetune.splitters import scaffold_split
from Utils.load_utils import FP_CACHE_KEY, dataset_args, input_path, read_table, table_digest

FP_KEYS = ("maccs", "erg", "pubchem", "ecfp")


def process_dataset(args):
    name = args.dataset
    smiles, labels = read_table(args.dataset_dir, name)
    folder = args.dataset_dir / name / "processed"

    def read_cache(key):
        path = folder / f"{name}_{key}.pkl"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing. Run pretrains_data.py and generate_finetune_conformer.py first."
            )
        with path.open("rb") as stream:
            data = pickle.load(stream)
        if len(data) != len(smiles):
            raise ValueError(f"Regenerate {path} after changing the input CSV.")
        return data

    if smiles != read_cache("fp_smiles") or smiles != read_cache("MMFF_pos3d_smiles"):
        raise ValueError("SMILES row order changed. Rebuild both feature caches.")
    traditional = read_cache("traditional_fp")
    sequence = read_cache(FP_CACHE_KEY)
    positions = read_cache("MMFF_pos3d")
    graphs = []
    skipped = []
    for i, smi in enumerate(tqdm(smiles, desc="Molecular graphs")):
        if traditional[i] is None or positions[i] is None or not np.isfinite(labels[i]).any():
            skipped.append(i)
            continue
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        graph = mol_to_graph_data_obj_simple(mol, positions[i][0].float(), with_no_bond=True)
        if graph is None:
            skipped.append(i)
            continue
        graph.id = torch.tensor([i])
        graph.smiles = smi
        graph.y = torch.tensor(labels[i]).view(1, -1)
        graph.fingerprint = torch.cat([sequence[i]] + [traditional[i][k] for k in FP_KEYS]).view(1, -1)
        if graph.fingerprint.size(1) != 3537 or graph.edge_attr.size(1) != 21:
            raise ValueError(f"Unexpected feature dimensions for row {i}. Check dependency versions.")
        graphs.append(graph)
    partitions = scaffold_split([g.smiles for g in graphs])
    row_ids = {key: [graphs[i].id.item() for i in indices] for key, indices in partitions.items()}
    split = {"dataset": name, "index": "zero-based CSV data row", **row_ids, "skipped": skipped}
    split["table_sha256"] = table_digest(input_path(args.dataset_dir, name))
    cache = {"features": FP_CACHE_KEY, "table_sha256": split["table_sha256"], "graphs": graphs}
    settings = folder / "conformer_settings.json"
    if settings.is_file():
        cache["conformers"] = json.loads(settings.read_text(encoding="utf-8"))
    torch.save(cache, folder / "procai_graphs.pt")
    (folder / "scaffold_split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    print(
        f"{name}: {len(graphs)} graphs, {len(skipped)} skipped. Split sizes:",
        {key: len(indices) for key, indices in partitions.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    dataset_args(parser)
    process_dataset(parser.parse_args())
