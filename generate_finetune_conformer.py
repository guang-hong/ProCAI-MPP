"""Generate one ETKDG/MMFF conformer per valid input row, preserving CSV indices."""

import argparse
import json
import pickle
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from tqdm import tqdm

from Utils.load_utils import dataset_args, read_table


def conformer(smiles, seed, max_attempts=5000):
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    if mol is None or not mol.GetNumAtoms():
        return None
    mol = Chem.AddHs(mol)
    try:
        if AllChem.EmbedMolecule(mol, randomSeed=seed, maxAttempts=max_attempts) < 0:
            return None
        if AllChem.MMFFOptimizeMolecule(mol) < 0:
            return None
        return torch.from_numpy(mol.GetConformer().GetPositions()).unsqueeze(0)
    except (ValueError, RuntimeError):
        return None


def generate(args):
    name = args.dataset
    smiles, _ = read_table(args.dataset_dir, name)
    rng = np.random.RandomState(args.seed)
    if args.max_attempts < 1 or args.workers < 1:
        raise ValueError("max_attempts and workers must be positive.")
    # Generate seeds in input order. Both map functions yield results in that same order.
    seeds = [int(rng.randint(0, 10000)) for _ in smiles]
    inputs = (smiles, seeds, repeat(args.max_attempts))
    if args.workers == 1:
        positions = list(tqdm(map(conformer, *inputs), total=len(smiles), desc="MMFF"))
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            positions = list(tqdm(pool.map(conformer, *inputs), total=len(smiles), desc="MMFF"))
    count = sum(p is not None for p in positions)
    if not count:
        raise ValueError("No usable MMFF conformers. Check input SMILES and RDKit.")
    output = args.dataset_dir / name / "processed"
    output.mkdir(parents=True, exist_ok=True)
    for suffix, value in [("pos3d", positions), ("pos3d_smiles", smiles)]:
        with (output / f"{name}_MMFF_{suffix}.pkl").open("wb") as stream:
            pickle.dump(value, stream, protocol=4)
    settings = dict(seed=args.seed, max_attempts=args.max_attempts, workers=args.workers, retained=count)
    (output / "conformer_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"MMFF: {count}/{len(smiles)} conformers in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    dataset_args(parser)
    parser.add_argument("--mode", choices=["MMFF"], default="MMFF")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_attempts", type=int, default=5000, help="RDKit embedding attempts per row")
    parser.add_argument("--workers", type=int, default=1, help="Parallel RDKit workers")
    generate(parser.parse_args())
