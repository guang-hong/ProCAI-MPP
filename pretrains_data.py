"""Cache SMILES-Transformer and classical molecular fingerprints on CPU."""

import argparse
import pickle
from pathlib import Path

import torch
from rdkit import Chem
from tqdm import tqdm

from FeatureDefine.FingerprintsFeature import getTraditionalFingerprintsFeature, getTSFMFingerprintsFeature
from pretrain_trfm import TrfmSeq2seq
from Tsfm_interface import Get_Atom_Feature
from Utils.load_utils import FP_CACHE_KEY, dataset_args, read_table
from Utils.Smiles2token import NewDic, Token2Idx


def transformer(vocab, path):
    model = TrfmSeq2seq(len(vocab), 256, len(vocab), 4)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.eval()


@torch.no_grad()
def prepare(args):
    name = args.dataset
    smiles, _ = read_table(args.dataset_dir, name)
    model = transformer(NewDic, args.weight_dir / "trfm_12_23000.pkl")
    if args.atom_features:
        atom_model = transformer(Token2Idx, args.weight_dir / "trfm_new_ds_lr5_20_50000.pkl")
    traditional = [None] * len(smiles)
    atom_features = [None] * len(smiles)
    keep = []
    for i, smi in enumerate(tqdm(smiles, desc="Fingerprints")):
        mol = Chem.MolFromSmiles(smi) if smi else None
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        traditional[i] = getTraditionalFingerprintsFeature(mol)
        if args.atom_features:
            atom_features[i] = torch.from_numpy(Get_Atom_Feature(smi, atom_model))
        keep.append(i)
    if not keep:
        raise ValueError("No valid SMILES. Check CSV column order.")
    sequence = torch.zeros(len(smiles), 1024)
    sequence[keep] = getTSFMFingerprintsFeature([smiles[i] for i in keep], model)
    output = args.dataset_dir / name / "processed"
    output.mkdir(parents=True, exist_ok=True)
    caches = {"traditional_fp": traditional, FP_CACHE_KEY: sequence, "fp_smiles": smiles}
    if args.atom_features:
        caches["tsfm_atom_fea"] = atom_features
    for key, value in caches.items():
        with (output / f"{name}_{key}.pkl").open("wb") as stream:
            pickle.dump(value, stream, protocol=4)
    print(f"Fingerprints: {len(keep)}/{len(smiles)} molecules in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    dataset_args(parser)
    parser.add_argument("--weight_dir", type=Path, default=Path("model_weight"))
    parser.add_argument("--atom_features", action="store_true", help="Also cache optional atom features.")
    prepare(parser.parse_args())
