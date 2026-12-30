import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from FeatureDefine.pubchemfp import GetPubChemFPs
from Tsfm_interface import Get_MolFP


def getTraditionalFingerprintsFeature(mol: Chem.Mol):  ###~ 分子指纹提取
    fp_maccs = AllChem.GetMACCSKeysFingerprint(mol)
    fp_erg = AllChem.GetErGFingerprint(mol, fuzzIncrement=0.3, maxPath=21, minPath=1)
    fp_pubchem = GetPubChemFPs(mol)
    fp_ecfp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024)

    # print(f'maccs: {torch.tensor(fp_maccs).shape} pubchem: {torch.tensor(fp_pubcfp).shape} phaerg: {torch.tensor(fp_phaErGfp).shape}')
    fp = {
        "maccs": torch.tensor(fp_maccs, dtype=torch.float32),
        "erg": torch.tensor(fp_erg, dtype=torch.float32),
        "pubchem": torch.tensor(fp_pubchem, dtype=torch.float32),
        "ecfp": torch.tensor(fp_ecfp, dtype=torch.float32),
    }

    return fp


def getTSFMFingerprintsFeature(smiles_list, model_mol):
    return torch.tensor(Get_MolFP(smiles_list, model_mol), dtype=torch.float32).to("cpu")
