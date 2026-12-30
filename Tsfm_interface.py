import numpy as np
import torch
from rdkit import Chem

from Utils.Smiles2token import get_array, smi_tokenizer, split


def Get_Atom_Feature(smi, model_atom):
    """
    :param smi: 单个SMILES串
    :param model_atom: 针对 全原子级别 mask 预测任务训练的 Transformer
    :return: SMILES串中所有原子的特征，按照SMILES串中出现的顺序 shape = (len(atom_list), 256)
    """
    tokens, positions = smi_tokenizer(smi, max_len=None, padding=False, return_atom_positions=True)
    features = model_atom.encode_one_all(torch.tensor(tokens, dtype=torch.long)).squeeze(1)
    # RDKit appends new hydrogens after the original atoms. They have no SMILES token.
    mol = Chem.AddHs(Chem.MolFromSmiles(smi.strip()))
    result = np.zeros((mol.GetNumAtoms(), features.shape[1]), dtype=np.float32)
    result[: len(positions)] = features[positions]
    return result


def Get_MolFP(smiles, model_mol):
    """
    :param smiles: smiles列表，长度为N
    :param model_mol: 针对 SMILES token 序列训练的 Transformer
    :return: 分子特征，形状为 [N, 1024]
    """
    x_split = [split(sm.strip()) for sm in smiles]
    xid, xseg = get_array(x_split)
    X = model_mol.encode(torch.t(xid))
    return X
