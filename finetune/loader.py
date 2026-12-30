"""Graph construction for the downstream MoleculeNet datasets."""

import numpy as np
import torch
from torch_geometric.data import Data

from Utils.MolWithNotBondFeature import (
    build_fg_mask,
    get_atoms,
    get_bond_feature,
    get_functional_group_matches,
    get_node_feature,
    get_static_atom_dim,
)


def toTensor(data, dtype: torch.dtype):
    if not isinstance(data, torch.Tensor):
        data = torch.tensor(data, dtype=dtype)
    return data.to(dtype)


def mol_to_graph_data_obj_simple(mol, coor, with_no_bond=True, hierarchical=False):
    """
    Converts rdkit mol object to graph Data object required by the pytorch
    geometric package. NB: Uses simplified atom and bond features, and represent
    as indices
    :param mol: rdkit mol object
    :return: graph data object with the attributes: x, edge_index, edge_attr
    """
    if not mol.GetNumBonds():
        return None
    data = Data()
    ### 通用特征

    # 获取节点特征
    node_feature = get_node_feature(mol)
    static_atom_feat, dynamic_atom_feat = np.split(node_feature, [get_static_atom_dim()], axis=1)
    atoms = get_atoms(mol)
    fg_mask = build_fg_mask(mol, get_functional_group_matches(mol))
    # 获取边特征
    bond_res = get_bond_feature(mol, coor, with_no_bond=with_no_bond)
    if bond_res is None:
        return None
    edge_index = bond_res["edge_index"]
    edge_feature = bond_res["edge_feature"]
    coor = bond_res["coor"]
    edge_id = bond_res["edge_id"]
    bond_index = bond_res["bond_index"]
    bond_feature = bond_res["bond_feature"]

    data.x = toTensor(node_feature, torch.float32)
    data.static_x = toTensor(static_atom_feat, torch.float32)
    data.dynamic_x = toTensor(dynamic_atom_feat, torch.float32)
    data.fg_mask = toTensor(fg_mask, torch.float32)
    data.atoms = toTensor(atoms, torch.long)
    data.edge_attr = toTensor(edge_feature, torch.float32)
    data.edge_index = toTensor(edge_index, torch.long)
    data.bond_attr = toTensor(bond_feature, torch.float32)
    data.bond_index = toTensor(bond_index, torch.long)
    data.pos = toTensor(coor, torch.float32)
    data.edge_id = torch.as_tensor(edge_id, dtype=torch.long)

    return data
