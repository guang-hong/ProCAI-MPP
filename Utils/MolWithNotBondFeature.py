import numpy as np
from jarvis.core.specie import get_node_attributes as get_static_node_attributes
from rdkit import Chem
from rdkit.Chem import AllChem

allowable_features = {
    "possible_atomic_num_list": list(range(1, 119)),
    "possible_chirality_list": [
        "CHI_UNSPECIFIED",
        "CHI_TETRAHEDRAL_CW",
        "CHI_TETRAHEDRAL_CCW",
        "CHI_OTHER",
    ],
    "possible_degree_list": [0, 1, 2, 3, 4, 5],
    "possible_formal_charge_list": [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5],
    "possible_numH_list": [0, 1, 2, 3, 4, 5, 6, 7, 8],
    "possible_number_radical_e_list": [0, 1, 2, 3, 4],
    "possible_hybridization_list": [
        Chem.rdchem.HybridizationType.S,
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
        Chem.rdchem.HybridizationType.UNSPECIFIED,
    ],
    "possible_is_aromatic_list": [None, False, True],
    "possible_is_in_ring_list": [None, False, True],
    "possible_bond_type_list": [
        "SINGLE",
        "DOUBLE",
        "TRIPLE",
        "AROMATIC",
    ],  ###@增加两个键类型（模体、图）此处不赋值
    "possible_bond_stereo_list": [
        "STEREONONE",
        "STEREOZ",
        "STEREOE",
        "STEREOCIS",
        "STEREOTRANS",
        "STEREOANY",
        "STEREOATROPCCW",
        "STEREOATROPCW",
    ],
    "possible_is_conjugated_list": [None, False, True],
}


def get_functional_group_matches(mol):
    """
    获取分子中功能基团的匹配原子索引
    """
    # 氢键供体
    hydrogen_donor = Chem.MolFromSmarts("[$([N;!H0;v3,v4&+1]),$([O,S;H1;+0]),n&H1&+0]")
    # 氢键受体
    hydrogen_acceptor = Chem.MolFromSmarts(
        "[$([O,S;H1;v2;!$(*-*=[O,N,P,S])]),$([O,S;H0;v2]),$([O,S;-]),$([N;v3;!$(N-*=[O,N,P,S])]),"
        "n&H0&+0,$([o,s;+0;!$([o,s]:n);!$([o,s]:c:n)])]"
    )
    # 酸性基团
    acidic = Chem.MolFromSmarts("[$([C,S](=[O,S,P])-[O;H1,-1])]")
    # 碱性基团
    basic = Chem.MolFromSmarts(
        "[#7;+,$([N;H2&+0][$([C,a]);!$([C,a](=O))]),$([N;H1&+0]([$([C,a]);!$([C,a](=O))])[$([C,a]);"
        "!$([C,a](=O))]),$([N;H0&+0]([C;!$(C(=O))])([C;!$(C(=O))])[C;!$(C(=O))])]"
    )

    # 获取匹配的原子索引
    hydrogen_donor_match = set(sum(mol.GetSubstructMatches(hydrogen_donor), ()))
    hydrogen_acceptor_match = set(sum(mol.GetSubstructMatches(hydrogen_acceptor), ()))
    acidic_match = set(sum(mol.GetSubstructMatches(acidic), ()))
    basic_match = set(sum(mol.GetSubstructMatches(basic), ()))

    return {
        "hydrogen_donor": hydrogen_donor_match,
        "hydrogen_acceptor": hydrogen_acceptor_match,
        "acidic": acidic_match,
        "basic": basic_match,
    }


def build_fg_mask(mol, functional_group_matches):
    FG_ORDER = ["hydrogen_donor", "hydrogen_acceptor", "acidic", "basic"]
    """→ [N, K=4] float32，每个原子标记属于哪几类功能基团"""
    N = mol.GetNumAtoms()
    mask = np.zeros((N, len(FG_ORDER)), dtype=np.float32)
    for k, name in enumerate(FG_ORDER):
        for idx in functional_group_matches[name]:
            mask[idx, k] = 1.0
    return mask


def safe_index(values, value):
    """Return the feature index. The final category handles unknown values."""
    try:
        return values.index(value)
    except ValueError:
        return len(values) - 1


def get_onehot(feature_list, value):
    idx = safe_index(feature_list, value)
    one_hot = [0] * len(feature_list)
    if 0 <= idx < len(feature_list):
        one_hot[idx] = 1
    return one_hot


def calculate_dis(A, B):
    AB = B - A
    dis = np.linalg.norm(AB)
    return dis


def bond_length_approximation(bond_type):
    """Original type-dependent proxy. Distances from the conformer are encoded separately."""
    bond_length_dict = {"SINGLE": 1.0, "DOUBLE": 1.4, "TRIPLE": 1.8, "AROMATIC": 1.5}
    return bond_length_dict.get(str(bond_type), 1.0)


def encode_bond_15(bond):
    # 7+4+2+2 = 15 + 6 = 21
    bond_dir = [0] * 7
    bond_dir[bond.GetBondDir()] = 1

    # Casting bond order 1.5 to int would collapse aromatic bonds into single bonds.
    kind = str(bond.GetBondType())
    bond_type = [int(kind == key) for key in allowable_features["possible_bond_type_list"]]

    bond_length = bond_length_approximation(bond.GetBondType())

    in_ring = [0, 0]
    in_ring[int(bond.IsInRing())] = 1

    edge_encode = bond_dir + bond_type + [bond_length, bond_length**2] + in_ring

    return edge_encode


def non_bonded(charge_list, i, j, dis):
    # @ 电荷相关特征
    q_i = [charge_list[i]]
    q_j = [charge_list[j]]
    q_ij = [charge_list[i] * charge_list[j]]
    dis = dis + 1e-6
    # @ 距离相关特征
    dis_1 = [np.clip(1 / dis, 0, 100.0)]  # @ 对应静电相互作用
    dis_2 = [np.clip(1 / (dis**6), 0, 100.0)]  # @ 对应吸引项：范德华力（分散力）
    dis_3 = [np.clip(1 / (dis**12), 0, 100.0)]  # @ 对应排斥项：泡利不相容原理导致的排斥
    # @ **即^

    return q_i + q_j + q_ij + dis_1 + dis_2 + dis_3


def get_dynamic_node_attributes(atom, functional_group_matches):
    """
    将rdkit原子对象转换为one-hot编码的特征列表
    :param atom: rdkit原子对象
    :param allowable_features: 允许的特征字典
    :return: 拼接后的one-hot编码向量
    """
    atom_idx = atom.GetIdx()

    # 获取功能基团标志
    is_hydrogen_acceptor = 1 if atom_idx in functional_group_matches["hydrogen_acceptor"] else 0
    is_hydrogen_donor = 1 if atom_idx in functional_group_matches["hydrogen_donor"] else 0
    is_acidic = 1 if atom_idx in functional_group_matches["acidic"] else 0
    is_basic = 1 if atom_idx in functional_group_matches["basic"] else 0

    atom_feature = (
        get_onehot(allowable_features["possible_atomic_num_list"], atom.GetAtomicNum())
        + get_onehot(allowable_features["possible_chirality_list"], str(atom.GetChiralTag()))
        + get_onehot(allowable_features["possible_degree_list"], atom.GetTotalDegree())
        + get_onehot(allowable_features["possible_formal_charge_list"], atom.GetFormalCharge())
        + get_onehot(allowable_features["possible_numH_list"], atom.GetTotalNumHs())
        + get_onehot(allowable_features["possible_number_radical_e_list"], atom.GetNumRadicalElectrons())
        + get_onehot(allowable_features["possible_hybridization_list"], atom.GetHybridization())
        + get_onehot(allowable_features["possible_is_aromatic_list"], atom.GetIsAromatic())
        + get_onehot(allowable_features["possible_is_in_ring_list"], atom.IsInRing())
        + [is_hydrogen_acceptor, is_hydrogen_donor, is_acidic, is_basic]
    )
    return atom_feature


def get_node_feature(mol: Chem.Mol, atom_features="cgcnn"):
    """
    :param mol:
    :param atom_features:
    :return: 静态特征 + 动态特征
    """
    static_node_feature = get_static_node_feature(mol, atom_features)
    dynamic_node_feature = get_dynamic_node_feature(mol)

    feature = np.append(static_node_feature, dynamic_node_feature, -1)
    return feature


def get_static_node_feature(mol: Chem.Mol, atom_features="cgcnn"):
    feature = []
    for atom in mol.GetAtoms():
        feature.append(get_static_node_attributes(atom.GetSymbol(), atom_features))
    feature = np.array(feature)
    return feature


def get_dynamic_node_feature(mol: Chem.Mol):
    feature = []
    functional_group_matches = get_functional_group_matches(mol)
    for atom in mol.GetAtoms():
        feature.append(get_dynamic_node_attributes(atom, functional_group_matches))
    feature = np.array(feature)
    return feature


def get_bond_feature(mol: Chem.Mol, coor=None, with_no_bond=False):
    edge_index = []
    edge_features_list = []
    edge_id, atom_charges = [], []
    edge_types = []
    num_bonds = 0
    AllChem.ComputeGasteigerCharges(mol)
    for i, atom in enumerate(mol.GetAtoms()):
        atom_charges.append(float(atom.GetProp("_GasteigerCharge")))
    coor = mol.GetConformer(0).GetPositions() if coor is None else coor
    for i_bond, bond in enumerate(mol.GetBonds()):
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        coor_i = np.array(coor[i])
        coor_j = np.array(coor[j])
        s_d_dis = calculate_dis(coor_i, coor_j)

        edge_feature = encode_bond_15(bond)
        edge_index.append((i, j))
        edge_index.append((j, i))
        if with_no_bond:
            edge_features_list.append(edge_feature + non_bonded(atom_charges, i, j, s_d_dis))
            edge_features_list.append(edge_feature + non_bonded(atom_charges, j, i, s_d_dis))
        else:
            edge_features_list.append(edge_feature)
            edge_features_list.append(edge_feature)
        bond_type = edge_feature[7:11]
        edge_types.append(bond_type)
        edge_types.append(bond_type)
        edge_id.append([1])
        edge_id.append([1])
        num_bonds = i_bond + 1
    bond_index = edge_index
    bond_types = edge_types
    bond_features_list = edge_features_list

    edge_index = np.array(edge_index).T
    bond_index = np.array(bond_index).T
    edge_feature = np.array(edge_features_list)
    bond_feature = np.array(bond_features_list)
    coor = np.array(coor)
    if (
        np.isnan(edge_feature).any()
        or np.isinf(edge_feature).any()
        or np.isnan(coor).any()
        or np.isinf(coor).any()
    ):
        return None
    edge_id = np.array(edge_id)
    edge_types = np.array(edge_types)
    bond_types = np.array(bond_types)
    # print(edge_attr.shape, Chem.MolToSmiles(mol))

    return {
        "edge_index": edge_index,
        "edge_feature": edge_feature,
        "coor": coor,
        "edge_id": edge_id,
        "edge_types": edge_types,
        "num_bonds": num_bonds,
        "bond_index": bond_index,
        "bond_types": bond_types,
        "bond_feature": bond_feature,
    }


def get_atoms_type(mol: Chem.Mol):
    atom_types_hot = []
    for atom in mol.GetAtoms():
        atom_hot = np.zeros(len(allowable_features["possible_atomic_num_list"]))
        atom_type = safe_index(allowable_features["possible_atomic_num_list"], atom.GetAtomicNum())
        atom_hot[atom_type] = 1
        atom_types_hot.append(atom_hot)
    return np.array(atom_types_hot)


def get_atoms(mol: Chem.Mol):
    atoms = []
    for atom in mol.GetAtoms():
        atoms.append(atom.GetAtomicNum())
    return np.array(atoms)


def get_static_atom_dim():
    return 92


def get_dynamic_atom_dim():
    return 170


def get_atom_dim():
    return get_static_atom_dim() + get_dynamic_atom_dim()


def get_bond_dim(with_no_bond):
    bond_dim = 15
    return bond_dim if not with_no_bond else bond_dim + 6
