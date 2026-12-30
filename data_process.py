import argparse
import json
import multiprocessing
import os
import random
from contextlib import nullcontext
from functools import partial
from multiprocessing import Pool, cpu_count

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch_geometric.data import Data
from tqdm import tqdm

from Utils.MolWithNotBondFeature import (
    build_fg_mask,
    get_atoms,
    get_atoms_type,
    get_bond_feature,
    get_functional_group_matches,
    get_node_feature,
    get_static_atom_dim,
)
from Utils.pcqm import get_inchikey, getHOMOLUMOMap

# 全局变量，用于子进程
worker_homo_lumo_map = None


def init_worker(homo_lumo_map=None):
    """初始化每个工作进程，只调用一次"""
    global worker_homo_lumo_map
    worker_homo_lumo_map = homo_lumo_map
    if homo_lumo_map is None:
        return
    print(f"进程 {os.getpid()} 初始化完成，map大小: {len(homo_lumo_map)} 条目")


def check_molecule(mol, max_degree=5, max_atom_num=102, min_atom_num=2):
    if mol is None:
        return False
    num_atoms = mol.GetNumAtoms()
    if num_atoms > max_atom_num or num_atoms < min_atom_num:
        return False
    if mol.GetNumBonds() == 0:
        return False
    for atom in mol.GetAtoms():
        if not 1 <= atom.GetAtomicNum() <= 118 or atom.GetDegree() > max_degree:
            return False
    return True


def process_single_molecule(mol, with_gap=False, with_no_bond=False):
    """
    worker 不返回 torch.Tensor，不返回 Data，不返回 RDKit mol
       只返回纯 Python dict + numpy → 适合多进程
    """

    if not check_molecule(mol):
        return None
    homo_lumo_gap = 0
    if with_gap:
        ikey = get_inchikey(mol)
        homo_lumo_gap = worker_homo_lumo_map.get(ikey) if ikey else None
        if homo_lumo_gap is None:
            return None
        elif np.isnan(homo_lumo_gap) or np.isinf(homo_lumo_gap):
            # 可以记录日志
            # print(f"跳过无效gap分子: {Chem.MolToSmiles(mol)[:30]}, gap={homo_lumo_gap}")
            return None
    bond_res = get_bond_feature(mol, with_no_bond=with_no_bond)
    if bond_res is None:
        return None
    edge_index = bond_res["edge_index"]
    edge_feature = bond_res["edge_feature"]
    coor = bond_res["coor"]
    edge_id = bond_res["edge_id"]
    bond_index = bond_res["bond_index"]
    bond_feature = bond_res["bond_feature"]
    bond_types = bond_res["bond_types"]
    atom_feature = get_node_feature(mol)
    static_atom_feat, dynamic_atom_feat = np.split(atom_feature, [get_static_atom_dim()], axis=1)

    atom_types = get_atoms_type(mol)

    atoms = get_atoms(mol)
    smiles = Chem.MolToSmiles(mol)

    # ================= 提取 MAM 节点级标签 =================
    y_element = []
    y_hybrid = []
    y_chiral = []

    # 定义映射字典，将 RDKit 枚举转为整数
    hyb_map = {
        Chem.rdchem.HybridizationType.S: 1,
        Chem.rdchem.HybridizationType.SP: 2,
        Chem.rdchem.HybridizationType.SP2: 3,
        Chem.rdchem.HybridizationType.SP3: 4,
        Chem.rdchem.HybridizationType.SP3D: 5,
        Chem.rdchem.HybridizationType.SP3D2: 6,
    }

    # 2. 手性映射字典 (补全了平面正方形和八面体等少见手性)
    chi_map = {
        Chem.rdchem.ChiralType.CHI_UNSPECIFIED: 0,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW: 1,
        Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW: 2,
        Chem.rdchem.ChiralType.CHI_SQUAREPLANAR: 3,
        Chem.rdchem.ChiralType.CHI_OCTAHEDRAL: 4,
    }

    for atom in mol.GetAtoms():
        # Cross-entropy with 118 logits accepts targets 0 through 117.
        y_element.append(atom.GetAtomicNum() - 1)
        y_hybrid.append(hyb_map.get(atom.GetHybridization(), 0))
        y_chiral.append(chi_map.get(atom.GetChiralTag(), 0))

    # ================= 计算图级宏观理化性质 =================
    try:
        logp = Descriptors.MolLogP(mol)
        tpsa = Descriptors.TPSA(mol)
        qed = Descriptors.qed(mol)
        rings = rdMolDescriptors.CalcNumRings(mol)
        physchem = [logp, tpsa, qed, float(rings)]
    except Exception:
        print("Physchem Err SMILES: ", smiles)
        physchem = [np.nan, np.nan, np.nan, np.nan]  # 容错处理

    # ================= 计算骨架 SMILES =================
    # 注意：这里只存 SMILES 字符串，不存 ID！因为多进程下维护全局字典很麻烦。
    # 类别 ID 的映射我们放在后续的 Dataset 层做。
    try:
        core = MurckoScaffold.GetScaffoldForMol(mol)
        scaffold_smi = Chem.MolToSmiles(core)
    except Exception:
        scaffold_smi = "[Other]"

    fg_mask = build_fg_mask(mol, get_functional_group_matches(mol))

    return dict(
        x=atom_feature,
        static_x=static_atom_feat,
        dynamic_x=dynamic_atom_feat,
        edge_index=edge_index,
        edge_attr=edge_feature,
        edge_id=edge_id,
        bond_index=bond_index,
        bond_attr=bond_feature,
        z=atoms,
        pos=coor,
        num_atoms=int(atom_types.shape[0]),
        num_bonds=int(bond_types.shape[0]),
        atom_type=atom_types,
        bond_type=bond_types,
        smiles=smiles,
        homo_lumo_gap=homo_lumo_gap,
        fg_mask=fg_mask,
        y_element=np.array(y_element, dtype=np.int64),
        y_hybrid=np.array(y_hybrid, dtype=np.int64),
        y_chiral=np.array(y_chiral, dtype=np.int64),
        y_physchem=np.array(physchem, dtype=np.float32),
        scaffold_smiles=scaffold_smi,  # 存字符串
    )


class MoleculeData(Data):
    """PyG does not offset attributes ending in _idx when batching graphs."""

    def __inc__(self, key, value, *args, **kwargs):
        if key == "mask_idx":
            return self.num_nodes
        return super().__inc__(key, value, *args, **kwargs)


def dict_to_data(d):
    """在主进程把 dict 转为 Data（避免多进程传 Data）"""
    return MoleculeData(
        x=torch.tensor(d["x"], dtype=torch.float32),
        static_x=torch.tensor(d["static_x"], dtype=torch.float32),
        dynamic_x=torch.tensor(d["dynamic_x"], dtype=torch.float32),
        edge_index=torch.tensor(d["edge_index"], dtype=torch.long),
        edge_attr=torch.tensor(d["edge_attr"], dtype=torch.float32),
        edge_id=torch.tensor(d["edge_id"], dtype=torch.long),
        z=torch.tensor(d["z"], dtype=torch.float32),
        pos=torch.tensor(d["pos"], dtype=torch.float32),
        num_atoms=d["num_atoms"],
        num_bonds=d["num_bonds"],
        atom_type=torch.tensor(d["atom_type"], dtype=torch.long),
        bond_type=torch.tensor(d["bond_type"], dtype=torch.long),
        bond_index=torch.tensor(d["bond_index"], dtype=torch.long),
        bond_attr=torch.tensor(d["bond_attr"], dtype=torch.float32),
        smiles=d["smiles"],
        homo_lumo_gap=d["homo_lumo_gap"],
        fg_mask=torch.tensor(d["fg_mask"], dtype=torch.float32),
        y_element=torch.tensor(d["y_element"], dtype=torch.long),
        y_hybrid=torch.tensor(d["y_hybrid"], dtype=torch.long),
        y_chiral=torch.tensor(d["y_chiral"], dtype=torch.long),
        y_physchem=torch.tensor(d["y_physchem"], dtype=torch.float),
        scaffold_smiles=d["scaffold_smiles"],  # PyG Data 支持直接存字符串属性
    )


def process_dataset(
    dataset_root, dataset_name, with_gap, with_no_bond, chunk_size=2000, cpu_num=None, train_ratio=0.7
):
    if cpu_num is None or cpu_num <= 0:
        cpu_num = cpu_count()

    dataset_file = f"{dataset_name}.sdf"
    processed_dir = os.path.join(dataset_root, "processed")
    dataset_path = os.path.join(dataset_root, "raw", dataset_file)
    os.makedirs(processed_dir, exist_ok=True)

    supplier = Chem.SDMolSupplier(dataset_path, removeHs=False)

    train_buffer, test_buffer = [], []
    train_index, test_index = [], []
    train_file_id, test_file_id = 0, 0

    print(f"使用 {cpu_num} 个 CPU 进行并行处理")
    process_func = partial(process_single_molecule, with_gap=with_gap, with_no_bond=with_no_bond)
    homo_lumo_map = None
    if with_gap:
        homo_lumo_map = getHOMOLUMOMap(dataset_root)
        dataset_name = dataset_name + "-with-gap"
    if with_no_bond:
        dataset_name = dataset_name + "-with-no-bond-v2"
    files = []
    if cpu_num == 1:
        init_worker(homo_lumo_map)
    context = (
        nullcontext()
        if cpu_num == 1
        else Pool(processes=cpu_num, initializer=init_worker, initargs=(homo_lumo_map,))
    )
    with context as pool:
        molecules = map(process_func, supplier) if pool is None else pool.imap(process_func, supplier)
        for d in tqdm(molecules, desc="Processing molecules"):
            if d is None:
                continue

            target_buffer = train_buffer if random.random() < train_ratio else test_buffer
            target_buffer.append(d)

            if len(train_buffer) >= chunk_size:
                file_path = os.path.join(processed_dir, f"{dataset_name}_train_chunk_{train_file_id}.pt")
                torch.save(train_buffer, file_path)
                train_index.append(os.path.basename(file_path))
                train_buffer = []
                train_file_id += 1
                files.append(file_path)

            if len(test_buffer) >= chunk_size:
                file_path = os.path.join(processed_dir, f"{dataset_name}_test_chunk_{test_file_id}.pt")
                torch.save(test_buffer, file_path)
                test_index.append(os.path.basename(file_path))
                test_buffer = []
                test_file_id += 1
                files.append(file_path)

    # 处理剩余
    if train_buffer:
        file_path = os.path.join(processed_dir, f"{dataset_name}_train_chunk_{train_file_id}.pt")
        torch.save(train_buffer, file_path)
        train_index.append(os.path.basename(file_path))
        files.append(file_path)

    if test_buffer:
        file_path = os.path.join(processed_dir, f"{dataset_name}_test_chunk_{test_file_id}.pt")
        torch.save(test_buffer, file_path)
        test_index.append(os.path.basename(file_path))
        files.append(file_path)

    if not train_index or not test_index:
        raise ValueError("Training or held-out split is empty. Check SDF, GAP mapping and sample count.")
    with open(os.path.join(processed_dir, f"{dataset_name}_train_chunk_index.json"), "w") as f:
        json.dump(train_index, f, indent=2)

    with open(os.path.join(processed_dir, f"{dataset_name}_test_chunk_index.json"), "w") as f:
        json.dump(test_index, f, indent=2)

    print(f"\n数据处理完成：训练集 {len(train_index)} 块，测试集 {len(test_index)} 块")
    print(f"保存的文件：{files}")


if __name__ == "__main__":
    try:
        multiprocessing.set_start_method("fork", force=True)  # Linux 优先
    except Exception:
        multiprocessing.set_start_method("spawn", force=True)  # Windows fallback

    parser = argparse.ArgumentParser(description="Large Molecule Dataset Preprocessing")
    parser.add_argument("--dataset_root", type=str, default="dataset/pcqm4m")
    parser.add_argument("--dataset_name", type=str, default="pcqm4m-v2-train")
    parser.add_argument("--chunk_size", type=int, default=10000)
    parser.add_argument("--cpu_num", type=int, default=1)
    parser.add_argument("--with_gap", default=False, action="store_true")
    parser.add_argument("--with_no_bond", default=False, action="store_true")
    parser.add_argument("--seed", type=int, default=5, help="Seed for the internal 70/30 chunk split")
    args = parser.parse_args()
    random.seed(args.seed)

    process_dataset(
        dataset_root=args.dataset_root,
        dataset_name=args.dataset_name,
        with_gap=args.with_gap,
        with_no_bond=args.with_no_bond,
        chunk_size=args.chunk_size,
        cpu_num=args.cpu_num,
    )
