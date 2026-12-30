import os
import pickle

from rdkit import Chem
from rdkit.Chem import inchi
from tqdm import tqdm


def get_inchikey(mol):
    """把分子转成 InChIKey（唯一标识符）"""
    try:
        return inchi.MolToInchiKey(mol)
    except Exception:
        return None


def getHOMOLUMOMap(root):
    pkl_path = os.path.join(root, "homolumogap_map.pkl")
    dataset_map = {}

    # 如果文件存在，则直接加载
    if os.path.exists(pkl_path):
        print(f"检测到 {pkl_path}，正在加载...")
        with open(pkl_path, "rb") as f:
            dataset_map = pickle.load(f)
    else:
        print(f"未检测到 {pkl_path}，正在构建新映射...")
        from ogb.lsc import PCQM4Mv2Dataset

        datasetv2 = PCQM4Mv2Dataset(root=root, only_smiles=True)
        for i, data in enumerate(tqdm(datasetv2, desc="构建 HOMO-LUMO Map")):
            mol = Chem.MolFromSmiles(data[0])
            if mol is None:
                continue
            ikey = get_inchikey(mol)
            if ikey is not None and ikey not in dataset_map and data[1] is not None:
                dataset_map[ikey] = data[1]  # 每个 InChIKey 保留第一个出现的 index

        with open(pkl_path, "wb") as f:
            pickle.dump(dataset_map, f)
        print(f"映射已保存到 {pkl_path}")

    # print(f"datasetv2 中有效分子数: {len(dataset_map)}")
    return dataset_map
