import json
import os
import random

import torch
import torch.distributed as dist
from torch.utils.data import IterableDataset

from data_process import dict_to_data


class MaskAtomTransform(object):
    def __init__(self, mask_ratio=0.15, mask_token_val=0.0):
        self.mask_ratio = mask_ratio
        self.mask_token_val = mask_token_val

    def __call__(self, data):
        num_nodes = data.num_nodes
        num_mask = int(num_nodes * self.mask_ratio)

        if num_mask == 0:
            data.mask_idx = torch.tensor([], dtype=torch.long)
            return data

        # 随机采样 mask 索引
        perm = torch.randperm(num_nodes)
        mask_idx = perm[:num_mask]
        data.mask_idx = mask_idx

        # 遮盖输入特征！防止模型作弊
        # 假设 data.x 的第一维是 one-hot 或连续特征，将其置为 mask_token_val
        data.x[mask_idx] = self.mask_token_val

        return data


class MoleculeIterableDataset(IterableDataset):
    def __init__(
        self,
        data_root,
        dataset_name,
        scaffold_vocab_path="scaffold_vocab",
        split="train",
        with_gap=False,
        with_no_bond=False,
        transform=None,
    ):
        super().__init__()

        # 1. 构建文件列表
        if with_gap:
            dataset_name = f"{dataset_name}-with-gap"
        if with_no_bond:
            dataset_name = f"{dataset_name}-with-no-bond-v2"

        self.processed_dir = os.path.join(data_root, "processed")
        index_file = os.path.join(self.processed_dir, f"{dataset_name}_{split}_chunk_index.json")

        scaffold_vocab_path = os.path.join(self.processed_dir, f"{dataset_name}_{scaffold_vocab_path}.json")

        with open(index_file, "r") as f:
            self.file_list = json.load(f)

        self.transform = transform

        # ================= 加载骨架词典 =================
        if scaffold_vocab_path and os.path.exists(scaffold_vocab_path):
            with open(scaffold_vocab_path, "r") as f:
                self.scaffold_vocab = json.load(f)
            print(f"Loaded scaffold vocab with {len(self.scaffold_vocab)} classes.")
        else:
            # 如果没有提供词典文件，默认所有骨架都是 0 ([Other])
            print("[Warning] scaffold_vocab_path not provided. All scaffolds will be mapped to 0.")
            self.scaffold_vocab = {"[Other]": 0}

    def _get_worker_shard_info(self):
        """获取当前 DataLoader worker 和 DDP 分布式训练的切片信息"""
        # DataLoader worker 信息
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            worker_id = 0
            num_workers = 1
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers

        # DDP 分布式训练信息
        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            rank = 0
            world_size = 1

        return worker_id, num_workers, rank, world_size

    def __iter__(self):
        worker_id, num_workers, rank, world_size = self._get_worker_shard_info()

        # ================= 1. 文件级 Shuffle =================
        # 每个 epoch 开始时，打乱 chunk 文件的顺序
        file_list = self.file_list.copy()
        # All workers must see the same order before sharding.
        if num_workers * world_size == 1:
            random.shuffle(file_list)

        # ================= 2. 计算当前 Worker/GPU 的专属分片 =================
        # 总进程数 = 显卡数(world_size) * 每张卡的worker数(num_workers)
        total_workers = world_size * num_workers
        # 当前进程的全局唯一 ID
        global_worker_id = rank * num_workers + worker_id

        # 核心分片逻辑：步长为 total_workers，从 global_worker_id 开始取
        # 确保每个文件只被一个 worker 处理，绝不重复！
        shard_files = file_list[global_worker_id::total_workers]

        # ================= 3. 遍历分片后的文件 =================
        for file_path in shard_files:
            # 加载当前 chunk (包含 chunk_size 个分子)
            file_path = os.path.join(self.processed_dir, os.path.basename(file_path))
            dict_list = torch.load(file_path)

            # ================= 4. Chunk 内部 Shuffle =================
            # 打乱当前 chunk 内的分子顺序，打破数据连续性
            random.shuffle(dict_list)

            for d in dict_list:
                # 转换为 PyG Data 对象
                data = dict_to_data(d)

                # ================= 映射 y_scaffold =================
                smi = data.scaffold_smiles
                # 如果词典里没有这个骨架，就映射为 0 (代表 [Other])
                scaffold_id = self.scaffold_vocab.get(smi, 0)
                data.y_scaffold = torch.tensor(scaffold_id, dtype=torch.long)

                # ================= 5. 应用 Transform =================
                # 在这里执行动态 Masking
                if self.transform is not None:
                    data = self.transform(data)

                yield data
