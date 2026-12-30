import argparse
import json
import os
from collections import Counter

import torch
from tqdm import tqdm


def build_scaffold_vocab(
    processed_dir,
    dataset_name,
    top_k=1000,
    output_file="scaffold_vocab.json",
    with_gap=True,
    with_no_bond=True,
):
    processed_dir = os.path.join(processed_dir, "processed")
    # 加载 chunk 索引
    if with_gap:
        dataset_name = dataset_name + "-with-gap"
    if with_no_bond:
        dataset_name = dataset_name + "-with-no-bond-v2"
    index_file = os.path.join(processed_dir, f"{dataset_name}_train_chunk_index.json")
    output_file = os.path.join(processed_dir, f"{dataset_name}_{output_file}")
    with open(index_file, "r") as f:
        file_list = json.load(f)

    scaffold_counts = Counter()

    print("Counting scaffolds from processed chunks...")
    for file_path in tqdm(file_list):
        dict_list = torch.load(os.path.join(processed_dir, os.path.basename(file_path)), map_location="cpu")
        for d in dict_list:
            smi = d.get("scaffold_smiles", "[Other]")
            scaffold_counts[smi] += 1

    print(f"Found {len(scaffold_counts)} unique scaffolds.")

    # 构建词典：0 留给 [Other] 和 未见过的骨架
    vocab = {"[Other]": 0}

    # 取出现频率最高的 Top-K 骨架
    most_common = scaffold_counts.most_common(top_k)
    for i, (smi, count) in enumerate(most_common):
        if smi != "[Other]":
            vocab[smi] = len(vocab)  # 从 1 开始分配 ID

    # 保存
    with open(output_file, "w") as f:
        json.dump(vocab, f, indent=2)

    print(f"Saved scaffold vocab ({len(vocab)} classes) to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Large Molecule Dataset build scaffold vocab")
    parser.add_argument("--dataset_root", type=str, default="dataset/pcqm4m")
    parser.add_argument("--dataset_name", type=str, default="pcqm4m-v2-train")
    parser.add_argument("--cpu_num", type=int, default=1)
    parser.add_argument("--with_gap", default=False, action="store_true")
    parser.add_argument("--with_no_bond", default=False, action="store_true")
    parser.add_argument("--top_k", type=int, default=1000)
    parser.add_argument("--output_file", type=str, default="scaffold_vocab.json")
    args = parser.parse_args()

    build_scaffold_vocab(
        processed_dir=args.dataset_root,
        dataset_name=args.dataset_name,
        top_k=args.top_k,  # 保留 Top 1000 骨架，其余归为 0
        output_file=args.output_file,
        with_gap=args.with_gap,
        with_no_bond=args.with_no_bond,
    )
