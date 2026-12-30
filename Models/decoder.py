from torch import nn


class PretrainingHeads(nn.Module):
    def __init__(
        self,
        out_dim=512,
        num_elements=118,
        num_hybridizations=8,
        num_chiralities=5,
        num_scaffolds=1001,
        num_physchem=4,
    ):
        super().__init__()

        # ================= 任务 1: 3D Denoising Head =================
        self.denoise_head = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.GELU(),
            nn.LayerNorm(out_dim),
            nn.Linear(out_dim, 3),  # 预测 (x, y, z) 噪声
        )

        # ================= 任务 2: Masked Atom Modeling (MAM) Heads =================
        # 维度必须与数据预处理中的类别数严格对齐！
        self.element_head = nn.Sequential(
            nn.Linear(out_dim, out_dim // 2), nn.GELU(), nn.Linear(out_dim // 2, num_elements)
        )
        self.hybrid_head = nn.Sequential(
            nn.Linear(out_dim, out_dim // 2), nn.GELU(), nn.Linear(out_dim // 2, num_hybridizations)
        )
        self.chiral_head = nn.Sequential(
            nn.Linear(out_dim, out_dim // 2), nn.GELU(), nn.Linear(out_dim // 2, num_chiralities)
        )

        # ================= 任务 3: Physicochemical & Scaffold Heads =================
        self.physchem_head = nn.Sequential(
            nn.Linear(out_dim, out_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(out_dim // 2, num_physchem),
        )

        self.scaffold_head = nn.Sequential(
            nn.Linear(out_dim, out_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(out_dim // 2, num_scaffolds),
        )

    def forward(self, graph_feat, node_emb, mask_idx=None):
        """
        graph_feat: [Batch_size, out_dim] (全局图特征)
        node_emb: [Num_nodes, out_dim] (节点特征)
        mask_idx: [Num_masked_nodes] (被 Mask 的原子在 batch 中的全局索引)
        """
        outputs = {}

        # 1. 3D Denoising (对所有节点预测噪声)
        outputs["pred_noise"] = self.denoise_head(node_emb)

        # 2. MAM (只对 mask 的原子预测)
        if mask_idx is not None and mask_idx.numel() > 0:
            masked_node_emb = node_emb[mask_idx]
            outputs["pred_element"] = self.element_head(masked_node_emb)
            outputs["pred_hybrid"] = self.hybrid_head(masked_node_emb)
            outputs["pred_chiral"] = self.chiral_head(masked_node_emb)

        # 3. Physicochemical & Scaffold (图级别预测)
        outputs["pred_physchem"] = self.physchem_head(graph_feat)
        outputs["pred_scaffold"] = self.scaffold_head(graph_feat)

        return outputs
