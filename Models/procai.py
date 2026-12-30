"""ProCAI geometric structure encoder and atom/element fusion ablations."""

import torch
from torch import nn
from torch.nn import ReLU
from torch.nn import functional as F
from torch_geometric.nn import Linear
from torch_geometric.utils import softmax
from torch_scatter import scatter_sum

from Models.cai_block import CAIBlock
from Models.pham import PHAM
from Utils.MolWithNotBondFeature import get_bond_dim, get_dynamic_atom_dim, get_static_atom_dim


class AdaptiveGate(nn.Module):
    def __init__(self, hidden_dim, gate_hidden_dim=None):
        super().__init__()

        if gate_hidden_dim is None:
            gate_hidden_dim = hidden_dim // 2

        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, gate_hidden_dim), nn.GELU(), nn.Linear(gate_hidden_dim, 2)
        )

    def forward(self, static_feat, dynamic_feat):
        # [N, 2D]
        context = torch.cat([static_feat, dynamic_feat], dim=-1)

        # [N, 2]
        logits = self.gate(context)

        # [N, 2]
        weights = F.softmax(logits, dim=-1)

        alpha = weights[:, 0:1]  # Static
        beta = weights[:, 1:2]  # Dynamic

        # Adaptive fusion
        output = alpha * static_feat + beta * dynamic_feat

        return output, alpha, beta


class StandardAttention(nn.Module):
    """
    消融实验基线：标准的 Scaled Dot-Product Cross-Attention
    使用 atom_emb 作为 Query，element_emb 作为 Key 和 Value
    """

    def __init__(self, hidden_dim, heads=4, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, element_emb, atom_emb, batch):
        # 严格隔离不同分子的节点，防止跨图泄露（消融实验必须保证图结构严谨性）
        attn_mask = batch.unsqueeze(1) != batch.unsqueeze(0)

        # 扩展为 [1, N, H] 以适配 MultiheadAttention
        q = atom_emb.unsqueeze(0)
        k = element_emb.unsqueeze(0)
        v = element_emb.unsqueeze(0)

        attn_out, attn_weights = self.attn(query=q, key=k, value=v, attn_mask=attn_mask)

        # 标准残差连接 + LayerNorm
        out = self.norm(atom_emb + attn_out.squeeze(0))
        return out, attn_weights.squeeze(0)


class AtomElementNodeFusion(nn.Module):
    def __init__(self, hidden_dim, heads, dropout, ae_fusion_method="pham", num_prototypes=16):
        super().__init__()
        self.ae_fusion_method = ae_fusion_method
        if ae_fusion_method in ["a", "e"]:
            self.ae_fusion = None
        elif ae_fusion_method == "sum":
            self.ae_fusion = nn.Linear(hidden_dim, hidden_dim)
        elif ae_fusion_method == "concat":
            self.ae_fusion = nn.Linear(hidden_dim * 2, hidden_dim)
        elif ae_fusion_method == "attention":
            self.ae_fusion = StandardAttention(hidden_dim, heads, dropout)
        elif ae_fusion_method == "pham":
            self.ae_fusion = PHAM(hidden_dim=hidden_dim, num_prototypes=num_prototypes)
        elif ae_fusion_method == "gate":
            self.ae_fusion = AdaptiveGate(hidden_dim)
        else:
            raise ValueError(f"ae_fusion_method {ae_fusion_method} is not supported.")

    def forward(self, element_emb, atom_emb, edge_index, edge_emb, batch, fg_mask=None):
        ae_fusion_parameter = {}
        node_emb = None
        if self.ae_fusion_method == "a":
            node_emb = atom_emb
        elif self.ae_fusion_method == "e":
            node_emb = element_emb
        elif self.ae_fusion_method == "sum":
            node_emb = self.ae_fusion(element_emb + atom_emb)
            return node_emb, ae_fusion_parameter
        elif self.ae_fusion_method == "concat":
            node_emb = self.ae_fusion(torch.cat([element_emb, atom_emb], dim=-1))
            return node_emb, ae_fusion_parameter
        elif self.ae_fusion_method == "pham":
            node_emb, assignment, prototype, gate = self.ae_fusion(element_emb, atom_emb)
            ae_fusion_parameter["assignment"] = assignment
            ae_fusion_parameter["prototype"] = prototype
            ae_fusion_parameter["gate"] = gate
        elif self.ae_fusion_method == "gate":
            node_emb, alpha, beta = self.ae_fusion(element_emb, atom_emb)
            ae_fusion_parameter["alpha"] = alpha
            ae_fusion_parameter["beta"] = beta
        elif self.ae_fusion_method == "attention":
            node_emb, attn_weights = self.ae_fusion(element_emb, atom_emb, batch)
            ae_fusion_parameter["attn_weights"] = attn_weights
        return node_emb, ae_fusion_parameter


class ProCAI(nn.Module):
    def __init__(
        self,
        with_no_bond=True,
        hidden_dim=512,
        dropout=0.2,
        heads=4,
        num_layers=2,
        ae_fusion_method="pham",
        grg_method="asgrg",
        cam_method="hierarchical_cam",
        ablation=False,
        asgrg_kwargs=None,
        num_prototypes=16,
    ):
        super().__init__()
        self.ablation = ablation
        self.grg_method = grg_method
        self.cam_method = cam_method
        self.ae_fusion_method = ae_fusion_method

        self.edge_feat_embedding = nn.Sequential(Linear(get_bond_dim(with_no_bond), hidden_dim), ReLU())
        self.element_node_feat_embedding = nn.Sequential(nn.Linear(get_static_atom_dim(), hidden_dim), ReLU())
        self.atom_node_feat_embedding = nn.Sequential(nn.Linear(get_dynamic_atom_dim(), hidden_dim), ReLU())
        self.heads = heads

        self.ae_node_fusion = AtomElementNodeFusion(
            hidden_dim=hidden_dim,
            heads=heads,
            dropout=dropout,
            ae_fusion_method=ae_fusion_method,
            num_prototypes=num_prototypes,
        )

        if grg_method not in ("asgrg", "none") or cam_method not in ("hierarchical_cam", "cam", "none"):
            raise ValueError("Unsupported CAI block configuration.")

        self.blocks = nn.ModuleList(
            [
                CAIBlock(
                    hidden_dim,
                    dropout=dropout,
                    grg_method=grg_method,
                    cam_method=cam_method,
                    asgrg_kwargs=asgrg_kwargs,
                )
                for _ in range(num_layers)
            ]
        )

        self.dropout = nn.Dropout(dropout)
        self.out_dim = hidden_dim
        self.pool_gate = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))

    def forward(self, static_node_feat, dynamic_node_feat, pos, edge_feat, edge_index, batch, fg_mask=None):
        # ---- embedding ----
        edge_emb = self.edge_feat_embedding(edge_feat)
        element_node_emb = self.element_node_feat_embedding(static_node_feat)  # 元素身份
        atom_node_emb = self.atom_node_feat_embedding(dynamic_node_feat)  # 化学状态

        # ---- ae_fusion ----
        node_emb, _ = self.ae_node_fusion(
            element_node_emb, atom_node_emb, edge_index, edge_emb, batch, fg_mask
        )

        for block in self.blocks:
            node_emb, edge_emb = block(
                node_emb,
                edge_emb,
                edge_index,
                batch=batch,
                pos=pos,
                element_emb=element_node_emb,
                atom_emb=atom_node_emb,
                fg_mask=fg_mask,
            )

        # ---- 池化 ----
        score = self.pool_gate(node_emb)
        weight = softmax(score, batch)
        graph_emb = scatter_sum(weight * node_emb, batch, dim=0)

        if self.ablation:
            return graph_emb, node_emb, {}
        return graph_emb, node_emb
