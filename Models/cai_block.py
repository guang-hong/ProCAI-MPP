import torch
from torch import nn as nn
from torch.nn import functional as F
from torch_geometric.nn import GINEConv

from Models.asgrg import ASGRG, ChemistryAwareModulation, MolecularContext
from Models.hierarchical_cam import HierarchicalCAM


class AdaptiveFusion(nn.Module):
    """
    Gated mixing of two node representations.
    """

    def __init__(self, hidden_dim):
        super().__init__()

        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim), nn.Sigmoid()
        )

    def forward(self, x1, x2):
        gate = self.gate(torch.cat([x1, x2], dim=-1))

        out = gate * x1 + (1 - gate) * x2

        return out


class EdgeUpdateMLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim * 3, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim))

    def forward(self, x, edge_index, edge_attr):
        src, dst = edge_index
        edge_input = torch.cat([x[src], x[dst], edge_attr], dim=-1)
        return edge_attr + self.mlp(edge_input)


class LocalChemicalEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()

        mlp1 = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

        mlp2 = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

        self.conv1 = GINEConv(mlp1, edge_dim=dim)

        self.conv2 = GINEConv(mlp2, edge_dim=dim)

        self.norm = nn.LayerNorm(dim)

    def forward(self, node, edge_index, edge):
        out = self.conv1(node, edge_index, edge)

        out = F.gelu(out)

        out = self.conv2(out, edge_index, edge)

        out = self.norm(out + node)

        return out


class CAIBlock(nn.Module):
    def __init__(
        self,
        hidden_dim,
        dropout=0.2,
        expansion=4,
        grg_method="asgrg",
        cam_method="hierarchical_cam",
        asgrg_kwargs=None,
        num_fg_types=4,
    ):
        super().__init__()
        self.grg_method = grg_method
        self.cam_method = cam_method

        self.local_layer = LocalChemicalEncoder(hidden_dim)
        if grg_method == "asgrg":
            self.mol_context = MolecularContext(hidden_dim, dropout)
            self.asgrg = ASGRG(hidden_dim, **(asgrg_kwargs or {}))
            self.cam = self.build_cam_module(cam_method, hidden_dim, dropout, num_fg_types)
            self.fusion_cam = AdaptiveFusion(hidden_dim)
        self.fusion = AdaptiveFusion(hidden_dim)
        self.edge_update = EdgeUpdateMLP(hidden_dim, hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * expansion, hidden_dim),
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def build_cam_module(self, cam_method, hidden_dim, dropout, num_fg_types=None):
        if cam_method == "cam":
            return ChemistryAwareModulation(hidden_dim, dropout)
        elif cam_method == "hierarchical_cam":
            return HierarchicalCAM(hidden_dim, num_fg_types, dropout)

        return None

    def forward(
        self,
        node_emb,
        edge_emb,
        edge_index,
        batch=None,
        pos=None,
        element_emb=None,
        atom_emb=None,
        fg_mask=None,
    ):
        # ---- Branch 1: 局部化学编码 ----
        node_local = self.local_layer(node_emb, edge_index, edge_emb)
        # 用当前层的局部表征聚合分子上下文
        if self.grg_method == "none":
            node = node_local
        elif self.grg_method == "asgrg":
            c_mol, _ = self.mol_context(node_local, batch)
            # # 可选：每层用最新上下文重新调制静态化学通道
            cam_handlers = {
                "cam": lambda: self.cam(element_emb, atom_emb, c_mol[batch]),
                "hierarchical_cam": lambda: self.cam(
                    element_emb, atom_emb, node_local, c_mol, edge_index, batch, fg_mask
                ),
            }

            handler = cam_handlers.get(self.cam_method)
            if handler is not None:
                node_ctx = handler()
                node_local = self.fusion_cam(node_local, node_ctx)
            # ---- Branch 2: 自适应稀疏全局关系 ----
            node_global = self.asgrg(node_local, batch, c_mol[batch], pos)
            node = self.fusion(node_local, node_global)
        node = self.norm1(node_emb + self.dropout(node))
        edge = self.edge_update(node, edge_index, edge_emb)
        ffn = self.ffn(node)
        node = self.norm2(node + self.dropout(ffn))
        return node, edge
