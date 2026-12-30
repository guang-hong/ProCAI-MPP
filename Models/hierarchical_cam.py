"""
三层层次化上下文条件化化学调制 (HierarchicalCAM)
分子级 + 官能团级 + 原子级 三层上下文共同调制化学通道。
"""

import torch
import torch.nn as nn
from torch_scatter import scatter_max, scatter_mean, scatter_sum


class FunctionalGroupContext(nn.Module):
    """官能团级上下文：每类 FG 在分子内做注意力池化，再按原子归属聚合回原子。"""

    def __init__(self, dim, num_fg_types=4, dropout=0.1):
        super().__init__()
        self.num_fg_types = num_fg_types
        self.score = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, batch, fg_mask):
        # h: [N,D]; batch: [N]; fg_mask: [N,K]（K=供体/受体/酸性/碱性）
        N, D = h.shape
        B = int(batch.max().item()) + 1
        K = self.num_fg_types
        logits = self.score(h).squeeze(-1)  # [N]
        fg_ctx = torch.zeros(B, K, D, device=h.device)  # [B,K,D]
        for k in range(K):  # K≤4，循环可接受
            member = fg_mask[:, k] > 0.5  # [N] 该 FG 的原子
            if member.sum() == 0:
                continue
            lk = logits[member]
            bk = batch[member]
            lk = lk - scatter_max(lk, bk, dim=0)[0][bk]
            wk = torch.exp(lk) / (scatter_sum(torch.exp(lk), bk, dim=0)[bk] + 1e-8)
            pooled = scatter_sum(wk.unsqueeze(-1) * h[member], bk, dim=0, dim_size=B)  # [B,D]
            fg_ctx[:, k] = pooled
        w_fg = fg_mask / (fg_mask.sum(dim=-1, keepdim=True) + 1e-8)  # [N,K] 原子到 FG 的归属权重
        c_fg = torch.einsum("nk,nkd->nd", w_fg, fg_ctx[batch])  # [N,D]
        return self.norm(self.dropout(c_fg))


class AtomLocalContext(nn.Module):
    """原子级上下文：原子自身 + 一跳邻居聚合（局部化学环境）。"""

    def __init__(self, dim):
        super().__init__()
        self.msg = nn.Sequential(nn.Linear(dim * 2, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, edge_index):
        src, dst = edge_index
        msg = self.msg(torch.cat([h[src], h[dst]], dim=-1))  # [E,D]
        agg = scatter_mean(msg, dst, dim=0, dim_size=h.size(0))  # [N,D]
        return self.norm(h + agg)


class HierarchicalCAM(nn.Module):
    """
    HierarchicalChemistryAwareModulation
    方向一核心：三层上下文条件化调制化学通道 + 分子级调制元素身份。
    零初始化 → 初始 γ=1, β=0 → 从 identity 出发。"""

    def __init__(self, dim, num_fg_types=4, dropout=0.1):
        super().__init__()
        self.fg_ctx = FunctionalGroupContext(dim, num_fg_types, dropout)
        self.atom_ctx = AtomLocalContext(dim)

        # 元素身份（分子级调制）
        self.gamma_e = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.beta_e = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        # 化学通道（三层调制）
        self.gamma_mol = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.beta_mol = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.gamma_fg = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.beta_fg = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.gamma_atom = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.beta_atom = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

        for m in (
            self.gamma_e,
            self.beta_e,
            self.gamma_mol,
            self.beta_mol,
            self.gamma_fg,
            self.beta_fg,
            self.gamma_atom,
            self.beta_atom,
        ):
            m[-1].zero_init = True  # Preserve identity modulation during model.apply(init_weights).
            nn.init.zeros_(m[-1].weight)
            nn.init.zeros_(m[-1].bias)

        self.fuse = nn.Sequential(nn.Linear(dim * 2, dim), nn.GELU(), nn.LayerNorm(dim), nn.Dropout(dropout))

    def forward(self, element_emb, chem_emb, ctx_src, c_mol, edge_index, batch, fg_mask):
        # element_emb: [N,D] 元素身份; chem_emb: [N,D] 化学状态(RDKit)
        # batch: [N]; fg_mask: [N,K]; edge_index: [2,E]
        c_fg = self.fg_ctx(ctx_src, batch, fg_mask)  # [N,D]
        c_atom = self.atom_ctx(ctx_src, edge_index)  # [N,D]
        c_mol_n = c_mol[batch]  # [N,D]

        # 元素身份：分子级调制
        g_e = 1.0 + torch.tanh(self.gamma_e(c_mol_n))
        b_e = torch.tanh(self.beta_e(c_mol_n))
        element_mod = g_e * element_emb + b_e  # [N,D]

        # 化学通道：γ 乘积、β 求和（三层）
        g = (
            (1.0 + torch.tanh(self.gamma_mol(c_mol_n)))
            * (1.0 + torch.tanh(self.gamma_fg(c_fg)))
            * (1.0 + torch.tanh(self.gamma_atom(c_atom)))
        )
        b = (
            torch.tanh(self.beta_mol(c_mol_n))
            + torch.tanh(self.beta_fg(c_fg))
            + torch.tanh(self.beta_atom(c_atom))
        )
        chem_mod = g * chem_emb + b  # [N,D]

        return self.fuse(torch.cat([element_mod, chem_mod], dim=-1))  # [N,D]
