"""Molecular context, CAM and geometry-aware ASGRG."""

import torch
import torch.nn as nn
from torch_scatter import scatter_max, scatter_sum


class MolecularContext(nn.Module):
    """分子级上下文：注意力池化节点表征 → 每分子一个 context 向量。
    跨原子聚合 → 携带单原子 self-encoding 给不了的非局部信息。
    这是 CAM 调制信号与 ASGRG 关系评分的共享上下文来源。
    """

    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, h, batch):
        # h: [N, D]; batch: [N] 每节点所属分子 id
        logits = self.score(h)  # [N, 1]
        logits = logits - scatter_max(logits, batch, dim=0)[0][batch]  # 数值稳定
        exp = torch.exp(logits)
        denom = scatter_sum(exp, batch, dim=0)  # [B, 1]
        w = exp / (denom[batch] + 1e-8)  # [N, 1]
        c = scatter_sum(w * h, batch, dim=0)  # [B, D]
        return self.norm(self.dropout(c)), w


class ChemistryAwareModulation(nn.Module):
    """Molecule-level chemical modulation for the CAM ablation."""

    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.gamma_e = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.beta_e = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.gamma_a = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.beta_a = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        for m in (self.gamma_e, self.beta_e, self.gamma_a, self.beta_a):
            m[-1].zero_init = True  # Preserve identity modulation during model.apply(init_weights).
            nn.init.zeros_(m[-1].weight)
            nn.init.zeros_(m[-1].bias)  # 初始 γ=1, β=0
        self.fuse = nn.Sequential(nn.Linear(dim * 2, dim), nn.GELU(), nn.LayerNorm(dim), nn.Dropout(dropout))

    def forward(self, element_emb, atom_emb, c):
        # element_emb: [N, D] CGCNN 元素身份嵌入
        # atom_emb:    [N, D] RDKit 化学状态嵌入
        # c:           [N, D] 分子上下文（c[batch] 展开）
        g_e = 1.0 + torch.tanh(self.gamma_e(c))  # [N, D]
        b_e = torch.tanh(self.beta_e(c))
        g_a = 1.0 + torch.tanh(self.gamma_a(c))
        b_a = torch.tanh(self.beta_a(c))
        element_mod = g_e * element_emb + b_e  # 环境激活的元素身份
        chem_mod = g_a * atom_emb + b_a  # 环境激活的化学状态
        return self.fuse(torch.cat([element_mod, chem_mod], dim=-1))


class ASGRG(nn.Module):
    """Adaptive Sparse Global Relational Graph。
    关系分数 = 学习式兼容性(q·k) + 3D空间近邻先验(-dist/σ)，k 被分子上下文条件化。
    稀疏 top-k 聚合 + 基数通道（保留"枢纽原子"信号）。
    batch 安全：跨分子对置 -1e9 → softmax≈0，within-molecule attention。
    """

    def __init__(self, dim, num_heads=4, top_k=8, dropout=0.1, use_dist_prior=True, dist_sigma=4.0):
        super().__init__()
        assert dim % num_heads == 0
        self.dim, self.num_heads, self.head_dim = dim, num_heads, dim // num_heads
        self.top_k = top_k
        self.use_dist_prior = use_dist_prior
        self.dist_sigma = dist_sigma

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)

        # 分子上下文条件化 key
        self.ctx_gamma = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.ctx_beta = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        for m in (self.ctx_gamma, self.ctx_beta):
            m[-1].zero_init = True  # Preserve identity modulation during model.apply(init_weights).
            nn.init.zeros_(m[-1].weight)
            nn.init.zeros_(m[-1].bias)  # 初始 γ=1, β=0

        # 聚合输出（含基数通道）
        self.out = nn.Sequential(nn.Linear(dim * 2, dim), nn.GELU(), nn.LayerNorm(dim), nn.Dropout(dropout))

    def forward(self, h, batch, c, pos=None):
        # h: [N, D]; batch: [N]; c: [N, D]（c[batch]）; pos: [N, 3] 3D 坐标
        N = h.size(0)
        if N <= 1:
            return h
        H, hd, K = self.num_heads, self.head_dim, min(self.top_k, N - 1)

        gamma = 1.0 + torch.tanh(self.ctx_gamma(c))  # [N, D]
        beta = torch.tanh(self.ctx_beta(c))  # [N, D]
        q = self.q_proj(h).view(N, H, hd)  # [N, H, hd]
        k = (self.k_proj(h) * gamma + beta).view(N, H, hd)  # [N, H, hd] 上下文条件化 key
        v = self.v_proj(h).view(N, H, hd)  # [N, H, hd]

        # 学习式兼容性分数
        scores = torch.einsum("nhd,mhd->nmh", q, k) / (hd**0.5)  # [N, N, H]

        # 3D 空间近邻先验（氢键~2.8-3.2Å / π-π~3.5Å / vdW~3.5-4.5Å，σ=4）
        if self.use_dist_prior and pos is not None:
            dist = torch.cdist(pos, pos)  # [N, N]
            scores = scores + (-dist / self.dist_sigma).unsqueeze(-1)

        # batch 安全：跨分子对置 -1e9（softmax 后≈0）
        same = (batch[:, None] == batch[None, :]) & ~torch.eye(N, dtype=torch.bool, device=h.device)
        scores = scores.masked_fill(~same.unsqueeze(-1), -1e9)
        attn = torch.softmax(scores, dim=1)  # [N, N, H]（对 source 归一化）

        # 稀疏 top-k
        topk_attn, topk_idx = torch.topk(attn, k=K, dim=1)  # [N, K, H]

        # 稀疏聚合（避免构造稠密 [N,N,D] 值矩阵）
        v_h = v.permute(1, 0, 2).unsqueeze(2)  # [H, N, 1, hd]
        idx_h = topk_idx.permute(2, 0, 1).unsqueeze(-1).expand(-1, -1, -1, hd)  # [H,N,K,hd]
        a_h = topk_attn.permute(2, 0, 1).unsqueeze(-1)  # [H,N,K,1]
        agg = (v_h.expand(-1, -1, K, -1).gather(1, idx_h) * a_h).sum(dim=2)  # [H,N,hd]
        out_global = agg.permute(1, 0, 2).reshape(N, self.dim)  # [N, D]

        # 基数通道：保留"该原子在 top-k 里集中了多少注意力质量"
        mass = topk_attn.sum(dim=1).mean(dim=-1, keepdim=True)  # [N, 1]

        out = self.out(torch.cat([out_global, mass.expand(-1, self.dim)], dim=-1))
        return out + h  # 残差
