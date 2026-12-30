import torch
import torch.nn as nn
import torch.nn.functional as F


class FusionModule(nn.Module):
    def __init__(
        self,
        input_dims,
        hidden_dim,
        mode="dualTokenSelfAttention",
        num_heads=8,
        dropout=0.1,
    ):
        super().__init__()

        self.mode = mode
        self.num_modal = len(input_dims)
        self.out_dim = hidden_dim
        self.num_heads = num_heads
        # 投影层，把所有分支映射到同一个 hidden_dim（保留投影层效果更好）
        self.projections = nn.ModuleList(
            [nn.Sequential(nn.Linear(d, hidden_dim), nn.ReLU()) for d in input_dims]
        )

        if mode == "gating":
            self.fusion = AdaptiveGateFusion(hidden_dim)
        elif mode == "concat":
            self.fusion = None
            self.out_dim = hidden_dim * 2

        elif mode == "attention":
            self.fusion = AttentionFusion(hidden_dim, dropout=dropout)

        elif mode == "multiHeadAttention":
            self.fusion = MultiHeadAttentionFusion(hidden_dim, num_heads=num_heads, dropout=dropout)

        elif mode == "dualTokenSelfAttention":
            self.fusion = DualTokenSelfAttention(hidden_dim, num_heads=num_heads, dropout=dropout)
        else:
            raise ValueError

    def forward(self, reps):
        assert len(reps) == self.num_modal

        # 统一投影到 hidden_dim
        reps_proj = [proj(rep) for proj, rep in zip(self.projections, reps)]  # [B, hidden_dim] * num_modal
        if self.num_modal == 1:
            return reps_proj[0]
        z_fp, z_struct = reps_proj[0], reps_proj[1]

        if self.mode == "concat":
            return torch.cat([z_fp, z_struct], dim=-1)

        return self.fusion(z_fp, z_struct)


class AttentionFusion(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()

        self.dim = dim

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)

        self.out_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, z_cs, z_ss):
        Q = self.q_proj(z_cs)
        K = self.k_proj(z_ss)
        V = self.v_proj(z_ss)

        scores = torch.sum(Q * K, dim=-1, keepdim=True) / (self.dim**0.5)

        attn_weight = F.softmax(scores, dim=-1)  # [batch, 1]
        attn_weight = self.dropout(attn_weight)

        out = attn_weight * V

        return self.out_proj(out)


class MultiHeadAttentionFusion(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        assert dim % num_heads == 0, "dim must be divisible by num_heads"

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        # 多头注意力投影
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)

        self.dropout = nn.Dropout(dropout)
        # 输出投影
        self.to_out = nn.Linear(dim, dim)

        # 缩放因子
        self.scale = self.head_dim**-0.5

    def forward(self, z_fp, z_struct):
        """
        Args:
            z_fp: 指纹特征 [batch_size, dim]
            z_struct: 结构特征 [batch_size, dim]

        Returns:
            融合后的特征 [batch_size, dim]
        """
        batch_size = z_fp.size(0)

        # 线性投影
        Q = self.to_q(z_fp)  # [B, D]
        K = self.to_k(z_struct)  # [B, D]
        V = self.to_v(z_struct)  # [B, D]

        # 重塑为多头形状 [batch_size, num_heads, seq_len, head_dim]
        Q = Q.view(batch_size, 1, self.num_heads, self.head_dim)
        K = K.view(batch_size, 1, self.num_heads, self.head_dim)
        V = V.view(batch_size, 1, self.num_heads, self.head_dim)

        # 计算注意力分数
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale

        # 计算注意力权重
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # 应用注意力
        attn_output = torch.matmul(attn_weights, V)

        # 重塑回原始形状
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, self.dim)

        # 输出投影
        output = self.to_out(attn_output)

        return output


class DualTokenSelfAttention(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )

        self.norm = nn.LayerNorm(dim)

        self.out = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.LayerNorm(dim))

    def forward(self, z_cs, z_ss):
        # [B,D] -> [B,1,D]
        cs = z_cs.unsqueeze(1)
        ss = z_ss.unsqueeze(1)

        # 两个视角token
        x = torch.cat([cs, ss], dim=1)

        # x:
        # [B,2,D]
        attn_out, _ = self.attention(x, x, x)

        x = self.norm(x + attn_out)

        # 两种视角融合
        z_umr = x.mean(dim=1)

        return self.out(z_umr)


class AdaptiveGateFusion(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.ReLU(), nn.Linear(dim, dim))

    def forward(self, z_fp, z_struct):
        alpha = torch.sigmoid(self.gate(torch.cat([z_fp, z_struct], dim=-1)))

        fusion = alpha * z_fp + (1 - alpha) * z_struct

        return fusion
