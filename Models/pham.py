import torch
import torch.nn as nn
import torch.nn.functional as F

"""
Prototype-guided Hypernetwork Adaptive Modulation
Dynamic/Atom-level chemical context 不直接与 Static/Element representation 做普通融合，
而是先从 Chemical Prototype Memory 中获得环境原型，再通过轻量级 Hypernetwork 生成低秩的条件变换，
对 Static representation 进行环境自适应重参数化，最后以受控方式注入 Dynamic information。
"""


class PHAM(nn.Module):
    def __init__(self, hidden_dim, num_prototypes=16, rank=8):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.rank = rank

        # Prototype Memory

        self.prototypes = nn.Parameter(torch.randn(num_prototypes, hidden_dim))

        self.query_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.temperature = nn.Parameter(torch.tensor(1.0))

        # HyperNetwork

        hyper_dim = hidden_dim // 2

        self.hyper = nn.Sequential(
            nn.Linear(hidden_dim, hyper_dim), nn.GELU(), nn.Linear(hyper_dim, 2 * hidden_dim * rank)
        )

        # Dynamic coefficient

        self.dynamic_coeff = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, rank), nn.Tanh()
        )

        # Dynamic residual gate

        self.residual_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1), nn.Sigmoid()
        )

        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, static_x, dynamic_x):
        N, D = static_x.shape

        # 1. Prototype Retrieval

        query = self.query_proj(dynamic_x)

        query = F.normalize(query, dim=-1)

        prototypes = F.normalize(self.prototypes, dim=-1)

        temperature = self.temperature.clamp(min=0.05)

        similarity = (query @ prototypes.T) / temperature

        assignment = F.softmax(similarity, dim=-1)

        prototype = assignment @ self.prototypes

        # 2. HyperNetwork

        hyper_out = self.hyper(prototype)

        hyper_out = hyper_out.view(N, 2, D, self.rank)

        A = hyper_out[:, 0]
        B = hyper_out[:, 1]

        # 3. Low-rank adaptive transformation

        # B: [N, D, R]
        # static: [N, D]
        #
        # z: [N, R]

        z = torch.einsum("ndr,nd->nr", B, static_x)

        # 4. Dynamic coefficient

        coeff_input = torch.cat([dynamic_x, prototype], dim=-1)

        coeff = self.dynamic_coeff(coeff_input)

        z = z * coeff

        # 5. Project back

        delta = torch.einsum("ndr,nr->nd", A, z)

        # 6. Adaptive Static

        adapted_static = static_x + delta

        # 7. Dynamic residual injection

        gate = self.residual_gate(torch.cat([dynamic_x, prototype], dim=-1))

        output = adapted_static + gate * dynamic_x

        output = self.norm(output)

        return (output, assignment, prototype, gate)
