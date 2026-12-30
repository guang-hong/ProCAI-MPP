"""ProCAI-MPP dual-encoder predictor. Parameter names retain checkpoint compatibility."""

import torch
from torch import nn

from Models.fingerprint import FingerprintEncoder
from Models.fusion import FusionModule
from Models.procai import ProCAI


class ProCAIMPP(nn.Module):
    def __init__(
        self,
        num_tasks,
        encoder=None,
        fingerprint_dim=3537,
        fusion="dualTokenSelfAttention",
        fusion_num_heads=8,
        fusion_dropout=0.1,
        dropout_1d=0.2,
    ):
        super().__init__()
        self.model_1d = FingerprintEncoder(fingerprint_dim, 1024, 1024, dropout_1d)
        self.model_2d = encoder if encoder is not None else ProCAI()
        dim = self.model_2d.out_dim
        self.fusion_module = FusionModule(
            [self.model_1d.out_dim, dim],
            hidden_dim=dim,
            mode=fusion,
            num_heads=fusion_num_heads,
            dropout=fusion_dropout,
        )
        self.graph_pred_linear = nn.Sequential(
            nn.LayerNorm(self.fusion_module.out_dim),
            nn.Linear(self.fusion_module.out_dim, dim // 2),
            nn.ReLU(),
            nn.Linear(dim // 2, num_tasks),
        )

    def from_pretrained(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.model_2d.load_state_dict(state, strict=True)

    def forward(self, data):
        z_fp = self.model_1d(data.fingerprint)
        z_struct, _ = self.model_2d(
            data.static_x, data.dynamic_x, data.pos, data.edge_attr, data.edge_index, data.batch, data.fg_mask
        )
        return self.graph_pred_linear(self.fusion_module([z_fp, z_struct]))
