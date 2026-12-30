"""Two-layer encoder for concatenated SMILES and classical fingerprints."""

from torch import nn


class FingerprintEncoder(nn.Module):
    def __init__(self, input_dim=3537, hidden_dim=1024, out_dim=1024, dropout=0.2):
        super().__init__()
        self.lin1 = nn.Linear(input_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.drop = nn.Dropout(p=dropout)
        self.relu = nn.ReLU()
        self.out_dim = out_dim

    def forward(self, fp):
        return self.lin2(self.relu(self.drop(self.lin1(fp))))
