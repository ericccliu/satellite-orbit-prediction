"""
Lightweight student model for knowledge distillation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv


class LightweightStudentSTGNN(nn.Module):
    """
    Simplified STGNN without heavy physics modules.
    Operates on per-node history vectors and predicts future absolute states.
    """

    def __init__(
        self,
        input_dim: int,
        seq_len: int,
        pred_len: int,
        hidden_dim: int = 96,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        flat_dim = seq_len * input_dim
        self.history_proj = nn.Sequential(
            nn.Linear(flat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gcn1 = GCNConv(hidden_dim, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, hidden_dim)
        self.out_head = nn.Linear(hidden_dim, pred_len * 6)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, data) -> torch.Tensor:
        """
        Args:
            data: PyG Data / Batch with attributes:
                - x_history: [N, L, F]
                - edge_index
        Returns:
            Tensor [N, pred_len, 6]
        """
        x_hist = data.x_history  # [N, L, F]
        N = x_hist.size(0)
        x = x_hist.reshape(N, -1)
        h = self.history_proj(x)
        h = self.activation(self.gcn1(h, data.edge_index))
        h = self.dropout(h)
        h = self.activation(self.gcn2(h, data.edge_index))
        out = self.out_head(h)
        return out.view(N, self.pred_len, 6)
