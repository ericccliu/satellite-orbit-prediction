"""
Neural architecture definitions for the satellite forecasting model.

Provides two model families:
1. SatelliteSTGNN  – legacy STGNN (GAT/GATv2 + 1-D temporal conv + Transformer)
2. OrbitalTransformer – new architecture with parallel spatio-temporal attention,
   RoPE, DMS cross-attention decoder, and orbital positional encoding.

Select via config.MODEL_ARCHITECTURE = 'stgnn' | 'orbital_transformer'.
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import os
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, SAGEConv, GINConv, GCNConv, GATv2Conv

from config import logger, config


# ═══════════════════════════════════════════════════════════════════════
#                   NEW: OrbitalTransformer Components
# ═══════════════════════════════════════════════════════════════════════


class RotaryPositionEncoding(nn.Module):
    """Rotary Position Embedding (RoPE) for temporal sequences.

    Injects relative-position information into attention via rotation
    in paired dimensions.  Works on the last two axes: [..., T, D].
    """

    def __init__(self, dim: int, max_len: int = 2048, base: float = 10000.0):
        super().__init__()
        assert dim % 2 == 0, "RoPE requires even dimension"
        self.dim = dim
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cos_cache: torch.Tensor | None = None
        self._sin_cache: torch.Tensor | None = None
        self._cache_len = 0

    def _build_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        if (
            self._cos_cache is not None
            and self._sin_cache is not None
            and self._cache_len >= seq_len
            and self._cos_cache.device == device
            and self._cos_cache.dtype == dtype
        ):
            return
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)
        self._cos_cache = emb.cos().to(dtype)
        self._sin_cache = emb.sin().to(dtype)
        self._cache_len = seq_len

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., T, D] -> [..., T, D] with RoPE applied."""
        T = x.size(-2)
        self._build_cache(T, x.device, x.dtype)
        cos = self._cos_cache[:T]
        sin = self._sin_cache[:T]
        return x * cos + self._rotate_half(x) * sin


class OrbitalPositionalEncoding(nn.Module):
    """Multi-scale positional encoding with orbital-period-aware frequencies.

    Combines:
    - Standard sinusoidal PE  (captures generic patterns)
    - Orbital-period sinusoids (LEO ~90-100 min period harmonics)
    - Learnable PE             (fine-grained adaptation)
    """

    def __init__(self, d_model: int, max_len: int = 512,
                 orbital_period_minutes: float = 92.0):
        super().__init__()
        self.d_model = d_model

        # ---- Standard sinusoidal ----
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe_standard", pe, persistent=False)

        # ---- Orbital-period harmonics ----
        time_step_hours = getattr(config, "TIME_STEP_HOURS", 0.1)
        orbital_period_steps = orbital_period_minutes / (time_step_hours * 60.0)
        n_orbital_freq = min(d_model // 4, 16)
        harmonics = torch.arange(1, n_orbital_freq + 1).float()
        orbital_freqs = 2.0 * math.pi * harmonics / orbital_period_steps
        orbital_pe = torch.zeros(max_len, n_orbital_freq * 2)
        for i, freq in enumerate(orbital_freqs):
            orbital_pe[:, 2 * i]     = torch.sin(position.squeeze() * freq)
            orbital_pe[:, 2 * i + 1] = torch.cos(position.squeeze() * freq)
        self.register_buffer("pe_orbital", orbital_pe, persistent=False)

        # ---- Learnable PE ----
        self.pe_learnable = nn.Parameter(torch.randn(max_len, d_model) * 0.02)

        # ---- Projection to merge ----
        self.pe_proj = nn.Linear(d_model + n_orbital_freq * 2 + d_model, d_model)

    def forward(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Returns [T, D] positional encoding."""
        dtype = dtype or self.pe_learnable.dtype
        std = self.pe_standard[:seq_len].to(device=device, dtype=dtype)
        orb = self.pe_orbital[:seq_len].to(device=device, dtype=dtype)
        lrn = self.pe_learnable[:seq_len].to(device=device, dtype=dtype)
        return self.pe_proj(torch.cat([std, orb, lrn], dim=-1))


class GatedFusion(nn.Module):
    """Gated fusion of two feature streams."""

    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        g = self.gate(torch.cat([x1, x2], dim=-1))
        return g * x1 + (1 - g) * x2


# ───────────────── Parallel Spatial Module ─────────────────


class ParallelGraphConv(nn.Module):
    """Graph convolution applied in parallel across all time steps.

    Flattens [B, T, N, D] → [B*T*N, D] and runs a *single* GNN forward
    pass on a mega-graph with appropriately offset edge indices.
    """

    def __init__(self, in_channels: int, out_channels: int,
                 conv_type: str = "GAT", heads: int = 4,
                 edge_attr_dim: int = 7, dropout: float = 0.1):
        super().__init__()
        self.conv_type = conv_type
        self.heads = heads
        self.out_dim = out_channels * heads if conv_type in ("GAT", "GATv2") else out_channels

        if conv_type == "GAT":
            self.conv = GATConv(
                in_channels, out_channels, heads=heads, dropout=dropout,
                add_self_loops=True, edge_dim=edge_attr_dim, fill_value=0.0,
            )
        elif conv_type == "GATv2":
            self.conv = GATv2Conv(
                in_channels, out_channels, heads=heads, dropout=dropout,
                add_self_loops=True, edge_dim=edge_attr_dim, fill_value=0.0,
            )
        elif conv_type == "SAGE":
            self.conv = SAGEConv(in_channels, self.out_dim)
        elif conv_type == "GIN":
            self.conv = GINConv(nn.Sequential(
                nn.Linear(in_channels, self.out_dim), nn.ReLU(),
                nn.Linear(self.out_dim, self.out_dim),
            ))
        elif conv_type == "GCN":
            self.conv = GCNConv(in_channels, self.out_dim)
        else:
            raise ValueError(f"Unsupported conv type: {conv_type}")

        self.norm = nn.LayerNorm(self.out_dim)

    # ---- helpers ----
    def _get_edge_dim(self) -> int:
        if hasattr(self.conv, 'lin_edge') and self.conv.lin_edge is not None:
            lin = self.conv.lin_edge
            # PyG Linear uses in_channels; torch.nn.Linear uses in_features
            if hasattr(lin, 'in_features'):
                return lin.in_features
            elif hasattr(lin, 'in_channels'):
                return lin.in_channels
        return getattr(config, 'EDGE_ATTR_DIM', 7)

    # ---- forward ----
    def forward(self, x: torch.Tensor,
                edge_index_seq: list, edge_attr_seq: list) -> torch.Tensor:
        """
        x:              [B, T, N, D]
        edge_index_seq: list[T] of tuple/list[B] tensors [2, E_i] or single [2, E]
        edge_attr_seq:  matching edge attributes
        Returns:        [B, T, N, out_dim]
        """
        B, T, N, D = x.shape
        device = x.device
        x_flat = x.reshape(B * T * N, D)

        all_ei, all_ea = [], []
        edge_dim = self._get_edge_dim()

        for t in range(T):
            ei_t = edge_index_seq[t] if t < len(edge_index_seq) else edge_index_seq[-1]
            ea_t = edge_attr_seq[t]  if t < len(edge_attr_seq)  else edge_attr_seq[-1]

            if isinstance(ei_t, (tuple, list)):           # batched from collate_fn
                for b in range(B):
                    if b < len(ei_t) and ei_t[b].numel() > 0:
                        offset = (b * T + t) * N
                        all_ei.append(ei_t[b].to(device) + offset)
                        if ea_t and b < len(ea_t) and ea_t[b] is not None and ea_t[b].numel() > 0:
                            all_ea.append(ea_t[b].to(device))
                        else:
                            all_ea.append(torch.zeros(ei_t[b].size(1), edge_dim, device=device))
            else:                                         # single graph
                if ei_t.numel() > 0:
                    for b in range(B):
                        offset = (b * T + t) * N
                        all_ei.append(ei_t.to(device) + offset)
                        if ea_t is not None and ea_t.numel() > 0:
                            all_ea.append(ea_t.to(device))
                        else:
                            all_ea.append(torch.zeros(ei_t.size(1), edge_dim, device=device))

        if all_ei:
            mega_ei = torch.cat(all_ei, dim=1)
            mega_ea = torch.cat(all_ea, dim=0) if all_ea else None
        else:
            mega_ei = torch.empty((2, 0), dtype=torch.long, device=device)
            mega_ea = torch.empty((0, edge_dim), dtype=torch.float32, device=device)

        if self.conv_type in ("GAT", "GATv2"):
            out = self.conv(x_flat, mega_ei, mega_ea)
        else:
            out = self.conv(x_flat, mega_ei)

        return self.norm(out.reshape(B, T, N, -1))


# ───────────────── Spatio-Temporal Attention Block ─────────────────


class SpatioTemporalAttentionBlock(nn.Module):
    """Joint spatio-temporal block:

    1. ParallelGraphConv   (spatial)
    2. Multi-head self-attn with RoPE along T per node (temporal)
    3. GatedFusion of the two paths
    4. Feed-forward network
    """

    def __init__(self, dim: int, spatial_dim: int,
                 conv_type: str = "GAT", heads: int = 4,
                 attn_heads: int = 8, edge_attr_dim: int = 7,
                 dropout: float = 0.1, ff_mult: float = 2.0):
        super().__init__()
        self.dim = dim

        # Spatial
        self.spatial_conv = ParallelGraphConv(
            dim, spatial_dim, conv_type=conv_type, heads=heads,
            edge_attr_dim=edge_attr_dim, dropout=dropout,
        )
        s_out = self.spatial_conv.out_dim
        self.spatial_proj = nn.Linear(s_out, dim) if s_out != dim else nn.Identity()
        self.spatial_norm = nn.LayerNorm(dim)

        # Temporal self-attention with RoPE
        self.temporal_norm = nn.LayerNorm(dim)
        self.attn_heads = attn_heads
        self.head_dim = dim // attn_heads
        assert dim % attn_heads == 0

        self.qkv_proj = nn.Linear(dim, dim * 3)
        self.attn_out_proj = nn.Linear(dim, dim)
        self.attn_dropout = nn.Dropout(dropout)
        self.rope = RotaryPositionEncoding(self.head_dim)

        # Fusion
        self.fusion = GatedFusion(dim)
        self.fusion_norm = nn.LayerNorm(dim)

        # Feed-Forward
        ff_dim = int(dim * ff_mult)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, ff_dim), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(ff_dim, dim), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor,
                edge_index_seq: list, edge_attr_seq: list) -> torch.Tensor:
        B, T, N, D = x.shape

        # ── spatial ──
        sp = self.spatial_conv(x, edge_index_seq, edge_attr_seq)
        sp = self.spatial_proj(sp)
        sp = self.spatial_norm(x + sp)

        # ── temporal ──
        xt = self.temporal_norm(x).permute(0, 2, 1, 3).reshape(B * N, T, D)
        qkv = self.qkv_proj(xt).reshape(B * N, T, 3, self.attn_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)          # [3, B*N, H, T, hd]
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = self.rope(q), self.rope(k)

        a = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_dropout.p if self.training else 0.0,
        )
        a = a.transpose(1, 2).reshape(B * N, T, D)
        a = self.attn_out_proj(a).reshape(B, N, T, D).permute(0, 2, 1, 3)
        tp = x + a

        # ── fusion + FF ──
        fused = self.fusion_norm(self.fusion(sp, tp))
        return fused + self.ff(fused)


# ───────────────── DMS Cross-Attention Decoder ─────────────────


class DMSCrossAttentionDecoder(nn.Module):
    """Direct Multi-Step decoder with learnable prediction queries.

    Each future step has its own query that cross-attends to encoder memory
    → no autoregressive error accumulation.
    """

    def __init__(self, hidden_dim: int, output_dim: int, pred_len: int,
                 num_heads: int = 8, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.pred_len = pred_len
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.pred_queries = nn.Parameter(torch.randn(pred_len, hidden_dim) * 0.02)

        self.decoder_layers = nn.ModuleList()
        for _ in range(num_layers):
            self.decoder_layers.append(nn.ModuleDict({
                "sa_norm":  nn.LayerNorm(hidden_dim),
                "sa":       nn.MultiheadAttention(hidden_dim, num_heads,
                                                  dropout=dropout, batch_first=True),
                "ca_norm":  nn.LayerNorm(hidden_dim),
                "ca":       nn.MultiheadAttention(hidden_dim, num_heads,
                                                  dropout=dropout, batch_first=True),
                "ff_norm":  nn.LayerNorm(hidden_dim),
                "ff":       nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim * 2), nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim * 2, hidden_dim), nn.Dropout(dropout),
                ),
            }))

        self.output_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, encoder_output: torch.Tensor,
                pred_len: int | None = None,
                node_mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        encoder_output: [B, T_enc, N, D]
        Returns:        [B, T_pred, N, output_dim]
        """
        B, T_enc, N, D = encoder_output.shape
        eff = pred_len if pred_len is not None else self.pred_len

        # Per-node temporal memory: [B*N, T_enc, D]
        memory = encoder_output.permute(0, 2, 1, 3).reshape(B * N, T_enc, D)

        # Queries: learned + node context from last encoder step
        last = encoder_output[:, -1]                        # [B, N, D]
        q = (self.pred_queries[:eff].unsqueeze(0).unsqueeze(1)  # [1, 1, T_pred, D]
             .expand(B, N, -1, -1))                            # [B, N, T_pred, D]
        q = q + last.unsqueeze(2)                              # add node context
        q = q.reshape(B * N, eff, D)

        for layer in self.decoder_layers:
            qn = layer["sa_norm"](q)
            q = q + layer["sa"](qn, qn, qn)[0]
            qn = layer["ca_norm"](q)
            q = q + layer["ca"](qn, memory, memory)[0]
            q = q + layer["ff"](layer["ff_norm"](q))

        out = self.output_proj(q)                       # [B*N, T_pred, out]
        out = out.reshape(B, N, eff, self.output_dim).permute(0, 2, 1, 3)

        if node_mask is not None:
            out = out * node_mask.unsqueeze(1).unsqueeze(-1)
        return out


# ═══════════════════════════════════════════════════════════════════════
#                          OrbitalTransformer
# ═══════════════════════════════════════════════════════════════════════


class OrbitalTransformer(nn.Module):
    """High-performance satellite orbit prediction model.

    Key improvements over legacy STGNN
    ──────────────────────────────────
    • **Parallel** spatial graph convolution (no time-step loop) → ~3-5× faster
    • **Joint** spatio-temporal attention with RoPE → better long-range context
    • **DMS cross-attention decoder** → eliminates autoregressive error accumulation
    • **Orbital positional encoding** → injects physics priors (orbital period harmonics)
    • **Gated fusion** of spatial & temporal paths → stable gradient flow
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_nodes: int,
        seq_len: int,
        pred_len: int,
        num_layers: int = 4,
        conv_type: str = "GAT",
        heads: int = 4,
        attn_heads: int = 8,
        edge_attr_dim: int = 7,
        dropout: float = 0.1,
        decoder_layers: int = 2,
        ff_mult: float = 2.0,
        **kwargs,
    ):
        super().__init__()
        eff_hidden = (
            getattr(config, 'SMALL_MODEL_DIM', hidden_dim)
            if getattr(config, 'USE_SMALL_MODEL', False) else hidden_dim
        )

        self.input_dim   = input_dim
        self.hidden_dim   = eff_hidden
        self.output_dim   = output_dim
        self.num_nodes    = num_nodes
        self.seq_len      = seq_len
        self.pred_len     = pred_len
        self.num_layers   = num_layers
        self.edge_attr_dim = edge_attr_dim

        # Attributes expected by training.py / prediction_service.py
        self.use_hierarchical_decoder = False
        self.last_hidden_state = None
        self.compile_enabled = False

        # ── Input ──
        self.input_proj = nn.Linear(input_dim, self.hidden_dim)

        orbital_period = float(kwargs.get("orbital_period_minutes", 92.0))
        self.orbital_period_minutes = orbital_period
        self.pos_encoding = OrbitalPositionalEncoding(
            d_model=self.hidden_dim,
            max_len=max(seq_len * 4, 512),
            orbital_period_minutes=orbital_period,
        )

        max_n = max(num_nodes, 200)
        self.node_embedding = nn.Embedding(max_n, self.hidden_dim)
        # Index embeddings make predictions depend on DataFrame/node ordering.
        # Keep the parameter for legacy checkpoint compatibility, but disable its
        # use unless callers explicitly opt in.
        self.use_node_embed = bool(kwargs.get("use_node_embedding", False))

        # ── Encoder ──
        sp_dim = max(1, self.hidden_dim // heads) if conv_type in ("GAT", "GATv2") else self.hidden_dim
        self.encoder_blocks = nn.ModuleList([
            SpatioTemporalAttentionBlock(
                dim=self.hidden_dim, spatial_dim=sp_dim,
                conv_type=conv_type, heads=heads, attn_heads=attn_heads,
                edge_attr_dim=edge_attr_dim, dropout=dropout, ff_mult=ff_mult,
            )
            for _ in range(num_layers)
        ])

        # ── Decoder ──
        self.decoder = DMSCrossAttentionDecoder(
            hidden_dim=self.hidden_dim, output_dim=output_dim,
            pred_len=pred_len, num_heads=attn_heads,
            num_layers=decoder_layers, dropout=dropout,
        )

        # Maneuver head (training compatibility)
        self.maneuver_head = nn.Linear(self.hidden_dim, 1)

        # torch.compile (non-Windows)
        is_windows = os.name == 'nt'
        if (hasattr(torch, "compile")
                and getattr(config, "USE_TORCH_COMPILE", not is_windows)
                and not is_windows):
            try:
                for i, blk in enumerate(self.encoder_blocks):
                    self.encoder_blocks[i] = torch.compile(blk, mode="reduce-overhead")
                self.compile_enabled = True
                logger.info("torch.compile enabled for OrbitalTransformer encoder")
            except Exception as e:
                logger.warning("torch.compile failed: %s", e)

        total = sum(p.numel() for p in self.parameters())
        logger.info(
            "OrbitalTransformer | hidden=%d layers=%d conv=%s heads=%d "
            "attn_heads=%d dec_layers=%d params=%s",
            self.hidden_dim, num_layers, conv_type, heads,
            attn_heads, decoder_layers, f"{total:,}",
        )

    # ─── Compatibility shim ────────────────────────────────────────
    def _prepare_batched_edge_sequences(self, edge_index_seq, edge_attr_seq,
                                        batch_size, num_nodes, device):
        return edge_index_seq, edge_attr_seq

    # ─── Encode ────────────────────────────────────────────────────
    def encode(self, x: torch.Tensor,
               edge_index_seq: list, edge_attr_seq: list) -> torch.Tensor:
        B, T, N, _ = x.shape
        h = self.input_proj(x)                              # [B,T,N,H]
        h = h + self.pos_encoding(T, h.device, h.dtype).unsqueeze(0).unsqueeze(2)

        if self.use_node_embed and N <= self.node_embedding.num_embeddings:
            ne = self.node_embedding(torch.arange(N, device=h.device))
            h = h + ne.unsqueeze(0).unsqueeze(1)

        for blk in self.encoder_blocks:
            h = blk(h, edge_index_seq, edge_attr_seq)
        return h

    # ─── Forward ───────────────────────────────────────────────────
    def forward(self, x: torch.Tensor,
                edge_index_seq: list, edge_attr_seq: list,
                node_mask: torch.Tensor | None = None) -> torch.Tensor:
        encoded = self.encode(x, edge_index_seq, edge_attr_seq)
        self.last_hidden_state = encoded[:, -1]
        return self.decoder(encoded, pred_len=self.pred_len, node_mask=node_mask)

    def decode_step(self, decoder_input: torch.Tensor) -> torch.Tensor:
        return self.decoder.output_proj(decoder_input)

    def get_architecture(self) -> dict:
        return {
            "model_type": "OrbitalTransformer",
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
            "seq_len": self.seq_len,
            "pred_len": self.pred_len,
            "num_layers": self.num_layers,
            "edge_attr_dim": self.edge_attr_dim,
            "use_node_embedding": self.use_node_embed,
            "orbital_period_minutes": self.orbital_period_minutes,
            "total_params": sum(p.numel() for p in self.parameters()),
        }


# ═══════════════════════════════════════════════════════════════════════
#             LEGACY: SatelliteSTGNN  (backward compatible)
# ═══════════════════════════════════════════════════════════════════════


class FusedSpatioTemporalBlock(nn.Module):
    """Legacy spatio-temporal block with sequential time-step processing."""

    def __init__(self, in_channels: int, spatial_channels: int,
                 temporal_channels: int, heads: int = 4,
                 conv_type: str = "GAT", edge_attr_dim: int = None,
                 use_gru: bool = False) -> None:
        super().__init__()
        self.heads = heads
        self.conv_type = conv_type
        self.use_gru = use_gru
        if edge_attr_dim is None:
            edge_attr_dim = getattr(config, 'EDGE_ATTR_DIM', 7)

        self.spatial_out_dim = (spatial_channels * heads
                                if conv_type in ("GAT", "GATv2")
                                else spatial_channels)

        if conv_type == "GAT":
            self.spatial_conv = GATConv(
                in_channels, spatial_channels, heads=heads, dropout=config.DROPOUT,
                add_self_loops=True, edge_dim=edge_attr_dim, fill_value=0.0)
        elif conv_type == "GATv2":
            self.spatial_conv = GATv2Conv(
                in_channels, spatial_channels, heads=heads, dropout=config.DROPOUT,
                add_self_loops=True, edge_dim=edge_attr_dim, fill_value=0.0)
        elif conv_type == "SAGE":
            self.spatial_conv = SAGEConv(in_channels, self.spatial_out_dim)
        elif conv_type == "GIN":
            self.spatial_conv = GINConv(nn.Sequential(
                nn.Linear(in_channels, self.spatial_out_dim), nn.ReLU(),
                nn.Linear(self.spatial_out_dim, self.spatial_out_dim)))
        elif conv_type == "GCN":
            self.spatial_conv = GCNConv(in_channels, self.spatial_out_dim)
        else:
            raise ValueError(f"Unsupported convolution type: {conv_type}")

        self.temporal_conv = nn.Conv1d(
            self.spatial_out_dim, temporal_channels, kernel_size=3, padding=1, bias=False)
        self.residual_conv = (nn.Conv1d(self.spatial_out_dim, temporal_channels, kernel_size=1)
                              if self.spatial_out_dim != temporal_channels else nn.Identity())
        self.norm = nn.LayerNorm(temporal_channels)
        self.dropout = nn.Dropout(config.DROPOUT)
        self.activation = nn.SiLU()
        if self.use_gru:
            self.gru_cell = nn.GRUCell(self.spatial_out_dim, self.spatial_out_dim)

    def forward(self, x_seq, edge_index_seq, edge_attr_seq, hidden_state=None):
        B, L, N, _ = x_seq.shape
        spatial_outputs = torch.empty(B, L, N, self.spatial_out_dim,
                                      device=x_seq.device, dtype=x_seq.dtype)
        recurrent_h = None
        if self.use_gru:
            if hidden_state is not None:
                if hidden_state.shape != (B * N, self.spatial_out_dim):
                    raise ValueError(
                        "GRU hidden_state must have shape "
                        f"{(B * N, self.spatial_out_dim)}, got {tuple(hidden_state.shape)}"
                    )
                recurrent_h = hidden_state.to(device=x_seq.device, dtype=x_seq.dtype)
            else:
                recurrent_h = x_seq.new_zeros(B * N, self.spatial_out_dim)
        for t in range(L):
            x_t = x_seq[:, t].reshape(-1, x_seq.size(-1))
            ei, ea = edge_index_seq[t], edge_attr_seq[t]
            if isinstance(ei, list): ei = tuple(ei)
            if isinstance(ea, list): ea = tuple(ea)

            if isinstance(ei, tuple):
                ei_b, ea_b = self._prepare_edges(ei, ea, B, N, x_seq.device)
                if ei_b.numel() > 0:
                    ei_b, ea_b = ei_b.to(x_t.device), (ea_b.to(x_t.device) if ea_b is not None else None)
                    x_sp = (self.spatial_conv(x_t, ei_b, ea_b)
                            if self.conv_type in ("GAT","GATv2")
                            else self.spatial_conv(x_t, ei_b))
                else:
                    x_sp = self.spatial_conv(x_t, torch.empty((2,0), device=x_t.device, dtype=torch.long))
            else:
                if ei.numel() > 0:
                    ei, ea = ei.to(x_t.device), (ea.to(x_t.device) if ea is not None else None)
                    x_sp = (self.spatial_conv(x_t, ei, ea)
                            if self.conv_type in ("GAT","GATv2")
                            else self.spatial_conv(x_t, ei))
                else:
                    x_sp = self.spatial_conv(x_t, torch.empty((2,0), device=x_t.device, dtype=torch.long))

            if self.use_gru:
                recurrent_h = self.gru_cell(x_sp, recurrent_h)
                spatial_outputs[:, t] = recurrent_h.reshape(B, N, -1)
            else:
                spatial_outputs[:, t] = x_sp.reshape(B, N, -1)

        tmp = spatial_outputs.permute(0, 2, 3, 1).reshape(B * N, -1, L)
        x_t2 = self.activation(self.temporal_conv(tmp) + self.residual_conv(tmp))
        x_t2 = x_t2.reshape(B, N, -1, L).permute(0, 3, 1, 2)
        out = self.dropout(self.norm(x_t2))
        if self.use_gru:
            return out, recurrent_h
        return out

    def _prepare_edges(self, ei_item, ea_item, B, N, device):
        eis, eas = [], []
        for i in range(B):
            if i < len(ei_item) and ei_item[i].numel() > 0:
                eis.append(ei_item[i] + i * N)
                if ea_item and i < len(ea_item) and ea_item[i] is not None:
                    eas.append(ea_item[i])
        if not eis:
            return (torch.empty((2,0), dtype=torch.long, device=device),
                    torch.empty((0, config.EDGE_ATTR_DIM), dtype=torch.float32, device=device))
        ei = torch.cat(eis, dim=1)
        ea = torch.cat(eas, dim=0) if eas else None
        if ea is None:
            ea = torch.empty((ei.shape[1], config.EDGE_ATTR_DIM), dtype=torch.float32, device=device)
        return ei, ea


class OptimizedTemporalTransformer(nn.Module):
    """Temporal Transformer encoder (legacy STGNN component)."""

    def __init__(self, input_dim, num_layers=2, num_heads=4,
                 dropout=0.1, use_flash_attention=True):
        super().__init__()
        self.num_heads = max(1, int(num_heads))
        self.head_dim  = int(input_dim) // self.num_heads
        self.use_flash_attention = bool(
            use_flash_attention
            and hasattr(torch.backends.cuda, "sdp_kernel")
            and not torch.are_deterministic_algorithms_enabled()
        )
        if self.use_flash_attention and (self.head_dim % 8 != 0):
            self.use_flash_attention = False

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim, nhead=num_heads, dropout=dropout,
            batch_first=True, norm_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pos_encoding = None
        self.input_dim = input_dim

    def _get_pos_encoding(self, seq_len, device, dtype):
        if (
            self.pos_encoding is None
            or self.pos_encoding.size(0) < seq_len
            or self.pos_encoding.device != device
            or self.pos_encoding.dtype != dtype
        ):
            pos = torch.arange(seq_len, device=device, dtype=torch.float32).unsqueeze(1)
            div = torch.exp(torch.arange(0, self.input_dim, 2, device=device, dtype=torch.float32) *
                            (-np.log(10000.0) / self.input_dim))
            pe = torch.zeros(seq_len, self.input_dim, device=device, dtype=torch.float32)
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.pos_encoding = pe.to(dtype=dtype)
        return self.pos_encoding[:seq_len]

    def forward(self, x):
        b, n, t, f = x.shape
        x = x.reshape(b * n, t, f)
        x = x + self._get_pos_encoding(t, x.device, x.dtype).unsqueeze(0)
        if self.use_flash_attention and x.is_cuda:
            try:
                with torch.backends.cuda.sdp_kernel(
                        enable_flash=True, enable_math=True, enable_mem_efficient=True):
                    x = self.transformer_encoder(x)
            except RuntimeError as exc:
                if "No available kernel" in str(exc) or "scaled_dot_product" in str(exc):
                    self.use_flash_attention = False
                    x = self.transformer_encoder(x)
                else:
                    raise
        else:
            x = self.transformer_encoder(x)
        return x.view(b, n, t, f)


class HierarchicalDecoder(nn.Module):
    """Hierarchical decoder for long-horizon forecasting (legacy)."""

    def __init__(self, hidden_dim, output_dim, pred_len, coarse_factor=4):
        super().__init__()
        self.pred_len = int(pred_len)
        self.coarse_factor = coarse_factor
        self.coarse_len = max(1, math.ceil(self.pred_len / coarse_factor))
        self.output_dim = output_dim
        self.trend_decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, output_dim * self.coarse_len))
        self.detail_decoder = nn.Sequential(
            nn.Linear(hidden_dim + output_dim, hidden_dim // 2), nn.SiLU(),
            nn.Linear(hidden_dim // 2, output_dim))
        self.upsample = nn.Upsample(scale_factor=coarse_factor, mode='linear', align_corners=False)

    def forward(self, encoded_state, node_mask=None, pred_len=None):
        B, L, N, H = encoded_state.shape
        effective_pred_len = self.pred_len if pred_len is None else int(pred_len)
        if effective_pred_len <= 0 or effective_pred_len > self.pred_len:
            raise ValueError(
                f"pred_len must be within [1, {self.pred_len}], got {effective_pred_len}"
            )
        last = encoded_state[:, -1]
        trend = self.trend_decoder(last).view(B, N, self.coarse_len, self.output_dim)
        effective_coarse_len = max(
            1, math.ceil(effective_pred_len / self.coarse_factor)
        )
        trend = trend[:, :, :effective_coarse_len]
        tt = trend.permute(0, 1, 3, 2)
        tu = F.interpolate(
            tt.reshape(B * N, self.output_dim, effective_coarse_len),
            size=effective_pred_len,
            mode='linear',
            align_corners=False,
        )
        tu = tu.view(B, N, self.output_dim, effective_pred_len)
        tu = tu.permute(0, 3, 1, 2)
        details = []
        for t in range(effective_pred_len):
            di = torch.cat([last, tu[:, t]], dim=-1)
            details.append(self.detail_decoder(di))
        details = torch.stack(details, dim=1)
        preds = tu + details
        if node_mask is not None:
            preds = preds * node_mask.unsqueeze(1).unsqueeze(-1)
        return preds


class SatelliteSTGNN(nn.Module):
    """Legacy STGNN – kept for backward compatibility with existing checkpoints."""

    def __init__(self, input_dim, hidden_dim, output_dim, num_nodes,
                 seq_len, pred_len, num_layers, use_transformer=True,
                 decoder_output_steps=1, **kwargs):
        super().__init__()
        eff = (getattr(config, 'SMALL_MODEL_DIM', hidden_dim)
               if getattr(config, 'USE_SMALL_MODEL', False) else hidden_dim)
        self.input_dim = input_dim
        self.hidden_dim = eff
        self.output_dim = output_dim
        self.num_nodes = num_nodes
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_layers = num_layers
        self.use_transformer = use_transformer
        self.decoder_output_steps = decoder_output_steps
        self.use_hierarchical_decoder = getattr(config, 'USE_HIERARCHICAL_DECODER', False)

        is_win = os.name == 'nt'
        self.compile_enabled = (
            hasattr(torch, "compile")
            and getattr(config, "USE_TORCH_COMPILE", not is_win)
            and not is_win)
        if is_win and getattr(config, "USE_TORCH_COMPILE", True):
            logger.warning("torch.compile disabled on Windows.")

        self.input_proj = nn.Linear(input_dim, self.hidden_dim)
        self.edge_attr_dim = kwargs.get('edge_attr_dim', getattr(config, 'EDGE_ATTR_DIM', 7))

        use_mixed = getattr(config, 'USE_MIXED_CONV_LAYERS', False)
        cpl = getattr(config, 'CONV_TYPE_PER_LAYER', None)

        self.st_blocks = nn.ModuleList()
        for i in range(num_layers):
            ic = self.hidden_dim if i == 0 else self.hidden_dim * 2
            ct = (cpl[i] if use_mixed and cpl and i < len(cpl)
                  else getattr(config, 'MODEL_CONV_TYPE', 'GAT'))
            self.st_blocks.append(FusedSpatioTemporalBlock(
                in_channels=ic, spatial_channels=self.hidden_dim,
                temporal_channels=self.hidden_dim * 2, heads=config.HEADS,
                conv_type=ct, use_gru=config.USE_GRU_IN_BLOCK,
                edge_attr_dim=self.edge_attr_dim))

        if self.use_transformer:
            self.temporal_transformer = OptimizedTemporalTransformer(
                input_dim=self.hidden_dim * 2,
                num_heads=kwargs.get("transformer_heads", 8),
                num_layers=kwargs.get("transformer_layers", 2),
                use_flash_attention=kwargs.get('use_flash_attention', True))

        if self.use_hierarchical_decoder:
            self.hierarchical_decoder = HierarchicalDecoder(
                hidden_dim=self.hidden_dim * 2, output_dim=output_dim,
                pred_len=pred_len,
                coarse_factor=getattr(config, 'DECODER_COARSE_FACTOR', 4))
        else:
            self.output_layer = nn.Linear(self.hidden_dim * 2,
                                          self.output_dim * self.decoder_output_steps)
            self.decoder_proj = nn.Linear(self.output_dim, self.hidden_dim * 2)

        self.maneuver_head = nn.Linear(self.hidden_dim * 2, 1)
        self._decode_cache = {}
        self.last_hidden_state = None
        if self.compile_enabled:
            self._compile_submodules()

    def _compile_submodules(self):
        try:
            for i, b in enumerate(self.st_blocks):
                self.st_blocks[i] = torch.compile(b, mode="reduce-overhead")
            if self.use_transformer:
                self.temporal_transformer = torch.compile(
                    self.temporal_transformer, mode="reduce-overhead")
            logger.info("torch.compile enabled (STGNN)")
        except Exception as e:
            logger.warning("torch.compile failed: %s", e)
            self.compile_enabled = False

    def _prepare_batched_edge_sequences(self, edge_index_seq, edge_attr_seq,
                                        batch_size, num_nodes, device):
        if not edge_index_seq:
            return edge_index_seq, edge_attr_seq
        bei, bea = [], []
        ed = int(getattr(self, "edge_attr_dim", getattr(config, "EDGE_ATTR_DIM", 7)))
        for t in range(len(edge_index_seq)):
            eit = edge_index_seq[t]
            eat = edge_attr_seq[t] if t < len(edge_attr_seq) else None
            if torch.is_tensor(eit):
                eit = tuple(eit for _ in range(batch_size))
                eat = tuple(eat for _ in range(batch_size)) if torch.is_tensor(eat) else tuple(
                    None for _ in range(batch_size)
                )
            if isinstance(eit, list): eit = tuple(eit)
            if isinstance(eat, list): eat = tuple(eat)
            eis, eas = [], []
            for i in range(batch_size):
                if i < len(eit) and eit[i].numel() > 0:
                    eis.append(eit[i] + i * num_nodes)
                    if eat and i < len(eat) and eat[i] is not None and eat[i].numel() > 0:
                        eas.append(eat[i])
            if eis:
                eib = torch.cat(eis, dim=1).to(device=device, dtype=torch.long, non_blocking=True)
                eab = (torch.cat(eas, dim=0).to(device=device, dtype=torch.float32, non_blocking=True)
                       if eas else torch.empty((eib.shape[1], ed), dtype=torch.float32, device=device))
            else:
                eib = torch.empty((2,0), dtype=torch.long, device=device)
                eab = torch.empty((0, ed), dtype=torch.float32, device=device)
            bei.append(eib); bea.append(eab)
        return bei, bea

    def encode(self, x, edge_index_seq, edge_attr_seq):
        x = self.input_proj(x)
        B, _, N, _ = x.shape
        edge_index_seq, edge_attr_seq = self._prepare_batched_edge_sequences(
            edge_index_seq, edge_attr_seq, B, N, x.device)
        hs = None
        for blk in self.st_blocks:
            out = blk(x, edge_index_seq, edge_attr_seq, hs)
            if isinstance(out, tuple):
                x, hs = out
            else:
                x, hs = out, None
        if self.use_transformer:
            x = x.permute(0, 2, 1, 3)
            x = self.temporal_transformer(x)
            x = x.permute(0, 2, 1, 3)
        return x

    def decode_step(self, di):
        if self.use_hierarchical_decoder:
            raise NotImplementedError
        return self.output_layer(di)

    def forward(self, x, edge_index_seq, edge_attr_seq, node_mask=None):
        enc = self.encode(x, edge_index_seq, edge_attr_seq)
        self.last_hidden_state = enc[:, -1]
        if self.use_hierarchical_decoder:
            return self.hierarchical_decoder(enc, node_mask, pred_len=self.pred_len)
        return self._batched_decode(enc, self.pred_len, node_mask)

    def _batched_decode(self, init, steps, node_mask=None):
        B, L, N, D = init.shape
        cur = init
        buf = torch.empty(B, steps, N, self.output_dim, device=init.device)
        nl = (steps + self.decoder_output_steps - 1) // self.decoder_output_steps
        for t in range(nl):
            ms = self.output_layer(cur[:, -1]).reshape(
                B, N, self.decoder_output_steps, self.output_dim).permute(0, 2, 1, 3)
            s = t * self.decoder_output_steps
            e = min(s + self.decoder_output_steps, steps)
            sc = e - s
            if sc <= 0: break
            if sc < self.decoder_output_steps: ms = ms[:, :sc]
            if node_mask is not None:
                ms = ms * node_mask.unsqueeze(1).unsqueeze(-1)
            buf[:, s:e] = ms
            if t < nl - 1:
                nh = self.decoder_proj(ms[:, -1]).unsqueeze(1)
                cur = torch.cat([cur[:, 1:], nh], dim=1)
        return buf

    def get_architecture(self):
        return {
            "model_type": "SatelliteSTGNN",
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
            "seq_len": self.seq_len,
            "pred_len": self.pred_len,
            "num_layers": self.num_layers,
            "use_transformer": self.use_transformer,
            "use_hierarchical_decoder": self.use_hierarchical_decoder,
            "conv_types": [b.conv_type for b in self.st_blocks],
            "edge_attr_dim": self.edge_attr_dim,
            "total_params": sum(p.numel() for p in self.parameters()),
        }
