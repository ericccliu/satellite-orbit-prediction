"""Neural architecture definitions for the satellite forecasting model."""

from __future__ import annotations

from typing import List, Optional
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, SAGEConv, GINConv, GCNConv, GATv2Conv

from config import logger, config


# Comment cleaned.
class FusedSpatioTemporalBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        spatial_channels: int,
        temporal_channels: int,
        heads: int = 4,
        conv_type: str = "GAT",
        edge_attr_dim: int = None,
        use_gru: bool = False,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.conv_type = conv_type
        self.use_gru = use_gru
        # Comment cleaned.
        if edge_attr_dim is None:
            edge_attr_dim = getattr(config, 'EDGE_ATTR_DIM', 7)

        # Comment cleaned.
        if self.conv_type in ["GAT", "GATv2"]:
            self.spatial_out_dim = spatial_channels * heads
        else:
            self.spatial_out_dim = spatial_channels

        # Comment cleaned.
        if self.conv_type == "GAT":
            self.spatial_conv = GATConv(
                in_channels, spatial_channels, heads=heads, dropout=config.DROPOUT, 
                add_self_loops=True, edge_dim=edge_attr_dim, fill_value=0.0
            )
        elif self.conv_type == "GATv2":
            self.spatial_conv = GATv2Conv(
                in_channels, spatial_channels, heads=heads, dropout=config.DROPOUT, 
                add_self_loops=True, edge_dim=edge_attr_dim, fill_value=0.0
            )
        elif self.conv_type == "SAGE":
            self.spatial_conv = SAGEConv(in_channels, self.spatial_out_dim)
        elif self.conv_type == "GIN":
            self.spatial_conv = GINConv(
                nn.Sequential(
                    nn.Linear(in_channels, self.spatial_out_dim),
                    nn.ReLU(),
                    nn.Linear(self.spatial_out_dim, self.spatial_out_dim),
                )
            )
        elif self.conv_type == "GCN":
            self.spatial_conv = GCNConv(in_channels, self.spatial_out_dim)
        else:
            raise ValueError(f"Unsupported convolution type: {self.conv_type}")

        # Comment cleaned.
        self.temporal_conv = nn.Conv1d(
            self.spatial_out_dim, temporal_channels, kernel_size=3, padding=1, bias=False
        )
        self.residual_conv = nn.Conv1d(self.spatial_out_dim, temporal_channels, kernel_size=1) \
                             if self.spatial_out_dim != temporal_channels else nn.Identity()

        self.norm = nn.LayerNorm(temporal_channels)
        self.dropout = nn.Dropout(config.DROPOUT)
        self.activation = nn.SiLU()
        # Comment cleaned.
        if self.use_gru:
            self.gru_cell = nn.GRUCell(self.spatial_out_dim, self.spatial_out_dim)

    def forward(
        self,
        x_seq: torch.Tensor,
        edge_index_seq: list,
        edge_attr_seq: list,
        hidden_state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x_seq: [B, L, N, D]
        batch_size, seq_len, num_nodes, _ = x_seq.shape

        # Comment cleaned.
        spatial_outputs = torch.empty(
            batch_size, seq_len, num_nodes, self.spatial_out_dim, device=x_seq.device, dtype=x_seq.dtype
        )

        new_hidden_states = []
        # Comment cleaned.
        for t in range(seq_len):
            # Flatten to [B*N, D] to reduce repeated allocations.
            x_t = x_seq[:, t].reshape(-1, x_seq.size(-1))

            # Comment cleaned.
            edge_index = edge_index_seq[t]
            edge_attr = edge_attr_seq[t]

            if isinstance(edge_index, list):
                edge_index = tuple(edge_index)
            if isinstance(edge_attr, list):
                edge_attr = tuple(edge_attr)

            # Comment cleaned.
            if isinstance(edge_index, tuple): # Handle batched edges from collate_fn
                edge_index_b, edge_attr_b = self._prepare_edges(edge_index, edge_attr, batch_size, num_nodes, x_seq.device)
                if edge_index_b.numel() > 0:
                    edge_index_b = edge_index_b.to(x_t.device)
                    edge_attr_b = edge_attr_b.to(x_t.device) if edge_attr_b is not None else None
                    # Comment cleaned.
                    if self.conv_type in ["GAT", "GATv2"]:
                        x_spatial = self.spatial_conv(x_t, edge_index_b, edge_attr_b)
                    elif self.conv_type in ["SAGE", "GIN", "GCN"]:
                        x_spatial = self.spatial_conv(x_t, edge_index_b)
                    else:
                        raise ValueError(f"Unsupported convolution type: {self.conv_type}")
                else:
                    # Comment cleaned.
                    x_spatial = self.spatial_conv(x_t, torch.empty((2, 0), device=x_t.device, dtype=torch.long))
            else:
                if edge_index.numel() > 0:
                    edge_index = edge_index.to(x_t.device)
                    edge_attr = edge_attr.to(x_t.device) if edge_attr is not None else None
                    # Comment cleaned.
                    if self.conv_type in ["GAT", "GATv2"]:
                        x_spatial = self.spatial_conv(x_t, edge_index, edge_attr)
                    elif self.conv_type in ["SAGE", "GIN", "GCN"]:
                        x_spatial = self.spatial_conv(x_t, edge_index)
                    else:
                        raise ValueError(f"Unsupported convolution type: {self.conv_type}")
                else:
                    # Comment cleaned.
                    x_spatial = self.spatial_conv(x_t, torch.empty((2, 0), device=x_t.device, dtype=torch.long))

            # Comment cleaned.
            if self.use_gru and hidden_state is not None:
                # Update hidden state for this time step.
                h_t = self.gru_cell(x_spatial, hidden_state[:, t])
                spatial_outputs[:, t] = h_t.reshape(batch_size, num_nodes, -1)
                new_hidden_states.append(h_t)
            else:
                spatial_outputs[:, t] = x_spatial.reshape(batch_size, num_nodes, -1)

        # Comment cleaned.
        # [B, L, N, D] -> [B*N, D, L]
        x_temp_input = spatial_outputs.permute(0, 2, 3, 1).reshape(batch_size * num_nodes, -1, seq_len)

        # Comment cleaned.
        x_temp = self.temporal_conv(x_temp_input)
        residual = self.residual_conv(x_temp_input)

        # Fuse residual branch and activation.
        x_temp = self.activation(x_temp + residual)

        # Comment cleaned.
        x_temp = x_temp.reshape(batch_size, num_nodes, -1, seq_len).permute(0, 3, 1, 2)

        output = self.dropout(self.norm(x_temp))
        if self.use_gru and hidden_state is not None and new_hidden_states:
            return output, torch.stack(new_hidden_states, dim=1)
        return output

    def _prepare_edges(self, edge_index_item, edge_attr_item, batch_size, num_nodes, device):
        """Helper to combine edge indices and attributes for a batch.

        Returns:
        - edge_index: (2, E) or (2, 0) when no edges exist.
        - edge_attr: (E, EDGE_ATTR_DIM) or (0, EDGE_ATTR_DIM).
        """
        edge_indices = []
        edge_attrs = []
        
        for i in range(batch_size):
            if i < len(edge_index_item) and edge_index_item[i].numel() > 0:
                edge_indices.append(edge_index_item[i] + i * num_nodes)
                if edge_attr_item and i < len(edge_attr_item) and edge_attr_item[i] is not None:
                    edge_attrs.append(edge_attr_item[i])

        if not edge_indices:
            # Comment cleaned.
            return (
                torch.empty((2, 0), dtype=torch.long, device=device),
                torch.empty((0, config.EDGE_ATTR_DIM), dtype=torch.float32, device=device),
            )

        edge_index = torch.cat(edge_indices, dim=1)
        edge_attr = torch.cat(edge_attrs, dim=0) if edge_attrs else None
        
        # Comment cleaned.
        if edge_attr is None:
            edge_attr = torch.empty((edge_index.shape[1], config.EDGE_ATTR_DIM), dtype=torch.float32, device=device)
        
        return edge_index, edge_attr


# Comment cleaned.
class OptimizedTemporalTransformer(nn.Module):
    """
    Transformer encoder over temporal axis.
    Uses SDPA backend when available for flash/memory-efficient attention.
    """
    def __init__(self, input_dim, num_layers=2, num_heads=4, dropout=0.1, use_flash_attention=True):
        super().__init__()
        self.num_heads = max(1, int(num_heads))
        self.head_dim = int(input_dim) // self.num_heads
        self.use_flash_attention = bool(
            use_flash_attention and hasattr(torch.backends.cuda, "sdp_kernel")
        )
        # Flash/mem-efficient SDPA kernels are much stricter than math SDPA.
        # Keep a conservative guard to avoid runtime "No available kernel" failures.
        if self.use_flash_attention and (self.head_dim % 8 != 0):
            logger.warning(
                "Disable flash SDPA: head_dim=%s is not a multiple of 8 (num_heads=%s).",
                self.head_dim,
                self.num_heads,
            )
            self.use_flash_attention = False
        
        # Comment cleaned.
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim, 
            nhead=num_heads, 
            dropout=dropout, 
            batch_first=True,
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Comment cleaned.
        self.pos_encoding = None
        self.input_dim = input_dim
        
        if self.use_flash_attention:
            logger.info("Flash attention backend enabled via SDPA")

    def _get_pos_encoding(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """Build (or reuse) sinusoidal positional encodings."""
        if self.pos_encoding is None or self.pos_encoding.size(0) < seq_len:
            # Comment cleaned.
            position = torch.arange(seq_len, device=device).unsqueeze(1)
            div_term = torch.exp(torch.arange(0, self.input_dim, 2, device=device) * 
                                 (-np.log(10000.0) / self.input_dim))
            pe = torch.zeros(seq_len, self.input_dim, device=device)
            pe[:, 0::2] = torch.sin(position * div_term)
            pe[:, 1::2] = torch.cos(position * div_term)
            self.pos_encoding = pe
        return self.pos_encoding[:seq_len]

    def forward(self, x):
        # x shape: [B, N, T, F]
        b, n, t, f = x.shape
        
        # Comment cleaned.
        x = x.reshape(b * n, t, f)
        
        # Comment cleaned.
        pos_enc = self._get_pos_encoding(t, x.device)
        x = x + pos_enc.unsqueeze(0)
        
        # [FIX] Comment cleaned.
        if self.use_flash_attention and x.is_cuda:
            try:
                # Keep math fallback enabled to avoid hard failures when flash kernels are unavailable.
                with torch.backends.cuda.sdp_kernel(
                    enable_flash=True,
                    enable_math=True,
                    enable_mem_efficient=True,
                ):
                    x = self.transformer_encoder(x)
            except RuntimeError as exc:
                msg = str(exc)
                if "No available kernel" in msg or "scaled_dot_product" in msg:
                    logger.warning("SDPA kernel unavailable, fallback to default attention path: %s", exc)
                    self.use_flash_attention = False
                    x = self.transformer_encoder(x)
                else:
                    raise
        else:
            x = self.transformer_encoder(x)
            
        x = x.view(b, n, t, f)  # -> [B, N, T, F]
        return x


# [OPTIMIZATION] Comment cleaned.
class HierarchicalDecoder(nn.Module):
    """Hierarchical decoder for long-horizon forecasting."""
    def __init__(self, hidden_dim: int, output_dim: int, pred_len: int, coarse_factor: int = 4):
        super().__init__()
        self.pred_len = pred_len
        self.coarse_factor = coarse_factor
        self.coarse_len = max(1, pred_len // coarse_factor)
        self.output_dim = output_dim
        
        # Comment cleaned.
        self.trend_decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim * self.coarse_len)
        )
        
        # Comment cleaned.
        self.detail_decoder = nn.Sequential(
            nn.Linear(hidden_dim + output_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, output_dim)
        )
        
        # Comment cleaned.
        self.upsample = nn.Upsample(scale_factor=coarse_factor, mode='linear', align_corners=False)
        
    def forward(self, encoded_state: torch.Tensor, node_mask=None) -> torch.Tensor:
        """
        Args:
            encoded_state: [B, L, N, H] encoded states.
            node_mask: [B, N] valid node mask.
        Returns:
            predictions: [B, pred_len, N, output_dim]
        """
        B, L, N, H = encoded_state.shape
        
        # Use the final temporal state.
        last_state = encoded_state[:, -1]  # [B, N, H]
        
        # 1) Predict coarse trend.
        trend = self.trend_decoder(last_state)  # [B, N, coarse_len * output_dim]
        trend = trend.view(B, N, self.coarse_len, self.output_dim)  # [B, N, coarse_len, out_dim]
        
        # Comment cleaned.
        trend_transposed = trend.permute(0, 1, 3, 2)  # [B, N, out_dim, coarse_len]
        trend_upsampled = self.upsample(trend_transposed.reshape(B * N, self.output_dim, self.coarse_len))
        trend_upsampled = trend_upsampled.view(B, N, self.output_dim, -1)[:, :, :, :self.pred_len]
        trend_upsampled = trend_upsampled.permute(0, 3, 1, 2)  # [B, pred_len, N, out_dim]
        
        # Comment cleaned.
        details = []
        for t in range(self.pred_len):
            trend_t = trend_upsampled[:, t]  # [B, N, out_dim]
            detail_input = torch.cat([last_state, trend_t], dim=-1)  # [B, N, H + out_dim]
            detail_t = self.detail_decoder(detail_input)  # [B, N, out_dim]
            details.append(detail_t)
        
        details = torch.stack(details, dim=1)  # [B, pred_len, N, out_dim]
        
        # Comment cleaned.
        predictions = trend_upsampled + details
        
        if node_mask is not None:
            predictions = predictions * node_mask.unsqueeze(1).unsqueeze(-1)
        
        return predictions


class SatelliteSTGNN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_nodes: int, seq_len: int, pred_len: int, num_layers: int, use_transformer: bool = True, decoder_output_steps: int = 1, **kwargs):
        super().__init__()
        # Support reduced model size via config override.
        effective_hidden = getattr(config, 'SMALL_MODEL_DIM', hidden_dim) if getattr(config, 'USE_SMALL_MODEL', False) else hidden_dim
        self.input_dim = input_dim
        self.hidden_dim = effective_hidden
        self.output_dim = output_dim
        self.num_nodes = num_nodes
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.num_layers = num_layers
        self.use_transformer = use_transformer
        self.decoder_output_steps = decoder_output_steps
        
        # [OPTIMIZATION] Comment cleaned.
        self.use_hierarchical_decoder = getattr(config, 'USE_HIERARCHICAL_DECODER', False)
        
        # Enable torch.compile only where it is known to be stable.
        is_windows = os.name == 'nt'
        self.compile_enabled = (
            hasattr(torch, "compile") 
            and getattr(config, "USE_TORCH_COMPILE", not is_windows)
            and not is_windows
        )
        if is_windows and getattr(config, "USE_TORCH_COMPILE", True):
            logger.warning("torch.compile detected on Windows and disabled to avoid Triton issues.")
        
        # Comment cleaned.
        self.input_proj = nn.Linear(input_dim, self.hidden_dim)
        # Comment cleaned.
        self.edge_attr_dim = kwargs.get('edge_attr_dim', getattr(config, 'EDGE_ATTR_DIM', 7))
        
        # [OPTIMIZATION] Comment cleaned.
        use_mixed_conv = getattr(config, 'USE_MIXED_CONV_LAYERS', False)
        conv_types_per_layer = getattr(config, 'CONV_TYPE_PER_LAYER', None)
        
        # Comment cleaned.
        self.st_blocks = nn.ModuleList()
        for i in range(num_layers):
            in_channels = self.hidden_dim if i == 0 else self.hidden_dim * 2
            
            # Comment cleaned.
            if use_mixed_conv and conv_types_per_layer and i < len(conv_types_per_layer):
                layer_conv_type = conv_types_per_layer[i]
            else:
                layer_conv_type = getattr(config, 'MODEL_CONV_TYPE', 'GAT')
            
            self.st_blocks.append(
                FusedSpatioTemporalBlock(
                    in_channels=in_channels,
                    spatial_channels=self.hidden_dim,
                    temporal_channels=self.hidden_dim * 2,
                    heads=config.HEADS,
                    conv_type=layer_conv_type,
                    use_gru=config.USE_GRU_IN_BLOCK,
                    edge_attr_dim=self.edge_attr_dim,
                )
            )

        # Comment cleaned.
        if self.use_transformer:
            self.temporal_transformer = OptimizedTemporalTransformer(
                input_dim=self.hidden_dim * 2,
                num_heads=kwargs.get("transformer_heads", 8),
                num_layers=kwargs.get("transformer_layers", 2),
                use_flash_attention=kwargs.get('use_flash_attention', True)
            )

        # [OPTIMIZATION] Comment cleaned.
        if self.use_hierarchical_decoder:
            self.hierarchical_decoder = HierarchicalDecoder(
                hidden_dim=self.hidden_dim * 2,
                output_dim=output_dim,
                pred_len=pred_len,
                coarse_factor=getattr(config, 'DECODER_COARSE_FACTOR', 4)
            )
            logger.info("Using hierarchical decoder")
        else:
            # Comment cleaned.
            self.output_layer = nn.Linear(self.hidden_dim * 2, self.output_dim * self.decoder_output_steps)
            self.decoder_proj = nn.Linear(self.output_dim, self.hidden_dim * 2)
        
        self.maneuver_head = nn.Linear(self.hidden_dim * 2, 1)

        # Comment cleaned.
        self._decode_cache = {}
        self.last_hidden_state = None
        
        if self.compile_enabled:
            self._compile_submodules()
    
    def _compile_submodules(self):
        """Compile core compute modules with torch.compile when enabled."""
        try:
            # Comment cleaned.
            for i, block in enumerate(self.st_blocks):
                self.st_blocks[i] = torch.compile(block, mode="reduce-overhead")
            if self.use_transformer:
                self.temporal_transformer = torch.compile(self.temporal_transformer, mode="reduce-overhead")
            logger.info("torch.compile acceleration enabled")
        except Exception as e:
            logger.warning("torch.compile initialization failed: %s", e)
            self.compile_enabled = False

    def _prepare_batched_edge_sequences(
        self,
        edge_index_seq: list,
        edge_attr_seq: list,
        batch_size: int,
        num_nodes: int,
        device: torch.device,
    ) -> tuple[list, list]:
        """
        Pre-batch edge tensors once per forward pass.
        This avoids repeating tuple->batched concatenation in every ST block.
        """
        if not edge_index_seq:
            return edge_index_seq, edge_attr_seq

        first = edge_index_seq[0]
        if not isinstance(first, (tuple, list)):
            return edge_index_seq, edge_attr_seq

        batched_edge_index_seq = []
        batched_edge_attr_seq = []
        edge_dim = int(getattr(self, "edge_attr_dim", getattr(config, "EDGE_ATTR_DIM", 7)))

        for t in range(len(edge_index_seq)):
            edge_index_item = edge_index_seq[t]
            edge_attr_item = edge_attr_seq[t] if t < len(edge_attr_seq) else None

            if isinstance(edge_index_item, list):
                edge_index_item = tuple(edge_index_item)
            if isinstance(edge_attr_item, list):
                edge_attr_item = tuple(edge_attr_item)

            edge_indices = []
            edge_attrs = []
            for i in range(batch_size):
                if i < len(edge_index_item) and edge_index_item[i].numel() > 0:
                    edge_indices.append(edge_index_item[i] + i * num_nodes)
                    if edge_attr_item and i < len(edge_attr_item) and edge_attr_item[i] is not None:
                        if edge_attr_item[i].numel() > 0:
                            edge_attrs.append(edge_attr_item[i])

            if edge_indices:
                edge_index_b = torch.cat(edge_indices, dim=1).to(
                    device=device, dtype=torch.long, non_blocking=True
                )
                if edge_attrs:
                    edge_attr_b = torch.cat(edge_attrs, dim=0).to(
                        device=device, dtype=torch.float32, non_blocking=True
                    )
                else:
                    edge_attr_b = torch.empty((edge_index_b.shape[1], edge_dim), dtype=torch.float32, device=device)
            else:
                edge_index_b = torch.empty((2, 0), dtype=torch.long, device=device)
                edge_attr_b = torch.empty((0, edge_dim), dtype=torch.float32, device=device)

            batched_edge_index_seq.append(edge_index_b)
            batched_edge_attr_seq.append(edge_attr_b)

        return batched_edge_index_seq, batched_edge_attr_seq
    
    def encode(self, x: torch.Tensor, edge_index_seq: list, edge_attr_seq: list) -> torch.Tensor:
        x = self.input_proj(x)  # [B, L, N, H]
        batch_size, _, num_nodes, _ = x.shape
        edge_index_seq, edge_attr_seq = self._prepare_batched_edge_sequences(
            edge_index_seq,
            edge_attr_seq,
            batch_size=batch_size,
            num_nodes=num_nodes,
            device=x.device,
        )

        hidden_state = None
        for block in self.st_blocks:
            block_out = block(x, edge_index_seq, edge_attr_seq, hidden_state)
            if isinstance(block_out, tuple):
                x, hidden_state = block_out
            else:
                x = block_out
                hidden_state = None

        if self.use_transformer:
            # Comment cleaned.
            x = x.permute(0, 2, 1, 3)
            x = self.temporal_transformer(x)
            x = x.permute(0, 2, 1, 3)

        return x

    def decode_step(self, decoder_input: torch.Tensor) -> torch.Tensor:
        if self.use_hierarchical_decoder:
            raise NotImplementedError("decode_step not supported with hierarchical decoder")
        return self.output_layer(decoder_input)

    def forward(self, x: torch.Tensor, edge_index_seq: list, edge_attr_seq: list, node_mask=None):
        # Comment cleaned.
        encoded_state = self.encode(x, edge_index_seq, edge_attr_seq)
        self.last_hidden_state = encoded_state[:, -1]
        
        # [OPTIMIZATION] Comment cleaned.
        if self.use_hierarchical_decoder:
            predictions = self.hierarchical_decoder(encoded_state, node_mask)
        else:
            # Comment cleaned.
            predictions = self._batched_decode(encoded_state, self.pred_len, node_mask)
        
        return predictions
    
    def _batched_decode(self, initial_state: torch.Tensor, steps: int, node_mask=None):
        """Vectorized decoding loop to reduce Python overhead."""
        B, L, N, D = initial_state.shape
        current_state = initial_state
        
        # Comment cleaned.
        output_buffer = torch.empty(B, steps, N, self.output_dim, device=initial_state.device)
        
        # Comment cleaned.
        num_loops = (steps + self.decoder_output_steps - 1) // self.decoder_output_steps
        
        for t in range(num_loops):
            decoder_input = current_state[:, -1]
            # Comment cleaned.
            multi_step_out = self.output_layer(decoder_input).reshape(
                B, N, self.decoder_output_steps, self.output_dim
            ).permute(0, 2, 1, 3)

            start_idx = t * self.decoder_output_steps
            end_idx = min(start_idx + self.decoder_output_steps, steps)
            step_count = end_idx - start_idx

            if step_count <= 0:
                break

            if step_count < self.decoder_output_steps:
                multi_step_out = multi_step_out[:, :step_count]

            if node_mask is not None:
                multi_step_out = multi_step_out * node_mask.unsqueeze(1).unsqueeze(-1)

            # Comment cleaned.
            output_buffer[:, start_idx:end_idx] = multi_step_out

            # Comment cleaned.
            if t < num_loops - 1:
                next_hidden = self.decoder_proj(multi_step_out[:, -1]).unsqueeze(1)
                current_state = torch.cat([current_state[:, 1:], next_hidden], dim=1)
        
        return output_buffer
    
    def get_architecture(self) -> dict:
        total_params = sum(p.numel() for p in self.parameters())
        
        # Export conv types used by each layer.
        conv_types = [block.conv_type for block in self.st_blocks]
        
        return {
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "output_dim": self.output_dim,
            "seq_len": self.seq_len,
            "pred_len": self.pred_len,
            "num_layers": self.num_layers,
            "use_transformer": self.use_transformer,
            "use_hierarchical_decoder": self.use_hierarchical_decoder,
            "conv_types": conv_types,
            "edge_attr_dim": self.edge_attr_dim,
            "total_params": total_params,
        }

