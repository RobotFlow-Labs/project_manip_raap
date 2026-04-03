from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from anima_manip_raap.models.film import FiLMModulation


class RAAPAlignmentModel(nn.Module):
    def __init__(
        self,
        token_dim: int = 512,
        hidden_dim: int = 256,
        num_layers: int = 6,
        num_heads: int = 8,
        dropout: float = 0.1,
        k_retrieval: int = 3,
    ) -> None:
        super().__init__()
        self.k_retrieval = k_retrieval
        self.input_proj = nn.Linear(token_dim, hidden_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.ref_id_embed = nn.Parameter(torch.zeros(max(k_retrieval, 1), 1, hidden_dim))
        self.query_norm = nn.LayerNorm(hidden_dim)
        self.memory_norm = nn.LayerNorm(hidden_dim)
        self.film = FiLMModulation(hidden_dim=hidden_dim, conditioning_dim=2)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.gating = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2),
        )

    def _flatten_references(
        self,
        ref_tokens: torch.Tensor,
        ref_theta: torch.Tensor,
        sim_scores: torch.Tensor | None,
        query_summary: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, ref_count, _, _ = ref_tokens.shape
        projected_ref = self.input_proj(ref_tokens)

        ref_weights = sim_scores if sim_scores is not None else torch.ones(
            batch_size,
            ref_count,
            device=ref_tokens.device,
            dtype=ref_tokens.dtype,
        )

        ref_summaries = projected_ref.mean(dim=2)
        gate_input = torch.cat(
            [
                query_summary.unsqueeze(1).expand(-1, ref_count, -1),
                ref_summaries,
                ref_weights.unsqueeze(-1),
            ],
            dim=-1,
        )
        gate_logits = self.gating(gate_input).squeeze(-1)
        fused_weights = torch.softmax(gate_logits + torch.log(ref_weights.clamp_min(1e-6)), dim=1)

        modulated_refs = []
        for ref_index in range(ref_count):
            current_ref = projected_ref[:, ref_index]
            current_ref = current_ref + self.ref_id_embed[ref_index]
            current_ref = self.film(current_ref, ref_theta[:, ref_index])
            current_ref = current_ref * fused_weights[:, ref_index].view(batch_size, 1, 1)
            modulated_refs.append(current_ref)

        return torch.cat(modulated_refs, dim=1)

    def forward(
        self,
        q_tokens: torch.Tensor,
        ref_tokens: torch.Tensor | None = None,
        ref_theta: torch.Tensor | None = None,
        sim_scores: torch.Tensor | None = None,
    ) -> torch.Tensor:
        query_tokens = self.input_proj(q_tokens)
        batch_size = query_tokens.shape[0]
        query_summary = query_tokens.mean(dim=1)

        if ref_tokens is not None and ref_theta is not None and ref_tokens.shape[1] > 0:
            memory = self._flatten_references(ref_tokens, ref_theta, sim_scores, query_summary)
            attended_query, _ = self.cross_attention(
                self.query_norm(query_tokens),
                self.memory_norm(memory),
                self.memory_norm(memory),
                need_weights=False,
            )
            query_tokens = query_tokens + attended_query

        cls = self.cls_token.expand(batch_size, -1, -1)
        encoded = self.encoder(torch.cat([cls, query_tokens], dim=1))
        direction_xy = self.head(encoded[:, 0])
        return F.normalize(direction_xy, dim=-1)
