"""Shared utilities for training and validation scripts."""
from typing import Optional, Tuple

import torch
import torch.nn as nn


_ABLATION_DESCRIPTIONS = {
    "full": "use similarity weight + learned gating (full model)",
    "sim_only": "only use similarity weight, remove learned gating",
    "gating_only": "only use learned gating, no similarity weight",
    "uniform": "uniform average, neither similarity weight nor gating",
}


def log_ablation_mode(ablation_mode: str) -> None:
    """Print a human-readable description of the ablation mode."""
    print(f"ablation mode: {ablation_mode}")
    desc = _ABLATION_DESCRIPTIONS.get(ablation_mode)
    if desc:
        print(f"   - {desc}")


def encode_retrieved_images(
    batch: dict,
    vision: nn.Module,
    device: torch.device,
    K: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Encode retrieved reference images into patch token sequences.

    Args:
        batch: Dataloader batch dict (may contain 'similar_images', 'similar_thetas',
               'sim_scores').
        vision: Vision encoder module.
        device: Target device.
        K: Number of retrieved reference images configured. If 0, returns all-None.

    Returns:
        similar_tokens: (B, K, N_sim, D) or None
        similar_thetas:  (B, K, 2)        or None
        sim_scores:      (B, K)            or None
    """
    if K <= 0 or 'similar_images' not in batch or 'similar_thetas' not in batch:
        return None, None, None

    similar_images = batch['similar_images'].to(device)   # (B, K, 3, H, W)
    similar_thetas = batch['similar_thetas'].to(device)   # (B, K, 2)
    sim_scores = batch['sim_scores'].to(device) if 'sim_scores' in batch else None

    B, K_batch, C, H, W = similar_images.shape
    similar_images_flat = similar_images.view(-1, C, H, W)        # (B*K, 3, H, W)
    similar_tokens_flat = vision(similar_images_flat)              # (B*K, N_sim, D)
    _, N_sim, D = similar_tokens_flat.shape
    similar_tokens = similar_tokens_flat.view(B, K_batch, N_sim, D)  # (B, K, N_sim, D)

    return similar_tokens, similar_thetas, sim_scores
