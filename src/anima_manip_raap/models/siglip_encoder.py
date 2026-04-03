from __future__ import annotations

import torch
from torch import nn


class SiglipPatchEncoder(nn.Module):
    """Patch-token encoder with an optional SigLIP-backed implementation.

    Tests and local Mac scaffolding use the lightweight patch projector. The
    pretrained Hugging Face path can be enabled later on the CUDA server.
    """

    def __init__(
        self,
        token_dim: int = 512,
        patch_size: int = 16,
        vision_tower_name: str = "google/siglip2-base-patch16-384",
        load_pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.token_dim = token_dim
        self.patch_size = patch_size
        self.vision_tower_name = vision_tower_name
        self.load_pretrained = load_pretrained
        self.patch_projector = nn.Conv2d(
            in_channels=3,
            out_channels=token_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.pretrained_model: nn.Module | None = None
        self.output_proj: nn.Module = nn.Identity()

        if load_pretrained:
            try:
                from transformers import SiglipVisionModel
            except ImportError as exc:
                raise RuntimeError(
                    "transformers is required for load_pretrained=True; install the training extra."
                ) from exc

            self.pretrained_model = SiglipVisionModel.from_pretrained(vision_tower_name)
            hidden_size = int(self.pretrained_model.config.hidden_size)
            if hidden_size != token_dim:
                self.output_proj = nn.Linear(hidden_size, token_dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self.pretrained_model is None:
            patches = self.patch_projector(images)
            return patches.flatten(2).transpose(1, 2)

        outputs = self.pretrained_model(pixel_values=images)
        tokens = outputs.last_hidden_state
        return self.output_proj(tokens)
