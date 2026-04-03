import torch
import torch.nn as nn

from .siglip_encoder import SiglipVisionTower
from .dinov2_encoder import Dinov2VisionTower
from .components import SimpleArgs


class PatchFeatureEncoder(nn.Module):
    """Return patch-level visual tokens from SigLIP vision tower.

    Outputs (B, N, D_out), where N is the number of patches.
    """

    def __init__(self, vision_tower_name: str = "google/siglip2-base-patch16-384", out_dim: int = 512, freeze_vision_tower: bool = True):
        super().__init__()
        args = SimpleArgs()
        # enforce patch feature selection
        args.mm_vision_select_feature = 'patch'
        # Select tower by name
        tower_name_lower = vision_tower_name.lower()
        if 'siglip' in tower_name_lower:
            self.vision_tower = SiglipVisionTower(vision_tower_name, args, delay_load=False)
        elif 'dinov2' in tower_name_lower:
            self.vision_tower = Dinov2VisionTower(vision_tower_name, delay_load=False)
        else:
            raise ValueError(f"Unsupported vision_tower_name: {vision_tower_name}")

        if freeze_vision_tower:
            for p in self.vision_tower.parameters():
                p.requires_grad = False
        self.freeze_vision_tower = freeze_vision_tower

        vision_hidden_size = self.vision_tower.hidden_size
        self.proj = nn.Identity() if vision_hidden_size == out_dim else nn.Linear(vision_hidden_size, out_dim)
        self.out_dim = out_dim

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self.freeze_vision_tower:
            with torch.no_grad():
                feats = self.vision_tower(images)  # (B, N or N+1, D_in)
        else:
            # do not force switch mode here, external training/validation logic should set train()/eval()
            feats = self.vision_tower(images)
        # if contains CLS (length=patch number+1), remove the first token to avoid overlapping with the regressor's CLS
        if feats.dim() == 3:
            B, S, D = feats.shape
            try:
                num_patches = self.vision_tower.num_patches
                if S == num_patches + 1:
                    feats = feats[:, 1:, :]
            except Exception:
                pass
        feats = self.proj(feats)  # (B, N, out_dim)
        return feats