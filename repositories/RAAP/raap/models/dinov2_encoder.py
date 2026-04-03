import torch
import torch.nn as nn
from transformers import AutoImageProcessor, AutoModel


class Dinov2VisionTower(nn.Module):
    """DINOv2 vision tower wrapper returning patch-level features.

    Default model: "facebook/dinov2-base".
    Output features follow processor/model defaults; we return last_hidden_state.
    """

    def __init__(self, vision_tower: str = "facebook/dinov2-base", delay_load: bool = False):
        super().__init__()
        self.vision_tower_name = vision_tower
        self.is_loaded = False
        if not delay_load:
            self.load_model()

    def load_model(self, device_map=None):
        if self.is_loaded:
            return
        self.image_processor = AutoImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = AutoModel.from_pretrained(self.vision_tower_name, device_map=device_map)
        self.vision_tower.eval()
        self.is_loaded = True

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        images: Tensor[B,3,H,W] in [0,1]. We'll let processor handle normalization/resize.
        Returns: (B, N, D) patch tokens when available; otherwise (B, 1, D) pooled.
        """
        pixel_values = self.image_processor(
            images=images,
            return_tensors="pt",
            do_rescale=False,
        ).pixel_values
        pixel_values = pixel_values.to(device=self.device, dtype=self.dtype)
        outs = self.vision_tower(pixel_values=pixel_values)
        if hasattr(outs, 'last_hidden_state'):
            feats = outs.last_hidden_state  # (B, N, D)
        elif hasattr(outs, 'pooler_output') and outs.pooler_output is not None:
            feats = outs.pooler_output  # (B, 1, D)
        else:
            # Fallback: global average if model returns hidden states differently
            hidden = getattr(outs, 'last_hidden_state', None)
            if hidden is None:
                raise ValueError("Unexpected DINOv2 outputs: no last_hidden_state/pooler_output")
            feats = hidden.mean(dim=1, keepdim=True)
        return feats

    @property
    def dtype(self):
        return self.vision_tower.dtype

    @property
    def device(self):
        return self.vision_tower.device

    @property
    def config(self):
        return self.vision_tower.config

    @property
    def hidden_size(self) -> int:
        cfg = self.config
        return getattr(cfg, 'hidden_size', getattr(cfg, 'hidden_dim', None)) or cfg.hidden_size

    @property
    def num_patches(self) -> int:
        cfg = self.config
        try:
            return (cfg.image_size // cfg.patch_size) ** 2
        except Exception:
            return 0

