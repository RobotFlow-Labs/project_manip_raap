from __future__ import annotations

from typing import Sequence

import torch
from torch.nn import functional as F
from PIL import Image


class SDContactTransfer:
    """Approximate dense correspondence using lightweight image features.

    This keeps the API aligned with the paper's contact-transfer stage while
    remaining runnable in local Mac prebuild environments.
    """

    def __init__(self, feature_size: int = 64) -> None:
        self.feature_size = feature_size

    def _to_tensor(self, image: Image.Image | torch.Tensor) -> torch.Tensor:
        if isinstance(image, torch.Tensor):
            tensor = image.float()
            if tensor.ndim == 3:
                return tensor
            if tensor.ndim == 4 and tensor.shape[0] == 1:
                return tensor[0]
            raise ValueError("Expected an image tensor shaped [C,H,W] or [1,C,H,W].")

        rgb = image.convert("RGB")
        data = torch.from_numpy(
            __import__("numpy").asarray(rgb, dtype="float32") / 255.0
        )
        return data.permute(2, 0, 1)

    def _feature_map(self, image: Image.Image | torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        tensor = self._to_tensor(image).unsqueeze(0)
        _, _, height, width = tensor.shape
        resized = F.interpolate(
            tensor,
            size=(self.feature_size, self.feature_size),
            mode="bilinear",
            align_corners=False,
        )
        gray = resized.mean(dim=1, keepdim=True)
        grad_x = gray[..., :, 1:] - gray[..., :, :-1]
        grad_y = gray[..., 1:, :] - gray[..., :-1, :]
        grad_x = F.pad(grad_x, (0, 1, 0, 0))
        grad_y = F.pad(grad_y, (0, 0, 0, 1))
        features = torch.cat([resized, grad_x, grad_y], dim=1)
        features = F.normalize(features, dim=1)
        return features[0], (width, height)

    def transfer(
        self,
        ref_image: Image.Image | torch.Tensor,
        query_image: Image.Image | torch.Tensor,
        ref_uv: Sequence[int | float],
    ) -> tuple[int, int]:
        ref_features, (ref_width, ref_height) = self._feature_map(ref_image)
        query_features, (query_width, query_height) = self._feature_map(query_image)

        ref_x = int(round(float(ref_uv[0]) / max(ref_width, 1) * (self.feature_size - 1)))
        ref_y = int(round(float(ref_uv[1]) / max(ref_height, 1) * (self.feature_size - 1)))
        ref_x = max(0, min(self.feature_size - 1, ref_x))
        ref_y = max(0, min(self.feature_size - 1, ref_y))

        anchor = ref_features[:, ref_y, ref_x]
        scores = torch.einsum("c,chw->hw", anchor, query_features)
        best_index = int(scores.view(-1).argmax().item())
        best_y, best_x = divmod(best_index, self.feature_size)

        query_x = int(round(best_x / max(self.feature_size - 1, 1) * (query_width - 1)))
        query_y = int(round(best_y / max(self.feature_size - 1, 1) * (query_height - 1)))
        return (query_x, query_y)
