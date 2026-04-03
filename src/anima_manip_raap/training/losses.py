from __future__ import annotations

import torch
from torch.nn import functional as F


def normalized_mse(pred_xy: torch.Tensor, gt_xy: torch.Tensor) -> torch.Tensor:
    pred_unit = F.normalize(pred_xy, dim=-1)
    gt_unit = F.normalize(gt_xy, dim=-1)
    return torch.mean((pred_unit - gt_unit) ** 2)
