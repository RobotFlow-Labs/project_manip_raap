from __future__ import annotations

import torch
from torch.nn import functional as F


def lift_affordance(
    contact_uv: tuple[int, int],
    direction_xy: torch.Tensor,
    depth: torch.Tensor,
    intrinsics: dict[str, float],
) -> dict[str, torch.Tensor]:
    u, v = int(contact_uv[0]), int(contact_uv[1])
    z = depth[v, u].float()
    fx = intrinsics["fx"]
    fy = intrinsics["fy"]
    cx = intrinsics["cx"]
    cy = intrinsics["cy"]

    x = (u - cx) / fx * z
    y = (v - cy) / fy * z
    contact_3d = torch.tensor([x, y, z], dtype=torch.float32)

    tau_3d = torch.tensor(
        [
            float(direction_xy[0] * z / fx),
            float(direction_xy[1] * z / fy),
            0.0,
        ],
        dtype=torch.float32,
    )
    tau_3d = F.normalize(tau_3d, dim=0)
    grasp_pose = torch.stack([contact_3d, contact_3d + tau_3d], dim=0)
    return {
        "contact_3d": contact_3d,
        "tau_3d": tau_3d,
        "grasp_pose": grasp_pose,
    }
