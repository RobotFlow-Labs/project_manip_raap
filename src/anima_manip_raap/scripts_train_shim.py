from __future__ import annotations

import torch
from torch import optim

from anima_manip_raap.models import RAAPAlignmentModel, SiglipPatchEncoder
from anima_manip_raap.training import normalized_mse


def train_one_step_for_test(
    encoder: SiglipPatchEncoder,
    model: RAAPAlignmentModel,
    optimizer: optim.Optimizer,
    batch: dict[str, torch.Tensor],
) -> torch.Tensor:
    images = batch["image"]
    theta = batch["theta"]
    reference_images = batch["reference_images"]
    reference_theta = batch["reference_theta"]
    optimizer.zero_grad(set_to_none=True)
    q_tokens = encoder(images)
    ref_tokens = encoder(reference_images.flatten(0, 1)).view(
        images.shape[0],
        reference_images.shape[1],
        -1,
        encoder.token_dim,
    )
    sim_scores = torch.ones(images.shape[0], reference_images.shape[1])
    pred = model(q_tokens, ref_tokens, reference_theta, sim_scores)
    loss = normalized_mse(pred, theta)
    loss.backward()
    optimizer.step()
    return loss.detach()
