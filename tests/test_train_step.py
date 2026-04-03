import torch
from torch import optim

from anima_manip_raap.models import RAAPAlignmentModel, SiglipPatchEncoder
from anima_manip_raap.scripts_train_shim import train_one_step_for_test


def test_single_train_step_runs() -> None:
    encoder = SiglipPatchEncoder(token_dim=128)
    model = RAAPAlignmentModel(token_dim=128, hidden_dim=64, num_layers=2, num_heads=8, k_retrieval=2)
    optimizer = optim.AdamW(list(model.parameters()) + list(encoder.parameters()), lr=1e-3)
    batch = {
        "image": torch.rand(2, 3, 64, 64),
        "theta": torch.rand(2, 2),
        "reference_images": torch.rand(2, 2, 3, 64, 64),
        "reference_theta": torch.rand(2, 2, 2),
    }
    loss = train_one_step_for_test(encoder, model, optimizer, batch)
    assert loss.item() >= 0
