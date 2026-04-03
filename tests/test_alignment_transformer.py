import torch

from anima_manip_raap.models import RAAPAlignmentModel


def test_alignment_model_output_shape_with_references() -> None:
    model = RAAPAlignmentModel(token_dim=512, hidden_dim=256, num_layers=2, num_heads=8, k_retrieval=3)
    q_tokens = torch.randn(2, 64, 512)
    ref_tokens = torch.randn(2, 3, 64, 512)
    ref_theta = torch.randn(2, 3, 2)
    sim_scores = torch.rand(2, 3)
    assert model(q_tokens, ref_tokens, ref_theta, sim_scores).shape == (2, 2)


def test_alignment_model_output_shape_without_references() -> None:
    model = RAAPAlignmentModel(token_dim=512, hidden_dim=256, num_layers=2, num_heads=8, k_retrieval=0)
    q_tokens = torch.randn(2, 64, 512)
    assert model(q_tokens, None, None, None).shape == (2, 2)
