import torch

from anima_manip_raap.execution import lift_affordance


def test_lift_returns_contact_and_tau() -> None:
    depth = torch.ones(16, 16)
    intrinsics = {"fx": 100.0, "fy": 100.0, "cx": 8.0, "cy": 8.0}
    result = lift_affordance((5, 6), torch.tensor([1.0, 0.0]), depth, intrinsics)
    assert "contact_3d" in result
    assert "tau_3d" in result
