from pathlib import Path

from anima_manip_raap.data.dataset import RAAPDataset


def _dataset_root() -> Path:
    return Path(__file__).resolve().parents[1] / "repositories" / "RAAP" / "datasets" / "droid_masked_images"


def test_dataset_emits_theta_vector() -> None:
    dataset = RAAPDataset(
        data_root=_dataset_root(),
        split="train",
        task_filter=["open_the_drawer"],
        retrieval_k=3,
    )
    sample = dataset[0]
    assert sample["theta"].shape[-1] == 2
    assert sample["task"] == "open_the_drawer"
    assert len(sample["references"]) <= 3
