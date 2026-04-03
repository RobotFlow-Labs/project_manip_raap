from pathlib import Path

from anima_manip_raap.data.memory_index import TaskAwareMemoryIndex


def _dataset_root() -> Path:
    return Path(__file__).resolve().parents[1] / "repositories" / "RAAP" / "datasets" / "droid_masked_images"


def test_memory_index_returns_k_entries() -> None:
    index = TaskAwareMemoryIndex(_dataset_root(), split="train", top_k_within=2, top_k_cross=5)
    results = index.topk(
        "open_the_drawer",
        "PennPAL_success_2023-07-07_Fri_Jul__7_20_45_41_2023_post_traj_2",
        3,
    )
    assert len(results) <= 3
    assert all("/" in result for result in results)
