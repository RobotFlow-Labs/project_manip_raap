from pathlib import Path

import torch
from PIL import Image

from anima_manip_raap.pipelines import RAAPInferencePipeline
from anima_manip_raap.retrieval import CLIPRetriever
from scripts.infer import build_parser


def _dataset_root() -> Path:
    return Path(__file__).resolve().parents[1] / "repositories" / "RAAP" / "datasets" / "droid_masked_images"


def _demo_image_path() -> Path:
    return Path(__file__).resolve().parents[1] / "repositories" / "RAAP" / "demo" / "drawer.jpg"


def test_retrieval_wrapper_returns_iterable() -> None:
    retriever = CLIPRetriever(_dataset_root())
    image = Image.open(_demo_image_path()).convert("RGB")
    results = retriever.topk(image, "open_the_drawer", 3)
    assert hasattr(results, "__iter__")


def test_pipeline_returns_contact_and_direction() -> None:
    pipeline = RAAPInferencePipeline()
    image = Image.open(_demo_image_path()).convert("RGB")
    depth = torch.ones(image.height, image.width)
    result = pipeline.run(image, depth, "open_the_drawer", "drawer")
    assert "contact_uv" in result
    assert "direction_xy" in result


def test_cli_builds_parser() -> None:
    assert build_parser() is not None
