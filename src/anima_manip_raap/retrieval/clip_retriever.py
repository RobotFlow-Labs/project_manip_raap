from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from anima_manip_raap.data.dataset import RAAPDataset


@dataclass(frozen=True, slots=True)
class RetrievedReference:
    task: str
    image_key: str
    image_path: Path
    theta: tuple[float, float]
    contact_uv: tuple[int, int] | None
    score: float


class CLIPRetriever:
    """Task-aware lightweight retriever for the local prebuild environment."""

    def __init__(self, data_root: str | Path, img_size: int = 384) -> None:
        self.dataset = RAAPDataset(data_root=data_root, split="train", img_size=img_size, retrieval_k=0)
        self._task_to_samples: dict[str, list] = {}
        self._feature_bank: dict[tuple[str, str], torch.Tensor] = {}
        for sample in self.dataset.samples:
            self._task_to_samples.setdefault(sample.task, []).append(sample)
            self._feature_bank[(sample.task, sample.image_key)] = self._encode_image(sample.image_path)

    def _encode_image(self, image: Image.Image | Path) -> torch.Tensor:
        if isinstance(image, Path):
            pil = Image.open(image).convert("RGB")
        else:
            pil = image.convert("RGB")
        tensor = torch.from_numpy(__import__("numpy").asarray(pil.resize((96, 96)), dtype="float32") / 255.0)
        tensor = tensor.permute(2, 0, 1)
        pooled = torch.nn.functional.avg_pool2d(tensor, kernel_size=16, stride=16)
        return torch.nn.functional.normalize(pooled.flatten(), dim=0)

    def topk(self, crop: Image.Image, task: str, k: int) -> list[RetrievedReference]:
        query = self._encode_image(crop)
        candidates = self._task_to_samples.get(task, [])
        ranked = []
        for sample in candidates:
            feature = self._feature_bank[(sample.task, sample.image_key)]
            score = float(torch.dot(query, feature).item())
            ranked.append(
                RetrievedReference(
                    task=sample.task,
                    image_key=sample.image_key,
                    image_path=sample.image_path,
                    theta=sample.theta,
                    contact_uv=sample.contact_uv,
                    score=score,
                )
            )
        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:k]
