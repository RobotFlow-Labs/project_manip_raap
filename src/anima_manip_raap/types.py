from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Affordance2D:
    contact_uv: tuple[int, int] | None
    action_xy: tuple[float, float]


@dataclass(frozen=True, slots=True)
class RetrievalReference:
    task: str
    image_key: str
    image_path: Path
    theta: tuple[float, float]
    similarity_score: float


@dataclass(frozen=True, slots=True)
class AffordanceSample:
    task: str
    image_key: str
    image_path: Path
    theta: tuple[float, float]
    contact_uv: tuple[int, int] | None
    trajectory: tuple[tuple[float, float], ...]
