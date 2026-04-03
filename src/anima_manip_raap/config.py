from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


class ProjectConfig(BaseModel):
    name: str = "anima-manip-raap"
    codename: str = "MANIP-RAAP"
    functional_name: str = "MANIP-RAAP"
    wave: int = 7
    paper_arxiv: str = "2603.29419"


class ComputeConfig(BaseModel):
    backend: str = "auto"
    precision: str = "fp32"
    target_python: str = "3.11"
    cuda_torch_index_url: str = "https://download.pytorch.org/whl/cu124"


class DataConfig(BaseModel):
    shared_volume: str = "/Volumes/AIFlowDev/RobotFlowLabs/datasets"
    repos_volume: str = "/Volumes/AIFlowDev/RobotFlowLabs/repos/wave7"
    local_reference_subset: str = "repositories/RAAP/datasets/droid_masked_images"
    default_task_filter: list[str] = Field(default_factory=lambda: ["open_the_drawer"])
    img_size: int = 384
    retrieval_k: int = 3
    top_k_within: int = 2
    top_k_cross: int = 5
    samples_per_image: int = 5
    val_samples_per_image: int = 1

    @field_validator("default_task_filter", mode="before")
    @classmethod
    def _normalize_default_task_filter(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return [str(item) for item in value]

    def resolved_reference_subset(self, base_dir: Path | None = None) -> Path:
        root = base_dir or project_root()
        subset_path = Path(self.local_reference_subset)
        if subset_path.is_absolute():
            return subset_path
        return root / subset_path


class ModelConfig(BaseModel):
    img_feature_dim: int = 512
    hidden_dim: int = 256
    vision_tower_name: str = "google/siglip2-base-patch16-384"
    freeze_vision_tower: bool = False
    k_retrieval: int = 3
    use_contact_point: bool = False
    num_layers: int = 6
    num_heads: int = 8
    dropout: float = 0.1
    ablation_mode: str = "full"


class TrainingConfig(BaseModel):
    learning_rate: float = 1e-5
    weight_decay: float = 1e-5
    num_epochs: int = 50
    gradient_clip_norm: float = 1.0
    save_every_n_epochs: int = 10
    eval_every_n_epochs: int = 5
    early_stopping_patience: int = 20
    scheduler_type: str = "cosine"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ANIMA_MANIP_RAAP_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    compute: ComputeConfig = Field(default_factory=ComputeConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)

    @classmethod
    def from_toml(cls, path: str | Path | None = None) -> "Settings":
        config_path = Path(path) if path else project_root() / "configs" / "default.toml"
        payload = tomllib.loads(config_path.read_text())
        return cls.model_validate(payload)


def load_settings(path: str | Path | None = None) -> Settings:
    return Settings.from_toml(path)
