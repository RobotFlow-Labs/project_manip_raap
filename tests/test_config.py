from pathlib import Path

from anima_manip_raap.config import ModelConfig, load_settings, project_root


def test_model_config_defaults() -> None:
    assert ModelConfig().k_retrieval == 3


def test_load_settings_from_default_toml() -> None:
    settings = load_settings(project_root() / "configs" / "default.toml")
    assert settings.project.codename == "MANIP-RAAP"
    assert settings.compute.target_python == "3.11"
    assert settings.data.resolved_reference_subset() == (
        Path(project_root()) / "repositories" / "RAAP" / "datasets" / "droid_masked_images"
    )
