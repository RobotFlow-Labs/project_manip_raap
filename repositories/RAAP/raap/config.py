import os
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
import yaml

@dataclass
class ModelConfig:
    """Model configuration (oriented for TransformerRegressor training/validation)"""
    img_feature_dim: int = 512
    hidden_dim: int = 256

    # vision backbone
    vision_tower_name: str = "google/siglip2-base-patch16-384"
    freeze_vision_tower: bool = False

    # similar image retrieval/usage (K=0 means only target image)
    K: int = 3

    use_contact_point: bool = False

    # TransformerRegressor architecture
    num_layers: int = 6
    num_heads: int = 8
    dropout: float = 0.1

    # ablation experiment options: weight calculation
    # "full": similarity weight + learned gating (default)
    # "sim_only": only use similarity weight, no gating
    # "gating_only": only use learned gating, no similarity weight
    # "uniform": uniform average, neither similarity weight nor gating
    ablation_mode: str = "full"

@dataclass
class DataConfig:
    """Data configuration (shared for training/validation)"""
    # Dataset path - users should configure this
    data_path: str = "./datasets/droid_masked_images"
    
    # Image and batch settings
    img_size: int = 384
    batch_size: int = 4
    num_workers: int = 4
    augment: bool = True
    
    # Task and sampling settings
    task_filter: Optional[List[str]] = None
    samples_per_image: int = 5
    val_samples_per_image: int = 1
    top_k_within: int = 2
    top_k_cross: int = 5
    include_similar_tasks: bool = True
    
    @property
    def h5_features_path(self) -> str:
        """H5 feature file path (auto-generated based on data_path)"""
        return os.path.join(os.path.dirname(self.data_path), "droid_masked_images_features.h5")

@dataclass
class TrainingConfig:
    """Training configuration"""
    learning_rate: float = 1e-5
    weight_decay: float = 1e-5
    num_epochs: int = 50
    gradient_clip_norm: float = 1.0
    save_every_n_epochs: int = 10
    eval_every_n_epochs: int = 5
    early_stopping_patience: int = 20
    scheduler_type: str = "cosine"  # "cosine", "linear", "constant"


@dataclass
class LoggingConfig:
    project_name: str = "theta_transformer"
    experiment_name: str = "droid_theta_prediction"
    log_dir: str = "./logs"
    checkpoint_dir: str = "checkpoints"
    inference_output_dir: str = "./val/out"
    use_wandb: bool = False
    wandb_entity: Optional[str] = None
    log_every_n_steps: int = 100

@dataclass
class Config:
    
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)

    device: str = "auto"  # "auto", "cuda", "cpu"
    seed: int = 42

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'Config':
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        training_dict = dict(config_dict.get('training', {}))
        # Normalize scientific notation values that YAML may parse as strings.
        for key in ('learning_rate', 'weight_decay', 'gradient_clip_norm'):
            if key in training_dict and isinstance(training_dict[key], str):
                training_dict[key] = float(training_dict[key])
        for key in ('num_epochs', 'save_every_n_epochs', 'eval_every_n_epochs', 'early_stopping_patience'):
            if key in training_dict and isinstance(training_dict[key], str):
                training_dict[key] = int(training_dict[key])
        return cls(
            model=ModelConfig(**config_dict.get('model', {})),
            data=DataConfig(**config_dict.get('data', {})),
            training=TrainingConfig(**training_dict),
            logging=LoggingConfig(**config_dict.get('logging', {})),
            **{k: v for k, v in config_dict.items() if k not in ['model', 'data', 'training', 'logging']}
        )

    def to_yaml(self, yaml_path: str):
        config_dict = {
            'model': self.model.__dict__,
            'data': self.data.__dict__,
            'training': self.training.__dict__,
            'logging': self.logging.__dict__,
            'device': self.device,
            'seed': self.seed,
        }
        os.makedirs(os.path.dirname(yaml_path), exist_ok=True)
        with open(yaml_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'model': self.model.__dict__,
            'data': self.data.__dict__,
            'training': self.training.__dict__,
            'logging': self.logging.__dict__,
            'device': self.device,
            'seed': self.seed,
        }

def get_default_config() -> Config:
    """default configuration"""
    config = Config()
    config.data.task_filter = ["open_the_drawer"]
    return config

if __name__ == "__main__":
    #
    cfg = get_default_config()
    cfg.to_yaml("./configs/default_config.yaml")
    try:
        loaded = Config.from_yaml("./configs/default_config.yaml")
        print(f"Loaded config. batch_size={loaded.data.batch_size}, hidden_dim={loaded.model.hidden_dim}")
    except FileNotFoundError:
        print("Config file not found.")