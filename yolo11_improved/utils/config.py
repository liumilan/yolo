import os
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ModelConfig:
    num_classes: int = 80
    in_channels: int = 3
    depth: float = 0.33
    width: float = 0.50
    fusion_type: str = 'bifpn'
    attention_type: str = 'se'
    pretrained: bool = False


@dataclass
class TrainingConfig:
    epochs: int = 100
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    img_size: int = 640
    device: str = 'cuda'
    mixed_precision: bool = True
    gradient_clip_val: float = 10.0
    warmup_epochs: int = 3
    warmup_momentum: float = 0.8
    warmup_bias_lr: float = 0.1
    momentum: float = 0.937
    patience: int = 50
    save_period: int = 10


@dataclass
class DataConfig:
    train_path: str = 'data/train'
    val_path: str = 'data/val'
    test_path: str = 'data/test'
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    img_size: int = 640
    augment: bool = True
    mosaic: float = 1.0
    mixup: float = 0.0
    copy_paste: float = 0.0
    degrees: float = 0.0
    translate: float = 0.1
    scale: float = 0.5
    shear: float = 0.0
    perspective: float = 0.0
    flipud: float = 0.0
    fliplr: float = 0.5
    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    project_name: str = 'yolo11_improved'
    experiment_name: str = 'default'
    output_dir: str = 'runs'
    seed: int = 42
    deterministic: bool = False
    benchmark: bool = False


def get_default_config() -> Config:
    return Config()


def get_config(config_path: Optional[str] = None) -> Config:
    config = get_default_config()
    
    if config_path and os.path.exists(config_path):
        import yaml
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
            
        if 'model' in config_dict:
            for key, value in config_dict['model'].items():
                setattr(config.model, key, value)
                
        if 'training' in config_dict:
            for key, value in config_dict['training'].items():
                setattr(config.training, key, value)
                
        if 'data' in config_dict:
            for key, value in config_dict['data'].items():
                setattr(config.data, key, value)
                
        if 'project_name' in config_dict:
            config.project_name = config_dict['project_name']
        if 'experiment_name' in config_dict:
            config.experiment_name = config_dict['experiment_name']
        if 'output_dir' in config_dict:
            config.output_dir = config_dict['output_dir']
        if 'seed' in config_dict:
            config.seed = config_dict['seed']
        if 'deterministic' in config_dict:
            config.deterministic = config_dict['deterministic']
        if 'benchmark' in config_dict:
            config.benchmark = config_dict['benchmark']
            
    return config


def save_config(config: Config, output_path: str):
    import yaml
    from dataclasses import asdict
    
    config_dict = asdict(config)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)
