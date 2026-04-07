from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    # Base model
    model_name: str = "distilgpt2"
    hidden_dim: int = 768
    num_layers: int = 6
    split_layer: int = 3  # encoder gets layers [0, split_layer), decoder gets [split_layer, num_layers)

    # 2D image-word tokens
    image_size: int = 8
    image_channels: int = 1

    # Regularization
    lambda_sparse: float = 0.01    # L1 sparsity on image pixels
    lambda_tv: float = 0.005       # Total variation for spatial coherence
    lambda_entropy: float = 0.001  # Binary entropy to push toward 0/1

    # Training
    batch_size: int = 8
    seq_len: int = 64
    phase1_epochs: int = 5   # Bridge only
    phase2_epochs: int = 10  # Joint fine-tune
    bridge_lr: float = 3e-4
    gpt_lr: float = 3e-5
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    warmup_steps: int = 100

    # Data
    dataset_url: str = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    train_split: float = 0.9

    # Logging / checkpointing
    log_every: int = 50
    visualize_every: int = 200
    checkpoint_every_epoch: int = 1
    output_dir: Path = field(default_factory=lambda: Path("outputs"))
    checkpoint_dir: Path = field(default_factory=lambda: Path("outputs/checkpoints"))

    # Device
    device: str = "cpu"

    def __post_init__(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
