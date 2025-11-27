"""Training configuration for each stage model.

Based on documentation specifications:
- Stage 1: Qwen2.5-1.5B or Llama-3.2-1B, LoRA rank=16
- Stage 2: 3-4B parameter model
- Stage 3: 1B BERT-based for entity resolution
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal


@dataclass
class LoRAConfig:
    """LoRA fine-tuning configuration."""

    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )


@dataclass
class TrainingConfig:
    """Training hyperparameters."""

    learning_rate: float = 2e-5
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    num_epochs: int = 3
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_seq_length: int = 2048
    lr_scheduler: str = "cosine"
    save_steps: int = 500
    eval_steps: int = 100
    logging_steps: int = 10
    seed: int = 42


@dataclass
class Stage1Config:
    """Stage 1 Fact Extractor configuration."""

    # Model options (from docs)
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    # Alternative: "meta-llama/Llama-3.2-1B-Instruct"

    # Data paths
    data_dir: Path = field(default_factory=lambda: Path("data/stage1"))
    output_dir: Path = field(default_factory=lambda: Path("models/stage1"))

    # LoRA config (from docs: rank=16, alpha=32, dropout=0.05)
    lora: LoRAConfig = field(default_factory=LoRAConfig)

    # Training config
    training: TrainingConfig = field(default_factory=TrainingConfig)

    # Evaluation thresholds (from docs)
    fact_recall_threshold: float = 0.85
    entity_detection_threshold: float = 0.88
    latency_threshold_ms: float = 500.0

    # Format type for instruction tuning
    format_type: Literal["chatml", "llama"] = "chatml"


@dataclass
class Stage2Config:
    """Stage 2 Ontology Normalizer configuration."""

    # Model (using 1.5B for faster training, can upgrade to 3B if needed)
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    # Alternative: "Qwen/Qwen2.5-3B-Instruct" for higher capacity

    # Data paths
    data_dir: Path = field(default_factory=lambda: Path("data/stage2"))
    output_dir: Path = field(default_factory=lambda: Path("models/stage2"))

    # LoRA config
    lora: LoRAConfig = field(default_factory=LoRAConfig)

    # Training config (slightly different for larger model)
    training: TrainingConfig = field(
        default_factory=lambda: TrainingConfig(
            batch_size=2,
            gradient_accumulation_steps=8,
        )
    )

    # Evaluation thresholds (from docs)
    ontology_compliance_threshold: float = 0.92
    domain_mapping_threshold: float = 0.90
    latency_threshold_ms: float = 600.0

    format_type: Literal["chatml", "llama"] = "chatml"


@dataclass
class Stage3Config:
    """Stage 3 Entity Resolution configuration."""

    # Model - using same LLM as Stages 1 and 2
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct"

    # Data paths
    data_dir: Path = field(default_factory=lambda: Path("data/stage3_mlx"))
    output_dir: Path = field(default_factory=lambda: Path("models/stage3"))

    # LoRA config
    lora: LoRAConfig = field(default_factory=lambda: LoRAConfig())

    # Training config
    training: TrainingConfig = field(
        default_factory=lambda: TrainingConfig(
            learning_rate=5e-5,
            batch_size=4,
            num_epochs=3,
        )
    )

    # Evaluation thresholds (from docs)
    resolution_accuracy_threshold: float = 0.93
    resolution_latency_threshold_ms: float = 200.0
    merge_latency_threshold_ms: float = 100.0


@dataclass
class PipelineConfig:
    """Full training pipeline configuration."""

    stage1: Stage1Config = field(default_factory=Stage1Config)
    stage2: Stage2Config = field(default_factory=Stage2Config)
    stage3: Stage3Config = field(default_factory=Stage3Config)

    # Pipeline settings
    train_stage1: bool = True
    train_stage2: bool = True
    train_stage3: bool = True

    # Paths
    training_data_path: Path = field(default_factory=lambda: Path("data/training_data_20k.jsonl"))
    logs_dir: Path = field(default_factory=lambda: Path("logs/training"))

    # Device settings
    device: str = "mps"  # Apple Silicon

    def __post_init__(self) -> None:
        """Ensure directories exist."""
        self.logs_dir.mkdir(parents=True, exist_ok=True)
