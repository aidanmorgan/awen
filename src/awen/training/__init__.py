"""Training module for Awen fact extraction models.

Provides LoRA fine-tuning pipeline for all three stages:
- Stage 1: Fact Extractor (Qwen2.5-1.5B or Llama-3.2-1B)
- Stage 2: Ontology Normalizer (3-4B model)
- Stage 3: Entity Resolution (1B BERT-based)
"""

from .config import (
    LoRAConfig,
    PipelineConfig,
    Stage1Config,
    Stage2Config,
    Stage3Config,
    TrainingConfig,
)
from .evaluation import (
    Stage1Metrics,
    Stage2Metrics,
    Stage3Metrics,
    compute_stage1_metrics,
)
from .trainer import (
    Stage1Trainer,
    Stage2Trainer,
    Stage3Trainer,
    TrainingPipeline,
)

__all__ = [
    # Config
    "LoRAConfig",
    "PipelineConfig",
    "Stage1Config",
    "Stage2Config",
    "Stage3Config",
    "TrainingConfig",
    # Evaluation
    "Stage1Metrics",
    "Stage2Metrics",
    "Stage3Metrics",
    "compute_stage1_metrics",
    # Trainers
    "Stage1Trainer",
    "Stage2Trainer",
    "Stage3Trainer",
    "TrainingPipeline",
]
