"""Type definitions for training module.

Provides structured types for training results and configurations
to improve type safety throughout the training pipeline.
"""

from pydantic import BaseModel, Field


class LoRAConfig(BaseModel):
    """LoRA configuration parameters."""

    rank: int = Field(..., description="LoRA rank dimension")
    alpha: int = Field(..., description="LoRA alpha parameter")
    dropout: float = Field(..., description="Dropout rate for LoRA layers")


class TrainingResult(BaseModel):
    """Result from model training.

    Returned by all three stage trainers' train() methods.
    """

    stage: str = Field(..., description="Training stage (stage1, stage2, stage3)")
    model: str = Field(..., description="Base model identifier")
    training_time_seconds: float = Field(..., description="Total training time in seconds")
    output_dir: str = Field(..., description="Output directory path")
    adapter_path: str = Field(..., description="Path to trained LoRA adapters")
    num_iters: int = Field(..., description="Number of training iterations performed")
    lora_config: LoRAConfig | None = Field(
        default=None, description="LoRA configuration used for training"
    )

    class Config:
        """Pydantic model configuration."""

        frozen = False  # Allow modification for backward compatibility
