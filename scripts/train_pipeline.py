#!/usr/bin/env python3
"""Run the full training pipeline for all three stages.

Usage:
    uv run python scripts/train_pipeline.py
    uv run python scripts/train_pipeline.py --stage1-only
    uv run python scripts/train_pipeline.py --model qwen
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from awen.training import (
    PipelineConfig,
    Stage1Config,
    Stage2Config,
    Stage3Config,
    TrainingPipeline,
)


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Train Awen fact extraction models")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/training_data_20k.jsonl"),
        help="Path to training data JSONL file",
    )
    parser.add_argument(
        "--model",
        choices=["qwen", "llama"],
        default="qwen",
        help="Base model family to use (default: qwen)",
    )
    parser.add_argument(
        "--stage1-only",
        action="store_true",
        help="Only train Stage 1",
    )
    parser.add_argument(
        "--stage2-only",
        action="store_true",
        help="Only train Stage 2",
    )
    parser.add_argument(
        "--stage3-only",
        action="store_true",
        help="Only train Stage 3",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Prepare data but don't train",
    )

    args = parser.parse_args()

    # Check data exists
    if not args.data.exists():
        print(f"Error: Training data not found: {args.data}")
        print("Generate it first with: uv run python scripts/generate_training_data.py")
        sys.exit(1)

    # Configure models based on choice
    if args.model == "qwen":
        stage1_model = "Qwen/Qwen2.5-1.5B-Instruct"
        stage2_model = "Qwen/Qwen2.5-1.5B-Instruct"  # Same model for faster training
        format_type = "chatml"
    else:  # llama
        stage1_model = "meta-llama/Llama-3.2-1B-Instruct"
        stage2_model = "meta-llama/Llama-3.2-1B-Instruct"  # Same model for faster training
        format_type = "llama"

    # Build config
    stage1_config = Stage1Config(
        base_model=stage1_model,
        format_type=format_type,
    )
    stage2_config = Stage2Config(
        base_model=stage2_model,
        format_type=format_type,
    )
    stage3_config = Stage3Config()

    # Determine which stages to train
    train_stage1 = True
    train_stage2 = True
    train_stage3 = True

    if args.stage1_only:
        train_stage2 = False
        train_stage3 = False
    elif args.stage2_only:
        train_stage1 = False
        train_stage3 = False
    elif args.stage3_only:
        train_stage1 = False
        train_stage2 = False

    config = PipelineConfig(
        stage1=stage1_config,
        stage2=stage2_config,
        stage3=stage3_config,
        train_stage1=train_stage1,
        train_stage2=train_stage2,
        train_stage3=train_stage3,
        training_data_path=args.data,
    )

    print("=" * 60)
    print("Awen Training Pipeline")
    print("=" * 60)
    print(f"Training data: {args.data}")
    print(f"Model family: {args.model}")
    print(f"Stage 1: {'Yes' if train_stage1 else 'No'} ({stage1_model})")
    print(f"Stage 2: {'Yes' if train_stage2 else 'No'} ({stage2_model})")
    print(f"Stage 3: {'Yes' if train_stage3 else 'No'}")
    print("=" * 60)

    if args.dry_run:
        print("\nDry run mode - preparing data only\n")
        from awen.training import Stage1Trainer

        trainer = Stage1Trainer(config.stage1)
        counts = trainer.prepare_data(config.training_data_path)
        print(f"Prepared Stage 1 data: {counts}")
        return

    # Run pipeline
    pipeline = TrainingPipeline(config)
    results = pipeline.run()

    # Print summary
    print("\n" + "=" * 60)
    print("Training Summary")
    print("=" * 60)

    for stage in ["stage1", "stage2", "stage3"]:
        if stage in results:
            stage_results = results[stage]
            print(f"\n{stage.upper()}:")
            if "training_time_seconds" in stage_results:
                time_h = stage_results["training_time_seconds"] / 3600
                print(f"  Training time: {time_h:.1f} hours")
            if "metrics" in stage_results:
                metrics = stage_results["metrics"]
                if "passes_criteria" in metrics:
                    status = "PASS" if metrics["passes_criteria"] else "FAIL"
                    print(f"  Success criteria: {status}")
                if "fact_recall" in metrics:
                    print(f"  Fact recall: {metrics['fact_recall']:.1%}")
                if "entity_recall" in metrics:
                    print(f"  Entity detection: {metrics['entity_recall']:.1%}")

    if "pipeline" in results:
        total_h = results["pipeline"]["total_time_seconds"] / 3600
        print(f"\nTotal training time: {total_h:.1f} hours")


if __name__ == "__main__":
    main()
