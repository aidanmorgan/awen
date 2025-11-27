#!/usr/bin/env python3
"""Generate synthetic training data for Stage 3 Entity Resolution.

Stage 3 determines whether two entity mentions refer to the same real-world entity.

Input: Two entity mentions with context
Output: Match decision (same entity or different)

This generator creates:
- Positive pairs: Same entity mentioned differently (name vs nickname, role, title)
- Negative pairs: Different entities (including hard negatives like same-name different people)

Usage:
    uv run python scripts/generate_stage3_data.py --count 20000 --output data/stage3_training.jsonl
    uv run python scripts/generate_stage3_data.py --count 5000 --model gpt-4o-mini --batch-size 20
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from awen.data_generation import (
    GenerationConfig,
    Stage3Generator,
)


def generate_stage3_data(
    total_count: int,
    output_path: Path,
    model: str = "gpt-4o-mini",
    batch_size: int = 20,
) -> None:
    """Generate Stage 3 training data using LLM and save to JSONL file.

    Args:
        total_count: Total number of examples to generate
        output_path: Path to save the JSONL file
        model: OpenAI model to use
        batch_size: Number of examples per API request
    """
    print(f"Generating {total_count} Stage 3 training examples")
    print("Task: Entity Pair → Match/No-Match")
    print(f"Method: LLM generation ({model})")
    print(f"Output: {output_path}")
    print()

    # Create output directory if needed
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load API key
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY not found in environment")
        print("Please set OPENAI_API_KEY in your .env file or environment")
        sys.exit(1)

    # Track statistics
    stats = {
        "total_generated": 0,
        "positive_pairs": 0,
        "negative_pairs": 0,
        "resolution_types": {},
        "start_time": datetime.now().isoformat(),
        "stage": 3,
        "task": "entity_resolution",
        "method": "llm",
        "model": model,
    }

    # Configure generator
    config = GenerationConfig(
        count_per_request=batch_size,
        temperature=0.9,
        max_tokens=6000,
        validate_output=True,
    )
    generator = Stage3Generator(api_key=api_key, model=model, config=config)

    # Generate using LLM
    examples = []
    with tqdm(total=total_count, desc="Generating Stage 3 (LLM)") as pbar:
        while len(examples) < total_count:
            batch = generator.generate(count=min(batch_size, total_count - len(examples)))
            examples.extend(batch)
            pbar.update(len(batch))

    examples = examples[:total_count]

    # Write to file
    with open(output_path, "w") as f:
        for example in examples:
            record = {
                "entity1": {
                    "mention": example.entity1.mention,
                    "type": example.entity1.entity_type,
                    "context": example.entity1.context,
                    "canonical_id": example.entity1.canonical_id,
                },
                "entity2": {
                    "mention": example.entity2.mention,
                    "type": example.entity2.entity_type,
                    "context": example.entity2.context,
                    "canonical_id": example.entity2.canonical_id,
                },
                "label": example.label,
                "resolution_type": example.resolution_type,
                "explanation": example.explanation,
            }

            f.write(json.dumps(record) + "\n")
            stats["total_generated"] += 1

            if example.label == 1:
                stats["positive_pairs"] += 1
            else:
                stats["negative_pairs"] += 1

            # Track resolution types
            res_type = example.resolution_type
            stats["resolution_types"][res_type] = stats["resolution_types"].get(res_type, 0) + 1

    # Save statistics
    stats["end_time"] = datetime.now().isoformat()
    stats_path = output_path.with_suffix(".stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print()
    print("Stage 3 generation complete!")
    print(f"Total examples: {stats['total_generated']}")
    print(f"Positive pairs (same entity): {stats['positive_pairs']}")
    print(f"Negative pairs (different): {stats['negative_pairs']}")
    print(f"Resolution types: {json.dumps(stats['resolution_types'], indent=2)}")
    print(f"Output saved to: {output_path}")


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Generate Stage 3 training data (Entity Resolution) using LLM"
    )
    parser.add_argument(
        "--count",
        type=int,
        default=20000,
        help="Number of training examples to generate (default: 20000)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/stage3_training.jsonl"),
        help="Output file path",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4o-mini",
        help="OpenAI model to use (default: gpt-4o-mini)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Examples per API request (default: 20)",
    )

    args = parser.parse_args()

    generate_stage3_data(
        total_count=args.count,
        output_path=args.output,
        model=args.model,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
