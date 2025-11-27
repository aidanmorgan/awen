#!/usr/bin/env python3
"""Generate synthetic training data for Stage 2 Ontology Normalization.

Stage 2 maps raw extracted facts to JSON-LD with Schema.org vocabulary.

Input: Raw facts (entities and relations from Stage 1)
Output: Valid JSON-LD conforming to Schema.org Person ontology

Usage:
    uv run python scripts/generate_stage2_data.py --count 10000 --output data/stage2_training.jsonl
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
    HIERARCHICAL_DOMAINS,
    GenerationConfig,
    Stage2Generator,
)


def generate_stage2_data(
    total_count: int,
    output_path: Path,
    model: str = "gpt-4.1-mini",
    batch_size: int = 5,
) -> None:
    """Generate Stage 2 training data and save to JSONL file.

    Args:
        total_count: Total number of examples to generate
        output_path: Path to save the JSONL file
        model: OpenAI model to use
        batch_size: Number of examples per API request
    """
    # Load API key
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY not found in environment")
        sys.exit(1)

    # Calculate examples per domain
    num_domains = len(HIERARCHICAL_DOMAINS)
    base_per_domain = total_count // num_domains
    remainder = total_count % num_domains

    print(f"Generating {total_count} Stage 2 training examples")
    print("Task: Raw Facts → JSON-LD (Schema.org)")
    print(f"Across {num_domains} domains ({base_per_domain}-{base_per_domain + 1} per domain)")
    print(f"Using model: {model}")
    print(f"Batch size: {batch_size}")
    print(f"Output: {output_path}")
    print()

    # Create generator
    config = GenerationConfig(
        count_per_request=batch_size,
        temperature=0.8,
        max_tokens=4000,
        validate_output=True,
    )
    generator = Stage2Generator(api_key=api_key, model=model, config=config)

    # Create output directory if needed
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Track statistics
    stats = {
        "total_generated": 0,
        "by_domain": {},
        "start_time": datetime.now().isoformat(),
        "model": model,
        "stage": 2,
        "task": "ontology_normalization",
    }

    # Generate and write examples
    with open(output_path, "w") as f:
        with tqdm(total=total_count, desc="Generating Stage 2") as pbar:
            for i, domain in enumerate(HIERARCHICAL_DOMAINS):
                # Add one extra example to first 'remainder' domains
                count_for_domain = base_per_domain + (1 if i < remainder else 0)

                if count_for_domain == 0:
                    continue

                domain_generated = 0
                attempts = 0
                max_attempts = (count_for_domain // batch_size + 2) * 3

                while domain_generated < count_for_domain and attempts < max_attempts:
                    attempts += 1
                    batch_count = min(batch_size, count_for_domain - domain_generated)

                    try:
                        examples = generator.generate(
                            domain=domain,
                            count=batch_count,
                        )

                        for example in examples:
                            if domain_generated >= count_for_domain:
                                break

                            # Format as training record
                            record = {
                                "input": example.raw_facts,
                                "output": example.jsonld,
                                "domain": example.domain,
                            }

                            f.write(json.dumps(record) + "\n")
                            domain_generated += 1
                            stats["total_generated"] += 1
                            pbar.update(1)

                    except Exception as e:
                        tqdm.write(f"Error generating for {domain}: {e}")
                        continue

                stats["by_domain"][domain] = domain_generated

    # Save statistics
    stats["end_time"] = datetime.now().isoformat()
    stats_path = output_path.with_suffix(".stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print()
    print("Stage 2 generation complete!")
    print(f"Total examples: {stats['total_generated']}")
    print(f"Output saved to: {output_path}")


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Generate Stage 2 training data (Facts → JSON-LD)")
    parser.add_argument(
        "--count",
        type=int,
        default=10000,
        help="Number of training examples to generate (default: 10000)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/stage2_training.jsonl"),
        help="Output file path",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gpt-4.1-mini",
        help="OpenAI model to use (default: gpt-4.1-mini)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=5,
        help="Examples per API request (default: 5)",
    )

    args = parser.parse_args()

    generate_stage2_data(
        total_count=args.count,
        output_path=args.output,
        model=args.model,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
