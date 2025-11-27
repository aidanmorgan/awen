#!/usr/bin/env python3
"""Generate synthetic training data using the LLM fragment generator.

This script generates training examples with input statements and expected
fact extractions for training the small LLM models.

Usage:
    uv run python scripts/generate_training_data.py --count 10000 --output data/training_data.jsonl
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
    LLMFragmentGenerator,
)


def generate_training_data(
    total_count: int,
    output_path: Path,
    model: str = "gpt-4.1-mini",
    batch_size: int = 10,
) -> None:
    """Generate training data and save to JSONL file.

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
        print("Please set it in .env file or environment variable")
        sys.exit(1)

    # Calculate examples per domain
    num_domains = len(HIERARCHICAL_DOMAINS)
    base_per_domain = total_count // num_domains
    remainder = total_count % num_domains

    print(f"Generating {total_count} training examples")
    print(f"Across {num_domains} domains ({base_per_domain}-{base_per_domain + 1} per domain)")
    print(f"Using model: {model}")
    print(f"Batch size: {batch_size}")
    print(f"Output: {output_path}")
    print()

    # Create generator
    config = GenerationConfig(
        count_per_request=batch_size,
        temperature=0.9,
        max_tokens=4000,
        validate_output=True,
    )
    generator = LLMFragmentGenerator(api_key=api_key, model=model, config=config)

    # Create output directory if needed
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Track statistics
    stats = {
        "total_generated": 0,
        "total_facts": 0,
        "total_entities": 0,
        "by_domain": {},
        "start_time": datetime.now().isoformat(),
        "model": model,
    }

    # Generate and write examples
    with open(output_path, "w") as f:
        with tqdm(total=total_count, desc="Generating") as pbar:
            for i, domain in enumerate(HIERARCHICAL_DOMAINS):
                # Add one extra example to first 'remainder' domains
                count_for_domain = base_per_domain + (1 if i < remainder else 0)

                if count_for_domain == 0:
                    continue

                # Generate in batches
                domain_generated = 0
                attempts = 0
                max_attempts = (count_for_domain // batch_size + 2) * 3  # Allow retries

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

                            # Convert to JSON-serializable format
                            record = {
                                "fragment": {
                                    "text": example.fragment.text,
                                    "speaker_id": example.fragment.speaker_id,
                                    "context": example.fragment.context,
                                    "fragment_id": example.fragment.fragment_id,
                                },
                                "expected_output": {
                                    "fragment_id": example.expected_output.fragment_id,
                                    "speaker_id": example.expected_output.speaker_id,
                                    "referenced_entities": [
                                        {
                                            "entity_id": e.entity_id,
                                            "mention": e.mention,
                                            "inferred_type": e.inferred_type,
                                            "confidence": e.confidence,
                                        }
                                        for e in example.expected_output.referenced_entities
                                    ],
                                    "facts": [
                                        {
                                            "fact_id": fact.fact_id,
                                            "fact_domain": fact.fact_domain,
                                            "relation_type": fact.relation_type,
                                            "surface_form": fact.surface_form,
                                            "subject": fact.subject,
                                            "object_entities": fact.object_entities,
                                            "temporal_marker": (
                                                {
                                                    "type": fact.temporal_marker.type,
                                                    "reference": fact.temporal_marker.reference,
                                                }
                                                if fact.temporal_marker
                                                else None
                                            ),
                                            "confidence": fact.confidence,
                                        }
                                        for fact in example.expected_output.facts
                                    ],
                                },
                                "domain": domain,
                            }

                            f.write(json.dumps(record) + "\n")
                            domain_generated += 1
                            stats["total_generated"] += 1
                            stats["total_facts"] += len(example.expected_output.facts)
                            stats["total_entities"] += len(
                                example.expected_output.referenced_entities
                            )
                            pbar.update(1)

                    except Exception as e:
                        tqdm.write(f"Error generating for {domain}: {e}")
                        continue

                # Track domain stats
                stats["by_domain"][domain] = domain_generated

    # Save statistics
    stats["end_time"] = datetime.now().isoformat()
    stats_path = output_path.with_suffix(".stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print()
    print("Generation complete!")
    print(f"Total examples: {stats['total_generated']}")
    print(f"Total facts: {stats['total_facts']}")
    print(f"Total entities: {stats['total_entities']}")
    print(
        f"Average facts per example: {stats['total_facts'] / max(stats['total_generated'], 1):.2f}"
    )
    print(f"Output saved to: {output_path}")
    print(f"Statistics saved to: {stats_path}")


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic training data for fact extraction models"
    )
    parser.add_argument(
        "--count",
        type=int,
        default=10000,
        help="Number of training examples to generate (default: 10000)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/training_data.jsonl"),
        help="Output file path (default: data/training_data.jsonl)",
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
        default=10,
        help="Examples per API request (default: 10)",
    )

    args = parser.parse_args()

    generate_training_data(
        total_count=args.count,
        output_path=args.output,
        model=args.model,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
