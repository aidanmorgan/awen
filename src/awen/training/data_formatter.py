"""Data formatting utilities for training each stage model.

Stage 1 (Fact Extractor): ConversationFragment -> RawFactSet
Stage 2 (Ontology Normalizer): RawFactSet -> JSON-LD
Stage 3 (Entity Resolution): Entity pairs -> Match/No-Match
"""

import json
import random
from pathlib import Path
from typing import Any

# Stage 1: Instruction format for fact extraction
STAGE1_SYSTEM_PROMPT = """You are a fact extraction assistant. Given a first-person statement from a conversation, extract all explicitly stated facts about the speaker.

For each fact, identify:
- The domain (e.g., identity.core, relationships.family, professional.employment)
- The relation type (e.g., has_name, has_age, lives_in, works_at)
- A natural language surface form
- Any referenced entities (people, places, pets, organizations)
- Temporal marker if present (current, historical, recurring, future)

Output valid JSON with entities and facts arrays. The speaker is always the subject of facts."""


def format_stage1_example(record: dict[str, Any]) -> dict[str, str]:
    """Format a training record as instruction/response pair for Stage 1.

    Args:
        record: Training record with fragment and expected_output

    Returns:
        Dict with 'instruction' and 'response' keys
    """
    text = record["fragment"]["text"]

    # Build the expected output JSON
    output = {
        "entities": record["expected_output"]["referenced_entities"],
        "facts": record["expected_output"]["facts"],
    }

    instruction = f'Extract all facts about the speaker from this statement:\n\n"{text}"'
    response = json.dumps(output, indent=2)

    return {
        "system": STAGE1_SYSTEM_PROMPT,
        "instruction": instruction,
        "response": response,
    }


def format_stage1_chatml(record: dict[str, Any]) -> str:
    """Format as ChatML for training.

    Args:
        record: Training record

    Returns:
        ChatML formatted string
    """
    formatted = format_stage1_example(record)

    return f"""<|im_start|>system
{formatted['system']}<|im_end|>
<|im_start|>user
{formatted['instruction']}<|im_end|>
<|im_start|>assistant
{formatted['response']}<|im_end|>"""


def format_stage1_llama(record: dict[str, Any]) -> str:
    """Format for Llama-style instruction tuning.

    Args:
        record: Training record

    Returns:
        Llama formatted string
    """
    formatted = format_stage1_example(record)

    return f"""<s>[INST] <<SYS>>
{formatted['system']}
<</SYS>>

{formatted['instruction']} [/INST] {formatted['response']} </s>"""


def prepare_stage1_dataset(
    input_path: Path,
    output_dir: Path,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    format_type: str = "chatml",
    seed: int = 42,
) -> dict[str, int]:
    """Prepare Stage 1 training dataset.

    Args:
        input_path: Path to training_data.jsonl
        output_dir: Directory to save formatted datasets
        train_ratio: Ratio for training split
        val_ratio: Ratio for validation split
        format_type: 'chatml' or 'llama'
        seed: Random seed for reproducibility

    Returns:
        Dict with split counts
    """
    random.seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load all records
    records = []
    with open(input_path) as f:
        for line in f:
            records.append(json.loads(line))

    # Shuffle
    random.shuffle(records)

    # Split
    n = len(records)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    splits = {
        "train": records[:train_end],
        "valid": records[train_end:val_end],
        "test": records[val_end:],
    }

    # Format and save
    formatter = format_stage1_chatml if format_type == "chatml" else format_stage1_llama

    counts = {}
    for split_name, split_records in splits.items():
        output_path = output_dir / f"{split_name}.jsonl"
        with open(output_path, "w") as f:
            for record in split_records:
                formatted = {"text": formatter(record)}
                f.write(json.dumps(formatted) + "\n")
        counts[split_name] = len(split_records)

    # Save metadata
    metadata = {
        "source": str(input_path),
        "format_type": format_type,
        "splits": counts,
        "seed": seed,
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    return counts


# Stage 2: Ontology Normalizer formatting
STAGE2_SYSTEM_PROMPT = """You are an ontology normalization assistant. Given raw extracted facts, transform them into valid JSON-LD conforming to Schema.org Person vocabulary.

Map fact domains to Schema.org properties:
- identity.core -> schema:name, schema:birthDate, schema:gender
- relationships.family -> schema:spouse, schema:children, schema:parent
- professional.employment -> schema:worksFor, schema:jobTitle
- living.residence -> schema:homeLocation, schema:address
- education.formal -> schema:alumniOf, schema:hasCredential
- possessions.pets -> custom:hasPet (extended vocabulary)

Output valid JSON-LD with @context, @type, and properties."""


# Stage 3: Entity Resolution formatting
STAGE3_SYSTEM_PROMPT = """You are an entity resolution assistant. Given two entity mentions with their contexts, determine if they refer to the same real-world entity.

Consider:
- Name similarity and variations
- Contextual clues (relationships, locations, timeframes)
- Type compatibility

Output: {"match": true/false, "confidence": 0.0-1.0, "reason": "explanation"}"""


def format_stage3_example(
    entity1: dict[str, Any],
    entity2: dict[str, Any],
    is_match: bool,
    confidence: float,
    reason: str,
) -> dict[str, str]:
    """Format Stage 3 entity resolution training example.

    Args:
        entity1: First entity with context
        entity2: Second entity with context
        is_match: Whether entities match
        confidence: Confidence score
        reason: Explanation

    Returns:
        Dict with instruction and response
    """
    instruction = f"""Do these two entities refer to the same person/thing?

Entity 1: {json.dumps(entity1, indent=2)}

Entity 2: {json.dumps(entity2, indent=2)}"""

    response = json.dumps(
        {
            "match": is_match,
            "confidence": confidence,
            "reason": reason,
        },
        indent=2,
    )

    return {
        "system": STAGE3_SYSTEM_PROMPT,
        "instruction": instruction,
        "response": response,
    }
