# Awen

Awen turns casual conversation into structured knowledge about people.

> **About the name**: *Awen* is a Welsh/Celtic word representing the flow of poetic inspiration and divine knowledge. Just as awen embodies the transformation of raw inspiration into creative expression, Awen transforms conversational fragments into structured knowledge.

## What it does

If you tell Awen "I have a dog named Navi and I work at Stripe in San Francisco", it extracts that information and remembers:
- You have a pet (a dog named Navi)
- Your employer (Stripe)
- Your location (San Francisco)

It stores this in a knowledge graph - basically a database that understands how different facts relate to each other. Later, it can answer questions like "What pets does this person have?" or "Where do they work?"

## Why this exists

Personal AI assistants need to remember things about you, but most systems today either:
- Dump everything into vector search and hope for the best
- Rely on giant context windows that cost a fortune
- Can't distinguish between "my sister Sarah" and "my coworker Sarah"

Awen takes a different approach: extract the facts, normalize them to standard formats, and build an actual graph. It's more work upfront but gives you better recall and the ability to query specific relationships.

## How it works

The system runs in three stages:

**Stage 1: Fact Extraction**
A small language model (Qwen2.5-1.5B) reads conversational text and pulls out facts about the speaker. It identifies entities (people, places, pets, companies) and relationships between them.

**Stage 2: Ontology Normalization**
A slightly larger model (Qwen2.5-3B) takes those raw facts and maps them to Schema.org vocabulary - a standard way to represent information about people. This means "I have a dog" becomes `schema:hasPet` instead of some custom format we made up.

**Stage 3: Entity Resolution**
A sentence transformer model figures out when two mentions refer to the same thing. If you mention "Sarah" in one conversation and "my sister Sarah" in another, it knows those are the same person and merges them.

## Technical details

- Built for Apple Silicon using MLX framework (runs locally, no cloud needed)
- Uses LoRA fine-tuning to train small, fast models on specific tasks
- Generates synthetic training data with GPT-4 to avoid manual labeling
- Person-centric design - facts are always about the speaker, not random entities
- All models are ~1-3B parameters, designed to run on consumer hardware

## Project status

This is research code. It works, but it's not a product. We're figuring out if this approach is better than just throwing everything into embeddings.

## Setup

Requires Python 3.10+ and a Mac with Apple Silicon (M1/M2/M3).

```bash
# Install dependencies
uv sync

# Generate training data
uv run python scripts/generate_training_data.py --count 10000

# Train all three stages
uv run python scripts/train_pipeline.py

# Run inference
uv run python scripts/run_inference.py "I moved to Oakland last year"
```

## What's included

- `src/awen/` - Core library (data generation, training, inference)
- `scripts/` - CLI tools for training and data generation
- `tests/` - Test suite (schemas, evaluation, data generation)
- `data/` - Training data (generated, not included in repo)
- `models/` - Trained model weights (generated locally)

## Performance targets

**Stage 1 (Fact Extraction)**
- Fact recall: ≥85%
- Entity detection: ≥88%
- Inference: <500ms

**Stage 2 (Ontology Normalization)**
- Schema.org compliance: ≥92%
- Domain mapping accuracy: ≥90%
- Inference: <600ms

**Stage 3 (Entity Resolution)**
- Resolution accuracy: ≥93%
- Graph merge: <100ms

## Development

```bash
# Install with dev dependencies
uv sync --extra dev

# Run tests
uv run pytest

# Type checking
uv run mypy src/

# Linting and formatting
uv run ruff check src/ tests/
uv run black src/ tests/
```

## License

MIT - do whatever you want with it.
