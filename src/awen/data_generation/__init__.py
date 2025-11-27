"""Data generation module for synthetic training data using LLM.

Provides generators for all three training stages:
- Stage 1: LLMFragmentGenerator - Text to fact extraction pairs
- Stage 2: Stage2Generator - Facts to JSON-LD normalization pairs
- Stage 3: Stage3Generator - Entity resolution pairs with coreference
"""

from .llm_fragment_generator import (
    DOMAIN_DESCRIPTIONS,
    DOMAIN_WEIGHTS,
    FEW_SHOT_EXAMPLES,
    HIERARCHICAL_DOMAINS,
    NEGATIVE_EXAMPLES,
    PERSONA_COMPONENTS,
    TEMPORAL_WEIGHTS,
    TRAINING_DATA_SYSTEM_PROMPT,
    GenerationConfig,
    LLMFragmentGenerator,
    Persona,
    TemporalType,
    TrainingExample,
    build_training_data_prompt,
    contains_first_person,
    generate_random_persona,
    get_top_level_domain,
    select_domain,
    select_temporal_type,
    validate_fragment,
)
from .stage_generators import (
    EntityMention,
    Stage2Example,
    Stage2Generator,
    Stage3Example,
    Stage3Generator,
)

__all__ = [
    # Core constants
    "DOMAIN_DESCRIPTIONS",
    "DOMAIN_WEIGHTS",
    "FEW_SHOT_EXAMPLES",
    "HIERARCHICAL_DOMAINS",
    "NEGATIVE_EXAMPLES",
    "PERSONA_COMPONENTS",
    "TEMPORAL_WEIGHTS",
    "TRAINING_DATA_SYSTEM_PROMPT",
    # Stage 1 Generator (Fact Extraction)
    "GenerationConfig",
    "LLMFragmentGenerator",
    "Persona",
    "TemporalType",
    "TrainingExample",
    "build_training_data_prompt",
    "contains_first_person",
    "generate_random_persona",
    "get_top_level_domain",
    "select_domain",
    "select_temporal_type",
    "validate_fragment",
    # Stage 2 Generator (Ontology Normalization)
    "Stage2Example",
    "Stage2Generator",
    # Stage 3 Generator (Entity Resolution)
    "EntityMention",
    "Stage3Example",
    "Stage3Generator",
]
