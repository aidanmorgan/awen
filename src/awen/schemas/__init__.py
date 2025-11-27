"""Awen schema definitions."""

from .input import ConversationFragment
from .stage1 import (
    ExtractionMetadata,
    Fact,
    RawFactSet,
    ReferencedEntity,
    TemporalMarker,
)
from .stage2 import (
    ActivityPattern,
    EntityReference,
    NormalizationMetadata,
    NormalizedEntity,
    OntologyFact,
    OntologyFactSet,
    Predicate,
    Provenance,
    TemporalValidity,
)
from .stage3 import (
    ConflictResolution,
    IntegratedFact,
    IntegratedKnowledgeGraph,
    IntegrationMetadata,
    MergedEntity,
)

__all__ = [
    # Input
    "ConversationFragment",
    # Stage 1
    "RawFactSet",
    "Fact",
    "ReferencedEntity",
    "TemporalMarker",
    "ExtractionMetadata",
    # Stage 2
    "OntologyFactSet",
    "OntologyFact",
    "Predicate",
    "EntityReference",
    "NormalizedEntity",
    "TemporalValidity",
    "ActivityPattern",
    "Provenance",
    "NormalizationMetadata",
    # Stage 3
    "IntegratedKnowledgeGraph",
    "IntegratedFact",
    "MergedEntity",
    "ConflictResolution",
    "IntegrationMetadata",
]
