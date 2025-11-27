"""Stage 3 (Integrator) output schema."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class MergedEntity(BaseModel):
    """An entity in the integrated knowledge graph."""

    entity_uuid: str
    canonical_name: str
    entity_type: str = Field(..., description="Ontology type (e.g., 'schema:Person', 'schema:Pet')")
    properties: dict[str, Any] = Field(default_factory=dict)
    aliases: list[str] = Field(
        default_factory=list,
        description="Alternative names/mentions for this entity",
    )
    source_entity_ids: list[str] = Field(..., description="Original entity IDs that were merged")
    confidence: float = Field(..., ge=0.0, le=1.0)


class IntegratedFact(BaseModel):
    """A fact in the integrated knowledge graph."""

    fact_uuid: str
    subject_uuid: str = Field(..., description="UUID of subject entity")
    predicate_uri: str
    predicate_label: str
    object: dict[str, Any] = Field(
        ..., description="Object: entity reference, literal, or complex value"
    )
    confidence: float = Field(..., ge=0.0, le=1.0)
    temporal_validity: dict[str, Any] | None = None
    source_fact_ids: list[str] = Field(
        ..., description="Original fact UUIDs that contributed to this fact"
    )
    source_fragments: list[str] = Field(..., description="Fragment IDs this fact came from")
    last_updated: datetime = Field(default_factory=datetime.utcnow)


class ConflictResolution(BaseModel):
    """Information about how conflicts were resolved."""

    conflict_type: str = Field(
        ..., description="Type of conflict (e.g., 'value_mismatch', 'temporal_overlap')"
    )
    conflicting_facts: list[str] = Field(..., description="Fact UUIDs that conflicted")
    resolution_strategy: str = Field(
        ..., description="How it was resolved (e.g., 'latest_wins', 'highest_confidence')"
    )
    resolved_fact_uuid: str


class IntegrationMetadata(BaseModel):
    """Metadata about the integration process."""

    model_version: str
    processing_time_ms: float
    fragments_integrated: int
    entities_merged: int = Field(default=0, description="Number of entity merges performed")
    facts_merged: int = Field(default=0, description="Number of fact merges")
    conflicts_resolved: int = Field(default=0)


class IntegratedKnowledgeGraph(BaseModel):
    """Output from Stage 3 (Integrator): integrated knowledge graph.

    Represents the complete, merged knowledge about the speaker.
    """

    speaker_id: str
    speaker_entity_uuid: str
    integration_timestamp: datetime = Field(default_factory=datetime.utcnow)
    entities: list[MergedEntity] = Field(default_factory=list)
    facts: list[IntegratedFact] = Field(default_factory=list)
    conflict_resolutions: list[ConflictResolution] = Field(default_factory=list)
    integration_metadata: IntegrationMetadata | None = None
    source_fragments: list[str] = Field(
        default_factory=list,
        description="All fragment IDs that contributed to this graph",
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "speaker_id": "user_12345",
                    "speaker_entity_uuid": "person_user_12345",
                    "entities": [
                        {
                            "entity_uuid": "person_user_12345",
                            "canonical_name": "Speaker",
                            "entity_type": "schema:Person",
                            "properties": {},
                            "source_entity_ids": ["speaker"],
                            "confidence": 1.0,
                        },
                        {
                            "entity_uuid": "pet_navi_001",
                            "canonical_name": "Navi",
                            "entity_type": "schema:Pet",
                            "properties": {
                                "schema:name": "Navi",
                                "custom:species": "Dog",
                                "custom:breed": "Australian Shepherd",
                            },
                            "source_entity_ids": ["e1", "e2"],
                            "confidence": 0.99,
                        },
                    ],
                    "facts": [
                        {
                            "fact_uuid": "integrated_fact_001",
                            "subject_uuid": "person_user_12345",
                            "predicate_uri": "http://example.org/hasPet",
                            "predicate_label": "hasPet",
                            "object": {
                                "entity_uuid": "pet_navi_001",
                                "type": "schema:Pet",
                            },
                            "confidence": 0.98,
                            "source_fact_ids": ["ont_fact_001"],
                            "source_fragments": ["550e8400-e29b-41d4-a716-446655440000"],
                        }
                    ],
                    "source_fragments": ["550e8400-e29b-41d4-a716-446655440000"],
                }
            ]
        }
    }
