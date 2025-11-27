"""Stage 2 (Normalizer) output schema."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class Predicate(BaseModel):
    """An ontology predicate/property."""

    uri: str = Field(..., description="Full ontology URI (e.g., 'http://schema.org/givenName')")
    label: str = Field(..., description="Human-readable label (e.g., 'givenName')")
    schema_equivalent: str | None = Field(
        default=None, description="Equivalent Schema.org property if using custom predicate"
    )


class EntityReference(BaseModel):
    """Reference to a speaker or other entity."""

    entity_uuid: str = Field(..., description="UUID for this entity")
    type: str = Field(..., description="Ontology type (e.g., 'schema:Person', 'schema:Pet')")


class TemporalValidity(BaseModel):
    """Temporal validity period for a fact."""

    valid_from: str | None = Field(default=None, description="ISO date when fact became true")
    valid_to: str | None = Field(default=None, description="ISO date when fact ceased to be true")
    status: str = Field(default="current", description="Status: current, historical, future")


class ActivityPattern(BaseModel):
    """Pattern for recurring activities."""

    frequency: str = Field(..., description="Frequency: daily, weekly, monthly, etc.")
    regularity: str | None = Field(
        default=None, description="Original expression (e.g., 'most weekends')"
    )
    type: str = Field(default="recurring", description="Pattern type")


class Provenance(BaseModel):
    """Provenance information for a fact."""

    extracted_from: list[str] = Field(..., description="Source fact IDs from Stage 1")
    asserted_by: str | None = Field(default=None, description="Who asserted this fact")
    transformation: str = Field(..., description="Type of transformation applied")


class NormalizedEntity(BaseModel):
    """A normalized entity with ontology properties."""

    entity_uuid: str
    source_entity_id: str = Field(..., description="Original entity_id from Stage 1")
    canonical_name: str
    ontology_type: str = Field(..., description="e.g., 'schema:Pet', 'schema:Place'")
    properties: dict[str, Any] = Field(
        default_factory=dict,
        description="Entity properties mapped to ontology",
    )


class OntologyFact(BaseModel):
    """A fact mapped to ontology predicates.

    Subject is always the speaker (schema:Person).
    """

    fact_uuid: str
    source_fact_ids: list[str] = Field(..., description="Original fact IDs from Stage 1")
    fact_domain: str
    subject: EntityReference
    predicate: Predicate
    object: dict[str, Any] = Field(
        ..., description="Object: either entity reference or literal value"
    )
    confidence: float = Field(..., ge=0.0, le=1.0)
    temporal_validity: TemporalValidity | None = None
    activity_pattern: ActivityPattern | None = None
    activity_context: dict[str, Any] | None = None
    provenance: Provenance


class NormalizationMetadata(BaseModel):
    """Metadata about normalization."""

    model_version: str
    ontology_version: str
    processing_time_ms: float
    domains_processed: list[str]
    entity_count: int
    fact_count: int


class OntologyFactSet(BaseModel):
    """Output from Stage 2 (Normalizer): facts mapped to ontologies.

    All facts have speaker (schema:Person) as subject.
    """

    fragment_id: str
    speaker_id: str
    normalization_timestamp: datetime = Field(default_factory=datetime.utcnow)
    speaker_entity: EntityReference
    referenced_entities: list[NormalizedEntity] = Field(default_factory=list)
    ontology_facts: list[OntologyFact] = Field(default_factory=list)
    normalization_metadata: NormalizationMetadata | None = None

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "fragment_id": "550e8400-e29b-41d4-a716-446655440000",
                    "speaker_id": "user_12345",
                    "speaker_entity": {
                        "entity_uuid": "person_user_12345",
                        "type": "schema:Person",
                    },
                    "ontology_facts": [
                        {
                            "fact_uuid": "ont_fact_001",
                            "source_fact_ids": ["f1"],
                            "fact_domain": "pets",
                            "subject": {
                                "entity_uuid": "person_user_12345",
                                "type": "schema:Person",
                            },
                            "predicate": {
                                "uri": "http://example.org/hasPet",
                                "label": "hasPet",
                            },
                            "object": {
                                "entity_uuid": "pet_navi_001",
                                "type": "schema:Pet",
                            },
                            "confidence": 0.98,
                            "provenance": {
                                "extracted_from": ["f1"],
                                "transformation": "mapped_pet_ownership",
                            },
                        }
                    ],
                }
            ]
        }
    }
