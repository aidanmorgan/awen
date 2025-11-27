"""Stage 1 (Extractor) output schema."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class TemporalMarker(BaseModel):
    """Temporal information about a fact."""

    type: str = Field(
        ...,
        description="Temporal type: current, historical, recurring, future",
    )
    reference: str | None = Field(
        default=None,
        description="Original temporal expression (e.g., 'last month', 'most weekends')",
    )


class ReferencedEntity(BaseModel):
    """An entity referenced in facts (pets, places, people, etc.)."""

    entity_id: str = Field(..., description="Unique identifier for this entity")
    mention: str = Field(..., description="How the entity was mentioned in text")
    inferred_type: str = Field(
        ..., description="Inferred entity type (e.g., 'Pet/Dog', 'Place/Location')"
    )
    confidence: float = Field(..., ge=0.0, le=1.0)


class Fact(BaseModel):
    """A person-centric fact extracted from conversation."""

    fact_id: str = Field(..., description="Unique identifier for this fact")
    fact_domain: str = Field(
        ...,
        description="Domain: pets, professional, family, interests, health, etc.",
    )
    surface_form: str = Field(..., description="Natural language representation of the fact")
    subject: str = Field(default="speaker", description="Subject of fact (always 'speaker')")
    relation_type: str = Field(
        ..., description="Type of relation (e.g., 'pet_ownership', 'activity/hobby')"
    )
    object_entities: list[str] = Field(
        default_factory=list, description="Entity IDs referenced in this fact"
    )
    confidence: float = Field(..., ge=0.0, le=1.0)
    temporal_marker: TemporalMarker | None = None
    references: list[str] = Field(
        default_factory=list,
        description="IDs of other facts this fact references or builds upon",
    )


class ExtractionMetadata(BaseModel):
    """Metadata about the extraction process."""

    model_version: str
    processing_time_ms: float
    fact_domains: list[str]
    entity_count: int
    fact_count: int


class RawFactSet(BaseModel):
    """Output from Stage 1 (Extractor): raw facts about the speaker.

    All facts have the speaker as the subject. Referenced entities (pets, places,
    people) are objects in the facts.
    """

    fragment_id: str
    speaker_id: str
    extraction_timestamp: datetime = Field(default_factory=datetime.utcnow)
    subject: dict[str, Any] = Field(
        default_factory=lambda: {"entity_id": "speaker", "type": "Person"}
    )
    referenced_entities: list[ReferencedEntity] = Field(default_factory=list)
    facts: list[Fact] = Field(default_factory=list)
    extraction_metadata: ExtractionMetadata | None = None

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "fragment_id": "550e8400-e29b-41d4-a716-446655440000",
                    "speaker_id": "user_12345",
                    "referenced_entities": [
                        {
                            "entity_id": "e1",
                            "mention": "Navi",
                            "inferred_type": "Pet/Dog",
                            "confidence": 0.99,
                        }
                    ],
                    "facts": [
                        {
                            "fact_id": "f1",
                            "fact_domain": "pets",
                            "surface_form": "User has a dog named Navi",
                            "subject": "speaker",
                            "relation_type": "pet_ownership",
                            "object_entities": ["e1"],
                            "confidence": 0.98,
                        }
                    ],
                }
            ]
        }
    }
