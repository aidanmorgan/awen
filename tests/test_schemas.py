"""Tests for schema definitions."""

from datetime import datetime

import pytest

from awen.schemas import (
    ConversationFragment,
    Fact,
    IntegratedKnowledgeGraph,
    MergedEntity,
    OntologyFact,
    OntologyFactSet,
    Predicate,
    RawFactSet,
    ReferencedEntity,
    TemporalMarker,
)


class TestConversationFragment:
    """Test ConversationFragment schema."""

    def test_basic_creation(self) -> None:
        """Test basic fragment creation."""
        fragment = ConversationFragment(
            text="I have two dogs, Navi and Kovu",
            speaker_id="user_12345",
        )
        assert fragment.text == "I have two dogs, Navi and Kovu"
        assert fragment.speaker_id == "user_12345"
        assert fragment.fragment_id  # Auto-generated UUID
        assert isinstance(fragment.timestamp, datetime)

    def test_with_context(self) -> None:
        """Test fragment with optional context."""
        fragment = ConversationFragment(
            text="They're both rescues",
            speaker_id="user_12345",
            context="Discussing pets",
        )
        assert fragment.context == "Discussing pets"

    def test_json_serialization(self) -> None:
        """Test JSON serialization round-trip."""
        fragment = ConversationFragment(
            text="I have two dogs",
            speaker_id="user_12345",
        )
        json_str = fragment.model_dump_json()
        reconstructed = ConversationFragment.model_validate_json(json_str)
        assert reconstructed.text == fragment.text
        assert reconstructed.speaker_id == fragment.speaker_id


class TestRawFactSet:
    """Test RawFactSet schema (Stage 1 output)."""

    def test_basic_fact_set(self) -> None:
        """Test basic fact set creation."""
        fact_set = RawFactSet(
            fragment_id="test-fragment-1",
            speaker_id="user_12345",
        )
        assert fact_set.fragment_id == "test-fragment-1"
        assert fact_set.speaker_id == "user_12345"
        assert fact_set.subject["entity_id"] == "speaker"
        assert fact_set.subject["type"] == "Person"

    def test_with_entities_and_facts(self) -> None:
        """Test fact set with entities and facts."""
        entity = ReferencedEntity(
            entity_id="e1",
            mention="Navi",
            inferred_type="Pet/Dog",
            confidence=0.99,
        )
        fact = Fact(
            fact_id="f1",
            fact_domain="pets",
            surface_form="User has a dog named Navi",
            relation_type="pet_ownership",
            object_entities=["e1"],
            confidence=0.98,
        )
        fact_set = RawFactSet(
            fragment_id="test-fragment-1",
            speaker_id="user_12345",
            referenced_entities=[entity],
            facts=[fact],
        )
        assert len(fact_set.referenced_entities) == 1
        assert len(fact_set.facts) == 1
        assert fact_set.facts[0].subject == "speaker"

    def test_temporal_marker(self) -> None:
        """Test fact with temporal marker."""
        temporal = TemporalMarker(type="recurring", reference="most weekends")
        fact = Fact(
            fact_id="f1",
            fact_domain="interests",
            surface_form="User goes hiking",
            relation_type="activity/hobby",
            confidence=0.95,
            temporal_marker=temporal,
        )
        assert fact.temporal_marker is not None
        assert fact.temporal_marker.type == "recurring"
        assert fact.temporal_marker.reference == "most weekends"

    def test_json_serialization(self) -> None:
        """Test JSON serialization of fact set."""
        fact_set = RawFactSet(
            fragment_id="test-fragment-1",
            speaker_id="user_12345",
            facts=[
                Fact(
                    fact_id="f1",
                    fact_domain="pets",
                    surface_form="User has a dog",
                    relation_type="pet_ownership",
                    confidence=0.98,
                )
            ],
        )
        json_str = fact_set.model_dump_json()
        reconstructed = RawFactSet.model_validate_json(json_str)
        assert reconstructed.fragment_id == fact_set.fragment_id
        assert len(reconstructed.facts) == 1


class TestOntologyFactSet:
    """Test OntologyFactSet schema (Stage 2 output)."""

    def test_basic_ontology_fact_set(self) -> None:
        """Test basic ontology fact set creation."""
        from awen.schemas import EntityReference, NormalizedEntity, Provenance

        fact_set = OntologyFactSet(
            fragment_id="test-fragment-1",
            speaker_id="user_12345",
            speaker_entity=EntityReference(
                entity_uuid="person_user_12345",
                type="schema:Person",
            ),
        )
        assert fact_set.speaker_entity.entity_uuid == "person_user_12345"
        assert fact_set.speaker_entity.type == "schema:Person"

    def test_ontology_fact_with_predicate(self) -> None:
        """Test ontology fact with proper predicate."""
        from awen.schemas import EntityReference, Provenance

        predicate = Predicate(
            uri="http://example.org/hasPet",
            label="hasPet",
            schema_equivalent="schema:owns",
        )
        fact = OntologyFact(
            fact_uuid="ont_fact_001",
            source_fact_ids=["f1"],
            fact_domain="pets",
            subject=EntityReference(
                entity_uuid="person_user_12345",
                type="schema:Person",
            ),
            predicate=predicate,
            object={"entity_uuid": "pet_navi_001", "type": "schema:Pet"},
            confidence=0.98,
            provenance=Provenance(
                extracted_from=["f1"],
                transformation="mapped_pet_ownership",
            ),
        )
        assert fact.predicate.uri == "http://example.org/hasPet"
        assert fact.predicate.label == "hasPet"
        assert fact.subject.type == "schema:Person"

    def test_json_serialization(self) -> None:
        """Test JSON serialization of ontology fact set."""
        from awen.schemas import EntityReference

        fact_set = OntologyFactSet(
            fragment_id="test-fragment-1",
            speaker_id="user_12345",
            speaker_entity=EntityReference(
                entity_uuid="person_user_12345",
                type="schema:Person",
            ),
        )
        json_str = fact_set.model_dump_json()
        reconstructed = OntologyFactSet.model_validate_json(json_str)
        assert reconstructed.fragment_id == fact_set.fragment_id


class TestIntegratedKnowledgeGraph:
    """Test IntegratedKnowledgeGraph schema (Stage 3 output)."""

    def test_basic_knowledge_graph(self) -> None:
        """Test basic knowledge graph creation."""
        graph = IntegratedKnowledgeGraph(
            speaker_id="user_12345",
            speaker_entity_uuid="person_user_12345",
        )
        assert graph.speaker_id == "user_12345"
        assert graph.speaker_entity_uuid == "person_user_12345"
        assert len(graph.entities) == 0
        assert len(graph.facts) == 0

    def test_with_entities_and_facts(self) -> None:
        """Test knowledge graph with entities and facts."""
        from awen.schemas import IntegratedFact

        entity = MergedEntity(
            entity_uuid="pet_navi_001",
            canonical_name="Navi",
            entity_type="schema:Pet",
            properties={"schema:name": "Navi", "custom:species": "Dog"},
            source_entity_ids=["e1"],
            confidence=0.99,
        )
        fact = IntegratedFact(
            fact_uuid="integrated_fact_001",
            subject_uuid="person_user_12345",
            predicate_uri="http://example.org/hasPet",
            predicate_label="hasPet",
            object={"entity_uuid": "pet_navi_001", "type": "schema:Pet"},
            confidence=0.98,
            source_fact_ids=["ont_fact_001"],
            source_fragments=["frag-1"],
        )
        graph = IntegratedKnowledgeGraph(
            speaker_id="user_12345",
            speaker_entity_uuid="person_user_12345",
            entities=[entity],
            facts=[fact],
            source_fragments=["frag-1"],
        )
        assert len(graph.entities) == 1
        assert len(graph.facts) == 1
        assert graph.entities[0].entity_type == "schema:Pet"

    def test_json_serialization(self) -> None:
        """Test JSON serialization of knowledge graph."""
        graph = IntegratedKnowledgeGraph(
            speaker_id="user_12345",
            speaker_entity_uuid="person_user_12345",
        )
        json_str = graph.model_dump_json()
        reconstructed = IntegratedKnowledgeGraph.model_validate_json(json_str)
        assert reconstructed.speaker_id == graph.speaker_id


class TestSchemaValidation:
    """Test schema validation rules."""

    def test_confidence_bounds(self) -> None:
        """Test confidence must be between 0 and 1."""
        # Valid confidence
        fact = Fact(
            fact_id="f1",
            fact_domain="test",
            surface_form="Test fact",
            relation_type="test",
            confidence=0.5,
        )
        assert fact.confidence == 0.5

        # Invalid confidence (too high)
        with pytest.raises(ValueError):
            Fact(
                fact_id="f1",
                fact_domain="test",
                surface_form="Test fact",
                relation_type="test",
                confidence=1.5,
            )

        # Invalid confidence (negative)
        with pytest.raises(ValueError):
            Fact(
                fact_id="f1",
                fact_domain="test",
                surface_form="Test fact",
                relation_type="test",
                confidence=-0.1,
            )

    def test_required_fields(self) -> None:
        """Test required fields are enforced."""
        # Missing text
        with pytest.raises(ValueError):
            ConversationFragment(speaker_id="user_123")

        # Missing speaker_id
        with pytest.raises(ValueError):
            ConversationFragment(text="Test")
