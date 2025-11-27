"""Tests for evaluation framework."""

import pytest

from awen.evaluation import (
    calculate_entity_detection_metrics,
    calculate_f1_score,
    calculate_fact_precision,
    calculate_fact_recall,
    calculate_ontology_compliance,
    check_ontology_coverage,
    check_person_centric,
    validate_knowledge_graph,
    validate_ontology_fact_set,
    validate_raw_fact_set,
)
from awen.ontology import ALL_PROPERTIES
from awen.schemas import (
    EntityReference,
    Fact,
    IntegratedKnowledgeGraph,
    MergedEntity,
    NormalizedEntity,
    OntologyFact,
    OntologyFactSet,
    Predicate,
    Provenance,
    RawFactSet,
    ReferencedEntity,
)


class TestMetrics:
    """Test evaluation metrics."""

    def test_calculate_fact_recall(self) -> None:
        """Test fact recall calculation."""
        predicted = [
            {"surface_form": "User has a dog named Navi"},
            {"surface_form": "User goes hiking"},
        ]
        ground_truth = [
            {"surface_form": "User has a dog named Navi"},
            {"surface_form": "User goes hiking"},
            {"surface_form": "User lives in Oakland"},
        ]

        recall = calculate_fact_recall(predicted, ground_truth)
        assert recall == pytest.approx(2 / 3)

    def test_calculate_fact_recall_perfect(self) -> None:
        """Test perfect recall."""
        facts = [{"surface_form": "User has a dog"}]
        recall = calculate_fact_recall(facts, facts)
        assert recall == 1.0

    def test_calculate_fact_recall_empty(self) -> None:
        """Test recall with empty predictions."""
        recall = calculate_fact_recall([], [{"surface_form": "test"}])
        assert recall == 0.0

    def test_calculate_fact_precision(self) -> None:
        """Test fact precision calculation."""
        predicted = [
            {"surface_form": "User has a dog named Navi"},
            {"surface_form": "User has a cat"},  # False positive
        ]
        ground_truth = [
            {"surface_form": "User has a dog named Navi"},
        ]

        precision = calculate_fact_precision(predicted, ground_truth)
        assert precision == 0.5

    def test_calculate_f1_score(self) -> None:
        """Test F1 score calculation."""
        precision = 0.8
        recall = 0.6
        f1 = calculate_f1_score(precision=precision, recall=recall)
        expected = 2 * (0.8 * 0.6) / (0.8 + 0.6)
        assert f1 == pytest.approx(expected)

    def test_calculate_f1_score_zero(self) -> None:
        """Test F1 score when precision and recall are zero."""
        f1 = calculate_f1_score(precision=0.0, recall=0.0)
        assert f1 == 0.0

    def test_calculate_entity_detection_metrics(self) -> None:
        """Test entity detection metrics."""
        predicted = [
            {"mention": "Navi", "inferred_type": "Pet/Dog"},
            {"mention": "Oakland", "inferred_type": "Place"},
        ]
        ground_truth = [
            {"mention": "Navi", "inferred_type": "Pet/Dog"},
            {"mention": "Oakland", "inferred_type": "Place"},
            {"mention": "SF", "inferred_type": "Place"},
        ]

        metrics = calculate_entity_detection_metrics(predicted, ground_truth)
        assert metrics["precision"] == 1.0  # 2/2 predicted are correct
        assert metrics["recall"] == pytest.approx(2 / 3)  # 2/3 ground truth found
        assert 0 < metrics["f1"] < 1

    def test_calculate_ontology_compliance(self) -> None:
        """Test ontology compliance calculation."""
        valid_uris = {prop.uri for prop in ALL_PROPERTIES}

        facts = [
            {"predicate": {"uri": list(valid_uris)[0]}},
            {"predicate": {"uri": list(valid_uris)[1]}},
            {"predicate": {"uri": "http://invalid.com/property"}},
        ]

        compliance = calculate_ontology_compliance(facts, valid_uris)
        assert compliance == pytest.approx(2 / 3)

    def test_calculate_ontology_compliance_perfect(self) -> None:
        """Test perfect ontology compliance."""
        valid_uris = {prop.uri for prop in ALL_PROPERTIES}
        facts = [{"predicate": {"uri": list(valid_uris)[0]}}]

        compliance = calculate_ontology_compliance(facts, valid_uris)
        assert compliance == 1.0


class TestValidators:
    """Test validation functions."""

    def test_validate_raw_fact_set_valid(self) -> None:
        """Test validation of valid RawFactSet."""
        fact_set = RawFactSet(
            fragment_id="test-1",
            speaker_id="user_123",
            referenced_entities=[
                ReferencedEntity(
                    entity_id="e1",
                    mention="Navi",
                    inferred_type="Pet/Dog",
                    confidence=0.99,
                )
            ],
            facts=[
                Fact(
                    fact_id="f1",
                    fact_domain="pets",
                    surface_form="User has a dog",
                    relation_type="pet_ownership",
                    object_entities=["e1"],
                    confidence=0.95,
                )
            ],
        )

        is_valid, errors = validate_raw_fact_set(fact_set)
        assert is_valid
        assert len(errors) == 0

    def test_validate_raw_fact_set_invalid_subject(self) -> None:
        """Test validation catches invalid subject."""
        fact_set = RawFactSet(
            fragment_id="test-1",
            speaker_id="user_123",
            facts=[
                Fact(
                    fact_id="f1",
                    fact_domain="pets",
                    surface_form="Dog has owner",
                    subject="dog",  # Invalid!
                    relation_type="ownership",
                    confidence=0.95,
                )
            ],
        )

        is_valid, errors = validate_raw_fact_set(fact_set)
        assert not is_valid
        assert any("invalid subject" in e.lower() for e in errors)

    def test_validate_raw_fact_set_missing_entity(self) -> None:
        """Test validation catches missing entity reference."""
        fact_set = RawFactSet(
            fragment_id="test-1",
            speaker_id="user_123",
            facts=[
                Fact(
                    fact_id="f1",
                    fact_domain="pets",
                    surface_form="User has a dog",
                    relation_type="pet_ownership",
                    object_entities=["e1"],  # e1 doesn't exist!
                    confidence=0.95,
                )
            ],
        )

        is_valid, errors = validate_raw_fact_set(fact_set)
        assert not is_valid
        assert any("non-existent entity" in e.lower() for e in errors)

    def test_validate_ontology_fact_set_valid(self) -> None:
        """Test validation of valid OntologyFactSet."""
        from awen.ontology import CUSTOM_NS

        fact_set = OntologyFactSet(
            fragment_id="test-1",
            speaker_id="user_123",
            speaker_entity=EntityReference(
                entity_uuid="person_user_123",
                type="schema:Person",
            ),
            referenced_entities=[
                NormalizedEntity(
                    entity_uuid="pet_navi",
                    source_entity_id="e1",
                    canonical_name="Navi",
                    ontology_type="schema:Pet",
                )
            ],
            ontology_facts=[
                OntologyFact(
                    fact_uuid="ont_f1",
                    source_fact_ids=["f1"],
                    fact_domain="pets",
                    subject=EntityReference(
                        entity_uuid="person_user_123",
                        type="schema:Person",
                    ),
                    predicate=Predicate(
                        uri=f"{CUSTOM_NS}hasPet",
                        label="hasPet",
                    ),
                    object={"entity_uuid": "pet_navi", "type": "schema:Pet"},
                    confidence=0.95,
                    provenance=Provenance(
                        extracted_from=["f1"],
                        transformation="mapped",
                    ),
                )
            ],
        )

        is_valid, errors = validate_ontology_fact_set(fact_set)
        assert is_valid
        assert len(errors) == 0

    def test_validate_knowledge_graph_valid(self) -> None:
        """Test validation of valid knowledge graph."""
        graph = IntegratedKnowledgeGraph(
            speaker_id="user_123",
            speaker_entity_uuid="person_user_123",
            entities=[
                MergedEntity(
                    entity_uuid="person_user_123",
                    canonical_name="Speaker",
                    entity_type="schema:Person",
                    source_entity_ids=["speaker"],
                    confidence=1.0,
                )
            ],
        )

        is_valid, errors = validate_knowledge_graph(graph)
        assert is_valid
        assert len(errors) == 0

    def test_check_person_centric(self) -> None:
        """Test person-centric check."""
        facts = [
            {"subject": "speaker"},
            {"subject": "speaker"},
        ]

        is_person_centric, violations = check_person_centric(facts)
        assert is_person_centric
        assert len(violations) == 0

    def test_check_person_centric_violation(self) -> None:
        """Test person-centric check catches violations."""
        facts = [
            {"subject": "speaker"},
            {"subject": "dog"},  # Violation!
        ]

        is_person_centric, violations = check_person_centric(facts)
        assert not is_person_centric
        assert len(violations) == 1

    def test_check_ontology_coverage(self) -> None:
        """Test ontology coverage check."""
        from awen.ontology import CUSTOM_NS, SCHEMA_NS

        fact_set = OntologyFactSet(
            fragment_id="test-1",
            speaker_id="user_123",
            speaker_entity=EntityReference(
                entity_uuid="person_user_123",
                type="schema:Person",
            ),
            ontology_facts=[
                OntologyFact(
                    fact_uuid="f1",
                    source_fact_ids=["f1"],
                    fact_domain="pets",
                    subject=EntityReference(
                        entity_uuid="person_user_123",
                        type="schema:Person",
                    ),
                    predicate=Predicate(uri=f"{CUSTOM_NS}hasPet", label="hasPet"),
                    object={},
                    confidence=0.95,
                    provenance=Provenance(extracted_from=["f1"], transformation="test"),
                ),
                OntologyFact(
                    fact_uuid="f2",
                    source_fact_ids=["f2"],
                    fact_domain="professional",
                    subject=EntityReference(
                        entity_uuid="person_user_123",
                        type="schema:Person",
                    ),
                    predicate=Predicate(uri=f"{SCHEMA_NS}jobTitle", label="jobTitle"),
                    object={},
                    confidence=0.90,
                    provenance=Provenance(extracted_from=["f2"], transformation="test"),
                ),
            ],
        )

        coverage = check_ontology_coverage(fact_set, required_domains=["pets", "professional"])

        assert coverage["total_domains"] == 2
        assert coverage["domain_counts"]["pets"] == 1
        assert coverage["domain_counts"]["professional"] == 1
        assert len(coverage["missing_domains"]) == 0


# Note: Latency testing is now handled by pytest-benchmark
# Example usage in tests:
#
#   def test_model_latency(benchmark):
#       result = benchmark(model.predict, input_data)
#       # pytest-benchmark provides statistical analysis automatically
