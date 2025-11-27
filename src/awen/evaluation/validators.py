"""Validation utilities for fact extraction output."""

from typing import Any

from ..ontology import validate_property_uri
from ..schemas import IntegratedKnowledgeGraph, OntologyFactSet, RawFactSet


def validate_raw_fact_set(fact_set: RawFactSet) -> tuple[bool, list[str]]:
    """Validate a RawFactSet output.

    Args:
        fact_set: RawFactSet to validate

    Returns:
        Tuple of (is_valid, error_messages)
    """
    errors = []

    # Check all facts have speaker as subject
    for fact in fact_set.facts:
        if fact.subject != "speaker":
            errors.append(f"Fact {fact.fact_id} has invalid subject: {fact.subject}")

    # Check confidence bounds
    for fact in fact_set.facts:
        if not 0 <= fact.confidence <= 1:
            errors.append(f"Fact {fact.fact_id} has invalid confidence: {fact.confidence}")

    for entity in fact_set.referenced_entities:
        if not 0 <= entity.confidence <= 1:
            errors.append(f"Entity {entity.entity_id} has invalid confidence: {entity.confidence}")

    # Check object_entities reference existing entities
    entity_ids = {e.entity_id for e in fact_set.referenced_entities}
    for fact in fact_set.facts:
        for obj_id in fact.object_entities:
            if obj_id not in entity_ids:
                errors.append(f"Fact {fact.fact_id} references non-existent entity: {obj_id}")

    return len(errors) == 0, errors


def validate_ontology_fact_set(fact_set: OntologyFactSet) -> tuple[bool, list[str]]:
    """Validate an OntologyFactSet output.

    Args:
        fact_set: OntologyFactSet to validate

    Returns:
        Tuple of (is_valid, error_messages)
    """
    errors = []

    # Check all ontology facts have valid predicates
    for fact in fact_set.ontology_facts:
        if not validate_property_uri(fact.predicate.uri):
            errors.append(f"Fact {fact.fact_uuid} has invalid predicate URI: {fact.predicate.uri}")

    # Check all facts have speaker as subject
    for fact in fact_set.ontology_facts:
        if fact.subject.type != "schema:Person":
            errors.append(
                f"Fact {fact.fact_uuid} subject is not schema:Person: {fact.subject.type}"
            )

    # Check confidence bounds
    for fact in fact_set.ontology_facts:
        if not 0 <= fact.confidence <= 1:
            errors.append(f"Fact {fact.fact_uuid} has invalid confidence: {fact.confidence}")

    # Check all referenced entities exist
    entity_uuids = {e.entity_uuid for e in fact_set.referenced_entities}
    entity_uuids.add(fact_set.speaker_entity.entity_uuid)

    for fact in fact_set.ontology_facts:
        # Check if object is an entity reference
        if isinstance(fact.object, dict) and "entity_uuid" in fact.object:
            entity_uuid = fact.object["entity_uuid"]
            if entity_uuid not in entity_uuids:
                errors.append(
                    f"Fact {fact.fact_uuid} references non-existent entity: {entity_uuid}"
                )

    return len(errors) == 0, errors


def validate_knowledge_graph(graph: IntegratedKnowledgeGraph) -> tuple[bool, list[str]]:
    """Validate an IntegratedKnowledgeGraph.

    Args:
        graph: IntegratedKnowledgeGraph to validate

    Returns:
        Tuple of (is_valid, error_messages)
    """
    errors = []

    # Check speaker entity exists
    speaker_uuid = graph.speaker_entity_uuid
    entity_uuids = {e.entity_uuid for e in graph.entities}

    if speaker_uuid not in entity_uuids:
        errors.append(f"Speaker entity {speaker_uuid} not found in entities")

    # Check all fact subjects exist
    for fact in graph.facts:
        if fact.subject_uuid not in entity_uuids:
            errors.append(
                f"Fact {fact.fact_uuid} references non-existent subject: {fact.subject_uuid}"
            )

    # Check fact objects that are entity references exist
    for fact in graph.facts:
        if isinstance(fact.object, dict) and "entity_uuid" in fact.object:
            obj_uuid = fact.object["entity_uuid"]
            if obj_uuid not in entity_uuids:
                errors.append(
                    f"Fact {fact.fact_uuid} references non-existent object entity: {obj_uuid}"
                )

    # Check confidence bounds
    for entity in graph.entities:
        if not 0 <= entity.confidence <= 1:
            errors.append(
                f"Entity {entity.entity_uuid} has invalid confidence: {entity.confidence}"
            )

    for fact in graph.facts:
        if not 0 <= fact.confidence <= 1:
            errors.append(f"Fact {fact.fact_uuid} has invalid confidence: {fact.confidence}")

    return len(errors) == 0, errors


def check_person_centric(facts: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    """Check that all facts are person-centric (speaker is subject).

    Args:
        facts: List of facts to check

    Returns:
        Tuple of (is_person_centric, violations)
    """
    violations = []

    for fact in facts:
        subject = fact.get("subject")
        subject_uuid = fact.get("subject_uuid")

        # Check if subject is speaker or person entity
        if subject and subject != "speaker":
            violations.append(f"Fact has non-speaker subject: {subject}")

        # For integrated facts, check subject_uuid points to speaker
        if subject_uuid and "subject" not in fact:
            # Would need speaker_entity_uuid to verify, skip for now
            pass

    return len(violations) == 0, violations


def check_ontology_coverage(
    fact_set: OntologyFactSet, required_domains: list[str] | None = None
) -> dict[str, Any]:
    """Check ontology coverage across domains.

    Args:
        fact_set: OntologyFactSet to analyze
        required_domains: Optional list of domains that should be covered

    Returns:
        Dictionary with coverage statistics
    """
    domain_counts: dict[str, int] = {}

    for fact in fact_set.ontology_facts:
        domain = fact.fact_domain
        domain_counts[domain] = domain_counts.get(domain, 0) + 1

    missing_domains = []
    if required_domains:
        covered_domains = set(domain_counts.keys())
        missing_domains = [d for d in required_domains if d not in covered_domains]

    return {
        "domain_counts": domain_counts,
        "total_domains": len(domain_counts),
        "missing_domains": missing_domains,
        "total_facts": sum(domain_counts.values()),
    }
