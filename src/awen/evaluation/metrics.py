"""Evaluation metrics for fact extraction system.

This module integrates Hugging Face Evaluate for standard metrics with custom
domain-specific metrics for person-centric fact extraction.
"""

from typing import Any, TypedDict

try:
    import evaluate

    HF_EVALUATE_AVAILABLE = True
except ImportError:
    HF_EVALUATE_AVAILABLE = False


class EntityDetectionMetrics(TypedDict):
    """Metrics for entity detection performance.

    Returned by calculate_entity_detection_metrics().
    """

    precision: float
    recall: float
    f1: float


def calculate_fact_recall(
    predicted_facts: list[dict[str, Any]], ground_truth_facts: list[dict[str, Any]]
) -> float:
    """Calculate recall for fact extraction using HF Evaluate when available.

    Recall = True Positives / (True Positives + False Negatives)
    = Correctly extracted facts / Total ground truth facts

    Args:
        predicted_facts: List of predicted facts
        ground_truth_facts: List of ground truth facts

    Returns:
        Recall score between 0 and 1
    """
    if not ground_truth_facts:
        return 1.0 if not predicted_facts else 0.0

    # Create sets of fact signatures for comparison
    predicted_signatures = {_fact_signature(f) for f in predicted_facts}
    ground_truth_signatures = {_fact_signature(f) for f in ground_truth_facts}

    # Convert to binary predictions (1 if present, 0 if not)
    all_fact_signatures = predicted_signatures | ground_truth_signatures
    predictions = [1 if sig in predicted_signatures else 0 for sig in all_fact_signatures]
    references = [1 if sig in ground_truth_signatures else 0 for sig in all_fact_signatures]

    # Use HF Evaluate if available
    if HF_EVALUATE_AVAILABLE:
        recall_metric = evaluate.load("recall")
        result = recall_metric.compute(predictions=predictions, references=references)
        return result["recall"]  # type: ignore

    # Fallback to manual calculation
    true_positives = len(predicted_signatures & ground_truth_signatures)
    return true_positives / len(ground_truth_signatures)


def calculate_fact_precision(
    predicted_facts: list[dict[str, Any]], ground_truth_facts: list[dict[str, Any]]
) -> float:
    """Calculate precision for fact extraction using HF Evaluate when available.

    Precision = True Positives / (True Positives + False Positives)
    = Correctly extracted facts / Total predicted facts

    Args:
        predicted_facts: List of predicted facts
        ground_truth_facts: List of ground truth facts

    Returns:
        Precision score between 0 and 1
    """
    if not predicted_facts:
        return 1.0 if not ground_truth_facts else 0.0

    predicted_signatures = {_fact_signature(f) for f in predicted_facts}
    ground_truth_signatures = {_fact_signature(f) for f in ground_truth_facts}

    # Convert to binary predictions
    all_fact_signatures = predicted_signatures | ground_truth_signatures
    predictions = [1 if sig in predicted_signatures else 0 for sig in all_fact_signatures]
    references = [1 if sig in ground_truth_signatures else 0 for sig in all_fact_signatures]

    # Use HF Evaluate if available
    if HF_EVALUATE_AVAILABLE:
        precision_metric = evaluate.load("precision")
        result = precision_metric.compute(predictions=predictions, references=references)
        return result["precision"]  # type: ignore

    # Fallback to manual calculation
    true_positives = len(predicted_signatures & ground_truth_signatures)
    return true_positives / len(predicted_signatures)


def calculate_f1_score(
    predicted_facts: list[dict[str, Any]] | None = None,
    ground_truth_facts: list[dict[str, Any]] | None = None,
    precision: float | None = None,
    recall: float | None = None,
) -> float:
    """Calculate F1 score using HF Evaluate when available.

    Can either provide facts for calculation or pre-computed precision/recall.

    Args:
        predicted_facts: Optional list of predicted facts
        ground_truth_facts: Optional list of ground truth facts
        precision: Optional pre-computed precision
        recall: Optional pre-computed recall

    Returns:
        F1 score between 0 and 1
    """
    # If facts provided, use HF Evaluate
    if predicted_facts is not None and ground_truth_facts is not None:
        predicted_fact_signatures = {_fact_signature(f) for f in predicted_facts}
        ground_truth_fact_signatures = {_fact_signature(f) for f in ground_truth_facts}

        all_fact_signatures = predicted_fact_signatures | ground_truth_fact_signatures
        predictions = [1 if sig in predicted_fact_signatures else 0 for sig in all_fact_signatures]
        references = [
            1 if sig in ground_truth_fact_signatures else 0 for sig in all_fact_signatures
        ]

        if HF_EVALUATE_AVAILABLE:
            f1_metric = evaluate.load("f1")
            result = f1_metric.compute(predictions=predictions, references=references)
            return result["f1"]  # type: ignore

    # Fallback: use precision and recall
    if precision is not None and recall is not None:
        if precision + recall == 0:
            return 0.0
        return 2 * (precision * recall) / (precision + recall)

    return 0.0


def calculate_entity_detection_metrics(
    predicted_entities: list[dict[str, Any]], ground_truth_entities: list[dict[str, Any]]
) -> EntityDetectionMetrics:
    """Calculate precision, recall, and F1 for entity detection using HF Evaluate.

    Args:
        predicted_entities: List of predicted entities
        ground_truth_entities: List of ground truth entities

    Returns:
        EntityDetectionMetrics with precision, recall, and f1 scores
    """
    if not ground_truth_entities:
        return EntityDetectionMetrics(precision=1.0, recall=1.0, f1=1.0)

    predicted_sigs = {_entity_signature(e) for e in predicted_entities}
    ground_truth_sigs = {_entity_signature(e) for e in ground_truth_entities}

    if not predicted_sigs:
        return EntityDetectionMetrics(precision=0.0, recall=0.0, f1=0.0)

    # Convert to binary predictions
    all_signatures = predicted_sigs | ground_truth_sigs
    predictions = [1 if sig in predicted_sigs else 0 for sig in all_signatures]
    references = [1 if sig in ground_truth_sigs else 0 for sig in all_signatures]

    if HF_EVALUATE_AVAILABLE:
        # Use combined metric
        metrics = evaluate.combine(["precision", "recall", "f1"])
        result = metrics.compute(predictions=predictions, references=references)
        return EntityDetectionMetrics(
            precision=result["precision"],  # type: ignore
            recall=result["recall"],  # type: ignore
            f1=result["f1"],  # type: ignore
        )

    # Fallback to manual calculation
    true_positives = len(predicted_sigs & ground_truth_sigs)
    precision = true_positives / len(predicted_sigs)
    recall = true_positives / len(ground_truth_sigs)
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return EntityDetectionMetrics(precision=precision, recall=recall, f1=f1)


def calculate_ontology_compliance(
    ontology_facts: list[dict[str, Any]], valid_properties: set[str]
) -> float:
    """Calculate percentage of facts with valid ontology properties.

    Args:
        ontology_facts: List of ontology facts with predicate URIs
        valid_properties: Set of valid ontology property URIs

    Returns:
        Compliance rate between 0 and 1
    """
    if not ontology_facts:
        return 1.0

    compliant_count = 0
    for fact in ontology_facts:
        predicate_uri = fact.get("predicate", {}).get("uri")
        if predicate_uri and predicate_uri in valid_properties:
            compliant_count += 1

    return compliant_count / len(ontology_facts)


def _fact_signature(fact: dict[str, Any]) -> str:
    """Create a signature for fact matching.

    Args:
        fact: Fact dictionary

    Returns:
        String signature for comparison
    """
    # Use surface_form or combination of subject, relation, and objects
    if "surface_form" in fact:
        return str(fact["surface_form"]).lower().strip()

    subject = fact.get("subject", "")
    relation = fact.get("relation_type") or fact.get("predicate_label", "")
    objects = str(fact.get("object_entities", fact.get("object", "")))

    return f"{subject}|{relation}|{objects}".lower()


def _entity_signature(entity: dict[str, Any]) -> str:
    """Create a signature for entity matching.

    Args:
        entity: Entity dictionary

    Returns:
        String signature for comparison
    """
    # Use canonical name and type
    name = entity.get("canonical_name") or entity.get("mention", "")
    entity_type = entity.get("inferred_type") or entity.get("entity_type", "")

    return f"{name}|{entity_type}".lower()
