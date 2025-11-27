"""Evaluation metrics for each stage model.

Stage 1 Success Criteria (from docs):
- Fact recall >= 85%
- Referenced entity detection >= 88%
- Inference latency < 500ms

Stage 2 Success Criteria:
- Ontology compliance >= 92%
- Domain-to-ontology mapping >= 90%
- Inference latency < 600ms

Stage 3 Success Criteria:
- Entity resolution accuracy >= 93%
- Graph merge operations < 100ms
"""

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Stage1Metrics:
    """Evaluation metrics for Stage 1 Fact Extractor."""

    # Fact-level metrics
    fact_precision: float = 0.0
    fact_recall: float = 0.0
    fact_f1: float = 0.0

    # Entity-level metrics
    entity_precision: float = 0.0
    entity_recall: float = 0.0
    entity_f1: float = 0.0

    # Relation-level metrics
    relation_accuracy: float = 0.0

    # Domain-level metrics
    domain_accuracy: float = 0.0

    # Temporal metrics
    temporal_accuracy: float = 0.0

    # Latency
    avg_latency_ms: float = 0.0

    # Sample counts
    total_samples: int = 0
    total_predicted_facts: int = 0
    total_expected_facts: int = 0
    total_predicted_entities: int = 0
    total_expected_entities: int = 0

    # Success criteria thresholds
    FACT_RECALL_THRESHOLD: float = field(default=0.85, repr=False)
    ENTITY_DETECTION_THRESHOLD: float = field(default=0.88, repr=False)
    LATENCY_THRESHOLD_MS: float = field(default=500.0, repr=False)

    def passes_criteria(self) -> bool:
        """Check if metrics meet success criteria."""
        return (
            self.fact_recall >= self.FACT_RECALL_THRESHOLD
            and self.entity_recall >= self.ENTITY_DETECTION_THRESHOLD
            and self.avg_latency_ms <= self.LATENCY_THRESHOLD_MS
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "fact_precision": self.fact_precision,
            "fact_recall": self.fact_recall,
            "fact_f1": self.fact_f1,
            "entity_precision": self.entity_precision,
            "entity_recall": self.entity_recall,
            "entity_f1": self.entity_f1,
            "relation_accuracy": self.relation_accuracy,
            "domain_accuracy": self.domain_accuracy,
            "temporal_accuracy": self.temporal_accuracy,
            "avg_latency_ms": self.avg_latency_ms,
            "total_samples": self.total_samples,
            "passes_criteria": self.passes_criteria(),
            "thresholds": {
                "fact_recall": self.FACT_RECALL_THRESHOLD,
                "entity_detection": self.ENTITY_DETECTION_THRESHOLD,
                "latency_ms": self.LATENCY_THRESHOLD_MS,
            },
        }


@dataclass
class Stage2Metrics:
    """Evaluation metrics for Stage 2 Ontology Normalizer."""

    # Ontology compliance
    ontology_compliance: float = 0.0
    valid_jsonld_rate: float = 0.0

    # Mapping accuracy
    domain_mapping_accuracy: float = 0.0
    property_mapping_accuracy: float = 0.0

    # Latency
    avg_latency_ms: float = 0.0

    # Counts
    total_samples: int = 0

    # Success criteria thresholds
    ONTOLOGY_COMPLIANCE_THRESHOLD: float = field(default=0.92, repr=False)
    DOMAIN_MAPPING_THRESHOLD: float = field(default=0.90, repr=False)
    LATENCY_THRESHOLD_MS: float = field(default=600.0, repr=False)

    def passes_criteria(self) -> bool:
        """Check if metrics meet success criteria."""
        return (
            self.ontology_compliance >= self.ONTOLOGY_COMPLIANCE_THRESHOLD
            and self.domain_mapping_accuracy >= self.DOMAIN_MAPPING_THRESHOLD
            and self.avg_latency_ms <= self.LATENCY_THRESHOLD_MS
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "ontology_compliance": self.ontology_compliance,
            "valid_jsonld_rate": self.valid_jsonld_rate,
            "domain_mapping_accuracy": self.domain_mapping_accuracy,
            "property_mapping_accuracy": self.property_mapping_accuracy,
            "avg_latency_ms": self.avg_latency_ms,
            "total_samples": self.total_samples,
            "passes_criteria": self.passes_criteria(),
            "thresholds": {
                "ontology_compliance": self.ONTOLOGY_COMPLIANCE_THRESHOLD,
                "domain_mapping": self.DOMAIN_MAPPING_THRESHOLD,
                "latency_ms": self.LATENCY_THRESHOLD_MS,
            },
        }


@dataclass
class Stage3Metrics:
    """Evaluation metrics for Stage 3 Entity Resolution."""

    # Resolution accuracy
    resolution_accuracy: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0

    # Latency
    avg_resolution_latency_ms: float = 0.0
    avg_merge_latency_ms: float = 0.0

    # Counts
    total_pairs: int = 0
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0

    # Success criteria thresholds
    RESOLUTION_ACCURACY_THRESHOLD: float = field(default=0.93, repr=False)
    RESOLUTION_LATENCY_THRESHOLD_MS: float = field(default=200.0, repr=False)
    MERGE_LATENCY_THRESHOLD_MS: float = field(default=100.0, repr=False)

    def passes_criteria(self) -> bool:
        """Check if metrics meet success criteria."""
        return (
            self.resolution_accuracy >= self.RESOLUTION_ACCURACY_THRESHOLD
            and self.avg_resolution_latency_ms <= self.RESOLUTION_LATENCY_THRESHOLD_MS
            and self.avg_merge_latency_ms <= self.MERGE_LATENCY_THRESHOLD_MS
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "resolution_accuracy": self.resolution_accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "avg_resolution_latency_ms": self.avg_resolution_latency_ms,
            "avg_merge_latency_ms": self.avg_merge_latency_ms,
            "total_pairs": self.total_pairs,
            "passes_criteria": self.passes_criteria(),
            "thresholds": {
                "resolution_accuracy": self.RESOLUTION_ACCURACY_THRESHOLD,
                "resolution_latency_ms": self.RESOLUTION_LATENCY_THRESHOLD_MS,
                "merge_latency_ms": self.MERGE_LATENCY_THRESHOLD_MS,
            },
        }


def compute_stage1_metrics(
    predictions: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    latencies_ms: list[float] | None = None,
) -> Stage1Metrics:
    """Compute Stage 1 evaluation metrics.

    Args:
        predictions: List of predicted outputs (entities and facts)
        ground_truth: List of expected outputs
        latencies_ms: Optional list of inference latencies

    Returns:
        Stage1Metrics object
    """
    metrics = Stage1Metrics()
    metrics.total_samples = len(predictions)

    total_fact_tp = 0
    total_fact_fp = 0
    total_fact_fn = 0

    total_entity_tp = 0
    total_entity_fp = 0
    total_entity_fn = 0

    correct_relations = 0
    total_relations = 0

    correct_domains = 0
    total_domains = 0

    correct_temporal = 0
    total_temporal = 0

    for prediction, ground_truth_item in zip(predictions, ground_truth, strict=False):
        # Extract facts
        predicted_facts = prediction.get("facts", [])
        ground_truth_facts = ground_truth_item.get("facts", [])

        metrics.total_predicted_facts += len(predicted_facts)
        metrics.total_expected_facts += len(ground_truth_facts)

        # Create fact signatures for matching
        predicted_fact_signatures = {_fact_signature(f) for f in predicted_facts}
        ground_truth_fact_signatures = {_fact_signature(f) for f in ground_truth_facts}

        # Fact matching
        fact_tp = len(predicted_fact_signatures & ground_truth_fact_signatures)
        fact_fp = len(predicted_fact_signatures - ground_truth_fact_signatures)
        fact_fn = len(ground_truth_fact_signatures - predicted_fact_signatures)

        total_fact_tp += fact_tp
        total_fact_fp += fact_fp
        total_fact_fn += fact_fn

        # Entity matching
        predicted_entities = prediction.get("entities", prediction.get("referenced_entities", []))
        ground_truth_entities = ground_truth_item.get(
            "entities", ground_truth_item.get("referenced_entities", [])
        )

        metrics.total_predicted_entities += len(predicted_entities)
        metrics.total_expected_entities += len(ground_truth_entities)

        predicted_entity_signatures = {_entity_signature(e) for e in predicted_entities}
        ground_truth_entity_signatures = {_entity_signature(e) for e in ground_truth_entities}

        entity_tp = len(predicted_entity_signatures & ground_truth_entity_signatures)
        entity_fp = len(predicted_entity_signatures - ground_truth_entity_signatures)
        entity_fn = len(ground_truth_entity_signatures - predicted_entity_signatures)

        total_entity_tp += entity_tp
        total_entity_fp += entity_fp
        total_entity_fn += entity_fn

        # Relation accuracy (for matched facts)
        for predicted_fact in predicted_facts:
            total_relations += 1
            for ground_truth_fact in ground_truth_facts:
                if _fact_signature(predicted_fact) == _fact_signature(ground_truth_fact):
                    if predicted_fact.get("relation_type") == ground_truth_fact.get(
                        "relation_type"
                    ):
                        correct_relations += 1
                    break

        # Domain accuracy
        for predicted_fact in predicted_facts:
            total_domains += 1
            for ground_truth_fact in ground_truth_facts:
                if _fact_signature(predicted_fact) == _fact_signature(ground_truth_fact):
                    if predicted_fact.get("fact_domain") == ground_truth_fact.get("fact_domain"):
                        correct_domains += 1
                    break

        # Temporal accuracy
        for predicted_fact in predicted_facts:
            predicted_temporal = predicted_fact.get("temporal_marker", {})
            if predicted_temporal:
                total_temporal += 1
                for ground_truth_fact in ground_truth_facts:
                    if _fact_signature(predicted_fact) == _fact_signature(ground_truth_fact):
                        ground_truth_temporal = ground_truth_fact.get("temporal_marker", {})
                        if predicted_temporal.get("type") == ground_truth_temporal.get("type"):
                            correct_temporal += 1
                        break

    # Calculate precision/recall/F1 for facts
    if total_fact_tp + total_fact_fp > 0:
        metrics.fact_precision = total_fact_tp / (total_fact_tp + total_fact_fp)
    if total_fact_tp + total_fact_fn > 0:
        metrics.fact_recall = total_fact_tp / (total_fact_tp + total_fact_fn)
    if metrics.fact_precision + metrics.fact_recall > 0:
        metrics.fact_f1 = (
            2
            * metrics.fact_precision
            * metrics.fact_recall
            / (metrics.fact_precision + metrics.fact_recall)
        )

    # Calculate precision/recall/F1 for entities
    if total_entity_tp + total_entity_fp > 0:
        metrics.entity_precision = total_entity_tp / (total_entity_tp + total_entity_fp)
    if total_entity_tp + total_entity_fn > 0:
        metrics.entity_recall = total_entity_tp / (total_entity_tp + total_entity_fn)
    if metrics.entity_precision + metrics.entity_recall > 0:
        metrics.entity_f1 = (
            2
            * metrics.entity_precision
            * metrics.entity_recall
            / (metrics.entity_precision + metrics.entity_recall)
        )

    # Relation accuracy
    if total_relations > 0:
        metrics.relation_accuracy = correct_relations / total_relations

    # Domain accuracy
    if total_domains > 0:
        metrics.domain_accuracy = correct_domains / total_domains

    # Temporal accuracy
    if total_temporal > 0:
        metrics.temporal_accuracy = correct_temporal / total_temporal

    # Latency
    if latencies_ms:
        metrics.avg_latency_ms = sum(latencies_ms) / len(latencies_ms)

    return metrics


def _fact_signature(fact: dict[str, Any]) -> str:
    """Create a signature for fact matching."""
    surface = str(fact.get("surface_form", "")).lower().strip()
    return surface


def _entity_signature(entity: dict[str, Any]) -> str:
    """Create a signature for entity matching."""
    mention = entity.get("mention", "").lower().strip()
    entity_type = entity.get("inferred_type", entity.get("type", "")).lower()
    return f"{mention}|{entity_type}"


