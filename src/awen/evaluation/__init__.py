"""Evaluation framework for Awen.

Integrates industry-standard tools:
- MLflow for experiment tracking
- Hugging Face Evaluate for standard NLP metrics
- pytest-benchmark for latency measurement (use in tests)
- Custom validators for domain-specific validation
"""

from .metrics import (
    calculate_entity_detection_metrics,
    calculate_f1_score,
    calculate_fact_precision,
    calculate_fact_recall,
    calculate_ontology_compliance,
)
from .mlflow_utils import (
    compare_runs,
    get_best_model,
    log_evaluation_results,
    log_metrics,
    log_model_config,
    log_params,
    setup_mlflow,
)
from .validators import (
    check_ontology_coverage,
    check_person_centric,
    validate_knowledge_graph,
    validate_ontology_fact_set,
    validate_raw_fact_set,
)

__all__ = [
    # Metrics (HF Evaluate + custom)
    "calculate_fact_recall",
    "calculate_fact_precision",
    "calculate_f1_score",
    "calculate_entity_detection_metrics",
    "calculate_ontology_compliance",
    # Validators (custom domain-specific)
    "validate_raw_fact_set",
    "validate_ontology_fact_set",
    "validate_knowledge_graph",
    "check_person_centric",
    "check_ontology_coverage",
    # MLflow integration
    "setup_mlflow",
    "log_metrics",
    "log_params",
    "log_model_config",
    "log_evaluation_results",
    "compare_runs",
    "get_best_model",
]

# Note: For latency benchmarking, use pytest-benchmark in tests:
# def test_model_latency(benchmark):
#     result = benchmark(model.predict, input_data)
