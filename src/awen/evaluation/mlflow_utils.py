"""MLflow integration utilities for experiment tracking."""

from pathlib import Path
from typing import Any, TypedDict, cast

import mlflow


class RunInfo(TypedDict, total=False):
    """Information about an MLflow run.

    Returned by compare_runs(). This is a partial type definition
    of the MLflow run structure - only commonly used fields are typed.
    The actual structure may contain additional fields.
    """

    run_id: str
    experiment_id: str
    status: str
    start_time: int
    end_time: int
    artifact_uri: str


def setup_mlflow(experiment_name: str, tracking_uri: str | None = None) -> str:
    """Setup MLflow experiment.

    Args:
        experiment_name: Name of the experiment
        tracking_uri: Optional MLflow tracking URI (defaults to sqlite:///mlflow.db)

    Returns:
        Experiment ID
    """
    if tracking_uri is None:
        # Default to SQLite database backend (recommended over filesystem)
        tracking_uri = f"sqlite:///{Path.cwd()}/mlflow.db"

    mlflow.set_tracking_uri(tracking_uri)

    # Create or get experiment
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = str(mlflow.create_experiment(experiment_name))
    else:
        experiment_id = str(experiment.experiment_id)

    mlflow.set_experiment(experiment_name)

    return experiment_id


def log_metrics(metrics: dict[str, float], step: int | None = None) -> None:
    """Log multiple metrics to MLflow.

    Args:
        metrics: Dictionary of metric name to value
        step: Optional step number
    """
    for name, value in metrics.items():
        mlflow.log_metric(name, value, step=step)


def log_params(params: dict[str, Any]) -> None:
    """Log parameters to MLflow.

    Args:
        params: Dictionary of parameter name to value
    """
    for name, value in params.items():
        mlflow.log_param(name, value)


def log_model_config(config: dict[str, Any], prefix: str = "") -> None:
    """Log model configuration to MLflow.

    Args:
        config: Configuration dictionary
        prefix: Optional prefix for parameter names
    """
    for key, value in config.items():
        param_name = f"{prefix}{key}" if prefix else key

        # Handle nested dicts
        if isinstance(value, dict):
            log_model_config(value, prefix=f"{param_name}.")
        else:
            mlflow.log_param(param_name, value)


def log_evaluation_results(
    stage: str,
    metrics: dict[str, float],
    artifacts: dict[str, str] | None = None,
) -> None:
    """Log evaluation results for a pipeline stage.

    Args:
        stage: Stage name (e.g., 'extractor', 'normalizer', 'integrator')
        metrics: Dictionary of metrics
        artifacts: Optional dictionary of artifact paths to log
    """
    # Log metrics with stage prefix
    for metric_name, value in metrics.items():
        mlflow.log_metric(f"{stage}_{metric_name}", value)

    # Log artifacts if provided
    if artifacts:
        for _artifact_name, artifact_path in artifacts.items():
            mlflow.log_artifact(artifact_path, artifact_path=stage)


def compare_runs(experiment_name: str, metric: str, top_n: int = 5) -> list[RunInfo]:
    """Compare runs by a specific metric.

    Args:
        experiment_name: Experiment name
        metric: Metric name to sort by
        top_n: Number of top runs to return

    Returns:
        List of run information dictionaries (partial structure typed as RunInfo)
    """
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        return []

    # Search for runs
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=[f"metrics.{metric} DESC"],
        max_results=top_n,
    )

    return cast(list[RunInfo], runs.to_dict("records"))


def get_best_model(experiment_name: str, metric: str, higher_is_better: bool = True) -> str | None:
    """Get the run ID of the best model by metric.

    Args:
        experiment_name: Experiment name
        metric: Metric to optimize
        higher_is_better: Whether higher values are better

    Returns:
        Run ID of best model, or None if no runs found
    """
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        return None

    order = "DESC" if higher_is_better else "ASC"
    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=[f"metrics.{metric} {order}"],
        max_results=1,
    )

    if len(runs) == 0:
        return None

    return str(runs.iloc[0]["run_id"])
