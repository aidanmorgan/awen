"""Tests for MLflow integration."""

import tempfile
from pathlib import Path

import mlflow
import pytest

from awen.evaluation import (
    compare_runs,
    get_best_model,
    log_evaluation_results,
    log_metrics,
    log_model_config,
    log_params,
    setup_mlflow,
)


@pytest.fixture
def temp_mlflow_dir():
    """Create temporary MLflow tracking directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tracking_uri = f"file://{tmpdir}"
        yield tracking_uri


class TestMLflowSetup:
    """Test MLflow setup and configuration."""

    def test_setup_mlflow(self, temp_mlflow_dir: str) -> None:
        """Test MLflow experiment setup."""
        experiment_id = setup_mlflow("test_experiment", tracking_uri=temp_mlflow_dir)

        assert experiment_id is not None

        # Verify experiment was created
        experiment = mlflow.get_experiment_by_name("test_experiment")
        assert experiment is not None
        assert experiment.name == "test_experiment"

    def test_setup_mlflow_reuses_existing(self, temp_mlflow_dir: str) -> None:
        """Test that setup reuses existing experiment."""
        exp_id_1 = setup_mlflow("test_experiment", tracking_uri=temp_mlflow_dir)
        exp_id_2 = setup_mlflow("test_experiment", tracking_uri=temp_mlflow_dir)

        assert exp_id_1 == exp_id_2


class TestMLflowLogging:
    """Test MLflow logging utilities."""

    def test_log_metrics(self, temp_mlflow_dir: str) -> None:
        """Test logging multiple metrics."""
        setup_mlflow("test_experiment", tracking_uri=temp_mlflow_dir)

        with mlflow.start_run():
            log_metrics({
                "accuracy": 0.95,
                "recall": 0.92,
                "precision": 0.88,
            })

            run = mlflow.active_run()
            assert run is not None

        # Verify metrics were logged
        run_data = mlflow.get_run(run.info.run_id)
        assert run_data.data.metrics["accuracy"] == 0.95
        assert run_data.data.metrics["recall"] == 0.92

    def test_log_params(self, temp_mlflow_dir: str) -> None:
        """Test logging parameters."""
        setup_mlflow("test_experiment", tracking_uri=temp_mlflow_dir)

        with mlflow.start_run():
            log_params({
                "model_type": "extractor",
                "batch_size": 32,
                "learning_rate": 0.001,
            })

            run = mlflow.active_run()
            assert run is not None

        # Verify params were logged
        run_data = mlflow.get_run(run.info.run_id)
        assert run_data.data.params["model_type"] == "extractor"
        assert run_data.data.params["batch_size"] == "32"

    def test_log_model_config(self, temp_mlflow_dir: str) -> None:
        """Test logging nested model configuration."""
        setup_mlflow("test_experiment", tracking_uri=temp_mlflow_dir)

        config = {
            "model": {
                "type": "extractor",
                "lora": {
                    "rank": 16,
                    "alpha": 32,
                },
            },
            "training": {
                "batch_size": 32,
                "epochs": 5,
            },
        }

        with mlflow.start_run():
            log_model_config(config)

            run = mlflow.active_run()
            assert run is not None

        # Verify nested params were logged with correct names
        run_data = mlflow.get_run(run.info.run_id)
        assert "model.type" in run_data.data.params
        assert "model.lora.rank" in run_data.data.params
        assert run_data.data.params["model.lora.rank"] == "16"

    def test_log_evaluation_results(self, temp_mlflow_dir: str) -> None:
        """Test logging evaluation results for a stage."""
        setup_mlflow("test_experiment", tracking_uri=temp_mlflow_dir)

        metrics = {
            "recall": 0.85,
            "precision": 0.88,
            "f1": 0.86,
        }

        with mlflow.start_run():
            log_evaluation_results("extractor", metrics)

            run = mlflow.active_run()
            assert run is not None

        # Verify stage-prefixed metrics
        run_data = mlflow.get_run(run.info.run_id)
        assert run_data.data.metrics["extractor_recall"] == 0.85
        assert run_data.data.metrics["extractor_precision"] == 0.88


class TestMLflowQueries:
    """Test MLflow query utilities."""

    def test_compare_runs(self, temp_mlflow_dir: str) -> None:
        """Test comparing runs by metric."""
        setup_mlflow("test_experiment", tracking_uri=temp_mlflow_dir)

        # Create multiple runs with different accuracies
        for accuracy in [0.80, 0.85, 0.90, 0.75, 0.95]:
            with mlflow.start_run():
                mlflow.log_metric("accuracy", accuracy)

        # Get top 3 runs by accuracy
        top_runs = compare_runs("test_experiment", "accuracy", top_n=3)

        assert len(top_runs) == 3
        # Should be sorted in descending order
        assert top_runs[0]["metrics.accuracy"] >= top_runs[1]["metrics.accuracy"]

    def test_get_best_model(self, temp_mlflow_dir: str) -> None:
        """Test getting best model by metric."""
        setup_mlflow("test_experiment", tracking_uri=temp_mlflow_dir)

        # Create runs
        run_ids = []
        for recall in [0.80, 0.95, 0.85]:
            with mlflow.start_run():
                mlflow.log_metric("recall", recall)
                run_ids.append(mlflow.active_run().info.run_id)

        # Get best model by recall
        best_run_id = get_best_model("test_experiment", "recall", higher_is_better=True)

        assert best_run_id == run_ids[1]  # The one with 0.95 recall

    def test_get_best_model_lower_is_better(self, temp_mlflow_dir: str) -> None:
        """Test getting best model when lower is better."""
        setup_mlflow("test_experiment", tracking_uri=temp_mlflow_dir)

        run_ids = []
        for loss in [0.5, 0.2, 0.3]:
            with mlflow.start_run():
                mlflow.log_metric("loss", loss)
                run_ids.append(mlflow.active_run().info.run_id)

        # Get best model by loss (lower is better)
        best_run_id = get_best_model("test_experiment", "loss", higher_is_better=False)

        assert best_run_id == run_ids[1]  # The one with 0.2 loss
