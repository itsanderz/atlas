"""
MLflow Client Module
Handles all MLflow operations for the Atlas worker
"""

import os
import hashlib
from pathlib import Path
from typing import Any, Optional

import mlflow
from mlflow.tracking import MlflowClient
from mlflow.entities import Run, Experiment


class AtlasMLflowClient:
    """Wrapper around MLflow client with Atlas-specific functionality"""

    def __init__(self):
        self.client: Optional[MlflowClient] = None
        self.tracking_uri: str = ""

    def connect(self, tracking_uri: str) -> None:
        """Connect to an MLflow tracking server"""
        # Handle file:// URIs
        if tracking_uri.startswith("file:"):
            path = tracking_uri.replace("file:", "")
            if not os.path.isabs(path):
                path = os.path.abspath(path)
            tracking_uri = f"file:{path}"

        mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient(tracking_uri=tracking_uri)
        self.tracking_uri = tracking_uri

        # Verify connection by listing experiments
        try:
            list(self.client.search_experiments())
        except Exception as e:
            raise ConnectionError(f"Failed to connect to MLflow: {str(e)}")

    def _ensure_connected(self) -> MlflowClient:
        """Ensure client is connected and return it"""
        if self.client is None:
            raise RuntimeError("Not connected to MLflow. Call connect() first.")
        return self.client

    def list_experiments(self) -> list[dict[str, Any]]:
        """List all experiments"""
        client = self._ensure_connected()
        experiments = client.search_experiments()

        return [
            {
                "experimentId": exp.experiment_id,
                "name": exp.name,
                "artifactLocation": exp.artifact_location,
                "lifecycleStage": exp.lifecycle_stage,
                "tags": dict(exp.tags) if exp.tags else {},
            }
            for exp in experiments
        ]

    def list_runs(
        self,
        experiment_id: str,
        page_token: Optional[str] = None,
        max_results: int = 100,
    ) -> dict[str, Any]:
        """List runs in an experiment with pagination"""
        client = self._ensure_connected()

        # Search runs
        runs = client.search_runs(
            experiment_ids=[experiment_id],
            max_results=max_results,
            page_token=page_token,
            order_by=["start_time DESC"],
        )

        run_list = []
        for run in runs:
            run_list.append(self._run_to_dict(run))

        return {
            "runs": run_list,
            "next_page_token": runs.token if hasattr(runs, "token") else None,
        }

    def get_run(self, run_id: str) -> dict[str, Any]:
        """Get detailed run information"""
        client = self._ensure_connected()
        run = client.get_run(run_id)
        return self._run_to_dict(run)

    def _run_to_dict(self, run: Run) -> dict[str, Any]:
        """Convert MLflow Run to dictionary"""
        info = run.info
        data = run.data

        # Get latest metric values
        metrics = {}
        for key, value in data.metrics.items():
            metrics[key] = value

        return {
            "info": {
                "runId": info.run_id,
                "runName": info.run_name or "",
                "experimentId": info.experiment_id,
                "status": info.status,
                "startTime": info.start_time,
                "endTime": info.end_time,
                "artifactUri": info.artifact_uri,
                "lifecycleStage": info.lifecycle_stage,
            },
            "data": {
                "metrics": metrics,
                "params": dict(data.params),
                "tags": dict(data.tags),
            },
        }

    def get_metric_history(self, run_id: str, metric_key: str) -> dict[str, Any]:
        """Get metric history for a run"""
        client = self._ensure_connected()
        history = client.get_metric_history(run_id, metric_key)

        return {
            "key": metric_key,
            "values": [m.value for m in history],
            "steps": [m.step for m in history],
            "timestamps": [m.timestamp for m in history],
        }

    def list_artifacts(self, run_id: str, path: str = "") -> list[dict[str, Any]]:
        """List artifacts for a run"""
        client = self._ensure_connected()
        artifacts = client.list_artifacts(run_id, path)

        return [
            {
                "path": a.path,
                "isDir": a.is_dir,
                "fileSize": a.file_size if hasattr(a, "file_size") else None,
            }
            for a in artifacts
        ]

    def download_artifact(self, run_id: str, path: str, cache_dir: str) -> str:
        """Download an artifact to local cache"""
        client = self._ensure_connected()

        # Create cache directory structure
        uri_hash = hashlib.md5(self.tracking_uri.encode()).hexdigest()[:8]
        run_cache_dir = Path(cache_dir) / uri_hash / run_id
        run_cache_dir.mkdir(parents=True, exist_ok=True)

        # Download artifact
        local_path = client.download_artifacts(run_id, path, str(run_cache_dir))
        return local_path

    def get_artifact_local_path(
        self, run_id: str, artifact_path: str, cache_dir: str
    ) -> str:
        """Get local path for an artifact, downloading if necessary"""
        uri_hash = hashlib.md5(self.tracking_uri.encode()).hexdigest()[:8]
        cached_path = Path(cache_dir) / uri_hash / run_id / artifact_path

        if cached_path.exists():
            return str(cached_path)

        return self.download_artifact(run_id, artifact_path, cache_dir)

    def find_latest_artifact(
        self, run_id: str, pattern: str, layer: int, cache_dir: str
    ) -> Optional[str]:
        """Find the latest artifact matching a pattern with layer placeholder"""
        client = self._ensure_connected()

        # Get artifact directory
        base_path = pattern.rsplit("/", 1)[0] if "/" in pattern else ""

        try:
            artifacts = client.list_artifacts(run_id, base_path)
        except Exception:
            return None

        # Look for matching files
        matching = []
        pattern_base = pattern.replace("{L}", str(layer)).replace("{S}", "")

        for artifact in artifacts:
            if not artifact.is_dir and pattern_base.replace("{S}", "") in artifact.path:
                # Extract step number
                name = artifact.path.rsplit("/", 1)[-1]
                try:
                    # Try to extract step from filename
                    step_str = name.replace(pattern_base.split("{S}")[0].rsplit("/", 1)[-1], "")
                    step_str = step_str.split("_")[0].split(".")[0]
                    if step_str.isdigit():
                        matching.append((int(step_str), artifact.path))
                except (ValueError, IndexError):
                    continue

        if not matching:
            return None

        # Return path with highest step
        matching.sort(key=lambda x: x[0], reverse=True)
        return matching[0][1]
