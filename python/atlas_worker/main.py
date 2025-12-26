#!/usr/bin/env python3
"""
Atlas Worker Main Entry Point
Handles JSON-based communication with the VS Code extension
"""

import json
import sys
import os
import traceback
from typing import Any

from .mlflow_client import AtlasMLflowClient
from .plot_recipes import PlotRecipeGenerator


class AtlasWorker:
    """Main worker class that handles requests from the VS Code extension"""

    def __init__(self):
        self.mlflow_client = AtlasMLflowClient()
        self.plot_generator = PlotRecipeGenerator()
        self.cache_dir = os.environ.get("ATLAS_CACHE_DIR", ".atlas/cache")

    def handle_request(self, request: dict) -> dict:
        """Handle a single request and return a response"""
        request_id = request.get("id", "unknown")
        command = request.get("command", "")
        params = request.get("params", {})

        try:
            result = self._dispatch_command(command, params)
            return {
                "id": request_id,
                "success": True,
                "data": result.get("data"),
                "pythonSnippet": result.get("python_snippet"),
                "imagePath": result.get("image_path"),
            }
        except Exception as e:
            return {
                "id": request_id,
                "success": False,
                "error": str(e),
            }

    def _dispatch_command(self, command: str, params: dict) -> dict[str, Any]:
        """Dispatch command to appropriate handler"""
        handlers = {
            "connect": self._handle_connect,
            "list_experiments": self._handle_list_experiments,
            "list_runs": self._handle_list_runs,
            "get_run": self._handle_get_run,
            "get_metrics": self._handle_get_metrics,
            "list_artifacts": self._handle_list_artifacts,
            "download_artifact": self._handle_download_artifact,
            "generate_plot": self._handle_generate_plot,
        }

        handler = handlers.get(command)
        if not handler:
            raise ValueError(f"Unknown command: {command}")

        return handler(params)

    def _handle_connect(self, params: dict) -> dict:
        """Handle connect command"""
        tracking_uri = params.get("tracking_uri", "")
        self.mlflow_client.connect(tracking_uri)
        return {"data": {"connected": True, "tracking_uri": tracking_uri}}

    def _handle_list_experiments(self, params: dict) -> dict:
        """Handle list_experiments command"""
        experiments = self.mlflow_client.list_experiments()
        return {"data": experiments}

    def _handle_list_runs(self, params: dict) -> dict:
        """Handle list_runs command"""
        experiment_id = params.get("experiment_id", "")
        page_token = params.get("page_token")
        max_results = params.get("max_results", 100)

        result = self.mlflow_client.list_runs(experiment_id, page_token, max_results)
        return {"data": result}

    def _handle_get_run(self, params: dict) -> dict:
        """Handle get_run command"""
        run_id = params.get("run_id", "")
        run = self.mlflow_client.get_run(run_id)
        return {"data": run}

    def _handle_get_metrics(self, params: dict) -> dict:
        """Handle get_metrics command"""
        run_id = params.get("run_id", "")
        metric_key = params.get("metric_key", "")
        history = self.mlflow_client.get_metric_history(run_id, metric_key)
        return {"data": history}

    def _handle_list_artifacts(self, params: dict) -> dict:
        """Handle list_artifacts command"""
        run_id = params.get("run_id", "")
        path = params.get("path", "")
        artifacts = self.mlflow_client.list_artifacts(run_id, path)
        return {"data": artifacts}

    def _handle_download_artifact(self, params: dict) -> dict:
        """Handle download_artifact command"""
        run_id = params.get("run_id", "")
        path = params.get("path", "")
        local_path = self.mlflow_client.download_artifact(run_id, path, self.cache_dir)
        return {"data": local_path}

    def _handle_generate_plot(self, params: dict) -> dict:
        """Handle generate_plot command"""
        config = params.get("config", {})
        tracking_uri = params.get("tracking_uri", "")

        result = self.plot_generator.generate(
            config=config,
            mlflow_client=self.mlflow_client,
            cache_dir=self.cache_dir,
            tracking_uri=tracking_uri,
        )

        return {
            "data": {
                "image_base64": result.get("image_base64"),
                "metadata": result.get("metadata"),
            },
            "python_snippet": result.get("python_snippet"),
            "image_path": result.get("image_path"),
        }


def main():
    """Main entry point - reads JSON requests from stdin, writes responses to stdout"""
    worker = AtlasWorker()

    # Set matplotlib to non-interactive backend
    import matplotlib
    matplotlib.use("Agg")

    # Process requests line by line
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            request = json.loads(line)
            response = worker.handle_request(request)
        except json.JSONDecodeError as e:
            response = {
                "id": "unknown",
                "success": False,
                "error": f"Invalid JSON: {str(e)}",
            }
        except Exception as e:
            response = {
                "id": "unknown",
                "success": False,
                "error": f"Unexpected error: {str(e)}\n{traceback.format_exc()}",
            }

        # Write response as JSON line
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
