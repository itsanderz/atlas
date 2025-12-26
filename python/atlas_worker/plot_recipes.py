"""
Plot Recipes Module
Generates matplotlib/seaborn figures for Atlas diagnostic visualizations
"""

import base64
import io
import os
import json
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns

from .mlflow_client import AtlasMLflowClient


# Set dark theme
plt.style.use("dark_background")
sns.set_theme(style="darkgrid", palette="muted")


class PlotRecipeGenerator:
    """Generates plots based on recipe configurations"""

    def __init__(self):
        self.preview_max_dim = int(os.environ.get("ATLAS_PREVIEW_MAX_DIM", "256"))

    def generate(
        self,
        config: dict,
        mlflow_client: AtlasMLflowClient,
        cache_dir: str,
        tracking_uri: str,
    ) -> dict[str, Any]:
        """Generate a plot based on the recipe configuration"""
        plot_type = config.get("type", "")

        generators = {
            "scalar_dashboard": self._generate_scalar_dashboard,
            "attention_grid": self._generate_attention_grid,
            "attention_summary": self._generate_attention_summary,
            "matrix_pair": self._generate_matrix_pair,
        }

        generator = generators.get(plot_type)
        if not generator:
            raise ValueError(f"Unknown plot type: {plot_type}")

        return generator(config, mlflow_client, cache_dir, tracking_uri)

    def _generate_scalar_dashboard(
        self,
        config: dict,
        mlflow_client: AtlasMLflowClient,
        cache_dir: str,
        tracking_uri: str,
    ) -> dict[str, Any]:
        """Generate a scalar dashboard with multiple metric panels"""
        run_id = config["runId"]
        metrics = config["metrics"]
        layout = config["layout"]
        smoothing = config.get("smoothing", {"enabled": False, "alpha": 0.9})
        log_scale = config.get("logScale", False)

        rows, cols = layout["rows"], layout["cols"]

        # Fetch metric histories
        histories = {}
        for metric_key in metrics:
            history = mlflow_client.get_metric_history(run_id, metric_key)
            histories[metric_key] = history

        # Create figure
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))
        if rows == 1 and cols == 1:
            axes = np.array([[axes]])
        elif rows == 1:
            axes = axes.reshape(1, -1)
        elif cols == 1:
            axes = axes.reshape(-1, 1)

        for idx, metric_key in enumerate(metrics):
            if idx >= rows * cols:
                break

            row, col = idx // cols, idx % cols
            ax = axes[row, col]

            history = histories.get(metric_key, {})
            steps = history.get("steps", [])
            values = history.get("values", [])

            if len(steps) > 0:
                # Apply smoothing if enabled
                if smoothing.get("enabled", False):
                    alpha = smoothing.get("alpha", 0.9)
                    smoothed = self._ema_smooth(values, alpha)
                    ax.plot(steps, values, alpha=0.3, color="C0", linewidth=0.5)
                    ax.plot(steps, smoothed, color="C0", linewidth=1.5)
                else:
                    ax.plot(steps, values, color="C0", linewidth=1)

            ax.set_title(metric_key, fontsize=10)
            ax.set_xlabel("Step", fontsize=8)
            ax.set_ylabel("Value", fontsize=8)
            ax.tick_params(labelsize=7)

            if log_scale:
                ax.set_yscale("log")

        # Hide unused subplots
        for idx in range(len(metrics), rows * cols):
            row, col = idx // cols, idx % cols
            axes[row, col].set_visible(False)

        fig.tight_layout()

        # Generate output
        return self._finalize_figure(
            fig,
            config,
            cache_dir,
            self._generate_scalar_dashboard_snippet(config, tracking_uri),
        )

    def _generate_attention_grid(
        self,
        config: dict,
        mlflow_client: AtlasMLflowClient,
        cache_dir: str,
        tracking_uri: str,
    ) -> dict[str, Any]:
        """Generate multi-head attention heatmap grid"""
        run_id = config["runId"]
        layer = config["layer"]
        step = config.get("step", "latest")
        artifact_path = config.get("artifactPath")
        normalization = config.get("normalization", "shared")
        colormap = config.get("colormap", "viridis")
        downsample = config.get("downsample", True)

        # Determine artifact path
        if not artifact_path:
            artifact_path = f"attention_raw/layer_{layer}_step_{step}.npz"
            if step == "latest":
                found = mlflow_client.find_latest_artifact(
                    run_id, f"attention_raw/layer_{layer}_step_{{S}}.npz", layer, cache_dir
                )
                if found:
                    artifact_path = found

        # Download and load artifact
        local_path = mlflow_client.get_artifact_local_path(run_id, artifact_path, cache_dir)
        data = np.load(local_path)

        if "attn" not in data:
            raise ValueError(f"Artifact missing 'attn' key. Available keys: {list(data.keys())}")

        attn = data["attn"]  # Shape: [heads, T, T]
        num_heads, T, _ = attn.shape

        # Downsample if needed
        if downsample and T > self.preview_max_dim:
            factor = T // self.preview_max_dim
            attn = attn[:, ::factor, ::factor]
            T = attn.shape[1]

        # Determine grid layout
        grid_cols = int(np.ceil(np.sqrt(num_heads)))
        grid_rows = int(np.ceil(num_heads / grid_cols))

        fig, axes = plt.subplots(
            grid_rows, grid_cols, figsize=(3 * grid_cols, 3 * grid_rows)
        )
        if grid_rows == 1 and grid_cols == 1:
            axes = np.array([[axes]])
        elif grid_rows == 1:
            axes = axes.reshape(1, -1)
        elif grid_cols == 1:
            axes = axes.reshape(-1, 1)

        # Determine normalization range
        if normalization == "shared":
            vmin, vmax = attn.min(), attn.max()
        else:
            vmin, vmax = None, None

        for idx in range(num_heads):
            row, col = idx // grid_cols, idx % grid_cols
            ax = axes[row, col]

            head_attn = attn[idx]
            if normalization == "per_head":
                vmin, vmax = head_attn.min(), head_attn.max()

            im = ax.imshow(head_attn, cmap=colormap, vmin=vmin, vmax=vmax, aspect="auto")
            ax.set_title(f"Head {idx}", fontsize=9)
            ax.tick_params(labelsize=6)

        # Hide unused subplots
        for idx in range(num_heads, grid_rows * grid_cols):
            row, col = idx // grid_cols, idx % grid_cols
            axes[row, col].set_visible(False)

        fig.suptitle(f"Attention Grid - Layer {layer}", fontsize=12)
        fig.tight_layout()

        # Add colorbar
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="Attention")

        return self._finalize_figure(
            fig,
            config,
            cache_dir,
            self._generate_attention_grid_snippet(config, tracking_uri, artifact_path),
        )

    def _generate_attention_summary(
        self,
        config: dict,
        mlflow_client: AtlasMLflowClient,
        cache_dir: str,
        tracking_uri: str,
    ) -> dict[str, Any]:
        """Generate attention summary: avg heatmap + entropy bar"""
        run_id = config["runId"]
        layer = config["layer"]
        step = config.get("step", "latest")
        artifact_path = config.get("artifactPath")
        colormap = config.get("colormap", "viridis")
        entropy_smoothing = config.get("entropySmoothing", False)

        # Determine artifact path
        if not artifact_path:
            artifact_path = f"attention_summary/layer_{layer}_step_{step}.npz"
            if step == "latest":
                found = mlflow_client.find_latest_artifact(
                    run_id, f"attention_summary/layer_{layer}_step_{{S}}.npz", layer, cache_dir
                )
                if found:
                    artifact_path = found

        # Download and load artifact
        local_path = mlflow_client.get_artifact_local_path(run_id, artifact_path, cache_dir)
        data = np.load(local_path)

        if "attn_avg" not in data or "entropy" not in data:
            raise ValueError(
                f"Artifact missing required keys. Available: {list(data.keys())}, "
                f"Required: attn_avg, entropy"
            )

        attn_avg = data["attn_avg"]  # Shape: [T, T]
        entropy = data["entropy"]  # Shape: [T]

        # Downsample if needed
        T = attn_avg.shape[0]
        if T > self.preview_max_dim:
            factor = T // self.preview_max_dim
            attn_avg = attn_avg[::factor, ::factor]
            entropy = entropy[::factor]
            T = attn_avg.shape[0]

        # Create figure with two subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Attention heatmap
        im = ax1.imshow(attn_avg, cmap=colormap, aspect="auto")
        ax1.set_title(f"Average Attention - Layer {layer}", fontsize=11)
        ax1.set_xlabel("Key Position", fontsize=9)
        ax1.set_ylabel("Query Position", fontsize=9)
        fig.colorbar(im, ax=ax1, shrink=0.8)

        # Entropy bar plot
        positions = np.arange(T)
        if entropy_smoothing:
            entropy = self._ema_smooth(entropy.tolist(), 0.8)

        ax2.bar(positions, entropy, color="C1", alpha=0.8, width=1.0)
        ax2.set_title("Attention Entropy", fontsize=11)
        ax2.set_xlabel("Position", fontsize=9)
        ax2.set_ylabel("Entropy", fontsize=9)
        ax2.set_xlim(-0.5, T - 0.5)

        fig.tight_layout()

        return self._finalize_figure(
            fig,
            config,
            cache_dir,
            self._generate_attention_summary_snippet(config, tracking_uri, artifact_path),
        )

    def _generate_matrix_pair(
        self,
        config: dict,
        mlflow_client: AtlasMLflowClient,
        cache_dir: str,
        tracking_uri: str,
    ) -> dict[str, Any]:
        """Generate matrix pair: norms bar chart + similarity heatmap"""
        run_id = config["runId"]
        layer = config["layer"]
        step = config.get("step", "latest")
        norms_path = config.get("normsPath")
        similarity_path = config.get("similarityPath")
        labels_path = config.get("labelsPath")
        label_density = config.get("labelDensity", 1)
        similarity_scaling = config.get("similarityScaling", "auto")

        # Determine artifact paths
        if not norms_path:
            norms_path = f"proj/layer_{layer}_step_{step}_norms.npy"
        if not similarity_path:
            similarity_path = f"proj/layer_{layer}_step_{step}_similarity.npy"
        if not labels_path:
            labels_path = "proj/tokens.json"

        # Download and load artifacts
        norms_local = mlflow_client.get_artifact_local_path(run_id, norms_path, cache_dir)
        sim_local = mlflow_client.get_artifact_local_path(run_id, similarity_path, cache_dir)

        norms = np.load(norms_local)  # Shape: [N]
        similarity = np.load(sim_local)  # Shape: [N, N]

        # Try to load labels
        labels = None
        try:
            labels_local = mlflow_client.get_artifact_local_path(run_id, labels_path, cache_dir)
            with open(labels_local) as f:
                label_data = json.load(f)
                labels = label_data.get("tokens", [])
        except Exception:
            pass

        N = len(norms)

        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Norms bar chart
        positions = np.arange(N)
        ax1.bar(positions, norms, color="C0", alpha=0.8, width=0.8)
        ax1.set_title(f"Projection Norms - Layer {layer}", fontsize=11)
        ax1.set_xlabel("Token", fontsize=9)
        ax1.set_ylabel("Norm", fontsize=9)
        ax1.set_xlim(-0.5, N - 0.5)

        if labels and label_density > 0:
            tick_positions = positions[::label_density]
            tick_labels = [labels[i] if i < len(labels) else "" for i in tick_positions]
            ax1.set_xticks(tick_positions)
            ax1.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=7)

        # Similarity heatmap
        if similarity_scaling == "auto":
            vmin, vmax = similarity.min(), similarity.max()
        else:
            vmin, vmax = -1, 1

        im = ax2.imshow(similarity, cmap="RdBu_r", vmin=vmin, vmax=vmax, aspect="auto")
        ax2.set_title(f"Similarity Matrix - Layer {layer}", fontsize=11)
        ax2.set_xlabel("Token", fontsize=9)
        ax2.set_ylabel("Token", fontsize=9)

        if labels and label_density > 0:
            tick_positions = positions[::label_density]
            tick_labels = [labels[i] if i < len(labels) else "" for i in tick_positions]
            ax2.set_xticks(tick_positions)
            ax2.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=7)
            ax2.set_yticks(tick_positions)
            ax2.set_yticklabels(tick_labels, fontsize=7)

        fig.colorbar(im, ax=ax2, shrink=0.8, label="Cosine Similarity")

        fig.tight_layout()

        return self._finalize_figure(
            fig,
            config,
            cache_dir,
            self._generate_matrix_pair_snippet(
                config, tracking_uri, norms_path, similarity_path, labels_path
            ),
        )

    def _ema_smooth(self, values: list, alpha: float) -> list:
        """Apply exponential moving average smoothing"""
        if not values:
            return values
        smoothed = [values[0]]
        for v in values[1:]:
            smoothed.append(alpha * smoothed[-1] + (1 - alpha) * v)
        return smoothed

    def _finalize_figure(
        self, fig: plt.Figure, config: dict, cache_dir: str, python_snippet: str
    ) -> dict[str, Any]:
        """Finalize figure and return result dictionary"""
        # Save to cache
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{config['type']}_{timestamp}.png"
        cache_path = Path(cache_dir) / "figures" / filename
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        fig.savefig(str(cache_path), dpi=100, bbox_inches="tight", facecolor="#1e1e1e")

        # Also generate base64
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight", facecolor="#1e1e1e")
        buf.seek(0)
        image_base64 = base64.b64encode(buf.read()).decode("utf-8")

        plt.close(fig)

        return {
            "image_path": str(cache_path),
            "image_base64": image_base64,
            "python_snippet": python_snippet,
            "metadata": {
                "width": int(fig.get_figwidth() * 100),
                "height": int(fig.get_figheight() * 100),
                "dpi": 100,
                "generatedAt": datetime.now().isoformat(),
            },
        }

    def _generate_scalar_dashboard_snippet(
        self, config: dict, tracking_uri: str
    ) -> str:
        """Generate reproducible Python snippet for scalar dashboard"""
        metrics = config["metrics"]
        layout = config["layout"]
        smoothing = config.get("smoothing", {"enabled": False, "alpha": 0.9})
        log_scale = config.get("logScale", False)

        return f'''"""
Reproducible Scalar Dashboard
Generated by Atlas
"""
import mlflow
import matplotlib.pyplot as plt
import numpy as np

# Configuration
TRACKING_URI = "{tracking_uri}"
RUN_ID = "{config["runId"]}"
METRICS = {metrics}
LAYOUT = ({layout["rows"]}, {layout["cols"]})
SMOOTHING_ENABLED = {smoothing.get("enabled", False)}
SMOOTHING_ALPHA = {smoothing.get("alpha", 0.9)}
LOG_SCALE = {log_scale}

def ema_smooth(values, alpha):
    smoothed = [values[0]]
    for v in values[1:]:
        smoothed.append(alpha * smoothed[-1] + (1 - alpha) * v)
    return smoothed

# Connect to MLflow
mlflow.set_tracking_uri(TRACKING_URI)
client = mlflow.tracking.MlflowClient()

# Fetch metrics
histories = {{}}
for metric_key in METRICS:
    history = client.get_metric_history(RUN_ID, metric_key)
    histories[metric_key] = {{
        "steps": [m.step for m in history],
        "values": [m.value for m in history]
    }}

# Create plot
plt.style.use("dark_background")
rows, cols = LAYOUT
fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))

if rows == 1 and cols == 1:
    axes = np.array([[axes]])
elif rows == 1:
    axes = axes.reshape(1, -1)
elif cols == 1:
    axes = axes.reshape(-1, 1)

for idx, metric_key in enumerate(METRICS):
    if idx >= rows * cols:
        break
    row, col = idx // cols, idx % cols
    ax = axes[row, col]

    h = histories[metric_key]
    if SMOOTHING_ENABLED:
        smoothed = ema_smooth(h["values"], SMOOTHING_ALPHA)
        ax.plot(h["steps"], h["values"], alpha=0.3, linewidth=0.5)
        ax.plot(h["steps"], smoothed, linewidth=1.5)
    else:
        ax.plot(h["steps"], h["values"])

    ax.set_title(metric_key)
    ax.set_xlabel("Step")
    ax.set_ylabel("Value")
    if LOG_SCALE:
        ax.set_yscale("log")

fig.tight_layout()
plt.show()
'''

    def _generate_attention_grid_snippet(
        self, config: dict, tracking_uri: str, artifact_path: str
    ) -> str:
        """Generate reproducible Python snippet for attention grid"""
        return f'''"""
Reproducible Attention Grid
Generated by Atlas
"""
import mlflow
import matplotlib.pyplot as plt
import numpy as np

# Configuration
TRACKING_URI = "{tracking_uri}"
RUN_ID = "{config["runId"]}"
ARTIFACT_PATH = "{artifact_path}"
NORMALIZATION = "{config.get("normalization", "shared")}"
COLORMAP = "{config.get("colormap", "viridis")}"

# Connect to MLflow and download artifact
mlflow.set_tracking_uri(TRACKING_URI)
client = mlflow.tracking.MlflowClient()
local_path = client.download_artifacts(RUN_ID, ARTIFACT_PATH)
data = np.load(local_path)
attn = data["attn"]  # Shape: [heads, T, T]

num_heads = attn.shape[0]
grid_cols = int(np.ceil(np.sqrt(num_heads)))
grid_rows = int(np.ceil(num_heads / grid_cols))

# Create plot
plt.style.use("dark_background")
fig, axes = plt.subplots(grid_rows, grid_cols, figsize=(3 * grid_cols, 3 * grid_rows))

if grid_rows == 1 and grid_cols == 1:
    axes = np.array([[axes]])
elif grid_rows == 1:
    axes = axes.reshape(1, -1)
elif grid_cols == 1:
    axes = axes.reshape(-1, 1)

vmin, vmax = (attn.min(), attn.max()) if NORMALIZATION == "shared" else (None, None)

for idx in range(num_heads):
    row, col = idx // grid_cols, idx % grid_cols
    ax = axes[row, col]
    head_attn = attn[idx]
    if NORMALIZATION == "per_head":
        vmin, vmax = head_attn.min(), head_attn.max()
    ax.imshow(head_attn, cmap=COLORMAP, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_title(f"Head {{idx}}")

for idx in range(num_heads, grid_rows * grid_cols):
    row, col = idx // grid_cols, idx % grid_cols
    axes[row, col].set_visible(False)

fig.suptitle(f"Attention Grid - Layer {config["layer"]}")
fig.tight_layout()
plt.show()
'''

    def _generate_attention_summary_snippet(
        self, config: dict, tracking_uri: str, artifact_path: str
    ) -> str:
        """Generate reproducible Python snippet for attention summary"""
        return f'''"""
Reproducible Attention Summary
Generated by Atlas
"""
import mlflow
import matplotlib.pyplot as plt
import numpy as np

# Configuration
TRACKING_URI = "{tracking_uri}"
RUN_ID = "{config["runId"]}"
ARTIFACT_PATH = "{artifact_path}"
COLORMAP = "{config.get("colormap", "viridis")}"
ENTROPY_SMOOTHING = {config.get("entropySmoothing", False)}

def ema_smooth(values, alpha=0.8):
    smoothed = [values[0]]
    for v in values[1:]:
        smoothed.append(alpha * smoothed[-1] + (1 - alpha) * v)
    return np.array(smoothed)

# Connect to MLflow and download artifact
mlflow.set_tracking_uri(TRACKING_URI)
client = mlflow.tracking.MlflowClient()
local_path = client.download_artifacts(RUN_ID, ARTIFACT_PATH)
data = np.load(local_path)

attn_avg = data["attn_avg"]
entropy = data["entropy"]

# Create plot
plt.style.use("dark_background")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Attention heatmap
im = ax1.imshow(attn_avg, cmap=COLORMAP, aspect="auto")
ax1.set_title(f"Average Attention - Layer {config["layer"]}")
ax1.set_xlabel("Key Position")
ax1.set_ylabel("Query Position")
fig.colorbar(im, ax=ax1, shrink=0.8)

# Entropy bar
if ENTROPY_SMOOTHING:
    entropy = ema_smooth(entropy)
ax2.bar(range(len(entropy)), entropy, alpha=0.8, width=1.0)
ax2.set_title("Attention Entropy")
ax2.set_xlabel("Position")
ax2.set_ylabel("Entropy")

fig.tight_layout()
plt.show()
'''

    def _generate_matrix_pair_snippet(
        self,
        config: dict,
        tracking_uri: str,
        norms_path: str,
        similarity_path: str,
        labels_path: str,
    ) -> str:
        """Generate reproducible Python snippet for matrix pair"""
        return f'''"""
Reproducible Matrix Pair
Generated by Atlas
"""
import mlflow
import matplotlib.pyplot as plt
import numpy as np
import json

# Configuration
TRACKING_URI = "{tracking_uri}"
RUN_ID = "{config["runId"]}"
NORMS_PATH = "{norms_path}"
SIMILARITY_PATH = "{similarity_path}"
LABELS_PATH = "{labels_path}"
LABEL_DENSITY = {config.get("labelDensity", 1)}
SIMILARITY_SCALING = "{config.get("similarityScaling", "auto")}"

# Connect to MLflow and download artifacts
mlflow.set_tracking_uri(TRACKING_URI)
client = mlflow.tracking.MlflowClient()

norms = np.load(client.download_artifacts(RUN_ID, NORMS_PATH))
similarity = np.load(client.download_artifacts(RUN_ID, SIMILARITY_PATH))

labels = None
try:
    labels_local = client.download_artifacts(RUN_ID, LABELS_PATH)
    with open(labels_local) as f:
        labels = json.load(f).get("tokens", [])
except Exception:
    pass

N = len(norms)

# Create plot
plt.style.use("dark_background")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Norms bar chart
ax1.bar(range(N), norms, alpha=0.8, width=0.8)
ax1.set_title(f"Projection Norms - Layer {config["layer"]}")
ax1.set_xlabel("Token")
ax1.set_ylabel("Norm")

if labels and LABEL_DENSITY > 0:
    ticks = range(0, N, LABEL_DENSITY)
    ax1.set_xticks(ticks)
    ax1.set_xticklabels([labels[i] for i in ticks], rotation=45, ha="right")

# Similarity heatmap
vmin, vmax = (similarity.min(), similarity.max()) if SIMILARITY_SCALING == "auto" else (-1, 1)
im = ax2.imshow(similarity, cmap="RdBu_r", vmin=vmin, vmax=vmax, aspect="auto")
ax2.set_title(f"Similarity Matrix - Layer {config["layer"]}")
fig.colorbar(im, ax=ax2, shrink=0.8, label="Cosine Similarity")

fig.tight_layout()
plt.show()
'''
