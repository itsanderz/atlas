#!/usr/bin/env python3
"""
Atlas Test Run Generator

This script generates a reference MLflow run with:
- Scalar metrics (loss, accuracy, grad_norm, learning_rate)
- Attention artifacts (for Recipe 1: Attention Grid, Recipe 2: Attention Summary)
- Projection artifacts (for Recipe 3: Matrix Pair)

Usage:
    python scripts/generate_test_run.py

This creates data in ./mlruns that can be used to validate Atlas end-to-end.
"""

import json
import os
import tempfile
from pathlib import Path

import mlflow
import numpy as np


def generate_scalar_metrics(num_steps: int = 500) -> dict:
    """Generate realistic training scalar metrics"""
    steps = np.arange(num_steps)

    # Training loss: decreasing with noise
    base_loss = 3.0 * np.exp(-steps / 100) + 0.1
    loss = base_loss + 0.1 * np.random.randn(num_steps)
    loss = np.maximum(loss, 0.05)

    # Validation loss: similar but with more variance
    val_base_loss = 3.2 * np.exp(-steps / 120) + 0.15
    val_loss = val_base_loss + 0.15 * np.random.randn(num_steps)
    val_loss = np.maximum(val_loss, 0.08)

    # Accuracy: increasing with noise
    base_acc = 1 - np.exp(-steps / 100)
    accuracy = base_acc * 0.95 + 0.03 * np.random.randn(num_steps)
    accuracy = np.clip(accuracy, 0, 0.99)

    # Gradient norm: starts high, stabilizes
    base_grad = 10 * np.exp(-steps / 50) + 0.5
    grad_norm = base_grad + 0.2 * np.random.randn(num_steps)
    grad_norm = np.maximum(grad_norm, 0.1)

    # Learning rate: warmup then decay
    warmup_steps = 50
    lr = np.zeros(num_steps)
    lr[:warmup_steps] = np.linspace(0, 1e-3, warmup_steps)
    lr[warmup_steps:] = 1e-3 * np.exp(-(steps[warmup_steps:] - warmup_steps) / 300)

    return {
        "train/loss": list(zip(steps, loss)),
        "val/loss": list(zip(steps, val_loss)),
        "train/accuracy": list(zip(steps, accuracy)),
        "train/grad_norm": list(zip(steps, grad_norm)),
        "train/learning_rate": list(zip(steps, lr)),
    }


def generate_attention_raw(
    num_heads: int = 8, seq_len: int = 64, num_layers: int = 4, num_steps: int = 3
) -> dict:
    """Generate attention pattern artifacts"""
    artifacts = {}

    for layer in range(num_layers):
        for step_idx, step in enumerate([100, 300, 500]):
            # Generate attention patterns
            # Mix of different attention patterns
            attn = np.zeros((num_heads, seq_len, seq_len))

            for head in range(num_heads):
                if head % 4 == 0:
                    # Diagonal attention (local)
                    for i in range(seq_len):
                        window = 5
                        start = max(0, i - window)
                        end = min(seq_len, i + window + 1)
                        attn[head, i, start:end] = np.random.rand(end - start)
                elif head % 4 == 1:
                    # Attend to first tokens (positional)
                    attn[head, :, :3] = np.random.rand(seq_len, 3) * 0.8
                    attn[head] += 0.1 * np.random.rand(seq_len, seq_len)
                elif head % 4 == 2:
                    # Attend to last tokens
                    attn[head, :, -3:] = np.random.rand(seq_len, 3) * 0.8
                    attn[head] += 0.1 * np.random.rand(seq_len, seq_len)
                else:
                    # Random attention
                    attn[head] = np.random.rand(seq_len, seq_len)

                # Normalize rows to sum to 1
                attn[head] /= attn[head].sum(axis=1, keepdims=True)

            artifacts[f"attention_raw/layer_{layer}_step_{step}.npz"] = {"attn": attn}

    return artifacts


def generate_attention_summary(
    seq_len: int = 64, num_layers: int = 4, num_steps: int = 3
) -> dict:
    """Generate attention summary artifacts (avg + entropy)"""
    artifacts = {}

    for layer in range(num_layers):
        for step in [100, 300, 500]:
            # Average attention pattern
            attn_avg = np.random.rand(seq_len, seq_len)
            # Add some structure
            for i in range(seq_len):
                attn_avg[i, max(0, i - 3) : min(seq_len, i + 4)] *= 2
            attn_avg /= attn_avg.sum(axis=1, keepdims=True)

            # Entropy per position
            # High entropy = uniform attention, low = focused
            entropy = -np.sum(attn_avg * np.log(attn_avg + 1e-10), axis=1)
            # Normalize
            entropy = entropy / np.log(seq_len)

            artifacts[f"attention_summary/layer_{layer}_step_{step}.npz"] = {
                "attn_avg": attn_avg,
                "entropy": entropy,
            }

    return artifacts


def generate_projection_artifacts(
    num_tokens: int = 32, num_layers: int = 4, num_steps: int = 3
) -> dict:
    """Generate projection norm and similarity artifacts"""
    artifacts = {}

    # Generate sample tokens
    tokens = [f"token_{i}" for i in range(num_tokens)]
    artifacts["proj/tokens.json"] = {"tokens": tokens}

    for layer in range(num_layers):
        for step in [100, 300, 500]:
            # Norms: varying magnitudes
            norms = 1 + 0.5 * np.random.randn(num_tokens)
            norms = np.abs(norms)

            # Similarity matrix: block diagonal structure
            similarity = np.zeros((num_tokens, num_tokens))
            block_size = num_tokens // 4

            for i in range(4):
                start = i * block_size
                end = start + block_size
                # Higher similarity within blocks
                similarity[start:end, start:end] = 0.5 + 0.3 * np.random.rand(
                    block_size, block_size
                )

            # Add some cross-block correlation
            similarity += 0.1 * np.random.rand(num_tokens, num_tokens)
            # Make symmetric
            similarity = (similarity + similarity.T) / 2
            # Diagonal is 1
            np.fill_diagonal(similarity, 1.0)

            artifacts[f"proj/layer_{layer}_step_{step}_norms.npy"] = norms
            artifacts[f"proj/layer_{layer}_step_{step}_similarity.npy"] = similarity

    return artifacts


def save_artifacts(run_id: str, artifacts: dict, client: mlflow.tracking.MlflowClient):
    """Save artifacts to MLflow"""
    with tempfile.TemporaryDirectory() as tmpdir:
        for path, data in artifacts.items():
            full_path = Path(tmpdir) / path
            full_path.parent.mkdir(parents=True, exist_ok=True)

            if path.endswith(".npz"):
                np.savez(str(full_path), **data)
            elif path.endswith(".npy"):
                np.save(str(full_path), data)
            elif path.endswith(".json"):
                with open(full_path, "w") as f:
                    json.dump(data, f, indent=2)

        # Log all artifacts
        for path in artifacts.keys():
            artifact_dir = str(Path(path).parent)
            artifact_file = Path(tmpdir) / path
            if artifact_file.exists():
                client.log_artifact(run_id, str(artifact_file), artifact_dir)


def main():
    """Generate test MLflow run"""
    print("Generating Atlas test run...")

    # Set tracking URI to local mlruns
    tracking_uri = "file:./mlruns"
    mlflow.set_tracking_uri(tracking_uri)

    # Create experiment
    experiment_name = "atlas-test-experiment"
    try:
        experiment_id = mlflow.create_experiment(experiment_name)
    except mlflow.exceptions.MlflowException:
        experiment = mlflow.get_experiment_by_name(experiment_name)
        experiment_id = experiment.experiment_id

    print(f"Using experiment: {experiment_name} (ID: {experiment_id})")

    # Start run
    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name="atlas-golden-run",
        tags={"atlas.test": "true", "model": "transformer", "dataset": "synthetic"},
    ) as run:
        run_id = run.info.run_id
        print(f"Created run: {run_id}")

        # Log parameters
        mlflow.log_params(
            {
                "model_type": "transformer",
                "num_layers": 4,
                "num_heads": 8,
                "hidden_dim": 256,
                "seq_len": 64,
                "batch_size": 32,
                "learning_rate": 1e-3,
                "warmup_steps": 50,
                "max_steps": 500,
            }
        )

        # Log scalar metrics
        print("Logging scalar metrics...")
        metrics = generate_scalar_metrics(num_steps=500)
        for metric_name, values in metrics.items():
            for step, value in values:
                mlflow.log_metric(metric_name, value, step=int(step))

        print("Generating attention artifacts...")
        attention_raw = generate_attention_raw()
        attention_summary = generate_attention_summary()
        projection = generate_projection_artifacts()

        # Combine all artifacts
        all_artifacts = {**attention_raw, **attention_summary, **projection}

        print("Saving artifacts to MLflow...")
        client = mlflow.tracking.MlflowClient()
        save_artifacts(run_id, all_artifacts, client)

        print(f"\nTest run generated successfully!")
        print(f"  Tracking URI: {tracking_uri}")
        print(f"  Experiment: {experiment_name}")
        print(f"  Run ID: {run_id}")
        print(f"\nTo use in Atlas:")
        print(f"  1. Open VS Code in this directory")
        print(f"  2. Click the Atlas icon in the sidebar")
        print(f"  3. Click 'Use Workspace ./mlruns'")
        print(f"  4. Select the experiment and run")


if __name__ == "__main__":
    main()
