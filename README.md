# Atlas

VS Code/Cursor extension for MLflow run visualization with matplotlib/seaborn diagnostics.

## Features

- **MLflow Connectivity**: Connect to local (`file:./mlruns`) or remote MLflow tracking servers
- **Run Browser**: Browse experiments and runs with search/filtering
- **Scalar Dashboard**: Generate multi-panel metric dashboards with EMA smoothing and log scale
- **Diagnostic Plots**: Built-in plot recipes for:
  - **Attention Grid**: Multi-head attention heatmap visualization
  - **Attention Summary**: Averaged attention + entropy bar plot
  - **Matrix Pair**: Projection norms + similarity heatmap
- **Figure Export**: Export to PNG, SVG, or PDF
- **Copy Python**: Get reproducible Python snippets for any generated plot

## Installation

### Prerequisites

- VS Code 1.85+ or Cursor
- Python 3.9+
- Node.js 18+

### Setup

1. Clone the repository:
   ```bash
   git clone <repo-url>
   cd atlas
   ```

2. Install Python dependencies:
   ```bash
   cd python
   pip install -r requirements.txt
   cd ..
   ```

3. Install Node.js dependencies:
   ```bash
   npm install
   ```

4. Build the extension:
   ```bash
   npm run compile
   ```

5. Launch in VS Code:
   - Press F5 to launch the Extension Development Host
   - Or package with: `vsce package`

## Quick Start

1. Generate test data:
   ```bash
   python scripts/generate_test_run.py
   ```

2. Open VS Code in the project directory

3. Click the Atlas icon in the sidebar

4. Click "Use Workspace ./mlruns" to connect

5. Select an experiment and run

6. Use the tabs to:
   - **Scalars**: Select metrics and generate dashboards
   - **Artifacts**: Browse and preview artifacts
   - **Diagnostics**: Generate attention/projection visualizations

## Configuration

Configure Atlas in VS Code settings:

| Setting | Default | Description |
|---------|---------|-------------|
| `atlas.trackingUri` | `file:./mlruns` | MLflow tracking URI |
| `atlas.defaultExperiment` | `""` | Default experiment to select |
| `atlas.pythonInterpreter` | `""` | Python interpreter path (auto-detect if empty) |
| `atlas.cacheDir` | `.atlas/cache` | Artifact cache directory |
| `atlas.previewMaxDim` | `256` | Max dimension for preview downsampling |
| `atlas.exportDir` | `atlas/exports` | Default export directory |

## Artifact Conventions

Atlas expects artifacts in specific formats:

### Attention Grid
- Path: `attention_raw/layer_{L}_step_{S}.npz`
- Contents: `attn` array with shape `[heads, T, T]`

### Attention Summary
- Path: `attention_summary/layer_{L}_step_{S}.npz`
- Contents:
  - `attn_avg`: Average attention `[T, T]`
  - `entropy`: Entropy per position `[T]`

### Matrix Pair
- Norms: `proj/layer_{L}_step_{S}_norms.npy` shape `[N]`
- Similarity: `proj/layer_{L}_step_{S}_similarity.npy` shape `[N, N]`
- Labels: `proj/tokens.json` with `{"tokens": [...]}`

## Development

```bash
# Watch mode for TypeScript
npm run watch

# Run linter
npm run lint

# Run tests
npm test
```

## Architecture

```
atlas/
├── src/                    # TypeScript extension code
│   ├── extension.ts        # Entry point
│   ├── types.ts           # Type definitions
│   ├── providers/         # Webview providers
│   │   ├── runBrowserProvider.ts
│   │   ├── runDetailProvider.ts
│   │   └── figureViewerProvider.ts
│   └── utils/             # Utilities
│       ├── pythonWorker.ts
│       └── mlflowClient.ts
├── python/                 # Python worker
│   └── atlas_worker/
│       ├── main.py        # Worker entry point
│       ├── mlflow_client.py
│       └── plot_recipes.py
├── scripts/               # Utility scripts
│   └── generate_test_run.py
└── resources/             # Extension resources
    └── atlas-icon.svg
```

## License

MIT
