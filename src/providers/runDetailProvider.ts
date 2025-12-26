/**
 * Run Detail Panel Provider
 * Provides the webview panel for run details with Scalars, Artifacts, and Diagnostics tabs
 */

import * as vscode from 'vscode';
import { MLflowClient } from '../utils/mlflowClient';
import { Run, MetricHistory, Artifact, PlotConfig, FigureData } from '../types';

export class RunDetailProvider {
  private _panel: vscode.WebviewPanel | undefined;
  private _extensionUri: vscode.Uri;
  private _mlflowClient: MLflowClient;
  private _currentRun: Run | null = null;
  private _metrics: MetricHistory[] = [];
  private _artifacts: Artifact[] = [];
  private _activeTab: 'scalars' | 'artifacts' | 'diagnostics' = 'scalars';

  private _onFigureGenerated: vscode.EventEmitter<FigureData> = new vscode.EventEmitter<FigureData>();
  public readonly onFigureGenerated: vscode.Event<FigureData> = this._onFigureGenerated.event;

  constructor(extensionUri: vscode.Uri, mlflowClient: MLflowClient) {
    this._extensionUri = extensionUri;
    this._mlflowClient = mlflowClient;
  }

  public async showRun(run: Run): Promise<void> {
    this._currentRun = run;

    if (this._panel) {
      this._panel.reveal(vscode.ViewColumn.One);
    } else {
      this._panel = vscode.window.createWebviewPanel(
        'atlas.runDetail',
        `Run: ${run.info.runName || run.info.runId.substring(0, 8)}`,
        vscode.ViewColumn.One,
        {
          enableScripts: true,
          retainContextWhenHidden: true,
          localResourceRoots: [this._extensionUri],
        }
      );

      this._panel.onDidDispose(() => {
        this._panel = undefined;
      });

      this._panel.webview.onDidReceiveMessage(async (message) => {
        await this._handleMessage(message);
      });
    }

    this._panel.title = `Run: ${run.info.runName || run.info.runId.substring(0, 8)}`;
    this._panel.webview.html = this._getHtmlForWebview(this._panel.webview);

    await this._loadRunData();
  }

  private async _loadRunData(): Promise<void> {
    if (!this._currentRun) {return;}

    try {
      // Load metric keys
      const metricKeys = Object.keys(this._currentRun.data.metrics);

      // Load artifacts
      this._artifacts = await this._mlflowClient.listArtifacts(this._currentRun.info.runId);

      this._updateWebview();
    } catch (err) {
      vscode.window.showErrorMessage(`Failed to load run data: ${err instanceof Error ? err.message : 'Unknown error'}`);
    }
  }

  private async _handleMessage(message: { command: string; [key: string]: unknown }): Promise<void> {
    switch (message.command) {
      case 'switchTab':
        this._activeTab = message.tab as 'scalars' | 'artifacts' | 'diagnostics';
        this._updateWebview();
        break;

      case 'generateScalarDashboard':
        await this._generateScalarDashboard(message);
        break;

      case 'generateAttentionGrid':
        await this._generateAttentionGrid(message);
        break;

      case 'generateAttentionSummary':
        await this._generateAttentionSummary(message);
        break;

      case 'generateMatrixPair':
        await this._generateMatrixPair(message);
        break;

      case 'browseArtifacts':
        await this._browseArtifacts(message.path as string);
        break;

      case 'previewArtifact':
        await this._previewArtifact(message.path as string);
        break;

      case 'getState':
        this._updateWebview();
        break;
    }
  }

  private async _generateScalarDashboard(message: { [key: string]: unknown }): Promise<void> {
    if (!this._currentRun) {return;}

    const config: PlotConfig = {
      type: 'scalar_dashboard',
      runId: this._currentRun.info.runId,
      metrics: message.metrics as string[],
      layout: message.layout as { rows: number; cols: number },
      smoothing: message.smoothing as { enabled: boolean; alpha: number },
      logScale: message.logScale as boolean,
    };

    await this._generatePlot(config);
  }

  private async _generateAttentionGrid(message: { [key: string]: unknown }): Promise<void> {
    if (!this._currentRun) {return;}

    const config: PlotConfig = {
      type: 'attention_grid',
      runId: this._currentRun.info.runId,
      layer: message.layer as number,
      step: message.step as number | 'latest',
      artifactPath: message.artifactPath as string | undefined,
      normalization: message.normalization as 'shared' | 'per_head',
      colormap: message.colormap as string,
      downsample: message.downsample as boolean,
    };

    await this._generatePlot(config);
  }

  private async _generateAttentionSummary(message: { [key: string]: unknown }): Promise<void> {
    if (!this._currentRun) {return;}

    const config: PlotConfig = {
      type: 'attention_summary',
      runId: this._currentRun.info.runId,
      layer: message.layer as number,
      step: message.step as number | 'latest',
      artifactPath: message.artifactPath as string | undefined,
      colormap: message.colormap as string,
      entropySmoothing: message.entropySmoothing as boolean,
    };

    await this._generatePlot(config);
  }

  private async _generateMatrixPair(message: { [key: string]: unknown }): Promise<void> {
    if (!this._currentRun) {return;}

    const config: PlotConfig = {
      type: 'matrix_pair',
      runId: this._currentRun.info.runId,
      layer: message.layer as number,
      step: message.step as number | 'latest',
      normsPath: message.normsPath as string | undefined,
      similarityPath: message.similarityPath as string | undefined,
      labelsPath: message.labelsPath as string | undefined,
      labelDensity: message.labelDensity as number,
      similarityScaling: message.similarityScaling as 'auto' | 'fixed',
    };

    await this._generatePlot(config);
  }

  private async _generatePlot(config: PlotConfig): Promise<void> {
    try {
      this._sendMessage({ command: 'setLoading', loading: true });

      const figureData = await this._mlflowClient.generatePlot(config);
      this._onFigureGenerated.fire(figureData);

      this._sendMessage({ command: 'setLoading', loading: false });
    } catch (err) {
      this._sendMessage({ command: 'setLoading', loading: false });
      vscode.window.showErrorMessage(`Failed to generate plot: ${err instanceof Error ? err.message : 'Unknown error'}`);
    }
  }

  private async _browseArtifacts(path: string): Promise<void> {
    if (!this._currentRun) {return;}

    try {
      this._artifacts = await this._mlflowClient.listArtifacts(this._currentRun.info.runId, path);
      this._updateWebview();
    } catch (err) {
      vscode.window.showErrorMessage(`Failed to browse artifacts: ${err instanceof Error ? err.message : 'Unknown error'}`);
    }
  }

  private async _previewArtifact(path: string): Promise<void> {
    if (!this._currentRun) {return;}

    try {
      const localPath = await this._mlflowClient.downloadArtifact(this._currentRun.info.runId, path);

      // Open in VS Code
      const uri = vscode.Uri.file(localPath);
      if (path.endsWith('.json')) {
        const doc = await vscode.workspace.openTextDocument(uri);
        await vscode.window.showTextDocument(doc, { preview: true });
      } else if (path.endsWith('.png') || path.endsWith('.jpg') || path.endsWith('.jpeg') || path.endsWith('.gif')) {
        await vscode.commands.executeCommand('vscode.open', uri);
      } else {
        const doc = await vscode.workspace.openTextDocument(uri);
        await vscode.window.showTextDocument(doc, { preview: true });
      }
    } catch (err) {
      vscode.window.showErrorMessage(`Failed to preview artifact: ${err instanceof Error ? err.message : 'Unknown error'}`);
    }
  }

  private _sendMessage(message: { command: string; [key: string]: unknown }): void {
    if (this._panel) {
      this._panel.webview.postMessage(message);
    }
  }

  private _updateWebview(): void {
    if (this._panel && this._currentRun) {
      this._panel.webview.postMessage({
        command: 'updateState',
        state: {
          run: this._currentRun,
          activeTab: this._activeTab,
          metrics: Object.keys(this._currentRun.data.metrics),
          params: this._currentRun.data.params,
          artifacts: this._artifacts,
        },
      });
    }
  }

  private _getHtmlForWebview(webview: vscode.Webview): string {
    const nonce = this._getNonce();

    return `<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src ${webview.cspSource} 'unsafe-inline'; script-src 'nonce-${nonce}';">
    <title>Run Detail</title>
    <style>
        * { box-sizing: border-box; }
        body {
            padding: 0;
            margin: 0;
            font-family: var(--vscode-font-family);
            font-size: var(--vscode-font-size);
            color: var(--vscode-foreground);
            background-color: var(--vscode-editor-background);
        }
        .header {
            padding: 15px 20px;
            border-bottom: 1px solid var(--vscode-widget-border);
            background-color: var(--vscode-sideBar-background);
        }
        .run-title {
            font-size: 18px;
            font-weight: 600;
            margin-bottom: 5px;
        }
        .run-id {
            font-size: 12px;
            color: var(--vscode-descriptionForeground);
            font-family: monospace;
        }
        .tabs {
            display: flex;
            border-bottom: 1px solid var(--vscode-widget-border);
            background-color: var(--vscode-sideBar-background);
        }
        .tab {
            padding: 10px 20px;
            cursor: pointer;
            border-bottom: 2px solid transparent;
            color: var(--vscode-foreground);
            opacity: 0.7;
        }
        .tab:hover {
            opacity: 1;
        }
        .tab.active {
            border-bottom-color: var(--vscode-focusBorder);
            opacity: 1;
        }
        .content {
            padding: 20px;
        }
        .section {
            margin-bottom: 20px;
        }
        .section-title {
            font-weight: 600;
            margin-bottom: 10px;
            color: var(--vscode-sideBarSectionHeader-foreground);
        }
        .form-group {
            margin-bottom: 15px;
        }
        label {
            display: block;
            margin-bottom: 5px;
            font-weight: 500;
        }
        input, select {
            width: 100%;
            padding: 8px 10px;
            background-color: var(--vscode-input-background);
            color: var(--vscode-input-foreground);
            border: 1px solid var(--vscode-input-border);
            border-radius: 3px;
        }
        input[type="checkbox"] {
            width: auto;
            margin-right: 8px;
        }
        .checkbox-label {
            display: flex;
            align-items: center;
        }
        button {
            padding: 8px 16px;
            background-color: var(--vscode-button-background);
            color: var(--vscode-button-foreground);
            border: none;
            border-radius: 3px;
            cursor: pointer;
            font-size: 13px;
        }
        button:hover {
            background-color: var(--vscode-button-hoverBackground);
        }
        button:disabled {
            opacity: 0.5;
            cursor: not-allowed;
        }
        .metric-list {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(150px, 1fr));
            gap: 8px;
            max-height: 200px;
            overflow-y: auto;
            border: 1px solid var(--vscode-widget-border);
            padding: 10px;
            border-radius: 3px;
        }
        .metric-item {
            display: flex;
            align-items: center;
        }
        .metric-item input {
            width: auto;
            margin-right: 8px;
        }
        .artifact-tree {
            border: 1px solid var(--vscode-widget-border);
            border-radius: 3px;
            max-height: 300px;
            overflow-y: auto;
        }
        .artifact-item {
            padding: 8px 10px;
            cursor: pointer;
            display: flex;
            align-items: center;
            border-bottom: 1px solid var(--vscode-widget-border);
        }
        .artifact-item:last-child {
            border-bottom: none;
        }
        .artifact-item:hover {
            background-color: var(--vscode-list-hoverBackground);
        }
        .artifact-icon {
            margin-right: 8px;
            font-size: 14px;
        }
        .artifact-name {
            flex: 1;
        }
        .artifact-size {
            font-size: 11px;
            color: var(--vscode-descriptionForeground);
        }
        .layout-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
        }
        .recipe-card {
            border: 1px solid var(--vscode-widget-border);
            border-radius: 5px;
            padding: 15px;
            margin-bottom: 15px;
            background-color: var(--vscode-sideBar-background);
        }
        .recipe-title {
            font-weight: 600;
            font-size: 14px;
            margin-bottom: 10px;
        }
        .recipe-description {
            font-size: 12px;
            color: var(--vscode-descriptionForeground);
            margin-bottom: 15px;
        }
        .loading-overlay {
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            bottom: 0;
            background: rgba(0,0,0,0.5);
            display: none;
            justify-content: center;
            align-items: center;
            z-index: 100;
        }
        .loading-overlay.visible {
            display: flex;
        }
        .loading-spinner {
            color: white;
            font-size: 16px;
        }
        .param-list {
            font-family: monospace;
            font-size: 12px;
        }
        .param-item {
            display: flex;
            padding: 4px 0;
            border-bottom: 1px solid var(--vscode-widget-border);
        }
        .param-key {
            color: var(--vscode-symbolIcon-propertyForeground);
            margin-right: 10px;
            min-width: 150px;
        }
        .param-value {
            color: var(--vscode-symbolIcon-stringForeground);
        }
    </style>
</head>
<body>
    <div class="header">
        <div class="run-title" id="run-title">Loading...</div>
        <div class="run-id" id="run-id"></div>
    </div>

    <div class="tabs">
        <div class="tab active" data-tab="scalars">Scalars</div>
        <div class="tab" data-tab="artifacts">Artifacts</div>
        <div class="tab" data-tab="diagnostics">Diagnostics</div>
    </div>

    <div class="content" id="content">
        <!-- Content will be rendered by JavaScript -->
    </div>

    <div class="loading-overlay" id="loading-overlay">
        <div class="loading-spinner">Generating plot...</div>
    </div>

    <script nonce="${nonce}">
        const vscode = acquireVsCodeApi();

        let state = {
            run: null,
            activeTab: 'scalars',
            metrics: [],
            params: {},
            artifacts: []
        };

        // Tab switching
        document.querySelectorAll('.tab').forEach(tab => {
            tab.addEventListener('click', () => {
                vscode.postMessage({ command: 'switchTab', tab: tab.dataset.tab });
            });
        });

        window.addEventListener('message', event => {
            const message = event.data;
            switch (message.command) {
                case 'updateState':
                    state = message.state;
                    render();
                    break;
                case 'setLoading':
                    document.getElementById('loading-overlay').classList.toggle('visible', message.loading);
                    break;
            }
        });

        function render() {
            if (!state.run) return;

            document.getElementById('run-title').textContent = state.run.info.runName || 'Unnamed Run';
            document.getElementById('run-id').textContent = state.run.info.runId;

            // Update tabs
            document.querySelectorAll('.tab').forEach(tab => {
                tab.classList.toggle('active', tab.dataset.tab === state.activeTab);
            });

            // Render content based on active tab
            const content = document.getElementById('content');
            switch (state.activeTab) {
                case 'scalars':
                    content.innerHTML = renderScalarsTab();
                    attachScalarsListeners();
                    break;
                case 'artifacts':
                    content.innerHTML = renderArtifactsTab();
                    attachArtifactsListeners();
                    break;
                case 'diagnostics':
                    content.innerHTML = renderDiagnosticsTab();
                    attachDiagnosticsListeners();
                    break;
            }
        }

        function renderScalarsTab() {
            return \`
                <div class="section">
                    <div class="section-title">Select Metrics</div>
                    <div class="metric-list" id="metric-list">
                        \${state.metrics.map(m => \`
                            <div class="metric-item">
                                <input type="checkbox" value="\${m}" id="metric-\${m}">
                                <label for="metric-\${m}">\${m}</label>
                            </div>
                        \`).join('')}
                    </div>
                </div>

                <div class="section">
                    <div class="section-title">Layout</div>
                    <div class="layout-grid">
                        <div class="form-group">
                            <label>Rows</label>
                            <input type="number" id="layout-rows" value="2" min="1" max="6">
                        </div>
                        <div class="form-group">
                            <label>Columns</label>
                            <input type="number" id="layout-cols" value="2" min="1" max="6">
                        </div>
                    </div>
                </div>

                <div class="section">
                    <div class="section-title">Options</div>
                    <div class="form-group">
                        <label class="checkbox-label">
                            <input type="checkbox" id="smoothing-enabled">
                            Enable EMA Smoothing
                        </label>
                    </div>
                    <div class="form-group">
                        <label>Smoothing Alpha</label>
                        <input type="number" id="smoothing-alpha" value="0.9" min="0" max="1" step="0.1">
                    </div>
                    <div class="form-group">
                        <label class="checkbox-label">
                            <input type="checkbox" id="log-scale">
                            Log Scale
                        </label>
                    </div>
                </div>

                <button id="generate-dashboard">Generate Dashboard</button>

                <div class="section" style="margin-top: 20px;">
                    <div class="section-title">Parameters</div>
                    <div class="param-list">
                        \${Object.entries(state.params).map(([k, v]) => \`
                            <div class="param-item">
                                <span class="param-key">\${k}</span>
                                <span class="param-value">\${v}</span>
                            </div>
                        \`).join('')}
                    </div>
                </div>
            \`;
        }

        function renderArtifactsTab() {
            return \`
                <div class="section">
                    <div class="section-title">Artifacts</div>
                    <div class="artifact-tree" id="artifact-tree">
                        \${state.artifacts.length === 0 ? '<div style="padding: 20px; text-align: center; color: var(--vscode-descriptionForeground);">No artifacts found</div>' : ''}
                        \${state.artifacts.map(a => \`
                            <div class="artifact-item" data-path="\${a.path}" data-isdir="\${a.isDir}">
                                <span class="artifact-icon">\${a.isDir ? '📁' : '📄'}</span>
                                <span class="artifact-name">\${a.path}</span>
                                \${a.fileSize ? \`<span class="artifact-size">\${formatSize(a.fileSize)}</span>\` : ''}
                            </div>
                        \`).join('')}
                    </div>
                </div>
            \`;
        }

        function renderDiagnosticsTab() {
            return \`
                <div class="recipe-card">
                    <div class="recipe-title">Attention Grid</div>
                    <div class="recipe-description">Multi-head attention heatmap grid from .npz artifact with attn[heads, T, T]</div>
                    <div class="layout-grid">
                        <div class="form-group">
                            <label>Layer</label>
                            <input type="number" id="attn-grid-layer" value="0" min="0">
                        </div>
                        <div class="form-group">
                            <label>Step</label>
                            <input type="text" id="attn-grid-step" value="latest" placeholder="latest or number">
                        </div>
                    </div>
                    <div class="form-group">
                        <label>Artifact Path (optional)</label>
                        <input type="text" id="attn-grid-path" placeholder="artifacts/attention_raw/layer_{L}_step_{S}.npz">
                    </div>
                    <div class="layout-grid">
                        <div class="form-group">
                            <label>Normalization</label>
                            <select id="attn-grid-norm">
                                <option value="shared">Shared</option>
                                <option value="per_head">Per Head</option>
                            </select>
                        </div>
                        <div class="form-group">
                            <label>Colormap</label>
                            <select id="attn-grid-cmap">
                                <option value="viridis">Viridis</option>
                                <option value="plasma">Plasma</option>
                                <option value="inferno">Inferno</option>
                                <option value="magma">Magma</option>
                                <option value="cividis">Cividis</option>
                            </select>
                        </div>
                    </div>
                    <div class="form-group">
                        <label class="checkbox-label">
                            <input type="checkbox" id="attn-grid-downsample" checked>
                            Preview Downsample
                        </label>
                    </div>
                    <button id="generate-attn-grid">Generate Attention Grid</button>
                </div>

                <div class="recipe-card">
                    <div class="recipe-title">Attention Summary</div>
                    <div class="recipe-description">Averaged attention heatmap + entropy bar plot from .npz with attn_avg[T,T], entropy[T]</div>
                    <div class="layout-grid">
                        <div class="form-group">
                            <label>Layer</label>
                            <input type="number" id="attn-summary-layer" value="0" min="0">
                        </div>
                        <div class="form-group">
                            <label>Step</label>
                            <input type="text" id="attn-summary-step" value="latest" placeholder="latest or number">
                        </div>
                    </div>
                    <div class="form-group">
                        <label>Artifact Path (optional)</label>
                        <input type="text" id="attn-summary-path" placeholder="artifacts/attention_summary/layer_{L}_step_{S}.npz">
                    </div>
                    <div class="layout-grid">
                        <div class="form-group">
                            <label>Colormap</label>
                            <select id="attn-summary-cmap">
                                <option value="viridis">Viridis</option>
                                <option value="plasma">Plasma</option>
                                <option value="inferno">Inferno</option>
                                <option value="magma">Magma</option>
                            </select>
                        </div>
                        <div class="form-group">
                            <label class="checkbox-label">
                                <input type="checkbox" id="attn-summary-entropy-smooth">
                                Entropy Smoothing
                            </label>
                        </div>
                    </div>
                    <button id="generate-attn-summary">Generate Attention Summary</button>
                </div>

                <div class="recipe-card">
                    <div class="recipe-title">Matrix Pair</div>
                    <div class="recipe-description">Norms bar chart + similarity heatmap from .npy artifacts</div>
                    <div class="layout-grid">
                        <div class="form-group">
                            <label>Layer</label>
                            <input type="number" id="matrix-pair-layer" value="0" min="0">
                        </div>
                        <div class="form-group">
                            <label>Step</label>
                            <input type="text" id="matrix-pair-step" value="latest" placeholder="latest or number">
                        </div>
                    </div>
                    <div class="form-group">
                        <label>Norms Path (optional)</label>
                        <input type="text" id="matrix-pair-norms" placeholder="artifacts/proj/layer_{L}_step_{S}_norms.npy">
                    </div>
                    <div class="form-group">
                        <label>Similarity Path (optional)</label>
                        <input type="text" id="matrix-pair-sim" placeholder="artifacts/proj/layer_{L}_step_{S}_similarity.npy">
                    </div>
                    <div class="form-group">
                        <label>Labels Path (optional)</label>
                        <input type="text" id="matrix-pair-labels" placeholder="artifacts/proj/tokens.json">
                    </div>
                    <div class="layout-grid">
                        <div class="form-group">
                            <label>Label Density (every k)</label>
                            <input type="number" id="matrix-pair-density" value="1" min="1">
                        </div>
                        <div class="form-group">
                            <label>Similarity Scaling</label>
                            <select id="matrix-pair-scaling">
                                <option value="auto">Auto</option>
                                <option value="fixed">Fixed</option>
                            </select>
                        </div>
                    </div>
                    <button id="generate-matrix-pair">Generate Matrix Pair</button>
                </div>
            \`;
        }

        function attachScalarsListeners() {
            document.getElementById('generate-dashboard')?.addEventListener('click', () => {
                const selectedMetrics = Array.from(document.querySelectorAll('#metric-list input:checked')).map(cb => cb.value);
                if (selectedMetrics.length === 0) {
                    return;
                }

                vscode.postMessage({
                    command: 'generateScalarDashboard',
                    metrics: selectedMetrics,
                    layout: {
                        rows: parseInt(document.getElementById('layout-rows').value),
                        cols: parseInt(document.getElementById('layout-cols').value)
                    },
                    smoothing: {
                        enabled: document.getElementById('smoothing-enabled').checked,
                        alpha: parseFloat(document.getElementById('smoothing-alpha').value)
                    },
                    logScale: document.getElementById('log-scale').checked
                });
            });
        }

        function attachArtifactsListeners() {
            document.querySelectorAll('.artifact-item').forEach(item => {
                item.addEventListener('click', () => {
                    const path = item.dataset.path;
                    const isDir = item.dataset.isdir === 'true';

                    if (isDir) {
                        vscode.postMessage({ command: 'browseArtifacts', path });
                    } else {
                        vscode.postMessage({ command: 'previewArtifact', path });
                    }
                });
            });
        }

        function attachDiagnosticsListeners() {
            document.getElementById('generate-attn-grid')?.addEventListener('click', () => {
                const stepVal = document.getElementById('attn-grid-step').value;
                vscode.postMessage({
                    command: 'generateAttentionGrid',
                    layer: parseInt(document.getElementById('attn-grid-layer').value),
                    step: stepVal === 'latest' ? 'latest' : parseInt(stepVal),
                    artifactPath: document.getElementById('attn-grid-path').value || undefined,
                    normalization: document.getElementById('attn-grid-norm').value,
                    colormap: document.getElementById('attn-grid-cmap').value,
                    downsample: document.getElementById('attn-grid-downsample').checked
                });
            });

            document.getElementById('generate-attn-summary')?.addEventListener('click', () => {
                const stepVal = document.getElementById('attn-summary-step').value;
                vscode.postMessage({
                    command: 'generateAttentionSummary',
                    layer: parseInt(document.getElementById('attn-summary-layer').value),
                    step: stepVal === 'latest' ? 'latest' : parseInt(stepVal),
                    artifactPath: document.getElementById('attn-summary-path').value || undefined,
                    colormap: document.getElementById('attn-summary-cmap').value,
                    entropySmoothing: document.getElementById('attn-summary-entropy-smooth').checked
                });
            });

            document.getElementById('generate-matrix-pair')?.addEventListener('click', () => {
                const stepVal = document.getElementById('matrix-pair-step').value;
                vscode.postMessage({
                    command: 'generateMatrixPair',
                    layer: parseInt(document.getElementById('matrix-pair-layer').value),
                    step: stepVal === 'latest' ? 'latest' : parseInt(stepVal),
                    normsPath: document.getElementById('matrix-pair-norms').value || undefined,
                    similarityPath: document.getElementById('matrix-pair-sim').value || undefined,
                    labelsPath: document.getElementById('matrix-pair-labels').value || undefined,
                    labelDensity: parseInt(document.getElementById('matrix-pair-density').value),
                    similarityScaling: document.getElementById('matrix-pair-scaling').value
                });
            });
        }

        function formatSize(bytes) {
            const units = ['B', 'KB', 'MB', 'GB'];
            let i = 0;
            while (bytes >= 1024 && i < units.length - 1) {
                bytes /= 1024;
                i++;
            }
            return bytes.toFixed(1) + ' ' + units[i];
        }

        // Request initial state
        vscode.postMessage({ command: 'getState' });
    </script>
</body>
</html>`;
  }

  private _getNonce(): string {
    let text = '';
    const possible = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';
    for (let i = 0; i < 32; i++) {
      text += possible.charAt(Math.floor(Math.random() * possible.length));
    }
    return text;
  }

  dispose(): void {
    if (this._panel) {
      this._panel.dispose();
    }
  }
}
