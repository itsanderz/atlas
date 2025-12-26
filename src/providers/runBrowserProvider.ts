/**
 * Run Browser Webview Provider
 * Provides the sidebar UI for browsing MLflow experiments and runs
 */

import * as vscode from 'vscode';
import { MLflowClient } from '../utils/mlflowClient';
import { Experiment, Run, BrowserState } from '../types';

export class RunBrowserProvider implements vscode.WebviewViewProvider {
  public static readonly viewType = 'atlas.runBrowser';

  private _view?: vscode.WebviewView;
  private _extensionUri: vscode.Uri;
  private _mlflowClient: MLflowClient;
  private _state: BrowserState = {
    trackingUri: '',
    selectedExperiment: null,
    selectedRun: null,
    experiments: [],
    runs: [],
    searchFilter: '',
    isLoading: false,
    error: null,
  };

  private _onRunSelected: vscode.EventEmitter<Run> = new vscode.EventEmitter<Run>();
  public readonly onRunSelected: vscode.Event<Run> = this._onRunSelected.event;

  constructor(extensionUri: vscode.Uri, mlflowClient: MLflowClient) {
    this._extensionUri = extensionUri;
    this._mlflowClient = mlflowClient;
  }

  public resolveWebviewView(
    webviewView: vscode.WebviewView,
    _context: vscode.WebviewViewResolveContext,
    _token: vscode.CancellationToken
  ): void {
    this._view = webviewView;

    webviewView.webview.options = {
      enableScripts: true,
      localResourceRoots: [this._extensionUri],
    };

    webviewView.webview.html = this._getHtmlForWebview(webviewView.webview);

    webviewView.webview.onDidReceiveMessage(async (message) => {
      switch (message.command) {
        case 'connect':
          await this._handleConnect(message.trackingUri);
          break;
        case 'useWorkspace':
          await this._handleConnect('file:./mlruns');
          break;
        case 'selectExperiment':
          await this._handleSelectExperiment(message.experimentId);
          break;
        case 'selectRun':
          await this._handleSelectRun(message.runId);
          break;
        case 'search':
          this._handleSearch(message.filter);
          break;
        case 'refresh':
          await this._handleRefresh();
          break;
        case 'getState':
          this._updateWebview();
          break;
      }
    });
  }

  private async _handleConnect(trackingUri: string): Promise<void> {
    this._state.isLoading = true;
    this._state.error = null;
    this._updateWebview();

    try {
      await this._mlflowClient.connect(trackingUri);
      this._state.trackingUri = this._mlflowClient.currentTrackingUri;

      const experiments = await this._mlflowClient.listExperiments();
      this._state.experiments = experiments;

      // Auto-select default experiment if configured
      const config = vscode.workspace.getConfiguration('atlas');
      const defaultExperiment = config.get<string>('defaultExperiment');
      if (defaultExperiment) {
        const exp = experiments.find(e => e.name === defaultExperiment);
        if (exp) {
          await this._handleSelectExperiment(exp.experimentId);
          return;
        }
      }

      // Auto-select first experiment if only one
      if (experiments.length === 1) {
        await this._handleSelectExperiment(experiments[0].experimentId);
        return;
      }

      this._state.isLoading = false;
      this._updateWebview();
    } catch (err) {
      this._state.isLoading = false;
      this._state.error = err instanceof Error ? err.message : 'Connection failed';
      this._updateWebview();
    }
  }

  private async _handleSelectExperiment(experimentId: string): Promise<void> {
    this._state.isLoading = true;
    this._state.selectedExperiment = experimentId;
    this._state.selectedRun = null;
    this._state.runs = [];
    this._updateWebview();

    try {
      const result = await this._mlflowClient.listRuns(experimentId);
      this._state.runs = result.runs;
      this._state.isLoading = false;
      this._updateWebview();
    } catch (err) {
      this._state.isLoading = false;
      this._state.error = err instanceof Error ? err.message : 'Failed to load runs';
      this._updateWebview();
    }
  }

  private async _handleSelectRun(runId: string): Promise<void> {
    this._state.selectedRun = runId;
    this._updateWebview();

    const run = this._state.runs.find(r => r.info.runId === runId);
    if (run) {
      this._onRunSelected.fire(run);
    }
  }

  private _handleSearch(filter: string): void {
    this._state.searchFilter = filter;
    this._updateWebview();
  }

  private async _handleRefresh(): Promise<void> {
    if (this._state.trackingUri) {
      await this._handleConnect(this._state.trackingUri);
    }
  }

  private _updateWebview(): void {
    if (this._view) {
      this._view.webview.postMessage({
        command: 'updateState',
        state: this._getFilteredState(),
      });
    }
  }

  private _getFilteredState(): BrowserState {
    const state = { ...this._state };
    if (state.searchFilter) {
      const filter = state.searchFilter.toLowerCase();
      state.runs = state.runs.filter(run =>
        run.info.runId.toLowerCase().includes(filter) ||
        run.info.runName.toLowerCase().includes(filter)
      );
    }
    return state;
  }

  public async connect(trackingUri: string): Promise<void> {
    await this._handleConnect(trackingUri);
  }

  public async refresh(): Promise<void> {
    await this._handleRefresh();
  }

  private _getHtmlForWebview(webview: vscode.Webview): string {
    const nonce = this._getNonce();

    return `<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src ${webview.cspSource} 'unsafe-inline'; script-src 'nonce-${nonce}';">
    <title>Atlas Run Browser</title>
    <style>
        body {
            padding: 0;
            margin: 0;
            font-family: var(--vscode-font-family);
            font-size: var(--vscode-font-size);
            color: var(--vscode-foreground);
            background-color: var(--vscode-sideBar-background);
        }
        .container {
            padding: 10px;
        }
        .section {
            margin-bottom: 15px;
        }
        .section-title {
            font-weight: 600;
            margin-bottom: 8px;
            color: var(--vscode-sideBarSectionHeader-foreground);
            text-transform: uppercase;
            font-size: 11px;
            letter-spacing: 0.5px;
        }
        input, select {
            width: 100%;
            box-sizing: border-box;
            padding: 6px 8px;
            background-color: var(--vscode-input-background);
            color: var(--vscode-input-foreground);
            border: 1px solid var(--vscode-input-border);
            border-radius: 2px;
            font-size: 13px;
        }
        input:focus, select:focus {
            outline: none;
            border-color: var(--vscode-focusBorder);
        }
        button {
            width: 100%;
            padding: 6px 12px;
            background-color: var(--vscode-button-background);
            color: var(--vscode-button-foreground);
            border: none;
            border-radius: 2px;
            cursor: pointer;
            font-size: 13px;
            margin-top: 5px;
        }
        button:hover {
            background-color: var(--vscode-button-hoverBackground);
        }
        button.secondary {
            background-color: var(--vscode-button-secondaryBackground);
            color: var(--vscode-button-secondaryForeground);
        }
        button.secondary:hover {
            background-color: var(--vscode-button-secondaryHoverBackground);
        }
        .run-list {
            max-height: 400px;
            overflow-y: auto;
            border: 1px solid var(--vscode-widget-border);
            border-radius: 2px;
        }
        .run-item {
            padding: 8px 10px;
            cursor: pointer;
            border-bottom: 1px solid var(--vscode-widget-border);
        }
        .run-item:last-child {
            border-bottom: none;
        }
        .run-item:hover {
            background-color: var(--vscode-list-hoverBackground);
        }
        .run-item.selected {
            background-color: var(--vscode-list-activeSelectionBackground);
            color: var(--vscode-list-activeSelectionForeground);
        }
        .run-name {
            font-weight: 500;
            margin-bottom: 3px;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .run-meta {
            font-size: 11px;
            color: var(--vscode-descriptionForeground);
        }
        .run-status {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            margin-right: 6px;
        }
        .run-status.FINISHED { background-color: #4ec9b0; }
        .run-status.RUNNING { background-color: #569cd6; }
        .run-status.FAILED { background-color: #f14c4c; }
        .run-status.KILLED { background-color: #cca700; }
        .loading {
            text-align: center;
            padding: 20px;
            color: var(--vscode-descriptionForeground);
        }
        .error {
            padding: 10px;
            background-color: var(--vscode-inputValidation-errorBackground);
            border: 1px solid var(--vscode-inputValidation-errorBorder);
            border-radius: 2px;
            color: var(--vscode-errorForeground);
            font-size: 12px;
        }
        .connected {
            display: flex;
            align-items: center;
            padding: 8px;
            background-color: var(--vscode-editor-background);
            border-radius: 2px;
            margin-bottom: 10px;
        }
        .connected-dot {
            width: 8px;
            height: 8px;
            background-color: #4ec9b0;
            border-radius: 50%;
            margin-right: 8px;
        }
        .connected-uri {
            font-size: 11px;
            color: var(--vscode-descriptionForeground);
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .empty-state {
            text-align: center;
            padding: 20px;
            color: var(--vscode-descriptionForeground);
        }
    </style>
</head>
<body>
    <div class="container">
        <div id="connection-section" class="section">
            <div class="section-title">Connection</div>
            <div id="connected-status" style="display: none;" class="connected">
                <div class="connected-dot"></div>
                <div class="connected-uri" id="connected-uri"></div>
            </div>
            <input type="text" id="tracking-uri" placeholder="MLflow Tracking URI" value="file:./mlruns">
            <button id="connect-btn">Connect</button>
            <button id="workspace-btn" class="secondary">Use Workspace ./mlruns</button>
        </div>

        <div id="experiment-section" class="section" style="display: none;">
            <div class="section-title">Experiment</div>
            <select id="experiment-select">
                <option value="">Select experiment...</option>
            </select>
        </div>

        <div id="runs-section" class="section" style="display: none;">
            <div class="section-title">
                Runs
                <button id="refresh-btn" class="secondary" style="width: auto; float: right; padding: 2px 8px; font-size: 11px;">Refresh</button>
            </div>
            <input type="text" id="search-input" placeholder="Search runs..." style="margin-bottom: 8px;">
            <div id="run-list" class="run-list"></div>
        </div>

        <div id="loading" class="loading" style="display: none;">Loading...</div>
        <div id="error" class="error" style="display: none;"></div>
    </div>

    <script nonce="${nonce}">
        const vscode = acquireVsCodeApi();

        let state = {
            trackingUri: '',
            selectedExperiment: null,
            selectedRun: null,
            experiments: [],
            runs: [],
            searchFilter: '',
            isLoading: false,
            error: null
        };

        // DOM elements
        const connectionSection = document.getElementById('connection-section');
        const connectedStatus = document.getElementById('connected-status');
        const connectedUri = document.getElementById('connected-uri');
        const trackingUriInput = document.getElementById('tracking-uri');
        const connectBtn = document.getElementById('connect-btn');
        const workspaceBtn = document.getElementById('workspace-btn');
        const experimentSection = document.getElementById('experiment-section');
        const experimentSelect = document.getElementById('experiment-select');
        const runsSection = document.getElementById('runs-section');
        const refreshBtn = document.getElementById('refresh-btn');
        const searchInput = document.getElementById('search-input');
        const runList = document.getElementById('run-list');
        const loadingEl = document.getElementById('loading');
        const errorEl = document.getElementById('error');

        // Event listeners
        connectBtn.addEventListener('click', () => {
            vscode.postMessage({ command: 'connect', trackingUri: trackingUriInput.value });
        });

        workspaceBtn.addEventListener('click', () => {
            vscode.postMessage({ command: 'useWorkspace' });
        });

        experimentSelect.addEventListener('change', () => {
            if (experimentSelect.value) {
                vscode.postMessage({ command: 'selectExperiment', experimentId: experimentSelect.value });
            }
        });

        refreshBtn.addEventListener('click', () => {
            vscode.postMessage({ command: 'refresh' });
        });

        searchInput.addEventListener('input', () => {
            vscode.postMessage({ command: 'search', filter: searchInput.value });
        });

        trackingUriInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') {
                vscode.postMessage({ command: 'connect', trackingUri: trackingUriInput.value });
            }
        });

        // Message handler
        window.addEventListener('message', event => {
            const message = event.data;
            if (message.command === 'updateState') {
                state = message.state;
                render();
            }
        });

        function render() {
            // Loading state
            loadingEl.style.display = state.isLoading ? 'block' : 'none';

            // Error state
            if (state.error) {
                errorEl.textContent = state.error;
                errorEl.style.display = 'block';
            } else {
                errorEl.style.display = 'none';
            }

            // Connected status
            if (state.trackingUri) {
                connectedStatus.style.display = 'flex';
                connectedUri.textContent = state.trackingUri;
            } else {
                connectedStatus.style.display = 'none';
            }

            // Experiments
            if (state.experiments.length > 0) {
                experimentSection.style.display = 'block';
                experimentSelect.innerHTML = '<option value="">Select experiment...</option>';
                state.experiments.forEach(exp => {
                    const option = document.createElement('option');
                    option.value = exp.experimentId;
                    option.textContent = exp.name;
                    if (exp.experimentId === state.selectedExperiment) {
                        option.selected = true;
                    }
                    experimentSelect.appendChild(option);
                });
            } else {
                experimentSection.style.display = 'none';
            }

            // Runs
            if (state.selectedExperiment) {
                runsSection.style.display = 'block';
                renderRunList();
            } else {
                runsSection.style.display = 'none';
            }
        }

        function renderRunList() {
            runList.innerHTML = '';

            if (state.runs.length === 0) {
                runList.innerHTML = '<div class="empty-state">No runs found</div>';
                return;
            }

            state.runs.forEach(run => {
                const item = document.createElement('div');
                item.className = 'run-item' + (run.info.runId === state.selectedRun ? ' selected' : '');

                const startTime = new Date(run.info.startTime).toLocaleString();

                item.innerHTML = \`
                    <div class="run-name">
                        <span class="run-status \${run.info.status}"></span>
                        \${run.info.runName || run.info.runId.substring(0, 8)}
                    </div>
                    <div class="run-meta">\${startTime}</div>
                \`;

                item.addEventListener('click', () => {
                    vscode.postMessage({ command: 'selectRun', runId: run.info.runId });
                });

                runList.appendChild(item);
            });
        }

        // Initial state request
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
}
