/**
 * Figure Viewer Provider
 * Provides the webview panel for displaying generated figures with zoom/pan and export
 */

import * as vscode from 'vscode';
import * as path from 'path';
import * as fs from 'fs';
import { FigureData, PlotConfig } from '../types';

export class FigureViewerProvider {
  private _panel: vscode.WebviewPanel | undefined;
  private _extensionUri: vscode.Uri;
  private _currentFigure: FigureData | null = null;

  constructor(extensionUri: vscode.Uri) {
    this._extensionUri = extensionUri;
  }

  public showFigure(figureData: FigureData): void {
    this._currentFigure = figureData;

    if (this._panel) {
      this._panel.reveal(vscode.ViewColumn.Two);
    } else {
      this._panel = vscode.window.createWebviewPanel(
        'atlas.figureViewer',
        'Atlas Figure',
        vscode.ViewColumn.Two,
        {
          enableScripts: true,
          retainContextWhenHidden: true,
          localResourceRoots: [
            this._extensionUri,
            vscode.Uri.file(path.dirname(figureData.imagePath || '')),
            vscode.Uri.file(this._getCacheDir()),
          ],
        }
      );

      this._panel.onDidDispose(() => {
        this._panel = undefined;
      });

      this._panel.webview.onDidReceiveMessage(async (message) => {
        await this._handleMessage(message);
      });
    }

    this._updateWebview();
  }

  private _getCacheDir(): string {
    const workspaceFolder = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath || '';
    return path.join(workspaceFolder, '.atlas', 'cache');
  }

  private async _handleMessage(message: { command: string; [key: string]: unknown }): Promise<void> {
    switch (message.command) {
      case 'export':
        await this._exportFigure(message.format as string);
        break;
      case 'copyPython':
        await this._copyPython();
        break;
      case 'copyImage':
        await this._copyImage();
        break;
    }
  }

  private async _exportFigure(format: string): Promise<void> {
    if (!this._currentFigure) {
      return;
    }

    const workspaceFolder = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath || '';
    const config = vscode.workspace.getConfiguration('atlas');
    const exportDir = path.join(workspaceFolder, config.get<string>('exportDir') || 'atlas/exports');

    // Ensure export directory exists
    if (!fs.existsSync(exportDir)) {
      fs.mkdirSync(exportDir, { recursive: true });
    }

    const timestamp = new Date().toISOString().replace(/[:.]/g, '-');
    const configType = this._currentFigure.config.type;
    const fileName = `${configType}_${timestamp}.${format}`;
    const filePath = path.join(exportDir, fileName);

    // If the source format matches, just copy
    if (this._currentFigure.imagePath && this._currentFigure.imagePath.endsWith(`.${format}`)) {
      fs.copyFileSync(this._currentFigure.imagePath, filePath);
    } else if (this._currentFigure.imageBase64) {
      // Write from base64
      const buffer = Buffer.from(this._currentFigure.imageBase64, 'base64');
      fs.writeFileSync(filePath, buffer);
    } else if (this._currentFigure.imagePath) {
      // Copy the file
      fs.copyFileSync(this._currentFigure.imagePath, filePath);
    }

    vscode.window.showInformationMessage(`Figure exported to ${fileName}`);

    // Open the exported file
    const uri = vscode.Uri.file(filePath);
    await vscode.commands.executeCommand('vscode.open', uri);
  }

  private async _copyPython(): Promise<void> {
    if (!this._currentFigure?.pythonSnippet) {
      vscode.window.showWarningMessage('No Python snippet available');
      return;
    }

    await vscode.env.clipboard.writeText(this._currentFigure.pythonSnippet);
    vscode.window.showInformationMessage('Python snippet copied to clipboard');
  }

  private async _copyImage(): Promise<void> {
    if (!this._currentFigure?.imagePath) {
      vscode.window.showWarningMessage('No image available');
      return;
    }

    // For now, copy the file path since VS Code doesn't have native image clipboard support
    await vscode.env.clipboard.writeText(this._currentFigure.imagePath);
    vscode.window.showInformationMessage('Image path copied to clipboard');
  }

  private _updateWebview(): void {
    if (!this._panel || !this._currentFigure) {
      return;
    }

    let imageUri: string;
    if (this._currentFigure.imageBase64) {
      imageUri = `data:image/png;base64,${this._currentFigure.imageBase64}`;
    } else if (this._currentFigure.imagePath) {
      imageUri = this._panel.webview.asWebviewUri(
        vscode.Uri.file(this._currentFigure.imagePath)
      ).toString();
    } else {
      imageUri = '';
    }

    this._panel.webview.html = this._getHtmlForWebview(this._panel.webview, imageUri);
  }

  private _getHtmlForWebview(webview: vscode.Webview, imageUri: string): string {
    const nonce = this._getNonce();
    const configJson = JSON.stringify(this._currentFigure?.config || {}, null, 2);
    const pythonSnippet = this._currentFigure?.pythonSnippet || '';

    return `<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src ${webview.cspSource} data:; style-src ${webview.cspSource} 'unsafe-inline'; script-src 'nonce-${nonce}';">
    <title>Atlas Figure</title>
    <style>
        * { box-sizing: border-box; }
        body {
            margin: 0;
            padding: 0;
            font-family: var(--vscode-font-family);
            background-color: var(--vscode-editor-background);
            color: var(--vscode-foreground);
            display: flex;
            flex-direction: column;
            height: 100vh;
        }
        .toolbar {
            display: flex;
            align-items: center;
            padding: 10px 15px;
            background-color: var(--vscode-sideBar-background);
            border-bottom: 1px solid var(--vscode-widget-border);
            gap: 10px;
            flex-shrink: 0;
        }
        .toolbar-group {
            display: flex;
            gap: 5px;
        }
        .toolbar-divider {
            width: 1px;
            height: 20px;
            background-color: var(--vscode-widget-border);
            margin: 0 10px;
        }
        button {
            padding: 6px 12px;
            background-color: var(--vscode-button-secondaryBackground);
            color: var(--vscode-button-secondaryForeground);
            border: none;
            border-radius: 3px;
            cursor: pointer;
            font-size: 12px;
            display: flex;
            align-items: center;
            gap: 5px;
        }
        button:hover {
            background-color: var(--vscode-button-secondaryHoverBackground);
        }
        button.primary {
            background-color: var(--vscode-button-background);
            color: var(--vscode-button-foreground);
        }
        button.primary:hover {
            background-color: var(--vscode-button-hoverBackground);
        }
        .zoom-info {
            font-size: 12px;
            color: var(--vscode-descriptionForeground);
            min-width: 60px;
            text-align: center;
        }
        .figure-container {
            flex: 1;
            overflow: auto;
            display: flex;
            justify-content: center;
            align-items: center;
            padding: 20px;
            background-color: #1e1e1e;
        }
        .figure-image {
            max-width: 100%;
            max-height: 100%;
            object-fit: contain;
            transform-origin: center center;
            transition: transform 0.1s ease-out;
            cursor: grab;
        }
        .figure-image:active {
            cursor: grabbing;
        }
        .tabs {
            display: flex;
            background-color: var(--vscode-sideBar-background);
            border-bottom: 1px solid var(--vscode-widget-border);
            flex-shrink: 0;
        }
        .tab {
            padding: 8px 15px;
            cursor: pointer;
            border-bottom: 2px solid transparent;
            font-size: 12px;
        }
        .tab:hover {
            background-color: var(--vscode-list-hoverBackground);
        }
        .tab.active {
            border-bottom-color: var(--vscode-focusBorder);
        }
        .panel {
            display: none;
            flex: 1;
            overflow: auto;
        }
        .panel.active {
            display: block;
        }
        .code-panel {
            padding: 15px;
            background-color: var(--vscode-editor-background);
        }
        pre {
            background-color: var(--vscode-textCodeBlock-background);
            padding: 15px;
            border-radius: 5px;
            overflow-x: auto;
            font-family: var(--vscode-editor-font-family);
            font-size: 13px;
            line-height: 1.5;
            margin: 0;
        }
        .config-panel {
            padding: 15px;
        }
        .config-title {
            font-weight: 600;
            margin-bottom: 10px;
        }
    </style>
</head>
<body>
    <div class="toolbar">
        <div class="toolbar-group">
            <button id="zoom-out">−</button>
            <span class="zoom-info" id="zoom-level">100%</span>
            <button id="zoom-in">+</button>
            <button id="zoom-fit">Fit</button>
            <button id="zoom-reset">1:1</button>
        </div>
        <div class="toolbar-divider"></div>
        <div class="toolbar-group">
            <button id="export-png">Export PNG</button>
            <button id="export-svg">Export SVG</button>
            <button id="export-pdf">Export PDF</button>
        </div>
        <div class="toolbar-divider"></div>
        <button id="copy-python" class="primary">Copy Python</button>
    </div>

    <div class="tabs">
        <div class="tab active" data-panel="figure">Figure</div>
        <div class="tab" data-panel="python">Python Snippet</div>
        <div class="tab" data-panel="config">Config</div>
    </div>

    <div class="panel active" id="panel-figure">
        <div class="figure-container" id="figure-container">
            <img src="${imageUri}" class="figure-image" id="figure-image" alt="Generated Figure">
        </div>
    </div>

    <div class="panel code-panel" id="panel-python">
        <pre id="python-code">${this._escapeHtml(pythonSnippet)}</pre>
    </div>

    <div class="panel config-panel" id="panel-config">
        <div class="config-title">Plot Configuration</div>
        <pre>${this._escapeHtml(configJson)}</pre>
    </div>

    <script nonce="${nonce}">
        const vscode = acquireVsCodeApi();

        let zoom = 1;
        const zoomStep = 0.1;
        const minZoom = 0.1;
        const maxZoom = 5;

        const img = document.getElementById('figure-image');
        const container = document.getElementById('figure-container');
        const zoomLevel = document.getElementById('zoom-level');

        // Zoom functions
        function setZoom(newZoom) {
            zoom = Math.max(minZoom, Math.min(maxZoom, newZoom));
            img.style.transform = 'scale(' + zoom + ')';
            zoomLevel.textContent = Math.round(zoom * 100) + '%';
        }

        document.getElementById('zoom-in').addEventListener('click', () => setZoom(zoom + zoomStep));
        document.getElementById('zoom-out').addEventListener('click', () => setZoom(zoom - zoomStep));
        document.getElementById('zoom-reset').addEventListener('click', () => setZoom(1));
        document.getElementById('zoom-fit').addEventListener('click', () => {
            const containerRect = container.getBoundingClientRect();
            const imgNaturalWidth = img.naturalWidth;
            const imgNaturalHeight = img.naturalHeight;

            const scaleX = (containerRect.width - 40) / imgNaturalWidth;
            const scaleY = (containerRect.height - 40) / imgNaturalHeight;
            setZoom(Math.min(scaleX, scaleY, 1));
        });

        // Mouse wheel zoom
        container.addEventListener('wheel', (e) => {
            if (e.ctrlKey || e.metaKey) {
                e.preventDefault();
                const delta = e.deltaY > 0 ? -zoomStep : zoomStep;
                setZoom(zoom + delta);
            }
        });

        // Pan with drag
        let isDragging = false;
        let startX, startY, scrollLeft, scrollTop;

        container.addEventListener('mousedown', (e) => {
            isDragging = true;
            startX = e.pageX - container.offsetLeft;
            startY = e.pageY - container.offsetTop;
            scrollLeft = container.scrollLeft;
            scrollTop = container.scrollTop;
        });

        container.addEventListener('mouseleave', () => isDragging = false);
        container.addEventListener('mouseup', () => isDragging = false);
        container.addEventListener('mousemove', (e) => {
            if (!isDragging) return;
            e.preventDefault();
            const x = e.pageX - container.offsetLeft;
            const y = e.pageY - container.offsetTop;
            container.scrollLeft = scrollLeft - (x - startX);
            container.scrollTop = scrollTop - (y - startY);
        });

        // Export buttons
        document.getElementById('export-png').addEventListener('click', () => {
            vscode.postMessage({ command: 'export', format: 'png' });
        });
        document.getElementById('export-svg').addEventListener('click', () => {
            vscode.postMessage({ command: 'export', format: 'svg' });
        });
        document.getElementById('export-pdf').addEventListener('click', () => {
            vscode.postMessage({ command: 'export', format: 'pdf' });
        });

        // Copy Python
        document.getElementById('copy-python').addEventListener('click', () => {
            vscode.postMessage({ command: 'copyPython' });
        });

        // Tab switching
        document.querySelectorAll('.tab').forEach(tab => {
            tab.addEventListener('click', () => {
                document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
                document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
                tab.classList.add('active');
                document.getElementById('panel-' + tab.dataset.panel).classList.add('active');
            });
        });
    </script>
</body>
</html>`;
  }

  private _escapeHtml(text: string): string {
    return text
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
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
