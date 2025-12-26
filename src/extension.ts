/**
 * Atlas Extension Entry Point
 * VS Code extension for MLflow visualization with matplotlib/seaborn diagnostics
 */

import * as vscode from 'vscode';
import { PythonWorkerManager } from './utils/pythonWorker';
import { MLflowClient } from './utils/mlflowClient';
import { RunBrowserProvider } from './providers/runBrowserProvider';
import { RunDetailProvider } from './providers/runDetailProvider';
import { FigureViewerProvider } from './providers/figureViewerProvider';

let pythonWorker: PythonWorkerManager;
let mlflowClient: MLflowClient;
let runBrowserProvider: RunBrowserProvider;
let runDetailProvider: RunDetailProvider;
let figureViewerProvider: FigureViewerProvider;

export async function activate(context: vscode.ExtensionContext): Promise<void> {
  console.log('Atlas extension activating...');

  // Initialize Python worker
  pythonWorker = new PythonWorkerManager(context.extensionPath);
  context.subscriptions.push({ dispose: () => pythonWorker.dispose() });

  // Initialize MLflow client
  mlflowClient = new MLflowClient(pythonWorker);

  // Initialize providers
  runBrowserProvider = new RunBrowserProvider(context.extensionUri, mlflowClient);
  runDetailProvider = new RunDetailProvider(context.extensionUri, mlflowClient);
  figureViewerProvider = new FigureViewerProvider(context.extensionUri);

  // Register sidebar webview provider
  context.subscriptions.push(
    vscode.window.registerWebviewViewProvider(
      RunBrowserProvider.viewType,
      runBrowserProvider
    )
  );

  // Connect run selection to detail view
  runBrowserProvider.onRunSelected(async (run) => {
    await runDetailProvider.showRun(run);
  });

  // Connect figure generation to viewer
  runDetailProvider.onFigureGenerated((figureData) => {
    figureViewerProvider.showFigure(figureData);
  });

  // Register commands
  context.subscriptions.push(
    vscode.commands.registerCommand('atlas.connect', async () => {
      const trackingUri = await vscode.window.showInputBox({
        prompt: 'Enter MLflow Tracking URI',
        value: 'file:./mlruns',
        placeHolder: 'file:./mlruns or http://localhost:5000',
      });

      if (trackingUri) {
        try {
          await runBrowserProvider.connect(trackingUri);
          vscode.window.showInformationMessage(`Connected to MLflow: ${trackingUri}`);
        } catch (err) {
          vscode.window.showErrorMessage(`Failed to connect: ${err instanceof Error ? err.message : 'Unknown error'}`);
        }
      }
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand('atlas.useWorkspaceMlruns', async () => {
      try {
        await runBrowserProvider.connect('file:./mlruns');
        vscode.window.showInformationMessage('Connected to workspace ./mlruns');
      } catch (err) {
        vscode.window.showErrorMessage(`Failed to connect: ${err instanceof Error ? err.message : 'Unknown error'}`);
      }
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand('atlas.refreshRuns', async () => {
      await runBrowserProvider.refresh();
    })
  );

  context.subscriptions.push(
    vscode.commands.registerCommand('atlas.showWorkerOutput', () => {
      pythonWorker.getOutputChannel().show();
    })
  );

  // Auto-connect if default tracking URI is set
  const config = vscode.workspace.getConfiguration('atlas');
  const defaultUri = config.get<string>('trackingUri');
  if (defaultUri && defaultUri !== 'file:./mlruns') {
    try {
      await runBrowserProvider.connect(defaultUri);
    } catch {
      // Silently fail auto-connect
    }
  }

  console.log('Atlas extension activated');
}

export function deactivate(): void {
  console.log('Atlas extension deactivating...');
}
