/**
 * MLflow Client
 * TypeScript wrapper around Python worker for MLflow operations
 */

import * as vscode from 'vscode';
import * as path from 'path';
import { PythonWorkerManager } from './pythonWorker';
import {
  Experiment,
  Run,
  MetricHistory,
  Artifact,
  PlotConfig,
  FigureData,
} from '../types';

export class MLflowClient {
  private worker: PythonWorkerManager;
  private trackingUri: string = '';
  private _isConnected: boolean = false;

  constructor(worker: PythonWorkerManager) {
    this.worker = worker;
  }

  get isConnected(): boolean {
    return this._isConnected;
  }

  get currentTrackingUri(): string {
    return this.trackingUri;
  }

  /**
   * Connect to an MLflow tracking server
   */
  async connect(trackingUri: string): Promise<boolean> {
    // Resolve relative paths
    if (trackingUri.startsWith('file:./') || trackingUri.startsWith('./')) {
      const workspaceFolder = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
      if (workspaceFolder) {
        const relativePath = trackingUri.replace('file:./', '').replace('./', '');
        trackingUri = `file:${path.join(workspaceFolder, relativePath)}`;
      }
    }

    const response = await this.worker.sendRequest('connect', { tracking_uri: trackingUri });

    if (response.success) {
      this.trackingUri = trackingUri;
      this._isConnected = true;
      return true;
    } else {
      throw new Error(response.error || 'Failed to connect to MLflow');
    }
  }

  /**
   * List all experiments
   */
  async listExperiments(): Promise<Experiment[]> {
    if (!this._isConnected) {
      throw new Error('Not connected to MLflow');
    }

    const response = await this.worker.sendRequest('list_experiments', {});

    if (response.success) {
      return response.data as Experiment[];
    } else {
      throw new Error(response.error || 'Failed to list experiments');
    }
  }

  /**
   * List runs in an experiment
   */
  async listRuns(experimentId: string, pageToken?: string, maxResults: number = 100): Promise<{ runs: Run[]; nextPageToken?: string }> {
    if (!this._isConnected) {
      throw new Error('Not connected to MLflow');
    }

    const response = await this.worker.sendRequest('list_runs', {
      experiment_id: experimentId,
      page_token: pageToken,
      max_results: maxResults,
    });

    if (response.success) {
      const data = response.data as { runs: Run[]; next_page_token?: string };
      return {
        runs: data.runs,
        nextPageToken: data.next_page_token,
      };
    } else {
      throw new Error(response.error || 'Failed to list runs');
    }
  }

  /**
   * Get detailed run information
   */
  async getRun(runId: string): Promise<Run> {
    if (!this._isConnected) {
      throw new Error('Not connected to MLflow');
    }

    const response = await this.worker.sendRequest('get_run', { run_id: runId });

    if (response.success) {
      return response.data as Run;
    } else {
      throw new Error(response.error || 'Failed to get run');
    }
  }

  /**
   * Get metric history for a run
   */
  async getMetricHistory(runId: string, metricKey: string): Promise<MetricHistory> {
    if (!this._isConnected) {
      throw new Error('Not connected to MLflow');
    }

    const response = await this.worker.sendRequest('get_metrics', {
      run_id: runId,
      metric_key: metricKey,
    });

    if (response.success) {
      return response.data as MetricHistory;
    } else {
      throw new Error(response.error || 'Failed to get metric history');
    }
  }

  /**
   * Get metric histories for multiple metrics
   */
  async getMetricHistories(runId: string, metricKeys: string[]): Promise<MetricHistory[]> {
    const histories = await Promise.all(
      metricKeys.map((key) => this.getMetricHistory(runId, key))
    );
    return histories;
  }

  /**
   * List artifacts for a run
   */
  async listArtifacts(runId: string, artifactPath: string = ''): Promise<Artifact[]> {
    if (!this._isConnected) {
      throw new Error('Not connected to MLflow');
    }

    const response = await this.worker.sendRequest('list_artifacts', {
      run_id: runId,
      path: artifactPath,
    });

    if (response.success) {
      return response.data as Artifact[];
    } else {
      throw new Error(response.error || 'Failed to list artifacts');
    }
  }

  /**
   * Download an artifact to local cache
   */
  async downloadArtifact(runId: string, artifactPath: string): Promise<string> {
    if (!this._isConnected) {
      throw new Error('Not connected to MLflow');
    }

    const response = await this.worker.sendRequest('download_artifact', {
      run_id: runId,
      path: artifactPath,
    });

    if (response.success) {
      return response.data as string;
    } else {
      throw new Error(response.error || 'Failed to download artifact');
    }
  }

  /**
   * Generate a plot using a recipe
   */
  async generatePlot(config: PlotConfig): Promise<FigureData> {
    if (!this._isConnected) {
      throw new Error('Not connected to MLflow');
    }

    const response = await this.worker.sendRequest('generate_plot', {
      config: config,
      tracking_uri: this.trackingUri,
    });

    if (response.success) {
      return {
        imagePath: response.imagePath || '',
        imageBase64: (response.data as { image_base64?: string })?.image_base64,
        pythonSnippet: response.pythonSnippet || '',
        config: config,
        metadata: (response.data as { metadata?: FigureData['metadata'] })?.metadata || {
          width: 800,
          height: 600,
          dpi: 100,
          generatedAt: new Date().toISOString(),
        },
      };
    } else {
      throw new Error(response.error || 'Failed to generate plot');
    }
  }

  /**
   * Get available metrics for a run
   */
  async getAvailableMetrics(runId: string): Promise<string[]> {
    const run = await this.getRun(runId);
    return Object.keys(run.data.metrics);
  }
}
