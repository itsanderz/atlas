/**
 * Python Worker Manager
 * Handles communication with the Python worker process for MLflow and plotting operations
 */

import * as vscode from 'vscode';
import * as path from 'path';
import * as fs from 'fs';
import { spawn, ChildProcess } from 'child_process';
import { WorkerRequest, WorkerResponse } from '../types';

export class PythonWorkerManager {
  private process: ChildProcess | null = null;
  private outputChannel: vscode.OutputChannel;
  private pendingRequests: Map<string, {
    resolve: (value: WorkerResponse) => void;
    reject: (reason: Error) => void;
  }> = new Map();
  private buffer: string = '';
  private requestIdCounter: number = 0;
  private extensionPath: string;
  private pythonPath: string | null = null;

  constructor(extensionPath: string) {
    this.extensionPath = extensionPath;
    this.outputChannel = vscode.window.createOutputChannel('Atlas Worker');
  }

  /**
   * Find Python interpreter
   */
  private async findPython(): Promise<string> {
    // Check settings first
    const config = vscode.workspace.getConfiguration('atlas');
    const configuredPython = config.get<string>('pythonInterpreter');

    if (configuredPython && fs.existsSync(configuredPython)) {
      return configuredPython;
    }

    // Try common Python paths
    const candidates = [
      'python3',
      'python',
      '/usr/bin/python3',
      '/usr/local/bin/python3',
      process.platform === 'win32' ? 'python.exe' : null,
    ].filter(Boolean) as string[];

    for (const candidate of candidates) {
      try {
        const result = await this.runCommand(candidate, ['--version']);
        if (result.includes('Python 3')) {
          return candidate;
        }
      } catch {
        continue;
      }
    }

    throw new Error('Python 3 interpreter not found. Please set atlas.pythonInterpreter in settings.');
  }

  private runCommand(command: string, args: string[]): Promise<string> {
    return new Promise((resolve, reject) => {
      const proc = spawn(command, args, { shell: true });
      let stdout = '';
      let stderr = '';

      proc.stdout?.on('data', (data) => { stdout += data.toString(); });
      proc.stderr?.on('data', (data) => { stderr += data.toString(); });

      proc.on('close', (code) => {
        if (code === 0) {
          resolve(stdout + stderr);
        } else {
          reject(new Error(stderr || `Command failed with code ${code}`));
        }
      });

      proc.on('error', reject);
    });
  }

  /**
   * Start the Python worker process
   */
  async start(): Promise<void> {
    if (this.process) {
      return;
    }

    this.pythonPath = await this.findPython();
    const workerScript = path.join(this.extensionPath, 'python', 'atlas_worker', 'main.py');

    if (!fs.existsSync(workerScript)) {
      throw new Error(`Python worker script not found: ${workerScript}`);
    }

    const workspaceFolder = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath || process.cwd();
    const cacheDir = path.join(workspaceFolder, '.atlas', 'cache');

    // Ensure cache directory exists
    if (!fs.existsSync(cacheDir)) {
      fs.mkdirSync(cacheDir, { recursive: true });
    }

    this.process = spawn(this.pythonPath, [workerScript], {
      cwd: workspaceFolder,
      env: {
        ...process.env,
        ATLAS_CACHE_DIR: cacheDir,
        PYTHONUNBUFFERED: '1',
      },
    });

    this.process.stdout?.on('data', (data) => {
      this.handleOutput(data.toString());
    });

    this.process.stderr?.on('data', (data) => {
      this.outputChannel.appendLine(`[STDERR] ${data.toString()}`);
    });

    this.process.on('close', (code) => {
      this.outputChannel.appendLine(`Worker process exited with code ${code}`);
      this.process = null;

      // Reject all pending requests
      for (const [id, { reject }] of this.pendingRequests) {
        reject(new Error('Worker process terminated'));
        this.pendingRequests.delete(id);
      }
    });

    this.process.on('error', (err) => {
      this.outputChannel.appendLine(`Worker process error: ${err.message}`);
      vscode.window.showErrorMessage(`Atlas worker error: ${err.message}`);
    });

    this.outputChannel.appendLine('Python worker started');
  }

  /**
   * Handle output from the Python worker
   */
  private handleOutput(data: string): void {
    this.buffer += data;

    // Look for complete JSON responses (terminated by newline)
    const lines = this.buffer.split('\n');
    this.buffer = lines.pop() || '';

    for (const line of lines) {
      if (!line.trim()) {
        continue;
      }

      try {
        const response: WorkerResponse = JSON.parse(line);
        const pending = this.pendingRequests.get(response.id);

        if (pending) {
          this.pendingRequests.delete(response.id);
          pending.resolve(response);
        } else {
          this.outputChannel.appendLine(`Unexpected response: ${line}`);
        }
      } catch (err) {
        this.outputChannel.appendLine(`Parse error: ${line}`);
      }
    }
  }

  /**
   * Send a request to the Python worker
   */
  async sendRequest(command: WorkerRequest['command'], params: Record<string, unknown>): Promise<WorkerResponse> {
    if (!this.process) {
      await this.start();
    }

    const id = `req_${++this.requestIdCounter}`;
    const request: WorkerRequest = { id, command, params };

    return new Promise((resolve, reject) => {
      this.pendingRequests.set(id, { resolve, reject });

      const requestStr = JSON.stringify(request) + '\n';
      this.process?.stdin?.write(requestStr, (err) => {
        if (err) {
          this.pendingRequests.delete(id);
          reject(err);
        }
      });

      // Timeout after 60 seconds
      setTimeout(() => {
        if (this.pendingRequests.has(id)) {
          this.pendingRequests.delete(id);
          reject(new Error('Request timeout'));
        }
      }, 60000);
    });
  }

  /**
   * Stop the Python worker process
   */
  stop(): void {
    if (this.process) {
      this.process.kill();
      this.process = null;
    }
  }

  /**
   * Restart the worker
   */
  async restart(): Promise<void> {
    this.stop();
    await this.start();
  }

  /**
   * Get the output channel for debugging
   */
  getOutputChannel(): vscode.OutputChannel {
    return this.outputChannel;
  }

  dispose(): void {
    this.stop();
    this.outputChannel.dispose();
  }
}
