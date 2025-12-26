/**
 * Atlas MLflow Extension Types
 */

// MLflow Types
export interface Experiment {
  experimentId: string;
  name: string;
  artifactLocation: string;
  lifecycleStage: string;
  tags?: Record<string, string>;
}

export interface RunInfo {
  runId: string;
  runName: string;
  experimentId: string;
  status: 'RUNNING' | 'SCHEDULED' | 'FINISHED' | 'FAILED' | 'KILLED';
  startTime: number;
  endTime?: number;
  artifactUri: string;
  lifecycleStage: string;
}

export interface Run {
  info: RunInfo;
  data: {
    metrics: Record<string, number>;
    params: Record<string, string>;
    tags: Record<string, string>;
  };
}

export interface MetricHistory {
  key: string;
  values: number[];
  steps: number[];
  timestamps: number[];
}

export interface Artifact {
  path: string;
  isDir: boolean;
  fileSize?: number;
}

// Plot Recipe Types
export type RecipeType = 'scalar_dashboard' | 'attention_grid' | 'attention_summary' | 'matrix_pair';

export interface ScalarDashboardConfig {
  type: 'scalar_dashboard';
  runId: string;
  metrics: string[];
  layout: { rows: number; cols: number };
  smoothing: { enabled: boolean; alpha: number };
  logScale: boolean;
}

export interface AttentionGridConfig {
  type: 'attention_grid';
  runId: string;
  layer: number;
  step: number | 'latest';
  artifactPath?: string;
  normalization: 'shared' | 'per_head';
  colormap: string;
  downsample: boolean;
}

export interface AttentionSummaryConfig {
  type: 'attention_summary';
  runId: string;
  layer: number;
  step: number | 'latest';
  artifactPath?: string;
  colormap: string;
  entropySmoothing: boolean;
}

export interface MatrixPairConfig {
  type: 'matrix_pair';
  runId: string;
  layer: number;
  step: number | 'latest';
  normsPath?: string;
  similarityPath?: string;
  labelsPath?: string;
  labelDensity: number;
  similarityScaling: 'auto' | 'fixed';
}

export type PlotConfig = ScalarDashboardConfig | AttentionGridConfig | AttentionSummaryConfig | MatrixPairConfig;

// Worker Communication Types
export interface WorkerRequest {
  id: string;
  command: 'connect' | 'list_experiments' | 'list_runs' | 'get_run' | 'get_metrics' | 'list_artifacts' | 'download_artifact' | 'generate_plot';
  params: Record<string, unknown>;
}

export interface WorkerResponse {
  id: string;
  success: boolean;
  data?: unknown;
  error?: string;
  pythonSnippet?: string;
  imagePath?: string;
}

// Figure Types
export interface FigureData {
  imagePath: string;
  imageBase64?: string;
  pythonSnippet: string;
  config: PlotConfig;
  metadata: {
    width: number;
    height: number;
    dpi: number;
    generatedAt: string;
  };
}

// UI State Types
export interface BrowserState {
  trackingUri: string;
  selectedExperiment: string | null;
  selectedRun: string | null;
  experiments: Experiment[];
  runs: Run[];
  searchFilter: string;
  isLoading: boolean;
  error: string | null;
}

export interface RunDetailState {
  run: Run | null;
  activeTab: 'scalars' | 'artifacts' | 'diagnostics';
  metrics: MetricHistory[];
  artifacts: Artifact[];
  isLoading: boolean;
  error: string | null;
}

// Settings Types
export interface AtlasSettings {
  trackingUri: string;
  defaultExperiment: string;
  pythonInterpreter: string;
  cacheDir: string;
  previewMaxDim: number;
  exportDir: string;
}
