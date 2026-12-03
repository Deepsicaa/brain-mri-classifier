/** Typed client for the FastAPI layer (src/braintumour/api.py). Same origin: /api is proxied in dev. */

export type Filter = "all" | "correct" | "incorrect";

export interface ExamplesResponse {
  filter: Filter;
  has_outcomes: boolean;
  counts: Partial<Record<Filter, number>>;
  ids: string[];
}

export interface Score {
  label: string;
  display: string;
  score: number;
}

export interface Prediction {
  id: string;
  label: string;
  label_display: string;
  scores: Score[];
  inference_ms: number;
  image: { width: number; height: number };
  model: { arch: string; val_macro_f1: number | null };
}

export interface LabelResponse {
  id: string;
  label: string;
  label_display: string;
}

export interface Health {
  status: string;
  checkpoint: boolean;
  dataset: boolean;
  splits: boolean;
  setup_commands: string[];
  uploads?: { max_bytes: number; formats: string[]; server_heic: boolean; mri_suitability_check: boolean };
}

export interface ClassMetrics {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}
export interface MetricsBlock {
  n: number;
  accuracy: number;
  macro_f1: number;
  per_class: Record<string, ClassMetrics>;
}
export interface HistoryRow {
  epoch: number;
  val_macro_f1: number;
  val_acc: number;
  train_loss: number;
  val_loss: number;
}
export interface ModelSummary {
  arch: string;
  name: string;
  epochs: number;
  best_epoch: number;
  val_macro_f1: number;
  val_acc: number;
  selected: boolean;
  history: HistoryRow[];
}
export interface Results {
  evaluated_at: string;
  arch: string;
  train_info: Record<string, unknown>;
  classes: string[];
  display: Record<string, string>;
  test: MetricsBlock;
  test_one_per_group: MetricsBlock;
  confusion_matrix: { labels: string[]; matrix: number[][] };
  tumour_predicted_no_tumour: number;
  no_tumour_predicted_tumour: number;
  models: ModelSummary[];
  confusions: { label: string; pred: string; label_display: string; pred_display: string; count: number }[];
}

export interface About {
  dataset: { name: string; author: string; license: string; kaggle_version: number | null; files: number; decoded: number; failed: number };
  original_counts: { label: string; display: string; train: number; test: number }[];
  duplicates: {
    exact_groups: number;
    exact_cross_split: number;
    near_candidates: number;
    near_confirmed: number;
    near_confirmed_cross_split: number;
    near_confirmed_label_conflicts: number;
  };
  split_counts: { label: string; display: string; train: number; val: number; test: number; excluded: number }[];
  exclusions: Record<string, number>;
  patient_ids: boolean;
  preprocessing: { image_size: number; mean: number[]; std: number[]; color_mode: string; resize: string };
}

export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
    public commands: string[] = [],
  ) {
    super(message);
  }
}

export async function api<T>(path: string, signal?: AbortSignal): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`/api${path}`, { signal, headers: { Accept: "application/json" } });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError(0, "unreachable", "The classifier API is not reachable.");
  }
  if (!res.ok) {
    let body: { error?: { code?: string; message?: string; commands?: string[] } } = {};
    try {
      body = await res.json();
    } catch {
      /* non-JSON (e.g. proxy error) */
    }
    const code = body.error?.code ?? (res.status >= 500 ? "unreachable" : "error");
    const message = body.error?.message ?? (code === "unreachable" ? "The classifier API is not reachable." : `Request failed (${res.status}).`);
    throw new ApiError(res.status, code, message, body.error?.commands ?? []);
  }
  return res.json() as Promise<T>;
}

export const imageUrl = (id: string) => `/api/examples/${encodeURIComponent(id)}/image`;

export interface UploadPrediction {
  label: string;
  label_display: string;
  scores: Score[];
  inference_ms: number;
  image: { width: number; height: number; format: string };
  model: { arch: string; val_macro_f1: number | null };
  suitability: { verified: boolean; message: string };
}

/** Send one image (raw bytes) for classification. Nothing is stored server-side. */
export async function predictUpload(blob: Blob, signal?: AbortSignal): Promise<UploadPrediction> {
  let res: Response;
  try {
    res = await fetch("/api/predict", { method: "POST", body: blob, headers: { "Content-Type": blob.type || "application/octet-stream" }, signal });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new ApiError(0, "unreachable", "The classifier API is not reachable.");
  }
  if (!res.ok) {
    let body: { error?: { code?: string; message?: string; commands?: string[] } } = {};
    try {
      body = await res.json();
    } catch {
      /* ignore */
    }
    throw new ApiError(res.status, body.error?.code ?? "error", body.error?.message ?? `Classification failed (${res.status}).`, body.error?.commands ?? []);
  }
  return res.json();
}
