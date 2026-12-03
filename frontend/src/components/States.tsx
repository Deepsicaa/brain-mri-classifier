import type { ReactNode } from "react";
import { ApiError } from "../api";

export function Loading({ label = "Loading…" }: { label?: string }) {
  return (
    <div className="loading-row" role="status" aria-live="polite">
      <span className="spinner" aria-hidden="true" />
      {label}
    </div>
  );
}

export function EmptyState({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="state" role="status">
      <p className="state-title">
        <span className="state-icon" aria-hidden="true">i</span>
        {title}
      </p>
      {children && <p>{children}</p>}
    </div>
  );
}

/** Themed error with setup guidance for the known API problems. */
export function ErrorState({ error, onRetry }: { error: unknown; onRetry?: () => void }) {
  const e = error instanceof ApiError ? error : new ApiError(0, "error", String((error as Error)?.message ?? error));
  let title = "Something went wrong";
  let body: ReactNode = e.message;
  let commands = e.commands;
  if (e.code === "unreachable") {
    title = "The classifier API isn’t running";
    body = "Start it from the repository root, then retry:";
    commands = ["source .venv/bin/activate", "uvicorn braintumour.api:app --port 8000"];
  } else if (e.code === "checkpoint_missing") {
    title = "Setup needed: no trained model";
    body = "Checkpoints are kept out of Git. Create one from the repository root, then retry:";
  } else if (e.code === "dataset_missing" || e.code === "splits_missing" || e.code === "audit_missing") {
    title = "Setup needed: dataset reports missing";
  } else if (e.code === "results_missing") {
    title = "No evaluation yet";
  } else if (["blank_image", "corrupt_image", "unreadable_image", "unsupported_type", "animated_image", "too_small", "too_many_pixels", "too_large_file", "empty_upload"].includes(e.code)) {
    title = "This image can’t be classified";
  }
  return (
    <div className="state state-error" role="alert">
      <p className="state-title">
        <span className="state-icon" aria-hidden="true">!</span>
        {title}
      </p>
      <p>{body}</p>
      {commands.length > 0 && <pre className="code-block">{commands.join("\n")}</pre>}
      {onRetry && (
        <button type="button" className="btn btn-secondary btn-sm" style={{ marginTop: 16 }} onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}
