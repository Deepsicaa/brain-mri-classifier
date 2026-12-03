import { useCallback, useEffect, useRef, useState } from "react";
import { predictUpload, type UploadPrediction } from "../api";

type State =
  | { status: "idle" }
  | { status: "running"; token: number }
  | { status: "done"; token: number; result: UploadPrediction }
  | { status: "error"; token: number; error: unknown };

/**
 * Runs inference for the image currently under review. Every input change calls `reset()`, which bumps a token
 * and aborts the in-flight request, so a late response for an earlier image can never be shown.
 */
export function useUploadInference() {
  const [state, setState] = useState<State>({ status: "idle" });
  const token = useRef(0);
  const ctrl = useRef<AbortController | null>(null);

  const reset = useCallback(() => {
    token.current += 1;
    ctrl.current?.abort();
    ctrl.current = null;
    setState({ status: "idle" });
  }, []);

  const run = useCallback(async (blob: Blob) => {
    token.current += 1;
    const mine = token.current;
    ctrl.current?.abort();
    const c = new AbortController();
    ctrl.current = c;
    setState({ status: "running", token: mine });
    try {
      const result = await predictUpload(blob, c.signal);
      if (token.current === mine) setState({ status: "done", token: mine, result });
    } catch (error) {
      if ((error as Error).name === "AbortError") return;
      if (token.current === mine) setState({ status: "error", token: mine, error });
    }
  }, []);

  useEffect(() => () => ctrl.current?.abort(), []);
  return { state, run, reset };
}
