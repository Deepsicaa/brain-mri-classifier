import { useCallback, useEffect, useState } from "react";
import { api } from "../api";

/** Fetch JSON from the API with loading / error state and a retry function. */
export function useApi<T>(path: string | null) {
  const [state, setState] = useState<{ data?: T; error?: unknown; loading: boolean }>({ loading: !!path });
  const [nonce, setNonce] = useState(0);

  useEffect(() => {
    if (!path) return;
    const ctrl = new AbortController();
    setState((s) => ({ data: s.data, loading: true }));
    api<T>(path, ctrl.signal)
      .then((data) => setState({ data, loading: false }))
      .catch((error) => {
        if ((error as Error).name !== "AbortError") setState({ error, loading: false });
      });
    return () => ctrl.abort();
  }, [path, nonce]);

  const retry = useCallback(() => setNonce((n) => n + 1), []);
  return { ...state, retry };
}
