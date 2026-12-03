import { useEffect, useMemo, useState } from "react";
import { api, imageUrl, type ExamplesResponse, type Filter, type LabelResponse, type Prediction } from "../../api";
import { ExamplePicker } from "../../components/ExamplePicker";
import { ScoreBars } from "../../components/ScoreBars";
import { SegmentedControl } from "../../components/SegmentedControl";
import { EmptyState, ErrorState, Loading } from "../../components/States";
import { useApi } from "../../components/useApi";
import { useRouter } from "../../router";

const FILTERS: Filter[] = ["all", "correct", "incorrect"];
const toId = (n: string | null) => (n && /^\d{1,4}$/.test(n) ? `Slice ${n.padStart(4, "0")}` : null);
const toParam = (id: string) => id.replace("Slice ", "");

/** "Try an example": held-out slice picker, filters, random selection and the reveal interaction. */
export function ExampleTab() {
  const { search, navigate } = useRouter();
  const params = useMemo(() => new URLSearchParams(search), [search]);
  const filter: Filter = FILTERS.includes(params.get("filter") as Filter) ? (params.get("filter") as Filter) : "all";
  const examples = useApi<ExamplesResponse>(`/examples?filter=${filter}`);
  const ids = examples.data?.filter === filter ? examples.data.ids : [];
  const requested = toId(params.get("slice"));
  const current = requested && ids.includes(requested) ? requested : ids[0] ?? null;

  const setState = (next: { filter?: Filter; id?: string | null }) => {
    const f = next.filter ?? filter;
    const id = next.id === undefined ? current : next.id;
    const q = new URLSearchParams();
    if (f !== "all") q.set("filter", f);
    if (id) q.set("slice", toParam(id));
    navigate(`/classifier${q.toString() ? `?${q}` : ""}`, { replace: true });
  };

  // keep the URL pointing at the slice actually shown
  useEffect(() => {
    if (current && current !== requested) setState({ id: current });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [current, requested]);

  // ---- prediction (live inference on every slice change)
  const [pred, setPred] = useState<{ id: string; data?: Prediction; error?: unknown }>();
  const [predNonce, setPredNonce] = useState(0);
  useEffect(() => {
    if (!current) return;
    const ctrl = new AbortController();
    setPred({ id: current });
    api<Prediction>(`/examples/${encodeURIComponent(current)}/prediction`, ctrl.signal)
      .then((data) => setPred({ id: current, data }))
      .catch((error) => (error as Error).name !== "AbortError" && setPred({ id: current, error }));
    return () => ctrl.abort();
  }, [current, predNonce]);

  // ---- reveal: always hidden again when the slice changes
  const [reveal, setReveal] = useState<{ id: string; data?: LabelResponse; error?: unknown; loading?: boolean }>();
  useEffect(() => setReveal(undefined), [current]);
  const doReveal = () => {
    if (!current) return;
    const id = current;
    setReveal({ id, loading: true });
    api<LabelResponse>(`/examples/${encodeURIComponent(id)}/label`)
      .then((data) => setReveal((r) => (r?.id === id ? { id, data } : r)))
      .catch((error) => setReveal((r) => (r?.id === id ? { id, error } : r)));
  };

  // ---- image loading state
  const [imgLoaded, setImgLoaded] = useState<string | null>(null);
  const [imgError, setImgError] = useState<string | null>(null);

  const idx = current ? ids.indexOf(current) : -1;
  const go = (d: number) => ids.length && setState({ id: ids[(idx + d + ids.length) % ids.length] });
  const random = () => {
    if (ids.length < 2) return;
    let n = idx;
    while (n === idx) n = Math.floor(Math.random() * ids.length);
    setState({ id: ids[n] });
  };

  const counts = examples.data?.counts ?? {};
  const hasOutcomes = examples.data?.has_outcomes ?? false;
  const p = pred?.id === current ? pred : undefined;
  const ratio = p?.data ? `${p.data.image.width} / ${p.data.image.height}` : "1 / 1";

  return (
    <>
        {examples.error ? (
          <ErrorState error={examples.error} onRetry={examples.retry} />
        ) : (
          <>
            <div className="toolbar" role="toolbar" aria-label="Choose a held-out slice">
              {hasOutcomes && (
                <SegmentedControl<Filter>
                  label="Show examples"
                  value={filter}
                  onChange={(f) => setState({ filter: f, id: null })}
                  options={[
                    { value: "all", label: "All", count: counts.all },
                    { value: "correct", label: "Correct", count: counts.correct },
                    { value: "incorrect", label: "Incorrect", count: counts.incorrect },
                  ]}
                />
              )}
              <div className="toolbar-pick">
                <ExamplePicker ids={ids} value={current} onChange={(id) => setState({ id })} label="Held-out slice" />
                <button type="button" className="btn btn-secondary btn-sm btn-icon" onClick={() => go(-1)} disabled={ids.length < 2} aria-label="Previous slice">
                  <span aria-hidden="true">‹</span>
                </button>
                <button type="button" className="btn btn-secondary btn-sm btn-icon" onClick={() => go(1)} disabled={ids.length < 2} aria-label="Next slice">
                  <span aria-hidden="true">›</span>
                </button>
                <button type="button" className="btn btn-secondary btn-sm" onClick={random} disabled={ids.length < 2}>
                  Random slice
                </button>
              </div>
              <p className="toolbar-meta small muted" aria-live="polite">
                {examples.loading && !examples.data ? "Loading examples…" : current ? `${idx + 1} of ${ids.length.toLocaleString()} · IDs hide the label` : ""}
              </p>
            </div>

            {examples.loading && !examples.data ? (
              <div className="viewer">
                <div className="scan-frame skeleton" style={{ aspectRatio: "1 / 1" }} />
                <div className="panel prediction-panel"><Loading label="Loading examples…" /></div>
              </div>
            ) : !current ? (
              <EmptyState title="No slices in this view">
                Try a different filter. Outcomes come from the recorded test evaluation.
              </EmptyState>
            ) : (
              <div className="viewer">
                <figure className="scan">
                  <div className={`scan-frame${imgLoaded === current ? "" : " is-loading"}`} style={{ aspectRatio: ratio }}>
                    {imgError === current ? (
                      <div className="scan-error" role="alert">The image could not be loaded.</div>
                    ) : (
                      <img
                        key={current}
                        src={imageUrl(current)}
                        alt={`MRI slice ${current} from the held-out test set`}
                        onLoad={() => setImgLoaded(current)}
                        onError={() => setImgError(current)}
                      />
                    )}
                    {imgLoaded !== current && imgError !== current && <div className="scan-loading"><span className="spinner" aria-hidden="true" /></div>}
                  </div>
                  <figcaption className="scan-caption">
                    <span className="num">{current}</span>
                    {p?.data && <span className="num muted">{p.data.image.width} × {p.data.image.height} px · original aspect ratio</span>}
                  </figcaption>
                </figure>

                <section className="panel prediction-panel" aria-labelledby="pred-title" aria-busy={!p?.data && !p?.error}>
                  <p className="eyebrow" id="pred-title">Model prediction</p>
                  {p?.error ? (
                    <ErrorState error={p.error} onRetry={() => setPredNonce((n) => n + 1)} />
                  ) : !p?.data ? (
                    <div className="prediction-skeleton" aria-hidden="true">
                      <div className="skeleton" style={{ height: 44, width: "60%" }} />
                      {[0, 1, 2, 3].map((i) => <div key={i} className="skeleton" style={{ height: 30 }} />)}
                      <Loading label="Running the model on CPU…" />
                    </div>
                  ) : (
                    <div className="result-enter" key={p.data.id}>
                      <h2 className="h3 prediction-label" aria-live="polite">{p.data.label_display}</h2>
                      <p className="small muted prediction-meta">
                        {p.data.model.arch === "resnet18" ? "ResNet-18" : p.data.model.arch} · run on CPU just now · {Math.round(p.data.inference_ms)} ms
                      </p>
                      <div className="scores-block">
                        <ScoreBars scores={p.data.scores} />
                        <p className="score-note small">
                          Scores are softmax outputs over the four dataset labels. They are not calibrated probabilities
                          of disease.
                        </p>
                      </div>
                    </div>
                  )}

                  <div className="reveal">
                    {!reveal || reveal.id !== current ? (
                      <button type="button" className="btn btn-secondary" onClick={doReveal} disabled={!p?.data}>
                        Reveal dataset label
                      </button>
                    ) : reveal.loading ? (
                      <Loading label="Fetching the dataset label…" />
                    ) : reveal.error ? (
                      <ErrorState error={reveal.error} onRetry={doReveal} />
                    ) : reveal.data && p?.data ? (
                      <div className={`result ${reveal.data.label === p.data.label ? "result-match" : "result-miss"}`} role="status">
                        <span className="result-icon" aria-hidden="true">{reveal.data.label === p.data.label ? "✓" : "✕"}</span>
                        <span>
                          Dataset label: <strong>{reveal.data.label_display}</strong>.{" "}
                          {reveal.data.label === p.data.label ? "The prediction matches." : "The prediction does not match."}
                        </span>
                      </div>
                    ) : null}
                  </div>
                </section>
              </div>
            )}
          </>
        )}
    </>
  );
}
