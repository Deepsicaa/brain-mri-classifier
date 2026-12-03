import { useEffect, useRef, useState } from "react";
import { ScoreBars } from "../../components/ScoreBars";
import { ErrorState, Loading } from "../../components/States";
import { useUploadInference } from "../../components/useUploadInference";
import { decode, isProblem, prepare, type InputProblem, type Prepared } from "../../lib/imageInput";

export const RESULT_NOTE =
  "Experimental result for this image. Scores are uncalibrated and cannot establish or rule out a tumour.";

/**
 * Review step shared by gallery uploads and camera captures: shows the exact image that will be sent (original
 * aspect ratio), with Rotate / Replace / Clear / Run classifier, then the result beside it.
 */
export function ImageReview({ source, origin, onReplace, onClear, replaceLabel = "Replace" }: {
  source: Blob;
  origin: "gallery" | "camera";
  onReplace: () => void;
  onClear: () => void;
  replaceLabel?: string;
}) {
  const [turns, setTurns] = useState(0);
  const [bitmap, setBitmap] = useState<ImageBitmap | null>(null);
  const [prepared, setPrepared] = useState<Prepared | null>(null);
  const [problem, setProblem] = useState<InputProblem | null>(null);
  const { state, run, reset } = useUploadInference();
  const resultRef = useRef<HTMLDivElement>(null);

  // new source: clear everything, decode locally
  useEffect(() => {
    let alive = true;
    reset();
    setTurns(0);
    setBitmap(null);
    setPrepared(null);
    setProblem(null);
    decode(source, source instanceof File ? source.name : "")
      .then((b) => alive && setBitmap(b))
      .catch((e) => alive && setProblem(isProblem(e) ? e : { title: "Unreadable image", message: String(e) }));
    return () => {
      alive = false;
    };
  }, [source, reset]);

  // orientation change: rebuild the exact bytes to send; any previous result no longer applies
  useEffect(() => {
    if (!bitmap) return;
    let alive = true;
    let url: string | null = null;
    reset();
    prepare(source, bitmap, turns)
      .then((p) => {
        url = p.url;
        if (alive) setPrepared(p);
        else URL.revokeObjectURL(p.url);
      })
      .catch((e) => alive && setProblem(isProblem(e) ? e : { title: "Couldn’t prepare the image", message: String(e) }));
    return () => {
      alive = false;
      if (url) URL.revokeObjectURL(url);
    };
  }, [bitmap, turns, source, reset]);

  useEffect(() => () => bitmap?.close(), [bitmap]);

  useEffect(() => {
    if (state.status !== "done" || !resultRef.current) return;
    const el = resultRef.current;
    el.focus({ preventScroll: true });
    const r = el.getBoundingClientRect();
    if (r.top > window.innerHeight * 0.75 || r.bottom < 0) {
      const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      el.scrollIntoView({ block: "start", behavior: reduce ? "auto" : "smooth" });
    }
  }, [state]);

  const running = state.status === "running";

  return (
    <div className="viewer">
      <figure className="scan">
        <div className="scan-frame review-frame" style={{ aspectRatio: prepared ? `${prepared.width} / ${prepared.height}` : "4 / 3" }}>
          {problem ? (
            <div className="scan-error" role="alert">
              <p className="state-title"><span className="state-icon" aria-hidden="true">!</span>{problem.title}</p>
              <p className="muted small">{problem.message}</p>
            </div>
          ) : prepared ? (
            <img src={prepared.url} alt={`Your ${origin === "camera" ? "camera capture" : "selected image"} as it will be sent`} />
          ) : (
            <div className="scan-loading"><span className="spinner" aria-hidden="true" /></div>
          )}
        </div>
        <figcaption className="scan-caption">
          <span>{origin === "camera" ? "Camera capture" : "Your image"} · stays on this device until you run the classifier</span>
          {prepared && (
            <span className="num muted">
              {prepared.width} × {prepared.height} px
              {prepared.fitted &&
                (prepared.fitted.from[0] !== prepared.width
                  ? ` · resized from ${prepared.fitted.from[0]} × ${prepared.fitted.from[1]} to fit the ${prepared.fitted.limitMb} MB upload limit`
                  : ` · re-encoded as ${prepared.mime === "image/jpeg" ? "JPEG" : "PNG"} to fit the ${prepared.fitted.limitMb} MB upload limit`)}
            </span>
          )}
        </figcaption>
        <div className="review-controls" role="group" aria-label="Adjust image">
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => setTurns((t) => t + 1)} disabled={!bitmap || running}>
            Rotate 90°
          </button>
          <button type="button" className="btn btn-secondary btn-sm" onClick={onReplace}>
            {replaceLabel}
          </button>
          <button type="button" className="btn btn-ghost btn-sm" onClick={onClear}>
            Clear
          </button>
        </div>
      </figure>

      <section className="panel prediction-panel" aria-labelledby="review-title">
        {state.status === "done" ? (
          <div className="result-enter" ref={resultRef} tabIndex={-1} aria-live="polite">
            <p className="eyebrow" id="review-title">Predicted dataset label</p>
            <h2 className="h3 prediction-label">{state.result.label_display}</h2>
            <p className="small muted prediction-meta">
              {state.result.model.arch === "resnet18" ? "ResNet-18" : state.result.model.arch} · run on CPU · {Math.round(state.result.inference_ms)} ms
            </p>
            <p className="experimental-note" role="note">{RESULT_NOTE}</p>
            {state.result.label === "no_tumour" && (
              <p className="small muted label-explainer">“No tumour” is one of the four dataset labels the model predicts. It is not a finding about this image.</p>
            )}
            <div className="scores-block">
              <ScoreBars key={state.token} scores={state.result.scores} />
              <p className="score-note small">{state.result.suitability.message}</p>
            </div>
            <div className="reveal">
              <button type="button" className="btn btn-secondary" onClick={onReplace}>{replaceLabel === "Retake" ? "Take another photo" : "Try another image"}</button>
            </div>
          </div>
        ) : (
          <>
            <p className="eyebrow" id="review-title">Check before you run</p>
            <ul className="checklist">
              <li>Use a <strong>single, de-identified brain MRI slice</strong>. Crop out or remove names, dates, IDs and other patient details.</li>
              {origin === "camera" ? (
                <li>Photos of screens or film can add <strong>glare, moiré and distortion</strong>, which change the result. A direct export is better.</li>
              ) : (
                <li>Camera photos of a screen can add glare and distortion; an exported image works best.</li>
              )}
              <li>This app <strong>cannot verify</strong> that an image is a suitable MRI. It will always answer with one of four dataset labels.</li>
              <li>Your image stays on this device until you press Run. The server classifies it in memory and does not store it.</li>
            </ul>
            <button
              type="button"
              className="btn btn-primary btn-lg run-button"
              onClick={() => prepared && run(prepared.blob)}
              disabled={!prepared || running || !!problem}
            >
              {running ? "Running…" : "Run classifier"}
            </button>
            {running && <div className="run-status"><Loading label="Running the model on CPU…" /></div>}
            {state.status === "error" && <div className="run-status"><ErrorState error={state.error} onRetry={() => prepared && run(prepared.blob)} /></div>}
          </>
        )}
      </section>
    </div>
  );
}
