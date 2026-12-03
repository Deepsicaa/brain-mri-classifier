import { useEffect, useMemo, useRef, type KeyboardEvent } from "react";
import { api, type Health } from "../api";
import { setUploadLimit } from "../lib/imageInput";
import { useRouter } from "../router";
import { CameraTab } from "./classifier/CameraTab";
import { ExampleTab } from "./classifier/ExampleTab";
import { UploadTab } from "./classifier/UploadTab";
import "./classifier.css";

type Mode = "example" | "upload" | "camera";
const TABS: { id: Mode; label: string }[] = [
  { id: "example", label: "Try an example" },
  { id: "upload", label: "Upload from gallery" },
  { id: "camera", label: "Use camera" },
];

export function ClassifierPage() {
  const { search, navigate } = useRouter();
  const params = useMemo(() => new URLSearchParams(search), [search]);
  const mode: Mode = (["upload", "camera"].includes(params.get("mode") ?? "") ? params.get("mode") : "example") as Mode;
  const refs = useRef<(HTMLButtonElement | null)[]>([]);

  // the server tells us its request-size limit (4.5 MB on Vercel); bigger images are shrunk before sending
  useEffect(() => {
    api<Health>("/health").then((h) => setUploadLimit(h.uploads?.max_bytes)).catch(() => {});
  }, []);

  const select = (m: Mode, focus = false) => {
    // Inactive panels unmount: switching away from the camera stops it; switching inputs clears old results.
    navigate(m === "example" ? "/classifier" : `/classifier?mode=${m}`, { replace: true });
    if (focus) refs.current[TABS.findIndex((t) => t.id === m)]?.focus();
  };
  const onKey = (e: KeyboardEvent, i: number) => {
    const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (e.key === "Home") return (e.preventDefault(), select(TABS[0].id, true));
    if (e.key === "End") return (e.preventDefault(), select(TABS[TABS.length - 1].id, true));
    if (!d) return;
    e.preventDefault();
    select(TABS[(i + d + TABS.length) % TABS.length].id, true);
  };

  return (
    <main id="main" className="page classifier-page">
      <div className="container">
        <div className="classifier-head">
          <div>
            <p className="eyebrow">Classifier</p>
            <h1 className="h1">Explore brain MRI slices.</h1>
          </div>
          <p className="notice classifier-notice">
            <span className="pill">Educational demo</span>
            <span>
              Not a medical device. The model only chooses between four dataset labels, even for images it was never
              meant to see.
            </span>
          </p>
        </div>

        <div className="tabs" role="tablist" aria-label="Choose an input">
          {TABS.map((t, i) => (
            <button
              key={t.id}
              ref={(el) => {
                refs.current[i] = el;
              }}
              type="button"
              role="tab"
              id={`tab-${t.id}`}
              aria-selected={mode === t.id}
              aria-controls={`panel-${t.id}`}
              tabIndex={mode === t.id ? 0 : -1}
              onClick={() => select(t.id)}
              onKeyDown={(e) => onKey(e, i)}
            >
              {t.label}
            </button>
          ))}
        </div>

        <div key={mode} className="tabpanel" role="tabpanel" id={`panel-${mode}`} aria-labelledby={`tab-${mode}`}>
          {mode === "example" ? <ExampleTab /> : mode === "upload" ? <UploadTab /> : <CameraTab />}
        </div>
      </div>
    </main>
  );
}
