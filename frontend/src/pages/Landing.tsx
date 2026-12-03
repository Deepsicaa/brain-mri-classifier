import { Suspense, lazy, useCallback, useEffect, useState } from "react";
import type { Health } from "../api";
import { StaticBrain } from "../brain/StaticBrain";
import { prefersReducedMotion, supportsWebGL } from "../brain/capabilities";
import { useApi } from "../components/useApi";
import { Link } from "../router";
import "./landing.css";

// three.js is only downloaded when the animated brain is actually used.
const BrainCanvas = lazy(() => import("../brain/BrainCanvas").then((m) => ({ default: m.BrainCanvas })));

type Mode = "webgl" | "static";
const initialMode = (): Mode => (!prefersReducedMotion() && supportsWebGL() ? "webgl" : "static");
const LABELS = ["Glioma", "Meningioma", "Pituitary tumour", "No tumour"];

function ClassifierStatus() {
  const { data, error, loading } = useApi<Health>("/health");
  let cls = "checking";
  let text = "Checking the classifier…";
  if (error) {
    cls = "offline";
    text = "Classifier API not running. Start it with: uvicorn braintumour.api:app --port 8000";
  } else if (!loading && data) {
    cls = data.checkpoint ? "online" : "offline";
    text = data.checkpoint ? "Classifier ready: model loaded on CPU" : "Setup needed: no trained model yet";
  }
  return (
    <p className={`status status-${cls}`} role="status" aria-live="polite">
      <span className="status-dot" aria-hidden="true" />
      {text}
    </p>
  );
}

export function LandingPage() {
  const [mode, setMode] = useState<Mode>(initialMode);
  const fallback = useCallback(() => setMode("static"), []);

  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const onChange = () => setMode(mq.matches || !supportsWebGL() ? "static" : "webgl");
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  useEffect(() => {
    const root = document.documentElement;
    root.classList.toggle("is-static", mode === "static");
    return () => {
      root.classList.remove("is-static");
      ["--hero-o", "--story-o", "--demo-o", "--t1"].forEach((k) => root.style.removeProperty(k));
    };
  }, [mode]);

  return (
    <>
      {mode === "webgl" && (
        <Suspense fallback={null}>
          <BrainCanvas onError={fallback} />
        </Suspense>
      )}
      <main id="main" className="landing">
        <section className="hero" aria-labelledby="hero-title">
          {mode === "static" && (
            <div className="hero-static-brain">
              <StaticBrain />
            </div>
          )}
          <div className="container hero-inner">
            <div className="hero-copy">
              <h1 id="hero-title" className="display">
                <span>Explore</span>
                <span>brain MRI</span>
                <span>classification.</span>
              </h1>
              <p className="lede">Choose an MRI slice, see the model’s prediction, and compare it with the dataset label.</p>
              <div className="hero-actions">
                <Link to="/classifier" className="btn btn-primary btn-lg">Try the classifier</Link>
                <a className="text-link" href="#story">How it works</a>
              </div>
            </div>
          </div>
        </section>

        <section id="story" className="story" aria-labelledby="story-title">
          <div className="story-sticky container">
            <div className="story-panel">
              <p className="eyebrow">The task</p>
              <h2 id="story-title" className="h2">What does the model see?</h2>
              <p className="story-body">One 2D slice goes in. One of four dataset labels comes out.</p>
              <ol className="label-list">
                {LABELS.map((l, i) => (
                  <li key={l}>
                    <span className="label-index" aria-hidden="true">{String(i + 1).padStart(2, "0")}</span>
                    {l}
                  </li>
                ))}
              </ol>
            </div>
          </div>
        </section>

        <section id="demo" className="demo" aria-labelledby="demo-title">
          <div className="container demo-inner">
            <div className="demo-panel">
              <span className="pill">Educational demo</span>
              <h2 id="demo-title" className="h2">Try it on held-out slices.</h2>
              <ol className="steps">
                <li><strong>Choose an example.</strong> Slices are listed by neutral IDs, so the label stays hidden.</li>
                <li><strong>See the prediction.</strong> The saved ResNet-18 runs on CPU for every slice you pick.</li>
                <li><strong>Reveal the dataset label</strong> and compare.</li>
              </ol>
              <div className="demo-actions">
                <Link to="/classifier" className="btn btn-primary btn-lg">Try the classifier</Link>
                <Link to="/results" className="btn btn-secondary btn-lg">See the results</Link>
              </div>
              <ClassifierStatus />
            </div>
          </div>
        </section>
      </main>
    </>
  );
}
