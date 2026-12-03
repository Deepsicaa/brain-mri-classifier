import type { About } from "../api";
import { ErrorState, Loading } from "../components/States";
import { useApi } from "../components/useApi";
import { Link } from "../router";
import "./pages.css";

const REASONS: Record<string, string> = {
  duplicate_of_test_image: "Training copies of a test image",
  label_conflict_group: "Near-identical images with conflicting labels",
};

export function AboutPage() {
  const { data, error, loading, retry } = useApi<About>("/about");
  return (
    <main id="main" className="page">
      <div className="container">
        <header className="page-head">
          <p className="eyebrow">About</p>
          <h1 className="h1">The data, the audit, the limits.</h1>
          <p className="lede">
            An educational image classifier that assigns one of four dataset labels to a single 2D brain MRI slice. It is
            not a diagnostic tool.
          </p>
        </header>

        {error ? (
          <ErrorState error={error} onRetry={retry} />
        ) : loading || !data ? (
          <Loading label="Loading dataset facts…" />
        ) : (
          <>
            <section className="section" aria-labelledby="data-title">
              <div className="section-head">
                <div>
                  <h2 id="data-title" className="h3">Dataset</h2>
                  <p>
                    {data.dataset.name} by {data.dataset.author} (Kaggle{data.dataset.kaggle_version ? `, version ${data.dataset.kaggle_version}` : ""},{" "}
                    {data.dataset.license}). {data.dataset.files.toLocaleString()} JPEG files;{" "}
                    {data.dataset.decoded.toLocaleString()} decoded, {data.dataset.failed} failed.
                  </p>
                </div>
              </div>
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th scope="col">Dataset label</th><th scope="col">Supplied train</th><th scope="col">Supplied test</th></tr></thead>
                  <tbody>
                    {data.original_counts.map((r) => (
                      <tr key={r.label}><th scope="row">{r.display}</th><td>{r.train.toLocaleString()}</td><td>{r.test.toLocaleString()}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="section" aria-labelledby="audit-title">
              <div className="section-head">
                <div>
                  <h2 id="audit-title" className="h3">What the audit found</h2>
                  <p>Exact duplicates were found by file hash; near-duplicates by perceptual hash under flips and rotations, confirmed by pixel correlation.</p>
                </div>
              </div>
              <div className="stats">
                <div className="stat"><div className="stat-label">Exact duplicate groups</div><div className="stat-value">{data.duplicates.exact_groups}</div><div className="stat-note">{data.duplicates.exact_cross_split} cross train/test</div></div>
                <div className="stat"><div className="stat-label">Confirmed near-duplicate pairs</div><div className="stat-value">{data.duplicates.near_confirmed.toLocaleString()}</div><div className="stat-note">{data.duplicates.near_confirmed_cross_split.toLocaleString()} cross train/test</div></div>
                <div className="stat"><div className="stat-label">Pairs with conflicting labels</div><div className="stat-value">{data.duplicates.near_confirmed_label_conflicts}</div><div className="stat-note">Excluded from every split</div></div>
                <div className="stat"><div className="stat-label">Reliable patient IDs</div><div className="stat-value">{data.patient_ids ? "Yes" : "None"}</div><div className="stat-note">Results are image-level</div></div>
              </div>
            </section>

            <section className="section" aria-labelledby="split-title">
              <div className="section-head">
                <div>
                  <h2 id="split-title" className="h3">How the data was split</h2>
                  <p>
                    The supplied test set is kept. Training copies of test images are removed, label conflicts are
                    excluded, and validation comes from the remaining training groups (seed 42).
                  </p>
                </div>
              </div>
              <div className="table-wrap">
                <table className="data">
                  <thead><tr><th scope="col">Dataset label</th><th scope="col">Train</th><th scope="col">Validation</th><th scope="col">Test</th><th scope="col">Excluded</th></tr></thead>
                  <tbody>
                    {data.split_counts.map((r) => (
                      <tr key={r.label}><th scope="row">{r.display}</th><td>{r.train.toLocaleString()}</td><td>{r.val}</td><td>{r.test}</td><td>{r.excluded.toLocaleString()}</td></tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <ul className="reason-list small muted">
                {Object.entries(data.exclusions).map(([k, v]) => (
                  <li key={k}><span className="num">{v.toLocaleString()}</span> excluded: {REASONS[k] ?? k}</li>
                ))}
              </ul>
            </section>

            <section className="section" aria-labelledby="model-title">
              <h2 id="model-title" className="h3">About this model</h2>
              <div className="prose" style={{ marginTop: 16 }}>
                <ul>
                  <li>ResNet-18 pretrained on ImageNet and fine-tuned in PyTorch; chosen over a small CNN by validation macro-F1.</li>
                  <li>
                    Preprocessing: {data.preprocessing.color_mode}, resized to {data.preprocessing.image_size}×{data.preprocessing.image_size},
                    ImageNet normalisation. The same settings are stored in the checkpoint and used for every prediction in this site.
                  </li>
                  <li>Inference runs on CPU each time you pick a slice.</li>
                </ul>
              </div>
            </section>

            <section className="section" aria-labelledby="limits-title">
              <h2 id="limits-title" className="h3">Limitations</h2>
              <div className="prose" style={{ marginTop: 16 }}>
                <ul>
                  <li><strong>Image-level only.</strong> Without patient IDs, slices from one patient can sit in both training and test.</li>
                  <li><strong>Source confound.</strong> No-tumour images come from a different source (mostly axial FLAIR/T2) than most tumour images (mostly contrast-enhanced T1), so the model can partly learn image style.</li>
                  <li><strong>Always answers.</strong> The model picks one of four labels even for images unlike its training data.</li>
                </ul>
                <p>
                  See the <Link to="/results" className="text-link">results</Link> or{" "}
                  <Link to="/classifier" className="text-link">try the classifier</Link>.
                </p>
              </div>
            </section>
          </>
        )}
      </div>
    </main>
  );
}
