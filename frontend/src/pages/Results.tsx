import type { Results } from "../api";
import { ConfusionMatrix, TrainingCurves } from "../components/charts";
import { ErrorState, Loading } from "../components/States";
import { useApi } from "../components/useApi";
import { Link } from "../router";
import "./pages.css";

const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const f3 = (v: number) => v.toFixed(3);

export function ResultsPage() {
  const { data, error, loading, retry } = useApi<Results>("/results");

  return (
    <main id="main" className="page">
      <div className="container">
        <header className="page-head">
          <p className="eyebrow">Results</p>
          <h1 className="h1">How well does the model do?</h1>
          <p className="lede">
            Measured once on the held-out test set after choosing the model on validation data. These are image-level
            results from one public dataset.
          </p>
        </header>

        {error ? (
          <ErrorState error={error} onRetry={retry} />
        ) : loading || !data ? (
          <Loading label="Loading results…" />
        ) : (
          <>
            <section className="section" aria-labelledby="headline">
              <h2 id="headline" className="sr-only">Headline metrics</h2>
              <div className="stats">
                <div className="stat">
                  <div className="stat-label">Test accuracy</div>
                  <div className="stat-value">{f3(data.test.accuracy)}</div>
                  <div className="stat-note">{data.test.n.toLocaleString()} held-out slices</div>
                </div>
                <div className="stat">
                  <div className="stat-label">Test macro-F1</div>
                  <div className="stat-value">{f3(data.test.macro_f1)}</div>
                  <div className="stat-note">Mean F1 over the four labels</div>
                </div>
                <div className="stat">
                  <div className="stat-label">One image per content group</div>
                  <div className="stat-value">{f3(data.test_one_per_group.macro_f1)}</div>
                  <div className="stat-note">Macro-F1, n = {data.test_one_per_group.n.toLocaleString()} (duplicates counted once)</div>
                </div>
                <div className="stat">
                  <div className="stat-label">Tumour slices called “No tumour”</div>
                  <div className="stat-value">{data.tumour_predicted_no_tumour}</div>
                  <div className="stat-note">The most important failure</div>
                </div>
              </div>
            </section>

            <section className="section" aria-labelledby="per-class">
              <div className="section-head">
                <div>
                  <h2 id="per-class" className="h3">Per-class results</h2>
                  <p>Recall is the share of each label the model found. Support is the number of test slices with that label.</p>
                </div>
              </div>
              <div className="table-wrap">
                <table className="data">
                  <thead>
                    <tr><th scope="col">Dataset label</th><th scope="col">Recall</th><th scope="col">Precision</th><th scope="col">F1</th><th scope="col">Support</th></tr>
                  </thead>
                  <tbody>
                    {data.classes.map((c) => {
                      const m = data.test.per_class[c];
                      return (
                        <tr key={c}>
                          <th scope="row">{data.display[c]}</th>
                          <td>{pct(m.recall)}</td>
                          <td>{pct(m.precision)}</td>
                          <td>{f3(m.f1)}</td>
                          <td>{m.support}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>

            <section className="section" aria-labelledby="cm-title">
              <div className="section-head">
                <div>
                  <h2 id="cm-title" className="h3">Confusion matrix</h2>
                  <p>Rows are dataset labels; columns are predictions. Darker violet means a larger share of the row.</p>
                </div>
              </div>
              <ConfusionMatrix labels={data.confusion_matrix.labels} display={data.display} matrix={data.confusion_matrix.matrix} />
            </section>

            <section className="section" aria-labelledby="errors-title">
              <div className="section-head">
                <div>
                  <h2 id="errors-title" className="h3">Common errors</h2>
                  <p>
                    Most mistakes send tumour slices to “No tumour”. Many of them are axial T2/FLAIR-style slices; the
                    no-tumour images come from a different source with that look, so the model may partly learn the
                    source instead of the pathology.
                  </p>
                </div>
              </div>
              <div className="table-wrap">
                <table className="data">
                  <thead>
                    <tr><th scope="col">Dataset label</th><th scope="col">Predicted</th><th scope="col">Slices</th></tr>
                  </thead>
                  <tbody>
                    {data.confusions.map((c) => (
                      <tr key={`${c.label}-${c.pred}`} className={c.pred === "no_tumour" && c.label !== "no_tumour" ? "is-highlight" : undefined}>
                        <th scope="row">{c.label_display}</th>
                        <td>{c.pred_display}</td>
                        <td>{c.count}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="small muted table-note">Highlighted rows: tumour slices predicted as no tumour.</p>
            </section>

            <section className="section" aria-labelledby="models-title">
              <div className="section-head">
                <div>
                  <h2 id="models-title" className="h3">Model selection</h2>
                  <p>Both models used identical splits. The checkpoint with the best validation macro-F1 was kept; the test set played no part.</p>
                </div>
              </div>
              <div className="table-wrap">
                <table className="data">
                  <thead>
                    <tr><th scope="col">Model</th><th scope="col">Epochs</th><th scope="col">Best epoch</th><th scope="col">Val macro-F1</th><th scope="col">Val accuracy</th></tr>
                  </thead>
                  <tbody>
                    {data.models.map((m) => (
                      <tr key={m.arch} className={m.selected ? "is-highlight" : undefined}>
                        <th scope="row">{m.name}{m.selected ? " · selected" : ""}</th>
                        <td>{m.epochs}</td>
                        <td>{m.best_epoch}</td>
                        <td>{f3(m.val_macro_f1)}</td>
                        <td>{f3(m.val_acc)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <div className="panel chart-panel">
                <TrainingCurves models={data.models} />
              </div>
            </section>

            <section className="section" aria-labelledby="scope-title">
              <h2 id="scope-title" className="h3">Scope</h2>
              <div className="prose" style={{ marginTop: 16 }}>
                <p>
                  The dataset has <strong>no patient identifiers</strong>, so slices from the same patient may appear in
                  both training and test; real-world performance would likely be lower. Evaluated{" "}
                  {new Date(data.evaluated_at).toLocaleDateString(undefined, { dateStyle: "medium" })} on CPU.
                </p>
                <p>
                  <Link to="/classifier" className="text-link">Try the classifier</Link> or read{" "}
                  <Link to="/about" className="text-link">how the data was audited</Link>.
                </p>
              </div>
            </section>
          </>
        )}
      </div>
    </main>
  );
}
