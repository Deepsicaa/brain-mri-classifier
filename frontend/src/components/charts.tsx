import { useMemo, useRef, useState, type MouseEvent } from "react";
import type { ModelSummary } from "../api";
import { tokens } from "../theme/tokens";

/* ------------------------------------------------------------------ confusion matrix */

function rampColor(v: number) {
  const r = tokens.seqViolet;
  return r[Math.min(r.length - 1, Math.round(v * (r.length - 1)))];
}

/** Row-normalised confusion matrix as an accessible table; each cell has a hover/focus tooltip. */
export function ConfusionMatrix({ labels, display, matrix }: { labels: string[]; display: Record<string, string>; matrix: number[][] }) {
  const [tip, setTip] = useState<{ x: number; y: number; i: number; j: number } | null>(null);
  const wrap = useRef<HTMLDivElement>(null);
  const rowTotals = matrix.map((r) => r.reduce((a, b) => a + b, 0));

  const show = (el: HTMLElement, i: number, j: number) => {
    const w = wrap.current!.getBoundingClientRect();
    const r = el.getBoundingClientRect();
    setTip({ x: r.left - w.left + r.width / 2, y: r.top - w.top, i, j });
  };

  return (
    <div className="cm" ref={wrap}>
      <div className="table-wrap cm-scroll">
        <table className="cm-table">
          <caption className="sr-only">
            Confusion matrix on the test set. Rows are dataset labels, columns are predicted labels. Each cell gives the
            count and the share of its row.
          </caption>
          <thead>
            <tr>
              <th scope="col" className="cm-corner">
                <span>Dataset label ↓</span>
                <span>Predicted →</span>
              </th>
              {labels.map((l) => (
                <th key={l} scope="col">{display[l]}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => (
              <tr key={labels[i]}>
                <th scope="row">{display[labels[i]]}</th>
                {row.map((n, j) => {
                  const share = rowTotals[i] ? n / rowTotals[i] : 0;
                  const dark = share < 0.55;
                  return (
                    <td
                      key={j}
                      tabIndex={0}
                      className={i === j ? "cm-diag" : undefined}
                      style={{ background: rampColor(share), color: dark ? tokens.text : tokens.bg }}
                      onMouseEnter={(e) => show(e.currentTarget, i, j)}
                      onMouseLeave={() => setTip(null)}
                      onFocus={(e) => show(e.currentTarget, i, j)}
                      onBlur={() => setTip(null)}
                      aria-label={`${display[labels[i]]} predicted as ${display[labels[j]]}: ${n} images, ${(share * 100).toFixed(1)}% of the row`}
                    >
                      <span className="cm-n">{n}</span>
                      <span className="cm-p">{(share * 100).toFixed(0)}%</span>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {tip && (
        <div className="tooltip" style={{ left: tip.x, top: tip.y, transform: "translate(-50%, calc(-100% - 8px))" }} role="presentation">
          <div>
            <strong>{display[labels[tip.i]]}</strong> → {display[labels[tip.j]]}
          </div>
          <div className="muted num">
            {matrix[tip.i][tip.j]} of {rowTotals[tip.i]} images ({((matrix[tip.i][tip.j] / rowTotals[tip.i]) * 100).toFixed(1)}%)
          </div>
        </div>
      )}
      <div className="cm-legend small muted" aria-hidden="true">
        <span>0%</span>
        <span className="cm-legend-bar" style={{ background: `linear-gradient(90deg, ${tokens.seqViolet.join(",")})` }} />
        <span>100% of row</span>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ training curves */

// viewBox sized close to the rendered width so 12px chart text stays ~12px on screen
const W = 1120;
const H = 380;
const M = { top: 20, right: 190, bottom: 44, left: 52 };

/** Validation macro-F1 per epoch; legend + direct labels + crosshair tooltip. */
export function TrainingCurves({ models }: { models: ModelSummary[] }) {
  const series = useMemo(
    () => [...models].sort((a, b) => Number(b.selected) - Number(a.selected)).map((m) => ({
      ...m,
      color: m.selected ? tokens.series1 : tokens.series2,
      short: m.arch === "resnet18" ? "ResNet-18" : "Small CNN",
    })),
    [models],
  );
  const maxEpoch = Math.max(...models.map((m) => m.epochs));
  const yMin = Math.max(0, Math.floor(Math.min(...models.flatMap((m) => m.history.map((h) => h.val_macro_f1))) * 10) / 10);
  const x = (e: number) => M.left + ((e - 1) / Math.max(1, maxEpoch - 1)) * (W - M.left - M.right);
  const y = (v: number) => M.top + (1 - (v - yMin) / (1 - yMin)) * (H - M.top - M.bottom);
  const [hover, setHover] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);

  const onMove = (e: MouseEvent<SVGRectElement>) => {
    const r = svgRef.current!.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W;
    const ep = Math.round(1 + ((px - M.left) / (W - M.left - M.right)) * (maxEpoch - 1));
    setHover(Math.min(maxEpoch, Math.max(1, ep)));
  };

  const ticks = [];
  for (let v = yMin; v <= 1.0001; v += 0.1) ticks.push(Number(v.toFixed(1)));
  const xticks = Array.from({ length: maxEpoch }, (_, i) => i + 1).filter((e) => e === 1 || e % 5 === 0 || e === maxEpoch);

  return (
    <div className="chart">
      <div className="chart-legend" aria-hidden="true">
        {series.map((s) => (
          <span key={s.arch} className="chart-legend-item">
            <span className="swatch" style={{ background: s.color }} />
            {s.short}{s.selected ? " (selected)" : ""}
          </span>
        ))}
      </div>
      <div className="chart-svg-wrap">
        <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Validation macro-F1 by epoch for both models">
          {ticks.map((t) => (
            <g key={t}>
              <line x1={M.left} x2={W - M.right} y1={y(t)} y2={y(t)} stroke={tokens.border} strokeWidth={1} />
              <text x={M.left - 10} y={y(t)} dy="0.32em" textAnchor="end" className="axis-label">{t.toFixed(1)}</text>
            </g>
          ))}
          {xticks.map((e) => (
            <text key={e} x={x(e)} y={H - M.bottom + 22} textAnchor="middle" className="axis-label">{e}</text>
          ))}
          <text x={(M.left + W - M.right) / 2} y={H - 4} textAnchor="middle" className="axis-title">Epoch</text>
          {series.map((s) => {
            const d = s.history.map((h, k) => `${k ? "L" : "M"}${x(h.epoch).toFixed(1)},${y(h.val_macro_f1).toFixed(1)}`).join("");
            const best = s.history.find((h) => h.epoch === s.best_epoch)!;
            const last = s.history[s.history.length - 1];
            return (
              <g key={s.arch}>
                <path d={d} fill="none" stroke={s.color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
                <circle cx={x(best.epoch)} cy={y(best.val_macro_f1)} r={5} fill={tokens.panel} stroke={s.color} strokeWidth={2} />
                <text x={x(last.epoch) + 10} y={y(last.val_macro_f1)} dy="0.32em" className="direct-label" fill={tokens.text}>
                  {s.short} · best {s.val_macro_f1.toFixed(3)}
                </text>
              </g>
            );
          })}
          {hover !== null && (
            <g pointerEvents="none">
              <line x1={x(hover)} x2={x(hover)} y1={M.top} y2={H - M.bottom} stroke={tokens.text3} strokeDasharray="3 3" />
              {series.map((s) => {
                const h = s.history.find((r) => r.epoch === hover);
                return h ? <circle key={s.arch} cx={x(h.epoch)} cy={y(h.val_macro_f1)} r={4.5} fill={s.color} stroke={tokens.panel} strokeWidth={2} /> : null;
              })}
            </g>
          )}
          <rect
            x={M.left}
            y={M.top}
            width={W - M.left - M.right}
            height={H - M.top - M.bottom}
            fill="transparent"
            onMouseMove={onMove}
            onMouseLeave={() => setHover(null)}
          />
        </svg>
        {hover !== null && (
          <div className="tooltip" style={{ left: `${(x(hover) / W) * 100}%`, top: 0, transform: `translate(${x(hover) > W * 0.6 ? "calc(-100% - 12px)" : "12px"}, 0)` }}>
            <div><strong>Epoch {hover}</strong></div>
            {series.map((s) => {
              const h = s.history.find((r) => r.epoch === hover);
              return (
                <div key={s.arch} className="tooltip-row">
                  <span className="swatch" style={{ background: s.color }} />
                  <span>{s.short}</span>
                  <span className="num">{h ? h.val_macro_f1.toFixed(3) : "—"}</span>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
