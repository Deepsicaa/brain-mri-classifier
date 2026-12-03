import { useEffect, useState } from "react";
import type { Score } from "../api";

/**
 * All four model scores with labels; the leading score is highlighted in violet and tagged in text.
 * Bars grow from zero to their actual values when a new result mounts (instant under reduced motion).
 */
export function ScoreBars({ scores }: { scores: Score[] }) {
  const top = Math.max(...scores.map((s) => s.score));
  const [grown, setGrown] = useState(false);
  useEffect(() => {
    const id = requestAnimationFrame(() => requestAnimationFrame(() => setGrown(true)));
    return () => cancelAnimationFrame(id);
  }, []);
  return (
    <ul className="scores" aria-label="Model scores for each dataset label">
      {scores.map((s) => {
        const lead = s.score === top;
        const pct = (s.score * 100).toFixed(1);
        return (
          <li key={s.label} className={lead ? "score-lead" : undefined}>
            <div className="score-head">
              <span className="score-name">
                {s.display}
                {lead && <span className="lead-tag">Highest</span>}
              </span>
              <span className="score-value">{pct}%</span>
            </div>
            <div className="score-track" role="meter" aria-label={`${s.display} score`} aria-valuemin={0} aria-valuemax={100} aria-valuenow={Number(pct)} aria-valuetext={`${pct}%`}>
              <div className="score-fill" style={{ width: grown ? `${Math.max(s.score * 100, 0.6)}%` : "0%" }} />
            </div>
          </li>
        );
      })}
    </ul>
  );
}
