/**
 * Scroll progress for the landing sequence. Everything is a pure function of window.scrollY and the section
 * offsets, so scrolling back reverses the sequence exactly.
 *
 *   t1: 0 -> 1  hero  -> "What does the model see?"  (brain grows and moves to the left edge)
 *   t2: 0 -> 1  story -> demo entry                  (brain disperses into a sparse, dim field)
 */
export interface ScrollProgress {
  t1: number;
  t2: number;
  heroOpacity: number;
  storyOpacity: number;
  demoOpacity: number;
}

const clamp01 = (v: number) => Math.min(1, Math.max(0, v));

interface Metrics {
  vh: number;
  demoTop: number;
}

let metrics: Metrics = { vh: 1, demoTop: 1 };

export function measureSections() {
  const vh = window.innerHeight;
  const demo = document.getElementById("demo");
  const demoTop = demo ? demo.getBoundingClientRect().top + window.scrollY : vh * 3;
  metrics = { vh, demoTop };
}

export function readProgress(scrollY = window.scrollY): ScrollProgress {
  const { vh, demoTop } = metrics;
  const t1 = clamp01(scrollY / (vh * 0.9));
  const t2 = clamp01((scrollY - (demoTop - vh)) / (vh * 0.85));
  return {
    t1,
    t2,
    // The headline is fully faded before the brain starts sliding under it (see BrainScene.pose)...
    heroOpacity: 1 - clamp01((t1 - 0.02) / 0.3),
    // ...and the story heading only fades in once the brain has mostly moved past it.
    storyOpacity: clamp01((t1 - 0.68) / 0.27) * (1 - clamp01(t2 * 2)),
    demoOpacity: clamp01((t2 - 0.3) / 0.5),
  };
}

let last = "";
/** Mirror progress into CSS custom properties so text fades stay in lock-step with the canvas. */
export function writeCssVars(p: ScrollProgress) {
  const key = `${p.heroOpacity.toFixed(3)}|${p.storyOpacity.toFixed(3)}|${p.demoOpacity.toFixed(3)}|${p.t1.toFixed(3)}`;
  if (key === last) return;
  last = key;
  const s = document.documentElement.style;
  s.setProperty("--hero-o", p.heroOpacity.toFixed(3));
  s.setProperty("--story-o", p.storyOpacity.toFixed(3));
  s.setProperty("--demo-o", p.demoOpacity.toFixed(3));
  s.setProperty("--t1", p.t1.toFixed(3));
}
