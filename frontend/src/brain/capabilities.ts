export function supportsWebGL(): boolean {
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") || c.getContext("webgl"));
  } catch {
    return false;
  }
}

export function prefersReducedMotion(): boolean {
  return window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
}

/** Fewer particles on small or low-power devices. */
export function particleBudget(): number {
  const w = Math.min(window.innerWidth, window.screen?.width || window.innerWidth);
  const cores = navigator.hardwareConcurrency || 4;
  const memory = (navigator as Navigator & { deviceMemory?: number }).deviceMemory ?? 8;
  if (w < 640) return 7000;
  if (w < 1024 || cores <= 4 || memory <= 4) return 11000;
  return 18000;
}
