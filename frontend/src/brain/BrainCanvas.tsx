import { useEffect, useRef } from "react";
import { BrainScene } from "./BrainScene";
import { generateBrain } from "./generateBrain";
import { particleBudget } from "./capabilities";

/** One fixed, full-viewport WebGL canvas that lives for the whole page. */
export function BrainCanvas({ onError }: { onError: () => void }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    if (!ref.current) return;
    let scene: BrainScene | undefined;
    try {
      scene = new BrainScene(ref.current, generateBrain(particleBudget()));
      (window as unknown as { __brainScene?: BrainScene }).__brainScene = scene; // diagnostics only
    } catch (e) {
      console.warn("WebGL brain unavailable, using static fallback", e);
      onError();
    }
    const canvas = ref.current;
    const lost = (e: Event) => {
      e.preventDefault();
      onError();
    };
    canvas.addEventListener("webglcontextlost", lost);
    return () => {
      canvas.removeEventListener("webglcontextlost", lost);
      scene?.dispose();
    };
  }, [onError]);
  return <canvas ref={ref} className="brain-canvas" aria-hidden="true" />;
}
