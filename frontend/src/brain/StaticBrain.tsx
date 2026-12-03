import { useEffect, useRef } from "react";
import { generateBrain } from "./generateBrain";

/**
 * Static silhouette for reduced-motion preferences or when WebGL is unavailable.
 * Draws the same point cloud once with Canvas 2D (fixed side-view angle, no animation).
 */
export function StaticBrain() {
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const cloud = generateBrain(window.innerWidth < 640 ? 6000 : 10000);
    const yaw = -0.15, pitch = 0.1;
    const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);

    const draw = () => {
      const rect = canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.max(1, Math.round(rect.width * dpr));
      canvas.height = Math.max(1, Math.round(rect.height * dpr));
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const scale = Math.min(canvas.width / 2.6, canvas.height / (cloud.height * 1.3));
      const ox = canvas.width / 2, oy = canvas.height / 2;
      const order = Array.from({ length: cloud.count }, (_, i) => i);
      const zs = new Float32Array(cloud.count);
      const xs = new Float32Array(cloud.count);
      const ys = new Float32Array(cloud.count);
      for (const i of order) {
        const x = cloud.positions[i * 3], y = cloud.positions[i * 3 + 1], z = cloud.positions[i * 3 + 2];
        const x1 = x * cy + z * sy, z1 = -x * sy + z * cy;
        const y2 = y * cp - z1 * sp, z2 = y * sp + z1 * cp;
        xs[i] = x1; ys[i] = y2; zs[i] = z2;
      }
      order.sort((a, b) => zs[a] - zs[b]);
      for (const i of order) {
        // same depth falloff as the WebGL shader, so the near face (folds, fissure) dominates
        const t = Math.min(1, Math.max(0, (zs[i] + 0.85) / 1.6));
        const depth = t * t * (3 - 2 * t);
        const a = 0.1 + 0.9 * Math.pow(depth, 1.6);
        const r = cloud.colors[i * 3] * 255, g = cloud.colors[i * 3 + 1] * 255, b = cloud.colors[i * 3 + 2] * 255;
        ctx.fillStyle = `rgba(${r | 0},${g | 0},${b | 0},${a.toFixed(3)})`;
        const s = (1.2 + cloud.sizes[i] * 1.0) * dpr * (0.75 + 0.35 * depth);
        ctx.beginPath();
        ctx.arc(ox + xs[i] * scale, oy - ys[i] * scale, s / 2, 0, Math.PI * 2);
        ctx.fill();
      }
    };
    // Redraw whenever the canvas box changes size (layout settling, rotation, window resize).
    const ro = new ResizeObserver(() => draw());
    ro.observe(canvas);
    return () => ro.disconnect();
  }, []);

  return <canvas ref={ref} className="static-brain" aria-hidden="true" />;
}
