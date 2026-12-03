/**
 * Deterministic point cloud for a side view of the cerebrum.
 *
 * Shape: each hemisphere is a union of overlapping ellipsoid "lobes" (frontal, parietal, occipital, temporal).
 * Points are sampled on each lobe surface and kept only where they are not inside another lobe, which gives a
 * rounded, slightly lumpy outline with natural creases where lobes meet (e.g. the lateral fissure above the
 * temporal lobe, and the longitudinal fissure between hemispheres). Shallow folds come from ridged noise that
 * pushes thin bands of points inward and dims them.
 *
 * Coordinates while building: +x = front (frontal lobe), +y = up, +z = towards the viewer. The output is mirrored
 * in x so the frontal lobe faces left (towards the headline). Output is centred and scaled so the
 * brain is BRAIN_LENGTH units long.
 */

import { tokens } from "../theme/tokens";

export const BRAIN_LENGTH = 2.2;

export interface BrainCloud {
  count: number;
  positions: Float32Array; // xyz on the brain surface
  scatter: Float32Array; // xyz in [-1, 1]^3, the sparse "dispersed" field target
  colors: Float32Array; // rgb, already includes fold shading
  sizes: Float32Array; // per-point size multiplier
  seeds: Float32Array; // 0..1 per point, used for staggering
  height: number; // bounding-box height in output units
}

type Vec3 = [number, number, number];
interface Lobe {
  c: Vec3;
  r: Vec3;
}

// ---------- seeded helpers ----------
function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hash3(x: number, y: number, z: number): number {
  let h = (x * 374761393 + y * 668265263 + z * 1274126177) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}

const fade = (t: number) => t * t * t * (t * (t * 6 - 15) + 10);
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

/** Smooth 3D value noise in [0, 1]. */
function noise3(x: number, y: number, z: number): number {
  const xi = Math.floor(x), yi = Math.floor(y), zi = Math.floor(z);
  const xf = fade(x - xi), yf = fade(y - yi), zf = fade(z - zi);
  const c = (dx: number, dy: number, dz: number) => hash3(xi + dx, yi + dy, zi + dz);
  return lerp(
    lerp(lerp(c(0, 0, 0), c(1, 0, 0), xf), lerp(c(0, 1, 0), c(1, 1, 0), xf), yf),
    lerp(lerp(c(0, 0, 1), c(1, 0, 1), xf), lerp(c(0, 1, 1), c(1, 1, 1), xf), yf),
    zf,
  );
}

function fbm(x: number, y: number, z: number, octaves = 3): number {
  let sum = 0, amp = 0.5, freq = 1, norm = 0;
  for (let i = 0; i < octaves; i++) {
    sum += amp * noise3(x * freq, y * freq, z * freq);
    norm += amp;
    amp *= 0.5;
    freq *= 2.03;
  }
  return sum / norm;
}

const smoothstep = (e0: number, e1: number, x: number) => {
  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
  return t * t * (3 - 2 * t);
};

// ---------- anatomy ----------
function hemisphereLobes(side: 1 | -1): Lobe[] {
  const z = (v: number) => v * side;
  return [
    { c: [-0.02, 0.22, z(0.36)], r: [0.9, 0.52, 0.45] }, // main dorsal body (frontal + parietal)
    { c: [0.56, 0.14, z(0.35)], r: [0.46, 0.44, 0.41] }, // frontal pole (its underside rises in front of the temporal pole)
    { c: [0.22, 0.42, z(0.33)], r: [0.54, 0.34, 0.4] }, // superior frontal / precentral crown
    { c: [-0.38, 0.34, z(0.34)], r: [0.54, 0.4, 0.42] }, // parietal dome
    { c: [-0.74, -0.02, z(0.31)], r: [0.38, 0.38, 0.36] }, // occipital pole, lower and further back
    { c: [-0.42, -0.2, z(0.36)], r: [0.38, 0.26, 0.36] }, // occipito-temporal bridge (keeps the back underside rounded)
    { c: [-0.06, -0.42, z(0.42)], r: [0.56, 0.25, 0.33] }, // temporal lobe (hangs below the lateral fissure)
    { c: [0.36, -0.36, z(0.4)], r: [0.2, 0.2, 0.25] }, // temporal pole
  ];
}

const inside = (p: Vec3, l: Lobe) => {
  const dx = (p[0] - l.c[0]) / l.r[0];
  const dy = (p[1] - l.c[1]) / l.r[1];
  const dz = (p[2] - l.c[2]) / l.r[2];
  return dx * dx + dy * dy + dz * dz;
};

const surfaceArea = (r: Vec3) => {
  // Knud Thomsen approximation
  const p = 1.6075;
  const [a, b, c] = r;
  return 4 * Math.PI * Math.pow((Math.pow(a * b, p) + Math.pow(a * c, p) + Math.pow(b * c, p)) / 3, 1 / p);
};

// Palette from the shared theme: ivory base with gold and violet patches.
const OFF_WHITE: Vec3 = [...tokens.particle.ivory];
const GOLD: Vec3 = [...tokens.particle.gold];
const VIOLET: Vec3 = [...tokens.particle.violet];
const PALE_GOLD: Vec3 = [...tokens.particle.paleGold];

export function generateBrain(count: number, seed = 7): BrainCloud {
  const rand = mulberry32(seed);
  const lobes = [...hemisphereLobes(1), ...hemisphereLobes(-1)];
  const areas = lobes.map((l) => surfaceArea(l.r));
  const total = areas.reduce((a, b) => a + b, 0);
  const cdf: number[] = [];
  areas.reduce((acc, a, i) => ((cdf[i] = (acc + a) / total), acc + a), 0);

  const raw: number[] = [];
  const shade: number[] = [];
  const interiorFrac = 0.05;
  let guard = 0;

  while (raw.length / 3 < count && guard < count * 60) {
    guard++;
    const u = rand();
    const li = cdf.findIndex((v) => u <= v);
    const lobe = lobes[li];
    // uniform direction
    const zz = rand() * 2 - 1;
    const th = rand() * Math.PI * 2;
    const rr = Math.sqrt(1 - zz * zz);
    const d: Vec3 = [rr * Math.cos(th), rr * Math.sin(th), zz];
    const p: Vec3 = [lobe.c[0] + lobe.r[0] * d[0], lobe.c[1] + lobe.r[1] * d[1], lobe.c[2] + lobe.r[2] * d[2]];

    // union surface: reject points buried inside any other lobe
    let buried = false;
    for (let j = 0; j < lobes.length; j++) {
      if (j !== li && inside(p, lobes[j]) < 0.985) {
        buried = true;
        break;
      }
    }
    if (buried) continue;
    // flatten the very bottom a little (base of the brain)
    if (p[1] < -0.55 && rand() < 0.5) continue;

    // outward normal of the ellipsoid at p
    let nx = d[0] / lobe.r[0], ny = d[1] / lobe.r[1], nz = d[2] / lobe.r[2];
    const nl = Math.hypot(nx, ny, nz);
    nx /= nl; ny /= nl; nz /= nl;

    const side = p[2] >= 0 ? 1 : -1;
    // Medial wall (faces the other hemisphere) is hidden in a real brain: drop most of it.
    if (nz * side < -0.25 && p[1] < 0.35 && rand() < 0.92) continue;
    // Far hemisphere: thinner, so it does not muddy the side view.
    if (side < 0 && rand() < 0.45) continue;
    // Base of the brain is rarely seen from the side.
    if (ny < -0.6 && rand() < 0.6) continue;

    // Lateral (Sylvian) fissure: a groove rising from the temporal pole towards the parietal lobe,
    // separating the temporal lobe below from the frontal/parietal lobes above.
    const fissureY = -0.21 + (0.4 - p[0]) * 0.17;
    const fDist = Math.abs(p[1] - fissureY);
    const lateral = Math.abs(nz) > 0.35 && p[0] < 0.62 && p[0] > -0.55;
    const fissure = lateral ? 1 - smoothstep(0.02, 0.06, fDist) : 0;
    if (fissure > 0.6 && rand() < 0.85) continue;
    // Central sulcus: a slanted groove over the top, between frontal and parietal lobes.
    const cDist = Math.abs(p[0] - (-0.02 + (p[1] - 0.2) * 0.45));
    const central = p[1] > -0.05 ? 1 - smoothstep(0.012, 0.04, cDist) : 0;
    if (central > 0.6 && rand() < 0.75) continue;

    // irregular outline (low frequency) + shallow folds (ridged noise -> thin grooves with fewer, dimmer points)
    const lump = (fbm(p[0] * 1.6 + 11, p[1] * 1.6, p[2] * 1.6, 2) - 0.5) * 0.08;
    const n = fbm(p[0] * 6.2, p[1] * 4.4 + 5, p[2] * 5.4, 3);
    const ridge = 1 - Math.abs(n * 2 - 1); // 1 on the noise mid-line -> sulcus
    const groove = Math.max(smoothstep(0.84, 0.96, ridge), fissure, central);
    if (groove > 0.7 && rand() < 0.6) continue;
    const disp = lump - groove * 0.045;

    // a few points slightly inside the volume for depth
    const depth = rand() < interiorFrac ? -(0.05 + rand() * 0.25) : 0;

    raw.push(p[0] + nx * (disp + depth), p[1] + ny * (disp + depth), p[2] + nz * (disp + depth));
    shade.push((1 - groove * 0.55) * (depth < 0 ? 0.55 : 1));
  }

  const n = raw.length / 3;
  // centre and scale
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < n; i++) {
    const x = raw[i * 3], y = raw[i * 3 + 1], z = raw[i * 3 + 2];
    minX = Math.min(minX, x); maxX = Math.max(maxX, x);
    minY = Math.min(minY, y); maxY = Math.max(maxY, y);
    minZ = Math.min(minZ, z); maxZ = Math.max(maxZ, z);
  }
  const s = BRAIN_LENGTH / (maxX - minX);
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2, cz = (minZ + maxZ) / 2;

  const positions = new Float32Array(n * 3);
  const scatter = new Float32Array(n * 3);
  const colors = new Float32Array(n * 3);
  const sizes = new Float32Array(n);
  const seeds = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const x = -(raw[i * 3] - cx) * s, y = (raw[i * 3 + 1] - cy) * s, z = (raw[i * 3 + 2] - cz) * s;
    positions.set([x, y, z], i * 3);
    scatter.set([rand() * 2 - 1, rand() * 2 - 1, rand() * 2 - 1], i * 3);

    // concentrated colour patches: three independent low-frequency fields, one per hue
    const g = fbm(x * 1.7 + 31, y * 1.7, z * 1.7, 2);
    const v = fbm(x * 1.7 - 17, y * 1.7 + 9, z * 1.7, 2) + 0.02; // nudge violet so all three hues appear
    const t = fbm(x * 1.7 + 3, y * 1.7 - 23, z * 1.7 + 7, 2) - 0.03; // pale gold highlights: a little rarer
    const best = Math.max(g, v, t);
    const strength = smoothstep(0.645, 0.71, best) * (rand() < 0.85 ? 1 : 0);
    const hue = best === g ? GOLD : best === v ? VIOLET : PALE_GOLD;
    const jitter = 0.92 + rand() * 0.08;
    const sh = shade[i] * jitter;
    for (let k = 0; k < 3; k++) colors[i * 3 + k] = lerp(OFF_WHITE[k], hue[k], strength) * sh;

    sizes[i] = 0.65 + Math.pow(rand(), 2.2) * 1.1;
    seeds[i] = rand();
  }

  return { count: n, positions, scatter, colors, sizes, seeds, height: (maxY - minY) * s };
}
