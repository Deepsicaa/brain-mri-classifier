import * as THREE from "three";
import { BRAIN_LENGTH, type BrainCloud } from "./generateBrain";
import { measureSections, readProgress, writeCssVars } from "./scroll";
import { tokens } from "../theme/tokens";

const vertexShader = /* glsl */ `
  attribute vec3 aScatter;
  attribute vec3 aColor;
  attribute float aSize;
  attribute float aSeed;

  uniform float uTime;
  uniform float uDisperse;
  uniform float uDim;
  uniform float uSize;
  uniform float uPixelRatio;
  uniform vec3 uScatterExtent;

  varying vec3 vColor;
  varying float vAlpha;

  void main() {
    // Staggered per-point progress so the dispersal ripples rather than moving as one block.
    float d = clamp(uDisperse * 1.5 - aSeed * 0.5, 0.0, 1.0);
    d = d * d * (3.0 - 2.0 * d);

    vec3 scattered = aScatter * uScatterExtent;
    vec3 pos = mix(position, scattered, d);
    // gentle drift: barely visible on the brain, a slow float once dispersed
    float w = uTime * 0.35 + aSeed * 6.2831;
    pos += vec3(sin(w), cos(w * 1.3), sin(w * 0.7)) * (0.004 + d * 0.05);

    vec4 world = modelMatrix * vec4(pos, 1.0);
    vec4 mv = viewMatrix * world;
    gl_Position = projectionMatrix * mv;

    // Depth cue: points on the far side of the brain are dimmer and smaller.
    float scale = length(modelMatrix[0].xyz);
    float rel = (world.z - modelMatrix[3].z) / max(scale, 1e-4);
    float depth = smoothstep(-0.85, 0.75, rel);

    gl_PointSize = max(1.0, uSize * aSize * uPixelRatio * (0.75 + 0.35 * depth) * (6.5 / -mv.z));

    // Sparse field: about half of the points fade out completely while dispersing.
    float keep = mix(1.0, step(0.55, aSeed), d);
    // Strong falloff so the near face (folds, fissure) dominates over the far hemisphere showing through.
    float face = 0.1 + 0.9 * pow(depth, 1.6);
    vAlpha = mix(face, 0.8, d) * uDim * keep * mix(1.0, 0.55, d);
    vColor = aColor;
  }
`;

const fragmentShader = /* glsl */ `
  varying vec3 vColor;
  varying float vAlpha;
  void main() {
    vec2 c = gl_PointCoord - 0.5;
    float r = length(c);
    if (r > 0.5) discard;
    float edge = smoothstep(0.5, 0.28, r);
    gl_FragColor = vec4(vColor, vAlpha * edge);
  }
`;

const BG = new THREE.Color(tokens.bg);
const FOV = 35;
const CAM_Z = 7;

interface Pose {
  x: number;
  y: number;
  scale: number;
  dim: number;
  disperse: number;
}

const ease = (t: number) => t * t * (3 - 2 * t);
const mix = (a: number, b: number, t: number) => a + (b - a) * t;

export class BrainScene {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(FOV, 1, 0.1, 100);
  private holder = new THREE.Group(); // position + scale (scroll)
  private spinner = new THREE.Group(); // rotation (time + pointer)
  private material: THREE.ShaderMaterial;
  private geometry: THREE.BufferGeometry;
  private raf = 0;
  private clock = new THREE.Clock();
  private visW = 1;
  private visH = 1;
  private current: Pose | null = null;
  private pointer = { x: 0, y: 0, tx: 0, ty: 0 };
  private brainHeight: number;
  private disposed = false;

  constructor(canvas: HTMLCanvasElement, cloud: BrainCloud) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: false, powerPreference: "high-performance" });
    this.renderer.setClearColor(BG, 1);
    this.camera.position.set(0, 0, CAM_Z);
    this.brainHeight = cloud.height;

    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(cloud.positions, 3));
    g.setAttribute("aScatter", new THREE.BufferAttribute(cloud.scatter, 3));
    g.setAttribute("aColor", new THREE.BufferAttribute(cloud.colors, 3));
    g.setAttribute("aSize", new THREE.BufferAttribute(cloud.sizes, 1));
    g.setAttribute("aSeed", new THREE.BufferAttribute(cloud.seeds, 1));
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 100); // never frustum-cull while dispersed
    this.geometry = g;

    this.material = new THREE.ShaderMaterial({
      vertexShader,
      fragmentShader,
      transparent: true,
      depthWrite: false,
      depthTest: false,
      blending: THREE.NormalBlending,
      uniforms: {
        uTime: { value: 0 },
        uDisperse: { value: 0 },
        uDim: { value: 1 },
        uSize: { value: 2.3 },
        uPixelRatio: { value: 1 },
        uScatterExtent: { value: new THREE.Vector3(1, 1, 1) },
      },
    });

    const points = new THREE.Points(g, this.material);
    this.spinner.add(points);
    this.holder.add(this.spinner);
    this.scene.add(this.holder);

    window.addEventListener("resize", this.onResize);
    window.addEventListener("pointermove", this.onPointer, { passive: true });
    window.addEventListener("scroll", this.onScroll, { passive: true });
    document.addEventListener("visibilitychange", this.onVisibility);
    // Pause rendering while the landing content is off screen (e.g. scrolled to the footer).
    const target = document.querySelector(".landing");
    if (target && "IntersectionObserver" in window) {
      this.observer = new IntersectionObserver(([e]) => {
        this.onScreen = e.isIntersecting;
        this.updateRunning();
      });
      this.observer.observe(target);
    }
    this.onResize();
    this.updateRunning();
  }

  private observer: IntersectionObserver | null = null;
  private onScreen = true;
  private running = false;

  private onVisibility = () => this.updateRunning();

  /** Run the render loop only while the page is visible and the landing content is on screen. */
  private updateRunning() {
    const should = !this.disposed && this.onScreen && document.visibilityState === "visible";
    if (should && !this.running) {
      this.running = true;
      this.clock.getDelta(); // don't jump after a pause
      this.loop();
    } else if (!should && this.running) {
      this.running = false;
      cancelAnimationFrame(this.raf);
    }
  }

  /** For tests / diagnostics. */
  get isRunning() {
    return this.running;
  }

  private onResize = () => {
    const w = window.innerWidth;
    const h = window.innerHeight;
    const pr = Math.min(window.devicePixelRatio || 1, 2);
    this.renderer.setPixelRatio(pr);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.visH = 2 * CAM_Z * Math.tan(THREE.MathUtils.degToRad(FOV / 2));
    this.visW = this.visH * this.camera.aspect;
    this.material.uniforms.uPixelRatio.value = pr;
    // slightly smaller points on small screens so individual points stay visible
    this.material.uniforms.uSize.value = w < 640 ? 2.0 : 2.5;
    measureSections();
    this.onScroll();
  };

  private onScroll = () => writeCssVars(readProgress());

  private onPointer = (e: PointerEvent) => {
    if (e.pointerType !== "mouse") return;
    this.pointer.tx = (e.clientX / window.innerWidth) * 2 - 1;
    this.pointer.ty = (e.clientY / window.innerHeight) * 2 - 1;
  };

  /** Brain pose for a given scroll progress and viewport. */
  private pose(t1: number, t2: number): Pose {
    const W = this.visW, H = this.visH;
    const wide = W / H >= 1.05 && window.innerWidth >= 860;
    const bh = this.brainHeight;
    let hero: Pose, story: Pose;
    if (wide) {
      // Hero: brain fills the right two-thirds, leaving the left third for the headline.
      const s0 = Math.min((W * 0.45) / BRAIN_LENGTH, (H * 0.62) / bh);
      hero = { x: W * 0.225, y: -H * 0.01, scale: s0, dim: 1, disperse: 0 };
      // Story: enlarged and pushed against the left edge, partially cropped.
      const s1 = Math.min(s0 * 1.8, (H * 1.2) / bh, (W * 0.9) / BRAIN_LENGTH);
      story = { x: -W * 0.5 + BRAIN_LENGTH * s1 * 0.06, y: 0, scale: s1, dim: 0.9, disperse: 0 };
    } else {
      // Narrow: headline stacked above, brain in the lower part of the screen.
      const s0 = Math.min((W * 0.92) / BRAIN_LENGTH, (H * 0.34) / bh);
      hero = { x: 0, y: -H * 0.25, scale: s0, dim: 1, disperse: 0 };
      const s1 = s0 * 1.7;
      story = { x: -W * 0.5 + BRAIN_LENGTH * s1 * 0.25, y: -H * 0.05, scale: s1, dim: 0.55, disperse: 0 };
    }
    // Hold the brain still until the hero headline has faded (heroOpacity reaches 0 at t1 = 0.32).
    const a = ease(Math.min(1, Math.max(0, (t1 - 0.3) / 0.7)));
    let p: Pose = {
      x: mix(hero.x, story.x, a),
      y: mix(hero.y, story.y, a),
      scale: mix(hero.scale, story.scale, a),
      dim: mix(hero.dim, story.dim, a),
      disperse: 0,
    };
    if (t2 > 0) {
      const b = ease(t2);
      const field = Math.max(W, H) / 3.2;
      p = {
        x: mix(p.x, 0, b),
        y: mix(p.y, 0, b),
        scale: mix(p.scale, field, b),
        dim: mix(p.dim, 0.42, b),
        disperse: t2,
      };
    }
    return p;
  }

  private loop = () => {
    if (this.disposed || !this.running) return;
    this.raf = requestAnimationFrame(this.loop);
    const dt = Math.min(this.clock.getDelta(), 0.05);
    const time = this.clock.elapsedTime;
    const prog = readProgress();
    const target = this.pose(prog.t1, prog.t2);

    // Light damping keeps motion smooth; it converges to the scroll-defined pose so reversing scroll reverses it.
    const k = this.current ? 1 - Math.pow(0.0008, dt) : 1;
    const c = (this.current ??= { ...target });
    c.x = mix(c.x, target.x, k);
    c.y = mix(c.y, target.y, k);
    c.scale = mix(c.scale, target.scale, k);
    c.dim = mix(c.dim, target.dim, k);
    c.disperse = mix(c.disperse, target.disperse, k);

    this.holder.position.set(c.x, c.y, 0);
    this.holder.scale.setScalar(c.scale);

    // Scatter field in local units so that, once dispersed, points cover the whole viewport.
    this.material.uniforms.uScatterExtent.value.set(
      (this.visW * 0.62) / c.scale,
      (this.visH * 0.62) / c.scale,
      2.2 / c.scale,
    );
    this.material.uniforms.uDisperse.value = c.disperse;
    this.material.uniforms.uDim.value = c.dim;
    this.material.uniforms.uTime.value = time;

    // Slow yaw oscillation keeps it reading as a side view; a little pitch and pointer parallax add depth.
    const pk = 1 - Math.pow(0.02, dt);
    this.pointer.x = mix(this.pointer.x, this.pointer.tx, pk);
    this.pointer.y = mix(this.pointer.y, this.pointer.ty, pk);
    this.spinner.rotation.y = -0.15 + Math.sin(time * 0.16) * 0.28 + this.pointer.x * 0.1;
    this.spinner.rotation.x = 0.1 + Math.sin(time * 0.11) * 0.05 + this.pointer.y * 0.06;
    this.spinner.rotation.z = -0.05;

    this.renderer.render(this.scene, this.camera);
  };

  dispose() {
    this.disposed = true;
    cancelAnimationFrame(this.raf);
    window.removeEventListener("resize", this.onResize);
    window.removeEventListener("pointermove", this.onPointer);
    window.removeEventListener("scroll", this.onScroll);
    document.removeEventListener("visibilitychange", this.onVisibility);
    this.observer?.disconnect();
    this.running = false;
    this.geometry.dispose();
    this.material.dispose();
    this.renderer.dispose();
  }
}
