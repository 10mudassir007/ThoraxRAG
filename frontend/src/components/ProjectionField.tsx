import { useEffect, useRef, useState } from "react";
import * as THREE from "three";

/**
 * Vantage point cloud on a light "clinical paper" ground: 17 label axes as
 * measured points, radial dust along each axis, and three dotted orbital rings.
 * A sweep plane lifts the points it passes toward ink; points returned by a
 * search are lime and breathe slowly.
 *
 * Motion: a slow turn, orbiting rings, scroll-linked tilt and dolly, a sweep
 * every seven seconds, and a clear pointer-driven orbit across the hero.
 * The canvas pauses off screen and renders one still frame when the visitor
 * prefers reduced motion. Colours come from the CSS token block.
 */

const AXIS_COUNT = 17;
const POINTS_PER_AXIS = 206;
const FOUND_AXES = new Set([3, 11]);
const FOUND_TRAIL = 9;
const SWEEP_PERIOD_SECONDS = 7;
const TURN_RADIANS_PER_SECOND = 0.0785; // one revolution in about 80 s
const ROTATION_OFFSET = 0.55;
const STILL_FRAME_SECONDS = 0.38;
const CAMERA_Z = 8.2;
const RING_COUNT = 3;
const RING_POINTS = 96;
const SPOKE_STEPS = 16;
const MAX_DPR = 1.5;

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rand: () => number): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = rand();
  v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function tokenColor(name: string): THREE.Color {
  const raw = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const color = new THREE.Color();
  if (raw) color.setStyle(raw);
  return color;
}

interface CloudGeometry {
  geometry: THREE.BufferGeometry;
  ringGeometries: THREE.BufferGeometry[];
  material: THREE.ShaderMaterial;
  group: THREE.Group;
  rings: THREE.Points[];
}

interface PointBuffers {
  positions: number[];
  colors: number[];
  sizes: number[];
  founds: number[];
}

function makeBufferGeometry(buf: PointBuffers): THREE.BufferGeometry {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(buf.positions, 3));
  geometry.setAttribute("aColor", new THREE.Float32BufferAttribute(buf.colors, 3));
  geometry.setAttribute("aSize", new THREE.Float32BufferAttribute(buf.sizes, 1));
  geometry.setAttribute("aFound", new THREE.Float32BufferAttribute(buf.founds, 1));
  return geometry;
}

function buildCloud(): CloudGeometry {
  const rand = mulberry32(0x17c0ffee);
  const colorLo = tokenColor("--gl-point-lo");
  const colorMid = tokenColor("--gl-point-mid");
  const colorHi = tokenColor("--gl-point-hi");
  const accent = tokenColor("--gl-accent");
  const sweep = tokenColor("--gl-sweep");
  const scratch = new THREE.Color();

  const main: PointBuffers = { positions: [], colors: [], sizes: [], founds: [] };

  /* 17 roughly evenly spaced axes on the sphere (Fibonacci lattice). */
  const axes: THREE.Vector3[] = [];
  for (let i = 0; i < AXIS_COUNT; i += 1) {
    const y = 1 - (i / (AXIS_COUNT - 1)) * 2;
    const ring = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = i * Math.PI * (3 - Math.sqrt(5));
    axes.push(new THREE.Vector3(Math.cos(theta) * ring, y, Math.sin(theta) * ring).normalize());
  }

  const pushPoint = (
    buf: PointBuffers,
    x: number,
    y: number,
    z: number,
    color: THREE.Color,
    size: number,
    found: number,
  ) => {
    buf.positions.push(x, y, z);
    buf.colors.push(color.r, color.g, color.b);
    buf.sizes.push(size);
    buf.founds.push(found);
  };

  for (let i = 0; i < AXIS_COUNT; i += 1) {
    const dir = axes[i];
    const pole = Math.abs(dir.y) > 0.9 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0);
    const tangentA = new THREE.Vector3().crossVectors(dir, pole).normalize();
    const tangentB = new THREE.Vector3().crossVectors(dir, tangentA).normalize();
    const foundAxis = FOUND_AXES.has(i);
    const base = 0.5 + rand() * 0.5;

    /* Faint radial filament from the origin out to the axis base. */
    for (let s = 0; s < SPOKE_STEPS; s += 1) {
      const along = 0.12 + (s / SPOKE_STEPS) * (base - 0.12);
      const jitter = 0.018 + along * 0.015;
      scratch.copy(colorLo).lerp(colorMid, 0.35);
      pushPoint(
        main,
        dir.x * along + (rand() - 0.5) * jitter,
        dir.y * along + (rand() - 0.5) * jitter,
        dir.z * along + (rand() - 0.5) * jitter,
        scratch,
        0.26 + rand() * 0.24,
        0,
      );
    }

    for (let j = 0; j < POINTS_PER_AXIS; j += 1) {
      const along = base + Math.pow(rand(), 0.85) * 1.35;
      const scatter = 0.03 + (along - base) * 0.13 + (rand() < 0.07 ? 0.17 : 0);
      const a = gaussian(rand) * scatter;
      const b = gaussian(rand) * scatter;
      const x = dir.x * along + tangentA.x * a + tangentB.x * b;
      const y = dir.y * along + tangentA.y * a + tangentB.y * b;
      const z = dir.z * along + tangentA.z * a + tangentB.z * b;

      const isFound = foundAxis && j >= POINTS_PER_AXIS - FOUND_TRAIL;
      if (isFound) {
        pushPoint(main, x, y, z, accent, 0.82 + rand() * 0.22, 1);
        continue;
      }

      /* Colour by height, --gl-point-lo → --gl-point-mid → --gl-point-hi. */
      const h = THREE.MathUtils.clamp((y + 1.9) / 3.8, 0, 1);
      if (h < 0.5) scratch.copy(colorLo).lerp(colorMid, h * 2);
      else scratch.copy(colorMid).lerp(colorHi, (h - 0.5) * 2);
      const shade = 0.72 + rand() * 0.42;
      scratch.multiplyScalar(shade);
      pushPoint(main, x, y, z, scratch, 0.5 + rand() * 0.5, 0);
    }

    /* Each axis carries one measured anchor at its tip; two are lime finds. */
    const tip = base + 1.35;
    pushPoint(
      main,
      dir.x * tip,
      dir.y * tip,
      dir.z * tip,
      foundAxis ? accent : colorHi,
      foundAxis ? 1.95 : 1.25,
      foundAxis ? 1 : 0,
    );
  }

  const geometry = makeBufferGeometry(main);

  const material = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    depthTest: true,
    blending: THREE.NormalBlending,
    uniforms: {
      uTime: { value: STILL_FRAME_SECONDS },
      uPixelRatio: { value: 1 },
      uSweepColor: { value: sweep },
      uAccent: { value: accent },
    },
    vertexShader: /* glsl */ `
      attribute vec3 aColor;
      attribute float aSize;
      attribute float aFound;

      uniform float uTime;
      uniform float uPixelRatio;
      uniform vec3 uSweepColor;
      uniform vec3 uAccent;

      varying vec3 vColor;
      varying float vAlpha;

      void main() {
        vec4 world = modelMatrix * vec4(position, 1.0);
        float sweepX = sin(uTime * (6.2831853 / ${SWEEP_PERIOD_SECONDS.toFixed(1)})) * 2.7;
        float lift = smoothstep(0.6, 0.0, abs(world.x - sweepX));
        float pulse = 0.5 + 0.5 * sin(uTime * 2.6 + position.x * 3.1 + position.y * 4.3);

        vec4 mvPosition = viewMatrix * world;
        gl_Position = projectionMatrix * mvPosition;

        float dist = max(1.0, -mvPosition.z);
        float size = aSize * (1.0 + aFound * 0.3 * pulse);
        gl_PointSize = size * uPixelRatio * (58.0 / dist) * mix(1.0, 1.22, lift);

        vec3 base = aColor;
        float depthFade = clamp(1.35 - (dist - 5.2) * 0.2, 0.3, 1.0);
        if (aFound > 0.5) {
          base = uAccent;
          vAlpha = min(1.0, depthFade * (0.78 + 0.3 * pulse));
        } else {
          base = mix(base, uSweepColor, lift * 0.85);
          vAlpha = depthFade * mix(0.74, 1.0, lift);
        }
        vColor = base;
      }
    `,
    fragmentShader: /* glsl */ `
      varying vec3 vColor;
      varying float vAlpha;

      void main() {
        vec2 coord = gl_PointCoord - 0.5;
        float d = length(coord);
        if (d > 0.5) discard;
        float alpha = smoothstep(0.5, 0.26, d) * vAlpha;
        gl_FragColor = vec4(vColor, alpha);
        #include <colorspace_fragment>
      }
    `,
  });

  const points = new THREE.Points(geometry, material);
  const group = new THREE.Group();
  group.add(points);

  /* Three tilted dotted rings orbiting the constellation. */
  const ringGeometries: THREE.BufferGeometry[] = [];
  const rings: THREE.Points[] = [];
  const scratchA = new THREE.Vector3();
  for (let r = 0; r < RING_COUNT; r += 1) {
    const buf: PointBuffers = { positions: [], colors: [], sizes: [], founds: [] };
    const radius = 1.55 + r * 0.52;
    const tiltX = 0.72 + r * 0.46;
    const tiltZ = 0.18 + r * 0.34;
    const euler = new THREE.Euler(tiltX, r * 0.8, tiltZ);
    for (let i = 0; i < RING_POINTS; i += 1) {
      const angle = (i / RING_POINTS) * Math.PI * 2;
      scratchA.set(Math.cos(angle) * radius, 0, Math.sin(angle) * radius).applyEuler(euler);
      const marker = i % 44 === 0;
      if (marker) scratch.copy(accent);
      else scratch.copy(colorMid).lerp(colorLo, (Math.sin(angle) + 1) * 0.32);
      pushPoint(
        buf,
        scratchA.x,
        scratchA.y,
        scratchA.z,
        scratch,
        marker ? 0.86 : 0.28 + rand() * 0.26,
        marker ? 1 : 0,
      );
    }
    const ringGeometry = makeBufferGeometry(buf);
    const ring = new THREE.Points(ringGeometry, material);
    ringGeometries.push(ringGeometry);
    rings.push(ring);
    group.add(ring);
  }

  return { geometry, ringGeometries, material, group, rings };
}

export function ProjectionField() {
  const hostRef = useRef<HTMLDivElement>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: "high-performance",
      });
    } catch {
      setFailed(true);
      return;
    }

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(34, 1, 0.1, 50);
    camera.position.set(0, 0, CAMERA_Z);
    camera.lookAt(0, 0, 0);

    const cloud = buildCloud();
    scene.add(cloud.group);

    renderer.setClearColor(0x000000, 0);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, MAX_DPR));
    host.appendChild(renderer.domElement);

    const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    let reduced = motionQuery.matches;
    let visible = true;
    let active = false;
    let rafId = 0;
    let lastTimestamp = 0;
    let elapsed = STILL_FRAME_SECONDS;
    let pointerX = 0;
    let pointerY = 0;
    let targetPointerX = 0;
    let targetPointerY = 0;

    const sizeToHost = () => {
      const width = Math.max(1, host.clientWidth);
      const height = Math.max(1, host.clientHeight);
      const dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
      renderer.setPixelRatio(dpr);
      renderer.setSize(width, height, false);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      const uniforms = cloud.material.uniforms as {
        uPixelRatio: { value: number };
      };
      uniforms.uPixelRatio.value = dpr;
    };

    const scrollProgress = () => {
      if (reduced) return 0;
      const max = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      return THREE.MathUtils.clamp(window.scrollY / max, 0, 1);
    };

    const draw = () => {
      const t = elapsed;
      const scroll = scrollProgress();
      cloud.group.rotation.y =
        ROTATION_OFFSET + t * TURN_RADIANS_PER_SECOND + scroll * 1.6 + pointerX * 0.55;
      cloud.group.rotation.x =
        0.16 + Math.sin(t * 0.11) * 0.04 + scroll * 0.45 + pointerY * 0.34;
      cloud.rings.forEach((ring, index) => {
        const direction = index % 2 === 0 ? 1 : -1;
        ring.rotation.y = t * 0.12 * direction + index * 1.1;
        ring.rotation.x = t * 0.07 * direction + Math.sin(t * 0.2 + index) * 0.16;
        ring.rotation.z = t * 0.05 * (index + 1) * direction;
      });
      cloud.material.uniforms.uTime.value = t;
      camera.position.x = pointerX * 1.15 + Math.sin(t * 0.21) * 0.05;
      camera.position.y = -pointerY * 0.78 + Math.cos(t * 0.17) * 0.035;
      camera.position.z = CAMERA_Z - scroll * 1.5;
      camera.lookAt(0, 0, 0);
      renderer.render(scene, camera);
    };

    const tick = (now: number) => {
      if (!active) return;
      if (lastTimestamp === 0) lastTimestamp = now;
      const delta = Math.min(0.05, (now - lastTimestamp) / 1000);
      lastTimestamp = now;
      elapsed += delta;
      pointerX += (targetPointerX - pointerX) * 0.085;
      pointerY += (targetPointerY - pointerY) * 0.085;
      draw();
      rafId = window.requestAnimationFrame(tick);
    };

    const start = () => {
      if (active || reduced || !visible || document.hidden) return;
      active = true;
      lastTimestamp = 0;
      rafId = window.requestAnimationFrame(tick);
    };

    const stop = () => {
      active = false;
      window.cancelAnimationFrame(rafId);
    };

    const renderStillFrame = () => {
      elapsed = STILL_FRAME_SECONDS;
      pointerX = 0;
      pointerY = 0;
      targetPointerX = 0;
      targetPointerY = 0;
      draw();
    };

    sizeToHost();
    if (reduced) renderStillFrame();
    else start();

    const resizeObserver = new ResizeObserver(() => {
      sizeToHost();
      if (reduced || !active) draw();
    });
    resizeObserver.observe(host);

    const intersectionObserver = new IntersectionObserver(
      (entries) => {
        visible = entries.some((entry) => entry.isIntersecting);
        if (visible && !reduced) start();
        else stop();
      },
      { threshold: 0.02 },
    );
    intersectionObserver.observe(host);

    const heroElement = host.closest(".hero") as HTMLElement | null;
    const onPointerMove = (event: PointerEvent) => {
      if (reduced || event.pointerType === "touch") return;
      const bounds = heroElement ?? host;
      const rect = bounds.getBoundingClientRect();
      if (rect.width === 0 || rect.height === 0) return;
      const nx = (event.clientX - rect.left) / rect.width - 0.5;
      const ny = (event.clientY - rect.top) / rect.height - 0.5;
      targetPointerX = THREE.MathUtils.clamp(nx * 2, -1, 1);
      targetPointerY = THREE.MathUtils.clamp(ny * 2, -1, 1);
    };

    const onPointerLeave = () => {
      targetPointerX = 0;
      targetPointerY = 0;
    };

    const onVisibilityChange = () => {
      if (document.hidden) stop();
      else if (!reduced) start();
    };

    const onMotionChange = (event: MediaQueryListEvent) => {
      reduced = event.matches;
      if (reduced) {
        stop();
        renderStillFrame();
      } else {
        start();
      }
    };

    window.addEventListener("pointermove", onPointerMove, { passive: true });
    document.documentElement.addEventListener("pointerleave", onPointerLeave);
    window.addEventListener("blur", onPointerLeave);
    document.addEventListener("visibilitychange", onVisibilityChange);
    motionQuery.addEventListener("change", onMotionChange);

    return () => {
      stop();
      resizeObserver.disconnect();
      intersectionObserver.disconnect();
      window.removeEventListener("pointermove", onPointerMove);
      document.documentElement.removeEventListener("pointerleave", onPointerLeave);
      window.removeEventListener("blur", onPointerLeave);
      document.removeEventListener("visibilitychange", onVisibilityChange);
      motionQuery.removeEventListener("change", onMotionChange);
      cloud.geometry.dispose();
      cloud.ringGeometries.forEach((geometry) => geometry.dispose());
      cloud.material.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === host) host.removeChild(renderer.domElement);
    };
  }, []);

  if (failed) {
    return <div className="stage__fallback" aria-hidden="true" />;
  }
  return <div ref={hostRef} className="stage__canvas" aria-hidden="true" />;
}
