import { useEffect, useRef, useState } from "react";
import * as THREE from "three";

/**
 * Full-viewport Three.js atmosphere behind the page: a slow constellation of
 * drifting points, 17 spoke directions echoing the projection index, and three
 * dotted orbital rings. It reacts to pointer tilt and scroll, pauses when the
 * tab is hidden, and renders a single still frame under reduced motion.
 * Colours are read from the CSS token block.
 */

const DRIFT_POINTS = 480;
const SPOKE_COUNT = 17;
const SPOKE_STEPS = 12;
const RING_COUNT = 3;
const RING_POINTS = 96;
const MAX_DPR = 1;
const STILL_FRAME_SECONDS = 3.2;
const CAMERA_Z = 10.6;

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function tokenColor(name: string): THREE.Color {
  const raw = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const color = new THREE.Color();
  if (raw) color.setStyle(raw);
  return color;
}

function createMaterial(): THREE.ShaderMaterial {
  return new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    depthTest: true,
    blending: THREE.NormalBlending,
    uniforms: {
      uTime: { value: STILL_FRAME_SECONDS },
      uPixelRatio: { value: 1 },
      uOpacity: { value: 0.72 },
    },
    vertexShader: /* glsl */ `
      attribute vec3 aColor;
      attribute float aSize;
      attribute float aPhase;

      uniform float uTime;
      uniform float uPixelRatio;
      uniform float uOpacity;

      varying vec3 vColor;
      varying float vAlpha;

      void main() {
        vec3 p = position;
        p.x += sin(uTime * 0.16 + aPhase) * 0.26;
        p.y += cos(uTime * 0.13 + aPhase * 1.7) * 0.3;

        vec4 mvPosition = modelViewMatrix * vec4(p, 1.0);
        gl_Position = projectionMatrix * mvPosition;

        float dist = max(1.0, -mvPosition.z);
        float twinkle = 0.55 + 0.45 * sin(uTime * 0.75 + aPhase * 2.3);
        gl_PointSize = aSize * uPixelRatio * (46.0 / dist) * (0.85 + 0.25 * twinkle);

        float depth = clamp(1.5 - (dist - 6.0) * 0.1, 0.25, 1.0);
        vColor = aColor;
        vAlpha = depth * (0.45 + 0.4 * twinkle) * uOpacity;
      }
    `,
    fragmentShader: /* glsl */ `
      varying vec3 vColor;
      varying float vAlpha;

      void main() {
        vec2 coord = gl_PointCoord - 0.5;
        float d = length(coord);
        if (d > 0.5) discard;
        float alpha = smoothstep(0.5, 0.18, d) * vAlpha;
        gl_FragColor = vec4(vColor, alpha);
        #include <colorspace_fragment>
      }
    `,
  });
}

interface Buffers {
  positions: number[];
  colors: number[];
  sizes: number[];
  phases: number[];
}

function makeGeometry(buffers: Buffers): THREE.BufferGeometry {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(buffers.positions, 3));
  geometry.setAttribute("aColor", new THREE.Float32BufferAttribute(buffers.colors, 3));
  geometry.setAttribute("aSize", new THREE.Float32BufferAttribute(buffers.sizes, 1));
  geometry.setAttribute("aPhase", new THREE.Float32BufferAttribute(buffers.phases, 1));
  return geometry;
}

function buildField(ambient: THREE.Color, lo: THREE.Color, mid: THREE.Color, accent: THREE.Color) {
  const rand = mulberry32(0xa113f1e1d);
  const scratch = new THREE.Color();
  const main: Buffers = { positions: [], colors: [], sizes: [], phases: [] };

  const push = (buf: Buffers, x: number, y: number, z: number, color: THREE.Color, size: number, phase: number) => {
    buf.positions.push(x, y, z);
    buf.colors.push(color.r, color.g, color.b);
    buf.sizes.push(size);
    buf.phases.push(phase);
  };

  /* Drifting dust across the viewport volume. */
  for (let i = 0; i < DRIFT_POINTS; i += 1) {
    const x = (rand() - 0.5) * 21;
    const y = (rand() - 0.5) * 17;
    const z = -6 + rand() * 8.5;
    const pick = rand();
    if (pick < 0.06) scratch.copy(accent);
    else if (pick < 0.46) scratch.copy(ambient);
    else scratch.copy(lo);
    const shade = 0.82 + rand() * 0.32;
    scratch.multiplyScalar(shade);
    push(main, x, y, z, scratch, 0.36 + rand() * 0.86, rand() * Math.PI * 2);
  }

  /* 17 spoke directions fanning out from the centre. */
  for (let s = 0; s < SPOKE_COUNT; s += 1) {
    const y = 1 - (s / (SPOKE_COUNT - 1)) * 2;
    const ring = Math.sqrt(Math.max(0, 1 - y * y));
    const theta = s * Math.PI * (3 - Math.sqrt(5));
    const dir = new THREE.Vector3(Math.cos(theta) * ring, y, Math.sin(theta) * ring).normalize();
    for (let j = 0; j < SPOKE_STEPS; j += 1) {
      const along = 1.2 + (j / SPOKE_STEPS) * 4.4 + rand() * 0.25;
      const jitter = 0.09;
      scratch.copy(mid).lerp(ambient, rand());
      push(
        main,
        dir.x * along + (rand() - 0.5) * jitter,
        dir.y * along + (rand() - 0.5) * jitter,
        dir.z * along + (rand() - 0.5) * jitter,
        scratch,
        0.34 + rand() * 0.5,
        rand() * Math.PI * 2,
      );
    }
  }

  const mainGeometry = makeGeometry(main);

  /* Three tilted dotted rings orbiting the centre. */
  const ringGeometries: THREE.BufferGeometry[] = [];
  for (let r = 0; r < RING_COUNT; r += 1) {
    const buf: Buffers = { positions: [], colors: [], sizes: [], phases: [] };
    const radius = 3.25 + r * 0.78;
    const tiltX = 1.05 + r * 0.34;
    const tiltZ = 0.24 + r * 0.36;
    const euler = new THREE.Euler(tiltX, r * 0.8, tiltZ);
    for (let i = 0; i < RING_POINTS; i += 1) {
      const angle = (i / RING_POINTS) * Math.PI * 2 + r * 0.5;
      const point = new THREE.Vector3(Math.cos(angle) * radius, 0, Math.sin(angle) * radius);
      point.applyEuler(euler);
      const found = i % 37 === 0;
      if (found) scratch.copy(accent);
      else scratch.copy(mid).lerp(lo, (Math.sin(angle) + 1) * 0.35);
      push(
        buf,
        point.x,
        point.y,
        point.z,
        scratch,
        found ? 0.72 : 0.28 + rand() * 0.24,
        i * 0.21 + r * 1.3,
      );
    }
    ringGeometries.push(makeGeometry(buf));
  }

  return { mainGeometry, ringGeometries };
}

export function AmbientField() {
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
    const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 60);
    camera.position.set(0, 0, CAMERA_Z);
    camera.lookAt(0, 0, 0);

    const ambient = tokenColor("--gl-ambient");
    const lo = tokenColor("--gl-point-lo");
    const mid = tokenColor("--gl-point-mid");
    const accent = tokenColor("--gl-accent");

    const material = createMaterial();
    const { mainGeometry, ringGeometries } = buildField(ambient, lo, mid, accent);
    const mainPoints = new THREE.Points(mainGeometry, material);
    const group = new THREE.Group();
    group.add(mainPoints);

    const rings: THREE.Points[] = ringGeometries.map((geometry) => {
      const points = new THREE.Points(geometry, material);
      group.add(points);
      return points;
    });
    scene.add(group);

    renderer.setClearColor(0x000000, 0);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, MAX_DPR));
    host.appendChild(renderer.domElement);

    const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    let reduced = motionQuery.matches;
    let active = false;
    let rafId = 0;
    let lastTimestamp = 0;
    let elapsed = STILL_FRAME_SECONDS;
    let tiltX = 0;
    let tiltY = 0;
    let targetTiltX = 0;
    let targetTiltY = 0;

    const sizeToViewport = () => {
      const width = Math.max(1, window.innerWidth);
      const height = Math.max(1, window.innerHeight);
      const dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
      renderer.setPixelRatio(dpr);
      renderer.setSize(width, height, false);
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      material.uniforms.uPixelRatio.value = dpr;
    };

    const scrollProgress = () => {
      if (reduced) return 0;
      const max = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
      return THREE.MathUtils.clamp(window.scrollY / max, 0, 1);
    };

    const draw = () => {
      const scroll = scrollProgress();
      const t = elapsed;
      group.rotation.y = t * 0.024 + scroll * 1.25;
      group.rotation.x = Math.sin(t * 0.075) * 0.07 + scroll * 0.5;
      rings.forEach((ring, index) => {
        const direction = index % 2 === 0 ? 1 : -1;
        ring.rotation.y = t * 0.11 * direction + index * 1.4;
        ring.rotation.x = Math.sin(t * 0.17 + index) * 0.22;
        ring.rotation.z = t * 0.055 * direction;
      });
      material.uniforms.uTime.value = t;
      camera.position.x = tiltX * 1.1;
      camera.position.y = -tiltY * 0.7;
      camera.position.z = CAMERA_Z - scroll * 1.2;
      camera.lookAt(0, 0, 0);
      renderer.render(scene, camera);
    };

    const tick = (now: number) => {
      if (!active) return;
      if (lastTimestamp === 0) lastTimestamp = now;
      const delta = Math.min(0.05, (now - lastTimestamp) / 1000);
      lastTimestamp = now;
      elapsed += delta;
      tiltX += (targetTiltX - tiltX) * 0.045;
      tiltY += (targetTiltY - tiltY) * 0.045;
      draw();
      rafId = window.requestAnimationFrame(tick);
    };

    const start = () => {
      if (active || reduced || document.hidden) return;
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
      tiltX = 0;
      tiltY = 0;
      draw();
    };

    sizeToViewport();
    if (reduced) renderStillFrame();
    else start();

    const onResize = () => {
      sizeToViewport();
      if (reduced || !active) draw();
    };

    const onPointerMove = (event: PointerEvent) => {
      if (reduced || event.pointerType === "touch") return;
      const nx = event.clientX / Math.max(1, window.innerWidth) - 0.5;
      const ny = event.clientY / Math.max(1, window.innerHeight) - 0.5;
      targetTiltX = THREE.MathUtils.clamp(nx * 0.9, -0.42, 0.42);
      targetTiltY = THREE.MathUtils.clamp(ny * 0.6, -0.28, 0.28);
    };

    const onPointerLeave = () => {
      targetTiltX = 0;
      targetTiltY = 0;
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

    window.addEventListener("resize", onResize);
    window.addEventListener("pointermove", onPointerMove, { passive: true });
    document.documentElement.addEventListener("pointerleave", onPointerLeave);
    document.addEventListener("visibilitychange", onVisibilityChange);
    motionQuery.addEventListener("change", onMotionChange);

    return () => {
      stop();
      window.removeEventListener("resize", onResize);
      window.removeEventListener("pointermove", onPointerMove);
      document.documentElement.removeEventListener("pointerleave", onPointerLeave);
      document.removeEventListener("visibilitychange", onVisibilityChange);
      motionQuery.removeEventListener("change", onMotionChange);
      mainGeometry.dispose();
      ringGeometries.forEach((geometry) => geometry.dispose());
      material.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === host) host.removeChild(renderer.domElement);
    };
  }, []);

  if (failed) {
    return <div className="ambient ambient--fallback" aria-hidden="true" />;
  }
  return <div ref={hostRef} className="ambient" aria-hidden="true" />;
}
