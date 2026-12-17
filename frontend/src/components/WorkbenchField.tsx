import { useEffect, useRef, useState } from "react";
import * as THREE from "three";

/**
 * Compact three.js field for the workbench header strip: a shallow cloud of
 * drifting points with two tilted dotted rings. It reacts to pointer movement
 * across the workbench panel, pauses when scrolled out of view, and renders a
 * single still frame when reduced motion is preferred.
 */

const DUST_POINTS = 190;
const RING_COUNT = 2;
const RING_POINTS = 64;
const MAX_DPR = 1;
const STILL_FRAME_SECONDS = 1.5;
const CAMERA_Z = 8.6;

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
      uSweepX: { value: 0 },
      uSweepY: { value: 0 },
      uSweepZ: { value: 0 },
      uPointerX: { value: 0 },
      uPointerY: { value: 0 },
      uSweepColor: { value: new THREE.Vector3(1, 1, 1) },
    },
    vertexShader: /* glsl */ `
      attribute vec3 aColor;
      attribute float aSize;
      attribute float aPhase;

      uniform float uTime;
      uniform float uPixelRatio;
      uniform float uSweepX;
      uniform float uSweepY;
      uniform float uSweepZ;
      uniform float uPointerX;
      uniform float uPointerY;
      uniform vec3 uSweepColor;

      varying vec3 vColor;
      varying float vAlpha;

      void main() {
        vec3 p = position;
        p.y += sin(uTime * 0.7 + aPhase) * 0.07;
        p.x += cos(uTime * 0.5 + aPhase * 1.3) * 0.06;
        p.x += uPointerX * 0.12;
        p.y += uPointerY * 0.08;

        vec4 mvPosition = modelViewMatrix * vec4(p, 1.0);
        gl_Position = projectionMatrix * mvPosition;

        float dist = max(1.0, -mvPosition.z);
        float twinkle = 0.55 + 0.45 * sin(uTime * 1.1 + aPhase * 2.1);
        gl_PointSize = aSize * uPixelRatio * (42.0 / dist) * (0.85 + 0.25 * twinkle);

        float sweepDist = length(p - vec3(uSweepX, uSweepY, uSweepZ));
        float highlight = smoothstep(1.5, 0.45, sweepDist);
        gl_PointSize *= mix(1.0, 2.4, highlight);
        vColor = mix(aColor, uSweepColor, highlight * 0.95);

        float depth = clamp(1.4 - (dist - 6.0) * 0.12, 0.3, 1.0);
        vAlpha = depth * (0.48 + 0.35 * twinkle) * 0.92 * mix(1.0, 1.5, highlight);
      }
    `,
    fragmentShader: /* glsl */ `
      varying vec3 vColor;
      varying float vAlpha;

      void main() {
        vec2 coord = gl_PointCoord - 0.5;
        float d = length(coord);
        if (d > 0.5) discard;
        float alpha = smoothstep(0.5, 0.2, d) * vAlpha;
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

function buildField() {
  const rand = mulberry32(0x5c0ffee1);
  const scratch = new THREE.Color();
  const lo = tokenColor("--gl-point-lo");
  const mid = tokenColor("--gl-point-mid");
  const hi = tokenColor("--gl-point-hi");
  const accent = tokenColor("--gl-accent");

  const main: Buffers = { positions: [], colors: [], sizes: [], phases: [] };
  const push = (
    buf: Buffers,
    x: number,
    y: number,
    z: number,
    color: THREE.Color,
    size: number,
    phase: number,
  ) => {
    buf.positions.push(x, y, z);
    buf.colors.push(color.r, color.g, color.b);
    buf.sizes.push(size);
    buf.phases.push(phase);
  };

  /* Shallow wide cloud drifting across the strip. */
  for (let i = 0; i < DUST_POINTS; i += 1) {
    const x = (rand() - 0.5) * 11.2;
    const y = (rand() - 0.5) * 2.7;
    const z = (rand() - 0.5) * 4.4;
    const h = THREE.MathUtils.clamp((y + 1.35) / 2.7, 0, 1);
    if (h < 0.5) scratch.copy(lo).lerp(mid, h * 2);
    else scratch.copy(mid).lerp(hi, (h - 0.5) * 2);
    if (rand() < 0.055) scratch.copy(accent);
    const shade = 0.8 + rand() * 0.35;
    scratch.multiplyScalar(shade);
    push(main, x, y, z, scratch, 0.34 + rand() * 0.72, rand() * Math.PI * 2);
  }

  const mainGeometry = makeGeometry(main);

  /* Two tilted dotted rings orbiting the centre. */
  const ringGeometries: THREE.BufferGeometry[] = [];
  const rings: THREE.Points[] = [];
  for (let r = 0; r < RING_COUNT; r += 1) {
    const buf: Buffers = { positions: [], colors: [], sizes: [], phases: [] };
    const radius = 1.55 + r * 0.52;
    const euler = new THREE.Euler(1.0 + r * 0.36, r * 0.75, 0.24 + r * 0.28);
    const point = new THREE.Vector3();
    for (let i = 0; i < RING_POINTS; i += 1) {
      const angle = (i / RING_POINTS) * Math.PI * 2 + r * 0.4;
      point.set(Math.cos(angle) * radius, 0, Math.sin(angle) * radius).applyEuler(euler);
      const marker = i % 16 === 0;
      if (marker) scratch.copy(accent);
      else scratch.copy(mid).lerp(lo, (Math.sin(angle) + 1) * 0.34);
      push(
        buf,
        point.x,
        point.y,
        point.z,
        scratch,
        marker ? 0.78 : 0.26 + rand() * 0.22,
        i * 0.24 + r * 1.3,
      );
    }
    const geometry = makeGeometry(buf);
    const ring = new THREE.Points(geometry, createMaterial());
    ringGeometries.push(geometry);
    rings.push(ring);
  }

  return { mainGeometry, ringGeometries, rings };
}

export function WorkbenchField() {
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
    const camera = new THREE.PerspectiveCamera(32, 1, 0.1, 50);
    camera.position.set(0, 0, CAMERA_Z);
    camera.lookAt(0, 0, 0);

    const material = createMaterial();
    const sweepColor = tokenColor("--gl-accent");
    material.uniforms.uSweepColor.value = new THREE.Vector3(
      sweepColor.r,
      sweepColor.g,
      sweepColor.b,
    );
    const { mainGeometry, ringGeometries, rings } = buildField();
    rings.forEach((ring) => {
      const ringMaterial = ring.material as THREE.ShaderMaterial;
      ringMaterial.uniforms.uSweepColor.value = new THREE.Vector3(
        sweepColor.r,
        sweepColor.g,
        sweepColor.b,
      );
    });
    const group = new THREE.Group();
    group.add(new THREE.Points(mainGeometry, material));
    rings.forEach((ring) => group.add(ring));
    scene.add(group);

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
      material.uniforms.uPixelRatio.value = dpr;
      rings.forEach((ring) => {
        const ringMaterial = ring.material as THREE.ShaderMaterial;
        ringMaterial.uniforms.uPixelRatio.value = dpr;
      });
    };

    const draw = () => {
      const t = elapsed;
      group.rotation.y = t * 0.11 + pointerX * 0.46;
      group.rotation.x = Math.sin(t * 0.18) * 0.08 + pointerY * 0.28;
      rings.forEach((ring, index) => {
        const direction = index % 2 === 0 ? 1 : -1;
        ring.rotation.y = t * 0.24 * direction + index * 1.25;
        ring.rotation.x = Math.sin(t * 0.28 + index) * 0.24;
        ring.rotation.z = t * 0.12 * direction;
      });
      material.uniforms.uTime.value = t;
      material.uniforms.uPointerX.value = pointerX;
      material.uniforms.uPointerY.value = pointerY;
      rings.forEach((ring) => {
        const ringMaterial = ring.material as THREE.ShaderMaterial;
        ringMaterial.uniforms.uTime.value = t;
        ringMaterial.uniforms.uPointerX.value = pointerX;
        ringMaterial.uniforms.uPointerY.value = pointerY;
      });
      camera.position.x = pointerX * 0.62 + Math.sin(t * 0.26) * 0.03;
      camera.position.y = -pointerY * 0.38 + Math.cos(t * 0.22) * 0.02;
      camera.position.z = CAMERA_Z;
      camera.lookAt(0, 0, 0);
      renderer.render(scene, camera);
    };

    const tick = (now: number) => {
      if (!active) return;
      if (lastTimestamp === 0) lastTimestamp = now;
      const delta = Math.min(0.05, (now - lastTimestamp) / 1000);
      lastTimestamp = now;
      elapsed += delta;
      pointerX += (targetPointerX - pointerX) * 0.08;
      pointerY += (targetPointerY - pointerY) * 0.08;

      /* Lime accent sweep: a slow highlight traveling through the point cloud. */
      const sweep = (elapsed * 0.09) % 1;
      const angle = sweep * Math.PI * 2;
      const sweepX = Math.cos(angle) * 4.0;
      const sweepY = Math.sin(angle * 1.1 + elapsed * 0.2) * 1.4;
      const sweepZ = Math.sin(elapsed * 0.45) * 0.8;
      material.uniforms.uSweepX.value = sweepX;
      material.uniforms.uSweepY.value = sweepY;
      material.uniforms.uSweepZ.value = sweepZ;
      rings.forEach((ring) => {
        const ringMaterial = ring.material as THREE.ShaderMaterial;
        ringMaterial.uniforms.uSweepX.value = sweepX;
        ringMaterial.uniforms.uSweepY.value = sweepY;
        ringMaterial.uniforms.uSweepZ.value = sweepZ;
      });

      /* Very slow breath: the field feels alive, never busy. */
      group.scale.setScalar(1 + Math.sin(elapsed * 0.4) * 0.016);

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

    const panel = host.closest(".wb") as HTMLElement | null;
    const onPointerMove = (event: PointerEvent) => {
      if (reduced || event.pointerType === "touch") return;
      const bounds = panel ?? host;
      const rect = bounds.getBoundingClientRect();
      if (rect.width === 0 || rect.height === 0) return;
      const nx = (event.clientX - rect.left) / rect.width - 0.5;
      const ny = (event.clientY - rect.top) / rect.height - 0.5;
      // Vertical sensitivity is boosted because the strip is much wider than tall.
      targetPointerX = THREE.MathUtils.clamp(nx * 1.3, -0.65, 0.65);
      targetPointerY = THREE.MathUtils.clamp(ny * 3.2, -1, 1);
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
      mainGeometry.dispose();
      ringGeometries.forEach((geometry) => geometry.dispose());
      material.dispose();
      rings.forEach((ring) => (ring.material as THREE.ShaderMaterial).dispose());
      renderer.dispose();
      if (renderer.domElement.parentNode === host) host.removeChild(renderer.domElement);
    };
  }, []);

  if (failed) {
    return <div className="wb__fallback" aria-hidden="true" />;
  }
  return <div ref={hostRef} className="wb__canvas" aria-hidden="true" />;
}
