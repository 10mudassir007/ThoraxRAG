
/* ============================================================
   Layout measurement (base state, before any tween renders)
   ============================================================ */
const stage = $('#stage'), rig = $('#world');
function fitStage() {
  const s = Math.min(innerWidth / 1920, innerHeight / 1080);
  stage.style.transform = `translate(-50%,-50%) scale(${s})`;
}
fitStage();
addEventListener('resize', fitStage);

function center(sel) {
  const el = typeof sel === 'string' ? $(sel) : sel;
  const r = el.getBoundingClientRect(), s = stage.getBoundingClientRect(), k = s.width / 1920;
  return { x: (r.left + r.width / 2 - s.left) / k, y: (r.top + r.height / 2 - s.top) / k };
}
const F = {
  btnFind: center('#btnFind'),
  tabAsk: center('#tabAsk'),
  qbox: center('#qbox'),
  ask: center('#btnAsk'),
  c1: center('#card-1'),
  c2: center('#card-2'),
  cite: center('#cite-CXR2752'),
  ev: center('#ev2752'),
};
F.topRow = { x: (F.c1.x + F.c2.x) / 2, y: (F.c1.y + F.c2.y) / 2 };

/* ============================================================
   Film grain (deterministic, stepped with timeline time) + blooms
   ============================================================ */
const grain = $('#grain'), gctx = grain.getContext('2d');
const noiseTile = document.createElement('canvas'); noiseTile.width = noiseTile.height = 256;
(function makeNoise() {
  const tctx = noiseTile.getContext('2d'), img = tctx.createImageData(256, 256);
  let seed = 0x9e3779b9;
  const rnd = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
  for (let i = 0; i < 256 * 256; i++) {
    const n = (rnd() + rnd() + rnd() - 1.5) / 1.5;      // soft bell, ±1
    const v = Math.max(0, Math.min(255, Math.round(128 + n * 96)));
    img.data[i * 4] = img.data[i * 4 + 1] = img.data[i * 4 + 2] = v; img.data[i * 4 + 3] = 255;
  }
  tctx.putImageData(img, 0, 0);
})();
let grainPat = null;
function drawGrain(t) {
  if (!gctx) return;
  if (!grainPat) grainPat = gctx.createPattern(noiseTile, 'repeat');
  const step = Math.floor(t * 14 + 1e-6);
  const ox = (step * 73) % 256, oy = (step * 151) % 256;
  gctx.setTransform(1, 0, 0, 1, 0, 0);
  gctx.clearRect(0, 0, 1920, 1080);
  gctx.save(); gctx.translate(-ox, -oy);
  gctx.fillStyle = grainPat; gctx.fillRect(0, 0, 1920 + 256, 1080 + 256);
  gctx.restore();
}
const bloom1 = $('.b1'), bloom2 = $('.b2'), bloom3 = $('.b3'), qCaret = $('#qCaret');
function drawBlooms(t) {
  bloom1.style.transform = `translate(${(Math.sin(t * 0.21 + 0.4) * 42 - 30).toFixed(1)}px,${(Math.cos(t * 0.17) * 28 + 18).toFixed(1)}px) scale(${(1 + 0.07 * Math.sin(t * 0.13 + 1.1)).toFixed(4)})`;
  bloom2.style.transform = `translate(${(Math.sin(t * 0.26 + 2.0) * 50).toFixed(1)}px,${(Math.cos(t * 0.19 + 0.6) * 34 - 12).toFixed(1)}px) scale(${(1 + 0.09 * Math.sin(t * 0.15 + 0.3)).toFixed(4)})`;
  bloom3.style.transform = `translate(${(Math.cos(t * 0.16 + 1.2) * 36).toFixed(1)}px,${(Math.sin(t * 0.22 + 0.2) * 30).toFixed(1)}px) scale(${(1 + 0.06 * Math.cos(t * 0.12)).toFixed(4)})`;
}

/* ============================================================
   Display-text helpers (chars + directional blur)
   ============================================================ */
const VERT = { ax: .06, ay: 1 };
const HORIZ = { ax: 1, ay: .1 };
function inUp(tl, ch, el, at, { dur = .62, st = .03 } = {}) {
  tl.fromTo(ch, { opacity: 0, yPercent: 64, scaleY: 1.4 }, { opacity: 1, yPercent: 0, scaleY: 1, duration: dur, ease: 'power4.out', stagger: st, immediateRender: false }, at);
  blurTween(tl, el, at, 26, 0, dur, { ease: 'power4.out', ...VERT });
}
function outUp(tl, ch, el, at, { dur = .34, st = .011 } = {}) {
  tl.to(ch, { opacity: 0, yPercent: -64, duration: dur, ease: 'power2.in', stagger: st }, at);
  blurTween(tl, el, at, 0, 26, dur + .08, { ease: 'power2.in', ...VERT });
}

const charsH1 = [].concat(...$$('#h1 .txt').map(splitChars));
const charsH2 = [].concat(...$$('#h2 .txt').map(splitChars));

/* ============================================================
   Timeline
   ============================================================ */
const tl = gsap.timeline({ paused: true });
tl.set('#h1wrap', { autoAlpha: 1 }, .03);
tl.set(charsH1, { opacity: 0 }, 0);
tl.set(charsH2, { opacity: 0 }, 0);

/* camera helper: fixed focus point (fx,fy) lands at stage centre at scale s */
function cam(at, dur, s, fx, fy, ease = 'power2.inOut', extraY = 0) {
  tl.to(rig, { x: 960 - fx * s, y: 540 - fy * s + extraY, scale: s, duration: dur, ease }, at);
}

/* ---------- ghost rings: slow rotation + parallax sway, 2 layers ---------- */
tl.fromTo('#ghostA', { rotation: 0 }, { rotation: 360, duration: DURATION, ease: 'none', immediateRender: false }, 0);
tl.fromTo('#ghostB', { rotation: 12 }, { rotation: -348, duration: DURATION, ease: 'none', immediateRender: false }, 0);
tl.fromTo('#ghostA', { x: -34, y: 18 }, { x: 26, y: -14, duration: 7, ease: 'sine.inOut', yoyo: true, repeat: 4, immediateRender: false }, 0);
tl.fromTo('#ghostB', { x: 26, y: -18 }, { x: -22, y: 16, duration: 5, ease: 'sine.inOut', yoyo: true, repeat: 6, immediateRender: false }, 0);

/* ============================================================
   WORLD A — act 1 (one film) and act 2 (17-axis aperture)
   ============================================================ */
tl.fromTo('#filmStage', { x: 74, y: 16, scale: 1.055, rotation: 1.1 }, { x: 0, y: 0, scale: 1, rotation: 0, duration: 4.6, ease: 'sine.out', immediateRender: false }, 0);

tl.fromTo('#wl1', { autoAlpha: 0, y: 14 }, { autoAlpha: 1, y: 0, duration: .5, ease: 'power2.out', immediateRender: false }, .06);
inUp(tl, charsH1, '#h1', .16, { dur: .64, st: .034 });
tl.to(charsH1, { opacity: 0, yPercent: -64, duration: .34, ease: 'power2.in', stagger: .011 }, 4.12);
blurTween(tl, '#h1', 4.12, 0, 26, .42, { ease: 'power2.in', ...VERT });
tl.to('#wl1', { autoAlpha: 0, y: -16, duration: .3, ease: 'power2.in' }, 4.14);
tl.set('#h1wrap', { autoAlpha: 0 }, 4.6);

/* the lime point glides into the aperture centre and becomes the core */
tl.to('#dotOpen', { x: 340, y: -20, scale: 1.3, duration: .8, ease: 'power3.inOut' }, 4.56);

/* aperture assembles */
tl.set('#aperture', { autoAlpha: 1 }, 4.6);
tl.fromTo('#aperture', { scale: .7, rotation: -46 }, { scale: 1, rotation: 0, duration: 1.15, ease: 'power3.out', immediateRender: false }, 4.6);
tl.fromTo(apDotEls, { scale: 0, opacity: 0 }, { scale: 1, opacity: .94, duration: .5, stagger: .035, ease: 'back.out(2.2)', immediateRender: false }, 4.66);
tl.fromTo(apLabTexts, { autoAlpha: 0 }, { autoAlpha: 1, duration: .5, stagger: .05, ease: 'power2.out', immediateRender: false }, 4.82);

/* act 2 headline */
tl.set('#h2wrap', { autoAlpha: 1 }, 4.98);
tl.fromTo('#wl2', { autoAlpha: 0, y: 14 }, { autoAlpha: 1, y: 0, duration: .5, ease: 'power2.out', immediateRender: false }, 5.02);
inUp(tl, charsH2, '#h2', 5.12, { dur: .62, st: .023 });

/* axis flares */
apDotAngles.sort((a, b) => a.ang - b.ang).forEach((d, i) => {
  const t = 5.36 + i * .122;
  tl.to(d.el, { fill: '#a9e73f', scale: 1.6, opacity: 1, duration: .16, ease: 'power2.out' }, t);
  tl.to(d.el, { fill: '#b9c7d4', scale: 1, opacity: .94, duration: .38, ease: 'power2.inOut' }, t + .17);
});
apLabTexts.forEach((txt, i) => {
  const t = 5.36 + i * .118;
  tl.to(txt, { fill: '#a9e73f', opacity: 1, duration: .18, ease: 'power2.out' }, t);
  tl.to(txt, { fill: '#b9c7d4', opacity: .86, duration: .52, ease: 'power2.inOut' }, t + .22);
});

/* rings contract, core swells into the grainy teal→lime portal */
tl.to('#aperture', { scale: .58, rotation: 36, duration: 1.25, ease: 'power2.in' }, 7.42);
tl.to(apLabTexts, { autoAlpha: 0, duration: .4, ease: 'power2.in' }, 7.42);
tl.to('#apTicks', { opacity: 0, duration: .5, ease: 'power2.in' }, 7.42);
tl.to(['.ring-outer', '.ring-inner', '.ring-mid', '.ring-rim'], { opacity: 0, duration: .6, ease: 'power2.in' }, 7.88);
tl.to(apDotEls, { opacity: 0, duration: .5, ease: 'power2.in' }, 8.02);
tl.to('#dotOpen', { scale: 4.6, duration: .95, ease: 'power2.in' }, 7.58);
tl.to('#dotOpen', { autoAlpha: 0, duration: .25 }, 8.46);
tl.to('#filmStage', { scale: .88, autoAlpha: .22, duration: .9, ease: 'power2.in' }, 7.42);

tl.set('#portal', { autoAlpha: 1 }, 7.56);
tl.fromTo('#portal', { scale: .05, rotation: -24 }, { scale: 1.06, rotation: 16, duration: 1.15, ease: 'power3.out', immediateRender: false }, 7.56);
tl.fromTo('.portal-turb', { rotation: 0 }, { rotation: 150, duration: 2.0, ease: 'power1.out', immediateRender: false }, 7.56);
tl.to('#portal', { scale: 1.36, rotation: 34, duration: .58, ease: 'power2.in' }, 8.58);

/* act 2 text exits during the bloom */
outUp(tl, charsH2, '#h2', 8.16, { dur: .3, st: .009 });
tl.to('#wl2', { autoAlpha: 0, y: -14, duration: .3, ease: 'power2.in' }, 8.18);
tl.set('#h2wrap', { autoAlpha: 0 }, 8.58);

/* push-through: camera dives through the portal (focus 1300,520) */
tl.to(rig, { scale: 5.7, x: 960 - 1300 * 5.7, y: 540 - 520 * 5.7, duration: .6, ease: 'power3.in' }, 8.33);
tl.fromTo('#flash', { autoAlpha: 0 }, { autoAlpha: 1, duration: .16, ease: 'power2.in', immediateRender: false }, 8.8);

/* CUT → workbench emerges from the aperture */
tl.set('#worldA', { autoAlpha: 0 }, 8.98);
tl.set(rig, { scale: 1, x: 0, y: 0, transformOrigin: '0px 0px' }, 8.98);
tl.set('#worldB', { autoAlpha: 1 }, 8.98);
tl.fromTo('#worldB', { scale: 1.22, y: 22, filter: 'blur(14px)' }, { scale: 1, y: 0, filter: 'blur(0px)', duration: 1.08, ease: 'expo.out', immediateRender: false }, 8.98);
tl.set('#worldB', { filter: 'none' }, 10.08);
tl.fromTo('#flash', { autoAlpha: 1 }, { autoAlpha: 0, duration: .45, ease: 'power2.out', immediateRender: false }, 9.0);
