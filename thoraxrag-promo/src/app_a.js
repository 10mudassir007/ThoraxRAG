/* ============================================================
   ThoraxRAG promo — Through the 17-axis aperture
   Deterministic 35.0 s timeline. Every moving pixel is a pure function
   of timeline time (tl.time()); no Date.now(), no Math.random() in render.
   ============================================================ */
const Q = new URLSearchParams(location.search);
const DURATION = 35.0;
const W = 1920, H = 1080;
const NS = 'http://www.w3.org/2000/svg';
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));

/* ---------- motion blur helper: directional feGaussianBlur on text ---------- */
const defs = $('#filters defs');
let fc = 0;
function makeBlur() {
  const id = 'mb' + (fc++);
  const f = document.createElementNS(NS, 'filter');
  f.setAttribute('id', id);
  f.setAttribute('x', '-70%'); f.setAttribute('y', '-70%');
  f.setAttribute('width', '240%'); f.setAttribute('height', '240%');
  const g = document.createElementNS(NS, 'feGaussianBlur');
  g.setAttribute('stdDeviation', '0 0');
  f.appendChild(g); defs.appendChild(f);
  return { url: `url(#${id})`, node: g };
}
function blurTween(tl, targets, at, from, to, dur, { ease = 'power3.out', ax = 1, ay = .08 } = {}) {
  const b = makeBlur(), o = { v: from };
  tl.set(targets, { filter: b.url }, at);
  tl.to(o, { v: to, duration: dur, ease, onUpdate() {
    b.node.setAttribute('stdDeviation', `${(o.v * ax).toFixed(2)} ${(o.v * ay).toFixed(2)}`);
  } }, at);
  tl.set(targets, { filter: 'none' }, at + dur);
}

/* ---------- split display line into chars (words stay unbroken) ---------- */
function splitChars(el) {
  const words = (el.textContent || '').trim().split(/\s+/);
  el.textContent = '';
  const out = [];
  words.forEach((w, i) => {
    const wr = document.createElement('span'); wr.className = 'wd';
    for (const c of w) {
      const s = document.createElement('span'); s.className = 'ch'; s.textContent = c; wr.appendChild(s); out.push(s);
    }
    el.appendChild(wr);
    if (i < words.length - 1) {
      const sp = document.createElement('span'); sp.className = 'ch sp'; sp.innerHTML = '&nbsp;';
      el.appendChild(sp); out.push(sp);
    }
  });
  return out;
}

/* ============================================================
   Dynamic DOM: brand marks, aperture, cards, answer tokens
   ============================================================ */
function brandDotCoords() {
  const inner = Array.from({ length: 6 }, (_, i) => {
    const a = (i / 6) * Math.PI * 2 - Math.PI / 2;
    return { x: 18 + Math.cos(a) * 7.2, y: 18 + Math.sin(a) * 7.2, r: 1.55 };
  });
  const outer = Array.from({ length: 10 }, (_, i) => {
    const a = (i / 10) * Math.PI * 2 - Math.PI / 2 + 0.3;
    return { x: 18 + Math.cos(a) * 13.2, y: 18 + Math.sin(a) * 13.2, r: i % 3 === 0 ? 1.35 : 1.05, o: 0.55 + (i % 3) * 0.18 };
  });
  return { inner, outer };
}
(function buildBrandMark() {
  const g = $('.brand-dots'); if (!g) return;
  const { inner, outer } = brandDotCoords();
  const mk = (cx, cy, r, fill, op) => {
    const c = document.createElementNS(NS, 'circle');
    c.setAttribute('cx', cx); c.setAttribute('cy', cy); c.setAttribute('r', r); c.setAttribute('fill', fill);
    if (op != null) c.setAttribute('opacity', op);
    g.appendChild(c);
  };
  const core = document.createElementNS(NS, 'circle');
  core.setAttribute('cx', 18); core.setAttribute('cy', 18); core.setAttribute('r', 3); core.setAttribute('fill', '#a9e73f');
  g.appendChild(core);
  inner.forEach(d => mk(d.x.toFixed(2), d.y.toFixed(2), d.r, 'currentColor'));
  outer.forEach(d => mk(d.x.toFixed(2), d.y.toFixed(2), d.r, 'currentColor', d.o));
})();

/* ---------- 17-axis aperture ---------- */
const AP_CX = 1300, AP_CY = 520;
const AXIS_LABELS = ['atelectasis', 'cardiomegaly', 'opacity', 'effusion', 'edema', 'emphysema', 'fibrosis', 'fracture',
  'hypoinflation', 'hyperinflation', 'mass', 'nodule', 'normal', 'pneumothorax', 'scarring', 'device', 'aorta'];
const apDotEls = [], apDotAngles = [], apLabTexts = [];
(function buildAperture() {
  const gDots = $('#apDots'), gLabs = $('#apLabels'), svg = $('#apSvg');
  // 16 steel dots on two rings: 10 outer + 6 inner (BrandMark geometry)
  for (let i = 0; i < 10; i++) {
    const a = (-90 + i * 36) * Math.PI / 180;
    const c = document.createElementNS(NS, 'circle');
    c.setAttribute('class', 'ap-dot');
    c.setAttribute('cx', (Math.cos(a) * 440).toFixed(2));
    c.setAttribute('cy', (Math.sin(a) * 440).toFixed(2));
    c.setAttribute('r', i % 3 === 0 ? 11.5 : 8.5);
    c.setAttribute('opacity', '.94');
    gDots.appendChild(c); apDotEls.push(c); apDotAngles.push({ el: c, ang: -90 + i * 36 });
  }
  for (let i = 0; i < 6; i++) {
    const a = (-90 + i * 60) * Math.PI / 180;
    const c = document.createElementNS(NS, 'circle');
    c.setAttribute('class', 'ap-dot');
    c.setAttribute('cx', (Math.cos(a) * 250).toFixed(2));
    c.setAttribute('cy', (Math.sin(a) * 250).toFixed(2));
    c.setAttribute('r', 9);
    c.setAttribute('opacity', '.94');
    gDots.appendChild(c); apDotEls.push(c); apDotAngles.push({ el: c, ang: -90 + i * 60 });
  }
  // ticks + 17 axis labels, staggered radii so long names breathe
  const gTicks = document.createElementNS(NS, 'g'); gTicks.setAttribute('id', 'apTicks');
  svg.appendChild(gTicks);
  AXIS_LABELS.forEach((name, i) => {
    const deg = -90 + i * (360 / 17);
    const a = deg * Math.PI / 180;
    const l1 = document.createElementNS(NS, 'line');
    l1.setAttribute('class', 'ap-tick');
    l1.setAttribute('x1', (Math.cos(a) * 444).toFixed(2));
    l1.setAttribute('y1', (Math.sin(a) * 444).toFixed(2));
    l1.setAttribute('x2', (Math.cos(a) * 460).toFixed(2));
    l1.setAttribute('y2', (Math.sin(a) * 460).toFixed(2));
    gTicks.appendChild(l1);
    const r = i % 2 === 0 ? 476 : 508;
    const x = Math.cos(a) * r, y = Math.sin(a) * r;
    let rot = deg + 90;
    if (rot > 90 && rot < 270) rot -= 180;
    const t = document.createElementNS(NS, 'text');
    t.setAttribute('class', 'ap-lab');
    t.setAttribute('x', '0'); t.setAttribute('y', '0');
    t.setAttribute('text-anchor', 'middle');
    t.setAttribute('dominant-baseline', 'central');
    t.setAttribute('transform', `translate(${x.toFixed(2)} ${y.toFixed(2)}) rotate(${rot.toFixed(2)})`);
    t.textContent = name;
    gLabs.appendChild(t); apLabTexts.push(t);
  });
})();

/* ---------- closing 17-dot mark (BrandMark blown up) ---------- */
const mkDots = [];
(function buildMark() {
  const g = $('#mkDots');
  const add = (a, rad, r, op) => {
    const c = document.createElementNS(NS, 'circle');
    c.setAttribute('cx', (Math.cos(a) * rad).toFixed(2));
    c.setAttribute('cy', (Math.sin(a) * rad).toFixed(2));
    c.setAttribute('r', r); c.dataset.r = r;
    c.setAttribute('opacity', op);
    g.appendChild(c); mkDots.push(c);
  };
  for (let i = 0; i < 6; i++) add((i / 6) * Math.PI * 2 - Math.PI / 2, 40, 8.4, 1);
  for (let i = 0; i < 10; i++) add((i / 10) * Math.PI * 2 - Math.PI / 2 + 0.3, 73.3, i % 3 === 0 ? 7.4 : 5.8, i % 3 === 0 ? 1 : .78);
})();

/* ---------- top-10 result cards (real studies, real labels, real report text) ---------- */
const CARD_DATA = [
  { id: 'CXR715', sim: '0.9385', img: 'assets/c715.jpg', rank: 1,
    chips: [['Opacity', 1], ['Atelectasis', 0]],
    text: 'There is chronic asymmetric elevation of the right hemidiaphragm. Compared with the prior study, there is mildly increased streaky airspace disease in the right lung base.' },
  { id: 'CXR2752', sim: '0.9309', img: 'assets/c2752.jpg', rank: 2,
    chips: [['Opacity', 1], ['Effusion', 1], ['Atelectasis', 0], ['+2', -1]],
    text: 'Cardiomegaly and central vascular congestion with perihilar opacities, possibly edema. Large right pleural effusion and probable underlying compressive atelectasis.' },
  { id: 'CXR1494', sim: '0.9245', img: 'assets/c1494.jpg', rank: 3,
    chips: [['Effusion', 1], ['Hypoinflation', 0]],
    text: 'Decreasing lung volumes. Probable bilateral pleural effusions and elevation of both hemidiaphragms.' },
  { id: 'CXR1691', sim: '0.9220', img: 'assets/c1691.jpg', rank: 4,
    chips: [['Opacity', 1], ['Hypoinflation', 0], ['Atelectasis', 0]],
    text: 'There are persistent low lung volumes. There is stable streaky left lower lobe airspace disease. Probable residual left pneumothorax.' },
  { id: 'CXR3274', sim: '0.9055', img: 'assets/c3274.jpg', rank: 5,
    chips: [['Atelectasis', 0], ['Hypoinflation', 0]],
    text: 'Very low lung volumes with bibasilar hypoventilation and patchy atelectasis. No overt airspace consolidation or pleural effusions.' },
  { id: 'CXR378', sim: '0.9042', img: 'assets/c378.jpg', rank: 6,
    chips: [['Atelectasis', 0]],
    text: 'Minimal atelectasis right base. No evidence of tuberculosis. Heart size is normal.' },
  { id: 'CXR2415', sim: '0.8996', img: 'assets/c2415.jpg', rank: 7,
    chips: [['Opacity', 1], ['Atelectasis', 0], ['Cardiomegaly', 0], ['+2', -1]],
    text: 'The lungs are hypoinflated with mildly elevated left hemidiaphragm. There is patchy opacity in the left lung base which may be secondary to atelectasis and/or possible infiltrate.' },
  { id: 'CXR2001', sim: '0.8981', img: 'assets/c2001.jpg', rank: 8,
    chips: [['Opacity', 1], ['Atelectasis', 0], ['Hypoinflation', 0]],
    text: 'Small area of atelectasis or infiltrate adjacent to the right inferior hilum. Lower thoracic spine fusion.' },
  { id: 'CXR2957', sim: '0.8945', img: 'assets/c2957.jpg', rank: 9,
    chips: [['Effusion', 1], ['Opacity', 1], ['Atelectasis', 0], ['+2', -1]],
    text: 'The heart is mildly enlarged. Air space disease and/or atelectasis is noted in right lung base. There is also streaky opacity in the left base. The costophrenic angles are blunted.' },
  { id: 'CXR3116', sim: '0.8942', img: 'assets/c3116.jpg', rank: 10,
    chips: [['Effusion', 1], ['Opacity', 1], ['Cardiomegaly', 0], ['+1', -1]],
    text: 'The cardiac silhouette is enlarged. There are bibasilar airspace opacities left greater than right with small right pleural effusion. No visualized pneumothorax.' },
];
(function buildCards() {
  const grid = $('#cardGrid');
  CARD_DATA.forEach((d, i) => {
    const el = document.createElement('article');
    el.className = 'card'; el.id = 'card-' + d.rank;
    const chips = d.chips.map(([name, shared]) =>
      shared < 0 ? `<span class="chip chip--none">${name}</span>`
        : `<span class="chip ${shared ? 'chip--shared' : ''}">${shared ? '✓ ' : ''}${name}</span>`).join('');
    el.innerHTML = `
      <i class="cc cc-tl"></i><i class="cc cc-tr"></i><i class="cc cc-bl"></i><i class="cc cc-br"></i>
      <div class="thumb"><img src="${d.img}" alt=""></div>
      <div class="card-b">
        <div class="c-top"><span class="c-rank">Rank ${d.rank}</span><span class="c-id">${d.id}</span><span class="c-sim">${d.sim}</span></div>
        <div class="c-chips">${chips}</div>
        <div class="c-text">${d.text}</div>
      </div>`;
    grid.appendChild(el);
  });
})();

/* ---------- grounded answer tokens ---------- */
const ANSWER = 'Pleural effusion or blunting appears in 4 of 10 similar cases (40.0%), compared with a 5.4% corpus base rate [[CXR2752]] [[CXR1494]] [[CXR2957]] [[CXR3116]]';
const ansWordEls = [], ansCiteEls = [];
(function buildAnswer() {
  const host = $('#ansText');
  const raw = ANSWER.split(/\s+/);
  let citeGroup = null;
  raw.forEach(tok => {
    const m = tok.match(/^\[\[(CXR\d+)\]\]$/);
    if (m) {
      if (!citeGroup) {
        citeGroup = document.createElement('span'); citeGroup.className = 'ans-cites';
        host.appendChild(citeGroup);
        host.appendChild(document.createTextNode(' '));
      }
      const c = document.createElement('span');
      c.className = 'cite'; c.id = 'cite-' + m[1]; c.textContent = '[' + m[1] + ']';
      citeGroup.appendChild(c); ansCiteEls.push(c);
    } else {
      const w = document.createElement('span'); w.className = 'w'; w.textContent = tok;
      host.appendChild(w); host.appendChild(document.createTextNode(' '));
      ansWordEls.push(w);
    }
  });
})();
