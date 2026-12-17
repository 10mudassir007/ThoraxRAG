
/* ============================================================
   WORLD B — workbench acts 3–7
   ============================================================ */
function cursorTo(at, dur, x, y, ease = 'power2.inOut') {
  tl.to('#cursor', { x: x - 8, y: y - 7, duration: dur, ease }, at);
}
function clickPulse(at, x, y) {
  tl.set('#cursorRing', { x, y, scale: .35, autoAlpha: 0 }, at - .02);
  tl.fromTo('#cursorRing', { scale: .35, autoAlpha: .95 }, { scale: 1.75, autoAlpha: 0, duration: .55, ease: 'power2.out', immediateRender: false }, at);
}
function cursorTap(at) {
  tl.to('#cursor', { scale: .82, duration: .07, ease: 'power2.in' }, at - .03);
  tl.to('#cursor', { scale: 1, duration: .22, ease: 'back.out(2.2)' }, at + .04);
}
function pressBtn(sel, at, to = .955) {
  tl.to(sel, { scale: to, duration: .08, ease: 'power2.in' }, at - .03);
  tl.to(sel, { scale: 1, duration: .26, ease: 'back.out(2.2)' }, at + .05);
}

/* ---------- act 3/4 : workbench reveal, display line over the framed sheet ---------- */
const charsH3 = [].concat(...$$('#h3 .txt').map(splitChars));
tl.set(charsH3, { opacity: 0 }, 0);

/* frame the sheet lower so the display line sits in the ink band above it */
cam(9.18, .68, .78, 960, 540, 'power2.inOut', 102);
tl.set('#h3wrap', { autoAlpha: 1 }, 9.44);
tl.fromTo('#wl3', { autoAlpha: 0, y: 14 }, { autoAlpha: 1, y: 0, duration: .42, ease: 'power2.out', immediateRender: false }, 9.58);
inUp(tl, charsH3, '#h3', 9.66, { dur: .46, st: .0062 });
tl.fromTo('#skeleton', { opacity: .58 }, { opacity: 1, duration: 1.1, ease: 'sine.inOut', yoyo: true, repeat: 3, immediateRender: false }, 9.2);

/* display line exits upward; camera dives onto Find similar cases */
outUp(tl, charsH3, '#h3', 10.46, { dur: .26, st: .006 });
tl.to('#wl3', { autoAlpha: 0, y: -12, duration: .26, ease: 'power2.in' }, 10.48);
tl.set('#h3wrap', { autoAlpha: 0 }, 10.94);
cam(10.52, .68, 1.15, F.btnFind.x, F.btnFind.y, 'power2.inOut');

tl.set('#cursor', { x: 1430 - 8, y: 700 - 7, scale: 1, autoAlpha: 0 }, 0);
tl.to('#cursor', { autoAlpha: 1, duration: .28, ease: 'power1.out' }, 10.55);
cursorTo(10.62, .8, F.btnFind.x, F.btnFind.y);

/* click: Find similar cases (11.55) */
cursorTap(11.55); clickPulse(11.55, F.btnFind.x, F.btnFind.y); pressBtn('#btnFind', 11.55);
tl.to('#cursor', { autoAlpha: 0, duration: .3, ease: 'power1.out' }, 12.08);

/* heading flip: ready → searching → results */
tl.to('#rtEmpty', { autoAlpha: 0, y: -10, duration: .2, ease: 'power2.in' }, 11.54);
tl.set('#rtSearch', { autoAlpha: 1, y: 10 }, 11.6);
tl.to('#rtSearch', { autoAlpha: 1, y: 0, duration: .28, ease: 'power2.out' }, 11.6);
tl.fromTo('.spin', { rotation: 0 }, { rotation: 360, duration: .62, ease: 'none', immediateRender: false }, 11.58);
tl.fromTo('.dots i', { opacity: .2 }, { opacity: 1, duration: .2, stagger: .09, yoyo: true, repeat: 1, ease: 'sine.inOut', immediateRender: false }, 11.6);
tl.to('#rtSearch', { autoAlpha: 0, y: -10, duration: .2, ease: 'power2.in' }, 12.12);
tl.set('#rtDone', { autoAlpha: 1, y: 12 }, 12.18);
tl.to('#rtDone', { autoAlpha: 1, y: 0, duration: .36, ease: 'power3.out' }, 12.18);
tl.fromTo('#resLegend', { autoAlpha: 0, x: 14 }, { autoAlpha: 1, x: 0, duration: .38, ease: 'power2.out', immediateRender: false }, 12.34);

/* cards stagger in from depth */
const cardEls = $$('.card');
tl.set('#cardGrid', { autoAlpha: 1 }, 12.2);
tl.set(cardEls, { opacity: 0 }, 12.2);
tl.fromTo(cardEls,
  { opacity: 0, z: -170, y: 22, rotateX: 16, transformPerspective: 900 },
  { opacity: 1, z: 0, y: 0, rotateX: 0, duration: .62, ease: 'power3.out', stagger: .065, immediateRender: false }, 12.24);
tl.to('#skeleton', { autoAlpha: 0, duration: .4, ease: 'power1.out' }, 12.42);

/* camera pulls wide for the grid, then glides the top row */
cam(11.68, .78, .975, 960, 548, 'sine.inOut');
cam(12.78, .78, 1.17, F.topRow.x, F.topRow.y - 8, 'power2.inOut');
cam(14.0, .75, 1.24, F.c1.x + 38, F.c1.y - 6, 'sine.inOut');

/* rank 01 lifts */
tl.to('#card-1', { y: -9, scale: 1.03, duration: .5, ease: 'power3.out' }, 14.12);
tl.to('#card-1', { boxShadow: 'inset 0 0 0 2px #a9e73f, 0 26px 38px -22px rgba(14,24,36,.5)', duration: .4, ease: 'power2.out' }, 14.12);
tl.to('#card-1 .cc', { opacity: 1, duration: .28, stagger: .045, ease: 'power1.out' }, 14.28);
tl.to(cardEls.slice(1), { opacity: .62, duration: .38, ease: 'power2.out' }, 14.14);

/* pull back to the whole workbench */
cam(15.25, 1.0, 1.0, 960, 540, 'power2.inOut');

/* display lines for acts 5 & 6 (stage overlays, blur in/out) */
const charsH4 = [].concat(...$$('#h4 .txt').map(splitChars));
const charsH6 = [].concat(...$$('#h6 .txt').map(splitChars));
tl.set(charsH4, { opacity: 0 }, 0);
tl.set(charsH6, { opacity: 0 }, 0);

/* ---------- act 5 : pointer returns, moves to Ask a question; tab + panel bloom ---------- */
tl.to('#cursor', { autoAlpha: 1, duration: .28, ease: 'power1.out' }, 16.3);
cursorTo(16.5, .86, F.tabAsk.x, F.tabAsk.y);
/* camera settles on the tabs; display line holds in the ink band above */
cam(16.56, .74, 1.24, F.tabAsk.x + 30, F.tabAsk.y + 10, 'power2.inOut');
tl.set('#h4wrap', { autoAlpha: 1 }, 17.0);
tl.fromTo('#wl4', { autoAlpha: 0, y: 14 }, { autoAlpha: 1, y: 0, duration: .44, ease: 'power2.out', immediateRender: false }, 17.02);
inUp(tl, charsH4, '#h4', 17.04, { dur: .5, st: .014 });

/* click tab (17.84) */
cursorTap(17.84); clickPulse(17.84, F.tabAsk.x, F.tabAsk.y);
tl.to('#tabAsk', { scale: .972, duration: .08, ease: 'power2.in' }, 17.81);
tl.to('#tabAsk', { scale: 1, duration: .24, ease: 'back.out(2)', transformOrigin: '50% 50%' }, 17.88);

/* lime underline slides to Ask */
tl.to('#tabLine', { x: 880, duration: .56, ease: 'power3.inOut' }, 17.86);
tl.to('#tabT1', { color: '#8194a6', duration: .4, ease: 'power1.out' }, 17.86);
tl.to('#tabT3', { color: '#0e1824', duration: .4, ease: 'power1.out' }, 17.92);
tl.to('#tabDataset > svg', { color: '#a3b2c1', duration: .4 }, 17.86);
tl.to('#tabAsk > svg', { color: '#4f7a10', duration: .4 }, 17.92);

/* same card blooms from dataset form into question form */
tl.to('#deckDataset', { autoAlpha: 0, y: -14, duration: .26, ease: 'power2.in' }, 17.92);
tl.set('#deckAsk', { autoAlpha: 1 }, 18.1);
tl.fromTo('#deckAsk', { opacity: 0, y: 16, scale: .965 }, { opacity: 1, y: 0, scale: 1, duration: .56, ease: 'power3.out', immediateRender: false }, 18.1);
tl.fromTo('.deck', { boxShadow: 'inset 0 0 0 1px #d3dde7, 0 14px 30px -26px rgba(14,24,36,.45)' },
  { boxShadow: 'inset 0 0 0 2px #a9e73f, 0 20px 36px -24px rgba(120,170,20,.55)', duration: .32, ease: 'power2.out', yoyo: true, repeat: 1, immediateRender: false }, 18.04);

/* display line exits upward; camera dives onto the question box */
outUp(tl, charsH4, '#h4', 18.34, { dur: .28, st: .0065 });
tl.to('#wl4', { autoAlpha: 0, y: -12, duration: .26, ease: 'power2.in' }, 18.36);
tl.set('#h4wrap', { autoAlpha: 0 }, 18.8);
cam(18.52, .64, 1.3, F.qbox.x, F.qbox.y + 10, 'power2.inOut');
cursorTo(18.58, .7, F.qbox.x - 92, F.qbox.y - 14);
clickPulse(19.3, F.qbox.x - 92, F.qbox.y - 14);
tl.to('#qbox', { boxShadow: 'inset 0 0 0 2px #a9e73f, 0 0 0 4px rgba(169,231,63,.22)', duration: .3, ease: 'power2.out' }, 19.3);
cursorTo(19.42, .46, F.qbox.x + 138, F.qbox.y + 72);

/* ---------- act 6 : type the question, click Ask, stream grounded answer ---------- */
const QUESTION = 'Do similar cases also show a pleural effusion?';
(function typeQuestion() {
  const el = $('#qType'), o = { i: 0 }, at = 19.82, cps = 30;
  tl.to('#qPh', { autoAlpha: 0, duration: .12, ease: 'power1.out' }, at);
  tl.fromTo(o, { i: 0 }, { i: QUESTION.length, duration: QUESTION.length / cps, ease: 'none', immediateRender: false,
    onUpdate() { el.textContent = QUESTION.slice(0, Math.round(o.i)); } }, at);
})();
cam(20.15, 1.1, 1.34, F.qbox.x, F.qbox.y + 14, 'sine.inOut');

cursorTo(21.22, .52, F.ask.x, F.ask.y);
cam(21.3, .56, 1.32, F.ask.x, F.ask.y - 10, 'power2.inOut');

/* click Ask (21.78) */
cursorTap(21.78); clickPulse(21.78, F.ask.x, F.ask.y); pressBtn('#btnAsk', 21.78);
tl.to('#qCaret', { opacity: 0, duration: .1 }, 21.9);

/* results panel leaves; answer panel opens through a circular aperture mask */
tl.to('#resultsPanel', { autoAlpha: 0, scale: .985, duration: .3, ease: 'power2.in' }, 21.84);
tl.set('#askPanel', { autoAlpha: 1, clipPath: 'circle(0% at 0% 100%)' }, 21.86);
tl.to('#askPanel', { clipPath: 'circle(150% at 0% 100%)', duration: .68, ease: 'power3.inOut' }, 21.88);
tl.set('#askPanel', { clipPath: 'none' }, 22.57);

/* camera pulls back to reveal the whole grounded-answer act; pointer rests */
cam(21.94, .58, .82, 960, 540, 'power2.inOut', 96);
tl.to('#cursor', { autoAlpha: 0, duration: .24, ease: 'power1.out' }, 22.0);

/* display line holds in the ink band above the answer as it streams */
tl.set('#h6wrap', { autoAlpha: 1 }, 22.3);
tl.fromTo('#wl6', { autoAlpha: 0, y: 14 }, { autoAlpha: 1, y: 0, duration: .44, ease: 'power2.out', immediateRender: false }, 22.34);
inUp(tl, charsH6, '#h6', 22.44, { dur: .48, st: .009 });

/* stream the answer word by word */
tl.fromTo(ansWordEls, { opacity: 0, y: 7 }, { opacity: 1, y: 0, duration: .32, ease: 'power2.out', stagger: .07, immediateRender: false }, 22.12);
tl.fromTo('#barTop', { scaleX: 0 }, { scaleX: 1, duration: .9, ease: 'power3.out', immediateRender: false }, 22.25);
tl.fromTo('#barBase', { scaleX: 0 }, { scaleX: 1, duration: .8, ease: 'power3.out', immediateRender: false }, 22.45);

/* citations resolve in lime; display line exits as the camera pushes into the answer */
tl.fromTo(ansCiteEls, { opacity: 0, scale: .55, y: 5 }, { opacity: 1, scale: 1, y: 0, duration: .34, ease: 'back.out(2.4)', stagger: .085, immediateRender: false }, 23.72);
outUp(tl, charsH6, '#h6', 23.86, { dur: .28, st: .005 });
tl.to('#wl6', { autoAlpha: 0, y: -12, duration: .26, ease: 'power2.in' }, 23.88);
tl.set('#h6wrap', { autoAlpha: 0 }, 24.36);
/* land wide enough to keep the full answer card, verifier and citations in frame */
cam(24.02, .68, 1.18, 1185, 434, 'power2.inOut');

/* pointer reappears on the cited case */
tl.set('#cursor', { x: F.cite.x - 10, y: F.cite.y - 5 }, 24.66);
tl.to('#cursor', { autoAlpha: 1, duration: .2, ease: 'power1.out' }, 24.68);

tl.to('#vWait', { autoAlpha: 0, y: -6, duration: .18, ease: 'power2.in' }, 24.36);
tl.set('#vOk', { autoAlpha: 1 }, 24.4);
tl.fromTo('#vOk', { opacity: 0, y: 6 }, { opacity: 1, y: 0, duration: .32, ease: 'power2.out', immediateRender: false }, 24.4);
tl.to('#vIc', { backgroundColor: '#a9e73f', borderColor: '#a9e73f', duration: .24, ease: 'power2.out' }, 24.38);
tl.to('#vTick', { opacity: 1, duration: .18, ease: 'power1.out' }, 24.43);
tl.to('#verifier', { color: '#365a08', backgroundColor: 'rgba(169,231,63,.24)', boxShadow: 'inset 0 0 0 1px rgba(120,170,20,.5)', duration: .3, ease: 'power2.out' }, 24.38);

/* ---------- act 7 : click [CXR2752], camera glides to the evidence card ---------- */
cursorTap(25.24); clickPulse(25.24, F.cite.x - 2, F.cite.y + 2);
tl.to('#cite-CXR2752', { scale: 1.09, duration: .16, ease: 'power2.out' }, 25.22);
tl.to('#cite-CXR2752', { boxShadow: '0 0 0 2px #0e1824, 0 0 0 6px rgba(169,231,63,.5)', duration: .16, ease: 'power2.out' }, 25.22);

/* frame the whole evidence row around the cited first card */
cam(25.26, .72, 1.58, 940, 818, 'power2.inOut');
tl.to('#cursor', { autoAlpha: 0, duration: .22, ease: 'power1.out' }, 25.44);

/* the cited evidence card lifts, corner ticks turn lime */
tl.to('#ev2752', { y: -8, scale: 1.035, duration: .5, ease: 'power3.out' }, 25.86);
tl.to('#ev2752', { boxShadow: 'inset 0 0 0 2px #a9e73f, 0 26px 42px -24px rgba(90,140,20,.55)', duration: .36, ease: 'power2.out' }, 25.86);
tl.to('#ev2752 .ec', { opacity: 1, duration: .26, stagger: .045, ease: 'power1.out' }, 25.94);

/* ---------- pull back wide; held-out stat line counts in above the sheet ---------- */
cam(26.55, .98, .86, 960, 540, 'power2.inOut', 90);
cam(27.53, 1.85, .852, 960, 540, 'sine.inOut', 96);

tl.set('#proof', { autoAlpha: 1 }, 26.86);
tl.fromTo('#proof', { opacity: 0, y: -24, scale: .985, filter: 'blur(10px)' },
  { opacity: 1, y: 0, scale: 1, filter: 'blur(0px)', duration: .85, ease: 'power3.out', immediateRender: false }, 26.86);
tl.set('#proof', { filter: 'none' }, 27.72);
tl.fromTo('#proofLabel', { autoAlpha: 0, y: 16 }, { autoAlpha: 1, y: 0, duration: .55, ease: 'power2.out', immediateRender: false }, 26.92);
tl.fromTo(['#pfW1', '#pfW2', '.pf-dot'], { autoAlpha: 0, y: 24 }, { autoAlpha: 1, y: 0, duration: .68, ease: 'power3.out', stagger: .07, immediateRender: false }, 27.02);

const countA = { v: 0 }, countB = { v: 0 };
tl.fromTo('#pfNum1', { autoAlpha: 0, y: 22 }, { autoAlpha: 1, y: 0, duration: .34, ease: 'power2.out', immediateRender: false }, 27.12);
tl.fromTo(countA, { v: 0 }, { v: 21.6, duration: 1.08, ease: 'power2.out', immediateRender: false, onUpdate() { $('#pfNum1').textContent = countA.v.toFixed(2) + '%'; } }, 27.12);
tl.fromTo('#pfNum2', { autoAlpha: 0, y: 22 }, { autoAlpha: 1, y: 0, duration: .34, ease: 'power2.out', immediateRender: false }, 27.24);
tl.fromTo(countB, { v: 0 }, { v: 9.52, duration: 1.0, ease: 'power2.out', immediateRender: false, onUpdate() { $('#pfNum2').textContent = countB.v.toFixed(2) + '%'; } }, 27.24);
tl.fromTo('#proofRule', { scaleX: 0 }, { scaleX: 1, duration: 1.35, ease: 'power3.out', immediateRender: false }, 27.06);

/* stat line exits upward before the close */
tl.to('#proof', { y: -36, opacity: 0, filter: 'blur(10px)', duration: .44, ease: 'power2.in' }, 29.42);
tl.set('#proof', { autoAlpha: 0, filter: 'none' }, 29.9);
