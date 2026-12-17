
/* ============================================================
   ACT 8 — closing: sheet collapses to the point, rings close into
   the 17-dot mark + wordmark, everything resolves to the lime point.
   ============================================================ */
const charsW = splitChars($('#wordmark'));
const charsTag = splitChars($('#tagline'));
tl.set(charsW, { opacity: 0 }, 0);
tl.set(charsTag, { opacity: 0 }, 0);
tl.set('#dotClose', { autoAlpha: 0, scale: .18 }, 0);
tl.set(mkDots, { opacity: 0 }, 0);

/* camera recentres the sheet from the stat-band offset, pulls to a clean frame */
tl.to('#bg', { scale: 1.055, duration: 5.16, ease: 'sine.inOut' }, 29.82);
cam(29.86, .68, .80, 960, 540, 'power2.inOut', 0);

/* the paper sheet glows and collapses inward */
tl.to('#wb > *', { opacity: 0, duration: .34, ease: 'power1.in' }, 30.56);
tl.set('#wb', { filter: 'brightness(1) saturate(1)' }, 30.5);
tl.to('#wb', {
  scale: .032, borderRadius: '50%', rotation: -10,
  filter: 'brightness(1.5) saturate(1.35)',
  boxShadow: '0 0 90px 26px rgba(169,231,63,.9), 0 0 280px 120px rgba(70,152,126,.52)',
  duration: .92, ease: 'power3.in'
}, 30.52);

/* lime core emerges where the sheet vanished */
tl.to('#dotClose', { autoAlpha: 1, scale: 2.5, duration: .46, ease: 'power2.out' }, 30.82);
tl.to('#dotClose', { scale: 1, duration: .5, ease: 'power3.out' }, 31.28);
tl.set('#worldB', { autoAlpha: 0 }, 31.46);

/* the 17-dot mark closes: rings contract from a wide orbit */
tl.set('#markWrap', { autoAlpha: 1 }, 31.36);
tl.set(['#wordmark', '#tagline'], { autoAlpha: 1 }, 31.36);
tl.fromTo('#markSvg', { scale: 1.82, rotation: -36, opacity: 0 },
  { scale: 1, rotation: 0, opacity: 1, duration: 1.08, ease: 'power3.out', immediateRender: false }, 31.36);
tl.fromTo('.mk-ring,.mk-orbit', { autoAlpha: 0, scale: 1.22 },
  { autoAlpha: 1, scale: 1, duration: .82, ease: 'power2.out', stagger: .05, immediateRender: false }, 31.44);
tl.fromTo('#mkCore', { scale: .15, autoAlpha: 0 },
  { scale: 1.12, autoAlpha: 1, duration: .58, ease: 'back.out(2)', immediateRender: false }, 31.4);
tl.to('#mkCore', { scale: 1, duration: .34, ease: 'sine.out' }, 31.98);
tl.to('#dotClose', { scale: .5, duration: .42, ease: 'power2.out' }, 31.46);

/* each dot grows from its own centre (radius attr, not scale, keeps it on its ring) */
tl.fromTo(mkDots, { attr: { r: 0 }, opacity: 0 },
  { attr: { r: (i, el) => +el.dataset.r }, opacity: 1, duration: .5, stagger: .032, ease: 'back.out(2.4)', immediateRender: false }, 31.5);

/* dots flare lime in a ripple, then settle back to steel */
tl.to(mkDots, { attr: { r: (i, el) => +el.dataset.r * 1.42 }, fill: '#baf956', duration: .17, stagger: .027, ease: 'power2.out' }, 32.02);
tl.to(mkDots, { attr: { r: (i, el) => +el.dataset.r }, fill: '#b9c7d4', duration: .46, stagger: .027, ease: 'power2.inOut' }, 32.24);

/* wordmark + tagline arrive under the mark */
inUp(tl, charsW, '#wordmark', 31.9, { dur: .68, st: .034 });
inUp(tl, charsTag, '#tagline', 32.46, { dur: .46, st: .009 });

/* resolve everything back into the single lime point */
outUp(tl, charsW, '#wordmark', 34.0, { dur: .3, st: .012 });
tl.to('#tagline', { autoAlpha: 0, y: -12, duration: .26, ease: 'power2.in' }, 34.05);
blurTween(tl, '#tagline', 34.02, 0, 26, .34, VERT);

tl.to('#markSvg', { scale: .34, rotation: 16, duration: .54, ease: 'power3.in' }, 34.02);
tl.to(mkDots, { attr: { r: 0 }, opacity: 0, duration: .36, stagger: { each: .011, from: 'end' }, ease: 'power2.in' }, 34.02);
tl.to('.mk-ring,.mk-orbit', { autoAlpha: 0, duration: .38, ease: 'power1.in' }, 34.1);
tl.to('#mkCore', { scale: .45, autoAlpha: 0, duration: .42, ease: 'power2.in' }, 34.1);
tl.set('#markWrap', { autoAlpha: 0 }, 34.56);
tl.set(['#wordmark', '#tagline'], { autoAlpha: 0 }, 34.48);

tl.to('#dotClose', { autoAlpha: 1, scale: 1.18, duration: .4, ease: 'power3.out' }, 34.12);
tl.to('#dotClose', { scale: 1, duration: .26, ease: 'sine.out' }, 34.52);
tl.set('#dotClose', { autoAlpha: 0 }, 34.99);

/* ============================================================
   Render loop (canvas grain + blooms are functions of timeline time)
   ============================================================ */
function render(t) { drawGrain(t); drawBlooms(t); }
gsap.ticker.add(() => {
  render(tl.time());
  if (!tl.paused() && !audio.paused) {
    const t = tl.time();
    if (Math.abs(audio.currentTime - t) > .16) { try { audio.currentTime = t; } catch (e) {} }
  }
  if (!$('#ui').classList.contains('on')) return;
  if (!scrubbing) $('#scrub').value = Math.round((tl.time() / DURATION) * 1000);
  $('#clock').textContent = tl.time().toFixed(2) + 's';
});

/* ============================================================
   Audio + autoplay + loop
   ============================================================ */
const audio = $('#music');
audio.volume = 1;
function playAudioFrom(t) {
  try { audio.currentTime = t; } catch (e) {}
  const p = audio.play();
  return p && p.catch ? p : Promise.resolve();
}
let armingAudio = false;
function armForFirstGesture() {
  if (armingAudio) return;
  armingAudio = true;
  tl.pause(0);
  try { audio.pause(); audio.currentTime = 0; } catch (e) {}
  render(0);
  const kick = (e) => {
    if (e && e.type === 'keydown' && e.repeat) return;
    removeEventListener('pointerdown', kick, true);
    removeEventListener('keydown', kick, true);
    armingAudio = false;
    audio.loop = true;
    playAudioFrom(0).catch(() => {});
    tl.play(0);
  };
  addEventListener('pointerdown', kick, true);
  addEventListener('keydown', kick, true);
}

tl.repeat(-1);
tl.eventCallback('onRepeat', () => {
  if (audio.paused) return;
  try { audio.currentTime = 0; } catch (e) {}
  const p = audio.play(); if (p && p.catch) p.catch(() => {});
});

/* ============================================================
   Developer panel (?debug=1), clean mode (?clean=1), OPENER API
   ============================================================ */
const uiOn = Q.has('debug') || Q.has('demo');
const clean = Q.has('clean') && !uiOn;
if (uiOn) $('#ui').classList.add('on');
let scrubbing = false;
const scrub = $('#scrub');
function seek(t) {
  t = Math.max(0, Math.min(DURATION, +t || 0));
  tl.pause();
  tl.time(t, false);
  if (gsap.ticker.tick) { try { gsap.ticker.tick(); } catch (e) {} }
  render(t);
  if (uiOn) { scrub.value = Math.round((t / DURATION) * 1000); $('#clock').textContent = t.toFixed(2) + 's'; }
}
window.OPENER = { W, H, DURATION, tl, seek, ready: false };

if (uiOn) {
  const bPlay = $('#btn-play'), bRestart = $('#btn-restart');
  const syncBtn = () => { bPlay.textContent = tl.paused() ? 'Play' : 'Pause'; };
  bPlay.addEventListener('click', () => {
    if (tl.paused()) {
      audio.loop = true;
      if (tl.time() >= DURATION - .05) { tl.time(0, false); try { audio.currentTime = 0; } catch (e) {} }
      playAudioFrom(tl.time()).catch(() => {});
      tl.play(); syncBtn();
    } else { tl.pause(); audio.pause(); syncBtn(); }
  });
  bRestart.addEventListener('click', () => {
    audio.loop = true;
    try { audio.currentTime = 0; } catch (e) {}
    playAudioFrom(0).catch(() => {});
    tl.play(0); syncBtn();
  });
  scrub.addEventListener('pointerdown', () => { scrubbing = true; });
  addEventListener('pointerup', () => { scrubbing = false; });
  scrub.addEventListener('input', () => {
    tl.pause(); audio.pause(); syncBtn();
    const t = +scrub.value / 1000 * DURATION;
    seek(t); try { audio.currentTime = t; } catch (e) {}
  });
  tl.eventCallback('onComplete', syncBtn);
  addEventListener('keydown', (e) => {
    if (/^[rR]$/.test(e.key) && !e.repeat) { bRestart.click(); }
  });
  syncBtn();
}

/* first paint */
seek(0);
window.OPENER.ready = true;

/* ============================================================
   Boot: play with sound; if the browser blocks audio, hold at
   frame 0 until the first click/key (no on-screen prompt).
   ============================================================ */
if (clean) {
  /* ?clean=1: held for snapshots / export; OPENER.seek(t) drives frames */
} else if (uiOn) {
  /* debug starts paused on the first frame */
} else {
  audio.loop = true;
  const startShow = () => {
    tl.play(0);
    playAudioFrom(0).catch(() => armForFirstGesture());
  };
  startShow();
}
