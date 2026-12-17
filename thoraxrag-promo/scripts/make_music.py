"""Deterministic 35.0 s light ambient bed for the ThoraxRAG promo.

96 BPM, 14 bars of 4/4 (= 35.0 s), D major.
Warm pad + felt-key arpeggio + soft bass + brush shaker + airy chimes.
Pure numpy/scipy synthesis, no samples. Output: assets/music.wav -> assets/music.mp3
"""
from __future__ import annotations

import os
import shutil
import subprocess
import wave

import numpy as np
from scipy import signal

SR = 44100
DUR = 35.0
N = int(round(SR * DUR))
BEAT = 60.0 / 96.0
BAR = 4 * BEAT
EIGHTH = BEAT / 2
rng = np.random.default_rng(170917)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets")


def hz(m: float) -> float:
    return 440.0 * 2.0 ** ((m - 69.0) / 12.0)


def place(buf, start, sig):
    """Add mono/stereo signal into stereo buffer at start seconds."""
    i0 = int(round(start * SR))
    if i0 >= N or i0 < 0:
        return
    n = min(len(sig), N - i0)
    if n <= 0:
        return
    if sig.ndim == 1:
        buf[i0:i0 + n, 0] += sig[:n]
        buf[i0:i0 + n, 1] += sig[:n]
    else:
        buf[i0:i0 + n] += sig[:n]


def env_adsr(n, a, d, s, r, curve=2.0):
    a_n, d_n, r_n = int(a * SR), int(d * SR), int(r * SR)
    a_n = min(a_n, max(n - 1, 0))
    d_n = min(d_n, max(n - a_n - 1, 0))
    r_n = min(r_n, max(n - a_n - d_n, 0))
    s_n = max(0, n - a_n - d_n - r_n)
    parts = []
    if a_n:
        parts.append(np.linspace(0, 1, a_n) ** (1.0 / curve))
    if d_n:
        parts.append(s + (1 - s) * np.exp(-np.linspace(0, 4, d_n)))
    if s_n:
        parts.append(np.full(s_n, s))
    if r_n:
        parts.append(s * np.exp(-(np.linspace(0, 5, r_n) ** 1.4)))
    env = np.concatenate(parts) if parts else np.zeros(0)
    if len(env) < n:
        env = np.concatenate([env, np.zeros(n - len(env))])
    return env[:n]


def pan_stereo(sig, pan=0.0, width=0.0):
    p = float(np.clip(pan, -1, 1))
    gain_l = np.cos((p + 1) * np.pi / 4)
    gain_r = np.sin((p + 1) * np.pi / 4)
    out = np.stack([sig * gain_l, sig * gain_r], axis=1)
    if width > 0:
        d = int((0.007 + 0.005 * abs(p)) * SR * width)
        if d > 0 and d < len(sig):
            out[d:, 0] = out[:-d, 0]
    return out


def lp(x, cutoff, order=2):
    sos = signal.butter(order, cutoff, btype="low", fs=SR, output="sos")
    return signal.sosfilt(sos, x, axis=0)


def hp(x, cutoff, order=2):
    sos = signal.butter(order, cutoff, btype="high", fs=SR, output="sos")
    return signal.sosfilt(sos, x, axis=0)


def bp(x, lo, hi, order=2):
    sos = signal.butter(order, [lo, hi], btype="band", fs=SR, output="sos")
    return signal.sosfilt(sos, x, axis=0)


# --------------------------------------------------------------------------
# Harmony: 14 bars, one chord per bar
# --------------------------------------------------------------------------
CHORDS = [
    # pad voicings (MIDI), bass root, arpeggio notes (8 eighths)
    ([50, 57, 62, 66, 64], 38, [62, 66, 69, 76, 69, 66, 64, 69], 0.80),   # 1  Dadd9
    ([47, 54, 57, 62, 66], 35, [59, 62, 66, 71, 66, 62, 69, 66], 0.86),   # 2  Bm7
    ([43, 50, 59, 62, 66], 31, [55, 59, 62, 67, 66, 62, 59, 67], 0.92),   # 3  Gmaj7
    ([45, 52, 57, 62, 64], 33, [57, 62, 64, 69, 67, 64, 62, 69], 0.94),   # 4  A7sus4
    ([50, 57, 64, 66, 69], 38, [62, 66, 69, 76, 74, 69, 78, 69], 1.00),   # 5  Dadd9 (lift)
    ([42, 54, 61, 64, 69], 42, [66, 69, 73, 76, 73, 69, 76, 69], 1.00),   # 6  F#m7
    ([47, 54, 57, 62, 66], 35, [59, 62, 66, 71, 74, 71, 66, 74], 1.00),   # 7  Bm7
    ([43, 50, 59, 62, 66], 31, [55, 59, 62, 67, 71, 69, 67, 74], 1.00),   # 8  Gmaj9
    ([40, 47, 55, 62, 66], 40, [64, 67, 71, 74, 76, 74, 71, 67], 0.96),   # 9  Em9
    ([45, 52, 59, 61, 66], 33, [57, 64, 66, 73, 71, 66, 64, 69], 0.94),   # 10 A6/9
    ([42, 50, 57, 62, 66], 42, [54, 57, 62, 66, 69, 66, 62, 69], 0.92),   # 11 D/F#
    ([47, 54, 57, 62, 66], 35, [71, 74, 66, 62, 71, 69, 66, 62], 0.86),   # 12 Bm7
    ([43, 50, 59, 62, 66], 31, [55, 59, 62, 67, 71, 74, 69, 67], 0.78),   # 13 Gmaj7
    ([50, 57, 62, 66, 64], 38, [62, 66, 69, 74, 76, 74, 69, 66], 0.72),   # 14 Dadd9
]

pad_buf = np.zeros((N, 2))
keys_buf = np.zeros((N, 2))
bass_buf = np.zeros((N, 2))
shaker_buf = np.zeros((N, 2))
chime_buf = np.zeros((N, 2))
fx_buf = np.zeros((N, 2))


def make_pad_note(midi, dur, amp, idx):
    f = hz(midi)
    n = int((dur + 2.2) * SR)
    t = np.arange(n) / SR
    sig = np.zeros(n)
    # soft, warm additive tone: slowly opening harmonics
    for h, ha in ((1, 1.0), (2, 0.34), (3, 0.15), (4, 0.07), (5, 0.035), (6, 0.02)):
        sig += ha * np.sin(2 * np.pi * f * h * t + 0.3 * h) * np.exp(-t * (0.05 + 0.01 * h))
    # slow chorus / detune
    det = 2 ** (5.0 / 1200.0)
    sig += 0.5 * np.sin(2 * np.pi * f * det * t + 1.1)
    sig += 0.5 * np.sin(2 * np.pi * f / det * t + 2.0)
    sig *= 1.0 + 0.08 * np.sin(2 * np.pi * 0.11 * t + idx * 1.7)
    env = env_adsr(n, 1.25, 1.0, 0.82, 2.2, curve=2.2)
    sig *= env * amp / 3.0
    pan = (-0.55, 0.45, -0.2, 0.3, 0.0)[idx % 5]
    return pan_stereo(sig, pan, width=0.6)


def make_key_note(midi, amp, bright=1.0):
    """Felt-piano / soft electric piano tone, single note with velocity."""
    f = hz(midi)
    dur = 2.6
    n = int(dur * SR)
    t = np.arange(n) / SR
    # slight inharmonicity, quick attack, long felt decay
    sig = np.zeros(n)
    partials = ((1, 1.0, 1.7), (2, 0.42, 2.8), (3, 0.2 * bright, 4.2), (4, 0.1 * bright, 6.0), (5, 0.05 * bright, 8.5), (6.02, 0.03 * bright, 11.0))
    for mult, a, dec in partials:
        sig += a * np.sin(2 * np.pi * f * mult * t + 0.2 * mult) * np.exp(-t * dec)
    # gentle hammer thump
    thump_n = int(0.03 * SR)
    thump = rng.standard_normal(thump_n) * np.linspace(1, 0, thump_n) ** 2
    thump = lp(thump, 1000) * 0.05
    sig[:thump_n] += thump
    atk = 0.012
    env = np.minimum(t / atk, 1.0) * np.exp(-t * 0.85)
    # smooth release at tail
    rel = int(0.25 * SR)
    env[-rel:] *= np.linspace(1, 0, rel) ** 1.5
    sig *= env * amp
    return sig


def make_bass_note(midi, dur, amp):
    f = hz(midi)
    n = int((dur + 0.8) * SR)
    t = np.arange(n) / SR
    sig = np.zeros(n)
    for h, ha in ((1, 1.0), (2, 0.55), (3, 0.22), (4, 0.08)):
        sig += ha * np.sin(2 * np.pi * f * h * t + 0.1 * h)
    env = env_adsr(n, 0.08, 0.5, 0.7, 1.0, curve=1.6)
    # gentle re-articulation decay
    env *= 0.55 + 0.45 * np.exp(-t * 1.4)
    return sig * env * amp


def make_chime(midi, amp, dur=3.2):
    f = hz(midi)
    n = int(dur * SR)
    t = np.arange(n) / SR
    sig = np.zeros(n)
    for mult, a, dec in ((1, 1.0, 1.5), (2.01, 0.34, 2.4), (3.03, 0.16, 3.4), (4.07, 0.08, 5.0), (5.42, 0.035, 7.0)):
        sig += a * np.sin(2 * np.pi * f * mult * t + mult) * np.exp(-t * dec)
    env = np.minimum(t / 0.006, 1.0) * np.minimum((dur - t) / 0.5, 1.0)
    return sig * env * amp


# --------------------------------------------------------------------------
# Render layers
# --------------------------------------------------------------------------
for b, (pad_notes, bass_root, arp, inten) in enumerate(CHORDS):
    t0 = b * BAR
    # --- warm pad: sustained chord, slightly overlapping the next bar
    for j, m in enumerate(pad_notes):
        nt = make_pad_note(m, BAR, 0.070 * inten, j)
        place(pad_buf, t0, nt)
    # --- felt-key arpeggio
    if b == 0:
        active = [0, 2, 3, 5, 7]
        vel = 0.78
    elif b == 1:
        active = [0, 2, 3, 4, 5, 7]
        vel = 0.84
    elif b in (12, 13):
        active = [0, 1, 2, 4, 6] if b == 12 else [0, 2, 3, 4]
        vel = 0.82
    else:
        active = list(range(8))
        vel = 0.96 if b < 4 else 1.0
    accents = [1.0, 0.66, 0.86, 0.64, 1.06, 0.7, 0.84, 0.68]
    for i in active:
        m = arp[i]
        if b == 13 and i == 4:
            m += 0  # final resolution lands on D4 ring
        amp = 0.090 * vel * accents[i] * (0.88 + 0.12 * inten)
        nt = make_key_note(m, amp, bright=0.8 + 0.3 * inten)
        pan = -0.28 if i % 2 == 0 else 0.24
        seg = pan_stereo(nt, pan, width=0.35)
        place(keys_buf, t0 + i * EIGHTH + (0.006 if i % 2 else -0.004), seg)
    # --- soft bass
    bass_amp = 0.150 if b < 4 else (0.185 if b < 12 else 0.150)
    place(bass_buf, t0, make_bass_note(bass_root, BAR * 0.9, bass_amp))
    if 4 <= b <= 11:
        place(bass_buf, t0 + 2.5 * BEAT, make_bass_note(bass_root, BEAT * 0.95, bass_amp * 0.55))

# --- brush shaker, from bar 2 (soft) and full from bar 5
first_shaker_bar, last_shaker_bar = 1, 13
for b in range(first_shaker_bar, last_shaker_bar + 1):
    for i in range(8):
        t = b * BAR + i * EIGHTH
        if t > 33.4:
            continue
        level = 0.55 if b < 4 else 0.95
        acc = 0.95 if i % 2 == 1 else 0.45
        if b == 13 and i > 3:
            continue
        nlen = int(0.085 * SR)
        tt = np.arange(nlen) / SR
        noise = rng.standard_normal(nlen)
        noise = bp(noise, 5200, 11500)
        env = np.minimum(tt / 0.004, 1.0) * np.exp(-tt * 62)
        seg = noise * env * 0.050 * level * acc
        pan = 0.26 if i % 2 == 1 else -0.2
        place(shaker_buf, t + 0.004 * np.sin(i * 1.7), pan_stereo(seg, pan, width=0.2))

# --- airy chimes: opening, lift at 10.0 s, resolve at 30.0 s
CHIME_EVENTS = [
    (0.00, 81, 0.50), (2.50, 74, 0.30), (5.00, 86, 0.46), (7.50, 81, 0.34),
    (10.00, 88, 0.78), (11.25, 86, 0.46), (12.50, 81, 0.44), (13.75, 78, 0.34),
    (15.00, 86, 0.46), (16.25, 83, 0.38), (17.50, 78, 0.46), (18.75, 81, 0.32),
    (20.00, 88, 0.60), (21.25, 83, 0.42), (22.50, 85, 0.42), (23.75, 81, 0.34),
    (25.00, 86, 0.42), (26.25, 81, 0.34), (27.50, 83, 0.42), (28.75, 78, 0.32),
    (30.00, 86, 0.74), (30.625, 81, 0.36), (31.25, 90, 0.42), (32.50, 86, 0.40),
    (33.75, 81, 0.28),
]
for k, (t, m, a) in enumerate(CHIME_EVENTS):
    seg = make_chime(m, 0.085 * a, dur=3.4)
    pan = 0.34 if k % 2 == 0 else -0.30
    place(chime_buf, t, pan_stereo(seg, pan, width=0.5))

# --- air: soft riser into the lift at 10.0 s, and a breath into the resolve
def air_riser(t_start, t_end, peak, hp_lo=900.0):
    n = int((t_end - t_start) * SR)
    tt = np.arange(n) / SR
    noise = rng.standard_normal((n, 2))
    noise = hp(noise, hp_lo)
    env = (tt / (t_end - t_start)) ** 2.4
    rel = int(0.12 * SR)
    env[-rel:] *= np.linspace(1, 0, rel) ** 1.2
    seg = noise * env[:, None] * peak
    place(fx_buf, t_start, seg)


air_riser(8.5, 10.0, 0.052)
air_riser(29.15, 29.98, 0.030, hp_lo=1400.0)

# --------------------------------------------------------------------------
# Tone shaping, space, mix
# --------------------------------------------------------------------------
pad_buf = lp(pad_buf, 2300, 2)
keys_buf = lp(keys_buf, 5600, 1)
bass_buf = lp(bass_buf, 380, 2)
shaker_buf = hp(shaker_buf, 3800, 2)
chime_buf = hp(chime_buf, 500, 1)

def make_ir(seconds=2.6, tau=0.55, cutoff=4200):
    n = int(seconds * SR)
    tt = np.arange(n) / SR
    ir = rng.standard_normal((n, 2)) * np.exp(-tt / tau)[:, None]
    ir = lp(ir, cutoff, 2)
    # early reflections feel
    for delay, gain in ((0.018, 0.5), (0.031, 0.36), (0.047, 0.28), (0.071, 0.2)):
        i = int(delay * SR)
        ir[i:i + 200, 0] += gain * np.linspace(1, 0, 200)
        ir[i + 37:i + 237, 1] += gain * 0.9 * np.linspace(1, 0, 200)
    ir /= np.sqrt(np.sum(ir ** 2, axis=0, keepdims=True))
    return ir


def reverb(send, ir, wet_gain):
    wet = np.zeros_like(send)
    for ch in range(2):
        w = signal.fftconvolve(send[:, ch], ir[:, ch], mode="full")[:N]
        wet[:, ch] = w * wet_gain
    return wet


ir = make_ir()
send = pad_buf * 0.42 + keys_buf * 0.46 + chime_buf * 1.00 + shaker_buf * 0.25 + fx_buf * 0.6 + bass_buf * 0.03
wet = reverb(send, ir, 0.60)
dry = pad_buf * 0.95 + keys_buf * 1.0 + bass_buf * 1.0 + shaker_buf * 0.9 + chime_buf * 0.95 + fx_buf * 1.0
mix = dry + wet

# gentle high-pass to clean sub rumble, then level
mix = hp(mix, 28, 2)
# slow fade in/out so loop restart is click-free
fade_in = int(0.04 * SR)
fade_out = int(1.6 * SR)
mix[:fade_in] *= np.linspace(0, 1, fade_in)[:, None] ** 1.0
mix[-fade_out:] *= np.linspace(1, 0, fade_out)[:, None] ** 1.4

peak = np.max(np.abs(mix))
mix = mix / peak
rms = np.sqrt(np.mean(mix ** 2))
TARGET_RMS = 0.078  # roughly -18.8 dBFS RMS, a light bed under narration-free video
mix *= TARGET_RMS / rms
mix = np.tanh(mix * 1.0)  # extremely gentle glue
mix *= 0.70 / np.max(np.abs(mix))

os.makedirs(ASSETS, exist_ok=True)
wav_path = os.path.join(ASSETS, "music.wav")
mp3_path = os.path.join(ASSETS, "music.mp3")

pcm = np.int16(np.clip(mix, -1, 1) * 32767)
with wave.open(wav_path, "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())

ffmpeg = shutil.which("ffmpeg")
if ffmpeg is None:
    raise SystemExit("ffmpeg not found on PATH; install it to encode the mp3")
subprocess.run(  # noqa: S603 -- fixed argv, no shell, resolved executable path
    [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", wav_path,
        "-codec:a", "libmp3lame", "-b:a", "192k", "-ar", "44100", "-ac", "2",
        "-t", "35.000", "-id3v2_version", "3",
        "-metadata", "title=ThoraxRAG - Through the aperture",
        "-metadata", "artist=Original synthesized bed (numpy/scipy)",
        mp3_path,
    ],
    check=True,
)
os.remove(wav_path)

def db(x):
    return 20 * np.log10(max(x, 1e-9))


print(f"samples={N} dur={N/SR:.3f}s peak={db(np.max(np.abs(mix))):.2f} dBFS rms={db(np.sqrt(np.mean(mix**2))):.2f} dBFS")
print("mp3 bytes:", os.path.getsize(mp3_path))



