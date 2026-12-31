"""Pitch and loudness tracking.

Training and live playing share this code. Every frame looks only at past
samples, so what the model learns offline is what it receives live.
"""

from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 48000
HOP = 480  # 10 ms
FRAME = 2048
FMIN, FMAX = 60.0, 2000.0
MIN_DB = -100.0

_TAU_MAX = int(SR / FMIN)
_TAU_MIN = int(SR / FMAX)
_WIN = FRAME - _TAU_MAX
_NFFT = 4096
_HANN = np.hanning(FRAME)


def _a_weighting():
    f2 = np.fft.rfftfreq(FRAME, 1 / SR) ** 2
    num = 12194.0**2 * f2**2
    den = (f2 + 20.6**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)) * (f2 + 12194.0**2)
    return (num / den * 10 ** (2.0 / 20)) ** 2


_A_POWER = _a_weighting()


def load_audio(path):
    """Read any soundfile-supported file as mono float32 at SR."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    return as_mono(x, sr)


def as_mono(x, sr):
    """(samples, channels) at any rate to mono float32 at SR."""
    x = x.mean(axis=1)
    if sr != SR:
        g = gcd(sr, SR)
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def loudness(frames):
    """A-weighted level in dB for each row of (n, FRAME)."""
    power = np.abs(np.fft.rfft(frames * _HANN, axis=1)) ** 2 * _A_POWER
    mean_sq = 2 * power.sum(axis=1) / (FRAME * np.sum(_HANN**2))
    return np.maximum(10 * np.log10(mean_sq + 1e-20), MIN_DB)


def pitch(frames, threshold=0.15):
    """YIN pitch for each row of (n, FRAME). Returns (f0 in Hz, confidence 0..1)."""
    n = len(frames)
    x = frames.astype(np.float64)
    head = np.fft.rfft(x[:, :_WIN], _NFFT)
    full = np.fft.rfft(x, _NFFT)
    corr = np.fft.irfft(np.conj(head) * full, _NFFT)[:, : _TAU_MAX + 1]
    csum = np.concatenate([np.zeros((n, 1)), np.cumsum(x**2, axis=1)], axis=1)
    taus = np.arange(_TAU_MAX + 1)
    energy = csum[:, taus + _WIN] - csum[:, taus]
    diff = np.maximum(energy[:, :1] + energy - 2 * corr, 0)
    running = np.cumsum(diff[:, 1:], axis=1)
    cmnd = np.ones_like(diff)
    cmnd[:, 1:] = diff[:, 1:] * taus[1:] / np.maximum(running, 1e-12)

    f0, conf = np.zeros(n), np.zeros(n)
    for i in range(n):
        c = cmnd[i]
        if energy[i, 0] < 1e-9:
            continue
        below = np.flatnonzero(c[_TAU_MIN:_TAU_MAX] < threshold)
        if len(below):
            t = _TAU_MIN + below[0]
            while t + 1 < _TAU_MAX and c[t + 1] < c[t]:
                t += 1
        else:
            t = _TAU_MIN + int(np.argmin(c[_TAU_MIN:_TAU_MAX]))
        a, b, d = c[t - 1], c[t], c[t + 1]
        curve = a - 2 * b + d
        shift = np.clip(0.5 * (a - d) / curve, -1, 1) if curve > 1e-12 else 0.0
        f0[i] = SR / (t + shift)
        # Also require real similarity one period later, so a sound that has
        # only just started is not mistaken for a pitched one.
        same = 2 * corr[i, t] / (energy[i, 0] + energy[i, t])
        conf[i] = np.clip(min(1 - b, same), 0, 1)
    return f0, conf


def frame_audio(x):
    """Causal frames: row t ends at sample (t + 1) * HOP."""
    n = len(x) // HOP
    padded = np.concatenate([np.zeros(FRAME - HOP, np.float32), x[: n * HOP]])
    return np.lib.stride_tricks.sliding_window_view(padded, FRAME)[::HOP][:n]


def analyze(x, chunk=2000):
    """Returns f0, confidence and loudness arrays, one value per hop."""
    frames = frame_audio(x)
    f0s, confs, louds = [], [], []
    for i in range(0, len(frames), chunk):
        part = frames[i : i + chunk]
        f0, conf = pitch(part)
        f0s.append(f0)
        confs.append(conf)
        louds.append(loudness(part))
    if not f0s:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    return np.concatenate(f0s), np.concatenate(confs), np.concatenate(louds)


def hz_to_midi(f):
    return 69 + 12 * np.log2(np.maximum(f, 1e-3) / 440.0)


def midi_to_hz(m):
    return 440.0 * 2 ** ((np.asarray(m) - 69) / 12)
