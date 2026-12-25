#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P3 公共件：前端增强、参考型客观指标（MCD / 共振峰距离 / F0 RMSE）与产物落盘。

增强后的音频统一写入 runs/enhanced/<variant>/wav/<id>.wav，供
whisper_common.build_features 与 p3_eval 复用。
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import REPO, abs_path  # noqa: E402

ENH_DIR = REPO / "runs" / "enhanced"
FS = 16000
HOP = 160


def enh_path(variant: str, uid: str) -> Path:
    d = ENH_DIR / variant / "wav"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{uid}.wav"


def save_enh(variant: str, uid: str, y: np.ndarray) -> None:
    import soundfile as sf

    y = np.asarray(y, dtype=np.float32)
    peak = np.abs(y).max()
    if peak > 0.99:
        y = y * (0.99 / peak)
    sf.write(str(enh_path(variant, uid)), y, FS, subtype="PCM_16")


# --------------------------------------------------------------------------- #
# E1: physical inverse stretching
# --------------------------------------------------------------------------- #
def warp_physical(x: np.ndarray, alpha: float, preserve_duration: bool = True) -> np.ndarray:
    """Divide every frequency (formants AND F0) by alpha, keeping the duration.

    Verified empirically on this librosa build: resample(orig_sr=FS/a, target_sr=FS)
    scales frequencies by a/FS*FS -> 1/a and the duration by a; the phase vocoder
    then compresses time back by a without touching the lowered formants.
    (alpha > 1 = helium-style inverse stretching, i.e. moving formants DOWN.)
    """
    import librosa

    if alpha == 1.0:
        return x.astype(np.float32)
    y = librosa.resample(x.astype(np.float32), orig_sr=int(round(FS / alpha)), target_sr=FS)
    if preserve_duration:
        y = librosa.effects.time_stretch(y, rate=alpha)
    return y.astype(np.float32)


# --------------------------------------------------------------------------- #
# reference metrics (only meaningful because the corpus is strictly parallel)
# --------------------------------------------------------------------------- #
def mfcc_seq(x: np.ndarray, n_mfcc: int = 13):
    import librosa

    if x.ndim > 1:
        x = x.mean(axis=1)
    return librosa.feature.mfcc(y=x.astype(np.float32), sr=FS, n_mfcc=n_mfcc,
                                n_fft=400, hop_length=HOP, n_mels=40, fmin=50, fmax=7600)


def mcd_aligned(x_ref: np.ndarray, x_est: np.ndarray, use_c0: bool = False) -> float:
    """DTW-aligned mel-cepstral distortion between a pair (same text)."""
    import librosa

    a, b = mfcc_seq(x_ref), mfcc_seq(x_est)
    if not use_c0:
        a, b = a[1:], b[1:]
    _, wp = librosa.sequence.dtw(X=a, Y=b, metric="euclidean", subseq=False)
    wp = wp[::-1]
    d = a[:, wp[:, 0]] - b[:, wp[:, 1]]
    return float(np.mean(np.sqrt(2.0 * np.sum(d ** 2, axis=0))))


def f0_rmse(x_ref: np.ndarray, x_est: np.ndarray) -> float:
    """log-F0 RMSE on DTW-aligned voiced frames (semitones)."""
    import librosa

    def f0(x):
        f = librosa.yin(x.astype(np.float32), fmin=60, fmax=400, sr=FS, hop_length=HOP)
        return f
    a, b = f0(x_ref), f0(x_est)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    m = (a > 0) & (b > 0)
    if m.sum() < 5:
        return float("nan")
    return float(np.sqrt(np.mean((12 * np.log2(a[m] / b[m])) ** 2)))


def formants(x: np.ndarray, n_fmt: int = 3) -> list:
    """Median LPC formants over voiced frames (same estimator as P2)."""
    from scipy.linalg import solve_toeplitz

    if x.ndim > 1:
        x = x.mean(axis=1)
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    p = np.abs(x).max()
    if p <= 0 or len(x) < 1200:
        return []
    x = x / p
    order = 16
    frame, hop = 400, HOP
    n = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    fr = x[idx] * np.hamming(frame)[None, :]
    pre = np.empty_like(fr)
    pre[:, 0] = fr[:, 0]
    pre[:, 1:] = fr[:, 1:] - 0.97 * fr[:, :-1]
    energy = (fr ** 2).mean(axis=1)
    ethr = max(energy.max() * 1e-3, 1e-10)
    out = []
    for i in range(len(fr)):
        if energy[i] < ethr:
            continue
        s = pre[i] - pre[i].mean()
        ac = np.correlate(s, s, "full")[len(s) - 1:]
        if ac[0] <= 0:
            continue
        ac = ac / ac[0]
        lo, hi = int(FS / 400), int(FS / 60)
        seg = ac[lo:hi]
        if len(seg) == 0 or seg.max() < 0.3:
            continue
        r = ac[: order + 1]
        try:
            a = solve_toeplitz((r[:order], r[:order]), -r[1: order + 1])
        except Exception:
            continue
        roots = np.roots(np.concatenate([[1.0], a]))
        roots = roots[np.imag(roots) > 1e-9]
        if len(roots) < 3:
            continue
        f = np.angle(roots) / (2 * np.pi) * FS
        bw = -0.5 * (FS / (2 * np.pi)) * np.log(np.abs(roots) + 1e-20)
        ok = (bw > 0) & (bw < 500) & (f > 90) & (f < 5600)
        f = np.sort(f[ok])
        if len(f) < 3:
            continue
        out.append(f[:3])
    if len(out) < 5:
        return []
    return [float(v) for v in np.median(np.stack(out), axis=0)]


def load_wav(path) -> np.ndarray:
    import soundfile as sf

    x, _ = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x
