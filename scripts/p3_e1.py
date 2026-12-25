#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P3-E1 · 物理规则反拉伸（零训练，完全可解释）.

两种实现：
  e1a  resample 式整体反拉伸：所有频率（共振峰 + F0）同时除以 alpha，时长用相位声码器还原
  e1b  STFT 幅度谱频率轴压缩 + 保留原相位：只把共振峰下移 alpha，F0 谐波位置不变

先在平衡子集上扫 alpha（以 MCD/F0-RMSE 为参考型指标，因为语料严格平行），
再按最优 alpha 生成全量增强音频。

    python scripts/p3_e1.py sweep [--per-group 60]
    python scripts/p3_e1.py apply --variant e1a --alpha 1.3 [--group G110]
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DIR_RESULTS, abs_path, load_jsonl, load_utterances, log, save_json, save_jsonl  # noqa: E402
from p3_common import FS, load_wav, mcd_aligned, save_enh, warp_physical  # noqa: E402

OUT = DIR_RESULTS / "p3"
NFFT = 512
HOP = 160


def warp_stft(x: np.ndarray, alpha: float) -> np.ndarray:
    """Move every spectral feature down by alpha while keeping the original phase."""
    import librosa

    if alpha == 1.0:
        return x.astype(np.float32)
    D = librosa.stft(x.astype(np.float32), n_fft=NFFT, hop_length=HOP)
    mag, phase = np.abs(D), np.angle(D)
    freqs = np.fft.rfftfreq(NFFT, 1 / FS)
    src = np.clip(freqs * alpha, 0, freqs[-1])
    new = np.empty_like(mag)
    for t in range(mag.shape[1]):
        new[:, t] = np.interp(src, freqs, mag[:, t])
    D2 = new * np.exp(1j * phase)
    y = librosa.istft(D2, hop_length=HOP, length=len(x))
    return y.astype(np.float32)


def warp_stft_complex(x: np.ndarray, alpha: float) -> np.ndarray:
    """Naive frequency-axis resampling of the COMPLEX STFT (magnitude AND phase).

    Contrast with warp_stft(), which keeps the original phase. Comparing the two
    isolates the contribution of phase preservation.
    """
    import librosa

    if alpha == 1.0:
        return x.astype(np.float32)
    D = librosa.stft(x.astype(np.float32), n_fft=NFFT, hop_length=HOP)
    freqs = np.fft.rfftfreq(NFFT, 1 / FS)
    src = np.clip(freqs * alpha, 0, freqs[-1])
    out = np.empty_like(D)
    for t in range(D.shape[1]):
        out[:, t] = (np.interp(src, freqs, D[:, t].real)
                     + 1j * np.interp(src, freqs, D[:, t].imag))
    y = librosa.istft(out, hop_length=HOP, length=len(x))
    return y.astype(np.float32)


def warp_stft_phase(x: np.ndarray, alpha: float) -> np.ndarray:
    """Warp magnitude AND unwrapped phase along frequency (clean phase ablation).

    Together with warp_stft() -- same magnitude warp, original phase -- this
    isolates exactly what preserving the original phase contributes.
    """
    import librosa

    if alpha == 1.0:
        return x.astype(np.float32)
    D = librosa.stft(x.astype(np.float32), n_fft=NFFT, hop_length=HOP)
    freqs = np.fft.rfftfreq(NFFT, 1 / FS)
    src = np.clip(freqs * alpha, 0, freqs[-1])
    mag = np.abs(D)
    ph = np.unwrap(np.angle(D), axis=0)
    out = np.empty_like(D)
    for t in range(D.shape[1]):
        out[:, t] = (np.interp(src, freqs, mag[:, t])
                     * np.exp(1j * np.interp(src, freqs, ph[:, t])))
    y = librosa.istft(out, hop_length=HOP, length=len(x))
    return y.astype(np.float32)


def _job(args):
    uid, hel, nor, alphas, variants = args
    out = {"id": uid}
    try:
        xh = load_wav(hel)
        xn = load_wav(nor)
        for v in variants:
            for a in alphas:
                y = apply_variant_fn(v, xh, a)
                key = f"{v}@{a:.2f}"
                out[key] = {"mcd": mcd_aligned(xn, y)}
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def sweep(per_group: int, alphas, variants, workers: int) -> None:
    import multiprocessing as mp

    utts = [u for u in load_utterances() if u.paired]
    by = defaultdict(list)
    for u in utts:
        by[u.group].append(u)
    sel = [u for g in by for u in by[g][:per_group]]
    log(f"E1 sweep: {len(sel)} pairs, alphas={alphas}, variants={variants}")

    path = OUT / "e1_sweep.jsonl"
    done = {r["id"] for r in load_jsonl(path)} if path.exists() else set()
    todo = [u for u in sel if u.uid not in done]
    if todo:
        jobs = [(u.uid, abs_path(u.helium_wav), abs_path(u.normal_wav), alphas, variants)
                for u in todo]
        t0 = time.time()
        with mp.Pool(workers) as pool, open(path, "a", encoding="utf-8") as fo:
            for n, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=2), 1):
                fo.write(__import__("json").dumps(r, ensure_ascii=False) + "\n")
                if n % 50 == 0:
                    fo.flush()
                    log(f"  {n}/{len(todo)} ({time.time()-t0:.0f}s)")
        log(f"sweep done in {time.time()-t0:.0f}s")

    rows = [r for r in load_jsonl(path) if "error" not in r]
    meta = {u.uid: u for u in load_utterances()}
    agg = defaultdict(lambda: defaultdict(list))
    for r in rows:
        g = meta[r["id"]].group
        for k, v in r.items():
            if k in ("id", "error"):
                continue
            agg[g][k].append(v["mcd"])
            agg["ALL"][k].append(v["mcd"])
    summary = {"n_pairs": len(rows), "alphas": [float(a) for a in alphas],
               "variants": variants, "mcd": {}}
    for g, d in agg.items():
        summary["mcd"][g] = {k: {"mean": float(np.mean(v)), "median": float(np.median(v)),
                                 "n": len(v)} for k, v in sorted(d.items())}
    save_json(summary, OUT / "e1_sweep.json")
    for g in ["ALL", "G100", "G120", "G110", "G83"]:
        if g not in summary["mcd"]:
            continue
        best = min(summary["mcd"][g].items(), key=lambda kv: kv[1]["mean"])
        base = summary["mcd"][g].get("e1a@1.00") or summary["mcd"][g].get("e1b@1.00")
        base = summary["mcd"][g].get("e1a@1.60") or summary["mcd"][g].get("e1b@1.60") if base is None else base
        if base is None:
            log(f"  {g}: best={best[0]} MCD={best[1]['mean']:.3f}")
        else:
            log(f"  {g}: best={best[0]} MCD={best[1]['mean']:.3f} | ref="
                f"{base['mean']:.3f} | gain={100*(base['mean']-best[1]['mean'])/base['mean']:.1f}%")
    log("E1 sweep -> results/p3/e1_sweep.json")


def _warp_mag(D, alpha):
    """Frequency-axis rescale of a magnitude spectrogram (shared helper)."""
    freqs = np.fft.rfftfreq(NFFT, 1 / FS)
    src = np.clip(freqs * alpha, 0, freqs[-1])
    out = np.empty_like(D)
    for t in range(D.shape[1]):
        out[:, t] = np.interp(src, freqs, D[:, t])
    return out


def warp_stft_griffinlim(x: np.ndarray, alpha: float, n_iter: int = 32) -> np.ndarray:
    """Warp the magnitude and recover phase with Griffin-Lim (no original phase).

    Separates two hypotheses that the e1b/e1c comparison alone cannot:
    whether the *original* phase is what matters, or merely *some* consistent,
    signal-plausible phase.
    """
    import librosa

    if alpha == 1.0:
        return x.astype(np.float32)
    D = librosa.stft(x.astype(np.float32), n_fft=NFFT, hop_length=HOP)
    mag = _warp_mag(np.abs(D), alpha)
    y = librosa.griffinlim(mag, n_iter=n_iter, hop_length=HOP, length=len(x))
    return y.astype(np.float32)


def warp_stft_mix(x: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """Warp magnitude; blend original and warped phase with weight beta.

    beta = 0 reproduces warp_stft() (original phase), beta = 1 reproduces the
    fully warped phase, giving a dose-response curve between the two.
    """
    import librosa

    if alpha == 1.0:
        return x.astype(np.float32)
    D = librosa.stft(x.astype(np.float32), n_fft=NFFT, hop_length=HOP)
    freqs = np.fft.rfftfreq(NFFT, 1 / FS)
    src = np.clip(freqs * alpha, 0, freqs[-1])
    mag = np.abs(D)
    ph = np.unwrap(np.angle(D), axis=0)
    out = np.empty_like(D)
    for t in range(D.shape[1]):
        wm = np.interp(src, freqs, mag[:, t])
        wp = np.interp(src, freqs, ph[:, t])
        out[:, t] = wm * np.exp(1j * ((1.0 - beta) * ph[:, t] + beta * wp))
    y = librosa.istft(out, hop_length=HOP, length=len(x))
    return y.astype(np.float32)


KNOTS_HZ = (0.0, 1000.0, 2000.0, 4000.0, 8000.0)


def warp_stft_freqdep(x: np.ndarray, alpha) -> np.ndarray:
    """Frequency-dependent magnitude warp: the operator proposed in P18.

    Generalises `warp_stft` from one scalar to a curve. The output bin at
    frequency ``f`` reads the input at ``g(f)``, where ``g`` is the monotone
    piecewise-linear map through the control points

        (KNOTS_HZ[i], alpha[i] * KNOTS_HZ[i]).

    With every entry of ``alpha`` equal to ``a`` this reduces *exactly* to
    ``warp_stft(x, a)`` (checked by `scripts/p18_adaptive_warp.py --selftest`),
    which is what makes the frequency-resolved form a strict generalisation
    rather than a different method.

    Monotonicity is required for the map to be a warp at all; it is enforced by
    construction (each control point's source frequency must exceed the
    previous one) and violations raise rather than silently folding the
    spectrum back on itself.

    Parameters
    ----------
    x : waveform
    alpha : scalar, or a sequence of len(KNOTS_HZ) giving one factor per band
    """
    import librosa

    a = np.atleast_1d(np.asarray(alpha, dtype=float))
    if a.size == 1:
        return warp_stft(x, float(a[0]))
    if a.size != len(KNOTS_HZ):
        raise ValueError(f"alpha must be scalar or length {len(KNOTS_HZ)}, got {a.size}")

    src_knots = a * np.asarray(KNOTS_HZ, dtype=float)
    if np.any(np.diff(src_knots) <= 0):
        raise ValueError(f"non-monotone warp: control points {src_knots.tolist()}")

    D = librosa.stft(x.astype(np.float32), n_fft=NFFT, hop_length=HOP)
    mag, phase = np.abs(D), np.angle(D)
    freqs = np.fft.rfftfreq(NFFT, 1 / FS)
    src = np.clip(np.interp(freqs, KNOTS_HZ, src_knots), 0.0, freqs[-1])
    new = np.empty_like(mag)
    for t in range(mag.shape[1]):
        new[:, t] = np.interp(src, freqs, mag[:, t])
    y = librosa.istft(new * np.exp(1j * phase), hop_length=HOP, length=len(x))
    return y.astype(np.float32)


_VARIANT_FNS = {
    "e1a": lambda x, alpha: warp_physical(x, alpha, True),
    "e1b": lambda x, alpha: warp_stft(x, alpha),
    "e1c": lambda x, alpha: warp_stft_complex(x, alpha),
    "e1d": lambda x, alpha: warp_stft_phase(x, alpha),
    "e1gl": lambda x, alpha: warp_stft_griffinlim(x, alpha),
    "e1pm25": lambda x, alpha: warp_stft_mix(x, alpha, 0.25),
    "e1pm50": lambda x, alpha: warp_stft_mix(x, alpha, 0.50),
    "e1pm75": lambda x, alpha: warp_stft_mix(x, alpha, 0.75),
    # P18: frequency-dependent warp; `alpha` may be a per-band vector.
    "e1f": lambda x, alpha: warp_stft_freqdep(x, alpha),
}


def apply_variant_fn(variant: str, x: np.ndarray, alpha: float) -> np.ndarray:
    """Single dispatch point from variant name to the warping function.

    An unknown variant raises instead of silently falling through to the
    default: a silent fallback once produced e1c/e1d audio that was
    bit-identical to e1b, which invalidated a whole comparison run.
    """
    fn = _VARIANT_FNS.get(variant)
    if fn is None:
        raise ValueError(f"unknown variant {variant!r} "
                         f"(expected one of {sorted(_VARIANT_FNS)})")
    return fn(x, alpha)


def _rms_match(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Scale y so its RMS equals that of the input x.

    Control condition: warping variants differ in output level (phase-coherent
    reconstruction preserves energy, phase-warped cancellation loses it), so a
    CER difference could in principle be a trivial level effect.
    """
    ry = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
    rx = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    if ry < 1e-9:
        return y
    return (y * (rx / ry)).astype(np.float32)


def apply_variant(variant: str, alpha: float, group: str | None, limit: int | None,
                 alpha_map: dict | None = None, tag: str | None = None,
                 rms_match: bool = False) -> None:
    utts = [u for u in load_utterances() if (group is None or u.group == group)]
    if limit:
        utts = utts[:limit]
    tag = tag or f"{variant}_a{alpha:.2f}"
    log(f"applying {variant} alpha={alpha} map={alpha_map} to {len(utts)} utterances "
        f"-> runs/enhanced/{tag}")
    t0 = time.time()
    for i, u in enumerate(utts, 1):
        a_u = (alpha_map or {}).get(u.group, alpha)
        x = load_wav(abs_path(u.helium_wav))
        y = apply_variant_fn(variant, x, a_u)
        if rms_match:
            y = _rms_match(y, x)
        save_enh(tag, u.uid, y)
        if i % 500 == 0:
            log(f"  {i}/{len(utts)} ({time.time()-t0:.0f}s)")
    save_json({"variant": variant, "alpha": alpha, "alpha_map": alpha_map,
               "tag": tag, "group": group, "n": len(utts),
               "dir": f"runs/enhanced/{tag}/wav"}, OUT / f"e1_apply_{tag}.json")
    log(f"done in {time.time()-t0:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sweep", "apply"])
    ap.add_argument("--per-group", type=int, default=60)
    ap.add_argument("--alphas", default="1.0,1.1,1.2,1.3,1.4,1.5,1.6,1.8,2.0")
    ap.add_argument("--variants", default="e1a,e1b")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--variant", default="e1a")
    ap.add_argument("--alpha", type=float, default=1.3)
    ap.add_argument("--group", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--alpha-map", default=None,
                    help='per-group alpha, e.g. "G100=2.54,G120=2.53,G110=2.57,G83=2.48"')
    ap.add_argument("--tag", default=None)
    ap.add_argument("--rms-match", action="store_true",
                    help="scale output to the input RMS (level control)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.cmd == "sweep":
        sweep(args.per_group, [float(x) for x in args.alphas.split(",")],
              args.variants.split(","), args.workers)
    else:
        amap = None
        if args.alpha_map:
            amap = {k: float(v) for k, v in
                    (kv.split("=") for kv in args.alpha_map.split(","))}
        apply_variant(args.variant, args.alpha, args.group, args.limit, amap, args.tag,
                      rms_match=args.rms_match)


if __name__ == "__main__":
    main()
