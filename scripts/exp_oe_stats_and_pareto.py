#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ocean Engineering statistics and deployment Pareto analysis.

This script is intentionally CPU-only and self-contained.  It reuses the exact
canonical scoring and front-end formulations from:

  * scripts/common.py
  * scripts/exp_b0_initgl_and_rover.py
  * scripts/p3_common.py

Outputs
-------
results/exp/oe_stats_and_pareto.json with exactly four top-level sections:

  1. frontend_spectral_and_rtf
  2. pairwise_significance
  3. calibration_curve_summary
  4. pareto_table

No GPU APIs are imported or called.  Front-end timing uses one Python process,
one thread, and ``time.perf_counter()`` around the enhancement call only.
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# Force single-thread CPU execution before importing NumPy / librosa.
for _thread_env in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ[_thread_env] = "1"

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from text_normalize import normalize_text  # noqa: E402


EXP_DIR = REPO / "results" / "exp"
B_MBR = EXP_DIR / "b_mbr"
B_TTA = EXP_DIR / "b_tta"
C1 = EXP_DIR / "c1"
D2 = EXP_DIR / "d2"
A1 = EXP_DIR / "a1"
OUT_PATH = EXP_DIR / "oe_stats_and_pareto.json"

FS = 16000
HOP = 160
NFFT = 512
SEED = 42
N_BOOT = 2000
GROUPS = ["G100", "G120", "G110", "G83"]
EXPECTED_FULL = 2584
EXPECTED_SPLIT50 = 1295
EXPECTED_PAIRED = 2269
EXPECTED_G110 = 494

GEC_LATENCY_SEC_PER_BATCH = 3.7
GEC_LATENCY_BATCH_SIZE = 15
GEC_LATENCY_HARDWARE = "RTX 4090 D"


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log(message: str) -> None:
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)


def rel_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def _read_jsonl(path: Path, *, strict: bool = True) -> List[dict[str, Any]]:
    rows: List[dict[str, Any]] = []
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if strict:
                    raise
                log(f"  !! ignoring malformed line {line_no} in {path.name}")
    return rows


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_json_sanitize(obj), handle, ensure_ascii=False, indent=2)


def _json_sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(key): _json_sanitize(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(value) for value in obj]
    if isinstance(obj, np.generic):
        return _json_sanitize(obj.item())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


# --------------------------------------------------------------------------- #
# Canonical corpus loading (mirrors scripts/common.py)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Utterance:
    uid: str
    text: str
    speaker_id: str
    speaker: str
    group: str
    depth_m: Optional[int]
    content: str
    batch: str
    duration: float
    helium_wav: str
    paired: bool


def group_of(depth_m: Any) -> str:
    if depth_m == 100:
        return "G100"
    if depth_m == 110:
        return "G110"
    if depth_m == 83:
        return "G83"
    return "G120"


def load_utterances() -> List[Utterance]:
    meta = _read_jsonl(REPO / "helium" / "metadata.jsonl")
    pairing_path = REPO / "normal_paired" / "pairing.jsonl"
    paired_ids = set()
    if pairing_path.exists():
        paired_ids = {row["id"] for row in _read_jsonl(pairing_path)}

    out: List[Utterance] = []
    for row in meta:
        uid = row["id"]
        out.append(
            Utterance(
                uid=uid,
                text=row["text"],
                speaker_id=row["speaker_id"],
                speaker=row["speaker"],
                group=group_of(row.get("depth_m")),
                depth_m=row.get("depth_m"),
                content=row["content"],
                batch=row["source_batch"],
                duration=float(row.get("duration") or 0.0),
                helium_wav=f"helium/wav/{uid}.wav",
                paired=uid in paired_ids,
            )
        )
    out.sort(key=lambda utt: utt.uid)
    return out


# --------------------------------------------------------------------------- #
# Exact canonical scoring from scripts/common.py
# --------------------------------------------------------------------------- #
def edit_distance(ref: str, hyp: str) -> Tuple[int, int, int]:
    """Return (substitutions, deletions, insertions) between two strings."""
    if ref == hyp:
        return 0, 0, 0
    if not ref:
        return 0, 0, len(hyp)
    if not hyp:
        return 0, len(ref), 0
    n, m = len(ref), len(hyp)
    prev = [(j, 0, 0, j) for j in range(m + 1)]
    for i in range(1, n + 1):
        cur = [(i, 0, i, 0)] + [None] * m  # type: ignore[list-item]
        ri = ref[i - 1]
        for j in range(1, m + 1):
            if ri == hyp[j - 1]:
                cur[j] = prev[j - 1]
            else:
                sub = prev[j - 1]
                dele = prev[j]
                ins = cur[j - 1]
                best = min(
                    (sub[0] + 1, sub[1] + 1, sub[2], sub[3]),
                    (dele[0] + 1, dele[1], dele[2] + 1, dele[3]),
                    (ins[0] + 1, ins[1], ins[2], ins[3] + 1),
                )
                cur[j] = best
        prev = cur
    c = prev[m]
    return c[1], c[2], c[3]


def score_pair(ref_raw: str, hyp_raw: str) -> Tuple[int, int, int, int]:
    """Normalize both sides, then return (S, D, I, ref_len)."""
    ref = normalize_text(ref_raw or "")
    hyp = normalize_text(hyp_raw or "")
    sub, dele, ins = edit_distance(ref, hyp)
    return sub, dele, ins, len(ref)


def char_errors(ref: str, hyp: str) -> int:
    sub, dele, ins, _ = score_pair(ref, hyp)
    return sub + dele + ins


def cer_stats(refs: Sequence[str], hyps: Sequence[str]) -> dict[str, Any]:
    sub = dele = ins = ref_len = 0
    for ref, hyp in zip(refs, hyps):
        s, d, i, n = score_pair(ref, hyp)
        sub += s
        dele += d
        ins += i
        ref_len += n
    return {
        "cer": (sub + dele + ins) / ref_len if ref_len else None,
        "sub": sub,
        "del": dele,
        "ins": ins,
        "ref_len": ref_len,
        "n_utt": len(refs),
    }


# --------------------------------------------------------------------------- #
# Exact STFT / initialization / Griffin-Lim functions from
# scripts/exp_b0_initgl_and_rover.py, plus load_wav from scripts/p3_common.py
# --------------------------------------------------------------------------- #
def _warp_mag(D: np.ndarray, alpha: float) -> np.ndarray:
    """Frequency-axis rescale of a magnitude spectrogram (p3_e1 convention)."""
    freqs = np.fft.rfftfreq(NFFT, 1 / FS)
    src = np.clip(freqs * alpha, 0, freqs[-1])
    out = np.empty_like(D)
    for t in range(D.shape[1]):
        out[:, t] = np.interp(src, freqs, D[:, t])
    return out


def warp_stft_orig_phase(x: np.ndarray, alpha: float) -> np.ndarray:
    """p3_e1.warp_stft's exact magnitude warp + original-phase ISTFT."""
    import librosa

    if alpha == 1.0:
        return x.astype(np.float32)
    D = librosa.stft(x.astype(np.float32), n_fft=NFFT, hop_length=HOP)
    mag, phase = np.abs(D), np.angle(D)
    new = _warp_mag(mag, alpha)
    y = librosa.istft(
        new * np.exp(1j * phase),
        n_fft=NFFT,
        hop_length=HOP,
        length=len(x),
    )
    return y.astype(np.float32)


def warp_stft_griffinlim(x: np.ndarray, alpha: float) -> np.ndarray:
    """p3_e1's e1gl: warped magnitude + random-phase Griffin-Lim (seed 0)."""
    import librosa

    if alpha == 1.0:
        return x.astype(np.float32)
    D = librosa.stft(x.astype(np.float32), n_fft=NFFT, hop_length=HOP)
    mag = _warp_mag(np.abs(D), alpha)
    y = librosa.griffinlim(
        mag,
        n_iter=32,
        hop_length=HOP,
        length=len(x),
        random_state=0,
    )
    return y.astype(np.float32)


def warp_stft_init_gl(
    x: np.ndarray,
    alpha: float,
    n_iter: int,
    momentum: float = 0.99,
) -> np.ndarray:
    """Warped magnitude with fast Griffin-Lim warm-started from original phase."""
    import librosa

    D = librosa.stft(x.astype(np.float32), n_fft=NFFT, hop_length=HOP)
    mag = _warp_mag(np.abs(D), alpha)
    angles = mag * np.exp(1j * np.angle(D))

    if n_iter <= 0:
        y = librosa.istft(angles, n_fft=NFFT, hop_length=HOP, length=len(x))
        return y.astype(np.float32)

    tprev = None
    inverse = None
    rebuilt = None
    eps = np.finfo(np.float32).tiny
    for _ in range(n_iter):
        inverse = librosa.istft(
            angles, n_fft=NFFT, hop_length=HOP, length=len(x), out=inverse
        )
        rebuilt = librosa.stft(inverse, n_fft=NFFT, hop_length=HOP, out=rebuilt)
        angles[:] = rebuilt
        if tprev is not None:
            angles -= (momentum / (1.0 + momentum)) * tprev
        angles /= np.abs(angles) + eps
        angles *= mag
        rebuilt, tprev = tprev, rebuilt

    y = librosa.istft(
        angles, n_fft=NFFT, hop_length=HOP, length=len(x), out=inverse
    )
    return y.astype(np.float32)


def load_wav(path: str | Path) -> np.ndarray:
    import soundfile as sf

    x, _ = sf.read(str(path), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x


@dataclass(frozen=True)
class FrontendVariant:
    name: str
    kind: str
    alpha: float
    n_iter: int
    phase_init: str

    def render(self, x: np.ndarray) -> np.ndarray:
        if self.kind == "orig_phase":
            return warp_stft_orig_phase(x, self.alpha)
        if self.kind == "init_gl":
            return warp_stft_init_gl(x, self.alpha, self.n_iter)
        if self.kind == "griffinlim":
            return warp_stft_griffinlim(x, self.alpha)
        raise ValueError(f"unknown front-end kind: {self.kind}")

    def to_json(self) -> dict[str, Any]:
        return {
            "method": self.kind,
            "alpha": self.alpha,
            "n_iter": self.n_iter,
            "phase_init": self.phase_init,
            "n_fft": NFFT,
            "hop_length": HOP,
            "sample_rate": FS,
        }


FRONTEND_VARIANTS: Tuple[FrontendVariant, ...] = (
    FrontendVariant("e1b_a2.00", "orig_phase", 2.00, 0, "original-phase ISTFT"),
    FrontendVariant("e1initgl4_a2.00", "init_gl", 2.00, 4, "original phase warm start"),
    FrontendVariant("e1initgl8_a2.00", "init_gl", 2.00, 8, "original phase warm start"),
    FrontendVariant("e1initgl16_a2.00", "init_gl", 2.00, 16, "original phase warm start"),
    FrontendVariant("e1gl_a2.00", "griffinlim", 2.00, 32, "random phase (seed 0)"),
    FrontendVariant("e1gl_a1.90", "griffinlim", 1.90, 32, "random phase (seed 0)"),
)


def select_balanced_subset(
    utts: Sequence[Utterance], per_speaker: int = 4
) -> List[Utterance]:
    by_speaker: Dict[str, List[Utterance]] = defaultdict(list)
    for utt in sorted(utts, key=lambda item: item.uid):
        by_speaker[utt.speaker_id].append(utt)
    selected: List[Utterance] = []
    for speaker in sorted(by_speaker):
        ordered = sorted(by_speaker[speaker], key=lambda item: item.uid)
        selected.extend(ordered[:per_speaker])
    selected.sort(key=lambda item: item.uid)
    return selected


def _spectral_consistency(
    x: np.ndarray, y: np.ndarray, alpha: float
) -> Tuple[float, float]:
    """Return (spectral convergence, magnitude-weighted phase deviation)."""
    import librosa

    Dx = librosa.stft(x.astype(np.float32), n_fft=NFFT, hop_length=HOP)
    Dy = librosa.stft(y.astype(np.float32), n_fft=NFFT, hop_length=HOP)
    target = _warp_mag(np.abs(Dx), alpha)

    n_bins = min(target.shape[0], np.abs(Dy).shape[0])
    n_frames = min(target.shape[1], np.abs(Dy).shape[1])
    target = target[:n_bins, :n_frames]
    mag_y = np.abs(Dy)[:n_bins, :n_frames]
    phase_x = np.angle(Dx)[:n_bins, :n_frames]
    phase_y = np.angle(Dy)[:n_bins, :n_frames]

    denominator = float(np.linalg.norm(target)) + 1e-12
    spectral_convergence = float(
        np.linalg.norm(mag_y - target) / denominator
    )
    circular_delta = np.abs(
        np.angle(np.exp(1j * (phase_y - phase_x)))
    )
    weight_sum = float(np.sum(target))
    if weight_sum <= 0:
        phase_delta = None
    else:
        phase_delta = float(np.sum(circular_delta * target) / weight_sum)
    return spectral_convergence, phase_delta


def benchmark_frontend_spectral_and_rtf(
    all_utts: Sequence[Utterance],
) -> dict[str, Any]:
    import librosa  # noqa: F401 - preload before timing

    subset = select_balanced_subset(all_utts, per_speaker=4)
    if not subset:
        raise RuntimeError("empty balanced front-end subset")

    waves: List[np.ndarray] = []
    for utt in subset:
        waves.append(load_wav(REPO / utt.helium_wav))
    audio_sec = np.asarray([len(wave) / FS for wave in waves], dtype=np.float64)
    total_audio_sec = float(audio_sec.sum())

    variants: Dict[str, Any] = {}
    # Warm up librosa/scipy FFT and STFT/ISTFT internals once before timing any variant.
    _ = warp_stft_orig_phase(waves[0], 2.00)
    _ = warp_stft_init_gl(waves[0], 2.00, 4)
    _ = warp_stft_griffinlim(waves[0], 2.00)
    for variant in FRONTEND_VARIANTS:
        log(
            f"frontend benchmark: {variant.name} "
            f"({len(subset)} utts, {total_audio_sec:.2f}s audio, single-thread CPU)"
        )
        per_utt_sec: List[float] = []
        sc_values: List[float] = []
        phase_values: List[float] = []
        try:
            _ = variant.render(waves[0])  # per-variant warmup
            for wave in waves:
                t0 = time.perf_counter()
                enhanced = variant.render(wave)
                per_utt_sec.append(time.perf_counter() - t0)

                sc_value, phase_value = _spectral_consistency(
                    wave, enhanced, variant.alpha
                )
                sc_values.append(sc_value)
                if phase_value is not None:
                    phase_values.append(phase_value)
        except Exception as exc:  # noqa: BLE001 - preserve the other variants
            log(f"  !! {variant.name} failed: {type(exc).__name__}: {exc}")
            variants[variant.name] = {
                **variant.to_json(),
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
            }
            continue

        wall_sec = float(np.sum(per_utt_sec))
        ms = np.asarray(per_utt_sec, dtype=np.float64) * 1000.0
        sc_arr = np.asarray(sc_values, dtype=np.float64)
        phase_arr = np.asarray(phase_values, dtype=np.float64)
        variants[variant.name] = {
            **variant.to_json(),
            "status": "ok",
            "n_utt": len(subset),
            "total_wall_sec": wall_sec,
            "total_audio_sec": total_audio_sec,
            "single_thread_rtf": wall_sec / total_audio_sec if total_audio_sec else None,
            "ms_per_utt_mean": float(np.mean(ms)),
            "ms_per_utt_median": float(np.median(ms)),
            "ms_per_utt_p95": float(np.quantile(ms, 0.95)),
            "spectral_convergence_mean": float(np.mean(sc_arr)),
            "spectral_convergence_std": float(np.std(sc_arr, ddof=0)),
            "spectral_convergence_std_ddof": 0,
            "phase_delta_rad_mean": float(np.mean(phase_arr))
            if phase_arr.size
            else None,
            "phase_delta_rad_std": float(np.std(phase_arr, ddof=0))
            if phase_arr.size
            else None,
            "n_phase_valid": int(phase_arr.size),
        }
        log(
            f"  RTF={variants[variant.name]['single_thread_rtf']:.4f}, "
            f"ms/utt={variants[variant.name]['ms_per_utt_mean']:.2f}, "
            f"SC={variants[variant.name]['spectral_convergence_mean']:.5f}, "
            f"phaseDelta={variants[variant.name]['phase_delta_rad_mean']}"
        )

    return {
        "generated_at": now_iso(),
        "subset": {
            "selection": "first 4 utterances sorted by uid from each of 12 speakers",
            "seed": SEED,
            "n_utt": len(subset),
            "n_speakers": len({utt.speaker_id for utt in subset}),
            "uids": [utt.uid for utt in subset],
            "audio_sec": total_audio_sec,
        },
        "cpu_threading": {
            "mode": "single process, single thread",
            "multiprocessing": False,
            "thread_env": {
                name: os.environ.get(name, "")
                for name in (
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS",
                    "NUMBA_NUM_THREADS",
                )
            },
            "timer": "time.perf_counter",
            "timed_scope": "enhancement call only; metric computation excluded",
        },
        "metrics": {
            "spectral_convergence": (
                "|| |STFT(y)| - mag_target ||_F / "
                "(|| mag_target ||_F + 1e-12)"
            ),
            "mag_target": "_warp_mag(|STFT(x)|, alpha), NFFT=512, HOP=160",
            "phase_delta_rad": (
                "mean |angle(exp(1j*(angle(STFT(y))-angle(STFT(x)))))| "
                "weighted by mag_target"
            ),
            "std_ddof": 0,
        },
        "variants": variants,
    }


# --------------------------------------------------------------------------- #
# Pairwise tests
# --------------------------------------------------------------------------- #
def _present_groups(groups: np.ndarray) -> List[str]:
    present = [group for group in GROUPS if np.any(groups == group)]
    extras = sorted(
        {str(group) for group in groups.tolist()} - set(present)
    )
    return present + extras


def _per_group_cer(
    errors: np.ndarray,
    lengths: np.ndarray,
    groups: np.ndarray,
    group_order: Sequence[str],
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for group in group_order:
        mask = groups == group
        denominator = int(lengths[mask].sum())
        if denominator:
            out[str(group)] = float(errors[mask].sum() / denominator)
    return out


def _macro_from_group_cers(group_cers: Dict[str, float]) -> Optional[float]:
    if not group_cers:
        return None
    return float(sum(group_cers.values()) / len(group_cers))


def _quantile_ci(values: np.ndarray, low: float = 0.025, high: float = 0.975) -> List[Optional[float]]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return [None, None]
    lo, hi = np.quantile(finite, [low, high])
    return [float(lo), float(hi)]


def _bootstrap_two_sided_p(values: np.ndarray) -> Optional[float]:
    """Two-sided bootstrap sign probability with a +1 continuity floor."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    n = int(finite.size)
    n_le = int(np.count_nonzero(finite <= 0.0))
    n_ge = int(np.count_nonzero(finite >= 0.0))
    p = 2.0 * min((n_le + 1.0) / (n + 1.0), (n_ge + 1.0) / (n + 1.0))
    return float(min(1.0, p))


def _bootstrap_deltas(
    errors_a: np.ndarray,
    errors_b: np.ndarray,
    lengths: np.ndarray,
    groups: np.ndarray,
    group_order: Sequence[str],
    n_boot: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n = int(errors_a.size)
    rng = np.random.default_rng(seed)
    micro_deltas = np.empty(n_boot, dtype=np.float64)
    macro_deltas = np.empty(n_boot, dtype=np.float64)

    # Chunking keeps memory bounded while preserving one deterministic RNG stream.
    chunk_size = 100
    for start in range(0, n_boot, chunk_size):
        stop = min(start + chunk_size, n_boot)
        idx = rng.integers(0, n, size=(stop - start, n), dtype=np.int64)
        err_a = errors_a[idx].astype(np.float64, copy=False)
        err_b = errors_b[idx].astype(np.float64, copy=False)
        length = lengths[idx].astype(np.float64, copy=False)
        denominator = length.sum(axis=1)
        micro_deltas[start:stop] = np.divide(
            err_b.sum(axis=1) - err_a.sum(axis=1),
            denominator,
            out=np.full(stop - start, np.nan, dtype=np.float64),
            where=denominator > 0,
        )

        group_idx = groups[idx]
        macro_sum = np.zeros(stop - start, dtype=np.float64)
        macro_count = 0
        for group in group_order:
            mask = group_idx == group
            group_len = (length * mask).sum(axis=1)
            group_a = (err_a * mask).sum(axis=1)
            group_b = (err_b * mask).sum(axis=1)
            group_delta = np.divide(
                group_b - group_a,
                group_len,
                out=np.full(stop - start, np.nan, dtype=np.float64),
                where=group_len > 0,
            )
            macro_sum += group_delta
            macro_count += 1
        macro_deltas[start:stop] = (
            macro_sum / macro_count if macro_count else np.nan
        )

    return micro_deltas, macro_deltas


def paired_test(
    utts: Sequence[Utterance],
    hyps_a: Sequence[str],
    hyps_b: Sequence[str],
    B: int = N_BOOT,
    seed: int = SEED,
) -> dict[str, Any]:
    """Paired utterance bootstrap, MAPSSWE, speaker sign and utterance McNemar."""
    from scipy import stats

    if len(utts) != len(hyps_a) or len(utts) != len(hyps_b):
        raise ValueError(
            f"paired_test length mismatch: utts={len(utts)}, "
            f"a={len(hyps_a)}, b={len(hyps_b)}"
        )
    if not utts:
        raise ValueError("paired_test requires at least one utterance")

    refs = [utt.text for utt in utts]
    groups = np.asarray([utt.group for utt in utts], dtype=object)
    group_order = _present_groups(groups)

    errors_a = np.empty(len(utts), dtype=np.int64)
    errors_b = np.empty(len(utts), dtype=np.int64)
    lengths = np.empty(len(utts), dtype=np.int64)
    for idx, (ref, hyp_a, hyp_b) in enumerate(zip(refs, hyps_a, hyps_b)):
        sa, da, ia, n = score_pair(ref, hyp_a)
        sb, db, ib, n_b = score_pair(ref, hyp_b)
        if n != n_b:
            raise RuntimeError("reference length changed between paired systems")
        errors_a[idx] = sa + da + ia
        errors_b[idx] = sb + db + ib
        lengths[idx] = n

    total_ref_len = int(lengths.sum())
    cer_a = float(errors_a.sum() / total_ref_len) if total_ref_len else None
    cer_b = float(errors_b.sum() / total_ref_len) if total_ref_len else None
    per_group_a = _per_group_cer(errors_a, lengths, groups, group_order)
    per_group_b = _per_group_cer(errors_b, lengths, groups, group_order)
    macro_a = _macro_from_group_cers(per_group_a)
    macro_b = _macro_from_group_cers(per_group_b)
    delta_micro = (
        float(cer_b - cer_a)
        if cer_a is not None and cer_b is not None
        else None
    )
    delta_macro4 = (
        float(macro_b - macro_a)
        if macro_a is not None and macro_b is not None
        else None
    )

    micro_boot, macro_boot = _bootstrap_deltas(
        errors_a,
        errors_b,
        lengths,
        groups,
        group_order,
        n_boot=B,
        seed=seed,
    )

    # MAPSSWE: unnormalized per-utterance character error difference.
    delta = (errors_b - errors_a).astype(np.float64)
    n_tests = int(delta.size)
    mean_delta = float(np.mean(delta))
    if n_tests >= 2:
        sd_delta = float(np.std(delta, ddof=1))
    else:
        sd_delta = float("nan")
    if n_tests >= 2 and math.isfinite(sd_delta) and sd_delta > 0:
        z_stat = float(mean_delta / (sd_delta / math.sqrt(n_tests)))
        mapsswe_p = float(2.0 * stats.norm.sf(abs(z_stat)))
    elif math.isclose(mean_delta, 0.0, abs_tol=1e-15):
        z_stat = 0.0
        mapsswe_p = 1.0
    else:
        z_stat = math.copysign(float("inf"), mean_delta)
        mapsswe_p = 0.0

    # Speaker-level sign test on aggregate character errors.
    by_speaker: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
    for utt, err_a, err_b in zip(utts, errors_a, errors_b):
        by_speaker[utt.speaker_id][0] += int(err_a)
        by_speaker[utt.speaker_id][1] += int(err_b)
    n_spk_better = n_spk_worse = n_spk_tied = 0
    for err_a, err_b in by_speaker.values():
        if err_b < err_a:
            n_spk_better += 1
        elif err_b > err_a:
            n_spk_worse += 1
        else:
            n_spk_tied += 1
    n_spk_non_tied = n_spk_better + n_spk_worse
    speaker_p = (
        float(stats.binomtest(n_spk_better, n_spk_non_tied, 0.5).pvalue)
        if n_spk_non_tied
        else 1.0
    )

    # Utterance-level exact McNemar / sign test on discordant error counts.
    n_b_better = int(np.count_nonzero(delta < 0))
    n_a_better = int(np.count_nonzero(delta > 0))
    n_err_tied = int(np.count_nonzero(delta == 0))
    n_discordant = n_b_better + n_a_better
    mcnemar_p = (
        float(stats.binomtest(n_b_better, n_discordant, 0.5).pvalue)
        if n_discordant
        else 1.0
    )

    return {
        "n_utt": len(utts),
        "cer_a": cer_a,
        "cer_b": cer_b,
        "delta_micro": delta_micro,
        "macro4_a": macro_a,
        "macro4_b": macro_b,
        "delta_macro4": delta_macro4,
        "macro_groups": group_order,
        "per_group_a": per_group_a,
        "per_group_b": per_group_b,
        "utt_bootstrap": {
            "B": int(B),
            "seed": int(seed),
            "delta_micro_ci95": _quantile_ci(micro_boot),
            "delta_macro4_ci95": _quantile_ci(macro_boot),
            "delta_micro_p_two_sided": _bootstrap_two_sided_p(micro_boot),
            "delta_macro4_p_two_sided": _bootstrap_two_sided_p(macro_boot),
            "p_rule": (
                "2*min((n<=0 + 1)/(B+1), (n>=0 + 1)/(B+1)), "
                "capped at 1; bootstrap utterances"
            ),
        },
        "mapsswe": {
            "z_stat": z_stat,
            "p_value": mapsswe_p,
            "mean_delta_char_errors": mean_delta,
            "sd_delta_char_errors_ddof1": sd_delta
            if math.isfinite(sd_delta)
            else None,
            "n_utt": n_tests,
        },
        "speaker_sign": {
            "n_speakers_improved": n_spk_better,
            "n_speakers_degraded": n_spk_worse,
            "n_speakers_tied": n_spk_tied,
            "n_speakers_non_tied": n_spk_non_tied,
            "p_value": speaker_p,
        },
        "mcnemar_utt": {
            "n_b_better": n_b_better,
            "n_a_better": n_a_better,
            "n_error_tied": n_err_tied,
            "n_discordant": n_discordant,
            "p_value": mcnemar_p,
        },
    }


def negative_rewrite_test(
    utts: Sequence[Utterance],
    primary_hyps: Sequence[str],
    raw_hyps: Sequence[str],
    gated_hyps: Sequence[str],
) -> dict[str, Any]:
    """McNemar exact test on utterances worsened by raw vs gated GEC."""
    from scipy import stats

    if not (len(utts) == len(primary_hyps) == len(raw_hyps) == len(gated_hyps)):
        raise ValueError("negative_rewrite_test length mismatch")

    primary_err: List[int] = []
    raw_err: List[int] = []
    gated_err: List[int] = []
    for utt, primary, raw, gated in zip(utts, primary_hyps, raw_hyps, gated_hyps):
        primary_err.append(char_errors(utt.text, primary))
        raw_err.append(char_errors(utt.text, raw))
        gated_err.append(char_errors(utt.text, gated))

    primary_arr = np.asarray(primary_err, dtype=np.int64)
    raw_arr = np.asarray(raw_err, dtype=np.int64)
    gated_arr = np.asarray(gated_err, dtype=np.int64)
    raw_worse = raw_arr > primary_arr
    gated_worse = gated_arr > primary_arr

    raw_only = raw_worse & ~gated_worse
    gated_only = ~raw_worse & gated_worse
    both = raw_worse & gated_worse
    neither = ~raw_worse & ~gated_worse
    n_discordant = int(raw_only.sum() + gated_only.sum())
    p_value = (
        float(stats.binomtest(int(raw_only.sum()), n_discordant, 0.5).pvalue)
        if n_discordant
        else 1.0
    )

    n_raw_worse = int(raw_worse.sum())
    n_gated_worse = int(gated_worse.sum())
    n = len(utts)
    return {
        "n_utt": n,
        "n_raw_worsened": n_raw_worse,
        "n_gated_worsened": n_gated_worse,
        "raw_negative_rewrite_rate": n_raw_worse / n if n else None,
        "gated_negative_rewrite_rate": n_gated_worse / n if n else None,
        "delta_worsened_count_gated_minus_raw": n_gated_worse - n_raw_worse,
        "relative_worsened_reduction": (
            (n_raw_worse - n_gated_worse) / n_raw_worse
            if n_raw_worse
            else None
        ),
        "n_both_worsened": int(both.sum()),
        "n_raw_only_worsened_gated_fixed": int(raw_only.sum()),
        "n_gated_only_worsened": int(gated_only.sum()),
        "n_neither_worsened": int(neither.sum()),
        "mcnemar_exact": {
            "n_discordant": n_discordant,
            "p_value_two_sided": p_value,
            "comparison": "gated fixed minus gated added worsening",
        },
    }


# --------------------------------------------------------------------------- #
# Comparison orchestration and hypothesis loading
# --------------------------------------------------------------------------- #
def _first_existing(paths: Iterable[Path]) -> Optional[Path]:
    for path in paths:
        if path.is_file():
            return path
    return None


def _load_hyp_map(path: Path) -> Tuple[Dict[str, str], dict[str, Any]]:
    rows = _read_jsonl(path, strict=False)
    out: Dict[str, str] = {}
    duplicates = 0
    missing_hyp = 0
    for row in rows:
        uid = row.get("id")
        if not uid:
            continue
        hyp = row.get("hyp")
        if hyp is None:
            hyp = row.get("primary")
        if hyp is None:
            hyp = row.get("hyp_norm", "")
        if hyp is None:
            missing_hyp += 1
            hyp = ""
        if uid in out:
            duplicates += 1
        out[str(uid)] = str(hyp)
    return out, {
        "n_rows": len(rows),
        "n_unique_ids": len(out),
        "n_duplicate_ids": duplicates,
        "n_missing_hyp": missing_hyp,
    }


def _load_primary_map(path: Path) -> Tuple[Dict[str, str], dict[str, Any]]:
    rows = _read_jsonl(path, strict=False)
    out: Dict[str, str] = {}
    duplicates = 0
    for row in rows:
        uid = row.get("id")
        primary = row.get("primary")
        if not uid or primary is None:
            continue
        if uid in out:
            duplicates += 1
        out[str(uid)] = str(primary)
    return out, {
        "n_rows": len(rows),
        "n_unique_ids": len(out),
        "n_duplicate_ids": duplicates,
    }


def _dataset_id_sets(utts: Sequence[Utterance]) -> Dict[str, set[str]]:
    full = {utt.uid for utt in utts}
    paired = {utt.uid for utt in utts if utt.paired}
    g110 = {utt.uid for utt in utts if utt.group == "G110"}

    by_speaker: Dict[str, List[Utterance]] = defaultdict(list)
    for utt in utts:
        by_speaker[utt.speaker_id].append(utt)
    split50_eval: set[str] = set()
    for speaker in sorted(by_speaker):
        ordered = sorted(by_speaker[speaker], key=lambda item: item.uid)
        mid = len(ordered) // 2
        split50_eval.update(utt.uid for utt in ordered[mid:])

    return {
        "full_2584": full,
        "split50_eval_1295": split50_eval,
        "paired_2269": paired,
        "g110_494": g110,
    }


def _comparison_specs() -> List[dict[str, Any]]:
    specs: List[dict[str, Any]] = []

    def add(
        comparison_id: str,
        category: str,
        a_label: str,
        b_label: str,
        a_paths: Sequence[Path],
        b_paths: Sequence[Path],
        dataset_key: str,
        expected_n: int,
    ) -> None:
        specs.append(
            {
                "id": comparison_id,
                "category": category,
                "a": a_label,
                "b": b_label,
                "a_paths": list(a_paths),
                "b_paths": list(b_paths),
                "dataset_key": dataset_key,
                "expected_n": expected_n,
            }
        )

    zs_e1b = [B_MBR / "hyp_qwen3_e1b_a2.00.jsonl"]
    zs_e1gl190 = [B_MBR / "hyp_qwen3_e1gl_a1.90.jsonl"]
    zs_e1gl200 = [B_MBR / "hyp_qwen3_e1gl_a2.00.jsonl"]
    init8 = [B_MBR / "hyp_qwen3_e1initgl8_a2.00.jsonl"]
    rover_hetero = [B_MBR / "hyp_rover_hetero_bal.jsonl"]
    b1_v2_rover = [B_TTA / "hyp_rover_b1_v2_grp_zs_fr.jsonl"]
    tta_v2_qwen38_gated = [D2 / "hyp_gec_gated_tta_v2_qwen38_27b.jsonl"]
    tta_v2_qwen4_raw = [D2 / "hyp_gec_raw_tta_v2_qwen4_stream.jsonl"]
    tta_v2_qwen4_gated = [D2 / "hyp_gec_gated_tta_v2_qwen4_stream.jsonl"]
    zero_gated = [D2 / "hyp_gec_gated_zerotrain_qwen4_stream.jsonl"]
    zero_nostream_gated = [
        D2 / "hyp_gec_gated_zerotrain_qwen4_nostream.jsonl",
        D2 / "hyp_gec_gated_zerotrain_qwen4_nostream_gated.jsonl",
    ]
    zero_noalts_gated = [
        D2 / "hyp_gec_gated_zerotrain_qwen4_noalts.jsonl",
        D2 / "hyp_gec_gated_zerotrain_qwen4_noalts_gated.jsonl",
    ]

    # A) Full 2584 pairwise comparisons (a = baseline/reference, b = candidate; delta = b - a < 0 means b improves).
    add(
        "A1",
        "A_full_2584",
        "e1gl_a2.00",
        "e1gl_a1.90",
        zs_e1gl200,
        [B_MBR / "hyp_qwen3_e1gl_a1.90.jsonl"],
        "full_2584",
        EXPECTED_FULL,
    )
    add(
        "A2",
        "A_full_2584",
        "e1b_a2.00",
        "e1initgl8_a2.00",
        zs_e1b,
        init8,
        "full_2584",
        EXPECTED_FULL,
    )
    add(
        "A3",
        "A_full_2584",
        "e1gl_a2.00",
        "e1initgl8_a2.00",
        zs_e1gl200,
        init8,
        "full_2584",
        EXPECTED_FULL,
    )
    add(
        "A4",
        "A_full_2584",
        "e1gl_a1.90",
        "rover_hetero_bal",
        zs_e1gl190,
        rover_hetero,
        "full_2584",
        EXPECTED_FULL,
    )
    add(
        "A5",
        "A_full_2584",
        "zs_e1b_a2.00",
        "b1_v2_group_e1b_a2.00",
        zs_e1b,
        [B_TTA / "hyp_b1_v2_group_e1b_a2.00.jsonl"],
        "full_2584",
        EXPECTED_FULL,
    )
    add(
        "A6",
        "A_full_2584",
        "zs_e1gl_a1.90",
        "b1_v2_group_e1gl_a1.90",
        zs_e1gl190,
        [B_TTA / "hyp_b1_v2_group_e1gl_a1.90.jsonl"],
        "full_2584",
        EXPECTED_FULL,
    )
    add(
        "A7",
        "A_full_2584",
        "rover_hetero_bal",
        "b1_v2_rover",
        rover_hetero,
        b1_v2_rover,
        "full_2584",
        EXPECTED_FULL,
    )
    add(
        "A8",
        "A_full_2584",
        "zs_e1gl_a1.90",
        "c1_v1_r1_e1gl_a1.90",
        zs_e1gl190,
        [C1 / "hyp_c1_v1_r1_e1gl_a1.90.jsonl"],
        "full_2584",
        EXPECTED_FULL,
    )
    add(
        "A9",
        "A_full_2584",
        "b1_v2_rover",
        "tta_v2_qwen38_27b_gated",
        b1_v2_rover,
        tta_v2_qwen38_gated,
        "full_2584",
        EXPECTED_FULL,
    )
    add(
        "A10",
        "A_full_2584",
        "b1_v2_rover",
        "tta_v2_qwen4_stream_gated",
        b1_v2_rover,
        tta_v2_qwen4_gated,
        "full_2584",
        EXPECTED_FULL,
    )
    add(
        "A11",
        "A_full_2584",
        "tta_v2_qwen4_stream_raw",
        "tta_v2_qwen4_stream_gated",
        tta_v2_qwen4_raw,
        tta_v2_qwen4_gated,
        "full_2584",
        EXPECTED_FULL,
    )
    add(
        "A12",
        "A_full_2584",
        "rover_hetero_bal",
        "zerotrain_qwen4_stream_gated",
        rover_hetero,
        zero_gated,
        "full_2584",
        EXPECTED_FULL,
    )
    add(
        "A13",
        "A_full_2584",
        "tta_v2_qwen4_stream_gated",
        "zerotrain_qwen4_stream_gated",
        tta_v2_qwen4_gated,
        zero_gated,
        "full_2584",
        EXPECTED_FULL,
    )
    add(
        "A14",
        "A_full_2584",
        "zerotrain_qwen4_nostream_gated",
        "zerotrain_qwen4_stream_gated",
        zero_nostream_gated,
        zero_gated,
        "full_2584",
        EXPECTED_FULL,
    )
    add(
        "A15",
        "A_full_2584",
        "zerotrain_qwen4_noalts_gated",
        "zerotrain_qwen4_stream_gated",
        zero_noalts_gated,
        zero_gated,
        "full_2584",
        EXPECTED_FULL,
    )
    add(
        "A16",
        "A_full_2584",
        "zerotrain_qwen4_stream_raw",
        "zerotrain_qwen4_stream_gated",
        [D2 / "hyp_gec_raw_zerotrain_qwen4_stream.jsonl"],
        zero_gated,
        "full_2584",
        EXPECTED_FULL,
    )
    add(
        "A17",
        "A_full_2584",
        "rover_hetero_bal",
        "zerotrain_qwen4_nostream_gated",
        rover_hetero,
        zero_nostream_gated,
        "full_2584",
        EXPECTED_FULL,
    )
    add(
        "A18",
        "A_full_2584",
        "rover_hetero_bal",
        "zerotrain_qwen4_noalts_gated",
        rover_hetero,
        zero_noalts_gated,
        "full_2584",
        EXPECTED_FULL,
    )

    # B) Strict unseen split50 comparisons on exactly 1295 eval uids (a = zero-shot, b = adapted).
    fill50_e1b = [
        B_TTA / "hyp_b1_cal_full50_split50_e1b_a2.00.jsonl",
        B_TTA / "hyp_b1_cal_full50_e1b_a2.00.jsonl",
    ]
    fill50_e1gl190 = [
        B_TTA / "hyp_b1_cal_full50_split50_e1gl_a1.90.jsonl",
        B_TTA / "hyp_b1_cal_full50_e1gl_a1.90.jsonl",
    ]
    k80_e1b = [B_TTA / "hyp_b1_cal_k80_split50_e1b_a2.00.jsonl"]
    k40_e1b = [B_TTA / "hyp_b1_cal_k40_split50_e1b_a2.00.jsonl"]
    add(
        "B1",
        "B_split50_1295",
        "zs_e1gl_a2.00",
        "b1_v1_split50_e1gl_a2.00",
        zs_e1gl200,
        [B_TTA / "hyp_b1_v1_split50_e1gl_a2.00.jsonl"],
        "split50_eval_1295",
        EXPECTED_SPLIT50,
    )
    add(
        "B2",
        "B_split50_1295",
        "zs_e1gl_a1.90",
        "b1_v1_split50_e1gl_a1.90",
        zs_e1gl190,
        [B_TTA / "hyp_b1_v1_split50_e1gl_a1.90.jsonl"],
        "split50_eval_1295",
        EXPECTED_SPLIT50,
    )
    add(
        "B3",
        "B_split50_1295",
        "zs_e1b_a2.00",
        "b1_cal_full50_e1b_a2.00",
        zs_e1b,
        fill50_e1b,
        "split50_eval_1295",
        EXPECTED_SPLIT50,
    )
    add(
        "B4",
        "B_split50_1295",
        "zs_e1gl_a1.90",
        "b1_cal_full50_e1gl_a1.90",
        zs_e1gl190,
        fill50_e1gl190,
        "split50_eval_1295",
        EXPECTED_SPLIT50,
    )
    add(
        "B5",
        "B_split50_1295",
        "zs_e1b_a2.00",
        "b1_cal_k80_e1b_a2.00",
        zs_e1b,
        k80_e1b,
        "split50_eval_1295",
        EXPECTED_SPLIT50,
    )
    add(
        "B6",
        "B_split50_1295",
        "zs_e1b_a2.00",
        "b1_cal_k40_e1b_a2.00",
        zs_e1b,
        k40_e1b,
        "split50_eval_1295",
        EXPECTED_SPLIT50,
    )

    # C) Exact paired 2269 helium-vs-normal-air comparisons (a = normal air reference, b = heliox system; delta < 0 means heliox beats normal air!).
    normal_auto = [A1 / "hyp_qwen3_asr_1.7b_auto_normal.jsonl"]
    normal_gec = [D2 / "hyp_gec_gated_normal_air_qwen4_stream.jsonl"]
    add(
        "C1",
        "C_paired_2269_vs_normal_air",
        "normal_air_qwen3_asr_1.7b_auto",
        "zerotrain_qwen4_stream_gated_He",
        normal_auto,
        zero_gated,
        "paired_2269",
        EXPECTED_PAIRED,
    )
    add(
        "C2",
        "C_paired_2269_vs_normal_air",
        "normal_air_qwen3_asr_1.7b_auto",
        "tta_v2_qwen4_stream_gated_He",
        normal_auto,
        tta_v2_qwen4_gated,
        "paired_2269",
        EXPECTED_PAIRED,
    )
    add(
        "C3",
        "C_paired_2269_vs_normal_air",
        "normal_air_qwen3_asr_1.7b_auto",
        "rover_hetero_bal_He",
        normal_auto,
        rover_hetero,
        "paired_2269",
        EXPECTED_PAIRED,
    )
    add(
        "C4",
        "C_paired_2269_vs_normal_air",
        "normal_air_qwen3_asr_1.7b_auto",
        "b1_v2_rover_He",
        normal_auto,
        b1_v2_rover,
        "paired_2269",
        EXPECTED_PAIRED,
    )
    add(
        "C5",
        "C_paired_2269_vs_normal_air",
        "normal_air_qwen4_stream_gated",
        "zerotrain_qwen4_stream_gated_He",
        normal_gec,
        zero_gated,
        "paired_2269",
        EXPECTED_PAIRED,
    )

    # D) Private operational diving-checklist G110-only subset (a = baseline, b = candidate).
    add(
        "D1",
        "D_G110_494",
        "rover_hetero_bal",
        "zerotrain_qwen4_stream_gated",
        rover_hetero,
        zero_gated,
        "g110_494",
        EXPECTED_G110,
    )
    add(
        "D2",
        "D_G110_494",
        "rover_hetero_bal",
        "zerotrain_qwen4_nostream_gated",
        rover_hetero,
        zero_nostream_gated,
        "g110_494",
        EXPECTED_G110,
    )
    add(
        "D3",
        "D_G110_494",
        "rover_hetero_bal",
        "zerotrain_qwen4_noalts_gated",
        rover_hetero,
        zero_noalts_gated,
        "g110_494",
        EXPECTED_G110,
    )
    add(
        "D4",
        "D_G110_494",
        "zerotrain_qwen4_nostream_gated",
        "zerotrain_qwen4_stream_gated",
        zero_nostream_gated,
        zero_gated,
        "g110_494",
        EXPECTED_G110,
    )
    add(
        "D5",
        "D_G110_494",
        "zerotrain_qwen4_noalts_gated",
        "zerotrain_qwen4_stream_gated",
        zero_noalts_gated,
        zero_gated,
        "g110_494",
        EXPECTED_G110,
    )
    return specs


def _run_pair_comparison(
    spec: dict[str, Any],
    utt_by_id: Dict[str, Utterance],
    dataset_ids: Dict[str, set[str]],
) -> dict[str, Any]:
    a_path = _first_existing(spec["a_paths"])
    b_path = _first_existing(spec["b_paths"])
    base = {
        "id": spec["id"],
        "category": spec["category"],
        "a": spec["a"],
        "b": spec["b"],
        "dataset": spec["dataset_key"],
        "expected_n": spec["expected_n"],
        "a_path": rel_path(a_path) if a_path else None,
        "b_path": rel_path(b_path) if b_path else None,
    }
    if a_path is None or b_path is None:
        missing: List[str] = []
        if a_path is None:
            missing.extend(rel_path(path) for path in spec["a_paths"])
        if b_path is None:
            missing.extend(rel_path(path) for path in spec["b_paths"])
        base.update(
            {
                "status": "skipped",
                "reason": "missing_file",
                "missing_candidates": missing,
            }
        )
        return base

    try:
        a_map, a_load = _load_hyp_map(a_path)
        b_map, b_load = _load_hyp_map(b_path)
    except Exception as exc:  # noqa: BLE001
        base.update(
            {
                "status": "error",
                "reason": "load_error",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        return base

    ids = dataset_ids[spec["dataset_key"]]
    missing_a = ids - set(a_map)
    missing_b = ids - set(b_map)
    base["load"] = {"a": a_load, "b": b_load}
    if missing_a or missing_b:
        base.update(
            {
                "status": "skipped",
                "reason": "incomplete_ids",
                "n_expected": len(ids),
                "n_missing_a": len(missing_a),
                "n_missing_b": len(missing_b),
                "missing_a_preview": sorted(missing_a)[:5],
                "missing_b_preview": sorted(missing_b)[:5],
            }
        )
        return base
    if len(ids) != spec["expected_n"]:
        base.update(
            {
                "status": "skipped",
                "reason": "unexpected_dataset_size",
                "n_expected": spec["expected_n"],
                "n_observed": len(ids),
            }
        )
        return base

    selected = [utt_by_id[uid] for uid in sorted(ids)]
    hyps_a = [a_map[utt.uid] for utt in selected]
    hyps_b = [b_map[utt.uid] for utt in selected]
    try:
        result = paired_test(selected, hyps_a, hyps_b, B=N_BOOT, seed=SEED)
    except Exception as exc:  # noqa: BLE001
        base.update(
            {
                "status": "error",
                "reason": "paired_test_error",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        return base

    base.update({"status": "ok", "result": result})
    return base


def _negative_rewrite_specs() -> List[dict[str, Any]]:
    specs = []
    for tag, dataset_key, expected_n in (
        ("tta_v2_qwen4_stream", "full_2584", EXPECTED_FULL),
        ("zerotrain_qwen4_stream", "full_2584", EXPECTED_FULL),
        ("normal_air_qwen4_stream", "paired_2269", EXPECTED_PAIRED),
    ):
        specs.append(
            {
                "system": tag,
                "dataset": dataset_key,
                "expected_n": expected_n,
                "primary_paths": [D2 / f"raw_gec_{tag}.jsonl"],
                "raw_paths": [D2 / f"hyp_gec_raw_{tag}.jsonl"],
                "gated_paths": [D2 / f"hyp_gec_gated_{tag}.jsonl"],
            }
        )
    return specs


def _run_negative_rewrite(
    spec: dict[str, Any],
    utt_by_id: Dict[str, Utterance],
    dataset_ids: Dict[str, set[str]],
) -> dict[str, Any]:
    primary_path = _first_existing(spec["primary_paths"])
    raw_path = _first_existing(spec["raw_paths"])
    gated_path = _first_existing(spec["gated_paths"])
    base = {
        "system": spec["system"],
        "dataset": spec["dataset"],
        "expected_n": spec["expected_n"],
        "primary_path": rel_path(primary_path) if primary_path else None,
        "raw_path": rel_path(raw_path) if raw_path else None,
        "gated_path": rel_path(gated_path) if gated_path else None,
    }
    if primary_path is None or raw_path is None or gated_path is None:
        missing = []
        if primary_path is None:
            missing.extend(rel_path(path) for path in spec["primary_paths"])
        if raw_path is None:
            missing.extend(rel_path(path) for path in spec["raw_paths"])
        if gated_path is None:
            missing.extend(rel_path(path) for path in spec["gated_paths"])
        base.update(
            {
                "status": "skipped",
                "reason": "missing_file",
                "missing_candidates": missing,
            }
        )
        return base

    try:
        primary_map, primary_load = _load_primary_map(primary_path)
        raw_map, raw_load = _load_hyp_map(raw_path)
        gated_map, gated_load = _load_hyp_map(gated_path)
    except Exception as exc:  # noqa: BLE001
        base.update(
            {
                "status": "error",
                "reason": "load_error",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        return base

    ids = dataset_ids[spec["dataset"]]
    missing_primary = ids - set(primary_map)
    missing_raw = ids - set(raw_map)
    missing_gated = ids - set(gated_map)
    base["load"] = {
        "primary": primary_load,
        "raw": raw_load,
        "gated": gated_load,
    }
    if missing_primary or missing_raw or missing_gated:
        base.update(
            {
                "status": "skipped",
                "reason": "incomplete_ids",
                "n_expected": len(ids),
                "n_missing_primary": len(missing_primary),
                "n_missing_raw": len(missing_raw),
                "n_missing_gated": len(missing_gated),
            }
        )
        return base
    if len(ids) != spec["expected_n"]:
        base.update(
            {
                "status": "skipped",
                "reason": "unexpected_dataset_size",
                "n_expected": spec["expected_n"],
                "n_observed": len(ids),
            }
        )
        return base

    selected = [utt_by_id[uid] for uid in sorted(ids)]
    try:
        result = negative_rewrite_test(
            selected,
            [primary_map[utt.uid] for utt in selected],
            [raw_map[utt.uid] for utt in selected],
            [gated_map[utt.uid] for utt in selected],
        )
    except Exception as exc:  # noqa: BLE001
        base.update(
            {
                "status": "error",
                "reason": "negative_rewrite_error",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        return base

    base.update({"status": "ok", "result": result})
    return base


def build_pairwise_significance(
    utts: Sequence[Utterance],
) -> dict[str, Any]:
    utt_by_id = {utt.uid: utt for utt in utts}
    dataset_ids = _dataset_id_sets(utts)
    dataset_sizes = {key: len(value) for key, value in dataset_ids.items()}
    if dataset_sizes.get("full_2584") != EXPECTED_FULL:
        raise RuntimeError(
            f"expected {EXPECTED_FULL} utterances, got {dataset_sizes.get('full_2584')}"
        )
    if dataset_sizes.get("split50_eval_1295") != EXPECTED_SPLIT50:
        raise RuntimeError(
            f"expected {EXPECTED_SPLIT50} split50 eval utterances, "
            f"got {dataset_sizes.get('split50_eval_1295')}"
        )
    if dataset_sizes.get("paired_2269") != EXPECTED_PAIRED:
        raise RuntimeError(
            f"expected {EXPECTED_PAIRED} paired utterances, "
            f"got {dataset_sizes.get('paired_2269')}"
        )
    if dataset_sizes.get("g110_494") != EXPECTED_G110:
        raise RuntimeError(
            f"expected {EXPECTED_G110} G110 utterances, "
            f"got {dataset_sizes.get('g110_494')}"
        )

    comparisons: List[dict[str, Any]] = []
    for spec in _comparison_specs():
        outcome = _run_pair_comparison(spec, utt_by_id, dataset_ids)
        comparisons.append(outcome)
        if outcome["status"] == "ok":
            result = outcome["result"]
            boot = result["utt_bootstrap"]
            log(
                f"{outcome['id']} ok n={result['n_utt']} "
                f"dMicro={result['delta_micro']:+.6f} "
                f"dMacro={result['delta_macro4']:+.6f} "
                f"pBoot(micro)={boot['delta_micro_p_two_sided']:.4g}"
            )
        elif outcome["status"] == "skipped":
            log(
                f"{outcome['id']} skipped ({outcome['reason']}): "
                f"{outcome['a']} vs {outcome['b']}"
            )
        else:
            log(
                f"{outcome['id']} ERROR ({outcome.get('reason')}): "
                f"{outcome.get('error')}"
            )

    negative_rewrite: List[dict[str, Any]] = []
    for spec in _negative_rewrite_specs():
        outcome = _run_negative_rewrite(spec, utt_by_id, dataset_ids)
        negative_rewrite.append(outcome)
        if outcome["status"] == "ok":
            result = outcome["result"]
            log(
                f"negative rewrite {outcome['system']}: "
                f"raw={result['n_raw_worsened']} -> gated={result['n_gated_worsened']} "
                f"(p={result['mcnemar_exact']['p_value_two_sided']:.4g})"
            )
        elif outcome["status"] == "skipped":
            log(
                f"negative rewrite {outcome['system']} skipped "
                f"({outcome['reason']})"
            )
        else:
            log(
                f"negative rewrite {outcome['system']} ERROR "
                f"({outcome.get('error')})"
            )

    status_counts = Counter(outcome["status"] for outcome in comparisons)
    return {
        "generated_at": now_iso(),
        "settings": {
            "seed": SEED,
            "bootstrap_B": N_BOOT,
            "delta_convention": "b minus a; negative means b is better",
            "macro4_definition": "mean CER over the groups present in the comparison",
            "mapsswe": "per-utterance character-error difference; normal two-sided p",
            "speaker_sign": "two-sided exact binomial sign test over non-tied speakers",
            "mcnemar_utt": "two-sided exact binomial McNemar test over error-discordant utterances",
        },
        "dataset_sizes": dataset_sizes,
        "comparison_status_counts": dict(status_counts),
        "comparisons": comparisons,
        "negative_rewrite_reduction": negative_rewrite,
    }


# --------------------------------------------------------------------------- #
# Calibration curve summary
# --------------------------------------------------------------------------- #
def _extract_calibration_units(
    metric: dict[str, Any], utt_by_id: Dict[str, Utterance]
) -> Dict[str, List[str]]:
    audit = metric.get("leakage_audit") or {}
    units_payload = audit.get("units")
    units: Dict[str, List[str]] = {}
    if isinstance(units_payload, dict):
        for unit_name, payload in units_payload.items():
            if not isinstance(payload, dict):
                continue
            uids = payload.get("adapt_uids")
            if uids is None:
                uids = payload.get("train_uids")
            if uids:
                units[str(unit_name)] = [str(uid) for uid in uids]
    elif isinstance(units_payload, list):
        for idx, payload in enumerate(units_payload):
            if not isinstance(payload, dict):
                continue
            uids = payload.get("adapt_uids")
            if uids is None:
                uids = payload.get("train_uids")
            if uids:
                units[str(payload.get("unit", f"unit{idx}"))] = [
                    str(uid) for uid in uids
                ]

    if units:
        return units

    flat_uids = audit.get("adapt_uids") or audit.get("train_uids") or []
    if not flat_uids:
        return {}
    by_speaker: Dict[str, List[str]] = defaultdict(list)
    for uid in flat_uids:
        utt = utt_by_id.get(str(uid))
        speaker = utt.speaker_id if utt else "UNKNOWN"
        by_speaker[speaker].append(str(uid))
    return dict(by_speaker)


def _compact_metric_score(payload: Any) -> Optional[dict[str, Any]]:
    if not isinstance(payload, dict):
        return None
    micro_payload = payload.get("micro")
    if not isinstance(micro_payload, dict):
        micro_payload = payload.get("overall")
    micro_cer = None
    if isinstance(micro_payload, dict):
        micro_cer = micro_payload.get("cer")
    if micro_cer is None:
        micro_cer = payload.get("cer")

    by_group = payload.get("by_group") or payload.get("per_group") or {}
    group_cers: Dict[str, float] = {}
    if isinstance(by_group, dict):
        for group in GROUPS:
            bucket = by_group.get(group)
            if isinstance(bucket, dict) and bucket.get("cer") is not None:
                group_cers[group] = float(bucket["cer"])
    return {
        "n_utt": payload.get("n_utt"),
        "micro_cer": float(micro_cer) if micro_cer is not None else None,
        "macro4_cer": float(payload["macro_4group"])
        if payload.get("macro_4group") is not None
        else None,
        "per_group_cer": group_cers,
    }


def _score_delta(
    zero_shot: Optional[dict[str, Any]],
    tta: Optional[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    if zero_shot is None or tta is None:
        return None
    micro_delta = (
        float(tta["micro_cer"] - zero_shot["micro_cer"])
        if tta.get("micro_cer") is not None
        and zero_shot.get("micro_cer") is not None
        else None
    )
    macro_delta = (
        float(tta["macro4_cer"] - zero_shot["macro4_cer"])
        if tta.get("macro4_cer") is not None
        and zero_shot.get("macro4_cer") is not None
        else None
    )
    group_delta: Dict[str, float] = {}
    for group in GROUPS:
        zero = (zero_shot.get("per_group_cer") or {}).get(group)
        candidate = (tta.get("per_group_cer") or {}).get(group)
        if zero is not None and candidate is not None:
            group_delta[group] = float(candidate - zero)
    return {
        "micro_cer": micro_delta,
        "macro4_cer": macro_delta,
        "per_group_cer": group_delta,
    }


def _summarize_calibration_entry(
    path: Path,
    metric: dict[str, Any],
    label: str,
    calib_k: Optional[int],
    utts: Sequence[Utterance],
    utt_by_id: Dict[str, Utterance],
) -> dict[str, Any]:
    audit = metric.get("leakage_audit") or {}
    units = _extract_calibration_units(metric, utt_by_id)
    duration_by_uid = {utt.uid: utt.duration for utt in utts}
    per_diver: Dict[str, dict[str, Any]] = {}
    all_uids: List[str] = []
    n_missing_duration = 0
    for unit_name, uids in sorted(units.items()):
        unit_sec = 0.0
        unit_missing = 0
        for uid in uids:
            if uid in duration_by_uid:
                unit_sec += duration_by_uid[uid]
            else:
                unit_missing += 1
                n_missing_duration += 1
        all_uids.extend(uids)
        per_diver[unit_name] = {
            "n_adapt_uids": len(uids),
            "calibration_audio_sec": unit_sec,
            "calibration_minutes": unit_sec / 60.0,
            "n_missing_duration": unit_missing,
        }

    unique_uids = list(dict.fromkeys(all_uids))
    total_sec = float(
        sum(duration_by_uid[uid] for uid in unique_uids if uid in duration_by_uid)
    )
    n_divers = len(per_diver)
    mean_minutes_per_diver = (
        float(np.mean([item["calibration_minutes"] for item in per_diver.values()]))
        if per_diver
        else None
    )
    pooled_minutes_per_diver = total_sec / 60.0 / n_divers if n_divers else None

    views_out: Dict[str, Any] = {}
    per_view = metric.get("per_eval_view") or {}
    for view in ("e1b_a2.00", "e1gl_a1.90"):
        view_metric = per_view.get(view)
        if not isinstance(view_metric, dict):
            views_out[view] = {"status": "missing_view"}
            continue
        zero_shot = _compact_metric_score(view_metric.get("zero_shot"))
        tta = _compact_metric_score(view_metric.get("tta"))
        views_out[view] = {
            "status": "ok" if zero_shot is not None and tta is not None else "incomplete",
            "zero_shot": zero_shot,
            "tta": tta,
            "delta_tta_minus_zero_shot": _score_delta(zero_shot, tta),
            "hyp_path": view_metric.get("hyp_path"),
        }

    return {
        "label": label,
        "tag": metric.get("tag", path.stem),
        "calib_k": calib_k,
        "protocol": metric.get("protocol"),
        "metrics_path": rel_path(path),
        "n_adapt_uids": len(all_uids),
        "n_unique_adapt_uids": len(unique_uids),
        "n_eval_uids": audit.get("n_eval_uids"),
        "n_divers": n_divers,
        "total_calibration_audio_sec": total_sec,
        "mean_calibration_minutes_per_diver": mean_minutes_per_diver,
        "pooled_calibration_minutes_per_diver": pooled_minutes_per_diver,
        "per_diver": per_diver,
        "duration_source": "helium/metadata.jsonl:duration",
        "n_missing_duration": n_missing_duration,
        "leakage_audit_global_train_eval_disjoint": audit.get(
            "global_train_eval_disjoint"
        ),
        "full_2584_eval": metric.get("full_2584_eval"),
        "views": views_out,
    }


def build_calibration_curve_summary(
    utts: Sequence[Utterance],
) -> dict[str, Any]:
    utt_by_id = {utt.uid: utt for utt in utts}
    discovered: List[Tuple[str, Optional[int], Path]] = []
    seen: set[Path] = set()

    k_pattern = re.compile(r"^metrics_b1_cal_k(\d+)_split50\.json$")
    for path in sorted(B_TTA.glob("metrics_b1_cal_k*_split50.json")):
        match = k_pattern.match(path.name)
        if match:
            discovered.append((f"K={int(match.group(1))}", int(match.group(1)), path))
            seen.add(path)

    full50_candidates = [
        B_TTA / "metrics_b1_cal_full50_split50.json",
        B_TTA / "metrics_b1_cal_full50.json",
    ]
    for path in full50_candidates:
        if path.is_file() and path not in seen:
            discovered.append(("Full-50%", None, path))
            seen.add(path)

    def sort_key(item: Tuple[str, Optional[int], Path]) -> tuple[int, int, str]:
        _, k, path = item
        return (0 if k is not None else 1, k if k is not None else 0, path.name)

    entries: List[dict[str, Any]] = []
    for label, calib_k, path in sorted(discovered, key=sort_key):
        log(f"calibration discovery: {label} <- {rel_path(path)}")
        try:
            metric = _load_json(path)
            entry = _summarize_calibration_entry(
                path, metric, label, calib_k, utts, utt_by_id
            )
        except Exception as exc:  # noqa: BLE001
            log(f"  !! failed to summarize {path.name}: {type(exc).__name__}: {exc}")
            entries.append(
                {
                    "label": label,
                    "calib_k": calib_k,
                    "metrics_path": rel_path(path),
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        entry["status"] = "ok"
        entries.append(entry)
        if entry["mean_calibration_minutes_per_diver"] is not None:
            log(
                f"  {label}: adapt={entry['n_unique_adapt_uids']} uids, "
                f"{entry['total_calibration_audio_sec']:.2f}s, "
                f"{entry['mean_calibration_minutes_per_diver']:.3f} min/diver"
            )
        else:
            log(f"  {label}: calibration audio timing unavailable")

    expected_labels = ["K=10", "K=20", "K=40", "K=80", "Full-50%"]
    found_labels = {entry["label"] for entry in entries if entry.get("status") == "ok"}
    return {
        "generated_at": now_iso(),
        "discovery_globs": [
            "results/exp/b_tta/metrics_b1_cal_k*_split50.json",
            "results/exp/b_tta/metrics_b1_cal_full50_split50.json",
        ],
        "expected_labels": expected_labels,
        "missing_labels": [label for label in expected_labels if label not in found_labels],
        "duration_source": "helium/metadata.jsonl for exact leakage_audit adapt_uids",
        "mean_calibration_minutes_definition": (
            "mean over divers/units of that diver's calibration audio minutes"
        ),
        "entries": entries,
    }


# --------------------------------------------------------------------------- #
# Pareto deployment table
# --------------------------------------------------------------------------- #
def _pareto_tier_specs() -> List[dict[str, Any]]:
    return [
        {
            "tier_id": "I.1",
            "mode": "Mode I Real-Time",
            "name": "e1b_a2.00 + Qwen3-ASR-1.7B zero-shot",
            "frontend": "e1b_a2.00",
            "n_frontend_passes": 1,
            "n_qwen_passes": 1,
            "n_firered_passes": 0,
            "frontend_note": "single-view original-phase frontend; no Griffin-Lim",
            "hyp_paths": [B_MBR / "hyp_qwen3_e1b_a2.00.jsonl"],
            "asr_metric_paths": [B_MBR / "metrics_qwen3_e1b_a2.00.json"],
            "inference_hyp_paths": [],
            "tta_metric_paths": [],
            "gec_model": None,
            "deployment_note": "No GL and no GEC; suitable for live voice-link inference.",
        },
        {
            "tier_id": "I.2",
            "mode": "Mode I Real-Time",
            "name": "e1b_a2.00 + b1_v2 chamber TTA",
            "frontend": "e1b_a2.00",
            "n_frontend_passes": 1,
            "n_qwen_passes": 1,
            "n_firered_passes": 0,
            "frontend_note": "frozen TTA adapter; e1b inference path has no Griffin-Lim",
            "hyp_paths": [B_TTA / "hyp_b1_v2_group_e1b_a2.00.jsonl"],
            "asr_metric_paths": [B_MBR / "metrics_qwen3_e1b_a2.00.json"],
            "inference_hyp_paths": [B_TTA / "hyp_b1_v2_group_e1b_a2.00.jsonl"],
            "tta_metric_paths": [B_TTA / "metrics_b1_v2_group.json"],
            "gec_model": None,
            "deployment_note": "One-time unlabeled TTA (~51s/chamber); live inference needs 0ms GL.",
        },
        {
            "tier_id": "I.3",
            "mode": "Mode I Real-Time",
            "name": "e1initgl8_a2.00 + Qwen3-ASR-1.7B zero-shot",
            "frontend": "e1initgl8_a2.00",
            "n_frontend_passes": 1,
            "n_qwen_passes": 1,
            "n_firered_passes": 0,
            "frontend_note": "8-iter original-phase warm-start fast Griffin-Lim",
            "hyp_paths": [B_MBR / "hyp_qwen3_e1initgl8_a2.00.jsonl"],
            "asr_metric_paths": [B_MBR / "metrics_qwen3_e1initgl8_a2.00.json"],
            "inference_hyp_paths": [],
            "tta_metric_paths": [],
            "gec_model": None,
            "deployment_note": "Zero-training low-latency coherent front-end (4x faster than 32-iter GL).",
        },
        {
            "tier_id": "II.1",
            "mode": "Mode II Offline",
            "name": "e1gl_a1.90 + Qwen3-ASR-1.7B zero-shot",
            "frontend": "e1gl_a1.90",
            "n_frontend_passes": 1,
            "n_qwen_passes": 1,
            "n_firered_passes": 0,
            "frontend_note": "32-iteration random-phase Griffin-Lim at optimal alpha=1.90",
            "hyp_paths": [B_MBR / "hyp_qwen3_e1gl_a1.90.jsonl"],
            "asr_metric_paths": [B_MBR / "metrics_qwen3_e1gl_a1.90.json"],
            "inference_hyp_paths": [],
            "tta_metric_paths": [],
            "gec_model": None,
            "deployment_note": "Single-view coherent front-end baseline; no TTA or GEC.",
        },
        {
            "tier_id": "II.2",
            "mode": "Mode II Offline",
            "name": "e1gl_a1.90 + b1_v2 chamber TTA",
            "frontend": "e1gl_a1.90",
            "n_frontend_passes": 1,
            "n_qwen_passes": 1,
            "n_firered_passes": 0,
            "frontend_note": "32-iteration random-phase Griffin-Lim",
            "hyp_paths": [B_TTA / "hyp_b1_v2_group_e1gl_a1.90.jsonl"],
            "asr_metric_paths": [B_MBR / "metrics_qwen3_e1gl_a1.90.json"],
            "inference_hyp_paths": [B_TTA / "hyp_b1_v2_group_e1gl_a1.90.jsonl"],
            "tta_metric_paths": [B_TTA / "metrics_b1_v2_group.json"],
            "gec_model": None,
            "deployment_note": "Chamber TTA plus 32-iter GL front-end.",
        },
        {
            "tier_id": "II.3",
            "mode": "Mode II Offline",
            "name": "b1_v2 ROVER (TTA5 + ZS5 + FireRed)",
            "frontend": "e1gl_a1.90",
            "n_frontend_passes": 5,
            "n_qwen_passes": 10,
            "n_firered_passes": 7,
            "frontend_note": "multi-view front-end bank (5 core views reused across TTA/ZS/FireRed)",
            "hyp_paths": [B_TTA / "hyp_rover_b1_v2_grp_zs_fr.jsonl"],
            "asr_metric_paths": [B_MBR / "metrics_qwen3_e1gl_a1.90.json"],
            "inference_hyp_paths": [],
            "tta_metric_paths": [B_TTA / "metrics_b1_v2_group.json"],
            "gec_model": None,
            "deployment_note": "Best pure-acoustic open-vocab system (no LLM GEC).",
        },
        {
            "tier_id": "II.4",
            "mode": "Mode II Offline",
            "name": "b1_v2 ROVER + qwen3.8:27b gated GEC",
            "frontend": "e1gl_a1.90",
            "n_frontend_passes": 5,
            "n_qwen_passes": 10,
            "n_firered_passes": 7,
            "frontend_note": "multi-view front-end bank + offline qwen3.8:27b GEC",
            "hyp_paths": [D2 / "hyp_gec_gated_tta_v2_qwen38_27b.jsonl"],
            "asr_metric_paths": [B_MBR / "metrics_qwen3_e1gl_a1.90.json"],
            "inference_hyp_paths": [],
            "tta_metric_paths": [B_TTA / "metrics_b1_v2_group.json"],
            "gec_model": "qwen3.8:27b",
            "deployment_note": "TTA ROVER plus no-stream pinyin-gated LLM GEC.",
        },
        {
            "tier_id": "II.5",
            "mode": "Mode II Offline",
            "name": "b1_v2 ROVER + qwen4:35b-a3b gated GEC",
            "frontend": "e1gl_a1.90",
            "n_frontend_passes": 5,
            "n_qwen_passes": 10,
            "n_firered_passes": 7,
            "frontend_note": "multi-view front-end bank + offline qwen4:35b-a3b stream GEC",
            "hyp_paths": [D2 / "hyp_gec_gated_tta_v2_qwen4_stream.jsonl"],
            "asr_metric_paths": [B_MBR / "metrics_qwen3_e1gl_a1.90.json"],
            "inference_hyp_paths": [],
            "tta_metric_paths": [B_TTA / "metrics_b1_v2_group.json"],
            "gec_model": "qwen4:35b-a3b",
            "deployment_note": "TTA ROVER plus stream-context pinyin-gated LLM GEC.",
        },
        {
            "tier_id": "II.6",
            "mode": "Mode II Offline",
            "name": "zerotrain hetero ROVER (20 Qwen3 + 7 FireRed)",
            "frontend": "e1gl_a1.90",
            "n_frontend_passes": 8,
            "n_qwen_passes": 20,
            "n_firered_passes": 7,
            "frontend_note": "zero-training multi-view bank (8 e1gl + lightweight e1b/initGL views)",
            "hyp_paths": [B_MBR / "hyp_rover_hetero_bal.jsonl"],
            "asr_metric_paths": [B_MBR / "metrics_qwen3_e1gl_a1.90.json"],
            "inference_hyp_paths": [],
            "tta_metric_paths": [],
            "gec_model": None,
            "deployment_note": "Zero-training heterogeneous acoustic ROVER.",
        },
        {
            "tier_id": "II.7",
            "mode": "Mode II Offline",
            "name": "zerotrain hetero ROVER + qwen4:35b-a3b gated GEC",
            "frontend": "e1gl_a1.90",
            "n_frontend_passes": 8,
            "n_qwen_passes": 20,
            "n_firered_passes": 7,
            "frontend_note": "zero-training multi-view bank + offline qwen4:35b-a3b stream GEC",
            "hyp_paths": [D2 / "hyp_gec_gated_zerotrain_qwen4_stream.jsonl"],
            "asr_metric_paths": [B_MBR / "metrics_qwen3_e1gl_a1.90.json"],
            "inference_hyp_paths": [],
            "tta_metric_paths": [],
            "gec_model": "qwen4:35b-a3b",
            "deployment_note": "Best open-vocab offline tier (0 training, beats normal-air zero-shot).",
        },
    ]


def _metric_rtf(path: Path) -> Tuple[Optional[float], Optional[str]]:
    try:
        metric = _load_json(path)
    except Exception:
        return None, None
    overall = metric.get("overall")
    if isinstance(overall, dict) and overall.get("rtf") is not None:
        return float(overall["rtf"]), f"{rel_path(path)}:overall.rtf"
    if metric.get("rtf") is not None:
        return float(metric["rtf"]), f"{rel_path(path)}:rtf"
    return None, None


def _hyp_inference_rtf(
    path: Path, utt_by_id: Dict[str, Utterance]
) -> Optional[float]:
    try:
        rows = _read_jsonl(path, strict=False)
    except Exception:
        return None
    total_latency = 0.0
    total_duration = 0.0
    for row in rows:
        latency = row.get("latency")
        if latency is None:
            continue
        uid = row.get("id")
        duration = row.get("dur")
        if duration is None or float(duration) <= 0:
            utt = utt_by_id.get(str(uid)) if uid else None
            duration = utt.duration if utt is not None else None
        if duration is None or float(duration) <= 0:
            continue
        total_latency += float(latency)
        total_duration += float(duration)
    return total_latency / total_duration if total_duration > 0 else None


def _tta_wall(path: Optional[Path]) -> Tuple[Optional[float], Optional[str]]:
    if path is None:
        return None, None
    try:
        metric = _load_json(path)
    except Exception:
        return None, None
    units = metric.get("units") or []
    if not isinstance(units, list) or not units:
        return None, None
    total = 0.0
    n_seconds = 0
    for unit in units:
        if not isinstance(unit, dict):
            continue
        seconds = unit.get("seconds")
        if seconds is None:
            continue
        total += float(seconds)
        n_seconds += 1
    if not n_seconds:
        return None, None
    return total, f"{rel_path(path)}:sum(units[].seconds)"


def _score_hyp_ids(
    hyp_map: Dict[str, str],
    ids: set[str],
    utt_by_id: Dict[str, Utterance],
) -> Optional[dict[str, Any]]:
    if ids - set(hyp_map):
        return None
    selected = [utt_by_id[uid] for uid in sorted(ids)]
    errors = np.asarray([char_errors(utt.text, hyp_map[utt.uid]) for utt in selected])
    lengths = np.asarray([score_pair(utt.text, hyp_map[utt.uid])[3] for utt in selected])
    groups = np.asarray([utt.group for utt in selected], dtype=object)
    group_order = _present_groups(groups)
    per_group = _per_group_cer(errors, lengths, groups, group_order)
    ref_len = int(lengths.sum())
    return {
        "n_utt": len(selected),
        "micro_cer": float(errors.sum() / ref_len) if ref_len else None,
        "macro4_cer": _macro_from_group_cers(per_group),
        "per_group_cer": per_group,
    }


def build_pareto_table(
    utts: Sequence[Utterance],
    frontend_section: dict[str, Any],
) -> dict[str, Any]:
    utt_by_id = {utt.uid: utt for utt in utts}
    dataset_ids = _dataset_id_sets(utts)
    full_ids = dataset_ids["full_2584"]
    paired_ids = dataset_ids["paired_2269"]
    frontend_variants = frontend_section.get("variants", {})

    tiers: List[dict[str, Any]] = []
    for spec in _pareto_tier_specs():
        hyp_path = _first_existing(spec["hyp_paths"])
        base: dict[str, Any] = {
            "tier_id": spec["tier_id"],
            "mode": spec["mode"],
            "name": spec["name"],
            "frontend": spec["frontend"],
            "frontend_note": spec["frontend_note"],
            "hyp_path": rel_path(hyp_path) if hyp_path else None,
            "gec_model": spec["gec_model"],
            "deployment_note": spec["deployment_note"],
        }
        if hyp_path is None:
            base.update(
                {
                    "status": "skipped",
                    "reason": "missing_hypothesis_file",
                    "missing_candidates": [rel_path(path) for path in spec["hyp_paths"]],
                }
            )
            tiers.append(base)
            continue

        try:
            hyp_map, load_stats = _load_hyp_map(hyp_path)
        except Exception as exc:  # noqa: BLE001
            base.update(
                {
                    "status": "error",
                    "reason": "load_error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            tiers.append(base)
            continue

        full_scores = _score_hyp_ids(hyp_map, full_ids, utt_by_id)
        paired_scores = _score_hyp_ids(hyp_map, paired_ids, utt_by_id)
        if full_scores is None and paired_scores is None:
            base.update(
                {
                    "status": "skipped",
                    "reason": "incomplete_ids",
                    "load": load_stats,
                }
            )
            tiers.append(base)
            continue

        frontend_metrics = frontend_variants.get(spec["frontend"])
        frontend_rtf = None
        if isinstance(frontend_metrics, dict) and frontend_metrics.get("status") == "ok":
            frontend_rtf = frontend_metrics.get("single_thread_rtf")

        asr_metric_path = _first_existing(spec["asr_metric_paths"])
        asr_rtf = None
        asr_rtf_source = None
        if asr_metric_path is not None:
            asr_rtf, asr_rtf_source = _metric_rtf(asr_metric_path)

        inference_path = _first_existing(spec["inference_hyp_paths"])
        inference_rtf = (
            _hyp_inference_rtf(inference_path, utt_by_id)
            if inference_path is not None
            else None
        )

        tta_path = _first_existing(spec["tta_metric_paths"])
        tta_wall_sec, tta_source = _tta_wall(tta_path)
        mean_utt_dur = (
            sum(utt.duration for utt in utts) / len(utts) if utts else 4.398
        )
        firered_rtf, _ = _metric_rtf(B_MBR / "metrics_firered_e1gl_a1.90.json")
        gec_latency = None
        gec_rtf = 0.0
        if spec["gec_model"] is not None:
            sec_per_utt = GEC_LATENCY_SEC_PER_BATCH / GEC_LATENCY_BATCH_SIZE
            gec_rtf = sec_per_utt / mean_utt_dur
            gec_latency = {
                "sec_per_batch": GEC_LATENCY_SEC_PER_BATCH,
                "batch_size_utts": GEC_LATENCY_BATCH_SIZE,
                "sec_per_utt": sec_per_utt,
                "estimated_rtf": gec_rtf,
                "hardware": GEC_LATENCY_HARDWARE,
                "source": "measured local Ollama batch wall time on RTX 4090 D",
                "model": spec["gec_model"],
            }

        n_fe = int(spec.get("n_frontend_passes", 1))
        n_qw = int(spec.get("n_qwen_passes", 1))
        n_fr = int(spec.get("n_firered_passes", 0))
        eff_fe_rtf = (frontend_rtf * n_fe) if frontend_rtf is not None else None
        eff_asr_rtf = (
            (asr_rtf or 0.0) * n_qw + (firered_rtf or 0.005) * n_fr
            if asr_rtf is not None
            else None
        )
        total_rtf_estimate = (
            (eff_fe_rtf or 0.0) + (eff_asr_rtf or 0.0) + gec_rtf
            if eff_fe_rtf is not None and eff_asr_rtf is not None
            else None
        )

        base.update(
            {
                "status": "ok",
                "load": load_stats,
                "frontend_rtf_single_thread_cpu": frontend_rtf,
                "frontend_rtf_total_estimate": eff_fe_rtf,
                "frontend_rtf_source": "frontend_spectral_and_rtf",
                "asr_gpu_rtf": asr_rtf,
                "asr_gpu_rtf_total_estimate": eff_asr_rtf,
                "asr_gpu_rtf_source": asr_rtf_source,
                "asr_inference_rtf_from_hyp": inference_rtf,
                "asr_inference_rtf_source": rel_path(inference_path)
                if inference_path is not None
                else None,
                "gec_rtf_estimate": gec_rtf if spec["gec_model"] is not None else 0.0,
                "total_rtf_estimate": total_rtf_estimate,
                "tta_wall_sec": tta_wall_sec,
                "tta_wall_min": tta_wall_sec / 60.0 if tta_wall_sec is not None else None,
                "tta_wall_source": tta_source,
                "gec_latency": gec_latency,
                "full_2584": full_scores,
                "paired_2269": paired_scores,
                "cer_source": "recomputed from hypothesis JSONL with canonical scorer",
            }
        )
        log(
            f"pareto {spec['tier_id']}: full="
            f"{full_scores['micro_cer'] if full_scores else None}, "
            f"paired={paired_scores['micro_cer'] if paired_scores else None}"
        )
        tiers.append(base)

    return {
        "generated_at": now_iso(),
        "timing_components": {
            "frontend": "single-thread CPU RTF measured in section 1",
            "asr": "Qwen3 ASR GPU RTF from the indicated metrics JSON",
            "tta": "sum of adaptation/training units[].seconds in the indicated metrics JSON",
            "gec": "user-provided 3.7 s / 15 utts on RTX 4090 D",
        },
        "gec_latency_assumption": {
            "sec_per_batch": GEC_LATENCY_SEC_PER_BATCH,
            "batch_size_utts": GEC_LATENCY_BATCH_SIZE,
            "hardware": GEC_LATENCY_HARDWARE,
        },
        "notes": [
            "TTA wall time is a one-time adaptation cost, not per-utterance inference latency.",
            "For multi-view ROVER tiers, the measured Qwen3 ASR RTF is the reported component only.",
            "GEC latency is batched and should not be interpreted as a per-utterance streaming latency.",
        ],
        "tiers": tiers,
    }


# --------------------------------------------------------------------------- #
# Console summary
# --------------------------------------------------------------------------- #
def _fmt_num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and not math.isfinite(value):
        return "n/a"
    return f"{float(value):.{digits}f}"


def _fmt_ci(ci: Any, digits: int = 4) -> str:
    if not isinstance(ci, (list, tuple)) or len(ci) != 2:
        return "n/a"
    lo, hi = ci
    if lo is None or hi is None:
        return "n/a"
    return f"[{float(lo):+.{digits}f}, {float(hi):+.{digits}f}]"


def _fmt_pp(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * float(value):+.{digits}f} pp"


def _fmt_p(value: Any) -> str:
    if value is None:
        return "n/a"
    value = float(value)
    if value == 0.0:
        return "0"
    if value < 1e-4:
        return f"{value:.2e}"
    return f"{value:.4g}"


def print_console_summary(result: dict[str, Any]) -> None:
    print("\n" + "=" * 118)
    print("Ocean Engineering analysis summary")
    print("=" * 118)

    frontend = result["frontend_spectral_and_rtf"]
    subset = frontend["subset"]
    print("\n[1] Frontend spectral consistency and single-thread RTF")
    print(
        f"    subset: {subset['n_utt']} utts from {subset['n_speakers']} speakers, "
        f"{subset['audio_sec']:.2f}s audio, seed={subset['seed']}"
    )
    print(
        f"    {'variant':<22} {'RTF':>9} {'ms/utt':>9} "
        f"{'spectral conv.':>20} {'phase delta (rad)':>18}"
    )
    for name, item in frontend["variants"].items():
        if item.get("status") != "ok":
            print(f"    {name:<22} ERROR: {item.get('error')}")
            continue
        sc = (
            f"{item['spectral_convergence_mean']:.5f} "
            f"+/- {item['spectral_convergence_std']:.5f}"
        )
        print(
            f"    {name:<22} {item['single_thread_rtf']:>9.4f} "
            f"{item['ms_per_utt_mean']:>9.2f} {sc:>20} "
            f"{_fmt_num(item['phase_delta_rad_mean'], 5):>18}"
        )

    pairwise = result["pairwise_significance"]
    print("\n[2] Pairwise significance")
    print(
        f"    B={pairwise['settings']['bootstrap_B']}, "
        f"seed={pairwise['settings']['seed']}, "
        f"delta = b - a (negative favors b)"
    )
    print(f"    dataset sizes: {pairwise['dataset_sizes']}")
    for comparison in pairwise["comparisons"]:
        head = (
            f"    {comparison['id']:<4} [{comparison['category']}] "
            f"{comparison['a']} vs {comparison['b']}"
        )
        if comparison["status"] != "ok":
            print(f"{head}: {comparison['status']} ({comparison['reason']})")
            continue
        res = comparison["result"]
        boot = res["utt_bootstrap"]
        signs = res["speaker_sign"]
        mcn = res["mcnemar_utt"]
        print(f"{head}: n={res['n_utt']}")
        print(
            f"         micro {_fmt_num(res['cer_a'])} -> {_fmt_num(res['cer_b'])}; "
            f"dMicro={_fmt_pp(res['delta_micro'])} "
            f"CI={_fmt_ci(boot['delta_micro_ci95'])} "
            f"p={_fmt_p(boot['delta_micro_p_two_sided'])}"
        )
        print(
            f"         macro4 {_fmt_num(res['macro4_a'])} -> {_fmt_num(res['macro4_b'])}; "
            f"dMacro={_fmt_pp(res['delta_macro4'])} "
            f"CI={_fmt_ci(boot['delta_macro4_ci95'])} "
            f"p={_fmt_p(boot['delta_macro4_p_two_sided'])}"
        )
        print(
            f"         MAPSSWE z={_fmt_num(res['mapsswe']['z_stat'], 3)} "
            f"p={_fmt_p(res['mapsswe']['p_value'])}; "
            f"speaker sign {signs['n_speakers_improved']}/"
            f"{signs['n_speakers_degraded']}/{signs['n_speakers_tied']} "
            f"(imp/deg/tie), p={_fmt_p(signs['p_value'])}; "
            f"McNemar b/a={mcn['n_b_better']}/{mcn['n_a_better']}, "
            f"p={_fmt_p(mcn['p_value'])}"
        )

    print("\n    Negative-rewrite reduction (GEC raw -> gated)")
    for item in pairwise["negative_rewrite_reduction"]:
        if item["status"] != "ok":
            print(f"    {item['system']:<32} {item['status']} ({item['reason']})")
            continue
        res = item["result"]
        print(
            f"    {item['system']:<32} n={res['n_utt']} "
            f"worsened {res['n_raw_worsened']} -> {res['n_gated_worsened']}; "
            f"rates {100.0 * res['raw_negative_rewrite_rate']:.2f}% -> "
            f"{100.0 * res['gated_negative_rewrite_rate']:.2f}%; "
            f"McNemar p={_fmt_p(res['mcnemar_exact']['p_value_two_sided'])}"
        )

    calibration = result["calibration_curve_summary"]
    print("\n[3] Calibration curve summary")
    if calibration["missing_labels"]:
        print(f"    not yet found: {', '.join(calibration['missing_labels'])}")
    else:
        print("    all requested calibration files found")
    for entry in calibration["entries"]:
        if entry.get("status") != "ok":
            print(f"    {entry['label']:<10} ERROR: {entry.get('error')}")
            continue
        print(
            f"    {entry['label']:<10} adapt={entry['n_unique_adapt_uids']} "
            f"audio={entry['total_calibration_audio_sec']:.2f}s "
            f"({_fmt_num(entry['mean_calibration_minutes_per_diver'], 3)} min/diver), "
            f"eval n={entry['n_eval_uids']}"
        )
        for view in ("e1b_a2.00", "e1gl_a1.90"):
            view_item = entry["views"].get(view, {})
            if view_item.get("status") != "ok":
                print(f"      {view:<12} {view_item.get('status', 'missing')}")
                continue
            zero = view_item["zero_shot"]
            tta = view_item["tta"]
            delta = view_item["delta_tta_minus_zero_shot"]
            print(
                f"      {view:<12} micro {_fmt_num(zero['micro_cer'])} -> "
                f"{_fmt_num(tta['micro_cer'])} ({_fmt_pp(delta['micro_cer'])}), "
                f"macro4 {_fmt_num(zero['macro4_cer'])} -> "
                f"{_fmt_num(tta['macro4_cer'])} ({_fmt_pp(delta['macro4_cer'])})"
            )

    pareto = result["pareto_table"]
    print("\n[4] Operational deployment Pareto")
    print(
        f"    GEC latency assumption: {GEC_LATENCY_SEC_PER_BATCH:.1f}s / "
        f"{GEC_LATENCY_BATCH_SIZE} utts on {GEC_LATENCY_HARDWARE}"
    )
    for tier in pareto["tiers"]:
        if tier["status"] != "ok":
            print(
                f"    {tier['tier_id']:<4} {tier['mode']:<16} {tier['name']}: "
                f"{tier['status']} ({tier['reason']})"
            )
            continue
        full = tier["full_2584"] or {}
        paired = tier["paired_2269"] or {}
        gec = tier["gec_latency"]
        gec_text = (
            f"{gec['sec_per_utt']:.3f}s/utt" if gec is not None else "none"
        )
        tta_text = (
            f"{tier['tta_wall_sec']:.1f}s" if tier["tta_wall_sec"] is not None else "none"
        )
        print(
            f"    {tier['tier_id']:<4} {tier['mode']:<16} {tier['name']}"
        )
        print(
            f"         frontend RTF={_fmt_num(tier['frontend_rtf_single_thread_cpu'])} "
            f"ASR GPU RTF={_fmt_num(tier['asr_gpu_rtf'])} "
            f"TTA wall={tta_text} GEC={gec_text}"
        )
        print(
            f"         2584 micro/macro4={_fmt_num(full.get('micro_cer'))}/"
            f"{_fmt_num(full.get('macro4_cer'))}; "
            f"2269 micro/macro4={_fmt_num(paired.get('micro_cer'))}/"
            f"{_fmt_num(paired.get('macro4_cer'))}"
        )
    print("\n" + "=" * 118)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    started = time.perf_counter()
    log("Loading canonical HeliumSpeech metadata")
    utts = load_utterances()
    if len(utts) != EXPECTED_FULL:
        raise RuntimeError(f"expected {EXPECTED_FULL} utterances, got {len(utts)}")
    speaker_counts = Counter(utt.speaker_id for utt in utts)
    if len(speaker_counts) != 12 or min(speaker_counts.values()) < 4:
        raise RuntimeError(
            f"expected 12 speakers with >=4 utterances each, got {dict(speaker_counts)}"
        )

    log("=== Section 1/4: front-end spectral consistency and RTF ===")
    frontend_section = benchmark_frontend_spectral_and_rtf(utts)

    log("=== Section 2/4: pairwise significance ===")
    pairwise_section = build_pairwise_significance(utts)

    log("=== Section 3/4: calibration curve summary ===")
    calibration_section = build_calibration_curve_summary(utts)

    log("=== Section 4/4: operational deployment Pareto ===")
    pareto_section = build_pareto_table(utts, frontend_section)

    result = {
        "frontend_spectral_and_rtf": frontend_section,
        "pairwise_significance": pairwise_section,
        "calibration_curve_summary": calibration_section,
        "pareto_table": pareto_section,
    }
    _save_json(result, OUT_PATH)
    print_console_summary(result)
    log(f"wrote {rel_path(OUT_PATH)}")
    log(f"total elapsed: {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()






