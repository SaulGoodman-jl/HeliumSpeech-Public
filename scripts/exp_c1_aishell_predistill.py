#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 1C: cross-corpus AISHELL-1 physics-counterfactual pre-distillation.

This experiment uses public AISHELL-1 audio only.  It synthesises helium-like
degradations, trains an audio-only LoRA adapter with a frozen-base teacher, and
only then evaluates the adapter on HeliumSpeech.  No real helium audio is used
for training or model selection.

Subcommands
-----------
gen-synth
    Build deterministic degraded AISHELL-1 views and their manifest.
train
    Distil the frozen clean-air Qwen3-ASR teacher into audio-tower LoRA on the
    AISHELL-1 synthetic-train split, selecting on synthetic-dev speech only.
eval-helium
    Evaluate the resulting adapter on HeliumSpeech (and optionally the normal
    paired subset) with the Phase A1 output schema.

Examples
--------
    python scripts/exp_c1_aishell_predistill.py gen-synth --tag c1_v2
    python scripts/exp_c1_aishell_predistill.py gen-synth --selftest
    python scripts/exp_c1_aishell_predistill.py train \
        --synth-tag c1_v2 --run-tag c1_v2_r1 --smoke
    python scripts/exp_c1_aishell_predistill.py eval-helium \
        --adapter-dir checkpoints/c1/c1_v2_r1/best_adapter --run-tag c1_v2_r1
"""
from __future__ import annotations

import os

# Keep multiprocessing synthesis predictable on shared hosts.  These are set
# before numpy/librosa are imported by this module.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np

SCRIPTS = Path(__file__).resolve().parent
REPO = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

from common import (  # noqa: E402
    GROUPS,
    abs_path,
    breakdown,
    cer_stats,
    load_json,
    load_jsonl,
    load_utterances,
    log,
    normalize_text,
    save_json,
    save_jsonl,
    seed_everything,
)

AISHELL_ROOT = Path(os.environ.get("AISHELL_ROOT", "data/aishell"))
SYNTH_ROOT = REPO / "runs" / "aishell_synth"
CKPT_ROOT = REPO / "checkpoints" / "c1"
OUT = REPO / "results" / "exp" / "c1"
DEFAULT_MODEL_PATH = os.environ.get("QWEN3_ASR_MODEL", "Qwen/Qwen3-ASR-1.7B")

FS = 16000
NFFT = 512
HOP = 160
KNOTS_HZ = np.asarray([0.0, 1000.0, 2000.0, 4000.0, 8000.0], dtype=np.float64)
DEV_SPEAKERS = ("S0915", "S0916")
EXPECTED_AISHELL_UTTS = 7176
EXPECTED_HELIUM_UTTS = 2584
EXPECTED_NORMAL_UTTS = 2269
ASR_PREFIX = "language Chinese<asr_text>"
TAG_RE = re.compile(r"<\|[^>\n]*\|>|<asr_text>")
LANGUAGE_PREFIX_RE = re.compile(r"^\s*(?:language\s+)?(?:chinese|english)\s*$", re.I)
SAFE_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def safe_tag(value: str, label: str) -> str:
    if not SAFE_TAG_RE.fullmatch(value or ""):
        raise SystemExit(f"invalid {label} {value!r}; expected {SAFE_TAG_RE.pattern}")
    return value


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _sha_rng(*parts: Any) -> np.random.Generator:
    """Deterministic RNG independent of process order and Python hash salting."""
    payload = "|".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(digest, "little"))


def read_audio(path: str | Path) -> np.ndarray:
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != FS:
        import librosa

        x = librosa.resample(x.astype(np.float32), orig_sr=int(sr), target_sr=FS)
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.size == 0:
        raise ValueError(f"empty audio: {path}")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"non-finite audio: {path}")
    return x


def write_wav(path: str | Path, x: np.ndarray) -> None:
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(x, dtype=np.float32), FS, subtype="PCM_16")


@dataclass(frozen=True)
class AirUtt:
    uid: str
    air_wav: str
    text: str
    speaker_id: str
    split: str


def speaker_from_wav(path: str | Path) -> str:
    speaker = Path(path).parent.name
    if not re.fullmatch(r"S\d{4}", speaker):
        raise ValueError(f"cannot parse AISHELL speaker from {path}")
    return speaker


def _stratified_sample(rows: list[AirUtt], n: int, seed: int) -> list[AirUtt]:
    if n >= len(rows):
        return list(rows)
    by_speaker: dict[str, list[AirUtt]] = {}
    for row in rows:
        by_speaker.setdefault(row.speaker_id, []).append(row)
    rng = np.random.default_rng(seed)
    for speaker in sorted(by_speaker):
        values = by_speaker[speaker]
        order = rng.permutation(len(values))
        by_speaker[speaker] = [values[int(i)] for i in order]
    speakers = sorted(by_speaker)
    picked: list[AirUtt] = []
    cursor = {speaker: 0 for speaker in speakers}
    while len(picked) < n:
        progressed = False
        for speaker in speakers:
            values = by_speaker[speaker]
            pos = cursor[speaker]
            if pos < len(values) and len(picked) < n:
                picked.append(values[pos])
                cursor[speaker] += 1
                progressed = True
            if len(picked) >= n:
                break
        if not progressed:
            break
    return sorted(picked, key=lambda row: row.uid)


def _load_aishell_test(n: int, seed: int = 0) -> list[tuple[str, str, str]]:
    """Load AISHELL-1 test split directly from AISHELL_ROOT."""
    trans = AISHELL_ROOT / "transcript" / "aishell_transcript_v0.8.txt"
    wav_root = AISHELL_ROOT / "wav"
    if not trans.exists():
        raise SystemExit(f"AISHELL-1 not found at {AISHELL_ROOT} (set AISHELL_ROOT env var)")
    text_map: dict[str, str] = {}
    for line in trans.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            text_map[parts[0]] = "".join(parts[1:])
    rows = []
    for wav in sorted(wav_root.rglob("*.wav")):
        uid = wav.stem
        if uid in text_map and text_map[uid]:
            rows.append((uid, str(wav), text_map[uid]))
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows[:n]


def load_aishell_rows(n: int, seed: int) -> list[AirUtt]:
    """Load AISHELL-1 test split via self-contained transcript/wav loader."""
    raw = _load_aishell_test(10**9, seed=seed)
    if len(raw) != EXPECTED_AISHELL_UTTS:
        raise SystemExit(
            f"AISHELL-1 loader returned {len(raw)} utterances, expected "
            f"{EXPECTED_AISHELL_UTTS}; check {AISHELL_ROOT}"
        )
    root = AISHELL_ROOT.resolve()
    seen: set[str] = set()
    staged: list[AirUtt] = []
    for uid, wav, text in raw:
        if uid in seen:
            raise SystemExit(f"duplicate AISHELL uid: {uid}")
        seen.add(uid)
        resolved = Path(wav).resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise SystemExit(f"AISHELL wav escaped corpus root: {resolved}") from exc
        if "/datasets/HeMandarin/" in resolved.as_posix():
            raise SystemExit(f"refusing forbidden HeMandarin path: {resolved}")
        if not text.strip():
            raise SystemExit(f"empty AISHELL transcript: {uid}")
        staged.append(AirUtt(uid, str(resolved), text, speaker_from_wav(resolved), "train"))

    speakers = sorted({row.speaker_id for row in staged})
    if len(speakers) != 20:
        raise SystemExit(f"expected 20 AISHELL speakers, got {len(speakers)}: {speakers}")
    expected_dev = list(speakers[-2:])
    if tuple(expected_dev) != DEV_SPEAKERS:
        raise SystemExit(f"expected synth-dev speakers {DEV_SPEAKERS}, got {tuple(expected_dev)}")

    if n <= 0:
        raise SystemExit("--n must be positive")
    if n > len(staged):
        log(f"--n {n} exceeds AISHELL size; using all {len(staged)} utterances")
        n = len(staged)
    selected = _stratified_sample(staged, n, seed)
    dev_set = set(DEV_SPEAKERS)
    out = [
        AirUtt(row.uid, row.air_wav, row.text, row.speaker_id,
               "dev" if row.speaker_id in dev_set else "train")
        for row in selected
    ]
    if not any(row.split == "train" for row in out):
        raise SystemExit("selected AISHELL subset has no synth-train utterances")
    if not any(row.split == "dev" for row in out):
        raise SystemExit("selected AISHELL subset has no synth-dev utterances")
    return out


def verify_zero_helium_overlap(aishell_rows: list[AirUtt]) -> dict[str, Any]:
    """Audit that AISHELL identifiers/files cannot overlap HeliumSpeech.

    Only HeliumSpeech *metadata names* are read here.  No HeliumSpeech audio or
    transcript is used by synthesis, training, or dev selection.
    """
    meta_path = REPO / "helium" / "metadata.jsonl"
    if not meta_path.exists():
        raise SystemExit(f"cannot verify zero Helium overlap; missing {meta_path}")

    helium_names: set[str] = set()
    helium_speakers: set[str] = set()
    helium_rows = 0
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        helium_rows += 1
        for key in ("id", "legacy_key", "wav", "original_wav"):
            value = rec.get(key)
            if value:
                helium_names.add(str(value))
                helium_names.add(Path(str(value)).stem)
        if rec.get("speaker_id"):
            helium_speakers.add(str(rec["speaker_id"]))

    aishell_names: set[str] = set()
    for row in aishell_rows:
        aishell_names.add(row.uid)
        aishell_names.add(Path(row.air_wav).stem)
        aishell_names.add(Path(row.air_wav).name)

    name_overlap = sorted(aishell_names & helium_names)
    speaker_overlap = sorted({row.speaker_id for row in aishell_rows} & helium_speakers)
    if name_overlap or speaker_overlap:
        raise SystemExit(
            "AISHELL/HeliumSpeech overlap detected: "
            f"names={name_overlap[:5]} speakers={speaker_overlap[:5]}"
        )
    return {
        "verified": True,
        "method": "AISHELL uid/wav basename vs Helium id/legacy_key/wav/original_wav basename",
        "helium_metadata_rows": helium_rows,
        "aishell_utterances": len(aishell_rows),
        "name_overlap": name_overlap,
        "speaker_overlap": speaker_overlap,
        "helium_audio_used": False,
        "helium_transcripts_used": False,
    }


def split_audit(rows: list[AirUtt]) -> dict[str, Any]:
    train = [row for row in rows if row.split == "train"]
    dev = [row for row in rows if row.split == "dev"]
    train_speakers = sorted({row.speaker_id for row in train})
    dev_speakers = sorted({row.speaker_id for row in dev})
    if dev_speakers != list(DEV_SPEAKERS):
        raise SystemExit(f"synth-dev speakers must be {DEV_SPEAKERS}, got {dev_speakers}")
    if len(train_speakers) != 18:
        raise SystemExit(f"synth-train must contain 18 speakers, got {len(train_speakers)}")
    if set(train_speakers) & set(dev_speakers):
        raise SystemExit("AISHELL speaker leak between synth-train and synth-dev")
    return {
        "train_speakers": train_speakers,
        "dev_speakers": dev_speakers,
        "n_train_speakers": len(train_speakers),
        "n_dev_speakers": len(dev_speakers),
        "n_train_utts": len(train),
        "n_dev_utts": len(dev),
    }


def _strictly_increasing_knots(src_knots: np.ndarray) -> np.ndarray:
    """np.maximum.accumulate + epsilon, then fail loudly on impossible maps."""
    src = np.maximum.accumulate(np.asarray(src_knots, dtype=np.float64))
    src = src + np.arange(src.size, dtype=np.float64) * 1e-6
    if src.size != KNOTS_HZ.size or np.any(np.diff(src) <= 0.0):
        raise ValueError(f"non-monotone helium warp knots: {src.tolist()}")
    if src[0] < 0.0 or src[-1] > FS / 2:
        raise ValueError(f"helium warp knots outside Nyquist: {src.tolist()}")
    return src


def forward_helium_warp(
    x: np.ndarray,
    alpha_base: float,
    jitter: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Nonlinear forward heliox warp: output f reads source f / alpha(f)."""
    import librosa

    src_knots = _strictly_increasing_knots(KNOTS_HZ / (alpha_base * jitter))
    D = librosa.stft(x.astype(np.float32), n_fft=NFFT, hop_length=HOP)
    mag, phase = np.abs(D), np.angle(D)
    freqs = np.fft.rfftfreq(NFFT, 1.0 / FS)
    src = np.clip(np.interp(freqs, KNOTS_HZ, src_knots), 0.0, freqs[-1])
    warped = np.empty_like(mag)
    for t in range(mag.shape[1]):
        warped[:, t] = np.interp(src, freqs, mag[:, t])
    y = librosa.istft(
        warped * np.exp(1j * phase),
        n_fft=NFFT,
        hop_length=HOP,
        length=len(x),
    )
    return y.astype(np.float32), src_knots


def _warp_magnitude(D: np.ndarray, alpha: float) -> np.ndarray:
    freqs = np.fft.rfftfreq(NFFT, 1.0 / FS)
    src = np.clip(freqs * alpha, 0.0, freqs[-1])
    out = np.empty_like(D)
    for t in range(D.shape[1]):
        out[:, t] = np.interp(src, freqs, D[:, t])
    return out


def warp_stft_griffinlim_seeded(
    x: np.ndarray,
    alpha: float,
    n_iter: int,
    random_state: int,
) -> np.ndarray:
    """p3_e1 e1gl primitive with an explicit deterministic GL initialisation."""
    import librosa

    if alpha == 1.0:
        return x.astype(np.float32)
    D = librosa.stft(x.astype(np.float32), n_fft=NFFT, hop_length=HOP)
    mag = _warp_magnitude(np.abs(D), alpha)
    y = librosa.griffinlim(
        mag,
        n_fft=NFFT,
        n_iter=int(n_iter),
        hop_length=HOP,
        length=len(x),
        random_state=int(random_state),
    )
    return y.astype(np.float32)


def _pink_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n).astype(np.float64)
    freqs = np.fft.rfftfreq(n, 1.0 / FS)
    scale = 1.0 / np.sqrt(np.maximum(freqs, 1.0))
    pink = np.fft.irfft(np.fft.rfft(white) * scale, n=n)
    return pink.astype(np.float32)


def apply_chamber_channel(
    x: np.ndarray,
    *,
    tilt_db: float,
    ripple_amp_db: float,
    ripple_cycles: float,
    ripple_phase: float,
    hp_hz: float,
    hp_depth_db: float,
    snr_db: float,
    white_mix: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """P2-style high-frequency tilt, mild ripple, HP coloration, and noise bed."""
    import librosa

    D = librosa.stft(x.astype(np.float32), n_fft=NFFT, hop_length=HOP)
    freqs = np.fft.rfftfreq(NFFT, 1.0 / FS)
    tilt = tilt_db * (freqs - 1000.0) / (freqs[-1] - 1000.0)
    ripple = ripple_amp_db * np.sin(
        2.0 * np.pi * ripple_cycles * freqs / freqs[-1] + ripple_phase
    )
    hp = np.where(
        freqs < hp_hz,
        -hp_depth_db * ((hp_hz - freqs) / max(hp_hz, 1.0)) ** 2,
        0.0,
    )
    gain = 10.0 ** ((tilt + ripple + hp)[:, None] / 20.0)
    y = librosa.istft(D * gain, n_fft=NFFT, hop_length=HOP, length=len(x)).astype(np.float32)

    p_sig = float(np.mean(y.astype(np.float64) ** 2))
    if p_sig <= 1e-12:
        return y
    white = rng.standard_normal(len(y)).astype(np.float64)
    pink = _pink_noise(len(y), rng).astype(np.float64)
    white_rms = float(np.sqrt(np.mean(white**2)))
    pink_rms = float(np.sqrt(np.mean(pink**2)))
    if white_rms < 1e-9 or pink_rms < 1e-9:
        raise ValueError("failed to generate chamber noise")
    noise = white_mix * (white / white_rms) + (1.0 - white_mix) * (pink / pink_rms)
    noise_rms = float(np.sqrt(np.mean(noise**2)))
    p_noise = p_sig / (10.0 ** (snr_db / 10.0))
    noise *= math.sqrt(p_noise) / max(noise_rms, 1e-12)
    return (y.astype(np.float64) + noise).astype(np.float32)


def frontend_choice(
    uid: str,
    view_idx: int,
    views_per_utt: int,
    seed: int,
) -> tuple[str, float, int | None]:
    rng = _sha_rng(seed, uid, view_idx, "frontend")
    if view_idx == 0:
        if views_per_utt == 1 and rng.random() >= 0.70:
            fe_type = "e1b"
        else:
            fe_type = "e1gl"
        alpha_fe = 2.00
    elif view_idx == 1:
        fe_type = "e1b"
        alpha_fe = 2.00
    else:
        fe_type = "e1gl" if view_idx % 2 == 0 else "e1b"
        alpha_fe = float(rng.choice(np.asarray([1.90, 2.00, 2.10], dtype=np.float64)))
    random_state = int(rng.integers(0, 2**31 - 1)) if fe_type == "e1gl" else None
    return fe_type, alpha_fe, random_state


def peak_normalize(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if not np.all(np.isfinite(y)):
        raise ValueError("synthesis produced non-finite samples")
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0.99:
        y = (y * (0.99 / peak)).astype(np.float32)
    return y


def synthesize_view(
    x: np.ndarray,
    *,
    uid: str,
    view_idx: int,
    views_per_utt: int,
    seed: int,
    gl_iters: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    rng = _sha_rng(seed, uid, view_idx, "synthesis")
    alpha_base = float(rng.uniform(1.80, 2.55))
    jitter = np.asarray(
        [
            1.0,
            rng.uniform(0.92, 1.04),
            1.0,
            rng.uniform(0.96, 1.06),
            1.0,
        ],
        dtype=np.float64,
    )
    y, src_knots = forward_helium_warp(x, alpha_base, jitter)

    tilt_db = float(rng.uniform(-20.0, -4.0))
    ripple_amp_db = float(rng.uniform(0.0, 3.0))
    ripple_cycles = float(rng.uniform(1.0, 3.0))
    ripple_phase = float(rng.uniform(0.0, 2.0 * np.pi))
    hp_hz = float(rng.uniform(100.0, 280.0))
    hp_depth_db = float(rng.uniform(6.0, 18.0))
    snr_db = float(rng.uniform(5.0, 20.0))
    white_mix = float(rng.uniform(0.20, 0.80))
    y = apply_chamber_channel(
        y,
        tilt_db=tilt_db,
        ripple_amp_db=ripple_amp_db,
        ripple_cycles=ripple_cycles,
        ripple_phase=ripple_phase,
        hp_hz=hp_hz,
        hp_depth_db=hp_depth_db,
        snr_db=snr_db,
        white_mix=white_mix,
        rng=rng,
    )

    fe_type, alpha_fe, random_state = frontend_choice(uid, view_idx, views_per_utt, seed)
    if fe_type == "e1gl":
        y = warp_stft_griffinlim_seeded(y, alpha_fe, int(gl_iters), int(random_state))
    elif fe_type == "e1b":
        from p3_e1 import warp_stft

        y = warp_stft(y, alpha_fe)
    else:
        raise AssertionError(f"unexpected frontend {fe_type}")

    y = peak_normalize(y)
    if y.shape != x.shape:
        raise AssertionError(f"length mismatch for {uid} v{view_idx}: {y.shape} != {x.shape}")
    meta = {
        "view_idx": int(view_idx),
        "fe_type": fe_type,
        "alpha_base": float(alpha_base),
        "alpha_fe": float(alpha_fe),
        "tilt_db": float(tilt_db),
        "snr_db": float(snr_db),
        "jitter": [float(v) for v in jitter],
        "src_knots_hz": [float(v) for v in src_knots],
        "ripple_amp_db": float(ripple_amp_db),
        "ripple_cycles": float(ripple_cycles),
        "ripple_phase": float(ripple_phase),
        "hp_hz": float(hp_hz),
        "hp_depth_db": float(hp_depth_db),
        "white_mix": float(white_mix),
        "gl_iters": int(gl_iters) if fe_type == "e1gl" else None,
        "gl_random_state": int(random_state) if random_state is not None else None,
    }
    return y, meta


def _synthesize_utt_job(job: dict[str, Any]) -> dict[str, Any]:
    uid = job["uid"]
    air_wav = job["air_wav"]
    out_dir = Path(job["out_dir"])
    views_per_utt = int(job["views_per_utt"])
    existing = job.get("existing_views") or {}
    x = read_audio(air_wav)
    views: list[dict[str, Any]] = []
    for view_idx in range(views_per_utt):
        wav_path = (out_dir / f"v{view_idx}" / f"{uid}.wav").resolve()
        old = existing.get(str(view_idx))
        required = {"view_idx", "wav", "fe_type", "alpha_base", "tilt_db", "snr_db"}
        if old and wav_path.exists() and required <= set(old):
            view = dict(old)
            view["wav"] = str(wav_path)
        else:
            y, meta = synthesize_view(
                x,
                uid=uid,
                view_idx=view_idx,
                views_per_utt=views_per_utt,
                seed=int(job["seed"]),
                gl_iters=int(job["gl_iters"]),
            )
            write_wav(wav_path, y)
            view = dict(meta)
            view["wav"] = str(wav_path)
        views.append(jsonable(view))
    views.sort(key=lambda v: int(v["view_idx"]))
    return {
        "uid": uid,
        "speaker_id": job["speaker_id"],
        "split": job["split"],
        "air_wav": str(Path(air_wav).resolve()),
        "text": job["text"],
        "views": views,
    }


def _read_existing_manifest(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for rec in load_jsonl(path):
        uid = rec.get("uid")
        if not uid:
            continue
        out[uid] = {str(v["view_idx"]): v for v in rec.get("views", [])}
    return out


def run_selftest(seed: int, views_per_utt: int, gl_iters: int) -> None:
    rows = load_aishell_rows(EXPECTED_AISHELL_UTTS, seed)
    overlap = verify_zero_helium_overlap(rows)
    split_audit(rows)
    picks = [
        next(row for row in rows if row.split == "train"),
        next(row for row in rows if row.split == "dev"),
    ]
    test_views = max(3, int(views_per_utt))
    checked = 0
    with tempfile.TemporaryDirectory(prefix="c1_selftest_") as tmp:
        root = Path(tmp)
        import soundfile as sf

        for row in picks:
            clean = read_audio(row.air_wav)
            for view_idx in range(test_views):
                y, meta = synthesize_view(
                    clean,
                    uid=row.uid,
                    view_idx=view_idx,
                    views_per_utt=test_views,
                    seed=seed,
                    gl_iters=gl_iters,
                )
                assert np.all(np.isfinite(y)), f"non-finite output {row.uid} v{view_idx}"
                rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))
                peak = float(np.max(np.abs(y)))
                assert rms > 1e-4 and peak > 1e-4, (
                    f"silent output {row.uid} v{view_idx}: rms={rms} peak={peak}"
                )
                assert y.shape == clean.shape, (
                    f"length mismatch {row.uid} v{view_idx}: {y.shape} != {clean.shape}"
                )
                src = np.asarray(meta["src_knots_hz"], dtype=np.float64)
                assert np.all(np.diff(src) > 0.0), f"non-monotone knots {row.uid} v{view_idx}: {src}"
                wav = root / f"v{view_idx}" / f"{row.uid}.wav"
                write_wav(wav, y)
                readback, sr = sf.read(str(wav), dtype="float32")
                assert sr == FS, f"sample rate {sr} != {FS}"
                assert len(readback) == len(clean), (
                    f"PCM16 readback length changed {len(readback)} != {len(clean)}"
                )
                assert np.max(np.abs(readback - clean)) > 1e-4, (
                    f"synthetic view is identical to clean audio: {row.uid} v{view_idx}"
                )
                assert sf.info(str(wav)).subtype == "PCM_16", "wav subtype is not PCM_16"
                checked += 1
    log(
        f"gen-synth selftest passed: {len(picks)} real AISHELL wavs, "
        f"{checked} views, zero Helium overlap verified "
        f"({overlap['helium_metadata_rows']} metadata names audited)"
    )


def command_gen_synth(args: argparse.Namespace) -> None:
    if args.views_per_utt < 1:
        raise SystemExit("--views-per-utt must be >= 1")
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    if args.gl_iters < 1:
        raise SystemExit("--gl-iters must be >= 1")

    rows = load_aishell_rows(args.n, args.seed)
    overlap = verify_zero_helium_overlap(rows)
    split = split_audit(rows)
    if args.selftest:
        run_selftest(args.seed, args.views_per_utt, args.gl_iters)
        return
    if not args.tag:
        raise SystemExit("gen-synth requires --tag (or use --selftest)")
    tag = safe_tag(args.tag, "tag")
    out_dir = SYNTH_ROOT / tag
    if args.overwrite and out_dir.exists():
        log(f"overwriting {out_dir.relative_to(REPO)}")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"
    existing = {} if args.overwrite else _read_existing_manifest(manifest_path)

    jobs = [
        {
            "uid": row.uid,
            "air_wav": row.air_wav,
            "text": row.text,
            "speaker_id": row.speaker_id,
            "split": row.split,
            "out_dir": str(out_dir),
            "views_per_utt": args.views_per_utt,
            "seed": args.seed,
            "gl_iters": args.gl_iters,
            "existing_views": existing.get(row.uid, {}),
        }
        for row in rows
    ]
    log(
        f"AISHELL synth: {len(rows)} utts, {args.views_per_utt} views, "
        f"train={split['n_train_utts']} dev={split['n_dev_utts']}, "
        f"workers={args.workers}, tag={tag}"
    )
    t0 = time.time()
    records: list[dict[str, Any]] = []
    with mp.Pool(processes=args.workers) as pool:
        for done, rec in enumerate(pool.imap_unordered(_synthesize_utt_job, jobs, chunksize=2), 1):
            records.append(rec)
            if done % 50 == 0 or done == len(jobs):
                rate = done / max(time.time() - t0, 1e-6)
                log(f"  {done}/{len(jobs)} ({rate:.1f} utt/s)")
    records.sort(key=lambda rec: rec["uid"])

    tmp_manifest = manifest_path.with_suffix(".jsonl.tmp")
    with open(tmp_manifest, "w", encoding="utf-8") as fo:
        for rec in records:
            fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_manifest.replace(manifest_path)

    audit = {
        "experiment": "Phase1C/AISHELL synthesis",
        "schema_version": 1,
        "tag": tag,
        "aishell_root": str(AISHELL_ROOT),
        "n_requested": int(args.n),
        "n_used": len(rows),
        "views_per_utt": int(args.views_per_utt),
        "gl_iters": int(args.gl_iters),
        "seed": int(args.seed),
        "split": split,
        "helium_overlap": overlap,
        "real_helium_used_for_synthesis_or_training": False,
        "generated_at": now_iso(),
    }
    save_json(audit, out_dir / "audit.json")
    log(
        f"manifest -> {manifest_path.relative_to(REPO)} "
        f"({len(records)} rows, {len(records) * args.views_per_utt} wavs) in "
        f"{time.time() - t0:.0f}s"
    )


@dataclass
class SynthUtt:
    uid: str
    text: str
    speaker_id: str
    split: str
    air_wav: str
    views: list[dict[str, Any]]
    duration: float = 0.0


def _view_path(row: SynthUtt, view_idx: int = 0) -> str:
    for view in row.views:
        if int(view["view_idx"]) == view_idx:
            return str(view["wav"])
    raise KeyError(f"{row.uid} has no view {view_idx}")


def load_synth_manifest(path: Path) -> list[SynthUtt]:
    import soundfile as sf

    if not path.exists():
        raise SystemExit(f"missing synth manifest: {path}")
    rows: list[SynthUtt] = []
    for rec in load_jsonl(path):
        required = {"uid", "speaker_id", "split", "air_wav", "text", "views"}
        if not required <= set(rec):
            raise SystemExit(f"manifest row missing keys: {sorted(required - set(rec))}")
        views = [dict(v) for v in rec["views"] if Path(str(v["wav"])).exists()]
        if not views:
            raise SystemExit(f"no existing synth views for {rec['uid']}")
        if int(views[0].get("view_idx", -1)) != 0 and not any(
            int(v["view_idx"]) == 0 for v in views
        ):
            raise SystemExit(f"{rec['uid']} has no view 0")
        air_wav = str(Path(rec["air_wav"]).resolve())
        if not Path(air_wav).exists():
            raise SystemExit(f"missing clean AISHELL wav for {rec['uid']}: {air_wav}")
        duration = sf.info(str(views[0]["wav"])).frames / float(FS)
        rows.append(
            SynthUtt(
                uid=str(rec["uid"]),
                text=str(rec["text"]),
                speaker_id=str(rec["speaker_id"]),
                split=str(rec["split"]),
                air_wav=air_wav,
                views=views,
                duration=float(duration),
            )
        )
    if not rows:
        raise SystemExit(f"empty synth manifest: {path}")
    if len({row.uid for row in rows}) != len(rows):
        raise SystemExit("duplicate uid in synth manifest")
    return sorted(rows, key=lambda row: row.uid)


def _round_robin_limit(rows: list[SynthUtt], limit: int, seed: int) -> list[SynthUtt]:
    if limit <= 0 or limit >= len(rows):
        return list(rows)
    by_speaker: dict[str, list[SynthUtt]] = {}
    for row in rows:
        by_speaker.setdefault(row.speaker_id, []).append(row)
    rng = np.random.default_rng(seed)
    for speaker in sorted(by_speaker):
        order = rng.permutation(len(by_speaker[speaker]))
        by_speaker[speaker] = [by_speaker[speaker][int(i)] for i in order]
    speakers = sorted(by_speaker)
    cursor = {speaker: 0 for speaker in speakers}
    picked: list[SynthUtt] = []
    while len(picked) < limit:
        progressed = False
        for speaker in speakers:
            values = by_speaker[speaker]
            pos = cursor[speaker]
            if pos < len(values) and len(picked) < limit:
                picked.append(values[pos])
                cursor[speaker] += 1
                progressed = True
            if len(picked) >= limit:
                break
        if not progressed:
            break
    return sorted(picked, key=lambda row: row.uid)


def _generate_paths(
    model,
    processor,
    paths: list[str],
    *,
    max_new_tokens: int,
    device: str,
    fatal_single: bool,
) -> list[str]:
    import torch
    import exp_a2_qwen3_ccft as a2

    try:
        return a2.gen_batch(model, processor, paths, max_new_tokens, device)
    except torch.cuda.OutOfMemoryError:
        if len(paths) == 1:
            raise
        torch.cuda.empty_cache()
        mid = len(paths) // 2
        return _generate_paths(
            model, processor, paths[:mid], max_new_tokens=max_new_tokens,
            device=device, fatal_single=fatal_single,
        ) + _generate_paths(
            model, processor, paths[mid:], max_new_tokens=max_new_tokens,
            device=device, fatal_single=fatal_single,
        )
    except Exception as exc:  # noqa: BLE001 - isolate one bad utterance
        if len(paths) == 1:
            if fatal_single:
                raise
            log(f"  !! generation failed for {paths[0]}: {type(exc).__name__}: {exc}")
            return [""]
        mid = len(paths) // 2
        return _generate_paths(
            model, processor, paths[:mid], max_new_tokens=max_new_tokens,
            device=device, fatal_single=fatal_single,
        ) + _generate_paths(
            model, processor, paths[mid:], max_new_tokens=max_new_tokens,
            device=device, fatal_single=fatal_single,
        )


def transcribe_synth_dev(
    model,
    processor,
    rows: list[SynthUtt],
    *,
    batch_size: int,
    max_new_tokens: int,
    device: str,
) -> list[dict[str, Any]]:
    tok = processor.tokenizer
    old_side = tok.padding_side
    was_training = model.training
    tok.padding_side = "left"
    model.eval()
    by_id: dict[str, dict[str, Any]] = {}
    try:
        order = sorted(range(len(rows)), key=lambda i: rows[i].duration)
        for start in range(0, len(order), batch_size):
            batch = [rows[i] for i in order[start : start + batch_size]]
            paths = [_view_path(row, 0) for row in batch]
            t0 = time.perf_counter()
            hyps = _generate_paths(
                model, processor, paths,
                max_new_tokens=max_new_tokens, device=device, fatal_single=True,
            )
            elapsed = time.perf_counter() - t0
            for row, hyp in zip(batch, hyps):
                text = TAG_RE.sub("", hyp or "").replace("assistant\n", "").strip()
                by_id[row.uid] = {"id": row.uid, "hyp": text, "latency": elapsed / len(batch)}
    finally:
        tok.padding_side = old_side
        model.train(was_training)
    return [by_id[row.uid] for row in rows]


def score_synth_dev(rows: list[SynthUtt], preds: list[dict[str, Any]]) -> dict[str, Any]:
    refs = [row.text for row in rows]
    hyps = [pred["hyp"] for pred in preds]
    stats = cer_stats(refs, hyps)
    n_empty = sum(1 for hyp in hyps if not normalize_text(hyp))
    n_cjk = sum(1 for hyp in hyps if re.search(r"[\u4e00-\u9fff]", hyp))
    by_speaker = breakdown(rows, refs, hyps, "speaker_id")
    return {
        "n": len(rows),
        "cer": stats["cer"],
        "sub": stats["sub"],
        "del": stats["del"],
        "ins": stats["ins"],
        "ref_len": stats["ref_len"],
        "sub_rate": stats["sub_rate"],
        "del_rate": stats["del_rate"],
        "ins_rate": stats["ins_rate"],
        "n_empty": n_empty,
        "n_nonempty": len(rows) - n_empty,
        "empty_rate": n_empty / len(rows) if rows else 1.0,
        "cjk_rate": n_cjk / len(rows) if rows else 0.0,
        "by_speaker": by_speaker,
    }


def lr_at(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def train_and_select(model, processor, train_rows, dev_rows, args, device, preflight):
    import torch
    import exp_a2_qwen3_ccft as a2

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    n_pairs = len(train_rows)
    micro_per_epoch = math.ceil(n_pairs / args.batch_size)
    steps_per_epoch = math.ceil(micro_per_epoch / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio)) if total_steps else 0
    best_dir = CKPT_ROOT / args.run_tag / "best_adapter"
    best_cer = float("inf")
    best_epoch = -1
    best_step = -1
    history: list[dict[str, Any]] = []
    step_times: list[float] = []
    rng = np.random.default_rng(args.seed)
    alignment = {"checked_batches": 0, "checked_tokens": 0, "passed": True}
    finite_checks = 0
    opt_step = 0
    last_dev_score: dict[str, Any] = {"n_nonempty": 0, "cer": float("inf")}

    def evaluate(epoch: int, step: int, phase: str) -> dict[str, Any]:
        nonlocal best_cer, best_epoch, best_step, last_dev_score
        preds = transcribe_synth_dev(
            model,
            processor,
            dev_rows,
            batch_size=args.eval_batch_size,
            max_new_tokens=args.max_new_tokens,
            device=device,
        )
        score = score_synth_dev(dev_rows, preds)
        last_dev_score = score
        history.append({
            "epoch": int(epoch),
            "step": int(step),
            "phase": phase,
            "dev": score,
        })
        log(
            f"  {phase} epoch={epoch} step={step} dev CER={score['cer']:.4f} "
            f"empty={score['empty_rate']:.3f} n={score['n']}"
        )
        if score["cer"] < best_cer:
            best_cer = float(score["cer"])
            best_epoch = int(epoch)
            best_step = int(step)
            meta = {
                "phase": "Phase1C",
                "run_tag": args.run_tag,
                "synth_tag": args.synth_tag,
                "epoch": int(epoch),
                "step": int(step),
                "dev_cer": best_cer,
                "dev_split": "AISHELL S0915+S0916 view0",
                "training_corpus": "AISHELL-1 synthetic views",
                "real_helium_utts_used": 0,
                "tune_scope": "audio_only",
                "saved_at": now_iso(),
            }
            a2.save_best(model, processor, best_dir, meta)
            log(f"  saved new best adapter -> {best_dir.relative_to(REPO)}")
        return score

    model.eval()
    evaluate(0, 0, "zero_shot")
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(n_pairs)
        optimizer.zero_grad(set_to_none=True)
        accum_count = 0
        group_scale = None
        group_target = None
        for mi, start in enumerate(range(0, n_pairs, args.batch_size)):
            if accum_count == 0:
                group_start = (mi // args.grad_accum) * args.grad_accum
                group_target = min(args.grad_accum, micro_per_epoch - group_start)
                group_scale = 1.0 / group_target
                step_t0 = time.perf_counter()
            idxs = order[start : start + args.batch_size]
            batch = [train_rows[int(i)] for i in idxs]
            synth_paths = []
            for row in batch:
                view = row.views[int(rng.integers(len(row.views)))]
                synth_paths.append(str(view["wav"]))
            air_paths = [row.air_wav for row in batch]
            uids = [row.uid for row in batch]

            enc_syn = a2.encode_side(processor, batch, synth_paths, False).to(device)
            enc_air = a2.encode_side(processor, batch, air_paths, False).to(device)
            checked = a2.assert_label_alignment(enc_syn.labels, enc_air.labels, uids)
            alignment["checked_batches"] += 1
            alignment["checked_tokens"] += checked

            was_training = model.training
            model.eval()
            try:
                with torch.no_grad(), model.disable_adapter():
                    teacher_logits = a2.model_out(model, enc_air, labels=False).logits
            finally:
                model.train(was_training)

            need_ce = args.lambda_ce > 0.0
            out_syn = a2.model_out(model, enc_syn, labels=need_ce)
            ce = out_syn.loss if need_ce else out_syn.logits.new_zeros(())

            lh, la = a2.aligned_token_logits(
                out_syn.logits,
                enc_syn.labels,
                teacher_logits,
                enc_air.labels,
                uids,
                detach_air=True,
                skip_eos=args.skip_eos_kl,
            )
            kl_syn = a2.symmetric_kl_from_aligned(lh, la, args.kl_temp)

            if args.lambda_air_kl > 0.0:
                out_air_stu = a2.model_out(model, enc_air, labels=False)
                lh_air, la_air = a2.aligned_token_logits(
                    out_air_stu.logits,
                    enc_air.labels,
                    teacher_logits,
                    enc_air.labels,
                    uids,
                    detach_air=True,
                    skip_eos=args.skip_eos_kl,
                )
                kl_air = a2.symmetric_kl_from_aligned(lh_air, la_air, 1.0)
            else:
                kl_air = out_syn.logits.new_zeros(())

            loss_raw = (
                args.lambda_kd * kl_syn
                + args.lambda_air_kl * kl_air
                + args.lambda_ce * ce
            )
            finite_checks += 1
            if not bool(torch.isfinite(loss_raw)):
                raise FloatingPointError(
                    f"non-finite loss at epoch={epoch} step={opt_step}: "
                    f"ce={float(ce)} kl_syn={float(kl_syn)} kl_air={float(kl_air)}"
                )
            loss = loss_raw * group_scale
            loss.backward()
            accum_count += 1
            if accum_count >= group_target:
                lr = lr_at(opt_step, total_steps, warmup_steps, args.lr)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                torch.nn.utils.clip_grad_norm_(params, args.grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                step_times.append(time.perf_counter() - step_t0)
                opt_step += 1
                accum_count = 0
                if opt_step == 1 or opt_step % args.log_every == 0 or opt_step == total_steps:
                    log(
                        f"  epoch {epoch} step {opt_step}/{total_steps} "
                        f"loss={float(loss_raw.detach()):.4f} ce={float(ce.detach()):.4f} "
                        f"kl_syn={float(kl_syn.detach()):.4f} "
                        f"kl_air={float(kl_air.detach()):.4f} lr={lr:.2e}"
                    )
                if (
                    args.eval_every_steps > 0
                    and opt_step % args.eval_every_steps == 0
                    and opt_step != total_steps
                ):
                    evaluate(epoch, opt_step, "periodic")
                    model.train()
        evaluate(epoch, opt_step, "epoch_end")

    if best_epoch < 0 or not (best_dir / "adapter_config.json").exists():
        raise RuntimeError(f"no best adapter was saved at {best_dir}")
    peak_alloc = (
        torch.cuda.max_memory_allocated() / 2**30 if device.startswith("cuda") else 0.0
    )
    peak_reserved = (
        torch.cuda.max_memory_reserved() / 2**30 if device.startswith("cuda") else 0.0
    )
    return {
        "best_dir": str(best_dir.relative_to(REPO)),
        "best_epoch": best_epoch,
        "best_step": best_step,
        "best_dev_cer": best_cer,
        "history": history,
        "optimizer_steps": opt_step,
        "step_seconds": step_times,
        "mean_step_seconds": float(np.mean(step_times)) if step_times else None,
        "peak_gpu_allocated_gib": peak_alloc,
        "peak_gpu_reserved_gib": peak_reserved,
        "alignment": alignment,
        "finite_loss_checks": finite_checks,
        "last_dev_score": last_dev_score,
        "preflight": preflight,
    }


def command_train(args: argparse.Namespace) -> None:
    import torch
    import exp_a2_qwen3_ccft as a2

    if min(args.lambda_kd, args.lambda_air_kl, args.lambda_ce) < 0:
        raise SystemExit("loss weights must be non-negative")
    if args.lambda_kd == 0 and args.lambda_air_kl == 0 and args.lambda_ce == 0:
        raise SystemExit("at least one loss weight must be positive")
    if args.smoke:
        args.epochs = 1
        args.max_train_utts = 16
        args.max_dev_utts = 8
        log("smoke mode: epochs=1, train_utts=16, dev_utts=8")

    args.synth_tag = safe_tag(args.synth_tag, "synth-tag")
    args.run_tag = safe_tag(args.run_tag, "run-tag")
    manifest = SYNTH_ROOT / args.synth_tag / "manifest.jsonl"
    rows = load_synth_manifest(manifest)
    train_rows_all = [row for row in rows if row.split == "train"]
    dev_rows_all = [row for row in rows if row.split == "dev"]
    if not train_rows_all or not dev_rows_all:
        raise SystemExit(f"manifest missing train/dev rows: {manifest}")
    train_speakers = {row.speaker_id for row in train_rows_all}
    dev_speakers = {row.speaker_id for row in dev_rows_all}
    if train_speakers & dev_speakers:
        raise SystemExit(f"train/dev speaker leak: {sorted(train_speakers & dev_speakers)}")
    if dev_speakers != set(DEV_SPEAKERS):
        raise SystemExit(f"dev speakers must be {DEV_SPEAKERS}, got {sorted(dev_speakers)}")

    train_rows = _round_robin_limit(
        train_rows_all, args.max_train_utts, args.seed
    )
    dev_rows = _round_robin_limit(dev_rows_all, args.max_dev_utts, args.seed)
    if args.smoke and len(train_rows) < 16:
        raise SystemExit(f"smoke needs 16 train utts, found {len(train_rows)}")
    if args.smoke and len(dev_rows) < 8:
        raise SystemExit(f"smoke needs 8 dev utts, found {len(dev_rows)}")
    for row in train_rows + dev_rows:
        if not any(int(view["view_idx"]) == 0 for view in row.views):
            raise SystemExit(f"missing view 0 for dev/train row {row.uid}")
        if not Path(row.air_wav).exists():
            raise SystemExit(f"missing clean air wav: {row.air_wav}")
    audit = {
        "manifest": str(manifest.relative_to(REPO)),
        "train_speakers": sorted(train_speakers),
        "dev_speakers": sorted(dev_speakers),
        "n_train_available": len(train_rows_all),
        "n_dev_available": len(dev_rows_all),
        "n_train_used": len(train_rows),
        "n_dev_used": len(dev_rows),
        "selection_split": "AISHELL speaker-held-out S0915/S0916",
        "real_helium_utts_used": 0,
        "real_helium_audio_used": False,
    }

    seed_everything(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT_ROOT.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.model_path).expanduser().resolve()
    if not model_path.exists():
        raise SystemExit(f"model path not found: {model_path}")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")

    processor = a2.load_processor(str(model_path), "right")
    model = a2.load_base_model(str(model_path), args.device)
    log(f"loaded {model_path}")
    log(f"AISHELL-only split: train={len(train_rows)} dev={len(dev_rows)}")

    baseline_uids: list[str] = []
    baseline_enc = None
    baseline_logits = None
    eq_preflight_uids = [row.uid for row in train_rows[:2]]
    if eq_preflight_uids:
        chosen = train_rows[: len(eq_preflight_uids)]
        baseline_uids = [row.uid for row in chosen]
        baseline_enc = a2.encode_side(
            processor, chosen, [row.air_wav for row in chosen], False
        ).to(args.device)
        with torch.no_grad():
            baseline_logits = a2.model_out(model, baseline_enc, labels=False).logits.detach().clone()

    args.tune_scope = "audio_only"
    model = a2.inject_adapter(model, args)
    freeze = a2.assert_trainable_isolation(model, args)
    log(
        f"trainable: total={freeze['total_trainable']} audio={freeze['audio_tower']} "
        f"projector={freeze['multi_modal_projector']} llm={freeze['language_model']} "
        f"lm_head={freeze['lm_head']}"
    )

    preflight: dict[str, Any] = {"freeze_isolation": {"passed": True, **freeze}}
    if baseline_enc is not None and baseline_logits is not None:
        model.eval()
        with torch.no_grad():
            eq = a2.check_frozen_base_equivalence(
                model, baseline_enc, baseline_logits, baseline_uids
            )
        preflight["disable_adapter_equivalence"] = eq
        assert eq["max_abs_diff"] < 1e-3
        log(f"disable_adapter equivalence max_diff={eq['max_abs_diff']:.3e}")
    del baseline_enc, baseline_logits
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    check_row = train_rows[0]
    enc_syn_pre = a2.encode_side(processor, [check_row], [_view_path(check_row, 0)], False)
    enc_air_pre = a2.encode_side(processor, [check_row], [check_row.air_wav], False)
    preflight_tokens = a2.assert_label_alignment(
        enc_syn_pre.labels, enc_air_pre.labels, [check_row.uid]
    )
    preflight["label_alignment"] = {
        "passed": True,
        "uid": check_row.uid,
        "checked_tokens": int(preflight_tokens),
    }
    del enc_syn_pre, enc_air_pre

    train_meta = train_and_select(
        model, processor, train_rows, dev_rows, args, args.device, preflight
    )

    if args.smoke:
        eq = preflight.get("disable_adapter_equivalence", {})
        assert eq.get("passed") and eq.get("max_abs_diff", 1.0) < 1e-3
        assert train_meta["alignment"]["checked_batches"] > 0
        assert train_meta["alignment"]["checked_tokens"] > 0
        assert train_meta["finite_loss_checks"] > 0
        assert train_meta["last_dev_score"]["n_nonempty"] > 0, "smoke dev transcription is empty"
        smoke_assertions = {
            "trainable_isolation": {"passed": True, **freeze},
            "label_alignment": train_meta["alignment"],
            "disable_adapter_equivalence": eq,
            "finite_loss": {
                "passed": True,
                "checks": train_meta["finite_loss_checks"],
            },
            "dev_transcription": {
                "passed": True,
                "n": train_meta["last_dev_score"]["n"],
                "n_nonempty": train_meta["last_dev_score"]["n_nonempty"],
            },
        }
    else:
        smoke_assertions = None

    metrics = {
        "experiment": "Phase1C/AISHELL physics-counterfactual pre-distillation",
        "schema_version": 1,
        "model": "Qwen/Qwen3-ASR-1.7B-hf",
        "model_path": str(model_path),
        "synth_tag": args.synth_tag,
        "run_tag": args.run_tag,
        "config": jsonable({k: v for k, v in vars(args).items() if not callable(v)}),
        "split_audit": audit,
        "real_helium_utts_used": 0,
        "real_helium_audio_used": False,
        "trainable_parameters": freeze,
        "preflight": preflight,
        "train": {
            "best_dir": train_meta["best_dir"],
            "best_epoch": train_meta["best_epoch"],
            "best_step": train_meta["best_step"],
            "best_dev_cer": train_meta["best_dev_cer"],
            "history": train_meta["history"],
            "optimizer_steps": train_meta["optimizer_steps"],
            "mean_step_seconds": train_meta["mean_step_seconds"],
            "peak_gpu_allocated_gib": train_meta["peak_gpu_allocated_gib"],
            "peak_gpu_reserved_gib": train_meta["peak_gpu_reserved_gib"],
            "alignment": train_meta["alignment"],
            "finite_loss_checks": train_meta["finite_loss_checks"],
        },
        "smoke_assertions": smoke_assertions,
        "generated_at": now_iso(),
    }
    metrics_path = OUT / f"train_{args.run_tag}.json"
    save_json(metrics, metrics_path)
    log(
        f"best epoch={train_meta['best_epoch']} step={train_meta['best_step']} "
        f"dev CER={train_meta['best_dev_cer']:.4f} -> {metrics_path.relative_to(REPO)}"
    )


def resolve_helium_path(variant: str, utt) -> str:
    if variant in {"normal", "air"}:
        if not utt.normal_wav:
            raise ValueError(f"{utt.uid} has no normal-side audio")
        return abs_path(utt.normal_wav)
    return abs_path(f"runs/enhanced/{variant}/wav/{utt.uid}.wav")


def transcribe_helium(
    model,
    processor,
    rows,
    *,
    variant: str,
    batch_size: int,
    max_new_tokens: int,
    device: str,
) -> list[dict[str, Any]]:
    tok = processor.tokenizer
    old_side = tok.padding_side
    was_training = model.training
    tok.padding_side = "left"
    model.eval()
    by_id: dict[str, dict[str, Any]] = {}
    try:
        order = sorted(range(len(rows)), key=lambda i: rows[i].duration)
        done = 0
        t_start = time.time()
        for start in range(0, len(order), batch_size):
            batch = [rows[i] for i in order[start : start + batch_size]]
            paths = [resolve_helium_path(variant, utt) for utt in batch]
            t0 = time.perf_counter()
            hyps = _generate_paths(
                model, processor, paths,
                max_new_tokens=max_new_tokens, device=device, fatal_single=False,
            )
            elapsed = time.perf_counter() - t0
            for utt, hyp in zip(batch, hyps):
                hyp = TAG_RE.sub("", hyp or "").replace("assistant\n", "").strip()
                by_id[utt.uid] = {
                    "id": utt.uid,
                    "ref": utt.text,
                    "hyp": hyp,
                    "hyp_norm": normalize_text(hyp),
                    "group": utt.group,
                    "speaker": utt.speaker_id,
                    "language": "auto",
                    "dur": utt.duration,
                    "latency": elapsed / len(batch),
                }
            done += len(batch)
            if done % max(batch_size * 10, 1) == 0 or done == len(rows):
                rate = done / max(time.time() - t_start, 1e-6)
                log(f"  {done}/{len(rows)} ({rate:.1f} utt/s)")
    finally:
        tok.padding_side = old_side
        model.train(was_training)
    return [by_id[utt.uid] for utt in rows]


def _assert_expected_helium_counts(utts, limit: int | None) -> None:
    if limit is not None:
        return
    paired = sum(1 for utt in utts if utt.paired)
    if len(utts) != EXPECTED_HELIUM_UTTS:
        raise SystemExit(
            f"expected {EXPECTED_HELIUM_UTTS} HeliumSpeech utterances, got {len(utts)}"
        )
    if paired != EXPECTED_NORMAL_UTTS:
        raise SystemExit(
            f"expected {EXPECTED_NORMAL_UTTS} paired normal utterances, got {paired}"
        )


def command_eval_helium(args: argparse.Namespace) -> None:
    import torch
    import exp_a1_zeroshot_newbase as a1
    import exp_a2_qwen3_ccft as a2

    run_tag = safe_tag(args.run_tag, "run-tag")
    variants = [item.strip() for item in args.variants.split(",") if item.strip()]
    if not variants:
        raise SystemExit("--variants is empty")
    for variant in variants:
        if variant not in {"normal", "air"}:
            safe_tag(variant, "variant")
    if args.include_normal and "normal" not in variants:
        variants.append("normal")
    if len(set(variants)) != len(variants):
        raise SystemExit("duplicate variants requested")

    adapter_dir = Path(args.adapter_dir).expanduser().resolve()
    if not adapter_dir.is_dir():
        raise SystemExit(f"adapter dir not found: {adapter_dir}")
    train_meta_path = adapter_dir / "training_meta.json"
    if train_meta_path.exists():
        meta = load_json(train_meta_path)
        if int(meta.get("real_helium_utts_used", 0)) != 0:
            raise SystemExit(f"adapter used real HeliumSpeech data: {train_meta_path}")
        log("verified adapter metadata: real_helium_utts_used=0")
    model_path = Path(args.model_path).expanduser().resolve()
    if not model_path.exists():
        raise SystemExit(f"model path not found: {model_path}")

    all_utts = load_utterances()
    _assert_expected_helium_counts(all_utts, args.limit)
    OUT.mkdir(parents=True, exist_ok=True)

    plans: list[dict[str, Any]] = []
    for variant in variants:
        if variant in {"normal", "air"}:
            selected = [utt for utt in all_utts if utt.paired]
        else:
            selected = list(all_utts)
        if args.limit is not None:
            selected = selected[: args.limit]
        if not selected:
            raise SystemExit(f"no utterances selected for variant {variant}")
        missing = [
            utt.uid for utt in selected
            if not Path(resolve_helium_path(variant, utt)).exists()
        ]
        if missing:
            raise SystemExit(
                f"variant {variant} missing {len(missing)} wavs; first: {missing[:3]}"
            )
        hyp_path = OUT / f"hyp_{run_tag}_{variant}.jsonl"
        existing = a1.read_jsonl_resilient(hyp_path)
        done = {row["id"] for row in existing if row.get("id")}
        todo = [utt for utt in selected if utt.uid not in done]
        plans.append({
            "variant": variant,
            "selected": selected,
            "hyp_path": hyp_path,
            "todo": todo,
        })

    need_model = any(plan["todo"] for plan in plans)
    model = processor = None
    if need_model:
        log(f"loading adapter {adapter_dir}")
        model, processor = a2.load_adapter_for_eval(str(model_path), adapter_dir, args.device)

    try:
        for plan in plans:
            variant = plan["variant"]
            selected = plan["selected"]
            hyp_path: Path = plan["hyp_path"]
            todo = plan["todo"]
            if todo:
                log(f"[{variant}] transcribing {len(todo)} remaining HeliumSpeech utterances")
                new_rows = transcribe_helium(
                    model,
                    processor,
                    todo,
                    variant=variant,
                    batch_size=args.batch_size,
                    max_new_tokens=args.max_new_tokens,
                    device=args.device,
                )
                with open(hyp_path, "a", encoding="utf-8") as fo:
                    for row in new_rows:
                        fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fo.flush()
            else:
                log(f"[{variant}] all transcriptions already present")

            existing = a1.read_jsonl_resilient(hyp_path)
            by_id = {row["id"]: row for row in existing}
            missing_rows = [utt.uid for utt in selected if utt.uid not in by_id]
            if missing_rows:
                raise SystemExit(
                    f"[{variant}] missing {len(missing_rows)} hypotheses; "
                    f"first: {missing_rows[:3]}"
                )
            selected_rows = [by_id[utt.uid] for utt in selected]
            save_jsonl(selected_rows, hyp_path)
            stats = a1.score_rows(selected_rows, selected, variant)
            metrics = {
                "experiment": "Phase1C/eval-helium",
                "model": "qwen3_asr_1.7b_c1_aishell_predistill",
                "repo": "Qwen/Qwen3-ASR-1.7B-hf",
                "tag": run_tag,
                "env": variant,
                "language": "auto",
                "prompt": None,
                "groups": GROUPS,
                "model_path": str(model_path),
                "hyp_path": str(hyp_path.relative_to(REPO)),
                "n_utt": stats["n_utt"],
                "audio_hours": stats["audio_hours"],
                "rtf": stats["rtf"],
                "overall": stats["overall"],
                "macro_4group": stats["macro_4group"],
                "by_group": stats["by_group"],
                "by_speaker": stats["by_speaker"],
                "paired_2269_micro": stats["paired_2269_micro"],
                "paired_2269_macro_4group": stats["paired_2269_macro_4group"],
                "by_content": stats["by_content"],
                "by_batch": stats["by_batch"],
                "generated_at": now_iso(),
            }
            metrics_path = OUT / f"metrics_{run_tag}_{variant}.json"
            save_json(metrics, metrics_path)
            log(
                f"[{variant}] CER={metrics['overall']['cer']:.4f} "
                f"S/D/I={metrics['overall']['sub']}/{metrics['overall']['del']}/"
                f"{metrics['overall']['ins']} macro4={metrics['macro_4group']} "
                f"RTF={metrics['rtf']} n={metrics['n_utt']} -> "
                f"{metrics_path.relative_to(REPO)}"
            )
            for group in GROUPS:
                if group in metrics["by_group"]:
                    value = metrics["by_group"][group]
                    log(f"    {group}: CER={value['cer']:.4f} n={value['n_utt']}")
    finally:
        if model is not None:
            del model
            del processor
            if args.device.startswith("cuda"):
                torch.cuda.empty_cache()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("gen-synth", help="synthesise AISHELL-1 helium/channel views")
    gen.add_argument("--tag", default=None)
    gen.add_argument("--n", type=int, default=EXPECTED_AISHELL_UTTS)
    gen.add_argument("--views-per-utt", type=int, default=2)
    gen.add_argument("--workers", type=int, default=10)
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--overwrite", action="store_true")
    gen.add_argument("--selftest", action="store_true")
    gen.add_argument("--gl-iters", type=int, default=16)
    gen.set_defaults(func=command_gen_synth)

    train = sub.add_parser("train", help="AISHELL-only audio-only LoRA distillation")
    train.add_argument("--synth-tag", required=True)
    train.add_argument("--run-tag", required=True)
    train.add_argument("--epochs", type=int, default=2)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--grad-accum", type=int, default=4)
    train.add_argument("--lr", type=float, default=5e-5)
    train.add_argument("--weight-decay", type=float, default=0.01)
    train.add_argument("--lora-r", type=int, default=16)
    train.add_argument("--lora-alpha", type=int, default=32)
    train.add_argument("--lora-dropout", type=float, default=0.05)
    train.add_argument("--kl-temp", type=float, default=1.5)
    train.add_argument("--lambda-kd", type=float, default=1.0)
    train.add_argument("--lambda-air-kl", type=float, default=0.2)
    train.add_argument("--lambda-ce", type=float, default=0.0)
    train.add_argument("--skip-eos-kl", action="store_true")
    train.add_argument("--max-train-utts", type=int, default=0)
    train.add_argument("--max-dev-utts", type=int, default=200)
    train.add_argument("--eval-every-steps", type=int, default=0)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    train.add_argument("--smoke", action="store_true")
    train.add_argument("--device", default="cuda:0")
    train.add_argument("--eval-batch-size", type=int, default=8)
    train.add_argument("--max-new-tokens", type=int, default=256)
    train.add_argument("--grad-norm", type=float, default=1.0)
    train.add_argument("--warmup-ratio", type=float, default=0.03)
    train.add_argument("--log-every", type=int, default=20)
    train.set_defaults(func=command_train)

    ev = sub.add_parser("eval-helium", help="evaluate an adapter on HeliumSpeech")
    ev.add_argument("--adapter-dir", required=True)
    ev.add_argument("--run-tag", required=True)
    ev.add_argument("--variants", default="e1gl_a2.00,e1b_a2.00")
    ev.add_argument("--include-normal", action="store_true")
    ev.add_argument("--batch-size", type=int, default=32)
    ev.add_argument("--limit", type=int, default=None)
    ev.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    ev.add_argument("--device", default="cuda:0")
    ev.add_argument("--max-new-tokens", type=int, default=256)
    ev.set_defaults(func=command_eval_helium)
    return ap


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
