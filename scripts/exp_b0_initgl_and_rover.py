#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B0: original-phase warm-start Griffin-Lim tests and zero-label ROVER fusion.

Subcommands
-----------
gen-fe
    Generate ``runs/enhanced/<spec>/wav/<uid>.wav`` for
    ``e1gl_a<alpha>`` and ``e1initgl<n_iter>_a<alpha>`` specs.
infer-qwen
    Run Qwen3-ASR-1.7B on one or more enhanced variants, retaining generated
    token log-probabilities for later reference-free MBR.
infer-firered
    Run FireRedASR2-AED on one or more enhanced variants.
fuse
    Build strictly zero-label MBR / character ROVER fusions from all complete
    hypothesis files, then score them once at the end.

The ground truth ``ref`` is not used by any zero-label selector, pool, MBR
vote, ROVER alignment, or speaker-adaptive weighting.  It is read only by
``score_rows`` / the explicitly diagnostic speaker-oracle and consensus audit.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import math
import multiprocessing as mp
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DIR_RESULTS,
    GROUPS,
    REPO,
    abs_path,
    breakdown,
    cer_stats,
    edit_distance,
    load_utterances,
    log,
    normalize_text,
    save_json,
    save_jsonl,
)
from p3_common import ENH_DIR, FS, HOP, load_wav, save_enh  # noqa: E402


NFFT = 512
EXPECTED_N = 2584
OUT_B_MBR = DIR_RESULTS / "exp" / "b_mbr"

DEFAULT_QWEN_PATH = os.environ.get("QWEN3_ASR_MODEL", "Qwen/Qwen3-ASR-1.7B")
DEFAULT_FIRERED_PATH = "/tmp/firered_models/FireRedASR2-AED"
DEFAULT_FIRERED_ROOT = "/tmp/FireRedASR2S.4y9Yic"
DEFAULT_FIRERED_DEPS = "/tmp/firered_deps"

TAG_RE = re.compile(r"<\|[^>\n]*\|>|<asr_text>")
LANGUAGE_PREFIX_RE = re.compile(r"^\s*(?:language\s+)?(?:chinese|english)\s*$", re.I)
SAFE_VARIANT_RE = re.compile(r"^[A-Za-z0-9._-]+$")

E1GL_SPEC_RE = re.compile(r"^e1gl_a([0-9]+(?:\.[0-9]+)?)$")
E1INITGL_SPEC_RE = re.compile(r"^e1initgl([0-9]+)_a([0-9]+(?:\.[0-9]+)?)$")

CORE_Q_VARIANTS = (
    {f"e1gl_a{x:.2f}" for x in (1.75, 1.80, 1.85, 1.90, 2.00, 2.10, 2.20, 2.30)}
    | {"e1initgl8_a1.85", "e1initgl8_a2.00", "e1initgl8_a2.20"}
    | {f"e1b_a{x:.2f}" for x in (1.80, 1.90, 2.00, 2.10, 2.20, 2.30)}
)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_jsonl_resilient(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                log(f"  !! ignoring malformed line {line_no} in {path.name}")
    return rows


def parse_variants(raw: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in raw.split(","):
        variant = item.strip()
        if not variant or variant in seen:
            continue
        if not SAFE_VARIANT_RE.match(variant):
            raise ValueError(f"unsafe variant name {variant!r}")
        out.append(variant)
        seen.add(variant)
    if not out:
        raise ValueError("at least one variant is required")
    return out


# --------------------------------------------------------------------------- #
# gen-fe: original-phase warm-start fast Griffin-Lim
# --------------------------------------------------------------------------- #
def parse_gen_spec(spec: str) -> tuple[str, float, int]:
    m = E1GL_SPEC_RE.match(spec)
    if m:
        alpha = float(m.group(1))
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError(f"invalid alpha in {spec!r}")
        return "e1gl", alpha, 32
    m = E1INITGL_SPEC_RE.match(spec)
    if m:
        n_iter = int(m.group(1))
        alpha = float(m.group(2))
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError(f"invalid alpha in {spec!r}")
        return "e1initgl", alpha, n_iter
    raise ValueError(
        f"unsupported spec {spec!r}; expected e1gl_a<alpha> or "
        "e1initgl<n_iter>_a<alpha>"
    )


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
    y = librosa.istft(new * np.exp(1j * phase), n_fft=NFFT, hop_length=HOP,
                      length=len(x))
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


def warp_stft_init_gl(x: np.ndarray, alpha: float, n_iter: int,
                      momentum: float = 0.99) -> np.ndarray:
    """Warp magnitude but warm-start fast Griffin-Lim with the original phase.

    This mirrors librosa's fast Griffin-Lim update while allowing an explicit
    complex initial spectrogram.  The skeleton starts as
    ``warped_mag * exp(1j * angle(unwarped_D))``.  For ``n_iter == 0`` this is
    exactly p3_e1.warp_stft (apart from float32 storage).
    """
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
        rebuilt = librosa.stft(
            inverse, n_fft=NFFT, hop_length=HOP, out=rebuilt
        )
        angles[:] = rebuilt
        if tprev is not None:
            angles -= (momentum / (1.0 + momentum)) * tprev
        angles /= np.abs(angles) + eps
        angles *= mag
        rebuilt, tprev = tprev, rebuilt

    y = librosa.istft(angles, n_fft=NFFT, hop_length=HOP, length=len(x),
                      out=inverse)
    return y.astype(np.float32)


def render_gen_spec(spec: str, x: np.ndarray) -> np.ndarray:
    kind, alpha, n_iter = parse_gen_spec(spec)
    if kind == "e1gl":
        return warp_stft_griffinlim(x, alpha)
    return warp_stft_init_gl(x, alpha, n_iter)


def gen_fe_selftest() -> None:
    """Check the initialization identity and non-degeneracy of the two paths."""
    rng = np.random.default_rng(0)
    t = np.arange(int(1.2 * FS), dtype=np.float32) / FS
    x = (
        0.30 * np.sin(2 * np.pi * 220.0 * t)
        + 0.16 * np.sin(2 * np.pi * 440.0 * t)
        + 0.09 * np.sin(2 * np.pi * 880.0 * t)
        + 0.015 * rng.standard_normal(t.shape)
    ).astype(np.float32)

    orig = warp_stft_orig_phase(x, 2.0)
    init0 = warp_stft_init_gl(x, 2.0, 0)
    diff0 = float(np.max(np.abs(init0 - orig)))
    assert diff0 < 1e-5, f"e1initgl0 is not the original-phase ISTFT: {diff0}"

    for spec in ("e1initgl4_a2.00", "e1gl_a2.00"):
        y = render_gen_spec(spec, x)
        assert y.shape == x.shape, f"{spec}: length {y.shape} != {x.shape}"
        assert np.all(np.isfinite(y)), f"{spec}: non-finite samples"
        rms = float(np.sqrt(np.mean(np.asarray(y, dtype=np.float64) ** 2)))
        assert rms > 1e-4, f"{spec}: silent output (rms={rms})"
        delta = float(np.max(np.abs(y - orig)))
        assert delta > 1e-4, f"{spec}: unexpectedly identical to e1b ({delta})"

    log(f"gen-fe selftest passed (init0 max|diff|={diff0:.3e})")


def _gen_job(job: tuple[str, str, str]) -> dict[str, Any]:
    spec, uid, helium_wav = job
    try:
        x = load_wav(abs_path(helium_wav))
        t0 = time.perf_counter()
        y = render_gen_spec(spec, x)
        save_enh(spec, uid, y)
        return {
            "id": uid,
            "audio_sec": len(x) / FS,
            "wall_sec": time.perf_counter() - t0,
        }
    except Exception as exc:  # noqa: BLE001 - report all worker failures
        return {"id": uid, "error": f"{type(exc).__name__}: {exc}"}


def gen_fe_cmd(args: argparse.Namespace) -> None:
    if args.selftest:
        gen_fe_selftest()
        return
    if not args.spec:
        raise SystemExit("gen-fe requires --spec unless --selftest is used")
    parse_gen_spec(args.spec)
    utts = load_utterances()
    if args.limit:
        utts = utts[: args.limit]
    if not utts:
        raise SystemExit("no utterances selected")

    todo: list[Any] = []
    skipped_sec = 0.0
    for u in utts:
        out = ENH_DIR / args.spec / "wav" / f"{u.uid}.wav"
        if out.exists() and not args.overwrite:
            skipped_sec += u.duration
        else:
            todo.append((args.spec, u.uid, u.helium_wav))

    total_audio_sec = sum(u.duration for u in utts)
    log(
        f"gen-fe {args.spec}: selected={len(utts)} todo={len(todo)} "
        f"skipped={len(utts)-len(todo)} selected_audio={total_audio_sec:.2f}s"
    )

    t0 = time.time()
    audio_sec = 0.0
    n_done = 0
    errors: list[dict[str, Any]] = []
    if todo:
        with mp.Pool(args.workers) as pool:
            for result in pool.imap_unordered(_gen_job, todo, chunksize=4):
                if "error" in result:
                    errors.append(result)
                    continue
                audio_sec += float(result["audio_sec"])
                n_done += 1
                if n_done % 100 == 0:
                    log(f"  {n_done}/{len(todo)} generated ({time.time()-t0:.0f}s)")
    wall_sec = time.time() - t0
    if errors:
        for err in errors[:5]:
            log(f"  !! gen-fe failed {err['id']}: {err['error']}")
        raise SystemExit(f"gen-fe failed for {len(errors)} utterance(s)")

    rtf = wall_sec / audio_sec if audio_sec > 0 else 0.0
    log(
        f"gen-fe {args.spec}: generated={n_done} skipped={len(utts)-len(todo)} "
        f"total_audio_sec={total_audio_sec:.3f} "
        f"generated_audio_sec={audio_sec:.3f} wall_sec={wall_sec:.3f} "
        f"RTF={rtf:.4f} skipped_audio_sec={skipped_sec:.3f}"
    )


# --------------------------------------------------------------------------- #
# inference helpers
# --------------------------------------------------------------------------- #
def clean_hyp(text: str) -> str:
    text = TAG_RE.sub("", text or "")
    text = text.replace("assistant\n", "")
    return text.strip()


def load_qwen(model_path: str):
    import torch
    from transformers import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor

    path = str(Path(model_path).expanduser().resolve())
    if not Path(path).exists():
        raise FileNotFoundError(path)
    processor = Qwen3ASRProcessor.from_pretrained(path, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model = Qwen3ASRForConditionalGeneration.from_pretrained(
        path,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        local_files_only=True,
    )
    model.eval()
    return model, processor


def _prepare_qwen_inputs(processor, paths: list[str]):
    import torch

    inputs = processor.apply_transcription_request(
        audio=paths,
        language=None,
        processor_kwargs={"padding": True},
    )
    return {
        k: (v.to("cuda:0", dtype=torch.bfloat16) if torch.is_floating_point(v)
            else v.to("cuda:0"))
        if torch.is_tensor(v) else v
        for k, v in inputs.items()
    }


def _run_qwen_generate(model, inputs: dict[str, Any], output_scores: bool):
    import torch

    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            num_beams=1,
            return_dict_in_generate=True,
            output_scores=output_scores,
        )
    return generated.sequences, getattr(generated, "scores", None)


def _decode_qwen(processor, sequences, prompt_len: int) -> tuple[list[str], list[str]]:
    generated = sequences[:, prompt_len:]
    raw = processor.batch_decode(generated, skip_special_tokens=True)
    parsed = processor.parse_output(raw)
    if isinstance(parsed, dict):
        parsed = [parsed]
    hyps = [clean_hyp(p.get("transcription", "")) for p in parsed]
    return raw, hyps


def score_generated_tokens(
    sequences,
    scores,
    prompt_len: int,
    pad_token_id: int | None,
    eos_token_ids: set[int],
) -> list[dict[str, Any]]:
    """Per-sample token log-probs, including EOS and excluding later padding."""
    import torch

    generated = sequences[:, prompt_len:].detach().cpu()
    batch_size, gen_len = generated.shape
    valid = [[False] * gen_len for _ in range(batch_size)]

    for b in range(batch_size):
        eos_pos = None
        for t in range(gen_len):
            if int(generated[b, t]) in eos_token_ids:
                eos_pos = t
                break
        limit = (eos_pos + 1) if eos_pos is not None else gen_len
        for t in range(min(limit, gen_len)):
            token = int(generated[b, t])
            # Include EOS even in the unlikely case that pad_token_id == eos.
            if token == pad_token_id and not (eos_pos is not None and t == eos_pos):
                continue
            valid[b][t] = True

    token_logprobs: list[list[float]] = [[] for _ in range(batch_size)]
    if scores is not None:
        for t in range(min(len(scores), gen_len)):
            logp = torch.log_softmax(scores[t].float(), dim=-1)
            tokens = generated[:, t].to(logp.device)
            step_lp = logp.gather(1, tokens[:, None]).squeeze(1).detach().cpu()
            for b in range(batch_size):
                if valid[b][t]:
                    token_logprobs[b].append(float(step_lp[b]))

    out: list[dict[str, Any]] = []
    for values in token_logprobs:
        if not values:
            out.append({"avg_logprob": None, "min_logprob": None, "n_tokens": 0})
            continue
        avg = float(np.mean(values))
        lo = float(np.min(values))
        if not math.isfinite(avg):
            avg = None
        if not math.isfinite(lo):
            lo = None
        out.append({"avg_logprob": avg, "min_logprob": lo, "n_tokens": len(values)})
    return out


def infer_qwen_batch(model, processor, paths: list[str], smoke: bool = False):
    t0 = time.perf_counter()
    inputs = _prepare_qwen_inputs(processor, paths)
    prompt_len = int(inputs["input_ids"].shape[1])
    sequences, scores = _run_qwen_generate(model, inputs, output_scores=True)
    raw_decoded, hyps = _decode_qwen(processor, sequences, prompt_len)

    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = processor.tokenizer.eos_token_id
    eos_ids = {int(x) for x in (eos if isinstance(eos, (list, tuple, set)) else [eos])}
    pad_id = model.generation_config.pad_token_id
    if pad_id is None:
        pad_id = processor.tokenizer.pad_token_id
    pad_id = int(pad_id) if pad_id is not None else None
    token_stats = score_generated_tokens(
        sequences, scores, prompt_len, pad_id, eos_ids
    )

    if smoke:
        plain_sequences, _ = _run_qwen_generate(model, inputs, output_scores=False)
        plain_decoded, _ = _decode_qwen(processor, plain_sequences, prompt_len)
        assert raw_decoded == plain_decoded, "output_scores changed decoded strings"

        empties = sum(1 for h in hyps if not normalize_text(h))
        assert empties / len(hyps) <= 0.25, (
            f"smoke empty rate {empties}/{len(hyps)} > 25%"
        )
        for path, hyp, stats in zip(paths, hyps, token_stats):
            assert not TAG_RE.search(hyp), f"special tag leak in {path}: {hyp!r}"
            assert not LANGUAGE_PREFIX_RE.match(hyp), (
                f"language prefix leak in {path}: {hyp!r}"
            )
            avg = stats["avg_logprob"]
            assert avg is not None and math.isfinite(avg) and avg <= 0.0, (
                f"invalid avg_logprob for {path}: {avg!r}"
            )
            assert stats["min_logprob"] is not None, f"no token scores for {path}"
        log(
            f"  Qwen smoke assertions passed: n={len(hyps)} "
            f"empty={empties} avg_lp={np.mean([s['avg_logprob'] for s in token_stats]):.4f}"
        )

    elapsed = time.perf_counter() - t0
    parsed = [
        {
            "transcription": hyp,
            "avg_logprob": stats["avg_logprob"],
            "min_logprob": stats["min_logprob"],
            "n_tokens": stats["n_tokens"],
        }
        for hyp, stats in zip(hyps, token_stats)
    ]
    return parsed, elapsed


def load_firered(model_path: str, firered_root: str, firered_deps: str,
                 beam_size: int):
    deps = Path(firered_deps).expanduser().resolve()
    if deps.exists():
        sys.path.insert(0, str(deps))

    root = Path(firered_root).expanduser().resolve()
    candidates = [root, root / "fireredasr2s"]
    for candidate in candidates:
        if (candidate / "fireredasr2" / "asr.py").exists():
            sys.path.insert(0, str(candidate))
            break
    else:
        raise FileNotFoundError(f"FireRedASR2 source tree not found under {root}")

    from fireredasr2 import FireRedAsr2, FireRedAsr2Config

    config = FireRedAsr2Config(
        use_gpu=True,
        use_half=True,
        beam_size=beam_size,
        decode_max_len=256,
        return_timestamp=False,
    )
    model = FireRedAsr2.from_pretrained("aed", str(Path(model_path).expanduser()), config)
    return model


def infer_firered_batch(model, batch_uids: list[str], paths: list[str]):
    t0 = time.perf_counter()
    results = model.transcribe(list(batch_uids), list(paths))
    elapsed = time.perf_counter() - t0
    hyps = []
    for i in range(len(paths)):
        if i < len(results):
            hyps.append(clean_hyp(results[i].get("text", "")))
        else:
            hyps.append("")
    return hyps, elapsed


def infer_qwen_cmd(args: argparse.Namespace) -> None:
    import torch

    variants = parse_variants(args.variants)
    utts = load_utterances()
    if args.limit:
        utts = utts[: args.limit]
    if not utts:
        raise SystemExit("no utterances selected")

    out_dir = OUT_B_MBR
    out_dir.mkdir(parents=True, exist_ok=True)

    plans = []
    need_model = False
    for variant in variants:
        audio_paths = [REPO / "runs" / "enhanced" / variant / "wav" / f"{u.uid}.wav"
                       for u in utts]
        missing = [str(p) for p in audio_paths if not p.exists()]
        if missing:
            raise SystemExit(
                f"missing audio for {len(missing)} utterances in {variant}, "
                f"first: {missing[:3]}"
            )
        hyp_path = out_dir / f"hyp_qwen3_{variant}.jsonl"
        if args.overwrite and hyp_path.exists():
            hyp_path.unlink()
        existing = read_jsonl_resilient(hyp_path)
        done = {r.get("id") for r in existing if r.get("id")}
        todo = [u for u in utts if u.uid not in done]
        need_model = need_model or bool(todo)
        plans.append((variant, audio_paths, hyp_path, todo))

    model = processor = None
    if need_model or args.smoke_assert:
        log(f"loading Qwen3-ASR from {args.model_path}")
        model, processor = load_qwen(args.model_path)
        log("Qwen3-ASR loaded")

    smoke_checked = False
    for variant, audio_paths, hyp_path, todo in plans:
        log(f"=== infer-qwen {variant}: {len(todo)} pending / {len(utts)} ===")
        if todo:
            order = sorted(range(len(todo)), key=lambda i: todo[i].duration)
            t0 = time.time()
            written = 0
            with open(hyp_path, "a", encoding="utf-8") as fo:
                for start in range(0, len(order), args.batch_size):
                    batch = [todo[i] for i in order[start:start + args.batch_size]]
                    path_map = {u.uid: str(p) for u, p in
                                zip(utts, audio_paths)}
                    batch_paths = [path_map[u.uid] for u in batch]
                    smoke = bool(args.smoke_assert and not smoke_checked)
                    parsed, elapsed = infer_qwen_batch(
                        model, processor, batch_paths, smoke=smoke
                    )
                    if smoke:
                        smoke_checked = True
                    latency = elapsed / max(len(batch), 1)
                    for u, item in zip(batch, parsed):
                        row = {
                            "id": u.uid,
                            "speaker_id": u.speaker_id,
                            "group": u.group,
                            "ref": u.text,
                            "hyp": item["transcription"],
                            "avg_logprob": item["avg_logprob"],
                            "min_logprob": item["min_logprob"],
                            "n_tokens": item["n_tokens"],
                            "latency": latency,
                        }
                        fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                        written += 1
                    fo.flush()
                    if written % max(args.batch_size * 10, 1) == 0 or written == len(todo):
                        rate = written / max(time.time() - t0, 1e-6)
                        log(f"  {written}/{len(todo)} ({rate:.1f} utt/s)")

        rows = read_jsonl_resilient(hyp_path)
        by_id = {r["id"]: r for r in rows if r.get("id")}
        selected_rows = [by_id[u.uid] for u in utts if u.uid in by_id]
        missing_rows = [u.uid for u in utts if u.uid not in by_id]
        if missing_rows:
            raise SystemExit(
                f"missing {len(missing_rows)} Qwen hypotheses for {variant}, "
                f"first: {missing_rows[:3]}"
            )
        save_jsonl(selected_rows, hyp_path)

        metrics = score_rows(selected_rows, utts, variant)
        save_json(metrics, out_dir / f"metrics_qwen3_{variant}.json")
        log(
            f"[qwen3/{variant}] CER={metrics['overall']['cer']:.4f} "
            f"macro4={metrics['macro_4group']} n={metrics['n_utt']} "
            f"RTF={metrics['rtf']}"
        )

    if args.smoke_assert and not smoke_checked:
        variant, audio_paths = plans[0][0], plans[0][1]
        path_map = {u.uid: str(p) for u, p in zip(utts, audio_paths)}
        first = utts[: args.batch_size]
        log("running smoke assertion on the first batch (all rows already present)")
        infer_qwen_batch(
            model, processor, [path_map[u.uid] for u in first], smoke=True
        )
        log(f"  smoke assertion completed for {variant}")

    if model is not None:
        del model, processor
        torch.cuda.empty_cache()


def infer_firered_cmd(args: argparse.Namespace) -> None:
    import torch

    variants = parse_variants(args.variants)
    utts = load_utterances()
    if args.limit:
        utts = utts[: args.limit]
    if not utts:
        raise SystemExit("no utterances selected")

    out_dir = OUT_B_MBR
    out_dir.mkdir(parents=True, exist_ok=True)

    plans = []
    need_model = False
    for variant in variants:
        audio_paths = [REPO / "runs" / "enhanced" / variant / "wav" / f"{u.uid}.wav"
                       for u in utts]
        missing = [str(p) for p in audio_paths if not p.exists()]
        if missing:
            raise SystemExit(
                f"missing audio for {len(missing)} utterances in {variant}, "
                f"first: {missing[:3]}"
            )
        hyp_path = out_dir / f"hyp_firered_{variant}.jsonl"
        if args.overwrite and hyp_path.exists():
            hyp_path.unlink()
        existing = read_jsonl_resilient(hyp_path)
        done = {r.get("id") for r in existing if r.get("id")}
        todo = [u for u in utts if u.uid not in done]
        need_model = need_model or bool(todo)
        plans.append((variant, audio_paths, hyp_path, todo))

    model = None
    if need_model:
        log(f"loading FireRedASR2-AED from {args.model_path}")
        model = load_firered(
            args.model_path,
            args.firered_root,
            args.firered_deps,
            args.beam_size,
        )
        log("FireRedASR2-AED loaded")

    for variant, audio_paths, hyp_path, todo in plans:
        log(f"=== infer-firered {variant}: {len(todo)} pending / {len(utts)} ===")
        if todo:
            order = sorted(range(len(todo)), key=lambda i: todo[i].duration)
            path_map = {u.uid: str(p) for u, p in zip(utts, audio_paths)}
            t0 = time.time()
            written = 0
            with open(hyp_path, "a", encoding="utf-8") as fo:
                for start in range(0, len(order), args.batch_size):
                    batch = [todo[i] for i in order[start:start + args.batch_size]]
                    hyps, elapsed = infer_firered_batch(
                        model,
                        [u.uid for u in batch],
                        [path_map[u.uid] for u in batch],
                    )
                    latency = elapsed / max(len(batch), 1)
                    for u, hyp in zip(batch, hyps):
                        row = {
                            "id": u.uid,
                            "speaker_id": u.speaker_id,
                            "group": u.group,
                            "ref": u.text,
                            "hyp": hyp,
                            "latency": latency,
                        }
                        fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                        written += 1
                    fo.flush()
                    if written % max(args.batch_size * 10, 1) == 0 or written == len(todo):
                        rate = written / max(time.time() - t0, 1e-6)
                        log(f"  {written}/{len(todo)} ({rate:.1f} utt/s)")

        rows = read_jsonl_resilient(hyp_path)
        by_id = {r["id"]: r for r in rows if r.get("id")}
        selected_rows = [by_id[u.uid] for u in utts if u.uid in by_id]
        missing_rows = [u.uid for u in utts if u.uid not in by_id]
        if missing_rows:
            raise SystemExit(
                f"missing {len(missing_rows)} FireRed hypotheses for {variant}, "
                f"first: {missing_rows[:3]}"
            )
        save_jsonl(selected_rows, hyp_path)

        metrics = score_rows(selected_rows, utts, variant)
        save_json(metrics, out_dir / f"metrics_firered_{variant}.json")
        log(
            f"[firered/{variant}] CER={metrics['overall']['cer']:.4f} "
            f"macro4={metrics['macro_4group']} n={metrics['n_utt']} "
            f"RTF={metrics['rtf']}"
        )

    if model is not None:
        del model
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# scoring (exact exp_a1 schema)
# --------------------------------------------------------------------------- #
def score_rows(rows: list[dict[str, Any]], utts, env: str):
    by_id = {r["id"]: r for r in rows}
    selected = [u for u in utts if u.uid in by_id]
    refs = [u.text for u in selected]
    hyps = [by_id[u.uid]["hyp"] for u in selected]
    overall = cer_stats(refs, hyps)
    total_dur = sum(u.duration for u in selected)
    total_lat = sum(float(by_id[u.uid].get("latency", 0.0)) for u in selected)
    overall["rtf"] = total_lat / total_dur if total_dur else None
    overall["n_empty"] = sum(1 for h in hyps if not normalize_text(h))
    overall["empty_rate"] = overall["n_empty"] / len(hyps) if hyps else None

    by_group = breakdown(selected, refs, hyps, "group")
    by_speaker = breakdown(selected, refs, hyps, "speaker_id")
    by_content = breakdown(selected, refs, hyps, "content")
    by_batch = breakdown(selected, refs, hyps, "batch")
    group_cers = [by_group[g]["cer"] for g in GROUPS if g in by_group]
    macro_4group = sum(group_cers) / len(GROUPS) if len(group_cers) == len(GROUPS) else None

    paired = [u for u in selected if u.paired]
    paired_rows = [by_id[u.uid] for u in paired]
    paired_overall = cer_stats([u.text for u in paired], [r["hyp"] for r in paired_rows])
    paired_groups = breakdown(paired, [u.text for u in paired],
                              [r["hyp"] for r in paired_rows], "group")
    paired_group_cers = [paired_groups[g]["cer"] for g in GROUPS if g in paired_groups]
    paired_macro = (sum(paired_group_cers) / len(GROUPS)
                    if len(paired_group_cers) == len(GROUPS) else None)

    return {
        "env": env,
        "n_utt": len(selected),
        "audio_hours": round(total_dur / 3600.0, 4),
        "rtf": overall["rtf"],
        "overall": overall,
        "macro_4group": macro_4group,
        "by_group": by_group,
        "by_speaker": by_speaker,
        "by_content": by_content,
        "by_batch": by_batch,
        "paired_2269_micro": paired_overall,
        "paired_2269_macro_4group": paired_macro,
    }


# --------------------------------------------------------------------------- #
# fuse: data loading
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class HypItem:
    raw: str
    norm: str
    avg_logprob: float | None


@dataclass(frozen=True)
class HypView:
    name: str
    kind: str
    variant: str
    items: dict[str, HypItem]


def _load_complete_hyp_view(path: Path, expected_ids: set[str], name: str,
                            kind: str, variant: str) -> HypView | None:
    if not path.exists():
        return None
    rows = read_jsonl_resilient(path)
    ids = [r.get("id") for r in rows if r.get("id")]
    if len(rows) != EXPECTED_N or len(ids) != EXPECTED_N or set(ids) != expected_ids:
        log(f"  -- skip incomplete {path.name}: rows={len(rows)} unique_ids={len(set(ids))}")
        return None
    items: dict[str, HypItem] = {}
    for row in rows:
        uid = row.get("id")
        raw = row.get("hyp")
        if raw is None:
            raw = row.get("hyp_norm", "")
        raw = str(raw)
        avg = row.get("avg_logprob")
        if avg is not None:
            try:
                avg = float(avg)
            except (TypeError, ValueError):
                avg = None
            if avg is not None and not math.isfinite(avg):
                avg = None
        items[str(uid)] = HypItem(raw=raw, norm=normalize_text(raw),
                                  avg_logprob=avg)
    return HypView(name=name, kind=kind, variant=variant, items=items)


def _add_view(target: dict[str, HypView], view: HypView | None) -> None:
    if view is None:
        return
    old = target.get(view.name)
    if old is None:
        target[view.name] = view
        return
    items = {}
    for uid, item in view.items.items():
        old_item = old.items[uid]
        avg = item.avg_logprob if item.avg_logprob is not None else old_item.avg_logprob
        items[uid] = HypItem(raw=item.raw, norm=item.norm, avg_logprob=avg)
    target[view.name] = HypView(name=view.name, kind=view.kind,
                                variant=view.variant, items=items)
    log(f"  override {view.name} with {view.variant} (avg_logprob preserved)")


def discover_hyp_views(out_dir: Path) -> tuple[dict[str, HypView], dict[str, HypView]]:
    utts = load_utterances()
    expected_ids = {u.uid for u in utts}
    if len(utts) != EXPECTED_N or len(expected_ids) != EXPECTED_N:
        raise SystemExit(f"expected {EXPECTED_N} utterances, got {len(utts)}")

    qwen: dict[str, HypView] = {}
    fire: dict[str, HypView] = {}

    qwen_a1 = DIR_RESULTS / "exp" / "a1" / "hyp_qwen3_asr_1.7b_auto_e1gl.jsonl"
    fire_a1 = DIR_RESULTS / "exp" / "a1" / "hyp_fireredasr2_aed_e1gl.jsonl"
    _add_view(qwen, _load_complete_hyp_view(
        qwen_a1, expected_ids, "qwen3:e1gl_a2.00", "qwen3", "e1gl_a2.00"
    ))
    _add_view(fire, _load_complete_hyp_view(
        fire_a1, expected_ids, "firered:e1gl_a2.00", "firered", "e1gl_a2.00"
    ))

    for path in sorted((DIR_RESULTS / "exp" / "a1" / "sweep").glob("hyp_e1b_a*.jsonl")):
        variant = path.stem.removeprefix("hyp_")
        _add_view(qwen, _load_complete_hyp_view(
            path, expected_ids, f"qwen3:{variant}", "qwen3", variant
        ))

    for path in sorted(out_dir.glob("hyp_qwen3_*.jsonl")):
        variant = path.stem.removeprefix("hyp_qwen3_")
        _add_view(qwen, _load_complete_hyp_view(
            path, expected_ids, f"qwen3:{variant}", "qwen3", variant
        ))
    for path in sorted(out_dir.glob("hyp_firered_*.jsonl")):
        variant = path.stem.removeprefix("hyp_firered_")
        _add_view(fire, _load_complete_hyp_view(
            path, expected_ids, f"firered:{variant}", "firered", variant
        ))

    if not qwen:
        raise SystemExit("no complete Qwen3 hypothesis files found")
    if not fire:
        log("  !! no complete FireRed hypothesis files found; hetero pools use Qwen only")
    log(f"loaded {len(qwen)} Qwen3 views and {len(fire)} FireRed views")
    for name in sorted(qwen):
        log(f"  qwen  {name}")
    for name in sorted(fire):
        log(f"  fire  {name}")
    return qwen, fire


# --------------------------------------------------------------------------- #
# fuse: zero-label distance, MBR and ROVER
# --------------------------------------------------------------------------- #
def normalized_ed(a: str, b: str) -> float:
    a, b = a or "", b or ""
    if a == b:
        return 0.0
    s, d, i = edit_distance(a, b)
    return (s + d + i) / max(len(a), len(b), 1)


def mbr_consensus(candidates: Iterable[tuple[str, float]]) -> str:
    """Weighted utterance-level MBR over unique candidate strings."""
    unique: dict[str, float] = {}
    for text, weight in candidates:
        text = text or ""
        weight = float(weight)
        if weight <= 0:
            continue
        unique[text] = unique.get(text, 0.0) + weight
    if not unique:
        return ""
    texts = list(unique)
    if len(texts) == 1:
        return texts[0]
    weights = [unique[t] for t in texts]
    n = len(texts)
    score = [0.0] * n
    for i in range(n):
        for j in range(i + 1, n):
            dist = normalized_ed(texts[i], texts[j])
            score[i] += weights[j] * dist
            score[j] += weights[i] * dist
    best = min(range(n), key=lambda i: (score[i], -weights[i], i))
    return texts[best]


def _align_candidate(candidate: str, skeleton: str) -> tuple[list[str | None], list[list[str]]]:
    """Levenshtein backtrace: slots are aligned to skeleton chars; gaps are insertions."""
    n, m = len(candidate), len(skeleton)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ci = candidate[i - 1]
        for j in range(1, m + 1):
            if ci == skeleton[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j - 1], dp[i - 1][j], dp[i][j - 1])

    slots: list[str | None] = [None] * m
    gaps: list[list[str]] = [[] for _ in range(m + 1)]
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and candidate[i - 1] == skeleton[j - 1] \
                and dp[i][j] == dp[i - 1][j - 1]:
            slots[j - 1] = candidate[i - 1]
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            slots[j - 1] = candidate[i - 1]
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            gaps[j].append(candidate[i - 1])
            i -= 1
        elif j > 0 and dp[i][j] == dp[i][j - 1] + 1:
            slots[j - 1] = None
            j -= 1
        else:  # pragma: no cover - DP invariants guarantee a branch
            raise RuntimeError("Levenshtein backtrace got stuck")

    for gap in gaps:
        gap.reverse()
    return slots, gaps


def rover_consensus(candidates: Iterable[tuple[str, float]],
                    skeleton: str | None = None) -> str:
    """Characters ROVER with weighted slots and >0.5 inter-slot insertions."""
    unique: dict[str, float] = {}
    for text, weight in candidates:
        text = text or ""
        weight = float(weight)
        if weight <= 0:
            continue
        unique[text] = unique.get(text, 0.0) + weight
    if not unique:
        return ""
    if skeleton is None:
        skeleton = mbr_consensus(unique.items())
    total_weight = sum(unique.values())
    m = len(skeleton)
    slot_votes: list[dict[str | None, float]] = [defaultdict(float) for _ in range(m)]
    gap_votes: list[dict[int, dict[str, float]]] = [{} for _ in range(m + 1)]

    for text, weight in unique.items():
        slots, gaps = _align_candidate(text, skeleton)
        for j, ch in enumerate(slots):
            slot_votes[j][ch] += weight
        for j, chars in enumerate(gaps):
            for k, ch in enumerate(chars):
                votes = gap_votes[j].setdefault(k, {})
                votes[ch] = votes.get(ch, 0.0) + weight

    chosen_slots: list[str | None] = []
    for j in range(m):
        if not slot_votes[j]:
            chosen_slots.append(skeleton[j])
            continue
        sk = skeleton[j]
        ordered = sorted(
            slot_votes[j].items(),
            key=lambda kv: (
                -kv[1],
                0 if kv[0] == sk else 1,
                0 if kv[0] is not None else 1,
                kv[0] or "",
            ),
        )
        chosen_slots.append(ordered[0][0])

    def emit_gap(j: int) -> list[str]:
        out: list[str] = []
        max_pos = max(gap_votes[j]) if gap_votes[j] else -1
        for k in range(max_pos + 1):
            votes = gap_votes[j].get(k, {})
            if not votes:
                break
            ch, weight = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            if weight > 0.5 * total_weight + 1e-12:
                out.append(ch)
            else:
                break
        return out

    pieces: list[str] = []
    for j in range(m + 1):
        pieces.extend(emit_gap(j))
        if j < m and chosen_slots[j] is not None:
            pieces.append(chosen_slots[j])
    return "".join(pieces)


def fuse_selftest() -> None:
    base = ["今天天气很好", "今天天气狠好", "今天天七很好"]
    got_mbr = mbr_consensus([(x, 1.0) for x in base])
    assert got_mbr == "今天天气很好", f"MBR selftest: {got_mbr!r}"
    got_rover = rover_consensus([(x, 1.0) for x in base])
    assert got_rover == "今天天气很好", f"ROVER selftest: {got_rover!r}"

    insertion = rover_consensus(
        [("甲乙丙", 0.5), ("甲乙丙丁", 0.5), ("甲乙丙丁", 0.5), ("甲乙丙丁", 0.5)],
        skeleton="甲乙丙",
    )
    assert insertion == "甲乙丙丁", f"insertion majority selftest: {insertion!r}"
    no_insertion = rover_consensus(
        [("甲乙丙", 0.7), ("甲乙丙丁", 0.3)], skeleton="甲乙丙"
    )
    assert no_insertion == "甲乙丙", f"insertion threshold selftest: {no_insertion!r}"
    deletion = rover_consensus(
        [("甲乙丙丁", 0.5), ("甲乙丙", 0.5), ("甲乙丙", 0.5)], skeleton="甲乙丙丁"
    )
    assert deletion == "甲乙丙", f"deletion majority selftest: {deletion!r}"
    log("fuse selftest passed (MBR + insertion/deletion ROVER)")


# --------------------------------------------------------------------------- #
# fuse: speaker-level selectors and pools
# --------------------------------------------------------------------------- #
def _by_speaker(utts) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for u in utts:
        out[u.speaker_id].append(u.uid)
    return out


def _speaker_distance(view: HypView, uids: Sequence[str],
                      comparison: Sequence[HypView]) -> float:
    total = 0.0
    count = 0
    for uid in uids:
        text = view.items[uid].norm
        for other in comparison:
            total += normalized_ed(text, other.items[uid].norm)
            count += 1
    return total / count if count else 0.0


def speaker_singleview(qviews: Sequence[HypView], fviews: Sequence[HypView], utts):
    by_spk = _by_speaker(utts)
    hyps: dict[str, str] = {}
    choices: dict[str, dict[str, Any]] = {}
    for spk, uids in sorted(by_spk.items()):
        scored = []
        for view in qviews:
            comparison = [v for v in qviews if v.name != view.name] + list(fviews)
            scored.append((_speaker_distance(view, uids, comparison), view))
        dist, best = min(scored, key=lambda item: (item[0], item[1].name))
        choices[spk] = {"view": best.name, "distance": dist}
        for uid in uids:
            hyps[uid] = best.items[uid].raw
    return hyps, choices


def speaker_oracle(qviews: Sequence[HypView], utts):
    """Diagnostic upper bound only: chooses a Qwen view per speaker using refs."""
    by_spk = _by_speaker(utts)
    utt_by_id = {u.uid: u for u in utts}
    hyps: dict[str, str] = {}
    choices: dict[str, dict[str, Any]] = {}
    for spk, uids in sorted(by_spk.items()):
        scored = []
        refs = [utt_by_id[uid].text for uid in uids]
        for view in qviews:
            view_hyps = [view.items[uid].raw for uid in uids]
            scored.append((cer_stats(refs, view_hyps)["cer"], view))
        cer, best = min(scored, key=lambda item: (item[0], item[1].name))
        choices[spk] = {"view": best.name, "cer": cer, "diagnostic_only": True}
        for uid in uids:
            hyps[uid] = best.items[uid].raw
    return hyps, choices


def _core_qviews(qviews: Sequence[HypView]) -> list[HypView]:
    return [v for v in qviews if v.variant in CORE_Q_VARIANTS]


def _pool_entries(pool_name: str, uid: str, all_q: Sequence[HypView],
                  core_q: Sequence[HypView], fviews: Sequence[HypView],
                  spk_qweights: dict[str, float] | None = None):
    entries: list[tuple[HypView, HypItem, float]] = []
    if pool_name == "qwen_all":
        qlist = list(all_q)
        for view in qlist:
            entries.append((view, view.items[uid], 1.0 / len(qlist)))
        return entries

    if pool_name == "qwen_logprob":
        available = [v for v in all_q if v.items[uid].avg_logprob is not None]
        if not available:
            return []
        raw_weights = [
            math.exp(max(-5.0, min(0.0, float(v.items[uid].avg_logprob))))
            for v in available
        ]
        denom = sum(raw_weights)
        for view, weight in zip(available, raw_weights):
            entries.append((view, view.items[uid], weight / denom))
        return entries

    if pool_name in ("hetero_bal",):
        qlist = list(all_q)
        fire_total = 0.6
    elif pool_name in ("hetero_core", "rover_spk_core"):
        qlist = list(core_q)
        fire_total = 0.6
    else:
        raise ValueError(f"unknown pool {pool_name!r}")

    if spk_qweights is not None:
        qweights = {v.name: spk_qweights.get(v.name, 0.0) for v in qlist}
        qsum = sum(qweights.values())
        if qsum <= 0:
            qweights = {v.name: 1.0 for v in qlist}
            qsum = float(len(qlist))
        for view in qlist:
            entries.append((view, view.items[uid], qweights[view.name] / qsum))
    elif qlist:
        for view in qlist:
            entries.append((view, view.items[uid], 1.0 / len(qlist)))

    if fviews and fire_total > 0:
        for view in fviews:
            entries.append((view, view.items[uid], fire_total / len(fviews)))
    return entries


def _mbr_method(pool_name: str, uids: Sequence[str], all_q: Sequence[HypView],
                core_q: Sequence[HypView], fviews: Sequence[HypView],
                spk_weights: dict[str, dict[str, float]] | None = None,
                speaker_by_uid: dict[str, str] | None = None):
    out: dict[str, str] = {}
    for uid in uids:
        spk = (speaker_by_uid or {}).get(uid)
        entries = _pool_entries(
            pool_name, uid, all_q, core_q, fviews,
            spk_qweights=(spk_weights or {}).get(spk) if spk is not None else None,
        )
        out[uid] = mbr_consensus([(item.norm, weight) for _, item, weight in entries])
    return out


def _rover_method(pool_name: str, uids: Sequence[str], all_q: Sequence[HypView],
                  core_q: Sequence[HypView], fviews: Sequence[HypView],
                  spk_weights: dict[str, dict[str, float]] | None = None,
                  speaker_by_uid: dict[str, str] | None = None):
    out: dict[str, str] = {}
    for uid in uids:
        spk = (speaker_by_uid or {}).get(uid)
        entries = _pool_entries(
            pool_name, uid, all_q, core_q, fviews,
            spk_qweights=(spk_weights or {}).get(spk) if spk is not None else None,
        )
        cands = [(item.norm, weight) for _, item, weight in entries]
        skeleton = mbr_consensus(cands)
        out[uid] = rover_consensus(cands, skeleton=skeleton)
    return out


def speaker_adaptive_qweights(core_q: Sequence[HypView], fviews: Sequence[HypView], utts):
    """softmax(-speaker_distance/0.05) over the curated Qwen pool."""
    by_spk = _by_speaker(utts)
    weights: dict[str, dict[str, float]] = {}
    details: dict[str, dict[str, dict[str, float]]] = {}
    for spk, uids in sorted(by_spk.items()):
        dists: dict[str, float] = {}
        for view in core_q:
            comparison = [v for v in core_q if v.name != view.name] + list(fviews)
            dists[view.name] = _speaker_distance(view, uids, comparison)
        if len(core_q) <= 1:
            probs = {v.name: 1.0 for v in core_q}
        else:
            vals = np.asarray([-dists[v.name] / 0.05 for v in core_q], dtype=np.float64)
            vals -= np.max(vals)
            exp = np.exp(vals)
            exp /= exp.sum()
            probs = {v.name: float(p) for v, p in zip(core_q, exp)}
        weights[spk] = probs
        details[spk] = {
            v.name: {"distance": dists[v.name], "weight": probs[v.name]}
            for v in core_q
        }
    return weights, details


def build_pseudo_pool(uids: Sequence[str], all_q: Sequence[HypView],
                      core_q: Sequence[HypView], fviews: Sequence[HypView],
                      mbr_core: dict[str, str], rover_core: dict[str, str],
                      utts):
    utt_by_id = {u.uid: u for u in utts}
    qpool = list(core_q) if core_q else list(all_q)
    records: list[dict[str, Any]] = []
    for uid in uids:
        u = utt_by_id[uid]
        rover_text = rover_core[uid]
        best_view = None
        best_item = None
        best_key = None
        for view in qpool:
            item = view.items[uid]
            dist = normalized_ed(item.norm, rover_text)
            avg = item.avg_logprob if item.avg_logprob is not None else -1e30
            key = (dist, -avg, view.name)
            if best_key is None or key < best_key:
                best_key = key
                best_view = view
                best_item = item

        entries = _pool_entries("hetero_core", uid, all_q, qpool, fviews)
        total_w = sum(weight for _, _, weight in entries)
        if best_item is not None and total_w > 0:
            consensus_ed = sum(
                weight * normalized_ed(best_item.norm, item.norm)
                for _, item, weight in entries
            ) / total_w
        else:
            consensus_ed = None
        if best_item is not None and fviews:
            qf_ed = min(normalized_ed(best_item.norm, v.items[uid].norm)
                        for v in fviews)
        else:
            qf_ed = None

        records.append({
            "id": uid,
            "speaker_id": u.speaker_id,
            "group": u.group,
            "best_qwen_view": best_view.variant if best_view is not None else None,
            "qwen_mbr_raw": best_item.raw if best_item is not None else "",
            "rover_core_norm": rover_text,
            "mbr_core_norm": mbr_core[uid],
            "consensus_ed": consensus_ed,
            "qwen_firered_ed": qf_ed,
            "avg_logprob": (best_item.avg_logprob if best_item is not None else None),
        })
    return records


def consensus_audit(pseudo_rows: Sequence[dict[str, Any]], utts):
    """Coverage/true-CER audit.  This is a diagnostic and runs after fusion."""
    pseudo = {r["id"]: r for r in pseudo_rows}
    utt_by_id = {u.uid: u for u in utts}
    scopes = ["ALL", "H10", "H11", "H08", "H03"]
    thresholds = [0.0, 0.05, 0.10, 0.15, 0.20]
    out: dict[str, dict[str, Any]] = {}
    for scope in scopes:
        scope_uids = [u.uid for u in utts
                      if scope == "ALL" or u.speaker_id == scope]
        out[scope] = {}
        for thr in thresholds:
            covered = [
                uid for uid in scope_uids
                if pseudo[uid]["consensus_ed"] is not None
                and pseudo[uid]["consensus_ed"] <= thr + 1e-12
            ]
            refs = [utt_by_id[uid].text for uid in covered]
            st_rover = cer_stats(refs, [pseudo[uid]["rover_core_norm"] for uid in covered])
            st_mbr = cer_stats(refs, [pseudo[uid]["mbr_core_norm"] for uid in covered])
            st_qwen = cer_stats(refs, [pseudo[uid]["qwen_mbr_raw"] for uid in covered])
            out[scope][f"{thr:.2f}"] = {
                "n_scope": len(scope_uids),
                "n_covered": len(covered),
                "coverage": len(covered) / len(scope_uids) if scope_uids else None,
                "cer_rover_core": st_rover["cer"] if covered else None,
                "cer_mbr_core": st_mbr["cer"] if covered else None,
                "cer_qwen_mbr_raw": st_qwen["cer"] if covered else None,
            }
    return out


def _print_audit(audit: dict[str, dict[str, Any]]) -> None:
    print("consensus purity/coverage audit (true CER only after fusion)", flush=True)
    print("scope  thr    covered   cov%   CER_rover  CER_mbr  CER_qwen", flush=True)
    for scope in ["ALL", "H10", "H11", "H08", "H03"]:
        for thr in ["0.00", "0.05", "0.10", "0.15", "0.20"]:
            row = audit[scope][thr]
            cov = 100.0 * row["coverage"] if row["coverage"] is not None else 0.0
            print(
                f"{scope:5s}  <={thr}  {row['n_covered']:5d}/{row['n_scope']:<5d} "
                f"{cov:6.2f}  {_fmt_cer(row['cer_rover_core'])}  "
                f"{_fmt_cer(row['cer_mbr_core'])}  {_fmt_cer(row['cer_qwen_mbr_raw'])}",
                flush=True,
            )


def _fmt_cer(value: float | None) -> str:
    return "  n/a " if value is None else f"{value:.4f}"


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _rows_for_hyps(hyps: dict[str, str], uids: Sequence[str]) -> list[dict[str, Any]]:
    return [{"id": uid, "hyp": hyps.get(uid, "")} for uid in uids]


def run_fuse(out_dir: Path) -> None:
    utts = load_utterances()
    uids = [u.uid for u in utts]
    speaker_by_uid = {u.uid: u.speaker_id for u in utts}
    qmap, fmap = discover_hyp_views(out_dir)
    qviews = [qmap[n] for n in sorted(qmap)]
    fviews = [fmap[n] for n in sorted(fmap)]
    core_q = _core_qviews(qviews)
    if not core_q:
        raise SystemExit("no curated physical Qwen views found for hetero_core")

    methods: dict[str, dict[str, str]] = {}
    meta: dict[str, dict[str, Any]] = {}
    skipped: list[dict[str, str]] = []

    spk_sel_hyps, spk_sel_choices = speaker_singleview(qviews, fviews, utts)
    methods["spk_singleview"] = spk_sel_hyps
    meta["spk_singleview"] = {
        "description": "speaker-level unlabeled Qwen view selector",
        "zero_label": True,
        "diagnostic_only": False,
    }

    # Zero-label MBR methods.  No reference string is consulted here.
    mbr_pools = ["qwen_all", "qwen_logprob", "hetero_bal", "hetero_core"]
    for pool in mbr_pools:
        if pool == "qwen_logprob" and not any(
            item.avg_logprob is not None
            for view in qviews for item in view.items.values()
        ):
            skipped.append({"method": f"mbr_{pool}", "reason": "no avg_logprob views"})
            continue
        method = f"mbr_{pool}"
        methods[method] = _mbr_method(pool, uids, qviews, core_q, fviews)
        meta[method] = {
            "description": f"utterance-level weighted MBR ({pool})",
            "zero_label": True,
            "diagnostic_only": False,
            "pool": pool,
        }

    mbr_core = methods["mbr_hetero_core"]
    for pool in ["qwen_all", "hetero_bal", "hetero_core"]:
        method = f"rover_{pool}"
        methods[method] = _rover_method(pool, uids, qviews, core_q, fviews)
        meta[method] = {
            "description": f"char ROVER on MBR skeleton ({pool})",
            "zero_label": True,
            "diagnostic_only": False,
            "pool": pool,
        }
    rover_core = methods["rover_hetero_core"]

    spk_qweights, spk_weight_details = speaker_adaptive_qweights(core_q, fviews, utts)
    methods["rover_spk_core"] = _rover_method(
        "rover_spk_core", uids, qviews, core_q, fviews,
        spk_weights=spk_qweights,
        speaker_by_uid=speaker_by_uid,
    )
    meta["rover_spk_core"] = {
        "description": "speaker-adaptive char ROVER on curated core pool",
        "zero_label": True,
        "diagnostic_only": False,
        "pool": "rover_spk_core",
        "softmax_temperature": 0.05,
        "firered_weight": 0.6,
    }

    pseudo_rows = build_pseudo_pool(
        uids, qviews, core_q, fviews, mbr_core, rover_core, utts
    )
    save_jsonl(pseudo_rows, out_dir / "pseudo_pool.jsonl")

    # Diagnostic oracle and all final scoring happen only after every zero-label
    # selection/vote has been frozen.
    oracle_hyps, oracle_choices = speaker_oracle(qviews, utts)
    methods["spk_oracle"] = oracle_hyps
    meta["spk_oracle"] = {
        "description": "speaker oracle upper bound (uses refs; diagnostic only)",
        "zero_label": False,
        "diagnostic_only": True,
    }

    all_views = sorted(qviews + fviews, key=lambda v: v.name)
    individual_metrics: dict[str, Any] = {}
    ranking = []
    for view in all_views:
        hyps = {uid: view.items[uid].raw for uid in uids}
        metrics = score_rows(_rows_for_hyps(hyps, uids), utts, "individual")
        individual_metrics[view.name] = metrics
        ranking.append({
            "name": view.name,
            "kind": view.kind,
            "variant": view.variant,
            "macro_4group": metrics["macro_4group"],
            "cer": metrics["overall"]["cer"],
        })
    ranking.sort(key=lambda r: (
        float("inf") if r["macro_4group"] is None else r["macro_4group"],
        float("inf") if r["cer"] is None else r["cer"],
        r["name"],
    ))

    method_metrics: dict[str, Any] = {}
    for method, hyps in methods.items():
        metrics = score_rows(_rows_for_hyps(hyps, uids), utts, method)
        method_metrics[method] = metrics
        meta[method]["metrics"] = metrics

    output_rows: dict[str, list[dict[str, Any]]] = {}
    for method, hyps in methods.items():
        output_rows[method] = [{
            "id": u.uid,
            "speaker_id": u.speaker_id,
            "group": u.group,
            "ref": u.text,
            "hyp": hyps.get(u.uid, ""),
        } for u in utts]
        save_jsonl(output_rows[method], out_dir / f"hyp_{method}.jsonl")

    zero_label_candidates = [
        (method, m["macro_4group"]) for method, m in method_metrics.items()
        if meta[method]["zero_label"] and m["macro_4group"] is not None
    ]
    best_method = min(zero_label_candidates,
                      key=lambda item: (item[1], item[0]))[0] if zero_label_candidates else None

    audit = consensus_audit(pseudo_rows, utts)
    summary = {
        "experiment": "B0 original-phase init-GL + zero-label ROVER/MBR fusion",
        "schema_version": 1,
        "generated_at": now_iso(),
        "n_utt": len(utts),
        "zero_label_policy": (
            "No reference text is used in any pool, selector, MBR distance, ROVER "
            "alignment/vote, or speaker-adaptive weight. Refs are read only by "
            "score_rows, the explicitly diagnostic spk_oracle, and the final audit."
        ),
        "qwen_views": [v.name for v in qviews],
        "firered_views": [v.name for v in fviews],
        "core_qwen_views": [v.name for v in core_q],
        "individual_ranking": ranking,
        "individual_metrics": individual_metrics,
        "methods": meta,
        "method_metrics": method_metrics,
        "methods_skipped": skipped,
        "best_zero_label_method": best_method,
        "speaker_singleview_choices": spk_sel_choices,
        "speaker_oracle_choices": oracle_choices,
        "rover_spk_core_weights": spk_weight_details,
        "consensus_audit": audit,
    }
    save_json(_jsonable(summary), out_dir / "fusion_summary.json")

    print("individual systems ranked by macro_4group:", flush=True)
    for i, row in enumerate(ranking, 1):
        macro = "n/a" if row["macro_4group"] is None else f"{row['macro_4group']:.6f}"
        cer = "n/a" if row["cer"] is None else f"{row['cer']:.6f}"
        print(f"  {i:2d}. {row['name']:<36s} macro4={macro} CER={cer}", flush=True)
    print("fusion methods:", flush=True)
    for method in methods:
        metrics = method_metrics[method]
        tag = " [diagnostic]" if meta[method]["diagnostic_only"] else ""
        print(
            f"  {method:<24s} macro4={metrics['macro_4group']:.6f} "
            f"CER={metrics['overall']['cer']:.6f}{tag}",
            flush=True,
        )
    _print_audit(audit)
    log(f"best zero-label method: {best_method}")
    log(f"wrote {out_dir / 'fusion_summary.json'}")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    gen = sub.add_parser("gen-fe", help="generate enhanced WAV variants")
    gen.add_argument("--spec", default=None,
                     help="e1gl_a<alpha> or e1initgl<n_iter>_a<alpha>")
    gen.add_argument("--workers", type=int, default=10)
    gen.add_argument("--limit", type=int, default=None)
    gen.add_argument("--overwrite", action="store_true")
    gen.add_argument("--selftest", action="store_true")
    gen.set_defaults(func=gen_fe_cmd)

    qwen = sub.add_parser("infer-qwen", help="transcribe enhanced variants with Qwen3-ASR")
    qwen.add_argument("--variants", required=True)
    qwen.add_argument("--batch-size", type=int, default=32)
    qwen.add_argument("--limit", type=int, default=None)
    qwen.add_argument("--overwrite", action="store_true")
    qwen.add_argument("--model-path", default=DEFAULT_QWEN_PATH)
    qwen.add_argument("--smoke-assert", action="store_true")
    qwen.set_defaults(func=infer_qwen_cmd)

    fire = sub.add_parser("infer-firered", help="transcribe enhanced variants with FireRedASR2-AED")
    fire.add_argument("--variants", required=True)
    fire.add_argument("--batch-size", type=int, default=32)
    fire.add_argument("--beam-size", type=int, default=3)
    fire.add_argument("--limit", type=int, default=None)
    fire.add_argument("--overwrite", action="store_true")
    fire.add_argument("--model-path", default=DEFAULT_FIRERED_PATH)
    fire.add_argument("--firered-root", default=DEFAULT_FIRERED_ROOT)
    fire.add_argument("--firered-deps", default=DEFAULT_FIRERED_DEPS)
    fire.set_defaults(func=infer_firered_cmd)

    fuse = sub.add_parser("fuse", help="zero-label MBR/ROVER fusion")
    fuse.add_argument("--out-dir", default=str(OUT_B_MBR))
    fuse.add_argument("--selftest", action="store_true")
    fuse.set_defaults(func=lambda args: fuse_selftest() if args.selftest
                      else run_fuse(_resolve_out_dir(args.out_dir)))
    return ap


def _resolve_out_dir(raw: str) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = REPO / path
    path.mkdir(parents=True, exist_ok=True)
    return path


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
