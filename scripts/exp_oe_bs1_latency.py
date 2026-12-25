#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Measure true batch_size=1 live GPU inference RTF (base vs active LoRA vs merged LoRA),
plus full-2,584 zero-shot ASR ablations for WarmGL-8 @ alpha=1.90 and Eq.(1) zero-fill vs clamp.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import librosa
import numpy as np
import soundfile as sf
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from common import GROUPS, breakdown, cer_stats, load_utterances, save_json, save_jsonl  # noqa: E402
from exp_a2_qwen3_ccft import (  # noqa: E402
    gen_batch,
    inject_adapter,
    load_base_model,
    load_processor,
    resolve_model_path,
)
from exp_b1_qwen3_tta import DEFAULT_MODEL_PATH  # noqa: E402

EXP = REPO / "results" / "exp"
N_FFT, HOP = 512, 160


def warp_and_synth(y: np.ndarray, alpha: float, mode: str, zero_oob: bool = False) -> np.ndarray:
    X = librosa.stft(y, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT)
    mag = np.abs(X)
    n_bins = mag.shape[0]
    dst = np.arange(n_bins, dtype=np.float32)
    src = dst * alpha
    if zero_oob:
        out = np.zeros_like(mag)
        valid = src <= (n_bins - 1)
        kv = np.where(valid)[0]
        sv = src[kv]
        lo = np.floor(sv).astype(np.int32)
        hi = np.minimum(lo + 1, n_bins - 1)
        frac = (sv - lo)[:, None]
        out[kv] = (1.0 - frac) * mag[lo] + frac * mag[hi]
    else:
        sc = np.minimum(src, n_bins - 1)
        lo = np.floor(sc).astype(np.int32)
        hi = np.minimum(lo + 1, n_bins - 1)
        frac = (sc - lo)[:, None]
        out = (1.0 - frac) * mag[lo] + frac * mag[hi]

    if mode == "warmgl8":
        orig_phase = np.angle(X)
        angles = out * np.exp(1j * orig_phase)
        tprev = np.zeros_like(angles)
        mu = 0.99
        for _ in range(8):
            rebuilt = librosa.stft(
                librosa.istft(angles, hop_length=HOP, win_length=N_FFT, length=len(y)),
                n_fft=N_FFT, hop_length=HOP, win_length=N_FFT,
            )
            angles = rebuilt - (mu / (1.0 + mu)) * tprev
            angles = out * (angles / (np.abs(angles) + 1e-8))
            tprev = rebuilt
        y_hat = librosa.istft(angles, hop_length=HOP, win_length=N_FFT, length=len(y))
    elif mode == "orig":
        y_hat = librosa.istft(out * np.exp(1j * np.angle(X)), hop_length=HOP, win_length=N_FFT, length=len(y))
    elif mode == "randgl32":
        y_hat = librosa.griffinlim(out, n_iter=32, hop_length=HOP, win_length=N_FFT, length=len(y), random_state=0)
    else:
        raise ValueError(mode)
    pk = float(np.max(np.abs(y_hat)))
    if pk > 0.99:
        y_hat = y_hat * (0.99 / pk)
    return y_hat.astype(np.float32)


def score_rows(utts: list, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_id = {r["id"]: r["hyp"] for r in rows}
    refs = [u.text for u in utts]
    hyps = [by_id[u.uid] for u in utts]
    ov = cer_stats(refs, hyps)
    bg = breakdown(utts, refs, hyps, "group")
    m4 = sum(bg[g]["cer"] for g in GROUPS) / len(GROUPS)
    m3 = sum(bg[g]["cer"] for g in ("G100", "G120", "G110")) / 3.0
    return {
        "micro": ov["cer"],
        "macro4": m4,
        "macro3_no_verse": m3,
        "by_group": {g: bg[g]["cer"] for g in GROUPS},
    }


def main() -> None:
    utts = load_utterances()
    model_path = resolve_model_path(DEFAULT_MODEL_PATH)
    processor = load_processor(model_path, "left")
    model = load_base_model(model_path, "cuda:0")
    model.eval()

    # 1. Select balanced 48-utterance latency benchmark subset (4 per diver)
    by_spk: Dict[str, list] = {}
    for u in utts:
        by_spk.setdefault(u.speaker_id, []).append(u)
    bench_utts = []
    for spk in sorted(by_spk):
        arr = sorted(by_spk[spk], key=lambda u: u.uid)
        for ix in np.linspace(0, len(arr) - 1, 4, dtype=int):
            bench_utts.append(arr[ix])
    bench_paths = [str(REPO / "runs" / "enhanced" / "e1b_a2.00" / "wav" / f"{u.uid}.wav") for u in bench_utts]
    bench_audio_sec = float(sum(u.duration for u in bench_utts))

    def run_paths(mdl, utt_list: list, path_list: List[str], batch_size: int) -> List[Dict[str, Any]]:
        order = sorted(range(len(utt_list)), key=lambda i: utt_list[i].duration)
        out_map: Dict[str, str] = {}
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            b_paths = [path_list[i] for i in idxs]
            hyps = gen_batch(mdl, processor, b_paths, 256, "cuda:0")
            for i, h in zip(idxs, hyps):
                out_map[utt_list[i].uid] = h
        return [{"id": u.uid, "hyp": out_map[u.uid]} for u in utt_list]

    def bench_bs1(mdl, label: str) -> Dict[str, Any]:
        # Warmup 3 utterances
        for p in bench_paths[:3]:
            gen_batch(mdl, processor, [p], 256, "cuda:0")
        torch.cuda.synchronize()
        per_utt_ms = []
        t0 = time.perf_counter()
        for p in bench_paths:
            tu0 = time.perf_counter()
            gen_batch(mdl, processor, [p], 256, "cuda:0")
            torch.cuda.synchronize()
            per_utt_ms.append((time.perf_counter() - tu0) * 1000.0)
        elapsed = time.perf_counter() - t0
        arr_ms = np.asarray(per_utt_ms)
        res = {
            "n_utts": len(bench_utts),
            "audio_sec": round(bench_audio_sec, 2),
            "wall_sec": round(elapsed, 3),
            "bs1_gpu_rtf": round(elapsed / bench_audio_sec, 6),
            "mean_ms": round(float(arr_ms.mean()), 2),
            "p50_ms": round(float(np.percentile(arr_ms, 50)), 2),
            "p95_ms": round(float(np.percentile(arr_ms, 95)), 2),
            "max_ms": round(float(arr_ms.max()), 2),
        }
        print(f"[BS=1 {label}] RTF={res['bs1_gpu_rtf']:.5f} mean={res['mean_ms']}ms p50={res['p50_ms']}ms p95={res['p95_ms']}ms")
        return res

    # Also measure bs=32 on same 48 utts for direct comparison
    gen_batch(model, processor, bench_paths[:4], 256, "cuda:0")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    run_paths(model, bench_utts, bench_paths, batch_size=32)
    torch.cuda.synchronize()
    bs32_elapsed = time.perf_counter() - t0
    bs32_rtf = round(bs32_elapsed / bench_audio_sec, 6)
    print(f"[BS=32 base] RTF={bs32_rtf:.5f} ({bs32_elapsed:.2f}s / {bench_audio_sec:.1f}s)")

    bs1_base = bench_bs1(model, "base_frozen")

    # Test active LoRA vs merged LoRA latency
    class _DummyArgs:
        lora_r = 8
        lora_alpha = 16
        lora_dropout = 0.05
        tune_scope = "audio_only"

    peft_model = inject_adapter(model, _DummyArgs())
    peft_model.eval()
    bs1_lora_active = bench_bs1(peft_model, "lora_active")
    merged_model = peft_model.merge_and_unload()
    merged_model.eval()
    bs1_lora_merged = bench_bs1(merged_model, "lora_merged")

    # Reload clean base model for exact zero-shot ASR front-end ablations
    del merged_model, peft_model, model
    torch.cuda.empty_cache()
    model = load_base_model(model_path, "cuda:0")
    model.eval()

    fe_asr_results: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="oe_fe_asr_") as tmpdir:
        tmp = Path(tmpdir)
        for tag, alpha, mode, zero_oob in [
            ("warmgl8_a1.90_clamp", 1.90, "warmgl8", False),
            ("orig_a1.90_zero", 1.90, "orig", True),
            ("randgl32_a1.90_zero", 1.90, "randgl32", True),
        ]:
            t_fe0 = time.perf_counter()
            paths: List[str] = []
            sub = tmp / tag
            sub.mkdir(parents=True, exist_ok=True)
            for u in utts:
                y, sr = sf.read(str(REPO / "helium" / "wav" / f"{u.uid}.wav"), dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                yh = warp_and_synth(y, alpha, mode, zero_oob=zero_oob)
                wp = sub / f"{u.uid}.wav"
                sf.write(str(wp), yh, sr, subtype="PCM_16")
                paths.append(str(wp))
            t_fe = time.perf_counter() - t_fe0
            t_asr0 = time.perf_counter()
            rows = run_paths(model, utts, paths, batch_size=32)
            torch.cuda.synchronize()
            t_asr = time.perf_counter() - t_asr0
            sc = score_rows(utts, rows)
            out_hyp = EXP / "b_mbr" / f"hyp_qwen3_{tag}.jsonl"
            save_jsonl([{"id": r["id"], "hyp": r["hyp"]} for r in rows], out_hyp)
            fe_asr_results[tag] = {
                "alpha": alpha,
                "mode": mode,
                "zero_oob": zero_oob,
                "fe_seconds": round(t_fe, 2),
                "asr_seconds": round(t_asr, 2),
                "metrics": sc,
            }
            print(
                f"[FE-ASR {tag}] micro={sc['micro']*100:.2f}% macro4={sc['macro4']*100:.2f}% "
                f"macro3={sc['macro3_no_verse']*100:.2f}% (FE={t_fe:.1f}s ASR={t_asr:.1f}s)"
            )

    save_json({
        "latency_benchmark": {
            "bs32_base_rtf": bs32_rtf,
            "bs1_base": bs1_base,
            "bs1_lora_active": bs1_lora_active,
            "bs1_lora_merged": bs1_lora_merged,
        },
        "frontend_asr_2584": fe_asr_results,
    }, EXP / "oe_bs1_and_fe_asr.json")
    print("Saved results/exp/oe_bs1_and_fe_asr.json")


if __name__ == "__main__":
    main()
