#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build view-matched ROVER controls, ablated Mode-I pseudo-pools, ROVER CPU timing,
corpus acoustic/SNR/speaking-rate profiling, and Eq.(1) Nyquist-clamp vs zero-fill audit.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import librosa
import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from common import GROUPS, breakdown, cer_stats, load_utterances, normalize_text, save_json, save_jsonl  # noqa: E402
from exp_b0_initgl_and_rover import (  # noqa: E402
    HypItem,
    HypView,
    mbr_consensus,
    normalized_ed,
    rover_consensus,
)

EXP = REPO / "results" / "exp"
MBR_DIR = EXP / "b_mbr"


def load_hyp_view(name: str, variant: str, model: str, path: Path) -> HypView:
    items: Dict[str, HypItem] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            uid = str(r["id"])
            raw = str(r.get("hyp", ""))
            lp = r.get("avg_logprob")
            items[uid] = HypItem(
                raw=raw,
                norm=normalize_text(raw),
                avg_logprob=float(lp) if lp is not None else None,
            )
    return HypView(name=name, kind=model, variant=variant, items=items)


def run_weighted_rover(
    uids: Sequence[str],
    qviews: Sequence[HypView],
    fviews: Sequence[HypView],
    fire_total: float = 0.6,
) -> Tuple[Dict[str, str], Dict[str, str], float]:
    t0 = time.perf_counter()
    mbr_out: Dict[str, str] = {}
    rover_out: Dict[str, str] = {}
    nq = len(qviews)
    nf = len(fviews)
    for uid in uids:
        cands: List[Tuple[str, float]] = []
        for v in qviews:
            cands.append((v.items[uid].norm, 1.0 / nq))
        if nf > 0 and fire_total > 0:
            for v in fviews:
                cands.append((v.items[uid].norm, fire_total / nf))
        skel = mbr_consensus(cands)
        mbr_out[uid] = skel
        rover_out[uid] = rover_consensus(cands, skeleton=skel)
    elapsed = time.perf_counter() - t0
    return mbr_out, rover_out, elapsed


def build_pool_file(
    uids: Sequence[str],
    qviews: Sequence[HypView],
    fviews: Sequence[HypView],
    mbr_map: Dict[str, str],
    rover_map: Dict[str, str],
    utts: list,
    fire_total: float,
    restrict_coherent_anchor: bool = False,
) -> List[Dict[str, Any]]:
    utt_by_id = {u.uid: u for u in utts}
    nq = len(qviews)
    nf = len(fviews)
    rows: List[Dict[str, Any]] = []
    for uid in uids:
        u = utt_by_id[uid]
        rtxt = rover_map[uid]
        cand_q = [v for v in qviews if (not restrict_coherent_anchor or not v.variant.startswith("e1b_"))]
        if not cand_q:
            cand_q = list(qviews)
        best_view = None
        best_item = None
        best_key = None
        for v in cand_q:
            it = v.items[uid]
            d = normalized_ed(it.norm, rtxt)
            lp = it.avg_logprob if it.avg_logprob is not None else -1e30
            k = (d, -lp, v.name)
            if best_key is None or k < best_key:
                best_key = k
                best_view = v
                best_item = it
        entries = [(v.items[uid], 1.0 / nq) for v in qviews]
        if nf > 0 and fire_total > 0:
            entries += [(v.items[uid], fire_total / nf) for v in fviews]
        tw = sum(w for _, w in entries)
        ced = sum(w * normalized_ed(best_item.norm, it.norm) for it, w in entries) / tw if tw > 0 else None
        rows.append({
            "id": uid,
            "speaker_id": u.speaker_id,
            "group": u.group,
            "best_qwen_view": best_view.variant,
            "qwen_mbr_raw": best_item.raw,
            "rover_core_norm": rtxt,
            "mbr_core_norm": mbr_map[uid],
            "consensus_ed": ced,
        })
    return rows


def score_map(utts: list, hyp_map: Dict[str, str]) -> Dict[str, Any]:
    refs = [u.text for u in utts]
    hyps = [hyp_map[u.uid] for u in utts]
    ov = cer_stats(refs, hyps)
    bg = breakdown(utts, refs, hyps, "group")
    m4 = sum(bg[g]["cer"] for g in GROUPS) / len(GROUPS)
    m3 = sum(bg[g]["cer"] for g in ("G100", "G120", "G110")) / 3.0
    p_utts = [u for u in utts if u.paired]
    p_ov = cer_stats([u.text for u in p_utts], [hyp_map[u.uid] for u in p_utts])
    p_bg = breakdown(p_utts, [u.text for u in p_utts], [hyp_map[u.uid] for u in p_utts], "group")
    p_m4 = sum(p_bg[g]["cer"] for g in GROUPS) / len(GROUPS)
    return {
        "micro": ov["cer"],
        "macro4": m4,
        "macro3_no_verse": m3,
        "paired_micro": p_ov["cer"],
        "paired_macro4": p_m4,
        "by_group": {g: bg[g]["cer"] for g in GROUPS},
    }


def estimate_wav_stats(wav_path: Path, text: str) -> Dict[str, float]:
    y, sr = sf.read(str(wav_path), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    dur = len(y) / float(sr)
    rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
    rms_db = float(20.0 * np.log10(rms + 1e-12))
    # Frame-energy SNR estimate (90th pct speech vs 15th pct noise floor, 32ms/10ms)
    frame_len = int(0.032 * sr)
    hop_len = int(0.010 * sr)
    frames = librosa.util.frame(y, frame_length=frame_len, hop_length=hop_len) if len(y) >= frame_len else y[:, None]
    f_pow = np.mean(frames ** 2, axis=0) + 1e-12
    f_db = 10.0 * np.log10(f_pow)
    snr_est = float(np.percentile(f_db, 90) - np.percentile(f_db, 15))
    # Spectral centroid (weighted by energy)
    S = np.abs(librosa.stft(y, n_fft=512, hop_length=160, win_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=512)
    sc = float(np.sum(freqs[:, None] * S) / (np.sum(S) + 1e-12))
    n_chars = len(normalize_text(text))
    rate = n_chars / dur if dur > 0 else 0.0
    return {
        "duration": dur,
        "rms_db": rms_db,
        "snr_est_db": snr_est,
        "spectral_centroid_hz": sc,
        "speaking_rate_cps": rate,
    }


def profile_corpus_acoustics(utts: list) -> Dict[str, Any]:
    by_g_he: Dict[str, List[Dict[str, float]]] = {g: [] for g in GROUPS}
    by_g_air: Dict[str, List[Dict[str, float]]] = {g: [] for g in GROUPS}
    by_s_he: Dict[str, List[Dict[str, float]]] = {}
    by_s_air: Dict[str, List[Dict[str, float]]] = {}
    for u in utts:
        he_path = REPO / "helium" / "wav" / f"{u.uid}.wav"
        st_he = estimate_wav_stats(he_path, u.text)
        by_g_he[u.group].append(st_he)
        by_s_he.setdefault(u.speaker_id, []).append(st_he)
        if u.paired and u.normal_wav:
            air_path = REPO / u.normal_wav
            if air_path.is_file():
                st_air = estimate_wav_stats(air_path, u.text)
                by_g_air[u.group].append(st_air)
                by_s_air.setdefault(u.speaker_id, []).append(st_air)

    def agg(rows: List[Dict[str, float]]) -> Dict[str, float]:
        if not rows:
            return {}
        keys = ["duration", "rms_db", "snr_est_db", "spectral_centroid_hz", "speaking_rate_cps"]
        return {k: round(float(np.mean([r[k] for r in rows])), 3) for k in keys} | {"n": len(rows)}

    return {
        "by_group_heliox": {g: agg(by_g_he[g]) for g in GROUPS},
        "by_group_normal_air": {g: agg(by_g_air[g]) for g in GROUPS},
        "by_speaker_heliox": {s: agg(by_s_he[s]) for s in sorted(by_s_he)},
        "by_speaker_normal_air": {s: agg(by_s_air[s]) for s in sorted(by_s_air)},
    }


def benchmark_frontend_ablations(utts: list) -> Dict[str, Any]:
    """Compare Nyquist-clamp vs zero-fill above f_max/alpha, WarmGL at a=1.90, and RandFGL (mu=0.99 vs mu=0)."""
    by_spk: Dict[str, list] = {}
    for u in utts:
        by_spk.setdefault(u.speaker_id, []).append(u)
    sample_utts = []
    for spk in sorted(by_spk):
        arr = sorted(by_spk[spk], key=lambda u: u.uid)
        idxs = np.linspace(0, len(arr) - 1, 4, dtype=int)
        for ix in idxs:
            sample_utts.append(arr[ix])

    wavs = []
    total_audio = 0.0
    for u in sample_utts:
        y, sr = sf.read(str(REPO / "helium" / "wav" / f"{u.uid}.wav"), dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        wavs.append((y, sr))
        total_audio += len(y) / float(sr)

    N_FFT, HOP = 512, 160

    def warp_mag(X: np.ndarray, alpha: float, zero_oob: bool) -> np.ndarray:
        mag = np.abs(X)
        n_bins = mag.shape[0]
        dst = np.arange(n_bins, dtype=np.float32)
        src = dst * alpha
        out = np.zeros_like(mag)
        if zero_oob:
            valid = src <= (n_bins - 1)
            k_valid = np.where(valid)[0]
            s_v = src[k_valid]
            lo = np.floor(s_v).astype(np.int32)
            hi = np.minimum(lo + 1, n_bins - 1)
            frac = (s_v - lo)[:, None]
            out[k_valid] = (1.0 - frac) * mag[lo] + frac * mag[hi]
        else:
            s_c = np.minimum(src, n_bins - 1)
            lo = np.floor(s_c).astype(np.int32)
            hi = np.minimum(lo + 1, n_bins - 1)
            frac = (s_c - lo)[:, None]
            out = (1.0 - frac) * mag[lo] + frac * mag[hi]
        return out

    def synth_variant(y: np.ndarray, alpha: float, mode: str, n_iter: int, mu: float, zero_oob: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = librosa.stft(y, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT)
        mag = warp_mag(X, alpha, zero_oob)
        orig_phase = np.angle(X)
        if mode == "orig":
            y_hat = librosa.istft(mag * np.exp(1j * orig_phase), hop_length=HOP, win_length=N_FFT, length=len(y))
        elif mode == "warm":
            angles = mag * np.exp(1j * orig_phase)
            tprev = np.zeros_like(angles)
            for _ in range(n_iter):
                rebuilt = librosa.stft(librosa.istft(angles, hop_length=HOP, win_length=N_FFT, length=len(y)),
                                       n_fft=N_FFT, hop_length=HOP, win_length=N_FFT)
                if mu > 0:
                    angles = rebuilt - (mu / (1.0 + mu)) * tprev
                else:
                    angles = rebuilt
                angles = mag * (angles / (np.abs(angles) + 1e-8))
                tprev = rebuilt
            y_hat = librosa.istft(angles, hop_length=HOP, win_length=N_FFT, length=len(y))
        elif mode == "rand":
            y_hat = librosa.griffinlim(mag, n_iter=n_iter, hop_length=HOP, win_length=N_FFT,
                                       length=len(y), momentum=mu, init="random", random_state=0)
        else:
            raise ValueError(mode)
        return y_hat, mag, orig_phase

    configs = [
        ("OrigPhase_a2.00_clamp", 2.00, "orig", 0, 0.0, False),
        ("OrigPhase_a1.90_clamp", 1.90, "orig", 0, 0.0, False),
        ("OrigPhase_a1.90_zero", 1.90, "orig", 0, 0.0, True),
        ("WarmGL4_a1.90_mu99", 1.90, "warm", 4, 0.99, False),
        ("WarmGL8_a1.90_mu99", 1.90, "warm", 8, 0.99, False),
        ("WarmGL8_a1.90_mu00", 1.90, "warm", 8, 0.0, False),
        ("WarmGL8_a2.00_mu99", 2.00, "warm", 8, 0.99, False),
        ("WarmGL8_a2.00_mu00", 2.00, "warm", 8, 0.0, False),
        ("RandFGL8_a2.00_mu99", 2.00, "rand", 8, 0.99, False),
        ("RandGL32_a2.00_mu99", 2.00, "rand", 32, 0.99, False),
        ("RandGL32_a2.00_mu00", 2.00, "rand", 32, 0.0, False),
        ("RandGL32_a1.90_mu99_clamp", 1.90, "rand", 32, 0.99, False),
        ("RandGL32_a1.90_mu99_zero", 1.90, "rand", 32, 0.99, True),
    ]
    # Warmup librosa/scipy FFT
    synth_variant(wavs[0][0], 2.00, "warm", 4, 0.99, False)
    synth_variant(wavs[0][0], 2.00, "rand", 4, 0.99, False)

    results = {}
    for name, alpha, mode, n_iter, mu, zero_oob in configs:
        scs, dphis = [], []
        t0 = time.perf_counter()
        for y, _ in wavs:
            y_hat, mag, orig_phase = synth_variant(y, alpha, mode, n_iter, mu, zero_oob)
            Y = librosa.stft(y_hat, n_fft=N_FFT, hop_length=HOP, win_length=N_FFT)
            sc = float(np.linalg.norm(mag - np.abs(Y)) / (np.linalg.norm(mag) + 1e-12))
            diff = np.abs(np.angle(np.exp(1j * (np.angle(Y) - orig_phase))))
            dphi = float(np.sum(mag * diff) / (np.sum(mag) + 1e-12))
            scs.append(sc)
            dphis.append(dphi)
        elapsed = time.perf_counter() - t0
        results[name] = {
            "alpha": alpha,
            "mode": mode,
            "n_iter": n_iter,
            "momentum": mu,
            "zero_oob": zero_oob,
            "sc_mean": round(float(np.mean(scs)), 4),
            "dphi_rad_mean": round(float(np.mean(dphis)), 4),
            "single_thread_rtf": round(elapsed / total_audio, 6),
            "ms_per_utt": round(1000.0 * elapsed / len(wavs), 2),
        }
        print(f"  [FE] {name:28s} SC={results[name]['sc_mean']:.4f} dphi={results[name]['dphi_rad_mean']:.3f} RTF={results[name]['single_thread_rtf']:.5f} ({results[name]['ms_per_utt']:.2f} ms)")
    return {"n_utts": len(wavs), "total_audio_sec": round(total_audio, 2), "variants": results}


def main() -> None:
    utts = load_utterances()
    uids = [u.uid for u in utts]
    total_audio_sec = float(sum(u.duration for u in utts))
    print(f"Loaded {len(utts)} utts ({total_audio_sec:.1f}s)")

    # 1. Load Qwen and FireRed zero-shot views
    with open(MBR_DIR / "fusion_summary.json", encoding="utf-8") as f:
        fs = json.load(f)

    # Discover all Qwen and FireRed files
    q_all_files = sorted(MBR_DIR.glob("hyp_qwen3_*.jsonl"))
    # Include the 5 e1b files in a1 if present in fusion_summary
    a1_dir = EXP / "a1"
    q_views_by_var: Dict[str, HypView] = {}
    for p in list(a1_dir.glob("hyp_qwen3_e1b_*.jsonl")) + list(q_all_files):
        var = p.stem.replace("hyp_qwen3_", "")
        q_views_by_var[var] = load_hyp_view(f"qwen3:{var}", var, "qwen3", p)
    # Check any other paths in fusion_summary
    for k in fs["individual_metrics"]:
        if k.startswith("qwen3:"):
            var = k.split(":", 1)[1]
            if var not in q_views_by_var:
                for cand in [MBR_DIR / f"hyp_qwen3_{var}.jsonl", a1_dir / f"hyp_qwen3_{var}.jsonl",
                             a1_dir / f"hyp_qwen3_asr_1.7b_auto_{var}.jsonl"]:
                    if cand.is_file():
                        q_views_by_var[var] = load_hyp_view(k, var, "qwen3", cand)
                        break

    fr_views_by_var: Dict[str, HypView] = {}
    for k in fs["individual_metrics"]:
        if k.startswith("firered:"):
            var = k.split(":", 1)[1]
            for cand in [MBR_DIR / f"hyp_firered_{var}.jsonl", a1_dir / f"hyp_fireredasr2_aed_{var}.jsonl",
                         a1_dir / f"hyp_fireredasr2_aed_e1gl.jsonl"]:
                if var == "e1gl_a2.00" and cand.name == "hyp_fireredasr2_aed_e1gl.jsonl" and cand.is_file():
                    fr_views_by_var[var] = load_hyp_view(k, var, "firered", cand)
                    break
                if cand.name != "hyp_fireredasr2_aed_e1gl.jsonl" and cand.is_file():
                    fr_views_by_var[var] = load_hyp_view(k, var, "firered", cand)
                    break

    print(f"Found {len(q_views_by_var)} Qwen views, {len(fr_views_by_var)} FireRed views")
    print("  Qwen vars:", sorted(q_views_by_var))
    print("  FireRed vars:", sorted(fr_views_by_var))

    fviews = [fr_views_by_var[k] for k in sorted(fr_views_by_var)]

    # Control A: Exact 5 core front-end Qwen views + 7 FireRed views (12 views)
    core5_vars = ["e1gl_a1.85", "e1gl_a1.90", "e1gl_a2.00", "e1b_a2.00", "e1b_a2.20"]
    q_core5 = [q_views_by_var[v] for v in core5_vars]
    mbr12, rov12, t12 = run_weighted_rover(uids, q_core5, fviews, fire_total=0.6)
    save_jsonl([{"id": uid, "hyp": rov12[uid]} for uid in uids], MBR_DIR / "hyp_rover_zerotrain_12v_core5.jsonl")
    sc12 = score_map(utts, rov12)
    print(f"[ROVER-12v core5] micro={sc12['micro']*100:.2f}% macro4={sc12['macro4']*100:.2f}% ({t12:.2f}s, RTF={t12/total_audio_sec:.5f})")

    # Control B: Pass-count matched 17-view Zero-Train ROVER (10 Qwen + 7 FireRed)
    q10_vars = [
        "e1gl_a1.80", "e1gl_a1.85", "e1gl_a1.90", "e1gl_a2.00", "e1gl_a2.10", "e1gl_a2.20",
        "e1b_a2.00", "e1b_a2.20", "e1initgl8_a2.00", "e1initgl4_a2.00",
    ]
    q10_vars = [v for v in q10_vars if v in q_views_by_var]
    assert len(q10_vars) == 10, q10_vars
    q_10 = [q_views_by_var[v] for v in q10_vars]
    mbr17, rov17, t17 = run_weighted_rover(uids, q_10, fviews, fire_total=0.6)
    save_jsonl([{"id": uid, "hyp": rov17[uid]} for uid in uids], MBR_DIR / "hyp_rover_zerotrain_17v_matched.jsonl")
    sc17 = score_map(utts, rov17)
    print(f"[ROVER-17v matched] micro={sc17['micro']*100:.2f}% macro4={sc17['macro4']*100:.2f}% ({t17:.2f}s, RTF={t17/total_audio_sec:.5f})")

    # Timing 27-view (or all available Qwen + 7 FireRed) ROVER alignment RTF
    q_all = [q_views_by_var[k] for k in sorted(q_views_by_var)]
    _, rov_all, t_all = run_weighted_rover(uids, q_all, fviews, fire_total=0.6)
    sc_all = score_map(utts, rov_all)
    print(f"[ROVER-{len(q_all)+len(fviews)}v full] micro={sc_all['micro']*100:.2f}% macro4={sc_all['macro4']*100:.2f}% ({t_all:.2f}s, RTF={t_all/total_audio_sec:.5f})")

    # Pseudo-pool 1: Qwen-only (no FireRed!)
    q_core_vars = [v for v in sorted(q_views_by_var) if v in (
        "e1gl_a1.75", "e1gl_a1.80", "e1gl_a1.85", "e1gl_a1.90", "e1gl_a2.00", "e1gl_a2.10", "e1gl_a2.20", "e1gl_a2.30",
        "e1initgl8_a1.85", "e1initgl8_a2.00", "e1initgl8_a2.20", "e1initgl4_a2.00", "e1initgl16_a2.00",
        "e1b_a2.00", "e1b_a2.20",
    )]
    q_core_list = [q_views_by_var[v] for v in q_core_vars]
    mbr_qo, rov_qo, t_qo = run_weighted_rover(uids, q_core_list, [], fire_total=0.0)
    pool_qo = build_pool_file(uids, q_core_list, [], mbr_qo, rov_qo, utts, fire_total=0.0)
    save_jsonl(pool_qo, MBR_DIR / "pseudo_pool_qwen_only.jsonl")
    print(f"[PseudoPool Qwen-only ({len(q_core_list)} views)] saved ({t_qo:.2f}s)")

    # Pseudo-pool 2: Light 4-view (3 Qwen + 1 FireRed -> 6x faster calibration!)
    q_l3 = [q_views_by_var[v] for v in ("e1gl_a1.90", "e1initgl8_a2.00", "e1b_a2.00")]
    f_l1 = [fr_views_by_var["e1gl_a1.90"]]
    mbr_l4, rov_l4, t_l4 = run_weighted_rover(uids, q_l3, f_l1, fire_total=0.6)
    pool_l4 = build_pool_file(uids, q_l3, f_l1, mbr_l4, rov_l4, utts, fire_total=0.6)
    save_jsonl(pool_l4, MBR_DIR / "pseudo_pool_light4.jsonl")
    sc_l4 = score_map(utts, rov_l4)
    print(f"[PseudoPool Light4] rover micro={sc_l4['micro']*100:.2f}% macro4={sc_l4['macro4']*100:.2f}% ({t_l4:.2f}s)")

    # Save ROVER control summary & exact CPU DP alignment RTFs
    save_json({
        "audio_seconds": round(total_audio_sec, 2),
        "rover_12v_core5": {"n_qwen": len(q_core5), "n_firered": len(fviews), "dp_seconds": round(t12, 3), "dp_rtf": round(t12 / total_audio_sec, 6), "metrics": sc12},
        "rover_17v_matched": {"n_qwen": len(q_10), "n_firered": len(fviews), "qwen_views": q10_vars, "dp_seconds": round(t17, 3), "dp_rtf": round(t17 / total_audio_sec, 6), "metrics": sc17},
        "rover_full": {"n_qwen": len(q_all), "n_firered": len(fviews), "dp_seconds": round(t_all, 3), "dp_rtf": round(t_all / total_audio_sec, 6), "metrics": sc_all},
        "rover_light4": {"n_qwen": 3, "n_firered": 1, "dp_seconds": round(t_l4, 3), "dp_rtf": round(t_l4 / total_audio_sec, 6), "metrics": sc_l4},
    }, EXP / "oe_rover_controls_and_timing.json")

    # 2. Corpus acoustic profile (SNR, RMS, spectral centroid, speaking rate)
    print("Profiling corpus acoustics (heliox + paired normal-air)...")
    ac_prof = profile_corpus_acoustics(utts)
    save_json(ac_prof, EXP / "oe_acoustic_profile.json")
    print("  Saved results/exp/oe_acoustic_profile.json")

    # 3. Front-end ablations (Nyquist clamp vs zero-fill, WarmGL @ 1.90, RandFGL mu=0.99 vs 0.0)
    print("Benchmarking front-end ablations...")
    fe_ab = benchmark_frontend_ablations(utts)
    save_json(fe_ab, EXP / "oe_frontend_ablation.json")
    print("  Saved results/exp/oe_frontend_ablation.json")


if __name__ == "__main__":
    main()
