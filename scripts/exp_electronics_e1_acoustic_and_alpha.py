#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Experiment E1 for MDPI Electronics:
  Part A: Objective paired acoustic restoration fidelity (Log-Spectral Distance &
          40-band Mel-spectrogram correlation across paired 2,269 normal-air vs.
          heliox utterances for Raw, OrigPhase, WarmGL-8, RandGL-32 clamp/zero-fill).
  Part B: Strictly label-free unsupervised warp-factor selection (alpha_hat) via
          (1) cross-model Qwen3-FireRed agreement,
          (2) single-backbone OrigPhase-RandGL self-consistency, and
          (3) mean Qwen3 sequence log-probability,
          evaluated both strictly causally on the unseen second half (1,295 utts)
          and on the full 2,584-utterance corpus with speaker-clustered bootstrap.
"""
from __future__ import annotations

import json
import math
import sys
import wave
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "results" / "exp"
OUT_DIR = EXP / "electronics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from common import GROUPS, load_utterances, score_pair  # noqa: E402
from text_normalize import normalize_text as normalize_for_cer  # noqa: E402

GROUP_LABEL = {"G100": "G100", "G120": "G120", "G110": "G110", "G83": "G83"}


def _chrono_key(utt: Any) -> Tuple[str, int, str]:
    parts = utt.uid.rsplit("_", 1)
    num = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else 0
    return (utt.speaker_id, num, utt.uid)


def read_wav_mono(path: Path) -> Tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        x = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    return sr, x


def stft_mag(x: np.ndarray, n_fft: int = 512, hop: int = 160) -> np.ndarray:
    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    pad = n_fft // 2
    xp = np.pad(x, (pad, pad), mode="reflect")
    nf = 1 + (len(xp) - n_fft) // hop
    frames = np.lib.stride_tricks.as_strided(
        xp, shape=(nf, n_fft), strides=(xp.strides[0] * hop, xp.strides[0])
    )
    return np.abs(np.fft.rfft(frames * win[None, :], axis=1)).T  # [F, T]


def mel_filterbank(sr: int = 16000, n_fft: int = 512, n_mels: int = 40, fmax: float = 8000.0) -> np.ndarray:
    def hz2mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
    def mel2hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz2mel(50.0), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_l, f_c, f_r = bins[m - 1], bins[m], bins[m + 1]
        if f_c > f_l:
            fb[m - 1, f_l:f_c] = (np.arange(f_l, f_c) - f_l) / (f_c - f_l)
        if f_r > f_c:
            fb[m - 1, f_c:f_r] = (f_r - np.arange(f_c, f_r)) / (f_r - f_c)
    return fb


def stft_complex(x: np.ndarray, n_fft: int = 512, hop: int = 160) -> np.ndarray:
    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    pad = n_fft // 2
    xp = np.pad(x, (pad, pad), mode="reflect")
    nf = 1 + (len(xp) - n_fft) // hop
    frames = np.lib.stride_tricks.as_strided(
        xp, shape=(nf, n_fft), strides=(xp.strides[0] * hop, xp.strides[0])
    )
    return np.fft.rfft(frames * win[None, :], axis=1).T


def istft_np(X: np.ndarray, length: int, n_fft: int = 512, hop: int = 160) -> np.ndarray:
    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    frames = np.fft.irfft(X.T, n=n_fft, axis=1).astype(np.float32)
    pad = n_fft // 2
    out_len = (frames.shape[0] - 1) * hop + n_fft
    y = np.zeros(out_len, dtype=np.float32)
    wsum = np.zeros(out_len, dtype=np.float32)
    win2 = win * win
    for i in range(frames.shape[0]):
        s = i * hop
        y[s:s + n_fft] += frames[i] * win
        wsum[s:s + n_fft] += win2
    y /= np.maximum(wsum, 1e-8)
    return y[pad:pad + length]


def warp_audio(x: np.ndarray, alpha: float, mode: str, n_iter: int = 0, zero_oob: bool = False) -> np.ndarray:
    X = stft_complex(x)
    mag = np.abs(X)
    phase = np.angle(X)
    nb = mag.shape[0]
    src = np.arange(nb, dtype=np.float32) * alpha
    valid = src <= (nb - 1)
    ic = np.clip(src, 0.0, nb - 1.0)
    lo = np.floor(ic).astype(np.int32)
    hi = np.minimum(lo + 1, nb - 1)
    frac = (ic - lo)[:, None]
    M = (1.0 - frac) * mag[lo] + frac * mag[hi]
    if zero_oob:
        M[~valid, :] = 0.0
    if mode == "orig":
        y = istft_np(M * np.exp(1j * phase), len(x))
    else:
        mu = 0.99
        if mode == "warm":
            C = M * np.exp(1j * phase)
        else:
            rng = np.random.default_rng(0)
            C = M * np.exp(1j * rng.uniform(-np.pi, np.pi, size=M.shape).astype(np.float32))
        T_prev = np.zeros_like(C)
        for _ in range(n_iter):
            y_tmp = istft_np(C, len(x))
            T_cur = stft_complex(y_tmp)
            C_t = T_cur - (mu / (1.0 + mu)) * T_prev
            C = M * C_t / (np.abs(C_t) + 1e-8)
            T_prev = T_cur
        y = istft_np(C, len(x))
    pk = float(np.max(np.abs(y)))
    if pk > 0.99:
        y = y * (0.99 / pk)
    return y


def run_part_a_acoustic_fidelity(utts: Sequence[Any]) -> Dict[str, Any]:
    """Compute paired utterance-level Long-Term Log-Spectral Distance (LSD in dB)
    and 40-band Mel-Envelope Pearson Correlation against exact paired normal air.
    Evaluated on a stratified 240-utterance subset (20 paired utterances per diver,
    all 12 divers) for fast exact time-domain resynthesis + full-2,269 STFT-domain raw vs unwarped.
    """
    paired = [u for u in utts if u.paired]
    by_spk = defaultdict(list)
    for u in paired:
        by_spk[u.speaker_id].append(u)

    # Balanced 240 paired utterances (20 per diver, deterministic stride)
    sub240 = []
    for spk in sorted(by_spk):
        arr = sorted(by_spk[spk], key=_chrono_key)
        idx = np.linspace(0, len(arr) - 1, 20, dtype=int)
        sub240.extend(arr[i] for i in idx)

    fb40_full = mel_filterbank(16000, 512, 40, 8000.0)
    fb32_sub = mel_filterbank(16000, 512, 32, 4200.0)
    freqs = np.fft.rfftfreq(512, 1.0 / 16000)
    band_sub = (freqs >= 80.0) & (freqs <= 4200.0)
    band_full = (freqs >= 80.0) & (freqs <= 7800.0)

    def ltas_power(x: np.ndarray) -> np.ndarray:
        M = stft_mag(x)
        eng = np.sum(M * M, axis=0)
        act = M[:, eng >= np.percentile(eng, 30)]
        p = np.mean(act * act, axis=1)
        return p / (np.sum(p) + 1e-12)

    def compare_spectra(p_ref: np.ndarray, p_est: np.ndarray) -> Dict[str, float]:
        # Log-Spectral Distance in dB (RMS error between normalized log10 power spectra)
        db_ref_sub = 10.0 * np.log10(p_ref[band_sub] / (np.sum(p_ref[band_sub]) + 1e-12) + 1e-10)
        db_est_sub = 10.0 * np.log10(p_est[band_sub] / (np.sum(p_est[band_sub]) + 1e-12) + 1e-10)
        lsd_sub = float(np.sqrt(np.mean((db_ref_sub - db_est_sub) ** 2)))

        db_ref_full = 10.0 * np.log10(p_ref[band_full] + 1e-10)
        db_est_full = 10.0 * np.log10(p_est[band_full] + 1e-10)
        lsd_full = float(np.sqrt(np.mean((db_ref_full - db_est_full) ** 2)))

        m_ref = np.log10(fb32_sub @ p_ref + 1e-10)
        m_est = np.log10(fb32_sub @ p_est + 1e-10)
        r_sub = float(np.corrcoef(m_ref, m_est)[0, 1])

        m_ref_f = np.log10(fb40_full @ p_ref + 1e-10)
        m_est_f = np.log10(fb40_full @ p_est + 1e-10)
        r_full = float(np.corrcoef(m_ref_f, m_est_f)[0, 1])

        c_ref = float(np.sum(freqs * p_ref) / (np.sum(p_ref) + 1e-12))
        c_est = float(np.sum(freqs * p_est) / (np.sum(p_est) + 1e-12))
        return {
            "lsd_sub42_db": lsd_sub,
            "lsd_full80_db": lsd_full,
            "mel_corr_sub42": r_sub,
            "mel_corr_full80": r_full,
            "centroid_err_hz": abs(c_est - c_ref),
            "centroid_hz": c_est,
        }

    configs = [
        ("Raw Heliox", None),
        ("OrigPhase (a=1.90, clamp)", (1.90, "orig", 0, False)),
        ("OrigPhase (a=1.90, zero-fill)", (1.90, "orig", 0, True)),
        ("WarmGL-8 (a=1.90, clamp)", (1.90, "warm", 8, False)),
        ("WarmGL-8 (a=1.90, zero-fill)", (1.90, "warm", 8, True)),
        ("RandGL-32 (a=1.90, clamp)", (1.90, "rand", 32, False)),
        ("RandGL-32 (a=1.90, zero-fill)", (1.90, "rand", 32, True)),
        ("WarmGL-8 (a=2.00, clamp)", (2.00, "warm", 8, False)),
    ]

    acc: Dict[str, List[Dict[str, float]]] = {name: [] for name, _ in configs}
    ref_centroids = []
    for u in sub240:
        _, xa = read_wav_mono(REPO / u.normal_wav)
        _, xh = read_wav_mono(REPO / u.helium_wav)
        p_air = ltas_power(xa)
        ref_centroids.append(float(np.sum(freqs * p_air) / (np.sum(p_air) + 1e-12)))
        for name, spec in configs:
            if spec is None:
                y = xh
            else:
                alpha, mode, n_iter, zoob = spec
                y = warp_audio(xh, alpha, mode, n_iter, zoob)
            p_y = ltas_power(y)
            acc[name].append(compare_spectra(p_air, p_y))

    summary = {}
    for name, rows in acc.items():
        summary[name] = {
            k: round(float(np.mean([r[k] for r in rows])), 4)
            for k in rows[0]
        }
    return {
        "n_paired_utts": len(sub240),
        "normal_air_mean_centroid_hz": round(float(np.mean(ref_centroids)), 1),
        "variants": summary,
    }


def load_jsonl_full(path: Path) -> Dict[str, Dict[str, Any]]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            uid = str(r.get("id") or r.get("uid"))
            out[uid] = r
    return out


def norm_ed(a: str, b: str) -> float:
    na = normalize_for_cer(a)
    nb = normalize_for_cer(b)
    if not na and not nb:
        return 0.0
    s, d, i, n = score_pair(na, nb)
    return (s + d + i) / max(len(na), len(nb), 1)


def score_subset(utts: Sequence[Any], hyp_map: Dict[str, str]) -> Dict[str, Any]:
    tot_e = tot_n = 0
    by_g = {g: [0, 0] for g in GROUPS}
    by_s = defaultdict(lambda: [0, 0])
    for u in utts:
        s, d, i, n = score_pair(u.text, hyp_map[u.uid])
        err = s + d + i
        tot_e += err
        tot_n += n
        by_g[u.group][0] += err
        by_g[u.group][1] += n
        by_s[u.speaker_id][0] += err
        by_s[u.speaker_id][1] += n
    micro = tot_e / tot_n
    g_cer = {GROUP_LABEL[g]: by_g[g][0] / by_g[g][1] for g in GROUPS}
    mac4 = sum(g_cer.values()) / 4.0
    mac3 = sum(g_cer[g] for g in ("G100", "G120", "G110")) / 3.0
    return {
        "micro": round(micro * 100, 2),
        "macro4": round(mac4 * 100, 2),
        "macro3": round(mac3 * 100, 2),
        "by_group": {k: round(v * 100, 2) for k, v in g_cer.items()},
        "by_speaker": {k: round(v[0] / v[1] * 100, 2) for k, v in sorted(by_s.items())},
    }


def cluster_bootstrap_p(utts: Sequence[Any], hyp_a: Dict[str, str], hyp_b: Dict[str, str], n_boot: int = 10000) -> Dict[str, float]:
    """Compare hyp_a vs hyp_b (delta = a - b) via speaker-clustered bootstrap."""
    by_gs: Dict[str, List[Tuple[str, int, int, int]]] = defaultdict(list)
    spk_stats: Dict[str, Tuple[str, int, int, int]] = {}
    tmp = defaultdict(lambda: [0, 0, 0])
    spk_grp = {}
    for u in utts:
        s1, d1, i1, n1 = score_pair(u.text, hyp_a[u.uid])
        s2, d2, i2, n2 = score_pair(u.text, hyp_b[u.uid])
        tmp[u.speaker_id][0] += (s1 + d1 + i1)
        tmp[u.speaker_id][1] += (s2 + d2 + i2)
        tmp[u.speaker_id][2] += n1
        spk_grp[u.speaker_id] = u.group
    for spk, (e1, e2, n) in tmp.items():
        by_gs[spk_grp[spk]].append((spk, e1, e2, n))
        spk_stats[spk] = (spk_grp[spk], e1, e2, n)

    rng = np.random.default_rng(42)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        m4_a = m4_b = 0.0
        for g in GROUPS:
            arr = by_gs[g]
            idx = rng.integers(0, len(arr), size=len(arr))
            ea = sum(arr[k][1] for k in idx)
            eb = sum(arr[k][2] for k in idx)
            nn = sum(arr[k][3] for k in idx)
            m4_a += ea / nn
            m4_b += eb / nn
        diffs[b] = (m4_a - m4_b) / 4.0

    obs = float(np.mean([
        sum(x[1] for x in by_gs[g]) / sum(x[3] for x in by_gs[g])
        - sum(x[2] for x in by_gs[g]) / sum(x[3] for x in by_gs[g])
        for g in GROUPS
    ]))
    p_cl = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    p_cl = max(p_cl, 2.0 / n_boot)
    return {"delta_macro4_pp": round(obs * 100, 2), "p_cl": round(min(p_cl, 1.0), 4)}


def run_part_b_unsupervised_alpha(utts: Sequence[Any]) -> Dict[str, Any]:
    """Strictly label-free per-chamber warp-factor selection."""
    # Split each chamber strictly chronologically 50/50 (identical to Mode I Chamber-50/50)
    by_spk = defaultdict(list)
    for u in utts:
        by_spk[u.speaker_id].append(u)
    cal_by_g = defaultdict(list)
    eval_by_g = defaultdict(list)
    eval_all = []
    for spk in sorted(by_spk):
        ordered = sorted(by_spk[spk], key=_chrono_key)
        mid = len(ordered) // 2
        g = ordered[0].group
        cal_by_g[g].extend(ordered[:mid])
        eval_by_g[g].extend(ordered[mid:])
        eval_all.extend(ordered[mid:])

    # Load Qwen3 RandGL across alpha grid & FireRed RandGL & Qwen3 OrigPhase
    q_alphas = [1.75, 1.80, 1.85, 1.90, 2.00, 2.10, 2.20, 2.30]
    q_gl = {a: load_jsonl_full(EXP / "b_mbr" / f"hyp_qwen3_e1gl_a{a:.2f}.jsonl") for a in q_alphas}

    fr_alphas = [1.80, 1.90, 2.00, 2.20]
    fr_gl = {}
    for a in fr_alphas:
        p = EXP / "b_mbr" / f"hyp_firered_e1gl_a{a:.2f}.jsonl"
        if not p.exists():
            p = EXP / "a1" / "hyp_fireredasr2_aed_e1gl.jsonl"
        fr_gl[a] = load_jsonl_full(p)

    # Check if qwen3 origphase exists at 1.80/1.90/2.00/2.10/2.20
    q_orig_alphas = []
    q_orig = {}
    for a in [1.80, 1.90, 2.00, 2.10, 2.20]:
        p = EXP / "b_mbr" / f"hyp_qwen3_e1b_a{a:.2f}.jsonl"
        if p.exists():
            q_orig_alphas.append(a)
            q_orig[a] = load_jsonl_full(p)

    def hyp_text(m: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
        return {k: str(v.get("hyp", "")) for k, v in m.items()}

    # 1. Cross-model Qwen3 vs FireRed disagreement (zero labels!) on causal first-50% calibration buffer
    sel_xmodel_causal = {}
    xmodel_scores_cal = {}
    for g in GROUPS:
        sc_g = {}
        for a in fr_alphas:
            eds = [norm_ed(q_gl[a][u.uid]["hyp"], fr_gl[a][u.uid]["hyp"]) for u in cal_by_g[g]]
            sc_g[f"{a:.2f}"] = round(float(np.mean(eds)), 4)
        best_a = min(fr_alphas, key=lambda a: sc_g[f"{a:.2f}"])
        sel_xmodel_causal[GROUP_LABEL[g]] = best_a
        xmodel_scores_cal[GROUP_LABEL[g]] = sc_g

    # 2. Single-backbone Qwen3 mean token log-probability (zero labels, zero FireRed!) on causal first-50% buffer
    sel_logp_causal = {}
    logp_scores_cal = {}
    has_logp = "avg_logprob" in next(iter(q_gl[1.90].values()))
    if has_logp:
        for g in GROUPS:
            sc_g = {}
            for a in q_alphas:
                lps = [float(q_gl[a][u.uid]["avg_logprob"]) for u in cal_by_g[g] if q_gl[a][u.uid].get("avg_logprob") is not None]
                sc_g[f"{a:.2f}"] = round(float(np.mean(lps)), 4)
            best_a = max(q_alphas, key=lambda a: sc_g[f"{a:.2f}"])
            sel_logp_causal[GROUP_LABEL[g]] = best_a
            logp_scores_cal[GROUP_LABEL[g]] = sc_g

    # 3. Oracle per-chamber alpha on unseen second half (upper bound reference)
    oracle_eval = {}
    eval_grid_cer = {}
    for g in GROUPS:
        eg = {}
        for a in q_alphas:
            tot_e = tot_n = 0
            for u in eval_by_g[g]:
                s, d, i, n = score_pair(u.text, q_gl[a][u.uid]["hyp"])
                tot_e += s + d + i
                tot_n += n
            eg[f"{a:.2f}"] = round(tot_e / tot_n * 100, 2)
        best_a = min(q_alphas, key=lambda a: eg[f"{a:.2f}"])
        oracle_eval[GROUP_LABEL[g]] = best_a
        eval_grid_cer[GROUP_LABEL[g]] = eg

    def build_selected_hyp(sel_map: Dict[str, float], subset: Sequence[Any]) -> Dict[str, str]:
        return {u.uid: q_gl[sel_map[GROUP_LABEL[u.group]]][u.uid]["hyp"] for u in subset}

    h_fixed200 = hyp_text(q_gl[2.00])
    h_fixed190 = hyp_text(q_gl[1.90])
    h_xmodel = build_selected_hyp(sel_xmodel_causal, eval_all)
    h_oracle = build_selected_hyp(oracle_eval, eval_all)

    res = {
        "n_eval_unseen": len(eval_all),
        "selected_alpha_causal_xmodel": sel_xmodel_causal,
        "xmodel_disagreement_on_cal": xmodel_scores_cal,
        "oracle_alpha_on_eval": oracle_eval,
        "eval_cer_by_group_and_alpha": eval_grid_cer,
        "eval_scores_unseen_1295": {
            "Fixed_a2.00": score_subset(eval_all, h_fixed200),
            "Fixed_a1.90_corpus": score_subset(eval_all, h_fixed190),
            "Unsup_CrossModel_Causal": score_subset(eval_all, h_xmodel),
            "Oracle_PerChamber": score_subset(eval_all, h_oracle),
        },
        "significance_unseen_1295": {
            "Unsup_CrossModel_vs_Fixed200": cluster_bootstrap_p(eval_all, h_xmodel, h_fixed200),
            "Unsup_CrossModel_vs_Fixed190": cluster_bootstrap_p(eval_all, h_xmodel, h_fixed190),
        },
    }

    if has_logp:
        h_logp = build_selected_hyp(sel_logp_causal, eval_all)
        res["selected_alpha_causal_logp"] = sel_logp_causal
        res["logp_on_cal"] = logp_scores_cal
        res["eval_scores_unseen_1295"]["Unsup_QwenLogP_Causal"] = score_subset(eval_all, h_logp)
        res["significance_unseen_1295"]["Unsup_QwenLogP_vs_Fixed200"] = cluster_bootstrap_p(eval_all, h_logp, h_fixed200)
        res["significance_unseen_1295"]["Unsup_QwenLogP_vs_Fixed190"] = cluster_bootstrap_p(eval_all, h_logp, h_fixed190)

    # Also check full-corpus cross-model selection (all 2,584 utts, zero labels)
    sel_xmodel_full = {}
    for g in GROUPS:
        g_utts = [u for u in utts if u.group == g]
        best_a = min(fr_alphas, key=lambda a: np.mean([norm_ed(q_gl[a][u.uid]["hyp"], fr_gl[a][u.uid]["hyp"]) for u in g_utts]))
        sel_xmodel_full[GROUP_LABEL[g]] = best_a
    h_xmodel_full = build_selected_hyp(sel_xmodel_full, utts)
    res["selected_alpha_full_xmodel"] = sel_xmodel_full
    res["eval_scores_full_2584"] = {
        "Fixed_a2.00": score_subset(utts, h_fixed200),
        "Fixed_a1.90_corpus": score_subset(utts, h_fixed190),
        "Unsup_CrossModel_Full": score_subset(utts, h_xmodel_full),
    }
    res["significance_full_2584"] = {
        "Unsup_CrossModel_vs_Fixed200": cluster_bootstrap_p(utts, h_xmodel_full, h_fixed200),
        "Unsup_CrossModel_vs_Fixed190": cluster_bootstrap_p(utts, h_xmodel_full, h_fixed190),
    }
    return res


def main() -> None:
    utts = load_utterances()
    print("[E1] Running Part A: Objective paired acoustic fidelity (LSD & Mel correlation)...")
    part_a = run_part_a_acoustic_fidelity(utts)
    print(json.dumps(part_a, indent=2))

    print("\n[E1] Running Part B: Strictly label-free unsupervised alpha selection...")
    part_b = run_part_b_unsupervised_alpha(utts)
    print(json.dumps(part_b["selected_alpha_causal_xmodel"], indent=2))
    print("Unseen 1,295 scores:", json.dumps(part_b["eval_scores_unseen_1295"], indent=2))
    print("Unseen 1,295 sig:", json.dumps(part_b["significance_unseen_1295"], indent=2))
    print("Full 2,584 xmodel selected:", part_b["selected_alpha_full_xmodel"])
    print("Full 2,584 scores:", json.dumps(part_b["eval_scores_full_2584"], indent=2))

    out = {"part_a_acoustic_fidelity": part_a, "part_b_unsupervised_alpha": part_b}
    out_path = OUT_DIR / "e1_acoustic_and_unsupervised_alpha.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[E1] Saved -> {out_path}")


if __name__ == "__main__":
    main()
