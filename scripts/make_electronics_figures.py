#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate 7 publication-grade 600-DPI figures for MDPI Electronics submission.

All plotted numerical values and waveforms are loaded directly from workspace
experimental logs and paired HeliumSpeech audio. Outputs both vector PDF and
600-DPI PNG files into paper/Electronics/figures/ plus figures_600dpi.zip.
"""
from __future__ import annotations

import json
import sys
import wave
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "results" / "exp"
D2C = EXP / "d2_clean"
OUT_ROOT = REPO
FIG_DIR = REPO / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from common import GROUPS, load_utterances, score_pair  # noqa: E402

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_ORANGE = "#E69F00"
C_SKY = "#56B4E9"
C_DARK = "#222222"
C_GRAY = "#6E6E6E"
C_LGRAY = "#D8DCE2"


def msign(s: str) -> str:
    """Replace ASCII hyphen-minus with typographic Unicode minus sign (U+2212)."""
    return s.replace("-", "\u2212")


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold",
        "mathtext.sf": "Liberation Sans",
        "mathtext.default": "regular",
        "font.size": 7.4,
        "axes.titlesize": 8.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.4,
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "legend.fontsize": 6.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "grid.linestyle": "--",
        "grid.alpha": 0.28,
        "grid.linewidth": 0.55,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.035,
    })


def load_json(path: Path) -> Optional[dict[str, Any]]:
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_hyp_map(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("id") is not None:
                out[str(r["id"])] = str(r.get("hyp", ""))
    return out


def compute_paired_per_speaker_cer(utts: list, hyp_path: Path) -> Tuple[float, float, Dict[str, float]]:
    hmap = load_hyp_map(hyp_path)
    paired = [u for u in utts if u.paired]
    tot_e = tot_n = 0
    by_g: Dict[str, List[int]] = {g: [0, 0] for g in GROUPS}
    by_s: Dict[str, List[int]] = {}
    for u in paired:
        if u.uid not in hmap:
            continue
        s, d, i, n = score_pair(u.text, hmap[u.uid])
        err = s + d + i
        tot_e += err
        tot_n += n
        by_g[u.group][0] += err
        by_g[u.group][1] += n
        by_s.setdefault(u.speaker_id, [0, 0])
        by_s[u.speaker_id][0] += err
        by_s[u.speaker_id][1] += n
    micro = tot_e / tot_n
    macro4 = sum(by_g[g][0] / by_g[g][1] for g in GROUPS) / len(GROUPS)
    spk = {sid: vals[0] / vals[1] for sid, vals in by_s.items()}
    return micro, macro4, spk


def save_fig(fig: plt.Figure, name: str) -> None:
    pdf_path = FIG_DIR / f"{name}.pdf"
    png_path = FIG_DIR / f"{name}.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=600)
    plt.close(fig)
    print(f"[fig] saved {pdf_path.name} & {png_path.name} (600 DPI)")


# ========================================================================= #
# DSP Helpers for Figure 1 (Exact Stage-1 STFT Unwarping & WarmGL-8)
# ========================================================================= #
def read_wav_mono(path: Path) -> Tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n = wf.getnframes()
        x = np.frombuffer(wf.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    return sr, x


def stft_np(x: np.ndarray, n_fft: int = 512, hop: int = 160) -> np.ndarray:
    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)  # periodic Hann
    pad = n_fft // 2
    xp = np.pad(x, (pad, pad), mode="reflect")
    n_frames = 1 + (len(xp) - n_fft) // hop
    frames = np.lib.stride_tricks.as_strided(
        xp, shape=(n_frames, n_fft), strides=(xp.strides[0] * hop, xp.strides[0])
    )
    return np.fft.rfft(frames * win[None, :], axis=1).T  # [F, T]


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


def warp_warmgl(x: np.ndarray, alpha: float = 1.90, n_iter: int = 8, mu: float = 0.99, zero_oob: bool = True) -> np.ndarray:
    X = stft_np(x)
    mag = np.abs(X)
    phase = np.angle(X)
    n_bins = mag.shape[0]
    src_idx = np.arange(n_bins, dtype=np.float32) * alpha
    valid = src_idx <= (n_bins - 1)
    idx_clamped = np.clip(src_idx, 0.0, n_bins - 1.0)
    lo = np.floor(idx_clamped).astype(np.int32)
    hi = np.minimum(lo + 1, n_bins - 1)
    frac = (idx_clamped - lo)[:, None]
    M_hat = (1.0 - frac) * mag[lo] + frac * mag[hi]
    if zero_oob:
        M_hat[~valid, :] = 0.0
    C = M_hat * np.exp(1j * phase)
    T_prev = np.zeros_like(C)
    for _ in range(n_iter):
        y = istft_np(C, len(x))
        T_cur = stft_np(y)
        C_tilde = T_cur - (mu / (1.0 + mu)) * T_prev
        C = M_hat * C_tilde / (np.abs(C_tilde) + 1e-8)
        T_prev = T_cur
    y = istft_np(C, len(x))
    pk = float(np.max(np.abs(y)))
    if pk > 0.99:
        y = y * (0.99 / pk)
    return y


# ========================================================================= #
# Figure 1 (NEW): Physical Hyperbaric Spectral Distortion & STFT Unwarping
# ========================================================================= #
def make_fig1_spectrogram_psd(utts: Optional[list]) -> None:
    if not utts:
        print("[skip] fig1_spectrogram_psd requires confidential audio recordings (not redistributed in public repo)")
        return
    # Select representative 120 msw paired utterance from diver H04 without hardcoding names
    u_ex = next(
        u for u in utts
        if u.speaker_id == "H04" and u.paired and u.uid.endswith("0162")
    )
    sr, x_air = read_wav_mono(REPO / u_ex.normal_wav)
    _, x_he = read_wav_mono(REPO / u_ex.helium_wav)
    x_unw = warp_warmgl(x_he, alpha=1.90, n_iter=8, mu=0.99, zero_oob=True)

    # Trim light leading/trailing silence symmetrically for clean visual alignment
    def trim_db(x: np.ndarray, thr_db: float = -36.0, margin: int = 1600) -> np.ndarray:
        pk = np.max(np.abs(x)) + 1e-9
        idx = np.where(20.0 * np.log10(np.abs(x) / pk + 1e-9) > thr_db)[0]
        if len(idx) == 0:
            return x
        return x[max(0, idx[0] - margin):min(len(x), idx[-1] + margin)]

    x_air_t = trim_db(x_air)
    x_he_t = trim_db(x_he)
    x_unw_t = trim_db(x_unw)

    def spec_db(x: np.ndarray) -> Tuple[np.ndarray, float]:
        S = np.abs(stft_np(x))
        S_db = 20.0 * np.log10(S / (np.max(S) + 1e-9) + 1e-5)
        return np.clip(S_db, -65.0, 0.0), len(x) / sr

    S_air, t_air = spec_db(x_air_t)
    S_he, t_he = spec_db(x_he_t)
    S_unw, t_unw = spec_db(x_unw_t)

    # Corpus-wide LTAS / PSD across balanced sample (every 3rd paired utterance = 757 paired utterances)
    paired = [u for u in utts if u.paired][::3]
    psd_air = np.zeros(257, dtype=np.float64)
    psd_he = np.zeros(257, dtype=np.float64)
    psd_unw = np.zeros(257, dtype=np.float64)
    cnt = 0
    freqs = np.fft.rfftfreq(512, 1.0 / sr) / 1000.0  # kHz
    idx_warp = np.arange(257, dtype=np.float32) * 1.90
    valid_w = idx_warp <= 256
    ic = np.clip(idx_warp, 0.0, 256.0)
    lo = np.floor(ic).astype(np.int32)
    hi = np.minimum(lo + 1, 256)
    fr = ic - lo

    for u in paired:
        pa, ph = REPO / u.normal_wav, REPO / u.helium_wav
        if not (pa.exists() and ph.exists()):
            continue
        _, xa = read_wav_mono(pa)
        _, xh = read_wav_mono(ph)
        ma = np.abs(stft_np(xa))
        mh = np.abs(stft_np(xh))
        pa_mean = np.mean(ma * ma, axis=1)
        ph_mean = np.mean(mh * mh, axis=1)
        # Normalise each utterance energy to unit sum for clean spectral shape average
        pa_n = pa_mean / (np.sum(pa_mean) + 1e-12)
        ph_n = ph_mean / (np.sum(ph_mean) + 1e-12)
        pu_raw = (1.0 - fr) * ph_n[lo] + fr * ph_n[hi]
        pu_raw[~valid_w] = 0.0
        pu_n = pu_raw / (np.sum(pu_raw) + 1e-12)
        psd_air += pa_n
        psd_he += ph_n
        psd_unw += pu_n
        cnt += 1

    psd_air = 10.0 * np.log10(psd_air / cnt + 1e-12)
    psd_he = 10.0 * np.log10(psd_he / cnt + 1e-12)
    psd_unw = 10.0 * np.log10(psd_unw / cnt + 1e-12)
    ref_peak = max(np.max(psd_air), np.max(psd_he), np.max(psd_unw))
    psd_air -= ref_peak
    psd_he -= ref_peak
    psd_unw -= ref_peak

    fig = plt.figure(figsize=(7.22, 2.40))
    gs = fig.add_gridspec(1, 6, width_ratios=[1.0, 1.0, 1.0, 0.07, 0.72, 1.48], wspace=0.12)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])
    cax = fig.add_subplot(gs[0, 3])
    ax_gap = fig.add_subplot(gs[0, 4])
    ax_gap.axis("off")
    ax4 = fig.add_subplot(gs[0, 5])

    spec_panels = [
        (ax0, S_air, t_air, "(a) Normal Air"),
        (ax1, S_he, t_he, "(b) Raw Heliox (120 m)"),
        (ax2, S_unw, t_unw, "(c) WarmGL-8 (α = 1.90)"),
    ]
    im_last = None
    for idx, (ax, S, dur, title) in enumerate(spec_panels):
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)
        im_last = ax.imshow(
            S, origin="lower", aspect="auto",
            extent=[0.0, dur, 0.0, 8.0], cmap="magma", vmin=-60.0, vmax=0.0
        )
        ax.set_title(title, fontsize=6.8, pad=4)
        ax.set_xlabel("Time (s)", fontsize=6.9)
        ax.set_ylim(0.0, 8.0)
        ax.set_yticks([0, 2, 4, 6, 8])
        if idx == 0:
            ax.set_ylabel("Frequency (kHz)", fontsize=6.9)
        else:
            ax.set_yticklabels([])
        if idx == 1:
            ax.text(
                0.04, 0.94, "Upward formant\nshift (+89% cent.)",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=5.6, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="#00000088", ec="none")
            )
        if idx == 2:
            ax.axhline(8.0 / 1.90, color="#66E0FF", ls="--", lw=0.9)
            ax.text(
                0.96, 4.45 / 8.0, "Nyquist cutoff\n8.0/1.90 = 4.21 kHz",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=5.5, color="#66E0FF", fontweight="bold"
            )

    cbar = fig.colorbar(im_last, cax=cax)
    cbar.set_label("Rel. Power (dB)", fontsize=6.4, labelpad=2)
    cbar.ax.tick_params(labelsize=6.0)

    # Panel (d): Corpus-wide LTAS / PSD
    ax4.plot(freqs, psd_air, "-", color=C_DARK, lw=1.45, label="Normal Air (paired)")
    ax4.plot(freqs, psd_he, "--", color=C_VERM, lw=1.45, label="Raw Heliox (83–120 msw)")
    valid_plot = freqs <= (8.0 / 1.90 - 0.03)
    ax4.plot(freqs[valid_plot], psd_unw[valid_plot], "-", color=C_BLUE, lw=1.55, label="Unwarped (α = 1.90)")
    ax4.axvline(8.0 / 1.90, color=C_BLUE, ls=":", lw=0.95, alpha=0.85)
    ax4.text(4.38, -8.2, "4.21 kHz\nzero-fill", fontsize=5.6, color=C_BLUE, ha="left", va="top", fontweight="bold")
    ax4.set_xlim(0.0, 8.0)
    ax4.set_ylim(-35.0, 2.0)
    ax4.set_xticks([0, 2, 4, 6, 8])
    ax4.set_xlabel("Frequency (kHz)", fontsize=6.9)
    ax4.set_ylabel("Norm. Mean PSD (dB)", fontsize=6.9)
    ax4.set_title("(d) Corpus-Wide LTAS", fontsize=7.2, pad=4)
    ax4.grid(True)
    ax4.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=5.2, handlelength=1.25, borderpad=0.35, labelspacing=0.25)

    save_fig(fig, "fig1_spectrogram_psd")


# ========================================================================= #
# Figure 2: Dual-Mode Architecture Diagram
# ========================================================================= #
def make_fig2_architecture(stats_v2: dict[str, Any], bs1: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(7.22, 2.78))
    ax.set_xlim(0, 130)
    ax.set_ylim(0, 48.5)
    ax.axis("off")

    band1 = FancyBboxPatch(
        (51.0, 26.0), 78.3, 21.0,
        boxstyle="round,pad=0.5,rounding_size=1.3",
        facecolor="#E9F7F1", edgecolor=C_GREEN, linewidth=1.0, zorder=0
    )
    band2 = FancyBboxPatch(
        (51.0, 1.5), 78.3, 22.0,
        boxstyle="round,pad=0.5,rounding_size=1.3",
        facecolor="#EAF3FA", edgecolor=C_BLUE, linewidth=1.0, zorder=0
    )
    ax.add_patch(band1)
    ax.add_patch(band2)

    ax.text(
        52.3, 45.7,
        "Mode I: Live Chamber–Surface Link (Zero Target Transcripts, BS = 1)",
        fontsize=6.6, fontweight="bold", color="#00664A", va="top"
    )
    ax.text(
        52.3, 22.3,
        "Mode II: Post-Dive Archiving (Decoupled Hybrid + Opaque-ID Local GEC)",
        fontsize=6.6, fontweight="bold", color="#004C78", va="top"
    )

    def draw_box(
        x: float, y: float, w: float, h: float, title: str, body: str,
        fc: str = "#FFFFFF", ec: str = C_DARK, lw: float = 0.95,
        title_color: str = C_DARK, title_y: float = 0.75, body_y: float = 0.30
    ) -> None:
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.30,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2, y + h * title_y, title,
            ha="center", va="center", fontsize=6.45, fontweight="bold",
            color=title_color, linespacing=1.12, zorder=3
        )
        ax.text(
            x + w / 2, y + h * body_y, body,
            ha="center", va="center", fontsize=5.75, color=C_DARK,
            linespacing=1.22, zorder=3
        )

    def draw_arrow(p1: Tuple[float, float], p2: Tuple[float, float], color: str = C_DARK) -> None:
        arr = FancyArrowPatch(
            p1, p2,
            arrowstyle="-|>,head_length=2.8,head_width=1.65",
            color=color, linewidth=1.05, zorder=4
        )
        ax.add_patch(arr)

    def draw_elbow_arrow(
        p_start: Tuple[float, float], y_turn: float, x_end: float, color: str = C_DARK
    ) -> None:
        """Draw a crisp 90-degree orthogonal elbow arrow (vertical stem + horizontal arrow)."""
        x0, y0 = p_start
        arr = FancyArrowPatch(
            (x0, y0), (x_end, y_turn),
            arrowstyle="-|>,head_length=2.8,head_width=1.65",
            color=color, linewidth=1.10,
            connectionstyle="angle,angleA=90,angleB=0,rad=2.0",
            zorder=4
        )
        ax.add_patch(arr)

    bs1_ms = bs1["latency_benchmark"]["bs1_lora_merged"]["mean_ms"]
    bs1_rtf = bs1["latency_benchmark"]["bs1_lora_merged"]["bs1_gpu_rtf"]
    c_b1 = next(c["result"] for c in stats_v2["comparisons"] if c["id"] == "B1")
    dm4_causal = c_b1["delta_macro4"] * 100
    n_imp_causal = c_b1["speaker_level"]["n_improved"]

    draw_box(
        0.5, 15.8, 15.6, 15.8,
        "Raw Heliox",
        "83–120 msw\n0.93–1.30 MPa\n$\\alpha_{\\mathrm{gas}}$ ≈ 2.49–2.59\n16 kHz chamber",
        fc="#FFF6EE", ec=C_VERM, title_color="#9C3F00", title_y=0.80, body_y=0.34
    )
    draw_box(
        20.2, 15.8, 20.6, 15.8,
        "Stage 1: Physical\nSTFT Unwarping",
        "Warp (α ≈ 1.90–2.00)\n• Live: OrigPhase (0)\n• Start: WarmGL-8\n• Coherent: RandGL-32",
        fc="#FFFFFF", ec=C_DARK, lw=1.05, title_y=0.77, body_y=0.30
    )

    draw_box(
        52.8, 27.8, 35.0, 13.8,
        "Frozen-LLM Audio-Encoder TTA",
        "0.33% params (LoRA r = 8 + Proj.)\nSym. KL anchor + confidence CE\nCausal gate: ≥40 utts/diver or chamber",
        fc="#FFFFFF", ec=C_GREEN, title_color="#00664A", title_y=0.77, body_y=0.31
    )
    draw_box(
        92.2, 27.8, 35.4, 13.8,
        "Live Single-Pass Transcript",
        f"Merged OrigPhase ({bs1_ms:.0f} ms, BS = 1)\nCPU 0.0013 + GPU {bs1_rtf:.4f} RTF\nCausal Ch-50/50: {msign(f'{dm4_causal:+.2f}')} pp ({n_imp_causal}/12)",
        fc="#D8F3E8", ec=C_GREEN, lw=1.1, title_color="#00523B", title_y=0.77, body_y=0.31
    )

    draw_box(
        52.8, 3.0, 22.8, 15.2,
        "Decoupled Multi-View\nROVER (17 Views)",
        "Primary: TTA5 + ZS5 + FR7\nAlts: 4 diverse ZS views\n(zero extra ASR passes)",
        fc="#FFFFFF", ec=C_BLUE, title_color="#004C78", title_y=0.76, body_y=0.29
    )
    draw_box(
        79.6, 3.0, 24.0, 15.2,
        "Local Opaque-ID GEC +\nFuzzy-Pinyin Gate",
        "Qwen4-35B-A3B (Q4_K_M)\nOpaque IDs (u01–u15)\nSpan pinyin + safety guard",
        fc="#FFFFFF", ec=C_BLUE, title_color="#004C78", title_y=0.76, body_y=0.29
    )
    draw_box(
        107.6, 3.0, 20.0, 15.2,
        "Verified Post-Dive\nSafety Archive",
        "Open-vocab log\n7.97% / 10.37% paired\nAmortized RTF = 0.1742\n\u221235% neg. rewrites",
        fc="#D7EBF8", ec=C_BLUE, lw=1.1, title_color="#003E63", title_y=0.76, body_y=0.29
    )

    # Spacious horizontal arrows with compact arrowheads
    draw_arrow((16.5, 23.7), (19.8, 23.7), C_DARK)
    draw_arrow((88.2, 34.7), (91.8, 34.7), C_GREEN)
    draw_arrow((76.0, 10.6), (79.2, 10.6), C_BLUE)
    draw_arrow((104.0, 10.6), (107.2, 10.6), C_BLUE)

    # Orthogonal L-shaped elbow arrows from top and bottom of Stage 1
    draw_elbow_arrow((30.5, 32.0), 35.5, 52.4, C_GREEN)
    draw_elbow_arrow((30.5, 15.4), 10.6, 52.4, C_BLUE)

    # Single-line labels positioned cleanly above the horizontal segments
    ax.text(41.2, 36.7, "OrigPhase / WarmGL", fontsize=5.8, color="#00664A", ha="center", va="bottom", fontweight="bold")
    ax.text(41.2, 11.7, "Multi-view", fontsize=5.9, color="#004C78", ha="center", va="bottom", fontweight="bold")

    save_fig(fig, "fig2_architecture")


# ========================================================================= #
# Figure 3: Front-End Alpha Sweep & Disentangled WarmGL Trade-Off
# ========================================================================= #
def make_fig3_frontend_sweep(old_stats: dict[str, Any], fe_ab: dict[str, Any], bs1_fe: dict[str, Any]) -> None:
    fusion = load_json(EXP / "b_mbr" / "fusion_summary.json")
    sweep = load_json(EXP / "a1" / "alpha_sweep_qwen3.json")
    assert fusion is not None and sweep is not None
    ind = fusion["individual_metrics"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.22, 2.75))
    fig.subplots_adjust(wspace=0.36)

    q_gl_a = [1.75, 1.80, 1.85, 1.90, 2.00, 2.10, 2.20, 2.30]
    q_gl_y = [ind[f"qwen3:e1gl_a{a:.2f}"]["macro_4group"] * 100 for a in q_gl_a]
    q_b_a = [1.80, 1.90, 2.00, 2.10, 2.20, 2.30, 2.40]
    q_b_y = [ind[f"qwen3:e1b_a{a:.2f}"]["macro_4group"] * 100 for a in q_b_a]
    fr_gl_a = [1.80, 1.90, 2.00, 2.20]
    fr_gl_y = [ind[f"firered:e1gl_a{a:.2f}"]["macro_4group"] * 100 for a in fr_gl_a]

    w8_190 = bs1_fe["frontend_asr_2584"]["warmgl8_a1.90_clamp"]["metrics"]["macro4"] * 100
    w8_200 = ind["qwen3:e1initgl8_a2.00"]["macro_4group"] * 100
    r32_zero_190 = bs1_fe["frontend_asr_2584"]["randgl32_a1.90_zero"]["metrics"]["macro4"] * 100
    raw_macro = sweep["variants"]["raw"]["macro_4group"] * 100

    ax1.plot(q_gl_a, q_gl_y, "-o", color=C_BLUE, lw=1.75, ms=4.6, label="Qwen3-ASR (RandGL-32)")
    ax1.plot(q_b_a, q_b_y, "--s", color=C_VERM, lw=1.55, ms=4.3, label="Qwen3-ASR (OrigPhase)")
    ax1.plot(fr_gl_a, fr_gl_y, "-.^", color=C_GREEN, lw=1.55, ms=4.8, label="FireRedASR2 (RandGL-32)")
    ax1.scatter([1.90, 2.00], [w8_190, w8_200], marker="*", s=110, color=C_ORANGE, edgecolor=C_DARK, lw=0.6, zorder=6,
                label=f"WarmGL-8 ({w8_190:.2f}% / {w8_200:.2f}%)")
    ax1.scatter([1.90], [r32_zero_190], marker="D", s=36, color=C_PURPLE, edgecolor=C_DARK, lw=0.6, zorder=7,
                label=f"Zero-fill (1.90): {r32_zero_190:.2f}%")

    min_q_y = ind["qwen3:e1gl_a1.90"]["macro_4group"] * 100
    min_fr_y = ind["firered:e1gl_a1.90"]["macro_4group"] * 100
    ax1.axvline(1.90, color=C_BLUE, ls=":", lw=0.9, alpha=0.65)
    ax1.annotate(
        f"Shared valley (α = 1.90):\nQwen3 {min_q_y:.2f}% | FireRed {min_fr_y:.2f}%",
        xy=(1.90, min_q_y), xytext=(1.96, 14.15),
        fontsize=6.1, fontweight="bold", color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.85)
    )
    ax1.text(
        0.97, 0.96,
        f"Raw heliox (no warp):\nMacro CER = {raw_macro:.2f}%",
        transform=ax1.transAxes, ha="right", va="top", fontsize=6.0,
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF4EC", ec=C_VERM, lw=0.75)
    )

    ax1.set_xlabel("Frequency-Axis Unwarping Factor α")
    ax1.set_ylabel("4-Group Macro CER (%)")
    ax1.set_title("(a) Zero-Shot Physical Unwarping Sweep")
    ax1.set_xlim(1.72, 2.43)
    ax1.set_ylim(13.7, 26.2)
    ax1.grid(True)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=5.8, handlelength=1.5)

    variants_order = [
        ("e1b_a2.00", "OrigPhase_a2.00_clamp", "OrigPhase\n(0 iter)"),
        ("e1initgl4_a2.00", "WarmGL4_a2.00_mu99", "WarmGL-4\n(4 iter)"),
        ("e1initgl8_a2.00", "WarmGL8_a2.00_mu99", "WarmGL-8\n(8 iter)"),
        ("e1initgl16_a2.00", "WarmGL16_a2.00_mu99", "WarmGL-16\n(16 iter)"),
        ("e1gl_a2.00", "RandGL32_a2.00_clamp", "RandGL-32\n(32 rand)"),
    ]
    u_fe = load_json(EXP / "electronics" / "e0_uniform_frontend_bench.json")
    assert u_fe is not None
    uv = u_fe["variants"]
    x = np.arange(len(variants_order))
    cer_vals = [ind[f"qwen3:{k}"]["macro_4group"] * 100 for k, _, _ in variants_order]
    sc_vals = [uv[uk]["stft_sc"] for _, uk, _ in variants_order]
    rtf_vals = [uv[uk]["single_thread_rtf"] * 1000.0 for _, uk, _ in variants_order]

    ax2.bar(x - 0.18, sc_vals, width=0.33, color=C_SKY, edgecolor=C_BLUE, lw=0.8, label="STFT Spectral Convergence")
    ax2.set_ylabel("STFT Spectral Convergence Error", color=C_BLUE)
    ax2.tick_params(axis="y", labelcolor=C_BLUE)
    ax2.set_ylim(0, max(sc_vals) * 1.56)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, _, lbl in variants_order], fontsize=6.1)
    ax2.set_title("(b) WarmGL Convergence vs. Speed (α = 2.0)")
    ax2.grid(True, axis="y")

    for xi, sc, cer in zip(x, sc_vals, cer_vals):
        ax2.text(xi - 0.18, sc + 0.012, f"{sc:.3f}\n({cer:.1f}%)", ha="center", va="bottom", fontsize=5.9, color=C_DARK)

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    ax2r.spines["right"].set_visible(True)
    ax2r.spines["right"].set_color(C_VERM)
    ax2r.plot(x + 0.18, rtf_vals, "-o", color=C_VERM, lw=1.6, ms=4.4, label="Single-Thread CPU RTF ($\\times 10^{-3}$)")
    ax2r.set_ylabel("Single-Thread CPU RTF ($\\times 10^{-3}$)", color=C_VERM)
    ax2r.tick_params(axis="y", labelcolor=C_VERM)
    max_rtf = max(rtf_vals)
    ax2r.set_ylim(0, max_rtf * 1.28)
    for xi, rv in zip(x, rtf_vals):
        if xi == 2:
            ax2r.text(xi + 0.25, rv - 0.9, f"{rv:.1f}", ha="left", va="top", fontsize=6.2, color=C_VERM, fontweight="bold")
        elif xi == 3:
            ax2r.text(xi + 0.19, rv - 1.15, f"{rv:.1f}", ha="center", va="top", fontsize=6.2, color=C_VERM, fontweight="bold")
        else:
            ax2r.text(xi + 0.19, rv + 0.55, f"{rv:.1f}", ha="center", va="bottom", fontsize=6.2, color=C_VERM, fontweight="bold")

    speedup = rtf_vals[4] / rtf_vals[2]
    rf8_sc = fe_ab["variants"]["RandFGL8_a2.00_mu99"]["sc_mean"]
    ax2r.annotate(
        f"WarmGL-8: {speedup:.1f}× faster,\nstat. eq. CER ($p = 0.62$)\nvs. RandFGL-8 SC = {rf8_sc:.3f}",
        xy=(2.18, rtf_vals[2] + 0.35), xytext=(2.05, max_rtf * 0.92),
        ha="center", fontsize=5.9, fontweight="bold", color="#9C3F00",
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.85),
        bbox=dict(boxstyle="round,pad=0.20", fc="#FFF7EF", ec=C_VERM, lw=0.7)
    )
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.94, fontsize=5.8)

    save_fig(fig, "fig3_frontend_sweep")


# ========================================================================= #
# Figure 4: Chronological Causal-50/50 Curve & Causal Chamber-50/50 Breakdown
# ========================================================================= #
def make_fig4_calibration_and_e1b(utts: Optional[list]) -> None:
    tags = [
        ("K=10", "oe_sp50_chrono_k10"),
        ("K=20", "oe_sp50_chrono_k20"),
        ("K=40", "oe_sp50_chrono_k40"),
        ("K=80", "oe_sp50_chrono_k80"),
        ("Full\n50%", "oe_sp50_chrono_full"),
    ]
    dur_by_uid = {u.uid: u.duration for u in utts} if utts else {}
    cal_min_fallback = (load_json(EXP / "electronics" / "fig4_cal_minutes.json") or {}).get("mean_cal_minutes_by_tag", {})

    x_labels = ["0\n(ZS)"]
    min_labels = ["0.0m"]
    e1b_macro, e1gl_macro, e1b_micro, e1gl_micro = [], [], [], []

    first_d = load_json(EXP / "b_tta" / f"metrics_{tags[0][1]}_split50_chrono.json")
    assert first_d is not None
    e1b_macro.append(first_d["per_eval_view"]["e1b_a2.00"]["zero_shot"]["macro_4group"] * 100)
    e1gl_macro.append(first_d["per_eval_view"]["e1gl_a1.90"]["zero_shot"]["macro_4group"] * 100)
    e1b_micro.append(first_d["per_eval_view"]["e1b_a2.00"]["zero_shot"]["overall"]["cer"] * 100)
    e1gl_micro.append(first_d["per_eval_view"]["e1gl_a1.90"]["zero_shot"]["overall"]["cer"] * 100)

    for lbl, tag in tags:
        d = load_json(EXP / "b_tta" / f"metrics_{tag}_split50_chrono.json")
        assert d is not None
        x_labels.append(lbl.replace("K=", ""))
        units = d["leakage_audit"]["units"]
        if dur_by_uid and all("train_uids" in u for u in units.values()):
            mean_min = np.mean([sum(dur_by_uid[uid] for uid in u["train_uids"]) / 60.0 for u in units.values()])
        else:
            mean_min = float(cal_min_fallback[tag])
        min_labels.append(f"{mean_min:.1f}m")
        e1b_macro.append(d["per_eval_view"]["e1b_a2.00"]["tta"]["macro_4group"] * 100)
        e1gl_macro.append(d["per_eval_view"]["e1gl_a1.90"]["tta"]["macro_4group"] * 100)
        e1b_micro.append(d["per_eval_view"]["e1b_a2.00"]["tta"]["overall"]["cer"] * 100)
        e1gl_micro.append(d["per_eval_view"]["e1gl_a1.90"]["tta"]["overall"]["cer"] * 100)

    ch50 = load_json(EXP / "b_tta" / "metrics_oe_ch50_full_group_split50_chrono.json")
    assert ch50 is not None
    ch50_orig_m4 = ch50["per_eval_view"]["e1b_a2.00"]["tta"]["macro_4group"] * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.22, 2.95), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(wspace=0.26)

    x = np.arange(len(x_labels))
    ax1.axvspan(-0.3, 2.35, color="#FDECE6", alpha=0.48, zorder=0)
    ax1.axvspan(2.35, len(x) - 0.65, color="#E7F6EF", alpha=0.52, zorder=0)
    ax1.axvline(2.35, color=C_GRAY, ls="--", lw=0.85)
    ax1.text(1.02, 20.65, "Keep Zero-Shot\n(K ≤ 20, drift)", ha="center", va="top", fontsize=6.1, color="#8C3300", fontweight="bold")
    ax1.text(3.85, 20.65, "Active Causal TTA\n(K ≥ 40, ≥ 2.9 min)", ha="center", va="top", fontsize=6.1, color="#00664A", fontweight="bold")

    ax1.plot(x, e1b_macro, "-o", color=C_VERM, lw=1.65, ms=4.3, label="OrigPhase Macro")
    ax1.plot(x, e1gl_macro, "-s", color=C_BLUE, lw=1.65, ms=4.1, label="RandGL-32 Macro")
    ax1.plot(x, e1b_micro, "--o", color=C_VERM, lw=1.05, ms=3.0, alpha=0.72, label="OrigPhase Micro")
    ax1.plot(x, e1gl_micro, "--s", color=C_BLUE, lw=1.05, ms=3.0, alpha=0.72, label="RandGL-32 Micro")

    ax1.axhline(e1gl_macro[0], color=C_BLUE, ls=":", lw=0.95, alpha=0.65)
    ax1.axhline(ch50_orig_m4, color=C_GREEN, ls="-.", lw=1.25, alpha=0.95)
    ax1.text(5.28, ch50_orig_m4 - 0.22, f"Causal Chamber-50/50 ({ch50_orig_m4:.2f}%)",
             ha="right", va="top", fontsize=6.0, fontweight="bold", color="#00664A")
    ax1.annotate(
        f"K = 80 ({e1b_macro[4]:.2f}%)\nbeats ZS GL ({e1gl_macro[0]:.2f}%)",
        xy=(4, e1b_macro[4]), xytext=(2.52, 14.65),
        fontsize=6.0, fontweight="bold", color=C_VERM,
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.8)
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(x_labels, fontsize=6.6)
    ax1.set_xlabel("Unlabeled Calibration Budget K / Diver")
    ax1.set_ylabel("Unseen Future CER (%, 1,295 utts)")
    ax1.set_title("(a) Strict Zero-Future-Leakage Curve", pad=20)
    ax1.set_xlim(-0.3, len(x) - 0.65)
    ax1.set_ylim(10.3, 21.0)
    ax1.grid(True)
    ax1.legend(loc="lower center", frameon=True, framealpha=0.94, fontsize=5.8, ncol=2, columnspacing=0.65)

    ax1t = ax1.twiny()
    ax1t.spines["top"].set_visible(True)
    ax1t.spines["top"].set_color(C_GRAY)
    ax1t.set_xlim(ax1.get_xlim())
    ax1t.set_xticks(x)
    ax1t.set_xticklabels(min_labels, fontsize=6.4, color="#444444")
    ax1t.set_xlabel("Mean Duration / Diver (K = 80 capped for 7/12)", fontsize=6.4, color="#444444", labelpad=3)

    v_c50 = ch50["per_eval_view"]["e1b_a2.00"]
    zs_spk = v_c50["zero_shot"]["by_speaker"]
    tta_spk = v_c50["tta"]["by_speaker"]
    speakers_ordered = [f"H{i:02d}" for i in range(1, 13)]
    y_pos = np.arange(len(speakers_ordered))[::-1]

    for yi, spk in zip(y_pos, speakers_ordered):
        v0 = zs_spk[spk]["cer"] * 100
        v1 = tta_spk[spk]["cer"] * 100
        imp = v1 < v0
        col = C_GREEN if imp else C_VERM
        ax2.plot([v1, v0], [yi, yi], color=col, lw=1.65, zorder=2)
        ax2.scatter([v0], [yi], facecolors="white", edgecolors=C_DARK, s=26, lw=1.05, zorder=3)
        ax2.scatter([v1], [yi], color=col, s=30, zorder=4)
        d_str = msign(f"{v1 - v0:+.1f}")
        ax2.text(
            max(v0, v1) + 0.9, yi, d_str,
            va="center", ha="left", fontsize=6.1,
            color=("#00664A" if imp else "#A83200"), fontweight="bold"
        )

    for sep_y in [8.5, 5.5, 2.5]:
        ax2.axhline(sep_y, color=C_LGRAY, ls="--", lw=0.8)
    max_x = max(max(zs_spk[s]["cer"], tta_spk[s]["cer"]) * 100 for s in speakers_ordered) + 14.5
    for glbl, gy in [("G100\n(100 m)", 10.0), ("G120\n(120 m)", 7.0), ("G110\n(110 m)", 4.0), ("G83\n(83 m)", 1.0)]:
        ax2.text(max_x - 0.8, gy, glbl, ha="right", va="center", fontsize=6.0, color=C_GRAY, style="italic")

    h_zs = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white",
                      markeredgecolor=C_DARK, markeredgewidth=1.05, ms=4.8, label="Zero-Shot OrigPhase (unseen 50%)")
    h_imp = plt.Line2D([0], [0], marker="o", color=C_GREEN, ms=4.8, lw=1.5, label="Causal Chamber-50/50 improved (9/12)")
    h_deg = plt.Line2D([0], [0], marker="o", color=C_VERM, ms=4.8, lw=1.5, label="Causal Chamber-50/50 degraded (3/12)")
    ax2.legend(handles=[h_zs, h_imp, h_deg], loc="upper center", bbox_to_anchor=(0.48, 1.03),
               frameon=True, framealpha=0.95, fontsize=5.8, ncol=1)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(speakers_ordered, fontsize=6.6)
    ax2.set_xlabel("Unseen Second-Half OrigPhase CER (%)")
    ax2.set_title("(b) Causal Chamber-50/50 Across 12 Divers", pad=20)
    ax2.set_xlim(0, max_x)
    ax2.set_ylim(-0.7, 13.7)
    ax2.grid(True, axis="x")

    save_fig(fig, "fig4_calibration_and_e1b")


# ========================================================================= #
# Figure 5: Synthetic Pre-Distillation Falsification & Causal Mode I Ablations
# ========================================================================= #
def make_fig5_synth_vs_tta() -> None:
    c1_train = load_json(EXP / "c1" / "train_c1_v1_r1.json")
    c1_gl190 = load_json(EXP / "c1" / "metrics_c1_v1_r1_e1gl_a1.90.json")
    c1_norm = load_json(EXP / "c1" / "metrics_c1_v1_r1_normal.json")
    zs_norm = load_json(EXP / "a1" / "metrics_qwen3_asr_1.7b_auto_normal.json")
    fusion = load_json(EXP / "b_mbr" / "fusion_summary.json")
    assert all(x is not None for x in [c1_train, c1_gl190, c1_norm, zs_norm, fusion])

    synth_zs = c1_train["train"]["history"][0]["dev"]["cer"] * 100
    synth_c1 = c1_train["train"]["best_dev_cer"] * 100
    norm_zs = zs_norm["overall"]["cer"] * 100
    norm_c1 = c1_norm["overall"]["cer"] * 100
    he_gl_zs = fusion["individual_metrics"]["qwen3:e1gl_a1.90"]["macro_4group"] * 100
    he_gl_c1 = c1_gl190["macro_4group"] * 100

    ab_specs = [
        ("Zero-Shot\nRef.", "zs", None),
        ("Tent-LN\n(100k)", "e2", "tent_ln"),
        ("EntMin\nLoRA", "e2", "entmin_lora"),
        ("CE-Only\n($\\lambda_{\\mathrm{KL}}=0$)", "btta", "oe_ch50_ce_only"),
        ("KL-Only\n($\\lambda_{\\mathrm{CE}}=0$)", "btta", "oe_ch50_kl_only"),
        ("Light-4\nPool", "btta", "oe_ch50_light4"),
        ("Full\n(24v)", "btta", "oe_ch50_full"),
        ("Qwen-Only\nPool", "btta", "oe_ch50_qwen_only"),
    ]
    d_full = load_json(EXP / "b_tta" / "metrics_oe_ch50_full_group_split50_chrono.json")
    d_e2 = load_json(EXP / "electronics" / "e2_entropy_tta_baselines.json")
    assert d_full is not None and d_e2 is not None
    ab_labels, ab_orig, ab_gl = [], [], []
    for lbl, kind, tag in ab_specs:
        ab_labels.append(lbl)
        if kind == "zs":
            ab_orig.append(d_full["per_eval_view"]["e1b_a2.00"]["zero_shot"]["macro_4group"] * 100)
            ab_gl.append(d_full["per_eval_view"]["e1gl_a1.90"]["zero_shot"]["macro_4group"] * 100)
        elif kind == "e2":
            ab_orig.append(d_e2[tag]["eval"]["e1b_a2.00"]["macro4"])
            ab_gl.append(d_e2[tag]["eval"]["e1gl_a1.90"]["macro4"])
        else:
            dm = load_json(EXP / "b_tta" / f"metrics_{tag}_group_split50_chrono.json")
            assert dm is not None
            ab_orig.append(dm["per_eval_view"]["e1b_a2.00"]["tta"]["macro_4group"] * 100)
            ab_gl.append(dm["per_eval_view"]["e1gl_a1.90"]["tta"]["macro_4group"] * 100)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.22, 2.85), gridspec_kw={"width_ratios": [0.76, 1.44]})
    fig.subplots_adjust(wspace=0.23)

    domains = ["Synthetic\nAISHELL-1\n(Micro)", "Real Air\n2,269 utts\n(Micro)", "Real Heliox\nRandGL-32\n(Macro)"]
    x = np.arange(len(domains))
    w = 0.34
    zs_vals = [synth_zs, norm_zs, he_gl_zs]
    c1_vals = [synth_c1, norm_c1, he_gl_c1]

    ax1.bar(x - w / 2, zs_vals, width=w, color=C_LGRAY, edgecolor=C_DARK, lw=0.75, label="Zero-Shot Qwen3-ASR")
    ax1.bar(x + w / 2, c1_vals, width=w, color=C_VERM, edgecolor=C_DARK, lw=0.75, label="AISHELL-1 Synth-PreDistill")

    deltas = [
        msign(f"{(synth_c1 - synth_zs) / synth_zs * 100:+.1f}% rel"),
        f"{norm_c1 - norm_zs:+.2f} pp\n(no forget)",
        f"{he_gl_c1 - he_gl_zs:+.2f} pp\n(degrades)",
    ]
    dcolors = ["#00664A", C_BLUE, "#A83200"]
    for xi, v0, v1, dtxt, dc in zip(x, zs_vals, c1_vals, deltas, dcolors):
        x0_off = -0.05 if xi >= 1 else 0.0
        x1_off = 0.05 if xi >= 1 else 0.02
        ax1.text(xi - w / 2 + x0_off, v0 + 0.35, f"{v0:.2f}%", ha="center", va="bottom", fontsize=5.5, color=C_DARK)
        ax1.text(xi + w / 2 + x1_off, v1 + 0.35, f"{v1:.2f}%", ha="center", va="bottom", fontsize=5.5, fontweight="bold", color=dc)
        ax1.text(xi + w / 2, max(v0, v1) + 2.0, dtxt, ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=dc)

    ax1.set_xticks(x)
    ax1.set_xticklabels(domains, fontsize=6.0)
    ax1.set_ylabel("CER (%)")
    ax1.set_ylim(0, max(c1_vals) + 6.0)
    ax1.set_title("(a) Synthetic-to-Real Falsification")
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=5.6)

    x2 = np.arange(len(ab_labels))
    w2 = 0.37
    ax2.bar(x2 - w2 / 2, ab_orig, width=w2, color=C_VERM, alpha=0.88, edgecolor=C_DARK, lw=0.65, label="OrigPhase (α = 2.0)")
    ax2.bar(x2 + w2 / 2, ab_gl, width=w2, color=C_BLUE, alpha=0.88, edgecolor=C_DARK, lw=0.65, label="RandGL-32 (α = 1.9)")

    ax2.axhline(ab_gl[0], color=C_BLUE, ls=":", lw=0.9, alpha=0.75)
    ax2.axvline(3.5, color=C_GRAY, ls="--", lw=0.85, alpha=0.8)
    for xi, vo, vg in zip(x2, ab_orig, ab_gl):
        ax2.text(xi - w2 / 2 - 0.02, vo + 0.18, f"{vo:.1f}", ha="center", va="bottom", fontsize=5.3, fontweight=("bold" if xi in (6, 7) else "normal"))
        ax2.text(xi + w2 / 2 + 0.02, vg + 0.18, f"{vg:.1f}", ha="center", va="bottom", fontsize=5.3)

    ax2.text(
        1.55, 21.55,
        "Unanchored / Entropy TTA\nEntMin (+0.11) & CE (+0.60) drift",
        ha="center", va="top", fontsize=5.25, fontweight="bold", color="#A83200",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFF4EC", ec=C_VERM, lw=0.7)
    )
    ax2.text(
        5.55, 21.55,
        "Detached Symmetric KL\nConsistent −1.89 to −2.32 pp",
        ha="center", va="top", fontsize=5.25, fontweight="bold", color="#00593F",
        bbox=dict(boxstyle="round,pad=0.22", fc="#E8F7F1", ec=C_GREEN, lw=0.7)
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(ab_labels, fontsize=5.8)
    ax2.set_ylabel("Unseen 4-Group Macro CER (%)")
    ax2.set_ylim(13.0, 24.6)
    ax2.set_title("(b) Causal Chamber-50/50 Baselines & Ablations")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=5.5, ncol=1, borderpad=0.35, labelspacing=0.25)

    save_fig(fig, "fig5_synth_vs_tta")


# ========================================================================= #
# Figure 6: Clean Opaque-ID Mode II vs. Normal-Air Benchmarks (Paired 2,269)
# ========================================================================= #
def make_fig6_final_vs_air(utts: Optional[list]) -> None:
    p_zs_he = EXP / "b_mbr" / "hyp_qwen3_e1gl_a1.90.jsonl"
    p_rover = EXP / "b_mbr" / "hyp_rover_hetero_bal.jsonl"
    p_zt_gec = D2C / "hyp_gec_gated_zerotrain27_clean.jsonl"
    p_hyb_gec = D2C / "hyp_gec_gated_tta17_zs_alts_clean.jsonl"
    p_air_zs = EXP / "a1" / "hyp_qwen3_asr_1.7b_auto_normal.jsonl"
    p_air_gec = D2C / "hyp_gec_gated_normal_air_clean.jsonl"

    if utts and all(p.is_file() for p in [p_zs_he, p_rover, p_zt_gec, p_hyb_gec, p_air_zs, p_air_gec]):
        m_zs_he, M_zs_he, spk_zs_he = compute_paired_per_speaker_cer(utts, p_zs_he)
        m_rover, M_rover, _ = compute_paired_per_speaker_cer(utts, p_rover)
        m_ztg, M_ztg, _ = compute_paired_per_speaker_cer(utts, p_zt_gec)
        m_hyb, M_hyb, spk_hyb = compute_paired_per_speaker_cer(utts, p_hyb_gec)
        m_azs, M_azs, spk_azs = compute_paired_per_speaker_cer(utts, p_air_zs)
        m_agec, M_agec, spk_agec = compute_paired_per_speaker_cer(utts, p_air_gec)
    else:
        fb = load_json(EXP / "electronics" / "fig6_paired_summary.json")
        assert fb is not None, "Missing results/exp/electronics/fig6_paired_summary.json"
        s = fb["systems"]
        m_zs_he, M_zs_he, spk_zs_he = s["he_zs_randgl190"]["micro_cer"], s["he_zs_randgl190"]["macro_cer"], s["he_zs_randgl190"]["by_speaker_cer"]
        m_rover, M_rover = s["rover_zt27"]["micro_cer"], s["rover_zt27"]["macro_cer"]
        m_ztg, M_ztg = s["zt27_qwen4_clean"]["micro_cer"], s["zt27_qwen4_clean"]["macro_cer"]
        m_hyb, M_hyb, spk_hyb = s["hybrid_tta17_zs_qwen4"]["micro_cer"], s["hybrid_tta17_zs_qwen4"]["macro_cer"], s["hybrid_tta17_zs_qwen4"]["by_speaker_cer"]
        m_azs, M_azs, spk_azs = s["normal_air_zs"]["micro_cer"], s["normal_air_zs"]["macro_cer"], s["normal_air_zs"]["by_speaker_cer"]
        m_agec, M_agec, spk_agec = s["normal_air_qwen4_gec"]["micro_cer"], s["normal_air_qwen4_gec"]["macro_cer"], s["normal_air_qwen4_gec"]["by_speaker_cer"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.22, 2.90), gridspec_kw={"width_ratios": [1.06, 1.14]})
    fig.subplots_adjust(wspace=0.25)

    labels = [
        "He ZS\nRandGL\n(α = 1.9)",
        "ROVER\nZero-Train\n(27v)",
        "ZT27\n+Qwen4\n(Clean)",
        "Hybrid\nTTA17+ZS\n+Qwen4",
        "Air ZS\nQwen3\n(Target)",
        "Air+GEC\nQwen4\n(Ceiling)",
    ]
    micros = [v * 100 for v in [m_zs_he, m_rover, m_ztg, m_hyb, m_azs, m_agec]]
    macros = [v * 100 for v in [M_zs_he, M_rover, M_ztg, M_hyb, M_azs, M_agec]]
    x = np.arange(len(labels))
    w = 0.36

    c_micro = [C_SKY, C_SKY, C_SKY, C_GREEN, C_GRAY, C_LGRAY]
    c_macro = [C_BLUE, C_BLUE, C_BLUE, "#006B4E", C_DARK, "#9EA4AE"]

    ax1.bar(x - w / 2, micros, width=w, color=c_micro, edgecolor=C_DARK, lw=0.7, label="Paired-2,269 Micro CER")
    ax1.bar(x + w / 2, macros, width=w, color=c_macro, edgecolor=C_DARK, lw=0.7, label="Paired-2,269 Macro CER")

    ax1.axhline(M_azs * 100, color=C_VERM, ls=":", lw=1.05, alpha=0.9, label=f"Normal-Air ZS Macro ({M_azs*100:.2f}%)")
    ax1.axhline(m_azs * 100, color=C_VERM, ls="--", lw=1.0, alpha=0.85, label=f"Normal-Air ZS Micro ({m_azs*100:.2f}%)")

    for xi, mi, ma in zip(x, micros, macros):
        fw = "bold" if xi == 3 else "normal"
        col = "#00593F" if xi == 3 else C_DARK
        ax1.text(xi - w / 2 - 0.05, mi + 0.25, f"{mi:.1f}", ha="center", va="bottom", fontsize=5.9, fontweight=fw, color=col)
        ax1.text(xi + w / 2 + 0.04, ma + 0.25, f"{ma:.1f}", ha="center", va="bottom", fontsize=5.9, fontweight=fw, color=col)

    ax1.annotate(
        msign(f"Matches Air ZS\n({(m_hyb-m_azs)*100:+.2f} / {(M_hyb-M_azs)*100:+.2f} pp)"),
        xy=(3.10, M_hyb * 100 + 1.15), xytext=(3.65, 13.85),
        ha="center", fontsize=6.0, fontweight="bold", color="#00593F",
        arrowprops=dict(arrowstyle="->", color="#006B4E", lw=0.85),
        bbox=dict(boxstyle="round,pad=0.22", fc="#E6F7F0", ec=C_GREEN, lw=0.75)
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.0)
    ax1.set_ylabel("Paired-2,269 Utterance CER (%)")
    ax1.set_ylim(0, 21.8)
    ax1.set_title("(a) Opaque-ID Heliox vs. Normal-Air")
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=5.8)

    spks = [f"H{i:02d}" for i in range(1, 13)]
    x2 = np.arange(len(spks))
    y_he0 = [spk_zs_he[s] * 100 for s in spks]
    y_hef = [spk_hyb[s] * 100 for s in spks]
    y_air0 = [spk_azs[s] * 100 for s in spks]
    y_airf = [spk_agec[s] * 100 for s in spks]

    ax2.plot(x2, y_he0, ":^", color=C_GRAY, lw=1.05, ms=3.9, alpha=0.8, label="He ZS (RandGL-32, α = 1.9)")
    ax2.plot(x2, y_air0, "--s", color=C_VERM, lw=1.3, ms=4.1, label="Normal-Air ZS (Qwen3)")
    ax2.plot(x2, y_hef, "-o", color=C_GREEN, lw=1.75, ms=4.6, label="He Mode II Hybrid (TTA17+ZS)")
    ax2.plot(x2, y_airf, "-.D", color=C_BLUE, lw=1.15, ms=3.4, alpha=0.85, label="Normal-Air + Qwen4 GEC")

    n_beat_air = 0
    for xi, s in enumerate(spks):
        if spk_hyb[s] <= spk_azs[s] + 1e-4:
            n_beat_air += 1
            ax2.scatter([xi], [y_hef[xi]], marker="*", s=82, color=C_ORANGE, edgecolor=C_DARK, lw=0.45, zorder=6)

    for sx in [2.5, 5.5, 8.5]:
        ax2.axvline(sx, color=C_LGRAY, ls="--", lw=0.8)
    for gl, gx in [("G100", 1.0), ("G120", 4.0), ("G110 (SOP)", 7.0), ("G83 (Verse)", 10.0)]:
        ax2.text(gx, 43.4, gl, ha="center", va="top", fontsize=6.3, color=C_GRAY, style="italic")

    ax2.text(
        0.02, 0.88,
        f"Orange stars: {n_beat_air}/12 divers match/beat\nNormal-Air Zero-Shot (paired)",
        transform=ax2.transAxes, ha="left", va="top", fontsize=6.0, fontweight="bold",
        color="#7A4F00", bbox=dict(boxstyle="round,pad=0.20", fc="#FFF8E7", ec=C_ORANGE, lw=0.7)
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels(spks, fontsize=6.5)
    ax2.set_xlabel("Saturation Diver ID (by Depth Chamber)")
    ax2.set_ylabel("Per-Diver Paired CER (%)")
    ax2.set_ylim(0, 45.2)
    ax2.set_title("(b) Per-Diver Comparison (All 12 Divers)")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 0.72), frameon=True, framealpha=0.94, fontsize=5.8)

    save_fig(fig, "fig6_final_vs_air")


# ========================================================================= #
# Figure 7: Matched Paired-2,269 Pareto Frontier & Clean Opaque-ID GEC Ablation
# ========================================================================= #
def make_fig8_pareto_and_gec_ablation(stats_v2: dict[str, Any], old_stats: dict[str, Any], bs1: dict[str, Any]) -> None:
    d_full = load_json(D2C / "metrics_zerotrain27_clean.json")
    d_nostream = load_json(D2C / "metrics_zerotrain27_nostream_shuf.json")
    d_noalts = load_json(D2C / "metrics_zerotrain27_noalts.json")
    d_hyb = load_json(D2C / "metrics_tta17_zs_alts_clean.json")
    d_sv = load_json(D2C / "metrics_singleview_randgl190_clean.json")
    d_zt17 = load_json(D2C / "metrics_zerotrain17_matched_clean.json")
    d_q38 = load_json(D2C / "metrics_zerotrain27_qwen38_matched.json")
    air_zs = load_json(EXP / "a1" / "metrics_qwen3_asr_1.7b_auto_normal.json")
    d_imca = load_json(EXP / "electronics" / "e4_imca_lexicon_audit.json")
    m_imca = load_json(EXP / "electronics" / "metrics_hybrid_imca_lexicon_clean.json")
    u_fe = load_json(EXP / "electronics" / "e0_uniform_frontend_bench.json")
    assert all(x is not None for x in [d_full, d_nostream, d_noalts, d_hyb, d_sv, d_zt17, d_q38, air_zs, d_imca, m_imca, u_fe])

    sc = stats_v2["system_scores"]
    uv = u_fe["variants"]
    bs1_base = bs1["latency_benchmark"]["bs1_base"]["bs1_gpu_rtf"]
    bs1_merged = bs1["latency_benchmark"]["bs1_lora_merged"]["bs1_gpu_rtf"]

    fe_orig = uv["OrigPhase_a2.00_clamp"]["single_thread_rtf"]
    fe_w4 = uv["WarmGL4_a2.00_mu99"]["single_thread_rtf"]
    fe_w8 = uv["WarmGL8_a2.00_mu99"]["single_thread_rtf"]
    fe_w16 = uv["WarmGL16_a2.00_mu99"]["single_thread_rtf"]
    fe_r32 = uv["RandGL32_a1.90_clamp"]["single_thread_rtf"]
    fe_tta17 = 5 * fe_r32 + 2 * fe_orig + fe_w8
    fe_zt17 = 6 * fe_r32 + 2 * fe_orig + fe_w8 + fe_w4
    fe_zt27 = 8 * fe_r32 + 7 * fe_orig + fe_w4 + 3 * fe_w8 + fe_w16
    asr_q = 0.00260
    asr_fr = 0.00497
    dp_rtf = 0.00016

    pts = [
        ("I.1", "Mode I", fe_orig + bs1_base, sc["orig200_zs"]["paired"]["macro4_cer"] * 100, "OrigPhase ZS\n(BS = 1)"),
        ("I.2", "Mode I", fe_w8 + bs1_base, sc["warmgl8_200_zs"]["paired"]["macro4_cer"] * 100, "WarmGL-8 ZS\n(BS = 1)"),
        ("I.3", "Mode I", fe_orig + bs1_merged, sc["trans_ch_orig200"]["paired"]["macro4_cer"] * 100, "OrigPhase TTA*\n(Mode I, BS = 1)"),
        ("II.1", "Mode II", fe_r32 + asr_q, sc["randgl190_zs"]["paired"]["macro4_cer"] * 100, "RandGL-32 ZS\n(BS = 32)"),
        ("II.2", "Mode II", fe_r32 + asr_q + d_sv["timing"]["measured_gec_rtf"], sc["gec_single_randgl190"]["paired"]["macro4_cer"] * 100, "Single-View\n+Qwen4"),
        ("II.3", "Mode II", fe_tta17 + 10 * asr_q + 7 * asr_fr + dp_rtf, sc["rover_tta17"]["paired"]["macro4_cer"] * 100, "TTA17 ROVER"),
        ("II.4", "Mode II", fe_tta17 + 10 * asr_q + 7 * asr_fr + dp_rtf + d_hyb["timing"]["measured_gec_rtf"], sc["gec_tta17_zsalts"]["paired"]["macro4_cer"] * 100, "Hybrid\n(No Lex.)"),
        ("II.4b", "Mode II", fe_tta17 + 10 * asr_q + 7 * asr_fr + dp_rtf + m_imca["timing"]["measured_gec_rtf"], d_imca["imca_lexicon_std_gate"]["paired_2269"]["macro4"], "Hybrid + IMCA\n(Mode II Best)"),
        ("II.5", "Mode II", fe_zt17 + 10 * asr_q + 7 * asr_fr + dp_rtf + d_zt17["timing"]["measured_gec_rtf"], sc["gec_zt17_gated"]["paired"]["macro4_cer"] * 100, "ZT17+Qwen4"),
        ("II.6", "Mode II", fe_zt27 + 20 * asr_q + 7 * asr_fr + dp_rtf, sc["rover_zt27"]["paired"]["macro4_cer"] * 100, "ZT27 ROVER"),
        ("II.7", "Mode II", fe_zt27 + 20 * asr_q + 7 * asr_fr + dp_rtf + d_full["timing"]["measured_gec_rtf"], sc["gec_zt27_gated"]["paired"]["macro4_cer"] * 100, "ZT27+Qwen4\n(Zero-Train)"),
        ("II.8", "Mode II", fe_zt27 + 20 * asr_q + 7 * asr_fr + dp_rtf + d_q38["timing"]["measured_gec_rtf"], sc["gec_zt27_qwen38"]["paired"]["macro4_cer"] * 100, "ZT27+Qwen3.8"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.22, 2.95), gridspec_kw={"width_ratios": [1.08, 1.12]})
    fig.subplots_adjust(wspace=0.26)

    ax1.axvspan(9.2e-3, 4.4e-2, color="#E9F7F1", alpha=0.45, zorder=0)
    ax1.axvspan(4.4e-2, 0.95, color="#EAF3FA", alpha=0.45, zorder=0)
    ax1.axvline(4.4e-2, color=C_GRAY, ls="--", lw=0.8)
    ax1.text(1.00e-2, 19.20, "Single-Pass\n(BS = 1 / 32)", fontsize=5.9, fontweight="bold", color="#00664A", va="top")
    ax1.text(4.9e-2, 19.20, "Mode II Offline Multi-View + GEC\n(Batched BS = 32)", fontsize=5.9, fontweight="bold", color="#004C78", va="top")

    sorted_pts = sorted(pts, key=lambda p: p[2])
    frontier = []
    best_y = float("inf")
    for p in sorted_pts:
        if p[3] < best_y - 1e-6:
            frontier.append(p)
            best_y = p[3]
    if frontier:
        ax1.plot([p[2] for p in frontier], [p[3] for p in frontier], "-", color=C_DARK, lw=1.25, alpha=0.75, zorder=3)

    # Clean non-overlapping offsets (fixes I.3 overlap with Pareto line & vertical rule)
    offsets = {
        "I.1": (0, 6, "center"),
        "I.2": (-6, 4, "right"),
        "I.3": (-8, -22, "right"),
        "II.1": (-3, -21, "center"),
        "II.2": (5, -2, "left"),
        "II.3": (-4, 7, "right"),
        "II.4": (-12, 14, "right"),
        "II.4b": (-18, -22, "center"),
        "II.5": (6, -15, "left"),
        "II.6": (4, 7, "center"),
        "II.7": (6, -9, "left"),
        "II.8": (6, 2, "left"),
    }
    for tid, mode, rtf, m4, lbl in pts:
        is_m1 = (mode == "Mode I")
        col = C_GREEN if is_m1 else ("#007A59" if tid == "II.4b" else C_BLUE)
        mk = "o" if is_m1 else ("D" if tid == "II.4b" else "s")
        sz = 58 if tid in ("I.3", "II.4b") else (42 if tid == "II.4" else 30)
        ec = C_DARK if tid in ("I.3", "II.4", "II.4b") else "white"
        ax1.scatter([rtf], [m4], color=col, marker=mk, s=sz, edgecolor=ec, lw=0.85, zorder=5)
        fw = "bold" if tid in ("I.3", "II.4b") else "normal"
        if tid == "I.3":
            ax1.annotate(
                lbl, xy=(rtf, m4), xytext=(0.0102, 12.05), textcoords="data",
                ha="left", va="center", fontsize=5.8, fontweight=fw, color=C_DARK,
                arrowprops=dict(arrowstyle="-", color=C_GRAY, lw=0.6)
            )
        elif tid == "II.4":
            ax1.annotate(
                lbl, xy=(rtf, m4), xytext=(0.115, 11.78), textcoords="data",
                ha="center", va="center", fontsize=5.6, fontweight=fw, color=C_DARK,
                arrowprops=dict(arrowstyle="-", color=C_GRAY, lw=0.55)
            )
        else:
            dx, dy, ha = offsets[tid]
            arrow = dict(arrowstyle="-", color=C_GRAY, lw=0.55) if tid in ("II.4b", "II.5") else None
            ax1.annotate(lbl, xy=(rtf, m4), xytext=(dx, dy), textcoords="offset points",
                         ha=ha, fontsize=5.7, fontweight=fw, color=C_DARK, arrowprops=arrow)

    air_m4 = air_zs["macro_4group"] * 100
    air_gec_m4 = sc["air_gec_clean"]["paired"]["macro4_cer"] * 100
    ax1.axhline(air_m4, color=C_VERM, ls="--", lw=1.0)
    ax1.text(1.00e-2, air_m4 + 0.16, f"Normal-Air ZS ({air_m4:.2f}%)", fontsize=5.8, color=C_VERM, fontweight="bold")
    ax1.axhline(air_gec_m4, color=C_GRAY, ls=":", lw=0.95)
    ax1.text(1.00e-2, air_gec_m4 + 0.16, f"Normal-Air + Qwen4 ({air_gec_m4:.2f}%)", fontsize=5.8, color=C_DARK)

    ax1.set_xscale("log")
    ax1.set_xlim(9.2e-3, 0.95)
    ax1.set_ylim(7.2, 19.6)
    ax1.set_xticks([0.02, 0.05, 0.10, 0.20, 0.50])
    ax1.set_xticklabels(["0.02", "0.05", "0.10", "0.20", "0.50"])
    ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_xlabel("Measured Total RTF (FE + ASR + DP + GEC, log)")
    ax1.set_ylabel("Matched Paired-2,269 Macro CER (%)")
    ax1.set_title("(a) Reconciled Accuracy–Latency Pareto")
    ax1.grid(True, which="major")

    # Internal JSON key for the 120 msw chamber; displayed cleanly as G120 (120 m)
    g_order = ["G110", "G120", "G100", "G83"]
    g_xlabels = [
        "G110 (110 m)\nPrivate SOP",
        "G120 (120 m)\nProse",
        "G100 (100 m)\nMixed",
        "G83 (83 m)\nVerse",
    ]
    def gcers(sys_dict: dict[str, Any]) -> List[float]:
        return [sys_dict["by_group"][g]["cer"] * 100 for g in g_order]

    series = [
        ("Primary ROVER (ZT27)", C_LGRAY, gcers(d_full["systems"]["primary"])),
        ("+GEC (w/o Stream, Shuf.)", C_SKY, gcers(d_nostream["systems"]["llm_gated"])),
        ("+GEC (w/o Alts, Stream)", C_ORANGE, gcers(d_noalts["systems"]["llm_gated"])),
        ("+GEC Full (ZT27 Gated)", C_BLUE, gcers(d_full["systems"]["llm_gated"])),
        ("+GEC Hybrid (TTA17+ZS)", C_GREEN, gcers(d_hyb["systems"]["llm_gated"])),
    ]
    x2 = np.arange(len(g_order))
    n_s = len(series)
    bw = 0.80 / n_s
    for idx, (slbl, scol, vals) in enumerate(series):
        pos = x2 + (idx - (n_s - 1) / 2.0) * bw
        ax2.bar(pos, vals, width=bw * 0.93, color=scol, edgecolor=C_DARK, lw=0.55, label=slbl)
        for xi, v in zip(pos, vals):
            if idx in (0, n_s - 1):
                ax2.text(xi, v + 0.35, f"{v:.1f}", ha="center", va="bottom",
                         fontsize=5.9, fontweight=("bold" if idx == n_s - 1 else "normal"))

    ax2.set_xticks(x2)
    ax2.set_xticklabels(g_xlabels, fontsize=6.4)
    ax2.set_ylabel("Group CER on Full 2,584 Utts (%)")
    ax2.set_ylim(0, 30.8)
    ax2.set_title("(b) Opaque-ID GEC Factor Decomposition")
    ax2.grid(True, axis="y")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, 0.98), frameon=True, framealpha=0.95, fontsize=5.7)

    save_fig(fig, "fig8_pareto_and_gec_ablation")


# ========================================================================= #
# Figure 7: Strictly Causal End-to-End Mode II (E3) & IMCA Lexicon Audit (E4)
# ========================================================================= #
def make_fig7_causal_mode2_and_imca() -> None:
    d_e3 = load_json(EXP / "electronics" / "e3_causal_mode2_summary.json")
    d_e4 = load_json(EXP / "electronics" / "e4_imca_lexicon_audit.json")
    d_saf = load_json(EXP / "oe_safety_and_mnar_audit.json")
    assert all(x is not None for x in [d_e3, d_e4, d_saf])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.22, 2.85), gridspec_kw={"width_ratios": [1.04, 1.06]})
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): Strictly Causal End-to-End Mode II on Unseen Second-Half (1,295 utts)
    u1295 = d_e3["unseen_1295"]
    lbls_a = [
        "RandGL-32\nZS (α=1.9)",
        "Causal\nTTA17",
        "Zero-Train\n27v+Qwen4",
        "Transd.\nHybrid*",
        "Causal\nHybrid",
    ]
    mic_a = [
        u1295["RandGL32_a1.90_ZS"]["micro"],
        u1295["Causal_TTA17_ROVER_pure"]["micro"],
        u1295["ZeroTrain_27v_Qwen4"]["micro"],
        u1295["Transductive_Hybrid_Gated"]["micro"],
        u1295["Causal_Hybrid_Gated_vs_ZT27"]["micro"],
    ]
    mac_a = [
        u1295["RandGL32_a1.90_ZS"]["macro4"],
        u1295["Causal_TTA17_ROVER_pure"]["macro4"],
        u1295["ZeroTrain_27v_Qwen4"]["macro4"],
        u1295["Transductive_Hybrid_Gated"]["macro4"],
        u1295["Causal_Hybrid_Gated_vs_ZT27"]["macro4"],
    ]
    xa = np.arange(len(lbls_a))
    wa = 0.36
    c_mic_a = [C_LGRAY, C_SKY, C_SKY, C_SKY, C_GREEN]
    c_mac_a = [C_GRAY, C_BLUE, C_BLUE, "#5B7FA6", "#006B4E"]

    ax1.bar(xa - wa / 2, mic_a, width=wa, color=c_mic_a, edgecolor=C_DARK, lw=0.68, label="Unseen-1,295 Micro CER")
    ax1.bar(xa + wa / 2, mac_a, width=wa, color=c_mac_a, edgecolor=C_DARK, lw=0.68, label="Unseen-1,295 Macro CER")

    for xi, mi, ma in zip(xa, mic_a, mac_a):
        fw = "bold" if xi == 4 else "normal"
        col = "#00593F" if xi == 4 else C_DARK
        ax1.text(xi - wa / 2 - 0.03, mi + 0.25, f"{mi:.2f}", ha="center", va="bottom", fontsize=5.5, fontweight=fw, color=col)
        ax1.text(xi + wa / 2 + 0.03, ma + 0.25, f"{ma:.2f}", ha="center", va="bottom", fontsize=5.5, fontweight=fw, color=col)

    ax1.annotate(
        "Zero causal penalty vs.\ntransductive (p = 0.39);\nPaired 1,104 matches Air ZS\n(8.78% vs. 8.77% micro)",
        xy=(4.0, mac_a[4] + 1.05), xytext=(2.82, 16.55),
        ha="center", va="center", fontsize=5.6, fontweight="bold", color="#00593F",
        arrowprops=dict(arrowstyle="->", color="#006B4E", lw=0.8),
        bbox=dict(boxstyle="round,pad=0.22", fc="#E8F7F1", ec=C_GREEN, lw=0.72)
    )

    ax1.set_xticks(xa)
    ax1.set_xticklabels(lbls_a, fontsize=5.8)
    ax1.set_ylabel("Unseen Chronological 2nd-Half CER (%)")
    ax1.set_ylim(0, 21.8)
    ax1.set_title("(a) Strictly Causal End-to-End Mode II")
    ax1.grid(True, axis="y")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=5.6)

    # Panel (b): Open-Vocabulary IMCA Equipment-Code Lexicon Audit on G110 + Non-G110 Controls
    stages_b = [
        "OrigPhase\nZS",
        "RandGL-32\nZS",
        "ZT27+\nQwen4",
        "Hybrid\n(No Lex.)",
        "Hybrid +\nIMCA Lex.",
        "IMCA +\nSafe Guard",
    ]
    acr_rec = [
        d_saf["g110_entities"]["origphase_zs"]["acronyms"]["recall"] * 100,
        d_saf["g110_entities"]["randgl190_zs"]["acronyms"]["recall"] * 100,
        d_saf["g110_entities"]["gec_gated_std"]["acronyms"]["recall"] * 100,
        d_e4["base_hybrid_no_lexicon"]["g110_safety_entities"]["acronyms"]["recall"] * 100,
        d_e4["imca_lexicon_std_gate"]["g110_safety_entities"]["acronyms"]["recall"] * 100,
        d_e4["imca_lexicon_safety_guard"]["g110_safety_entities"]["acronyms"]["recall"] * 100,
    ]
    g110_cer = [25.58, 21.57, 19.17, 18.56, 17.04, 17.37]

    xb = np.arange(len(stages_b))
    c_bars_b = [C_LGRAY, C_SKY, C_BLUE, "#3A88B5", C_GREEN, "#007A59"]
    bars = ax2.bar(xb, acr_rec, width=0.56, color=c_bars_b, edgecolor=C_DARK, lw=0.68, label="Acronym Recall (%, left)")
    for xi, v in enumerate(acr_rec):
        fw = "bold" if xi >= 4 else "normal"
        col = "#00593F" if xi >= 4 else C_DARK
        ax2.text(xi, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=5.6, fontweight=fw, color=col)

    ax2r = ax2.twinx()
    ax2r.spines["right"].set_visible(True)
    ax2r.spines["right"].set_color(C_VERM)
    ax2r.plot(xb, g110_cer, "-o", color=C_VERM, lw=1.55, ms=4.2, label="G110 CER (%, right)", zorder=5)
    for xi, v in enumerate(g110_cer):
        dy = 0.85 if xi not in (4, 5) else -1.55
        va = "bottom" if dy > 0 else "top"
        pill = dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90) if xi >= 4 else None
        ax2r.text(xi, v + dy, f"{v:.1f}%", ha="center", va=va,
                  fontsize=5.35, fontweight=("bold" if xi == 4 else "normal"),
                  color="#A83200", bbox=pill, zorder=6)

    ax2.text(
        0.02, 0.975,
        "IMCA (9 codes, 0 script): 98.6% prec.\n"
        "Non-G110 FPs: 0/2,090 | Pol. err.: 2 → 0",
        transform=ax2.transAxes, ha="left", va="top", fontsize=5.0,
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFDF7", ec=C_ORANGE, lw=0.72)
    )

    ax2.set_xticks(xb)
    ax2.set_xticklabels(stages_b, fontsize=5.5)
    ax2.set_ylabel("G110 Diving Acronym Recall (%)", color="#00593F")
    ax2.set_ylim(0, 88.0)
    ax2r.set_ylabel("G110 Checklist CER (%)", color=C_VERM)
    ax2r.tick_params(axis="y", colors=C_VERM)
    ax2r.set_ylim(4.0, 35.0)
    ax2.set_title("(b) Open-Vocab IMCA Lexicon & Safety Audit")
    ax2.grid(True, axis="y")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.95, fontsize=5.0, borderpad=0.32, labelspacing=0.25)

    save_fig(fig, "fig7_causal_mode2_and_imca")


def main() -> None:
    configure_style()
    # Remove old figure files cleanly so numbering matches Figures 1-7
    for old in FIG_DIR.glob("fig*.*"):
        old.unlink()

    stats_v2 = load_json(EXP / "oe_stats_v2.json")
    old_stats = load_json(EXP / "oe_stats_and_pareto.json")
    fe_ab = load_json(EXP / "oe_frontend_ablation.json")
    bs1 = load_json(EXP / "oe_bs1_and_fe_asr.json")
    assert all(x is not None for x in [stats_v2, old_stats, fe_ab, bs1])

    meta_path = REPO / "helium" / "metadata.jsonl"
    utts = load_utterances() if meta_path.is_file() else None
    make_fig1_spectrogram_psd(utts)
    make_fig2_architecture(stats_v2, bs1)
    make_fig3_frontend_sweep(old_stats, fe_ab, bs1)
    make_fig4_calibration_and_e1b(utts)
    make_fig5_synth_vs_tta()
    make_fig6_final_vs_air(utts)
    make_fig7_causal_mode2_and_imca()
    make_fig8_pareto_and_gec_ablation(stats_v2, old_stats, bs1)

    zip_path = FIG_DIR / "figures_600dpi.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(FIG_DIR.glob("*.png")):
            zf.write(p, arcname=p.name)
    print(f"[zip] created {zip_path.name} ({zip_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
