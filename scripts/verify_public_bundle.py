#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verify key manuscript numbers against anonymized JSONs and audit repository privacy."""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "results" / "exp"


def load(rel: str) -> dict:
    p = EXP / rel
    if not p.is_file():
        raise SystemExit(f"[FAIL] Missing aggregated result file: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def check_close(label: str, actual: float, expected: float, tol: float = 0.02) -> None:
    if abs(actual - expected) > tol:
        raise AssertionError(f"[MISMATCH] {label}: actual={actual:.4f}, expected={expected:.4f} (tol={tol})")
    print(f"  [OK] {label}: {actual:.4f} (expected {expected:.4f})")


def verify_metrics() -> None:
    print("1. Checking headline metrics against sanitized JSON artifacts...")

    # Normal-air zero-shot baseline (Qwen3-ASR-1.7B, paired 2,269)
    air_zs = load("a1/metrics_qwen3_asr_1.7b_auto_normal.json")
    check_close("Normal-Air ZS Micro CER (%)", air_zs["overall"]["cer"] * 100, 8.11)
    check_close("Normal-Air ZS Macro CER (%)", air_zs["macro_4group"] * 100, 11.13)

    # Raw Heliox zero-shot baseline (2,584 utterances)
    a1_sweep = load("a1/alpha_sweep_qwen3.json")
    raw_he = a1_sweep["variants"]["raw"]
    check_close("Raw Heliox ZS Micro CER (%)", raw_he["micro_cer"] * 100, 58.67)
    check_close("Raw Heliox ZS Macro CER (%)", raw_he["macro_4group"] * 100, 63.08)

    # Stage 1 acoustic fidelity & uniform single-thread CPU benchmark
    e1 = load("electronics/e1_acoustic_and_unsupervised_alpha.json")["part_a_acoustic_fidelity"]["variants"]
    raw_ce = e1["Raw Heliox"]["centroid_err_hz"]
    warm_ce = e1["WarmGL-8 (a=1.90, zero-fill)"]["centroid_err_hz"]
    check_close("Active-frame centroid error reduction WarmGL-8 (%)", (1.0 - warm_ce / raw_ce) * 100, 79.4, tol=0.1)
    check_close("Mel-envelope correlation (sub-4.21 kHz) WarmGL-8", e1["WarmGL-8 (a=1.90, zero-fill)"]["mel_corr_sub42"], 0.76, tol=0.01)

    e0 = load("electronics/e0_uniform_frontend_bench.json")["variants"]
    ms_warm = e0["WarmGL8_a2.00_mu99"]["ms_per_utt"]
    ms_rand = e0["RandGL32_a2.00_clamp"]["ms_per_utt"]
    check_close("WarmGL-8 vs RandGL-32 single-thread CPU speedup (x)", ms_rand / ms_warm, 3.17, tol=0.02)

    # Mode I strictly causal Chamber-50/50 TTA (OrigPhase merged LoRA)
    stats_v2 = load("oe_stats_v2.json")
    c_b1 = next(c["result"] for c in stats_v2["comparisons"] if c["id"] == "B1")
    check_close("Mode I Causal Chamber-50/50 OrigPhase delta Macro CER (pp)", c_b1["delta_macro4"] * 100, -2.20)
    check_close("Mode I Causal speaker-clustered p-value", c_b1["speaker_cluster_boot"]["macro4"]["p_two_sided"], 0.0002, tol=0.0005)

    bs1 = load("oe_bs1_and_fe_asr.json")
    check_close("Mode I Live BS=1 merged-LoRA GPU latency (ms/utt)", bs1["latency_benchmark"]["bs1_lora_merged"]["mean_ms"], 128.65, tol=0.1)

    # Entropy-TTA baselines & synthetic pre-distillation falsification
    e2 = load("electronics/e2_entropy_tta_baselines.json")
    check_close("Tent-LN OrigPhase delta Macro CER (pp)", e2["tent_ln"]["eval"]["e1b_a2.00"]["delta_macro4_pp"], -0.55)
    fusion = load("b_mbr/fusion_summary.json")
    c1_gl = load("c1/metrics_c1_v1_r1_e1gl_a1.90.json")
    zs_gl = fusion["individual_metrics"]["qwen3:e1gl_a1.90"]["macro_4group"] * 100
    check_close("C1 AISHELL-1 synthetic pre-distill degradation (pp)", c1_gl["macro_4group"] * 100 - zs_gl, +0.97)

    # Mode II Decoupled Hybrid (Zero-Lexicon) & Strictly Causal Unseen-1,295
    hyb = load("d2_clean/metrics_tta17_zs_alts_clean.json")["systems"]["llm_gated"]
    check_close("Mode II Hybrid (Zero-Lexicon) Full Micro CER (%)", hyb["overall"]["cer"] * 100, 8.88)
    check_close("Mode II Hybrid (Zero-Lexicon) Full Macro CER (%)", hyb["macro_4group"] * 100, 11.30)

    fig6 = load("electronics/fig6_paired_summary.json")["systems"]
    check_close("Mode II Hybrid (Zero-Lexicon) Paired Micro CER (%)", fig6["hybrid_tta17_zs_qwen4"]["micro_cer"] * 100, 7.97)
    check_close("Mode II Hybrid (Zero-Lexicon) Paired Macro CER (%)", fig6["hybrid_tta17_zs_qwen4"]["macro_cer"] * 100, 10.37)

    e3 = load("electronics/e3_causal_mode2_summary.json")["unseen_1295"]["Causal_Hybrid_Gated_vs_ZT27"]
    check_close("Mode II Strictly Causal Unseen-1,295 Micro CER (%)", e3["micro"], 9.86)
    check_close("Mode II Strictly Causal Unseen-1,295 Macro CER (%)", e3["macro4"], 12.94)

    # Open-vocabulary IMCA equipment-code lexicon & safety audit
    e4 = load("electronics/e4_imca_lexicon_audit.json")
    imca_std = e4["imca_lexicon_std_gate"]
    check_close("Mode II Hybrid + IMCA (Std Gate) Full Micro CER (%)", imca_std["full_2584"]["micro"], 8.53)
    check_close("Mode II Hybrid + IMCA (Std Gate) Full Macro CER (%)", imca_std["full_2584"]["macro4"], 10.88)
    check_close("Mode II Hybrid + IMCA (Std Gate) Paired Micro CER (%)", imca_std["paired_2269"]["micro"], 7.63)
    check_close("Mode II Hybrid + IMCA (Std Gate) Paired Macro CER (%)", imca_std["paired_2269"]["macro4"], 9.92)
    check_close("G110 IMCA Acronym Recall (%)", imca_std["g110_safety_entities"]["acronyms"]["recall"] * 100, 45.45, tol=0.1)
    check_close("G110 IMCA Acronym Precision (%)", imca_std["g110_safety_entities"]["acronyms"]["precision"] * 100, 98.59, tol=0.1)
    assert imca_std["non_g110_false_pos_acronyms"]["n_utts_with_spurious_imca"] == 0
    assert e4["g110_worsened_vs_primary"]["imca_std_gate"]["polarity_corrupted_count"] == 0
    assert e4["g110_worsened_vs_primary"]["imca_safety_guard"]["polarity_corrupted_count"] == 0
    print("  [OK] Non-diving false positives = 0/2,090; GEC-induced polarity corruptions = 0")


def audit_privacy() -> None:
    print("\n2. Auditing repository cleanliness and data-confidentiality boundaries...")
    forbidden_exts = {".wav", ".flac", ".mp3", ".m4a", ".jsonl", ".pt", ".pth", ".safetensors", ".bin", ".ckpt", ".npy", ".npz"}
    bad_files = []
    token_hits = []

    for p in sorted(REPO.rglob("*")):
        if ".git" in p.parts or "figures" in p.parts or "__pycache__" in p.parts:
            continue
        if not p.is_file():
            continue
        if p.suffix.lower() in forbidden_exts:
            bad_files.append(str(p.relative_to(REPO)))
            continue
        if p.suffix in {".py", ".json", ".md", ".sh", ".txt"}:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            rel = str(p.relative_to(REPO))
            if rel != "scripts/verify_public_bundle.py":
                for pat in [r"\bGUNK\b", r"\bAPCC\b", r"/home/saul"]:
                    if re.search(pat, txt, re.I):
                        token_hits.append((rel, pat))
                if p.suffix == ".json" and re.search(r"[\u4e00-\u9fff]", txt):
                    token_hits.append((rel, "CJK_IN_JSON"))

    if bad_files:
        raise AssertionError(f"[FAIL] Forbidden audio/transcript/weight files found: {bad_files}")
    if token_hits:
        raise AssertionError(f"[FAIL] Forbidden internal tokens found: {token_hits}")
    print("  [OK] Zero audio, zero transcripts (.jsonl), zero model weights, zero internal tokens, zero CJK in JSONs.")


def main() -> None:
    verify_metrics()
    audit_privacy()
    print("\nALL VERIFICATION AND PRIVACY CHECKS PASSED.")


if __name__ == "__main__":
    main()
