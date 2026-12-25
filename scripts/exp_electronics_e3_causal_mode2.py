#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Experiment E3 for MDPI Electronics:
Strictly Causal End-to-End Mode II Pipeline (Zero Future Leakage).

1. Runs strictly causal Chamber-50/50 TTA (adapt on chronological first 50% of each
   chamber only) and decodes all 5 adapted student views on the unseen second half
   (1,295 utterances).
2. Fuses 5 causal TTA views + 5 zero-shot Qwen core views + 7 FireRed views (17-view
   ROVER, exact 1.0:0.6 weights) on the unseen 1,295 utterances.
3. Runs strictly opaque-ID (u01-u15) chronological Qwen4-35B-A3B GEC with the 4
   already-decoded zero-shot diverse alternatives + fuzzy-pinyin gating.
4. Evaluates head-to-head against Zero-Train 27v+Qwen4, Transductive Hybrid, and
   Paired Normal-Air references strictly on the unseen 1,295 utterances (and paired
   subset) with speaker-clustered bootstrap and Wilcoxon tests.
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "results" / "exp"
OUT_DIR = EXP / "electronics"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PY = sys.executable

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from common import GROUPS, load_utterances, save_json, save_jsonl, score_pair  # noqa: E402
from exp_b1_qwen3_tta import build_unit_tasks  # noqa: E402
from exp_oe_prep_controls import load_hyp_view, run_weighted_rover  # noqa: E402

GROUP_LABEL = {"G100": "G100", "G120": "G120", "G110": "G110", "G83": "G83"}
CORE5 = ["e1gl_a1.85", "e1gl_a1.90", "e1gl_a2.00", "e1b_a2.00", "e1b_a2.20"]
HINT = (
    "Items in each batch are consecutive utterances from the same continuous recording session. "
    "Use neighboring utterances as natural discourse and terminology context (e.g., recurring "
    "technical abbreviations, names, or literary register), while strictly preserving each "
    "utterance's own spoken pronunciation and character count."
)
ZS_ALTS = (
    "q190:results/exp/b_mbr/hyp_qwen3_e1gl_a1.90.jsonl,"
    "q200:results/exp/b_mbr/hyp_qwen3_e1gl_a2.00.jsonl,"
    "qb220:results/exp/b_mbr/hyp_qwen3_e1b_a2.20.jsonl,"
    "fr190:results/exp/b_mbr/hyp_firered_e1gl_a1.90.jsonl"
)


def load_hyp_map(path: Path) -> Dict[str, str]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            out[str(r.get("id") or r.get("uid"))] = str(r.get("hyp", ""))
    return out


def score_and_compare(eval_utts: Sequence[Any], hyp_map: Dict[str, str], ref_map: Dict[str, str] | None = None) -> Dict[str, Any]:
    by_g = {g: [0, 0] for g in GROUPS}
    by_s = defaultdict(lambda: [0, 0])
    tot_e = tot_n = 0
    for u in eval_utts:
        s, d, i, n = score_pair(u.text, hyp_map[u.uid])
        e = s + d + i
        tot_e += e
        tot_n += n
        by_g[u.group][0] += e
        by_g[u.group][1] += n
        by_s[u.speaker_id][0] += e
        by_s[u.speaker_id][1] += n
    g_cer = {GROUP_LABEL[g]: by_g[g][0] / by_g[g][1] * 100 for g in GROUPS}
    res: Dict[str, Any] = {
        "n_utts": len(eval_utts),
        "micro": round(tot_e / tot_n * 100, 2),
        "macro4": round(sum(g_cer.values()) / 4.0, 2),
        "macro3": round(sum(g_cer[g] for g in ("G100", "G120", "G110")) / 3.0, 2),
        "by_group": {k: round(v, 2) for k, v in g_cer.items()},
    }
    if ref_map is not None:
        by_s_r = defaultdict(lambda: [0, 0])
        spk_grp = {}
        for u in eval_utts:
            s, d, i, n = score_pair(u.text, ref_map[u.uid])
            by_s_r[u.speaker_id][0] += s + d + i
            by_s_r[u.speaker_id][1] += n
            spk_grp[u.speaker_id] = u.group
        spks = sorted(by_s)
        diffs = np.array([by_s[s][0] / by_s[s][1] - by_s_r[s][0] / by_s_r[s][1] for s in spks])
        n_imp = int(np.sum(diffs < -1e-9))
        try:
            w_p = float(wilcoxon(diffs, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            w_p = 1.0
        by_gs = {g: [] for g in GROUPS}
        for s in spks:
            by_gs[spk_grp[s]].append((by_s[s][0], by_s_r[s][0], by_s[s][1]))
        rng = np.random.default_rng(42)
        bdiffs = np.empty(10000, dtype=np.float64)
        for b in range(10000):
            da = db = 0.0
            for g in GROUPS:
                arr = by_gs[g]
                idx = rng.integers(0, len(arr), size=len(arr))
                da += sum(arr[k][0] for k in idx) / sum(arr[k][2] for k in idx)
                db += sum(arr[k][1] for k in idx) / sum(arr[k][2] for k in idx)
            bdiffs[b] = (da - db) / 4.0
        p_cl = max(float(2.0 * min(np.mean(bdiffs <= 0.0), np.mean(bdiffs >= 0.0))), 2.0 / 10000)
        ref_m4 = np.mean([sum(x[1] for x in by_gs[g]) / sum(x[2] for x in by_gs[g]) * 100 for g in GROUPS])
        res["vs_ref"] = {
            "delta_macro4_pp": round(res["macro4"] - ref_m4, 2),
            "p_cl": round(min(p_cl, 1.0), 4),
            "n_improved_speakers": n_imp,
            "wilcoxon_p": round(w_p, 4),
        }
    return res


def main() -> None:
    utts = load_utterances()
    tasks, _ = build_unit_tasks("group_split50_chrono", utts, calib_k=0)
    eval_utts = [u for t in tasks for u in t.eval]
    eval_uids = [u.uid for u in eval_utts]
    paired_eval_utts = [u for u in eval_utts if u.paired]
    print(f"[E3] Unseen chronological second half: {len(eval_utts)} utts ({len(paired_eval_utts)} paired)")

    # Step 1: Decode all 5 strictly causal Chamber-50/50 TTA views if not already present
    tag_b1 = "elec_ch50_5views"
    expected_hyps = [EXP / "b_tta" / f"hyp_{tag_b1}_group_split50_chrono_{v}.jsonl" for v in CORE5]
    if not all(p.exists() for p in expected_hyps):
        cmd = [
            PY, str(REPO / "scripts" / "exp_b1_qwen3_tta.py"),
            "--protocol", "group_split50_chrono",
            "--tune-scope", "audio_only",
            "--pseudo-pool", "results/exp/b_mbr/pseudo_pool.jsonl",
            "--train-views", ",".join(CORE5),
            "--eval-views", ",".join(CORE5),
            "--epochs", "4", "--lr", "5e-5",
            "--lambda-ce", "1.0", "--lambda-kl", "1.0", "--kl-temp", "1.5",
            "--tag", tag_b1,
        ]
        print("[E3] Running strictly causal Chamber-50/50 5-view decoding...")
        subprocess.run(cmd, cwd=str(REPO), check=True)
    else:
        print("[E3] Reusing existing 5 causal TTA views.")

    # Step 2: Build Strictly Causal 17-View TTA ROVER (5 causal TTA + 5 ZS core + 7 FireRed)
    q_causal = [load_hyp_view(f"causal_{v}", v, "qwen3_tta", EXP / "b_tta" / f"hyp_{tag_b1}_group_split50_chrono_{v}.jsonl") for v in CORE5]
    q_zs5 = [load_hyp_view(f"zs_{v}", v, "qwen3", EXP / "b_mbr" / f"hyp_qwen3_{v}.jsonl") for v in CORE5]
    fr_files = [
        ("e1b_a2.00", EXP / "b_mbr" / "hyp_firered_e1b_a2.00.jsonl"),
        ("e1b_a2.20", EXP / "b_mbr" / "hyp_firered_e1b_a2.20.jsonl"),
        ("e1gl_a1.80", EXP / "b_mbr" / "hyp_firered_e1gl_a1.80.jsonl"),
        ("e1gl_a1.90", EXP / "b_mbr" / "hyp_firered_e1gl_a1.90.jsonl"),
        ("e1gl_a2.00", EXP / "a1" / "hyp_fireredasr2_aed_e1gl.jsonl"),
        ("e1gl_a2.20", EXP / "b_mbr" / "hyp_firered_e1gl_a2.20.jsonl"),
        ("e1initgl8_a2.00", EXP / "b_mbr" / "hyp_firered_e1initgl8_a2.00.jsonl"),
    ]
    fviews = [load_hyp_view(f"fr_{var}", var, "firered", p) for var, p in fr_files]

    _, rov_causal17, dp_sec = run_weighted_rover(eval_uids, q_causal + q_zs5, fviews, fire_total=0.6)
    rover_path = OUT_DIR / "hyp_rover_causal_tta17_unseen1295.jsonl"
    save_jsonl([{"id": uid, "hyp": rov_causal17[uid]} for uid in eval_uids], rover_path)
    print(f"[E3] Causal 17v ROVER built in {dp_sec:.2f}s -> {rover_path.name}")

    # Step 3: Run clean opaque-ID Qwen4-35B-A3B GEC with ZS diverse alts
    gec_tag = "causal_tta17_zs_alts_unseen1295"
    gec_cmd = [
        PY, str(REPO / "scripts" / "exp_d2_pinyin_gec.py"),
        "--out-dir", str(OUT_DIR),
        "--api-base", "http://127.0.0.1:11434/v1",
        "--model", "qwen4:35b-a3b",
        "--batch-size", "15", "--workers", "1", "--timeout", "180", "--max-retries", "4",
        "--min-pinyin-sim", "0.55", "--max-len-diff-ratio", "0.30", "--max-edit-ratio", "0.50",
        "--opaque-ids", "--ollama-no-think", "--chronological",
        "--primary-hyp", str(rover_path),
        "--alt-hyps", ZS_ALTS,
        "--domain-hint", HINT,
        "--tag", gec_tag,
    ]
    print("[E3] Running opaque-ID Qwen4 GEC on Strictly Causal 17v ROVER (1,295 unseen utts)...")
    subprocess.run(gec_cmd, cwd=str(REPO), check=True)

    # Step 4: Apples-to-apples comparison on unseen 1,295 utts (and paired unseen subset)
    h_causal_rov = load_hyp_map(rover_path)
    h_causal_gec = load_hyp_map(OUT_DIR / f"hyp_gec_gated_{gec_tag}.jsonl")
    h_causal_raw = load_hyp_map(OUT_DIR / f"hyp_gec_raw_{gec_tag}.jsonl")
    h_zt27_gec = load_hyp_map(EXP / "d2_clean" / "hyp_gec_gated_zerotrain27_clean.jsonl")
    h_trans_hyb = load_hyp_map(EXP / "d2_clean" / "hyp_gec_gated_tta17_zs_alts_clean.jsonl")
    h_zs_gl190 = load_hyp_map(EXP / "b_mbr" / "hyp_qwen3_e1gl_a1.90.jsonl")
    h_air_zs = load_hyp_map(EXP / "a1" / "hyp_qwen3_asr_1.7b_auto_normal.jsonl")
    h_air_gec = load_hyp_map(EXP / "d2_clean" / "hyp_gec_gated_normal_air_clean.jsonl")

    summary = {
        "n_unseen_total": len(eval_utts),
        "n_unseen_paired": len(paired_eval_utts),
        "unseen_1295": {
            "RandGL32_a1.90_ZS": score_and_compare(eval_utts, h_zs_gl190),
            "Causal_TTA17_ROVER_pure": score_and_compare(eval_utts, h_causal_rov),
            "ZeroTrain_27v_Qwen4": score_and_compare(eval_utts, h_zt27_gec),
            "Causal_Hybrid_Raw": score_and_compare(eval_utts, h_causal_raw, h_zt27_gec),
            "Causal_Hybrid_Gated_vs_ZT27": score_and_compare(eval_utts, h_causal_gec, h_zt27_gec),
            "Causal_Hybrid_Gated_vs_Transductive": score_and_compare(eval_utts, h_causal_gec, h_trans_hyb),
            "Transductive_Hybrid_Gated": score_and_compare(eval_utts, h_trans_hyb, h_zt27_gec),
        },
        "unseen_paired": {
            "Normal_Air_ZS": score_and_compare(paired_eval_utts, h_air_zs),
            "Normal_Air_Qwen4_GEC": score_and_compare(paired_eval_utts, h_air_gec),
            "ZeroTrain_27v_Qwen4": score_and_compare(paired_eval_utts, h_zt27_gec, h_air_zs),
            "Causal_Hybrid_Gated_vs_AirZS": score_and_compare(paired_eval_utts, h_causal_gec, h_air_zs),
            "Causal_Hybrid_Gated_vs_ZT27": score_and_compare(paired_eval_utts, h_causal_gec, h_zt27_gec),
            "Transductive_Hybrid_Gated": score_and_compare(paired_eval_utts, h_trans_hyb, h_air_zs),
        },
    }
    out_path = OUT_DIR / "e3_causal_mode2_summary.json"
    save_json(summary, out_path)
    print("\n=== E3 STRICTLY CAUSAL END-TO-END MODE II SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
