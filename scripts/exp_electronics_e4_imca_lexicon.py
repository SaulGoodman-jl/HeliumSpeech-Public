#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Experiment E4 for MDPI Electronics:
Open-Vocabulary Standardized IMCA Equipment-Code Lexicon + Full 4-Group
False-Positive & Safety-Entity Audit (Zero Checklist Text, Strictly Opaque IDs).

Evaluates adding ONLY the 9 universal saturation-diving equipment acronyms from
IMCA D 024 / NORSOK U-100 (BIBS, DDC, TUP, LOCK, ICU, SDC, DSV, O2, CO2) to the
Mode II Decoupled Hybrid prompt across ALL 2,584 utterances across ALL 4 groups:
  - G110 (operational diving checklist): acronym recall/precision, numeral/polarity
    recall, diver H09 check (contrasted against closed-set snapping), P95 CER.
  - G100, G120, G83 (negative controls: prose & classical verse): false-positive
    IMCA acronym insertion audit & CER impact.
"""
from __future__ import annotations

import json
import re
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
from common import GROUPS, load_utterances, normalize_text, save_json, score_pair  # noqa: E402
from exp_oe_safety_audit import ACRONYM_RE, audit_g110_entities, audit_worsened_g110  # noqa: E402

GROUP_LABEL = {"G100": "G100", "G120": "G120", "G110": "G110", "G83": "G83"}
IMCA_RE = re.compile(r"(?:BIBS|DDC[0-9]?|TUP|LOCK|ICU|SDC|DSV|O2|CO2)", re.IGNORECASE)

BASE_HINT = (
    "Items in each batch are consecutive utterances from the same continuous recording session. "
    "Use neighboring utterances as natural discourse and terminology context (e.g., recurring "
    "technical abbreviations, names, or literary register), while strictly preserving each "
    "utterance's own spoken pronunciation and character count."
)
IMCA_HINT = (
    BASE_HINT
    + " In offshore diving communications, standardized IMCA D 024 / NORSOK U-100 "
      "saturation-diving equipment acronyms (BIBS, DDC, TUP, LOCK, ICU, SDC, DSV, O2, CO2) "
      "may appear when phonetically consistent with the spoken audio; never introduce technical "
      "acronyms into general prose or classical verse."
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


def eval_system(utts: Sequence[Any], hyp_map: Dict[str, str], base_map: Dict[str, str]) -> Dict[str, Any]:
    by_g = {g: [0, 0] for g in GROUPS}
    by_s = defaultdict(lambda: [0, 0])
    by_s_b = defaultdict(lambda: [0, 0])
    tot_e = tot_n = 0
    spk_grp = {}
    non_g110_fp_utts = []
    for u in utts:
        s, d, i, n = score_pair(u.text, hyp_map[u.uid])
        sb, db, ib, _ = score_pair(u.text, base_map[u.uid])
        tot_e += s + d + i
        tot_n += n
        by_g[u.group][0] += s + d + i
        by_g[u.group][1] += n
        by_s[u.speaker_id][0] += s + d + i
        by_s[u.speaker_id][1] += n
        by_s_b[u.speaker_id][0] += sb + db + ib
        by_s_b[u.speaker_id][1] += n
        spk_grp[u.speaker_id] = u.group
        if u.group != "G110":
            ref_toks = set(t.upper() for t in IMCA_RE.findall(normalize_text(u.text)))
            hyp_toks = [t.upper() for t in IMCA_RE.findall(normalize_text(hyp_map[u.uid]))]
            spurious = [t for t in hyp_toks if t not in ref_toks]
            if spurious:
                non_g110_fp_utts.append({"uid": u.uid, "group": GROUP_LABEL[u.group], "spurious": spurious})

    g_cer = {GROUP_LABEL[g]: by_g[g][0] / by_g[g][1] * 100 for g in GROUPS}
    spks = sorted(by_s)
    diffs = np.array([by_s[s][0] / by_s[s][1] - by_s_b[s][0] / by_s_b[s][1] for s in spks])
    n_imp = int(np.sum(diffs < -1e-9))
    try:
        w_p = float(wilcoxon(diffs, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        w_p = 1.0

    by_gs = {g: [] for g in GROUPS}
    for s in spks:
        by_gs[spk_grp[s]].append((by_s[s][0], by_s_b[s][0], by_s[s][1]))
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

    paired = [u for u in utts if u.paired]
    pe = pn = 0
    pg = {g: [0, 0] for g in GROUPS}
    for u in paired:
        s, d, i, n = score_pair(u.text, hyp_map[u.uid])
        pe += s + d + i
        pn += n
        pg[u.group][0] += s + d + i
        pg[u.group][1] += n
    p_gcer = {GROUP_LABEL[g]: pg[g][0] / pg[g][1] * 100 for g in GROUPS}

    return {
        "full_2584": {
            "micro": round(tot_e / tot_n * 100, 2),
            "macro4": round(sum(g_cer.values()) / 4.0, 2),
            "macro3": round(sum(g_cer[g] for g in ("G100", "G120", "G110")) / 3.0, 2),
            "by_group": {k: round(v, 2) for k, v in g_cer.items()},
            "h09_cer": round(by_s["H09"][0] / by_s["H09"][1] * 100, 2),
        },
        "paired_2269": {
            "micro": round(pe / pn * 100, 2),
            "macro4": round(sum(p_gcer.values()) / 4.0, 2),
            "macro3": round(sum(p_gcer[g] for g in ("G100", "G120", "G110")) / 3.0, 2),
        },
        "vs_base_hybrid": {
            "p_cl_macro4": round(min(p_cl, 1.0), 4),
            "n_improved_speakers": n_imp,
            "wilcoxon_p": round(w_p, 4),
        },
        "non_g110_false_pos_acronyms": {
            "n_utts_with_spurious_imca": len(non_g110_fp_utts),
            "examples": non_g110_fp_utts[:10],
        },
        "g110_safety_entities": audit_g110_entities(utts, hyp_map),
    }


def main() -> None:
    utts = load_utterances()
    primary = EXP / "b_tta" / "hyp_rover_b1_v2_grp_zs_fr.jsonl"
    tag = "hybrid_imca_lexicon_clean"
    tag_safe = "hybrid_imca_lexicon_safe"

    cmd = [
        PY, str(REPO / "scripts" / "exp_d2_pinyin_gec.py"),
        "--out-dir", str(OUT_DIR),
        "--api-base", "http://127.0.0.1:11434/v1",
        "--model", "qwen4:35b-a3b",
        "--batch-size", "15", "--workers", "1", "--timeout", "180", "--max-retries", "4",
        "--min-pinyin-sim", "0.55", "--max-len-diff-ratio", "0.30", "--max-edit-ratio", "0.50",
        "--opaque-ids", "--ollama-no-think", "--chronological",
        "--primary-hyp", str(primary),
        "--alt-hyps", ZS_ALTS,
        "--domain-hint", IMCA_HINT,
        "--tag", tag,
    ]
    print("[E4] Running open-vocabulary IMCA equipment-code GEC across ALL 2,584 utts...")
    subprocess.run(cmd, cwd=str(REPO), check=True)

    # Re-gate with Safety Numeral/Polarity Guard (CPU <1s)
    import shutil
    shutil.copy2(OUT_DIR / f"raw_gec_{tag}.jsonl", OUT_DIR / f"raw_gec_{tag_safe}.jsonl")
    cmd_safe = [
        PY, str(REPO / "scripts" / "exp_d2_pinyin_gec.py"),
        "--out-dir", str(OUT_DIR),
        "--api-base", "http://127.0.0.1:11434/v1",
        "--model", "qwen4:35b-a3b",
        "--batch-size", "15",
        "--min-pinyin-sim", "0.55", "--max-len-diff-ratio", "0.30", "--max-edit-ratio", "0.50",
        "--opaque-ids", "--re-gate-only", "--safety-numeral-guard",
        "--primary-hyp", str(primary),
        "--tag", tag_safe,
    ]
    subprocess.run(cmd_safe, cwd=str(REPO), check=True)

    h_base_hyb = load_hyp_map(EXP / "d2_clean" / "hyp_gec_gated_tta17_zs_alts_clean.jsonl")
    h_imca_raw = load_hyp_map(OUT_DIR / f"hyp_gec_raw_{tag}.jsonl")
    h_imca_std = load_hyp_map(OUT_DIR / f"hyp_gec_gated_{tag}.jsonl")
    h_imca_safe = load_hyp_map(OUT_DIR / f"hyp_gec_gated_{tag_safe}.jsonl")
    h_primary = load_hyp_map(primary)

    # Also compute exact G110 entities for base Decoupled Hybrid (for direct comparison!)
    summary = {
        "base_hybrid_no_lexicon": eval_system(utts, h_base_hyb, h_base_hyb),
        "imca_lexicon_raw": eval_system(utts, h_imca_raw, h_base_hyb),
        "imca_lexicon_std_gate": eval_system(utts, h_imca_std, h_base_hyb),
        "imca_lexicon_safety_guard": eval_system(utts, h_imca_safe, h_base_hyb),
        "g110_worsened_vs_primary": {
            "base_hybrid": {k: v for k, v in audit_worsened_g110(utts, h_primary, h_base_hyb).items() if k != "examples"},
            "imca_std_gate": {k: v for k, v in audit_worsened_g110(utts, h_primary, h_imca_std).items() if k != "examples"},
            "imca_safety_guard": {k: v for k, v in audit_worsened_g110(utts, h_primary, h_imca_safe).items() if k != "examples"},
        },
    }
    out_path = OUT_DIR / "e4_imca_lexicon_audit.json"
    save_json(summary, out_path)
    print("\n=== E4 OPEN-VOCABULARY IMCA LEXICON AUDIT SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
