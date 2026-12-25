#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Safety-critical entity audit on G110 diving checklist (acronyms, numerals/valve IDs,
polarity/state commands), utterance CER tail-risk (P50/P90/P95/P99/max), worsened-utterance
taxonomy, and Excluded-315 MNAR selection-bias audit.
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from common import GROUPS, load_utterances, normalize_text, save_json, score_pair  # noqa: E402

EXP = REPO / "results" / "exp"

ACRONYM_RE = re.compile(r"(?:BIBS|DDC[0-9]?|ICU|LOCK|SDC|TUP|O2|CO2|H2O|HE|CCTV|UPS|ECU)", re.IGNORECASE)
NUMERAL_RE = re.compile(r"[零一二三四五六七八九十百千万两0-9]+")
POLARITY_TOKENS = ("开", "关", "正常", "异常", "不", "无", "未", "禁", "停")


def load_hyp_map(path: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            out[str(r["id"])] = str(r.get("hyp", ""))
    return out


def _multiset_recall(ref_tokens: List[str], hyp_tokens: List[str]) -> tuple[int, int, int]:
    """Return (matched, ref_total, hyp_extra)."""
    rc = Counter(t.upper() for t in ref_tokens)
    hc = Counter(t.upper() for t in hyp_tokens)
    matched = sum(min(rc[k], hc[k]) for k in rc)
    ref_tot = sum(rc.values())
    hyp_extra = sum(max(0, hc[k] - rc[k]) for k in hc)
    return matched, ref_tot, hyp_extra


def audit_g110_entities(utts: Sequence[Any], hyp_map: Dict[str, str]) -> Dict[str, Any]:
    g110 = [u for u in utts if u.group == "G110"]
    acr_m = acr_r = acr_fp = 0
    num_m = num_r = num_fp = 0
    pol_m = pol_r = pol_fp = 0
    utt_cers = []

    for u in g110:
        r_norm = normalize_text(u.text)
        h_norm = normalize_text(hyp_map[u.uid])
        s, d, i, n = score_pair(u.text, hyp_map[u.uid])
        utt_cers.append((s + d + i) / max(n, 1))

        m, rt, fp = _multiset_recall(ACRONYM_RE.findall(r_norm), ACRONYM_RE.findall(h_norm))
        acr_m += m
        acr_r += rt
        acr_fp += fp

        m, rt, fp = _multiset_recall(NUMERAL_RE.findall(r_norm), NUMERAL_RE.findall(h_norm))
        num_m += m
        num_r += rt
        num_fp += fp

        r_pol = [tok for tok in POLARITY_TOKENS for _ in range(r_norm.count(tok))]
        h_pol = [tok for tok in POLARITY_TOKENS for _ in range(h_norm.count(tok))]
        m, rt, fp = _multiset_recall(r_pol, h_pol)
        pol_m += m
        pol_r += rt
        pol_fp += fp

    def _stats(m: int, rt: int, fp: int) -> Dict[str, Any]:
        rec = m / rt if rt else 1.0
        prec = m / (m + fp) if (m + fp) else 1.0
        return {
            "matched": m,
            "ref_total": rt,
            "hyp_false_pos": fp,
            "recall": round(rec, 4),
            "precision": round(prec, 4),
            "miss_rate": round(1.0 - rec, 4),
        }

    arr = np.asarray(utt_cers, dtype=np.float64)
    return {
        "n_g110": len(g110),
        "acronyms": _stats(acr_m, acr_r, acr_fp),
        "numerals": _stats(num_m, num_r, num_fp),
        "polarity_state": _stats(pol_m, pol_r, pol_fp),
        "tail_risk_utt_cer": {
            "mean": round(float(arr.mean()), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p90": round(float(np.percentile(arr, 90)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "p99": round(float(np.percentile(arr, 99)), 4),
            "max": round(float(arr.max()), 4),
        },
    }


def audit_worsened_g110(utts: Sequence[Any], base_map: Dict[str, str], cand_map: Dict[str, str]) -> Dict[str, Any]:
    g110 = [u for u in utts if u.group == "G110"]
    worsened = []
    improved = 0
    numeral_corrupted = 0
    polarity_corrupted = 0
    for u in g110:
        sb, db, ib, n = score_pair(u.text, base_map[u.uid])
        sc, dc, ic, _ = score_pair(u.text, cand_map[u.uid])
        eb, ec = sb + db + ib, sc + dc + ic
        if ec < eb:
            improved += 1
        elif ec > eb:
            r_norm = normalize_text(u.text)
            b_norm = normalize_text(base_map[u.uid])
            c_norm = normalize_text(cand_map[u.uid])
            b_nm = _multiset_recall(NUMERAL_RE.findall(r_norm), NUMERAL_RE.findall(b_norm))[0]
            c_nm = _multiset_recall(NUMERAL_RE.findall(r_norm), NUMERAL_RE.findall(c_norm))[0]
            if c_nm < b_nm:
                numeral_corrupted += 1
            r_pol = [tok for tok in POLARITY_TOKENS for _ in range(r_norm.count(tok))]
            b_pm = _multiset_recall(r_pol, [tok for tok in POLARITY_TOKENS for _ in range(b_norm.count(tok))])[0]
            c_pm = _multiset_recall(r_pol, [tok for tok in POLARITY_TOKENS for _ in range(c_norm.count(tok))])[0]
            if c_pm < b_pm:
                polarity_corrupted += 1
            worsened.append({
                "id": u.uid,
                "speaker": u.speaker_id,
                "err_base": eb,
                "err_cand": ec,
                "delta_err": ec - eb,
                "ref_len": n,
                "ref": r_norm,
                "base": b_norm,
                "cand": c_norm,
            })
    worsened.sort(key=lambda x: -x["delta_err"])
    return {
        "n_improved": improved,
        "n_worsened": len(worsened),
        "numeral_corrupted_count": numeral_corrupted,
        "polarity_corrupted_count": polarity_corrupted,
        "worst_cases": worsened[:25],
    }


def audit_mnar_excluded(utts: Sequence[Any], hyp_map: Dict[str, str]) -> Dict[str, Any]:
    def _subset_cer(sub: Sequence[Any]) -> Dict[str, Any]:
        e = n = 0
        by_g: Dict[str, List[int]] = {g: [0, 0] for g in GROUPS}
        for u in sub:
            s, d, i, nn = score_pair(u.text, hyp_map[u.uid])
            e += s + d + i
            n += nn
            by_g[u.group][0] += s + d + i
            by_g[u.group][1] += nn
        return {
            "n_utts": len(sub),
            "n_chars": n,
            "micro_cer": round(e / max(n, 1), 6),
            "by_group": {g: round(by_g[g][0] / max(by_g[g][1], 1), 6) for g in GROUPS},
        }

    paired = [u for u in utts if u.paired]
    excl = [u for u in utts if not u.paired]
    sp = _subset_cer(paired)
    se = _subset_cer(excl)
    return {
        "paired_2269": sp,
        "excluded_315": se,
        "difficulty_ratio_excl_over_paired": round(se["micro_cer"] / max(sp["micro_cer"], 1e-9), 3),
    }


def audit_full_tail_risk(utts: Sequence[Any], hyp_map: Dict[str, str]) -> Dict[str, Any]:
    cers = []
    for u in utts:
        s, d, i, n = score_pair(u.text, hyp_map[u.uid])
        cers.append((s + d + i) / max(n, 1))
    arr = np.asarray(cers, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "max": round(float(arr.max()), 4),
    }


def main() -> None:
    utts = load_utterances()
    d2_dir = EXP / "d2_clean"
    if not d2_dir.is_dir():
        d2_dir = EXP / "d2"
    print(f"Auditing safety & MNAR using GEC dir: {d2_dir.relative_to(REPO)}")

    systems: Dict[str, Path] = {
        "origphase_zs": EXP / "b_mbr" / "hyp_qwen3_e1b_a2.00.jsonl",
        "randgl190_zs": EXP / "b_mbr" / "hyp_qwen3_e1gl_a1.90.jsonl",
        "rover_zerotrain27": EXP / "b_mbr" / "hyp_rover_hetero_bal.jsonl",
    }
    for key, fname in [
        ("gec_raw", "hyp_gec_raw_zerotrain27_clean.jsonl"),
        ("gec_gated_std", "hyp_gec_gated_zerotrain27_clean.jsonl"),
        ("gec_gated_safe", "hyp_gec_gated_zerotrain27_clean_safe.jsonl"),
    ]:
        p = d2_dir / fname
        if p.is_file():
            systems[key] = p

    out: Dict[str, Any] = {"g110_entities": {}, "full_tail_risk": {}, "mnar_excluded_315": {}, "g110_worsened": {}}
    loaded = {k: load_hyp_map(p) for k, p in systems.items() if p.is_file()}
    for k, hm in loaded.items():
        out["g110_entities"][k] = audit_g110_entities(utts, hm)
        out["full_tail_risk"][k] = audit_full_tail_risk(utts, hm)
        out["mnar_excluded_315"][k] = audit_mnar_excluded(utts, hm)
        ge = out["g110_entities"][k]
        print(
            f"  [{k:18s}] G110 acr_rec={ge['acronyms']['recall']:.3f} "
            f"num_rec={ge['numerals']['recall']:.3f} pol_rec={ge['polarity_state']['recall']:.3f} "
            f"p95={ge['tail_risk_utt_cer']['p95']:.3f} MNAR_ratio={out['mnar_excluded_315'][k]['difficulty_ratio_excl_over_paired']:.2f}x"
        )

    if "rover_zerotrain27" in loaded:
        for k in ("gec_raw", "gec_gated_std", "gec_gated_safe"):
            if k in loaded:
                w = audit_worsened_g110(utts, loaded["rover_zerotrain27"], loaded[k])
                out["g110_worsened"][k] = w
                print(
                    f"  [G110 worsened {k}] imp={w['n_improved']} wors={w['n_worsened']} "
                    f"num_corrupt={w['numeral_corrupted_count']} pol_corrupt={w['polarity_corrupted_count']}"
                )

    save_json(out, EXP / "oe_safety_and_mnar_audit.json")
    print("Saved results/exp/oe_safety_and_mnar_audit.json")


if __name__ == "__main__":
    main()
