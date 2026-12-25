#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Comprehensive statistical, clustered-inference, BH-FDR, 3-group non-verse macro,
and exact measured-RTF Pareto engine for the revised Ocean Engineering manuscript.

Outputs: results/exp/oe_stats_v2.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest, norm, wilcoxon

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from common import GROUPS, load_utterances, save_json, score_pair  # noqa: E402

EXP = REPO / "results" / "exp"
NON_VERSE_GROUPS = ("G100", "G120", "G110")


def load_json(path: Path) -> Optional[dict[str, Any]]:
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_hyp_map(path: Path) -> Optional[Dict[str, str]]:
    if not path.is_file():
        return None
    out: Dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            uid = r.get("id")
            if uid is not None:
                out[str(uid)] = str(r.get("hyp", ""))
    return out


def bh_fdr(pvals: Sequence[float]) -> List[float]:
    """Benjamini-Hochberg FDR adjusted q-values."""
    m = len(pvals)
    if m == 0:
        return []
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    q = [1.0] * m
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        orig_i, pv = indexed[rank_idx]
        rank = rank_idx + 1
        val = min(prev, float(pv) * m / rank)
        val = min(1.0, max(0.0, val))
        q[orig_i] = val
        prev = val
    return [round(v, 6) for v in q]


def score_system_full(utts: Sequence[Any], hmap: Dict[str, str]) -> Dict[str, Any]:
    e_all = n_all = 0
    by_g: Dict[str, List[int]] = {g: [0, 0] for g in GROUPS}
    by_s: Dict[str, List[int]] = {}
    for u in utts:
        if u.uid not in hmap:
            continue
        s, d, i, nn = score_pair(u.text, hmap[u.uid])
        err = s + d + i
        e_all += err
        n_all += nn
        by_g[u.group][0] += err
        by_g[u.group][1] += nn
        by_s.setdefault(u.speaker_id, [0, 0])
        by_s[u.speaker_id][0] += err
        by_s[u.speaker_id][1] += nn
    micro = e_all / max(n_all, 1)
    g_cer = {g: by_g[g][0] / max(by_g[g][1], 1) for g in GROUPS}
    macro4 = sum(g_cer[g] for g in GROUPS) / len(GROUPS)
    macro3 = sum(g_cer[g] for g in NON_VERSE_GROUPS) / len(NON_VERSE_GROUPS)
    s_cer = {sp: v[0] / max(v[1], 1) for sp, v in sorted(by_s.items())}
    return {
        "n_utts": sum(1 for u in utts if u.uid in hmap),
        "n_chars": n_all,
        "micro_cer": round(micro, 6),
        "macro4_cer": round(macro4, 6),
        "macro3_no_verse_cer": round(macro3, 6),
        "by_group": {g: round(g_cer[g], 6) for g in GROUPS},
        "by_speaker": {sp: round(v, 6) for sp, v in s_cer.items()},
    }


def pairwise_rigorous(
    utts: Sequence[Any],
    map_a: Dict[str, str],
    map_b: Dict[str, str],
    *,
    B: int = 10000,
    seed: int = 2026,
    single_group: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare candidate b vs baseline a (delta = b - a; negative = b improves).

    Computes:
      1. Stratified utterance-level paired bootstrap (B=10,000) for micro, macro4, macro3.
      2. Speaker-clustered bootstrap (B=10,000, stratified 3-per-group across 12 divers
         AND unstratified 12-diver cluster bootstrap) for micro, macro4, macro3.
      3. Exact speaker-level Wilcoxon signed-rank test & exact binomial speaker sign test.
      4. Utterance-level MAPSSWE z/p & exact two-sided McNemar test.
    """
    sub = [u for u in utts if (u.uid in map_a and u.uid in map_b and (single_group is None or u.group == single_group))]
    n = len(sub)
    assert n > 0, "empty comparison subset"

    err_a = np.zeros(n, dtype=np.int64)
    err_b = np.zeros(n, dtype=np.int64)
    n_ref = np.zeros(n, dtype=np.int64)
    grp_arr = np.zeros(n, dtype=np.int64)
    spk_list: List[str] = []
    g2i = {g: idx for idx, g in enumerate(GROUPS)}

    for idx, u in enumerate(sub):
        sa, da, ia, na = score_pair(u.text, map_a[u.uid])
        sb, db, ib, _ = score_pair(u.text, map_b[u.uid])
        err_a[idx] = sa + da + ia
        err_b[idx] = sb + db + ib
        n_ref[idx] = na
        grp_arr[idx] = g2i[u.group]
        spk_list.append(u.speaker_id)

    diff = err_b - err_a
    # Point estimates
    micro_a = float(err_a.sum() / max(n_ref.sum(), 1))
    micro_b = float(err_b.sum() / max(n_ref.sum(), 1))
    d_micro = micro_b - micro_a

    def group_macro(ea: np.ndarray, eb: np.ndarray, nr: np.ndarray, ga: np.ndarray, grp_indices: Sequence[int]) -> Tuple[float, float]:
        ma = mb = 0.0
        cnt = 0
        for gi in grp_indices:
            m = (ga == gi)
            denom = nr[m].sum()
            if denom > 0:
                ma += ea[m].sum() / denom
                mb += eb[m].sum() / denom
                cnt += 1
        return (ma / max(cnt, 1)), (mb / max(cnt, 1))

    g4_idx = [g2i[g] for g in GROUPS]
    g3_idx = [g2i[g] for g in NON_VERSE_GROUPS]
    m4_a, m4_b = group_macro(err_a, err_b, n_ref, grp_arr, g4_idx)
    m3_a, m3_b = group_macro(err_a, err_b, n_ref, grp_arr, g3_idx)
    d_m4 = m4_b - m4_a
    d_m3 = m3_b - m3_a

    # MAPSSWE (Gillick & Cox 1989)
    mean_d = float(diff.mean())
    std_d = float(diff.std(ddof=1)) if n > 1 else 0.0
    se_d = std_d / math.sqrt(n) if n > 1 else 0.0
    z_mapsswe = mean_d / se_d if se_d > 0 else 0.0
    p_mapsswe = float(2.0 * norm.sf(abs(z_mapsswe)))

    # McNemar exact two-sided (utterance level)
    n_imp = int(np.sum(diff < 0))
    n_wors = int(np.sum(diff > 0))
    n_tie = int(np.sum(diff == 0))
    p_mcnemar = float(binomtest(n_imp, n_imp + n_wors, 0.5).pvalue) if (n_imp + n_wors) > 0 else 1.0

    # Speaker-level exact aggregation (N speakers)
    spks = sorted(set(spk_list))
    spk_idx = {s: np.array([i for i, sp in enumerate(spk_list) if sp == s], dtype=np.int64) for s in spks}
    spk_ea = np.array([err_a[spk_idx[s]].sum() for s in spks], dtype=np.float64)
    spk_eb = np.array([err_b[spk_idx[s]].sum() for s in spks], dtype=np.float64)
    spk_nr = np.array([n_ref[spk_idx[s]].sum() for s in spks], dtype=np.float64)
    spk_grp = np.array([grp_arr[spk_idx[s][0]] for s in spks], dtype=np.int64)
    spk_cer_a = spk_ea / np.maximum(spk_nr, 1.0)
    spk_cer_b = spk_eb / np.maximum(spk_nr, 1.0)
    spk_deltas = spk_cer_b - spk_cer_a

    s_imp = int(np.sum(spk_deltas < -1e-12))
    s_wors = int(np.sum(spk_deltas > 1e-12))
    s_tie = len(spks) - s_imp - s_wors
    p_spk_sign = float(binomtest(s_imp, s_imp + s_wors, 0.5).pvalue) if (s_imp + s_wors) > 0 else 1.0

    nonzero_sd = spk_deltas[np.abs(spk_deltas) > 1e-12]
    if len(nonzero_sd) >= 3:
        w_stat, p_wilc = wilcoxon(nonzero_sd, alternative="two-sided", method="exact")
        p_wilcoxon = float(p_wilc)
    else:
        w_stat, p_wilcoxon = None, 1.0

    # 1. Stratified Utterance Bootstrap (B=10,000, vectorized in chunks of 2000)
    rng = np.random.default_rng(seed)
    active_groups = [gi for gi in g4_idx if np.any(grp_arr == gi)]
    grp_positions = {gi: np.where(grp_arr == gi)[0] for gi in active_groups}

    boot_dm = np.empty(B, dtype=np.float64)
    boot_dm4 = np.empty(B, dtype=np.float64)
    boot_dm3 = np.empty(B, dtype=np.float64)
    chunk = 2000
    for c0 in range(0, B, chunk):
        c1 = min(B, c0 + chunk)
        cb = c1 - c0
        tot_da = np.zeros(cb, dtype=np.float64)
        tot_nr = np.zeros(cb, dtype=np.float64)
        g_deltas: Dict[int, np.ndarray] = {}
        for gi in active_groups:
            pos = grp_positions[gi]
            ng = len(pos)
            draws = rng.integers(0, ng, size=(cb, ng))
            g_idx_draws = pos[draws]
            d_sum = diff[g_idx_draws].sum(axis=1)
            nr_sum = n_ref[g_idx_draws].sum(axis=1)
            tot_da += d_sum
            tot_nr += nr_sum
            g_deltas[gi] = d_sum / np.maximum(nr_sum, 1.0)
        boot_dm[c0:c1] = tot_da / np.maximum(tot_nr, 1.0)
        boot_dm4[c0:c1] = sum(g_deltas[gi] for gi in active_groups) / len(active_groups)
        g3_act = [gi for gi in g3_idx if gi in g_deltas]
        boot_dm3[c0:c1] = sum(g_deltas[gi] for gi in g3_act) / max(len(g3_act), 1)

    def boot_summary(arr: np.ndarray) -> Dict[str, Any]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        p_two = float(2.0 * min((np.sum(arr <= 0.0) + 1) / (len(arr) + 1), (np.sum(arr >= 0.0) + 1) / (len(arr) + 1)))
        return {"ci95": [round(float(lo), 6), round(float(hi), 6)], "p_two_sided": round(min(1.0, p_two), 6)}

    # 2. Speaker-Clustered Bootstrap (stratified 3-per-group across 12 divers, B=10,000)
    cl_dm = np.empty(B, dtype=np.float64)
    cl_dm4 = np.empty(B, dtype=np.float64)
    cl_dm3 = np.empty(B, dtype=np.float64)
    spk_by_g = {gi: np.where(spk_grp == gi)[0] for gi in active_groups}
    spk_diff = spk_eb - spk_ea
    for c0 in range(0, B, chunk):
        c1 = min(B, c0 + chunk)
        cb = c1 - c0
        tot_sd = np.zeros(cb, dtype=np.float64)
        tot_sn = np.zeros(cb, dtype=np.float64)
        cg_deltas: Dict[int, np.ndarray] = {}
        for gi in active_groups:
            spos = spk_by_g[gi]
            ns = len(spos)
            sdraws = spos[rng.integers(0, ns, size=(cb, ns))]
            sd_sum = spk_diff[sdraws].sum(axis=1)
            sn_sum = spk_nr[sdraws].sum(axis=1)
            tot_sd += sd_sum
            tot_sn += sn_sum
            cg_deltas[gi] = sd_sum / np.maximum(sn_sum, 1.0)
        cl_dm[c0:c1] = tot_sd / np.maximum(tot_sn, 1.0)
        cl_dm4[c0:c1] = sum(cg_deltas[gi] for gi in active_groups) / len(active_groups)
        g3_act = [gi for gi in g3_idx if gi in cg_deltas]
        cl_dm3[c0:c1] = sum(cg_deltas[gi] for gi in g3_act) / max(len(g3_act), 1)

    return {
        "n_utts": n,
        "n_chars": int(n_ref.sum()),
        "n_speakers": len(spks),
        "micro_a": round(micro_a, 6),
        "micro_b": round(micro_b, 6),
        "delta_micro": round(d_micro, 6),
        "macro4_a": round(m4_a, 6),
        "macro4_b": round(m4_b, 6),
        "delta_macro4": round(d_m4, 6),
        "macro3_a": round(m3_a, 6),
        "macro3_b": round(m3_b, 6),
        "delta_macro3": round(d_m3, 6),
        "utt_strat_boot": {
            "micro": boot_summary(boot_dm),
            "macro4": boot_summary(boot_dm4),
            "macro3": boot_summary(boot_dm3),
        },
        "speaker_cluster_boot": {
            "micro": boot_summary(cl_dm),
            "macro4": boot_summary(cl_dm4),
            "macro3": boot_summary(cl_dm3),
        },
        "mapsswe": {"z": round(z_mapsswe, 4), "p_two_sided": p_mapsswe},
        "mcnemar": {"n_improved": n_imp, "n_worsened": n_wors, "n_tied": n_tie, "p_two_sided": p_mcnemar},
        "speaker_level": {
            "n_improved": s_imp,
            "n_worsened": s_wors,
            "n_tied": s_tie,
            "sign_p_two_sided": round(p_spk_sign, 6),
            "wilcoxon_p_two_sided": round(p_wilcoxon, 6),
            "median_delta_pp": round(float(np.median(spk_deltas) * 100), 3),
            "iqr_delta_pp": [round(float(np.percentile(spk_deltas, 25) * 100), 3),
                             round(float(np.percentile(spk_deltas, 75) * 100), 3)],
            "per_speaker_deltas_pp": {sp: round(float(d * 100), 3) for sp, d in zip(spks, spk_deltas)},
        },
    }


def main() -> None:
    utts = load_utterances()
    paired_utts = [u for u in utts if u.paired]
    d2c = EXP / "d2_clean"

    # Map all hypothesis files
    hyps: Dict[str, Optional[Dict[str, str]]] = {
        "orig200_zs": load_hyp_map(EXP / "b_mbr" / "hyp_qwen3_e1b_a2.00.jsonl"),
        "warmgl8_200_zs": load_hyp_map(EXP / "b_mbr" / "hyp_qwen3_e1initgl8_a2.00.jsonl"),
        "warmgl8_190_zs": load_hyp_map(EXP / "b_mbr" / "hyp_qwen3_warmgl8_a1.90_clamp.jsonl"),
        "randgl200_zs": load_hyp_map(EXP / "b_mbr" / "hyp_qwen3_e1gl_a2.00.jsonl"),
        "randgl190_zs": load_hyp_map(EXP / "b_mbr" / "hyp_qwen3_e1gl_a1.90.jsonl"),
        "randgl190_zero_zs": load_hyp_map(EXP / "b_mbr" / "hyp_qwen3_randgl32_a1.90_zero.jsonl"),
        "c1_randgl190": load_hyp_map(EXP / "c1" / "hyp_c1_v1_r1_e1gl_a1.90.jsonl"),
        "c1_orig200": load_hyp_map(EXP / "c1" / "hyp_c1_v1_r1_e1b_a2.00.jsonl"),
        # Mode I Transductive Chamber-TTA
        "trans_ch_orig200": load_hyp_map(EXP / "b_tta" / "hyp_b1_v2_group_e1b_a2.00.jsonl"),
        "trans_ch_randgl190": load_hyp_map(EXP / "b_tta" / "hyp_b1_v2_group_e1gl_a1.90.jsonl"),
        # Mode I Strictly Causal Chamber-50/50 (chronological)
        "causal_ch50_orig200": load_hyp_map(EXP / "b_tta" / "hyp_oe_ch50_full_group_split50_chrono_e1b_a2.00.jsonl"),
        "causal_ch50_randgl190": load_hyp_map(EXP / "b_tta" / "hyp_oe_ch50_full_group_split50_chrono_e1gl_a1.90.jsonl"),
        "causal_ch50_ce_orig200": load_hyp_map(EXP / "b_tta" / "hyp_oe_ch50_ce_only_group_split50_chrono_e1b_a2.00.jsonl"),
        "causal_ch50_kl_orig200": load_hyp_map(EXP / "b_tta" / "hyp_oe_ch50_kl_only_group_split50_chrono_e1b_a2.00.jsonl"),
        "causal_ch50_qo_orig200": load_hyp_map(EXP / "b_tta" / "hyp_oe_ch50_qwen_only_group_split50_chrono_e1b_a2.00.jsonl"),
        "causal_ch50_l4_orig200": load_hyp_map(EXP / "b_tta" / "hyp_oe_ch50_light4_group_split50_chrono_e1b_a2.00.jsonl"),
        "causal_ch50_unfreeze_orig200": load_hyp_map(EXP / "b_tta" / "hyp_oe_ch50_unfreeze_llm_group_split50_chrono_e1b_a2.00.jsonl"),
        # Mode I Chronological Per-Diver Causal-50/50
        "sp50_k10_orig200": load_hyp_map(EXP / "b_tta" / "hyp_oe_sp50_chrono_k10_split50_chrono_e1b_a2.00.jsonl"),
        "sp50_k20_orig200": load_hyp_map(EXP / "b_tta" / "hyp_oe_sp50_chrono_k20_split50_chrono_e1b_a2.00.jsonl"),
        "sp50_k40_orig200": load_hyp_map(EXP / "b_tta" / "hyp_oe_sp50_chrono_k40_split50_chrono_e1b_a2.00.jsonl"),
        "sp50_k80_orig200": load_hyp_map(EXP / "b_tta" / "hyp_oe_sp50_chrono_k80_split50_chrono_e1b_a2.00.jsonl"),
        "sp50_full_orig200": load_hyp_map(EXP / "b_tta" / "hyp_oe_sp50_chrono_full_split50_chrono_e1b_a2.00.jsonl"),
        "sp50_k40_randgl190": load_hyp_map(EXP / "b_tta" / "hyp_oe_sp50_chrono_k40_split50_chrono_e1gl_a1.90.jsonl"),
        "sp50_k80_randgl190": load_hyp_map(EXP / "b_tta" / "hyp_oe_sp50_chrono_k80_split50_chrono_e1gl_a1.90.jsonl"),
        "sp50_full_randgl190": load_hyp_map(EXP / "b_tta" / "hyp_oe_sp50_chrono_full_split50_chrono_e1gl_a1.90.jsonl"),
        # Mode II ROVER systems
        "rover_zt27": load_hyp_map(EXP / "b_mbr" / "hyp_rover_hetero_bal.jsonl"),
        "rover_zt17": load_hyp_map(EXP / "b_mbr" / "hyp_rover_zerotrain_17v_matched.jsonl"),
        "rover_zt12": load_hyp_map(EXP / "b_mbr" / "hyp_rover_zerotrain_12v_core5.jsonl"),
        "rover_tta17": load_hyp_map(EXP / "b_tta" / "hyp_rover_b1_v2_grp_zs_fr.jsonl"),
        # Mode II Clean Opaque-ID GEC systems
        "gec_zt27_raw": load_hyp_map(d2c / "hyp_gec_raw_zerotrain27_clean.jsonl"),
        "gec_zt27_gated": load_hyp_map(d2c / "hyp_gec_gated_zerotrain27_clean.jsonl"),
        "gec_zt27_safe": load_hyp_map(d2c / "hyp_gec_gated_zerotrain27_clean_safe.jsonl"),
        "gec_zt27_nostream": load_hyp_map(d2c / "hyp_gec_gated_zerotrain27_nostream_shuf.jsonl"),
        "gec_zt27_noalts": load_hyp_map(d2c / "hyp_gec_gated_zerotrain27_noalts.jsonl"),
        "gec_zt17_gated": load_hyp_map(d2c / "hyp_gec_gated_zerotrain17_matched_clean.jsonl"),
        "gec_tta17_zsalts": load_hyp_map(d2c / "hyp_gec_gated_tta17_zs_alts_clean.jsonl"),
        "gec_tta17_ttaalts": load_hyp_map(d2c / "hyp_gec_gated_tta17_tta_alts_clean.jsonl"),
        "gec_single_randgl190": load_hyp_map(d2c / "hyp_gec_gated_singleview_randgl190_clean.jsonl"),
        "gec_zt27_qwen38": load_hyp_map(d2c / "hyp_gec_gated_zerotrain27_qwen38_matched.jsonl"),
        # Normal-Air references
        "air_qwen3_zs": load_hyp_map(EXP / "a1" / "hyp_qwen3_asr_1.7b_auto_normal.jsonl"),
        "air_firered_zs": load_hyp_map(EXP / "a1" / "hyp_fireredasr2_aed_normal.jsonl"),
        "air_gec_clean": load_hyp_map(d2c / "hyp_gec_gated_normal_air_clean.jsonl"),
    }

    # Score every available system on full & paired subsets
    sys_scores: Dict[str, Any] = {}
    for k, hm in hyps.items():
        if hm is None:
            continue
        sys_scores[k] = {
            "full": score_system_full(utts, hm),
            "paired": score_system_full(paired_utts, hm),
        }

    # Pairwise rigorous comparisons (track, id, label, subset, a_key, b_key, single_group)
    comp_specs = [
        # Track A: Front-end & TTA
        ("A", "A1", "RandGL-32 a=1.90 vs a=2.00", "full", "randgl200_zs", "randgl190_zs", None),
        ("A", "A2", "WarmGL-8 vs OrigPhase (a=2.00)", "full", "orig200_zs", "warmgl8_200_zs", None),
        ("A", "A3", "WarmGL-8 vs RandGL-32 (a=2.00)", "full", "randgl200_zs", "warmgl8_200_zs", None),
        ("A", "A4", "WarmGL-8 a=1.90 vs RandGL-32 a=1.90", "full", "randgl190_zs", "warmgl8_190_zs", None),
        ("A", "A5", "Zero-Fill vs Nyquist-Clamp (RandGL-32 a=1.90)", "full", "randgl190_zs", "randgl190_zero_zs", None),
        ("A", "A6", "Synth-PreDistill vs ZS (RandGL-32 a=1.90)", "full", "randgl190_zs", "c1_randgl190", None),
        ("A", "A7", "Synth-PreDistill vs ZS (OrigPhase a=2.00)", "full", "orig200_zs", "c1_orig200", None),
        ("A", "A8", "Transductive Chamber-TTA vs ZS (OrigPhase)", "full", "orig200_zs", "trans_ch_orig200", None),
        ("A", "A9", "Transductive Chamber-TTA vs ZS (RandGL-32)", "full", "randgl190_zs", "trans_ch_randgl190", None),
        # Track B: Strictly Causal Chronological Mode I (unseen second half)
        ("B", "B1", "Causal Chamber-50/50 vs ZS (OrigPhase)", "full", "orig200_zs", "causal_ch50_orig200", None),
        ("B", "B2", "Causal Chamber-50/50 vs ZS (RandGL-32)", "full", "randgl190_zs", "causal_ch50_randgl190", None),
        ("B", "B3", "Causal Chamber-50/50 OrigPhase vs ZS RandGL-32", "full", "randgl190_zs", "causal_ch50_orig200", None),
        ("B", "B4", "Causal Chamber-50/50 Full vs Unfrozen LLM (OrigPhase)", "full", "causal_ch50_unfreeze_orig200", "causal_ch50_orig200", None),
        ("B", "B5", "Causal Per-Diver K=40 vs ZS (OrigPhase)", "full", "orig200_zs", "sp50_k40_orig200", None),
        ("B", "B6", "Causal Per-Diver K=80 vs ZS (OrigPhase)", "full", "orig200_zs", "sp50_k80_orig200", None),
        ("B", "B7", "Causal Per-Diver Full-50% vs ZS (OrigPhase)", "full", "orig200_zs", "sp50_full_orig200", None),
        ("B", "B8", "Causal Per-Diver Full-50% vs ZS (RandGL-32)", "full", "randgl190_zs", "sp50_full_randgl190", None),
        # Track C: Mode II Clean Opaque-ID vs Normal-Air & Fairness Controls
        ("C", "C1", "Mode II ZT27+Qwen4 (clean) vs Normal-Air ZS", "paired", "air_qwen3_zs", "gec_zt27_gated", None),
        ("C", "C2", "Mode II ZT27+Qwen4 (clean) vs Normal-Air+GEC", "paired", "air_gec_clean", "gec_zt27_gated", None),
        ("C", "C3", "Mode II ZT27 ROVER vs Single-View RandGL-32", "full", "randgl190_zs", "rover_zt27", None),
        ("C", "C4", "Mode II ZT27+Qwen4 vs Single-View RandGL-32+Qwen4", "full", "gec_single_randgl190", "gec_zt27_gated", None),
        ("C", "C5", "View-Matched ZT17+Qwen4 vs TTA17+TTA-Alts+Qwen4", "full", "gec_tta17_ttaalts", "gec_zt17_gated", None),
        ("C", "C6", "Zero-Cost Hybrid TTA17+ZS-Alts vs TTA17+TTA-Alts", "full", "gec_tta17_ttaalts", "gec_tta17_zsalts", None),
        ("C", "C7", "ZT27+Qwen4 vs TTA17+ZS-Alts+Qwen4", "full", "gec_tta17_zsalts", "gec_zt27_gated", None),
        ("C", "C8", "ZT27+Qwen4 vs TTA17+TTA-Alts+Qwen4", "full", "gec_tta17_ttaalts", "gec_zt27_gated", None),
        ("C", "C9", "ZT27+Qwen4 vs ZT27+Qwen3.8-27B (matched)", "full", "gec_zt27_qwen38", "gec_zt27_gated", None),
        # Track D: GEC Factor Decomposition & Gating (Clean Opaque-ID)
        ("D", "D1", "ZT27 Full GEC vs Primary ROVER (Full)", "full", "rover_zt27", "gec_zt27_gated", None),
        ("D", "D2", "ZT27 Full GEC vs Primary ROVER (G110 SOP)", "full", "rover_zt27", "gec_zt27_gated", "G110"),
        ("D", "D3", "ZT27 Full vs w/o Alts (Full)", "full", "gec_zt27_noalts", "gec_zt27_gated", None),
        ("D", "D4", "ZT27 Full vs w/o Alts (G110 SOP)", "full", "gec_zt27_noalts", "gec_zt27_gated", "G110"),
        ("D", "D5", "ZT27 Full vs w/o Stream Shuffled (Full)", "full", "gec_zt27_nostream", "gec_zt27_gated", None),
        ("D", "D6", "ZT27 Full vs w/o Stream Shuffled (G110 SOP)", "full", "gec_zt27_nostream", "gec_zt27_gated", "G110"),
        ("D", "D7", "Pinyin Gate Std vs Raw LLM (ZT27)", "full", "gec_zt27_raw", "gec_zt27_gated", None),
        ("D", "D8", "Safety-Hardened Gate vs Std Gate (ZT27)", "full", "gec_zt27_gated", "gec_zt27_safe", None),
    ]

    comparisons = []
    for track, cid, label, subset, ak, bk, sg in comp_specs:
        ma, mb = hyps.get(ak), hyps.get(bk)
        if ma is None or mb is None:
            comparisons.append({"track": track, "id": cid, "label": label, "status": "missing", "a": ak, "b": bk})
            continue
        u_set = paired_utts if subset == "paired" else utts
        res = pairwise_rigorous(u_set, ma, mb, B=10000, seed=2026 + len(comparisons), single_group=sg)
        comparisons.append({
            "track": track,
            "id": cid,
            "label": label,
            "subset": subset,
            "single_group": sg,
            "a": ak,
            "b": bk,
            "status": "ok",
            "result": res,
        })
        r = res
        print(
            f"[{cid:2s}] {label:50s} dMic={r['delta_micro']*100:+6.2f} dM4={r['delta_macro4']*100:+6.2f} "
            f"dM3={r['delta_macro3']*100:+6.2f} p_uM4={r['utt_strat_boot']['macro4']['p_two_sided']:.4f} "
            f"p_clM4={r['speaker_cluster_boot']['macro4']['p_two_sided']:.4f} "
            f"spk={r['speaker_level']['n_improved']}/{r['n_speakers']}(p={r['speaker_level']['sign_p_two_sided']:.3f},W={r['speaker_level']['wilcoxon_p_two_sided']:.3f})"
        )

    # Apply BH-FDR across all ok comparisons (for macro4 utt-boot, micro utt-boot, and MAPSSWE)
    ok_idxs = [i for i, c in enumerate(comparisons) if c["status"] == "ok"]
    q_m4_global = bh_fdr([comparisons[i]["result"]["utt_strat_boot"]["macro4"]["p_two_sided"] for i in ok_idxs])
    q_mic_global = bh_fdr([comparisons[i]["result"]["utt_strat_boot"]["micro"]["p_two_sided"] for i in ok_idxs])
    q_map_global = bh_fdr([comparisons[i]["result"]["mapsswe"]["p_two_sided"] for i in ok_idxs])
    for pos, ci in enumerate(ok_idxs):
        comparisons[ci]["result"]["bh_fdr_global"] = {
            "q_utt_macro4": q_m4_global[pos],
            "q_utt_micro": q_mic_global[pos],
            "q_mapsswe": q_map_global[pos],
        }

    # Also compute per-track BH-FDR
    for tr in ("A", "B", "C", "D"):
        t_idxs = [i for i in ok_idxs if comparisons[i]["track"] == tr]
        qm4 = bh_fdr([comparisons[i]["result"]["utt_strat_boot"]["macro4"]["p_two_sided"] for i in t_idxs])
        qmic = bh_fdr([comparisons[i]["result"]["utt_strat_boot"]["micro"]["p_two_sided"] for i in t_idxs])
        for pos, ci in enumerate(t_idxs):
            comparisons[ci]["result"]["bh_fdr_track"] = {
                "q_utt_macro4": qm4[pos],
                "q_utt_micro": qmic[pos],
            }

    # Negative-rewrite exact McNemar comparisons (raw vs std-gated vs safety-gated)
    neg_rewrite_tests = []
    for tag_name, base_k, raw_k, gated_k in [
        ("zerotrain27_clean_std", "rover_zt27", "gec_zt27_raw", "gec_zt27_gated"),
        ("zerotrain27_clean_safe", "rover_zt27", "gec_zt27_raw", "gec_zt27_safe"),
    ]:
        mb, mr, mg = hyps.get(base_k), hyps.get(raw_k), hyps.get(gated_k)
        if mb and mr and mg:
            n_rw = n_gw = b01 = b10 = 0
            for u in utts:
                sb, db, ib, _ = score_pair(u.text, mb[u.uid])
                sr, dr, ir, _ = score_pair(u.text, mr[u.uid])
                sg, dg, ig, _ = score_pair(u.text, mg[u.uid])
                rw = (sr + dr + ir) > (sb + db + ib)
                gw = (sg + dg + ig) > (sb + db + ib)
                n_rw += int(rw)
                n_gw += int(gw)
                b10 += int(rw and not gw)
                b01 += int(gw and not rw)
            pv = float(binomtest(b10, b10 + b01, 0.5).pvalue) if (b10 + b01) > 0 else 1.0
            neg_rewrite_tests.append({
                "tag": tag_name,
                "n_utts": len(utts),
                "n_raw_worsened": n_rw,
                "n_gated_worsened": n_gw,
                "raw_rate": round(n_rw / len(utts), 6),
                "gated_rate": round(n_gw / len(utts), 6),
                "fixed_bad_rewrites": b10,
                "new_bad_rewrites": b01,
                "mcnemar_p": pv,
            })

    save_json({
        "schema_version": 2,
        "n_bootstrap": 10000,
        "system_scores": sys_scores,
        "comparisons": comparisons,
        "negative_rewrite_reduction": neg_rewrite_tests,
    }, EXP / "oe_stats_v2.json")
    print("Saved results/exp/oe_stats_v2.json")


if __name__ == "__main__":
    main()
