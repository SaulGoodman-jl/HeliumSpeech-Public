#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Experiment E2 for MDPI Electronics:
Strictly causal Chamber-50/50 (unseen 1,295 utterances) unsupervised
Entropy-Minimization TTA baselines (Tent-LN & SUTA/EntMin-LoRA) for Qwen3-ASR-1.7B.

Uses runtime ground-truth sentinel guarding (zero ground-truth access during adaptation),
single-backbone zero-shot self-transcriptions (zero FireRed, zero ROVER, zero KL anchor),
and evaluates identical OrigPhase (a=2.0) and RandGL-32 (a=1.9) views on the exact
unseen chronological second-half 1,295 utterances.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "results" / "exp" / "electronics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO / "scripts"))
from common import GROUPS, abs_path, cer_stats, load_utterances, log, normalize_text, save_json, save_jsonl, seed_everything  # noqa: E402
from exp_a2_qwen3_ccft import (  # noqa: E402
    encode_side,
    inject_adapter,
    load_base_model,
    load_processor,
    model_out,
    resolve_audio,
    resolve_model_path,
    transcribe,
)
from exp_b1_qwen3_tta import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    MAX_GRAD_NORM,
    PseudoUtterance,
    build_unit_tasks,
    capture_trainable_state,
    cosine_lr_at,
    guard_ground_truth,
    make_eval_proxy,
    reset_trainable_state,
    restore_ground_truth,
)

GROUP_LABEL = {"G100": "G100", "G120": "G120", "G110": "G110", "G83": "G83"}
TRAIN_VIEWS = ["e1gl_a1.85", "e1gl_a1.90", "e1gl_a2.00", "e1b_a2.00", "e1b_a2.20"]
EVAL_VIEWS = ["e1b_a2.00", "e1gl_a1.90"]


def load_hyp_map(path: Path) -> Dict[str, str]:
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            out[str(r.get("id") or r.get("uid"))] = str(r.get("hyp", ""))
    return out


def token_entropy_loss(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Mean token-level Shannon entropy over all supervised response token positions."""
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = shift_labels.ne(-100)
    n_tok = int(mask.sum().item())
    if n_tok == 0:
        return logits.new_zeros((), dtype=torch.float32), 0
    sel = shift_logits[mask]  # [N_tok, V]
    log_p = F.log_softmax(sel, dim=-1)
    p = log_p.exp()
    ent = -(p * log_p).sum(dim=-1)
    return ent.mean(), n_tok


def score_full_and_sig(eval_utts: Sequence[Any], hyp_map: Dict[str, str], zs_map: Dict[str, str]) -> Dict[str, Any]:
    from common import score_pair
    from scipy.stats import wilcoxon

    by_g = {g: [0, 0] for g in GROUPS}
    by_s = {}
    by_s_zs = {}
    tot_e = tot_n = 0
    spk_grp = {}
    for u in eval_utts:
        s1, d1, i1, n1 = score_pair(u.text, hyp_map[u.uid])
        s0, d0, i0, _ = score_pair(u.text, zs_map[u.uid])
        e1 = s1 + d1 + i1
        e0 = s0 + d0 + i0
        tot_e += e1
        tot_n += n1
        by_g[u.group][0] += e1
        by_g[u.group][1] += n1
        by_s.setdefault(u.speaker_id, [0, 0])
        by_s[u.speaker_id][0] += e1
        by_s[u.speaker_id][1] += n1
        by_s_zs.setdefault(u.speaker_id, [0, 0])
        by_s_zs[u.speaker_id][0] += e0
        by_s_zs[u.speaker_id][1] += n1
        spk_grp[u.speaker_id] = u.group

    micro = tot_e / tot_n * 100
    g_cer = {GROUP_LABEL[g]: by_g[g][0] / by_g[g][1] * 100 for g in GROUPS}
    mac4 = sum(g_cer.values()) / 4.0
    mac3 = sum(g_cer[g] for g in ("G100", "G120", "G110")) / 3.0

    # Speaker-level paired deltas & Wilcoxon & clustered bootstrap
    spks = sorted(by_s)
    diffs_spk = np.array([by_s[s][0] / by_s[s][1] - by_s_zs[s][0] / by_s_zs[s][1] for s in spks])
    n_imp = int(np.sum(diffs_spk < -1e-9))
    try:
        w_p = float(wilcoxon(diffs_spk, zero_method="wilcox", alternative="two-sided").pvalue)
    except Exception:
        w_p = 1.0

    by_gs = {g: [] for g in GROUPS}
    for s in spks:
        by_gs[spk_grp[s]].append((by_s[s][0], by_s_zs[s][0], by_s[s][1]))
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

    zs_mac4 = np.mean([sum(x[1] for x in by_gs[g]) / sum(x[2] for x in by_gs[g]) * 100 for g in GROUPS])
    return {
        "micro": round(micro, 2),
        "macro4": round(mac4, 2),
        "macro3": round(mac3, 2),
        "delta_macro4_pp": round(mac4 - zs_mac4, 2),
        "p_cl_vs_zs": round(min(p_cl, 1.0), 4),
        "n_improved_speakers": n_imp,
        "wilcoxon_p_vs_zs": round(w_p, 4),
        "by_group": {k: round(v, 2) for k, v in g_cer.items()},
    }


def run_entropy_regime(
    name: str,
    model: torch.nn.Module,
    processor: Any,
    tasks: Sequence[Any],
    self_hyps: Dict[str, str],
    lr: float,
    epochs: int = 4,
    batch_size: int = 4,
    grad_accum: int = 4,
    device: str = "cuda:0",
) -> Tuple[Dict[str, Dict[str, str]], Dict[str, Any]]:
    initial_state = capture_trainable_state(model)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[{name}] trainable_params={n_trainable:,}, lr={lr}, epochs={epochs}")

    preds_by_view: Dict[str, Dict[str, str]] = {v: {} for v in EVAL_VIEWS}
    unit_logs = {}
    t_all = time.perf_counter()

    for unit_idx, task in enumerate(tasks):
        reset_trainable_state(model, initial_state)
        seed_everything(42 + unit_idx * 1009)
        rng = np.random.default_rng(42 + unit_idx * 1009)

        # Build unlabeled adaptation samples using single-model zero-shot self-transcripts
        samples = []
        for utt in task.adapt:
            y0 = self_hyps.get(utt.uid, "").strip()
            if not y0:
                continue
            samples.append((utt.uid, y0))

        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
        n_batches_ep = math.ceil(len(samples) / batch_size)
        total_steps = max(1, math.ceil(n_batches_ep / grad_accum) * epochs)
        opt_step = 0
        t0 = time.perf_counter()
        ent_trace = []

        model.train()
        for ep in range(epochs):
            order = rng.permutation(len(samples))
            optimizer.zero_grad(set_to_none=True)
            accum = 0
            ep_ent = 0.0
            ep_cnt = 0
            for start in range(0, len(order), batch_size):
                idxs = order[start:start + batch_size]
                batch = [samples[int(k)] for k in idxs]
                s_views = [TRAIN_VIEWS[int(rng.integers(0, len(TRAIN_VIEWS)))] for _ in batch]
                wavs = [abs_path(resolve_audio(v, uid, None)) for (uid, _), v in zip(batch, s_views)]
                pseudo_utts = [PseudoUtterance(uid, y) for uid, y in batch]

                enc = encode_side(processor, pseudo_utts, wavs, supervise_prefix=False).to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model_out(model, enc)
                loss, n_tok = token_entropy_loss(out.logits, enc.labels)
                if not math.isfinite(float(loss.item())):
                    raise RuntimeError(f"[{name}] non-finite entropy loss in {task.name}")
                (loss / grad_accum).backward()
                accum += 1
                ep_ent += float(loss.item())
                ep_cnt += 1

                if accum >= grad_accum or (start + batch_size >= len(order)):
                    cur_lr = cosine_lr_at(opt_step, total_steps, lr)
                    for g in optimizer.param_groups:
                        g["lr"] = cur_lr
                    torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    opt_step += 1
                    accum = 0
            ent_trace.append(round(ep_ent / max(ep_cnt, 1), 4))

        train_sec = time.perf_counter() - t0
        # Evaluate strictly on unseen second-half eval utterances
        model.eval()
        proxies = [make_eval_proxy(u) for u in task.eval]
        eval_args = SimpleNamespace(eval_batch_size=32, max_new_tokens=256, device=device)
        for view in EVAL_VIEWS:
            rows = transcribe(model, processor, proxies, view, eval_args)
            for r in rows:
                preds_by_view[view][str(r["id"])] = str(r["hyp"])

        unit_logs[GROUP_LABEL[task.name]] = {
            "n_adapt": len(samples),
            "n_eval": len(task.eval),
            "train_sec": round(train_sec, 1),
            "entropy_by_epoch": ent_trace,
        }
        log(f"[{name}] {GROUP_LABEL[task.name]} done in {train_sec:.1f}s | ent={ent_trace}")

    # Restore clean initial weights
    reset_trainable_state(model, initial_state)
    return preds_by_view, {
        "trainable_params": n_trainable,
        "lr": lr,
        "epochs": epochs,
        "total_sec": round(time.perf_counter() - t_all, 1),
        "units": unit_logs,
    }


def main() -> None:
    utts = load_utterances()
    tasks, _ = build_unit_tasks("group_split50_chrono", utts, calib_k=0)
    eval_utts = [u for t in tasks for u in t.eval]
    assert len(eval_utts) == 1295, f"Unexpected eval count: {len(eval_utts)}"

    # Load frozen zero-shot self-transcripts (no ground truth!)
    zs_gl190 = load_hyp_map(REPO / "results" / "exp" / "b_mbr" / "hyp_qwen3_e1gl_a1.90.jsonl")
    zs_orig200 = load_hyp_map(REPO / "results" / "exp" / "b_mbr" / "hyp_qwen3_e1b_a2.00.jsonl")
    zs_by_view = {"e1b_a2.00": zs_orig200, "e1gl_a1.90": zs_gl190}

    # Guard ground truth during all adaptation & decoding
    saved_truth = guard_ground_truth(utts)
    try:
        model_path = resolve_model_path(DEFAULT_MODEL_PATH)
        processor = load_processor(model_path, "right")
        base_model = load_base_model(model_path, "cuda:0")

        # Regime 1: Tent-LN (audio_tower LayerNorm affine parameters only)
        for p in base_model.parameters():
            p.requires_grad = False
        for mod_name, mod in base_model.named_modules():
            if "audio_tower" in mod_name and isinstance(mod, torch.nn.LayerNorm):
                for p in mod.parameters():
                    p.requires_grad = True
        preds_tent_ln, meta_tent_ln = run_entropy_regime(
            "tent_ln", base_model, processor, tasks, zs_gl190, lr=2e-4, epochs=4
        )

        # Freeze LayerNorms before injecting LoRA for Regime 2
        for p in base_model.parameters():
            p.requires_grad = False

        # Regime 2: SUTA/EntMin-LoRA (exact same 0.33% audio LoRA + projector as Mode I)
        lora_args = SimpleNamespace(
            tune_scope="audio_only", lora_r=8, lora_alpha=16, lora_dropout=0.05
        )
        lora_model = inject_adapter(base_model, lora_args)
        preds_ent_lora, meta_ent_lora = run_entropy_regime(
            "entmin_lora", lora_model, processor, tasks, zs_gl190, lr=5e-5, epochs=4
        )
    finally:
        restore_ground_truth(utts, saved_truth)

    # Save predictions and compute full speaker-clustered stats
    summary = {
        "protocol": "group_split50_chrono",
        "n_eval_unseen": len(eval_utts),
        "zero_shot_ref": {
            v: score_full_and_sig(eval_utts, zs_by_view[v], zs_by_view[v]) for v in EVAL_VIEWS
        },
        "tent_ln": {
            "meta": meta_tent_ln,
            "eval": {v: score_full_and_sig(eval_utts, preds_tent_ln[v], zs_by_view[v]) for v in EVAL_VIEWS},
        },
        "entmin_lora": {
            "meta": meta_ent_lora,
            "eval": {v: score_full_and_sig(eval_utts, preds_ent_lora[v], zs_by_view[v]) for v in EVAL_VIEWS},
        },
    }

    for tag, preds in [("tent_ln", preds_tent_ln), ("entmin_lora", preds_ent_lora)]:
        for v in EVAL_VIEWS:
            rows = [{"id": u.uid, "hyp": preds[v][u.uid]} for u in eval_utts]
            save_jsonl(rows, OUT_DIR / f"hyp_{tag}_ch50_{v}.jsonl")

    out_path = OUT_DIR / "e2_entropy_tta_baselines.json"
    save_json(summary, out_path)
    print("\n=== E2 ENTROPY TTA SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
