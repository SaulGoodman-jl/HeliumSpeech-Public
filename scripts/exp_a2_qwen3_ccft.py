#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3-ASR counterfactual consistency fine-tuning (Phase 1A / A2)."""
from __future__ import annotations

import argparse
import gc
import json
import math
import re
import shutil
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    GROUPS,
    REPO,
    abs_path,
    breakdown,
    cer_stats,
    load_split,
    load_utterances,
    log,
    normalize_text,
    save_json,
    save_jsonl,
    seed_everything,
)

REPO_ID = "Qwen/Qwen3-ASR-1.7B-hf"
OUT = REPO / "results" / "exp" / "a2"
CKPT = REPO / "checkpoints" / "a2"
ASR_PREFIX = "language Chinese<asr_text>"
TAG_RE = re.compile(r"<\|[^>\n]*\|>|<asr_text>")
LANGUAGE_PREFIX_RE = re.compile(r"^\s*(?:language\s+)?(?:chinese|english)\s*$", re.I)
LIST_ROOT = REPO / "data" / "list"


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def resolve_model_path(path: str | None) -> str:
    if path:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(p)
        return str(p)
    from modelscope import snapshot_download

    return str(snapshot_download(REPO_ID, local_files_only=True))


def load_processor(model_path: str, padding_side: str):
    from transformers import Qwen3ASRProcessor

    processor = Qwen3ASRProcessor.from_pretrained(model_path, local_files_only=True)
    processor.tokenizer.padding_side = padding_side
    return processor


def load_base_model(model_path: str, device: str, dtype_override: torch.dtype | None = None):
    from transformers import Qwen3ASRForConditionalGeneration

    dtype = dtype_override or (torch.bfloat16 if device.startswith("cuda") else torch.float32)
    model = Qwen3ASRForConditionalGeneration.from_pretrained(
        model_path,
        dtype=dtype,
        device_map=device if device.startswith("cuda") else "cpu",
        local_files_only=True,
    )
    model.eval()
    return model


def load_adapter_for_eval(model_path: str, adapter_dir: Path, device: str):
    from peft import PeftModel
    from transformers import Qwen3ASRProcessor

    processor = Qwen3ASRProcessor.from_pretrained(adapter_dir, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    base = load_base_model(model_path, device)
    model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    model.eval()
    return model, processor


def target_modules_for_scope(scope: str) -> str:
    audio = r"audio_tower\..*\.(?:q_proj|k_proj|v_proj|out_proj|fc1|fc2)"
    if scope == "audio_only":
        return rf".*\.{audio}$"
    llm = r"language_model\..*\.(?:q_proj|k_proj|v_proj|o_proj)"
    return rf".*\.(?:{audio}|{llm})$"


def inject_adapter(model, args):
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=target_modules_for_scope(args.tune_scope),
        modules_to_save=["multi_modal_projector"],
        task_type=None,
    )
    model = get_peft_model(model, cfg)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return model


def trainable_counts(model) -> dict[str, Any]:
    counts = {
        "total_trainable": 0,
        "audio_tower": 0,
        "multi_modal_projector": 0,
        "language_model": 0,
        "lm_head": 0,
        "other": 0,
        "total_parameters": 0,
    }
    names = defaultdict(list)
    for name, param in model.named_parameters():
        counts["total_parameters"] += param.numel()
        if not param.requires_grad:
            continue
        n = param.numel()
        counts["total_trainable"] += n
        if ".audio_tower." in name:
            key = "audio_tower"
        elif "multi_modal_projector" in name:
            key = "multi_modal_projector"
        elif ".language_model." in name:
            key = "language_model"
        elif "lm_head" in name:
            key = "lm_head"
        else:
            key = "other"
        counts[key] += n
        if len(names[key]) < 8:
            names[key].append(name)
    counts["example_names"] = dict(names)
    return counts


def assert_trainable_isolation(model, args) -> dict[str, Any]:
    counts = trainable_counts(model)
    assert counts["audio_tower"] > 0, "audio_tower LoRA is not trainable"
    assert counts["multi_modal_projector"] > 0, "projector is not trainable"
    assert counts["lm_head"] == 0, f"lm_head must stay frozen, got {counts['lm_head']} trainables"
    if args.tune_scope == "audio_only":
        assert counts["language_model"] == 0, (
            f"audio_only leaked LLM trainables: {counts['language_model']}"
        )
    else:
        assert counts["language_model"] > 0, "audio_llm has no LLM LoRA parameters"
    assert counts["other"] == 0, f"unexpected trainable parameters: {counts['other']}"
    return counts


def clean_hyp(text: str) -> str:
    text = TAG_RE.sub("", text or "")
    text = text.replace("assistant\n", "")
    return text.strip()


def resolve_audio(variant: str, uid: str, normal_wav: str | None = None) -> str:
    if variant in {"raw", "helium"}:
        return f"helium/wav/{uid}.wav"
    if variant in {"normal", "air"}:
        if not normal_wav:
            raise ValueError(f"{uid} has no normal-side audio")
        return normal_wav
    return f"runs/enhanced/{variant}/wav/{uid}.wav"


@dataclass
class EncodedBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor
    input_features: torch.Tensor
    input_features_mask: torch.Tensor
    token_counts: list[int]

    def to(self, device: str, dtype: torch.dtype = torch.bfloat16) -> "EncodedBatch":
        return EncodedBatch(
            input_ids=self.input_ids.to(device),
            attention_mask=self.attention_mask.to(device),
            labels=self.labels.to(device),
            input_features=self.input_features.to(device, dtype=dtype),
            input_features_mask=self.input_features_mask.to(device),
            token_counts=list(self.token_counts),
        )


def encode_side(
    processor,
    utts,
    paths: list[str],
    supervise_prefix: bool,
    target_overrides: dict[str, str] | None = None,
) -> EncodedBatch:
    tok = processor.tokenizer
    tok.padding_side = "right"
    batch = processor.apply_transcription_request(
        audio=paths,
        language=None,
        return_tensors="pt",
        processor_kwargs={"padding": True},
    )
    prefix_ids = tok(ASR_PREFIX, add_special_tokens=False).input_ids
    seqs, labels_list, counts = [], [], []
    for i, u in enumerate(utts):
        attn = batch["attention_mask"][i].bool()
        prompt_ids = batch["input_ids"][i][attn]
        tgt_text = target_overrides.get(u.uid, u.text) if target_overrides else u.text
        if not tgt_text.strip():
            tgt_text = u.text
        target_ids = tok(
            f"{ASR_PREFIX}{tgt_text}<|im_end|>", add_special_tokens=False
        ).input_ids
        if target_ids[: len(prefix_ids)] != prefix_ids:
            raise RuntimeError(f"target prefix tokenization changed for {u.uid}")
        prompt_tail = tok.decode(prompt_ids[-8:], skip_special_tokens=False)
        if not prompt_tail.endswith("<|im_start|>assistant\n"):
            raise RuntimeError(f"unexpected prompt tail for {u.uid}: {prompt_tail!r}")
        seq = torch.cat([prompt_ids, torch.tensor(target_ids, dtype=torch.long)])
        labels = torch.full((seq.numel(),), -100, dtype=torch.long)
        target_offset = 0 if supervise_prefix else len(prefix_ids)
        labels[prompt_ids.numel() + target_offset :] = seq[prompt_ids.numel() + target_offset :]
        seqs.append(seq)
        labels_list.append(labels)
        counts.append(int((labels != -100).sum()))
        assert counts[-1] > 0, f"empty supervision for {u.uid}"

    pad_id = tok.pad_token_id
    if pad_id is None:
        raise RuntimeError("tokenizer has no pad_token_id")
    max_len = max(s.numel() for s in seqs)
    input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    labels = torch.full_like(input_ids, -100)
    for i, (seq, lab) in enumerate(zip(seqs, labels_list)):
        n = seq.numel()
        input_ids[i, :n] = seq
        attention_mask[i, :n] = 1
        labels[i, :n] = lab
    return EncodedBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        input_features=batch["input_features"],
        input_features_mask=batch["input_features_mask"],
        token_counts=counts,
    )


def model_out(model, enc: EncodedBatch, labels: bool = True):
    return model(
        input_ids=enc.input_ids,
        attention_mask=enc.attention_mask,
        input_features=enc.input_features,
        input_features_mask=enc.input_features_mask,
        labels=enc.labels if labels else None,
        use_cache=False,
    )


def shift_labels_and_logits(logits: torch.Tensor, labels: torch.Tensor):
    return logits[:, :-1, :], labels[:, 1:]


def assert_label_alignment(labels_he: torch.Tensor, labels_air: torch.Tensor, uids) -> int:
    sh_he = labels_he[:, 1:]
    sh_air = labels_air[:, 1:]
    total = 0
    for b, uid in enumerate(uids):
        m_he = sh_he[b] != -100
        m_air = sh_air[b] != -100
        h = sh_he[b][m_he]
        a = sh_air[b][m_air]
        assert torch.equal(h, a), f"label alignment failed for {uid}: {h.tolist()} != {a.tolist()}"
        total += int(h.numel())
    return total


def aligned_token_logits(
    logits_he: torch.Tensor,
    labels_he: torch.Tensor,
    logits_air: torch.Tensor,
    labels_air: torch.Tensor,
    uids,
    detach_air: bool,
    skip_eos: bool = False,
):
    sh_logits_he, sh_labels_he = shift_labels_and_logits(logits_he, labels_he)
    sh_logits_air, sh_labels_air = shift_labels_and_logits(logits_air, labels_air)
    lhs, las = [], []
    for b, uid in enumerate(uids):
        m_he = sh_labels_he[b] != -100
        m_air = sh_labels_air[b] != -100
        h = sh_labels_he[b][m_he]
        a = sh_labels_air[b][m_air]
        assert torch.equal(h, a), f"label alignment failed for {uid}"
        lh = sh_logits_he[b][m_he].float()
        la = sh_logits_air[b][m_air].float()
        if skip_eos and lh.size(0) > 1:
            lh = lh[:-1]
            la = la[:-1]
        lhs.append(lh)
        las.append(la.detach() if detach_air else la)
    return torch.cat(lhs, dim=0), torch.cat(las, dim=0)


def symmetric_kl_from_aligned(lh: torch.Tensor, la: torch.Tensor, temperature: float) -> torch.Tensor:
    logp = F.log_softmax(lh / temperature, dim=-1)
    logq = F.log_softmax(la / temperature, dim=-1)
    p, q = logp.exp(), logq.exp()
    kl_pq = (p * (logp - logq)).sum(-1)
    kl_qp = (q * (logq - logp)).sum(-1)
    return 0.5 * (kl_pq + kl_qp).mean() * (temperature**2)


def read_scp(path: Path) -> list[str]:
    ids = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ids.append(line.split()[0])
    return ids


@dataclass
class FoldData:
    fold: int
    train: list[Any]
    val: list[Any]
    test: list[Any]
    audit: dict[str, Any]
    n_train_pairs_full: int


def load_fold_data(args) -> FoldData:
    utts = load_utterances()
    by_id = {u.uid: u for u in utts}
    lodo = load_split("lodo", args.fold)
    root = LIST_ROOT / f"fold{args.fold}_e1b_a200"
    train_ids = read_scp(root / "train_wav.scp")
    val_ids = read_scp(root / "val_wav.scp")
    test_ids = read_scp(root / "test_wav.scp")
    for name, ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        assert len(ids) == len(set(ids)), f"duplicate ids in {name}_wav.scp"
        missing = [uid for uid in ids if uid not in by_id]
        assert not missing, f"{name}_wav.scp has unknown ids: {missing[:3]}"
    set_train, set_val, set_test = set(train_ids), set(val_ids), set(test_ids)
    assert set_test == set(lodo["test_ids"]), "test_wav.scp does not match frozen LODO test split"
    assert set_train.isdisjoint(set_test), "test ids leaked into train"
    assert set_val.isdisjoint(set_test), "test ids leaked into dev"
    assert set_train.isdisjoint(set_val), "train/dev overlap"
    assert (set_train | set_val) <= set(lodo["train_ids"]), "train/dev outside LODO train groups"
    val_speakers = sorted({by_id[uid].speaker_id for uid in val_ids})
    train_speakers = sorted({by_id[uid].speaker_id for uid in train_ids})
    test_speakers = sorted({by_id[uid].speaker_id for uid in test_ids})
    assert len(val_speakers) == 1, f"dev must be exactly one speaker, got {val_speakers}"
    assert val_speakers[0] not in train_speakers, "dev speaker appears in train"
    assert not set(val_speakers) & set(test_speakers), "dev speaker appears in test"
    held_group = lodo["held_out"]["group"]
    assert all(by_id[uid].group == held_group for uid in test_ids), "test group mismatch"

    train_pairs = [
        by_id[uid] for uid in train_ids
        if by_id[uid].paired and Path(abs_path(by_id[uid].normal_wav or "")).exists()
    ]
    val_objs = [by_id[uid] for uid in val_ids]
    test_objs = [by_id[uid] for uid in test_ids]
    n_train_pairs_full = len(train_pairs)
    if args.limit:
        train_pairs = train_pairs[: args.limit]
        val_objs = val_objs[: args.limit]
        test_objs = test_objs[: args.limit]
    if not train_pairs:
        raise SystemExit("no paired training utterances")
    for variant in args.train_fe_variants:
        missing = [u.uid for u in train_pairs if not Path(abs_path(resolve_audio(variant, u.uid, u.normal_wav))).exists()]
        assert not missing, f"{variant} missing train audio: {missing[:3]}"
    for u in val_objs + test_objs:
        p = Path(abs_path(resolve_audio(args.fe_variant, u.uid, u.normal_wav)))
        assert p.exists(), f"{args.fe_variant} missing eval audio: {u.uid}"
    audit = {
        "protocol": "frozen LODO + speaker-held-out dev",
        "fold": args.fold,
        "held_out_group": held_group,
        "train_scp": str((root / "train_wav.scp").relative_to(REPO)),
        "val_scp": str((root / "val_wav.scp").relative_to(REPO)),
        "test_scp": str((root / "test_wav.scp").relative_to(REPO)),
        "n_train_scp": len(train_ids),
        "n_train_pairs_full": n_train_pairs_full,
        "n_train_used": len(train_pairs),
        "n_val_used": len(val_objs),
        "n_test_used": len(test_objs),
        "dev_speaker": val_speakers[0],
        "train_speakers": train_speakers,
        "test_speakers": test_speakers,
        "test_ids_equal_frozen_lodo": True,
        "train_test_disjoint": True,
        "dev_test_disjoint": True,
        "dev_is_single_heldout_train_group_speaker": True,
    }
    return FoldData(args.fold, train_pairs, val_objs, test_objs, audit, n_train_pairs_full)


def choose_batch_equiv_utts(processor, candidates, args):
    tok = processor.tokenizer
    prefix_len = 0 if args.supervise_prefix else len(tok(ASR_PREFIX, add_special_tokens=False).input_ids)
    groups: dict[int, list[Any]] = defaultdict(list)
    for u in candidates:
        n = len(tok(f"{ASR_PREFIX}{u.text}<|im_end|>", add_special_tokens=False).input_ids) - prefix_len
        groups[n].append(u)
    for n, us in sorted(groups.items()):
        if len(us) >= 4:
            return us[:4], True
    return candidates[:4], False


def check_batch_equivalence(model, processor, candidates, args, device: str) -> dict[str, Any]:
    chosen, equal_lengths = choose_batch_equiv_utts(processor, candidates, args)
    paths = [abs_path(resolve_audio(args.fe_variant, u.uid, u.normal_wav)) for u in chosen]
    enc_cpu = encode_side(processor, chosen, paths, args.supervise_prefix)
    # bf16 GEMM uses batch-shape-dependent reduction kernels, so a literal
    # batch/single loss comparison uses a dedicated fp32 model. Production
    # remains bf16; this isolates padding/position/audio-placeholder errors.
    check_dtype = next(model.parameters()).dtype
    enc = enc_cpu.to(device, dtype=check_dtype)
    model.eval()
    with torch.no_grad():
        out_batch = model_out(model, enc)
        batch_loss = float(out_batch.loss)
        single_losses = []
        for i in range(len(chosen)):
            one = EncodedBatch(
                input_ids=enc.input_ids[i : i + 1],
                attention_mask=enc.attention_mask[i : i + 1],
                labels=enc.labels[i : i + 1],
                input_features=enc.input_features[i : i + 1],
                input_features_mask=enc.input_features_mask[i : i + 1],
                token_counts=enc.token_counts[i : i + 1],
            )
            single_losses.append(float(model_out(model, one).loss))
    if equal_lengths:
        reference = float(np.mean(single_losses))
        method = "arithmetic_mean_equal_valid_lengths"
    else:
        weights = [max(1, n) for n in enc.token_counts]
        reference = float(np.dot(single_losses, weights) / sum(weights))
        method = "token_weighted_mean"
    diff = abs(batch_loss - reference)
    assert diff < 1e-2, f"batch equivalence failed: batch={batch_loss} ref={reference} diff={diff}"
    return {
        "passed": True,
        "n": len(chosen),
        "uids": [u.uid for u in chosen],
        "equal_valid_lengths": equal_lengths,
        "aggregation": method,
        "valid_token_counts": enc.token_counts,
        "batch_loss": batch_loss,
        "single_losses": single_losses,
        "reference_loss": reference,
        "abs_diff": diff,
        "threshold": 1e-2,
        "precision": str(check_dtype).replace("torch.", ""),
    }


def capture_frozen_logits(model, processor, candidates, args, device: str):
    chosen = candidates[:2]
    enc = encode_side(
        processor,
        chosen,
        [abs_path(resolve_audio("normal", u.uid, u.normal_wav)) for u in chosen],
        args.supervise_prefix,
    ).to(device)
    with torch.no_grad():
        logits = model_out(model, enc, labels=False).logits.detach().clone()
    return enc, logits, [u.uid for u in chosen]


def check_frozen_base_equivalence(model, enc, baseline_logits, uids) -> dict[str, Any]:
    with torch.no_grad(), model.disable_adapter():
        logits = model_out(model, enc, labels=False).logits
    max_diff = float((baseline_logits.float() - logits.float()).abs().max())
    assert max_diff < 1e-3, f"disable_adapter() max diff {max_diff} >= 1e-3"
    return {
        "passed": True,
        "uids": uids,
        "max_abs_diff": max_diff,
        "threshold": 1e-3,
    }


def gen_batch(model, processor, paths, max_new_tokens: int, device: str):
    batch = processor.apply_transcription_request(
        audio=paths,
        language=None,
        return_tensors="pt",
        processor_kwargs={"padding": True},
    )
    batch = {
        k: (v.to(device, dtype=torch.bfloat16) if torch.is_floating_point(v) else v.to(device))
        for k, v in batch.items()
    }
    prompt_len = batch["input_ids"].shape[1]
    with torch.inference_mode():
        generated = model.generate(
            **batch,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
        )
    generated = generated[:, prompt_len:]
    decoded = processor.batch_decode(generated, skip_special_tokens=True)
    parsed = processor.parse_output(decoded)
    if isinstance(parsed, dict):
        parsed = [parsed]
    return [clean_hyp(p.get("transcription", "")) for p in parsed]


def transcribe(model, processor, utts, variant: str, args) -> list[dict[str, Any]]:
    tok = processor.tokenizer
    old_side = tok.padding_side
    tok.padding_side = "left"
    model.eval()
    order = sorted(range(len(utts)), key=lambda i: utts[i].duration)
    rows_by_id: dict[str, dict[str, Any]] = {}
    try:
        for start in range(0, len(order), args.eval_batch_size):
            idxs = order[start : start + args.eval_batch_size]
            batch = [utts[i] for i in idxs]
            paths = [abs_path(resolve_audio(variant, u.uid, u.normal_wav)) for u in batch]
            t0 = time.perf_counter()
            try:
                hyps = gen_batch(model, processor, paths, args.max_new_tokens, args.device)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(batch) == 1:
                    raise
                hyps = []
                for u in batch:
                    hyps.extend(gen_batch(
                        model, processor,
                        [abs_path(resolve_audio(variant, u.uid, u.normal_wav))],
                        args.max_new_tokens,
                        args.device,
                    ))
            elapsed = time.perf_counter() - t0
            for u, hyp in zip(batch, hyps):
                rows_by_id[u.uid] = {
                    "id": u.uid,
                    "ref": u.text,
                    "hyp": hyp,
                    "hyp_norm": normalize_text(hyp),
                    "group": u.group,
                    "speaker": u.speaker_id,
                    "dur": u.duration,
                    "latency": elapsed / len(batch),
                    "variant": variant,
                }
    finally:
        tok.padding_side = old_side
    rows = [rows_by_id[u.uid] for u in utts]
    return rows


def score_rows(
    rows: list[dict[str, Any]],
    utts,
    require_smoke_quality: bool,
    fatal_empty: bool = True,
) -> dict[str, Any]:
    refs = [u.text for u in utts]
    hyps = [r["hyp"] for r in rows]
    stats = cer_stats(refs, hyps)
    by_group = breakdown(utts, refs, hyps, "group")
    group_cers = [by_group[g]["cer"] for g in GROUPS if g in by_group]
    macro = sum(group_cers) / len(GROUPS) if len(group_cers) == len(GROUPS) else None
    total_dur = sum(u.duration for u in utts)
    total_lat = sum(float(r.get("latency", 0.0)) for r in rows)
    n_empty = sum(1 for h in hyps if not normalize_text(h))
    cjk = sum(1 for h in hyps if re.search(r"[\u4e00-\u9fff]", h))
    for r in rows:
        assert not TAG_RE.search(r["hyp"]), f"special tag leaked for {r['id']}: {r['hyp']!r}"
        assert not LANGUAGE_PREFIX_RE.match(r["hyp"]), f"language prefix leaked for {r['id']}"
        assert "\ufffd" not in r["hyp"], f"replacement character for {r['id']}"
    empty_rate = n_empty / len(rows) if rows else 1.0
    cjk_rate = cjk / len(rows) if rows else 0.0
    collapsed = False
    if require_smoke_quality:
        assert n_empty == 0, f"smoke eval has empty hypotheses: {n_empty}/{len(rows)}"
        assert cjk_rate >= 0.75, f"smoke Chinese fraction {cjk_rate:.3f} < 0.75"
    elif fatal_empty:
        assert empty_rate <= 0.25, f"empty rate too high: {empty_rate:.3f}"
        assert cjk_rate >= 0.75, f"Chinese fraction too low: {cjk_rate:.3f}"
    else:
        if empty_rate > 0.25 or cjk_rate < 0.75:
            collapsed = True
            log(f"  !! WARNING dev collapsed: empty_rate={empty_rate:.3f} cjk_rate={cjk_rate:.3f}")
    return {
        "n": len(rows),
        "cer": stats["cer"],
        "sub": stats["sub"],
        "del": stats["del"],
        "ins": stats["ins"],
        "ref_len": stats["ref_len"],
        "sub_rate": stats["sub_rate"],
        "del_rate": stats["del_rate"],
        "ins_rate": stats["ins_rate"],
        "macro_4group": macro,
        "by_group": {
            g: {"cer": v["cer"], "sub": v["sub"], "del": v["del"], "ins": v["ins"], "n": v["n_utt"]}
            for g, v in by_group.items()
        },
        "rtf": total_lat / total_dur if total_dur else None,
        "n_empty": n_empty,
        "empty_rate": empty_rate,
        "cjk_rate": cjk_rate,
    }


def save_best(model, processor, best_dir: Path, meta: dict[str, Any]) -> None:
    tmp = best_dir.parent / (best_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.parent.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(tmp))
    processor.save_pretrained(str(tmp))
    save_json(meta, tmp / "training_meta.json")
    if best_dir.exists():
        shutil.rmtree(best_dir)
    tmp.rename(best_dir)


def lr_at(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(warmup_steps, 1)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def train_and_select(model, processor, data: FoldData, args, device: str) -> dict[str, Any]:
    torch.cuda.reset_peak_memory_stats()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    n_pairs = len(data.train)
    micro_per_epoch = math.ceil(n_pairs / args.batch_size)
    steps_per_epoch = math.ceil(micro_per_epoch / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio)) if total_steps else 0
    best_dir = CKPT / f"{args.tag}_fold{args.fold}" / "best"
    best_cer = float("inf")
    best_epoch = -1
    history = []
    step_times = []
    opt_step = 0
    alignment = {"checked_batches": 0, "checked_tokens": 0, "passed": True}
    rng = np.random.default_rng(args.seed)
    log(
        f"train: pairs={n_pairs} micro/epoch={micro_per_epoch} "
        f"opt_steps/epoch={steps_per_epoch} total_steps={total_steps}"
    )
    target_overrides = None
    if args.air_self_hyp:
        target_overrides = {}
        with open(abs_path(args.air_self_hyp), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    target_overrides[rec["id"]] = clean_hyp(rec.get("hyp", ""))
        log(f"loaded on-policy air_self targets: {len(target_overrides)} rows from {args.air_self_hyp}")
    dev0_rows = transcribe(model, processor, data.val, args.fe_variant, args)
    dev0_score = score_rows(dev0_rows, data.val, require_smoke_quality=args.limit is not None)
    history.append({"epoch": 0, "step": 0, "dev": dev0_score})
    log(f"  epoch 0 (zeroshot) dev CER={dev0_score['cer']:.4f} n={dev0_score['n']}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(n_pairs)
        optimizer.zero_grad(set_to_none=True)
        accum_count = 0
        group_scale = None
        group_target = None
        for mi, start in enumerate(range(0, n_pairs, args.batch_size)):
            if accum_count == 0:
                group_start = (mi // args.grad_accum) * args.grad_accum
                group_target = min(args.grad_accum, micro_per_epoch - group_start)
                group_scale = 1.0 / group_target
                t_step = time.perf_counter()
            idxs = order[start : start + args.batch_size]
            batch = [data.train[int(i)] for i in idxs]
            variants = [args.train_fe_variants[int(rng.integers(len(args.train_fe_variants)))] for _ in batch]
            he_paths = [
                abs_path(resolve_audio(v, u.uid, u.normal_wav)) for u, v in zip(batch, variants)
            ]
            enc_he = encode_side(processor, batch, he_paths, args.supervise_prefix, target_overrides).to(device)
            uids = [u.uid for u in batch]
            need_air = (args.lambda_air > 0) or (args.lambda_cons > 0)

            out_he = model_out(model, enc_he, labels=(args.lambda_he > 0))
            ce_he = out_he.loss if args.lambda_he > 0 else out_he.logits.new_zeros(())
            ce_air = out_he.logits.new_zeros(())
            enc_air = None
            teacher_logits = None
            if need_air:
                air_paths = [abs_path(u.normal_wav) for u in batch]
                enc_air = encode_side(processor, batch, air_paths, args.supervise_prefix, target_overrides).to(device)
                if args.teacher_mode == "live":
                    need_air_grad = args.lambda_air > 0 or args.cons_grad == "both"
                    if need_air_grad:
                        out_air = model_out(model, enc_air, labels=(args.lambda_air > 0))
                        ce_air = out_air.loss if args.lambda_air > 0 else ce_air
                        teacher_logits = out_air.logits
                    else:
                        was_training = model.training
                        model.eval()
                        try:
                            with torch.no_grad():
                                out_air = model_out(model, enc_air, labels=False)
                            teacher_logits = out_air.logits
                        finally:
                            model.train(was_training)
                else:
                    if args.lambda_air > 0:
                        out_air_student = model_out(model, enc_air, labels=True)
                        ce_air = out_air_student.loss
                    was_training = model.training
                    model.eval()
                    try:
                        with torch.no_grad(), model.disable_adapter():
                            teacher_logits = model_out(model, enc_air, labels=False).logits
                    finally:
                        model.train(was_training)

                checked = assert_label_alignment(
                    enc_he.labels, enc_air.labels, uids
                )
                alignment["checked_batches"] += 1
                alignment["checked_tokens"] += checked

            if args.lambda_cons > 0:
                lh, la = aligned_token_logits(
                    out_he.logits, enc_he.labels,
                    teacher_logits, enc_air.labels,
                    uids,
                    detach_air=(args.cons_grad == "he"),
                    skip_eos=args.skip_eos_kl,
                )
                consistency = symmetric_kl_from_aligned(lh, la, args.kd_temp)
            else:
                consistency = ce_he.new_zeros(())
            loss_raw = (
                args.lambda_he * ce_he
                + args.lambda_air * ce_air
                + args.lambda_cons * consistency
            )
            loss = loss_raw * group_scale
            loss.backward()
            accum_count += 1
            if accum_count >= group_target:
                lr = lr_at(opt_step, total_steps, warmup_steps, args.lr)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                torch.nn.utils.clip_grad_norm_(params, args.grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                step_times.append(time.perf_counter() - t_step)
                opt_step += 1
                accum_count = 0
                if opt_step == 1 or opt_step % args.log_every == 0 or opt_step == total_steps:
                    log(
                        f"  epoch {epoch} step {opt_step}/{total_steps} "
                        f"loss={float(loss_raw.detach()):.4f} ce_he={float(ce_he.detach()):.4f} "
                        f"ce_air={float(ce_air.detach()):.4f} kl={float(consistency.detach()):.4f} "
                        f"lr={lr:.2e} mem={torch.cuda.max_memory_allocated()/2**30:.2f}G"
                    )
        dev_rows = transcribe(model, processor, data.val, args.fe_variant, args)
        dev_score = score_rows(
            dev_rows, data.val, require_smoke_quality=args.limit is not None, fatal_empty=False
        )
        history.append({"epoch": epoch, "step": opt_step, "dev": dev_score})
        log(
            f"  epoch {epoch} dev CER={dev_score['cer']:.4f} "
            f"empty={dev_score['empty_rate']:.3f} n={dev_score['n']}"
        )
        if dev_score["cer"] < best_cer and (dev_score["empty_rate"] <= 0.25 or best_epoch < 0):
            best_cer = dev_score["cer"]
            best_epoch = epoch
            meta = {
                "tag": args.tag,
                "fold": args.fold,
                "epoch": epoch,
                "dev_cer": best_cer,
                "tune_scope": args.tune_scope,
                "teacher_mode": args.teacher_mode,
                "fe_variant": args.fe_variant,
                "saved_at": now_iso(),
            }
            save_best(model, processor, best_dir, meta)
            log(f"  saved new best adapter -> {best_dir.relative_to(REPO)}")
    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_reserved = torch.cuda.max_memory_reserved() / 2**30
    return {
        "best_dir": str(best_dir.relative_to(REPO)),
        "best_epoch": best_epoch,
        "best_dev_cer": best_cer,
        "history": history,
        "optimizer_steps": opt_step,
        "step_seconds": step_times,
        "mean_step_seconds": float(np.mean(step_times)) if step_times else None,
        "peak_gpu_allocated_gib": peak_alloc,
        "peak_gpu_reserved_gib": peak_reserved,
        "alignment": alignment,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True, choices=[1, 2, 3, 4])
    ap.add_argument("--fe-variant", default="e1gl_a2.00")
    ap.add_argument("--train-fe-variants", default=None)
    ap.add_argument("--tune-scope", choices=["audio_only", "audio_llm"], default="audio_llm")
    ap.add_argument("--teacher-mode", choices=["live", "frozen_base"], default="live")
    ap.add_argument("--lambda-air", type=float, default=1.0)
    ap.add_argument("--lambda-he", type=float, default=1.0)
    ap.add_argument("--lambda-cons", type=float, default=1.0)
    ap.add_argument("--cons-grad", choices=["he", "both"], default="he")
    ap.add_argument("--kd-temp", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--grad-norm", type=float, default=1.0)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--supervise-prefix", action="store_true")
    ap.add_argument("--skip-eos-kl", action="store_true")
    ap.add_argument("--air-self-hyp", default=None)
    ap.add_argument("--smoke-checks-only", action="store_true")
    ap.add_argument("--skip-smoke-preflight", action="store_true")
    ap.add_argument("--log-every", type=int, default=20)
    args = ap.parse_args()

    if args.train_fe_variants:
        variants = [x.strip() for x in args.train_fe_variants.split(",") if x.strip()]
    else:
        variants = [args.fe_variant]
    if not variants:
        ap.error("--train-fe-variants is empty")
    args.train_fe_variants = variants

    seed_everything(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_fold_data(args)
    model_path = resolve_model_path(args.model_path)
    processor = load_processor(model_path, "right")
    model = load_base_model(model_path, args.device)
    log(f"loaded {model_path}")
    log(f"splits: {data.audit}")

    preflight: dict[str, Any] = {}
    frozen_enc = frozen_baseline = frozen_uids = None
    if not args.skip_smoke_preflight:
        if args.teacher_mode == "frozen_base":
            frozen_enc, frozen_baseline, frozen_uids = capture_frozen_logits(
                model, processor, data.train, args, args.device
            )
        eq_model = load_base_model(model_path, args.device, dtype_override=torch.float32)
        try:
            preflight["batch_equivalence"] = check_batch_equivalence(
                eq_model, processor, data.train, args, args.device
            )
        finally:
            del eq_model
            gc.collect()
            torch.cuda.empty_cache()
        log(f"preflight batch equivalence passed: {preflight['batch_equivalence']['abs_diff']:.3e}")

    model = inject_adapter(model, args)
    freeze = assert_trainable_isolation(model, args)
    preflight["freeze_isolation"] = {"passed": True, **freeze}
    log(
        f"trainable: total={freeze['total_trainable']} audio={freeze['audio_tower']} "
        f"projector={freeze['multi_modal_projector']} llm={freeze['language_model']}"
    )
    if args.teacher_mode == "frozen_base" and frozen_enc is not None:
        preflight["frozen_base_equivalence"] = check_frozen_base_equivalence(
            model, frozen_enc, frozen_baseline, frozen_uids
        )
        log(
            "preflight disable_adapter equivalence passed: "
            f"{preflight['frozen_base_equivalence']['max_abs_diff']:.3e}"
        )
    del frozen_baseline, frozen_enc
    gc.collect()
    torch.cuda.empty_cache()

    if args.smoke_checks_only:
        out = OUT / f"preflight_{args.tag}_fold{args.fold}.json"
        save_json({
            "experiment": "Phase1A-prep/Part2/preflight",
            "config": vars(args),
            "split_audit": data.audit,
            "preflight": preflight,
            "generated_at": now_iso(),
        }, out)
        log(f"preflight only -> {out.relative_to(REPO)}")
        return

    train_meta = train_and_select(model, processor, data, args, args.device)
    best_dir = REPO / train_meta["best_dir"]
    del model
    gc.collect()
    torch.cuda.empty_cache()
    eval_model, eval_processor = load_adapter_for_eval(model_path, best_dir, args.device)
    log(f"reloaded best adapter {best_dir.relative_to(REPO)}")

    dev_rows = transcribe(eval_model, eval_processor, data.val, args.fe_variant, args)
    test_rows = transcribe(eval_model, eval_processor, data.test, args.fe_variant, args)
    require_smoke = args.limit is not None
    dev = score_rows(dev_rows, data.val, require_smoke_quality=require_smoke)
    test = score_rows(test_rows, data.test, require_smoke_quality=require_smoke)
    dev_hyp = OUT / f"hyp_{args.tag}_fold{args.fold}_dev.jsonl"
    test_hyp = OUT / f"hyp_{args.tag}_fold{args.fold}.jsonl"
    save_jsonl(dev_rows, dev_hyp)
    save_jsonl(test_rows, test_hyp)

    full_micro = math.ceil(data.n_train_pairs_full / args.batch_size)
    full_steps = math.ceil(full_micro / args.grad_accum) * args.epochs
    est_full = (
        train_meta["mean_step_seconds"] * full_steps
        if train_meta["mean_step_seconds"] is not None else None
    )
    metrics = {
        "experiment": "Phase1A-prep/Part2",
        "schema_version": 1,
        "model": REPO_ID,
        "model_path": model_path,
        "tag": args.tag,
        "fold": args.fold,
        "split_audit": data.audit,
        "config": vars(args),
        "trainable_parameters": train_meta.get("trainable", freeze),
        "train": {
            "best_epoch": train_meta["best_epoch"],
            "best_dev_cer": train_meta["best_dev_cer"],
            "optimizer_steps": train_meta["optimizer_steps"],
            "mean_step_seconds": train_meta["mean_step_seconds"],
            "peak_gpu_allocated_gib": train_meta["peak_gpu_allocated_gib"],
            "peak_gpu_reserved_gib": train_meta["peak_gpu_reserved_gib"],
            "history": train_meta["history"],
            "best_dir": train_meta["best_dir"],
        },
        "dev": dev,
        "test": test,
        "dev_hyp_path": str(dev_hyp.relative_to(REPO)),
        "test_hyp_path": str(test_hyp.relative_to(REPO)),
        "smoke_assertions": {
            "batch_equivalence": preflight.get("batch_equivalence"),
            "alignment": train_meta["alignment"],
            "freeze_isolation": preflight.get("freeze_isolation"),
            "frozen_base_equivalence": preflight.get("frozen_base_equivalence"),
            "e2e": {
                "passed": True,
                "n_dev": dev["n"],
                "n_test": test["n"],
                "dev_nonempty": dev["n_empty"] == 0,
                "test_nonempty": test["n_empty"] == 0,
                "dev_cjk_rate": dev["cjk_rate"],
                "test_cjk_rate": test["cjk_rate"],
                "no_tag_pollution": True,
            },
        },
        "estimated_full_fold": {
            "n_train_pairs_full": data.n_train_pairs_full,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "epochs": args.epochs,
            "full_optimizer_steps": full_steps,
            "seconds": est_full,
            "hours": est_full / 3600 if est_full is not None else None,
        },
        "generated_at": now_iso(),
    }
    metrics["smoke_assertions"]["freeze_isolation"].update({"trainable_counts": freeze})
    metrics["trainable_parameters"] = freeze
    out = OUT / f"metrics_{args.tag}_fold{args.fold}.json"
    save_json(metrics, out)
    log(f"test CER={test['cer']:.4f} macro={test['macro_4group']} S/D/I={test['sub']}/{test['del']}/{test['ins']}")
    log(f"metrics -> {out.relative_to(REPO)}")


if __name__ == "__main__":
    main()
