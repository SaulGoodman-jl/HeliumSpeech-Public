#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 1B-2: unsupervised test-time speaker/channel adaptation for Qwen3-ASR.

This script deliberately separates adaptation from scoring.  Ground-truth text is
replaced in memory by an access guard before any baseline generation or training,
and is restored only after every unit has finished adapting.  Training targets are
always ``pseudo_pool[uid]["qwen_mbr_raw"]``; the real ``Utterance.text`` field is
never used for weighting, view selection, early stopping, or teacher forcing.

The heavy Qwen3-ASR base model is loaded once.  Each speaker/group unit starts from
a fresh copy of the initial LoRA/projector trainable state and a fresh AdamW
optimizer, avoiding twelve full 4 GB model reloads.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import os
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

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
    load_utterances,
    log,
    normalize_text,
    save_json,
    save_jsonl,
    seed_everything,
)
from exp_a2_qwen3_ccft import (  # noqa: E402
    LANGUAGE_PREFIX_RE,
    TAG_RE,
    EncodedBatch,
    aligned_token_logits,
    assert_trainable_isolation,
    clean_hyp,
    encode_side,
    inject_adapter,
    load_base_model,
    load_processor,
    model_out,
    resolve_audio,
    resolve_model_path,
    symmetric_kl_from_aligned,
    transcribe,
)

REPO_ID = "Qwen/Qwen3-ASR-1.7B-hf"
DEFAULT_MODEL_PATH = os.environ.get("QWEN3_ASR_MODEL", "Qwen/Qwen3-ASR-1.7B")
OUT = REPO / "results" / "exp" / "b_tta"
A1 = REPO / "results" / "exp" / "a1"
WARMUP_RATIO = 0.10
MAX_GRAD_NORM = 1.0


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def safe_filename_token(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._")
    return token or "x"


def repo_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO / path


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO))
    except ValueError:
        return str(path)


def parse_csv(value: str | None) -> list[str]:
    if value is None:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def dedupe(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


# --------------------------------------------------------------------------- #
# Ground-truth access guard
# --------------------------------------------------------------------------- #
class _ForbiddenGroundTruth:
    """An in-memory sentinel that raises on accidental transcript access."""

    __slots__ = ("uid",)

    def __init__(self, uid: str):
        object.__setattr__(self, "uid", uid)

    def _boom(self, *_args, **_kwargs):
        raise AssertionError(
            f"ground-truth text for {self.uid} was accessed before final scoring"
        )

    __str__ = _boom
    __repr__ = _boom
    __format__ = _boom
    __len__ = _boom
    __iter__ = _boom
    __getitem__ = _boom
    __bool__ = _boom
    __eq__ = _boom
    __hash__ = _boom
    __getattr__ = _boom


def guard_ground_truth(utts) -> dict[str, str]:
    saved: dict[str, str] = {}
    for utt in utts:
        saved[utt.uid] = utt.__dict__["text"]
        utt.__dict__["text"] = _ForbiddenGroundTruth(utt.uid)
    return saved


def restore_ground_truth(utts, saved: dict[str, str]) -> None:
    for utt in utts:
        utt.__dict__["text"] = saved[utt.uid]


# --------------------------------------------------------------------------- #
# Pseudo-pool and minimal training/evaluation views
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PseudoRecord:
    uid: str
    raw: str
    consensus_ed: float | None
    best_view: str | None


@dataclass(frozen=True)
class TrainSample:
    """Training-only view of an utterance.

    There is intentionally no ``text`` field: the only target available to the
    adaptation path is the pseudo-pool value in ``target``.
    """

    uid: str
    target: str
    normal_wav: str | None
    consensus_ed: float | None
    best_view: str | None
    valid_views: tuple[str, ...]


@dataclass(frozen=True)
class PseudoUtterance:
    """The minimal fields consumed by the imported ``encode_side`` helper."""

    uid: str
    text: str


@dataclass
class EvalUtterance:
    """Evaluation proxy with a blank ref.

    The imported ``transcribe`` helper writes a ``ref`` field but does not feed
    text to the model.  Keeping it blank here guarantees that no real transcript
    is read before final scoring; refs are attached afterwards.
    """

    uid: str
    text: str
    speaker_id: str
    group: str
    duration: float
    normal_wav: str | None


@dataclass
class UnitTask:
    name: str
    adapt: list[Any]
    eval: list[Any]
    audit: dict[str, Any] = field(default_factory=dict)


def _as_optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def load_pseudo_pool(path: Path) -> dict[str, PseudoRecord]:
    records: dict[str, PseudoRecord] = {}
    n_rows = 0
    if not path.exists():
        raise FileNotFoundError(f"pseudo pool not found: {path}")
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"bad JSON in {path}:{line_no}") from exc
            uid = str(row.get("uid") or row.get("id") or "").strip()
            if not uid:
                raise ValueError(f"pseudo-pool row {line_no} has no uid/id")
            raw = row.get("qwen_mbr_raw", "")
            raw = "" if raw is None else str(raw).strip()
            best = row.get("best_qwen_view")
            best = None if best is None or not str(best).strip() else str(best).strip()
            record = PseudoRecord(
                uid=uid,
                raw=raw,
                consensus_ed=_as_optional_float(row.get("consensus_ed")),
                best_view=best,
            )
            if uid in records and records[uid] != record:
                raise ValueError(f"conflicting duplicate pseudo-pool uid: {uid}")
            records[uid] = record
            n_rows += 1
    n_nonempty = sum(1 for record in records.values() if record.raw)
    n_best = sum(1 for record in records.values() if record.best_view)
    log(
        f"pseudo pool: {len(records)} unique uids ({n_rows} rows), "
        f"{n_nonempty} non-empty qwen_mbr_raw, {n_best} with best_qwen_view"
    )
    return records


def view_audio_path(view: str, utt: Any) -> str:
    return abs_path(resolve_audio(view, utt.uid, utt.normal_wav))


def view_exists(view: str, utt: Any) -> bool:
    try:
        return Path(view_audio_path(view, utt)).is_file()
    except (FileNotFoundError, ValueError):
        return False


def view_exists_for(view: str, uid: str, normal_wav: str | None) -> bool:
    try:
        return Path(abs_path(resolve_audio(view, uid, normal_wav))).is_file()
    except (FileNotFoundError, ValueError):
        return False


def valid_train_views(utt: Any, train_views: Sequence[str]) -> tuple[str, ...]:
    return tuple(view for view in train_views if view_exists(view, utt))


def assert_eval_views_exist(tasks: Sequence[UnitTask], eval_views: Sequence[str]) -> None:
    missing: list[tuple[str, str]] = []
    for task in tasks:
        for utt in task.eval:
            for view in eval_views:
                if not view_exists(view, utt):
                    missing.append((utt.uid, view))
                    if len(missing) >= 8:
                        break
            if len(missing) >= 8:
                break
        if len(missing) >= 8:
            break
    if missing:
        preview = ", ".join(f"{uid}@{view}" for uid, view in missing[:4])
        raise FileNotFoundError(f"missing eval-view audio (first: {preview})")


# --------------------------------------------------------------------------- #
# Protocol construction
# --------------------------------------------------------------------------- #
def _unit_audit(adapt: Sequence[Any], eval_utts: Sequence[Any], calib_k: int) -> dict[str, Any]:
    adapt_uids = [utt.uid for utt in adapt]
    eval_uids = [utt.uid for utt in eval_utts]
    return {
        "adapt_uids": adapt_uids,
        "eval_uids": eval_uids,
        "n_adapt": len(adapt_uids),
        "n_eval": len(eval_uids),
        "calib_k": calib_k,
    }


def _chrono_key(utt: Any) -> tuple[str, int, str]:
    m = re.search(r"_(\d+)$", utt.uid)
    return (utt.speaker_id, int(m.group(1)) if m else 0, utt.uid)


def build_unit_tasks(protocol: str, utts: Sequence[Any], calib_k: int) -> tuple[list[UnitTask], dict[str, Any]]:
    by_speaker: dict[str, list[Any]] = defaultdict(list)
    by_group: dict[str, list[Any]] = defaultdict(list)
    for utt in utts:
        by_speaker[utt.speaker_id].append(utt)
        by_group[utt.group].append(utt)

    tasks: list[UnitTask] = []
    split_audit: dict[str, Any] = {}
    if protocol in ("split50", "split50_chrono"):
        use_chrono = (protocol == "split50_chrono")
        key_fn = _chrono_key if use_chrono else (lambda utt: utt.uid)
        for speaker in sorted(by_speaker):
            ordered = sorted(by_speaker[speaker], key=key_fn)
            mid = len(ordered) // 2
            adapt = ordered[:mid]
            if calib_k > 0:
                adapt = adapt[:calib_k]
            eval_utts = ordered[mid:]
            adapt_uids = [utt.uid for utt in adapt]
            eval_uids = [utt.uid for utt in eval_utts]
            assert set(adapt_uids).isdisjoint(eval_uids), f"{speaker}: {protocol} overlap"
            if not use_chrono:
                assert adapt_uids == sorted(adapt_uids), f"{speaker}: adapt not sorted"
                assert eval_uids == sorted(eval_uids), f"{speaker}: eval not sorted"
                order_ok = not adapt_uids or not eval_uids or max(adapt_uids) < min(eval_uids)
                assert order_ok, f"{speaker}: adapt/eval order is not leakage-free"
            else:
                order_ok = not adapt or not eval_utts or max(_chrono_key(u) for u in adapt) < min(_chrono_key(u) for u in eval_utts)
                assert order_ok, f"{speaker}: chrono adapt/eval order violation"
            audit = _unit_audit(adapt, eval_utts, calib_k)
            audit.update({
                "mid": mid,
                "train_eval_disjoint": True,
                "all_train_precede_eval_sorted": True,
                "chronological_numeric_order": use_chrono,
                "transductive": False,
            })
            tasks.append(UnitTask(speaker, list(adapt), list(eval_utts), audit))
            split_audit[speaker] = {
                "n_total": len(ordered),
                "mid": mid,
                "n_adapt": len(adapt),
                "n_eval": len(eval_utts),
                "capped_by_mid": bool(calib_k > mid) if calib_k > 0 else False,
                "train_eval_disjoint": True,
                "all_train_precede_eval_sorted": True,
                "chronological_numeric_order": use_chrono,
            }
    elif protocol == "group_split50_chrono":
        for group in GROUPS:
            g_adapt: list[Any] = []
            g_eval: list[Any] = []
            g_spks = sorted({u.speaker_id for u in by_group.get(group, [])})
            for speaker in g_spks:
                ordered = sorted(by_speaker[speaker], key=_chrono_key)
                mid = len(ordered) // 2
                sp_adapt = ordered[:mid]
                if calib_k > 0:
                    sp_adapt = sp_adapt[:calib_k]
                sp_eval = ordered[mid:]
                assert set(u.uid for u in sp_adapt).isdisjoint(u.uid for u in sp_eval)
                assert not sp_adapt or not sp_eval or max(_chrono_key(u) for u in sp_adapt) < min(_chrono_key(u) for u in sp_eval)
                g_adapt.extend(sp_adapt)
                g_eval.extend(sp_eval)
                split_audit[speaker] = {
                    "group": group,
                    "n_total": len(ordered),
                    "mid": mid,
                    "n_adapt": len(sp_adapt),
                    "n_eval": len(sp_eval),
                    "capped_by_mid": bool(calib_k > mid) if calib_k > 0 else False,
                    "train_eval_disjoint": True,
                    "chronological_numeric_order": True,
                }
            audit = _unit_audit(g_adapt, g_eval, calib_k)
            audit.update({
                "train_eval_disjoint": True,
                "all_train_precede_eval_sorted": True,
                "chronological_numeric_order": True,
                "transductive": False,
                "eval_equals_adapt": False,
            })
            tasks.append(UnitTask(group, g_adapt, g_eval, audit))
    elif protocol == "group":
        for group in GROUPS:
            group_utts = sorted(by_group.get(group, []), key=lambda utt: utt.uid)
            if not group_utts:
                raise RuntimeError(f"group {group} has no utterances")
            audit = _unit_audit(group_utts, group_utts, 0)
            audit.update({
                "train_eval_disjoint": False,
                "all_train_precede_eval_sorted": None,
                "transductive": True,
                "eval_equals_adapt": True,
            })
            tasks.append(UnitTask(group, list(group_utts), list(group_utts), audit))
        n_group = sum(len(by_group.get(group, [])) for group in GROUPS)
        assert n_group == len(utts), "group protocol does not partition all utterances"
    elif protocol == "speaker":
        for speaker in sorted(by_speaker):
            speaker_utts = sorted(by_speaker[speaker], key=lambda utt: utt.uid)
            audit = _unit_audit(speaker_utts, speaker_utts, 0)
            audit.update({
                "train_eval_disjoint": False,
                "all_train_precede_eval_sorted": None,
                "transductive": True,
                "eval_equals_adapt": True,
            })
            tasks.append(UnitTask(speaker, list(speaker_utts), list(speaker_utts), audit))
    else:
        raise ValueError(f"unknown protocol: {protocol}")

    if not tasks:
        raise RuntimeError(f"no units constructed for protocol {protocol}")
    return tasks, split_audit


def select_units(tasks: Sequence[UnitTask], wanted: Sequence[str]) -> list[UnitTask]:
    if not wanted:
        return list(tasks)
    by_name = {task.name.upper(): task for task in tasks}
    selected: list[UnitTask] = []
    seen: set[str] = set()
    missing: list[str] = []
    for raw_name in wanted:
        key = raw_name.upper()
        if key not in by_name:
            missing.append(raw_name)
            continue
        if key not in seen:
            seen.add(key)
            selected.append(by_name[key])
    if missing:
        available = ", ".join(task.name for task in tasks)
        raise SystemExit(f"unknown --units value(s): {missing}; available: {available}")
    return selected


def apply_smoke_subset(tasks: Sequence[UnitTask], units_requested: bool) -> list[UnitTask]:
    if units_requested:
        chosen = tasks[0]
    else:
        chosen = next((task for task in tasks if task.name == "H10"), tasks[0])
    adapt = chosen.adapt[:12]
    eval_utts = chosen.eval[:8]
    if not adapt or not eval_utts:
        raise RuntimeError(f"smoke unit {chosen.name} has empty adapt/eval split")
    return [UnitTask(chosen.name, list(adapt), list(eval_utts), dict(chosen.audit))]


def finalize_unit_audit(
    task: UnitTask,
    protocol: str,
    pseudo_pool: dict[str, PseudoRecord],
) -> dict[str, Any]:
    adapt_uids = [utt.uid for utt in task.adapt]
    eval_uids = [utt.uid for utt in task.eval]
    disjoint = set(adapt_uids).isdisjoint(eval_uids)
    if protocol in ("split50", "split50_chrono", "group_split50_chrono"):
        assert disjoint, f"{task.name}: {protocol} train/eval overlap"
        if protocol == "split50":
            order_ok = not adapt_uids or not eval_uids or max(adapt_uids) < min(eval_uids)
            assert order_ok, f"{task.name}: split50 train/eval order violation"
        else:
            order_ok = True
    else:
        assert set(eval_uids).issubset(adapt_uids), f"{task.name}: eval outside transductive pool"
        order_ok = None

    missing = [uid for uid in adapt_uids if uid not in pseudo_pool]
    empty = [uid for uid in adapt_uids if uid in pseudo_pool and not pseudo_pool[uid].raw]
    with_best = sum(1 for uid in adapt_uids if uid in pseudo_pool and pseudo_pool[uid].best_view)
    audit = dict(task.audit)
    audit.update({
        "train_uids": adapt_uids,
        "eval_uids": eval_uids,
        "train_eval_disjoint": disjoint,
        "all_train_precede_eval_sorted": order_ok,
        "transductive": protocol != "split50",
        "ground_truth_used_in_training": False,
        "training_target_source": "pseudo_pool.qwen_mbr_raw",
        "ground_truth_text_access_guard_active": True,
        "pseudo_pool_missing_count": len(missing),
        "pseudo_pool_empty_count": len(empty),
        "pseudo_pool_best_view_count": with_best,
        "pseudo_pool_missing_first": missing[:8],
        "pseudo_pool_empty_first": empty[:8],
    })
    return audit


# --------------------------------------------------------------------------- #
# Adaptation examples and baseline cache
# --------------------------------------------------------------------------- #
def consensus_weight(consensus_ed: float | None, args) -> float:
    if consensus_ed is None or not math.isfinite(consensus_ed):
        return 0.0
    if consensus_ed > args.max_consensus_ed:
        return 0.0
    return float(math.exp(-max(0.0, consensus_ed) / args.weight_temp))


def kl_enabled(sample: TrainSample, args) -> bool:
    if args.lambda_kl <= 0:
        return False
    if args.kl_all_utts:
        return True
    return sample.consensus_ed is not None and sample.consensus_ed <= args.max_consensus_ed


def make_train_samples(
    task: UnitTask,
    pseudo_pool: dict[str, PseudoRecord],
    args,
) -> tuple[list[TrainSample], dict[str, Any]]:
    samples: list[TrainSample] = []
    skipped_empty: list[str] = []
    skipped_no_view: list[str] = []
    skipped_no_signal: list[str] = []
    missing_pool: list[str] = []
    for utt in sorted(task.adapt, key=lambda item: item.uid):
        record = pseudo_pool.get(utt.uid)
        if record is None:
            missing_pool.append(utt.uid)
        target = record.raw if record is not None else ""
        if not target:
            skipped_empty.append(utt.uid)
            continue
        views = valid_train_views(utt, args.train_views)
        if not views:
            skipped_no_view.append(utt.uid)
            continue
        weight = consensus_weight(record.consensus_ed, args)
        sample = TrainSample(
            uid=utt.uid,
            target=target,
            normal_wav=utt.normal_wav,
            consensus_ed=record.consensus_ed,
            best_view=record.best_view,
            valid_views=views,
        )
        contributes_ce = args.lambda_ce > 0 and weight > 0.0
        contributes_kl = kl_enabled(sample, args)
        if not contributes_ce and not contributes_kl:
            skipped_no_signal.append(utt.uid)
            continue
        samples.append(sample)
    audit = {
        "n_adapt": len(task.adapt),
        "n_train_samples": len(samples),
        "pseudo_pool_missing_count": len(missing_pool),
        "pseudo_pool_missing_first": missing_pool[:8],
        "skipped_empty_pseudo_count": len(skipped_empty),
        "skipped_empty_pseudo_first": skipped_empty[:8],
        "skipped_no_train_view_count": len(skipped_no_view),
        "skipped_no_train_view_first": skipped_no_view[:8],
        "skipped_no_signal_count": len(skipped_no_signal),
        "skipped_no_signal_first": skipped_no_signal[:8],
    }
    return samples, audit


def make_eval_proxy(utt: Any) -> EvalUtterance:
    return EvalUtterance(
        uid=utt.uid,
        text="",
        speaker_id=utt.speaker_id,
        group=utt.group,
        duration=utt.duration,
        normal_wav=utt.normal_wav,
    )


def baseline_candidate_paths(view: str) -> list[Path]:
    safe_view = safe_filename_token(view)
    b_mbr = REPO / "results" / "exp" / "b_mbr"
    paths: list[Path] = [
        OUT / f"cache_zeroshot_{safe_view}.jsonl",
        b_mbr / f"hyp_qwen3_{view}.jsonl",
        A1 / "sweep" / f"hyp_{view}.jsonl",
    ]
    if view == "e1gl_a2.00":
        paths.append(A1 / "hyp_qwen3_asr_1.7b_auto_e1gl.jsonl")
    if view in {"normal", "air"}:
        paths.append(A1 / "hyp_qwen3_asr_1.7b_auto_normal.jsonl")
    out: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if path not in seen:
            seen.add(path)
            out.append(path)
    return out


def _read_hyp_file(path: Path, wanted: set[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                log(f"  !! ignoring malformed baseline row {path.name}:{line_no}")
                continue
            uid = str(row.get("id") or row.get("uid") or "").strip()
            if not uid or uid not in wanted:
                continue
            hyp = clean_hyp(str(row.get("hyp", "") or ""))
            if uid not in out:
                out[uid] = hyp
    return out


def _compute_baseline_hyps(
    model,
    processor,
    proxies: Sequence[EvalUtterance],
    view: str,
    args,
) -> dict[str, str]:
    if not proxies:
        return {}
    if not hasattr(model, "disable_adapter"):
        raise RuntimeError("baseline requires a PeftModel with disable_adapter()")
    was_training = model.training
    model.eval()
    try:
        with model.disable_adapter():
            rows = transcribe(model, processor, list(proxies), view, args)
    finally:
        model.train(was_training)
    if len(rows) != len(proxies):
        raise RuntimeError(f"baseline transcribe returned {len(rows)} rows for {len(proxies)} uids")
    return {
        row["id"]: clean_hyp(str(row.get("hyp", "") or ""))
        for row in rows
    }


def ensure_baseline_cache(
    view: str,
    needed_uids: Sequence[str],
    proxy_by_uid: dict[str, EvalUtterance],
    model,
    processor,
    args,
) -> tuple[dict[str, str], dict[str, Any]]:
    needed = set(needed_uids)
    hyps: dict[str, str] = {}
    sources: list[str] = []
    for path in baseline_candidate_paths(view):
        rows = _read_hyp_file(path, needed)
        if rows:
            sources.append(rel(path))
            added = 0
            for uid, hyp in rows.items():
                if uid not in hyps:
                    hyps[uid] = hyp
                    added += 1
            if added:
                log(f"  baseline {view}: +{added} cached hyps from {rel(path)}")

    missing = sorted(uid for uid in needed if uid not in hyps)
    computed: list[str] = []
    if missing:
        proxies = [proxy_by_uid[uid] for uid in missing]
        log(f"  baseline {view}: computing zero-shot disable_adapter hyps for {len(missing)} uids")
        new_hyps = _compute_baseline_hyps(model, processor, proxies, view, args)
        for uid in missing:
            hyps[uid] = new_hyps[uid]
            computed.append(uid)
        cache_path = OUT / f"cache_zeroshot_{safe_filename_token(view)}.jsonl"
        computed_set = set(computed)
        cache_rows = [
            {
                "id": uid,
                "hyp": hyps[uid],
                "hyp_norm": normalize_text(hyps[uid]),
                "variant": view,
                "source": (
                    "disable_adapter_zero_shot"
                    if uid in computed_set
                    else "existing_base_model_hyp"
                ),
            }
            for uid in sorted(needed)
        ]
        save_jsonl(cache_rows, cache_path)
        sources.append(rel(cache_path))

    still_missing = sorted(uid for uid in needed if uid not in hyps)
    if still_missing:
        raise RuntimeError(
            f"baseline {view} missing {len(still_missing)} hyps, first={still_missing[:4]}"
        )
    meta = {
        "view": view,
        "n_needed": len(needed),
        "n_loaded_from_existing": len(needed) - len(computed),
        "n_computed": len(computed),
        "computed_first": computed[:8],
        "sources": sources,
    }
    return hyps, meta


# --------------------------------------------------------------------------- #
# Model state reset, probes, and losses
# --------------------------------------------------------------------------- #
def capture_trainable_state(model) -> dict[str, torch.Tensor]:
    state = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    if not state:
        raise RuntimeError("no trainable parameters captured")
    return state


def reset_trainable_state(model, initial_state: dict[str, torch.Tensor]) -> None:
    named = dict(model.named_parameters())
    missing = [name for name in initial_state if name not in named]
    if missing:
        raise RuntimeError(f"adapter parameter names changed across units: {missing[:4]}")
    with torch.no_grad():
        for name, value in initial_state.items():
            named[name].copy_(value)
    model.zero_grad(set_to_none=True)


def make_probe(sample: TrainSample, processor, args):
    view = sample.valid_views[0]
    utt = PseudoUtterance(sample.uid, sample.target)
    path = abs_path(resolve_audio(view, sample.uid, sample.normal_wav))
    enc = encode_side(processor, [utt], [path], supervise_prefix=False).to(args.device)
    return {"enc": enc, "uid": sample.uid, "view": view}


def _capture_logits(model, enc: EncodedBatch, disable_adapter: bool) -> torch.Tensor:
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            if disable_adapter:
                with model.disable_adapter():
                    logits = model_out(model, enc, labels=False).logits
            else:
                logits = model_out(model, enc, labels=False).logits
    finally:
        model.train(was_training)
    return logits.detach().to("cpu")


def probe_logits(model, probe) -> tuple[torch.Tensor, torch.Tensor]:
    adapter_logits = _capture_logits(model, probe["enc"], disable_adapter=False)
    base_logits = _capture_logits(model, probe["enc"], disable_adapter=True)
    return adapter_logits, base_logits


def max_abs_diff(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((left.float() - right.float()).abs().max().item())


def per_sample_ce(
    logits: torch.Tensor,
    labels: torch.Tensor,
    label_smoothing: float,
) -> torch.Tensor:
    shifted_logits = logits[:, :-1, :].contiguous()
    shifted_labels = labels[:, 1:].contiguous()
    if shifted_labels.numel() == 0:
        raise RuntimeError("empty shifted labels for CE")
    mask = shifted_labels.ne(-100)
    if not bool(mask.any(dim=1).all()):
        bad = mask.any(dim=1).nonzero().flatten().tolist()
        raise RuntimeError(f"CE batch contains samples without valid tokens: {bad}")
    token_loss = F.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.size(-1)),
        shifted_labels.reshape(-1),
        ignore_index=-100,
        label_smoothing=label_smoothing,
        reduction="none",
    ).reshape(shifted_labels.shape)
    return (token_loss * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


def weighted_ce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    label_smoothing: float,
) -> tuple[torch.Tensor, float]:
    per_sample = per_sample_ce(logits, labels, label_smoothing)
    weights = weights.to(device=per_sample.device, dtype=per_sample.dtype)
    numerator = (per_sample * weights).sum()
    weight_sum = float(weights.sum().detach().item())
    # Divide by batch size (not weight_sum) so low-confidence samples do not get
    # amplified to full batch gradient magnitude when other samples are masked out.
    loss = numerator / max(int(weights.numel()), 1)
    return loss, weight_sum


def cosine_lr_at(step: int, total_steps: int, base_lr: float) -> float:
    if total_steps <= 0:
        return base_lr
    warmup_steps = max(1, int(total_steps * WARMUP_RATIO))
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def _choose_anchor_view(sample: TrainSample, student_view: str, args) -> str:
    if args.use_anchor_view:
        if sample.best_view and view_exists_for(
            sample.best_view, sample.uid, sample.normal_wav
        ):
            return sample.best_view
        return sample.valid_views[0]
    for view in sample.valid_views:
        if view != student_view:
            return view
    return student_view


def _teacher_logits_for_subset(
    model,
    processor,
    batch: Sequence[TrainSample],
    student_views: dict[str, str],
    subset: Sequence[int],
    args,
) -> tuple[torch.Tensor, EncodedBatch, dict[str, int]]:
    subset_samples = [batch[index] for index in subset]
    pseudo_utts = [PseudoUtterance(sample.uid, sample.target) for sample in subset_samples]
    anchor_views = [
        _choose_anchor_view(sample, student_views[sample.uid], args)
        for sample in subset_samples
    ]
    paths = [
        abs_path(resolve_audio(view, sample.uid, sample.normal_wav))
        for view, sample in zip(anchor_views, subset_samples)
    ]
    enc_anchor = encode_side(processor, pseudo_utts, paths, supervise_prefix=False).to(args.device)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), model.disable_adapter():
            teacher_logits = model_out(model, enc_anchor, labels=False).logits
    finally:
        model.train(was_training)
    view_counts: dict[str, int] = defaultdict(int)
    for view in anchor_views:
        view_counts[view] += 1
    return teacher_logits, enc_anchor, dict(view_counts)


def train_one_unit(
    model,
    processor,
    task: UnitTask,
    samples: Sequence[TrainSample],
    initial_state: dict[str, torch.Tensor],
    probe,
    initial_probe_logits: tuple[torch.Tensor, torch.Tensor] | None,
    unit_index: int,
    require_reset_check: bool,
    args,
) -> dict[str, Any]:
    if not samples:
        raise RuntimeError(f"unit {task.name}: no trainable pseudo-labeled utterances")
    reset_trainable_state(model, initial_state)
    freeze = assert_trainable_isolation(model, args)
    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    reset_check: dict[str, Any] | None = None
    if unit_index > 0 and initial_probe_logits is not None:
        cur_adapter, cur_base = probe_logits(model, probe)
        adapter_diff = max_abs_diff(cur_adapter, initial_probe_logits[0])
        base_diff = max_abs_diff(cur_base, initial_probe_logits[1])
        reset_check = {
            "checked": True,
            "adapter_logits_max_abs_diff": adapter_diff,
            "base_logits_max_abs_diff": base_diff,
            "threshold": 1e-3,
            "passed": adapter_diff < 1e-3 and base_diff < 1e-3,
        }
        assert reset_check["passed"], f"unit {task.name}: adapter reset equivalence failed: {reset_check}"

    n_samples = len(samples)
    micro_per_epoch = math.ceil(n_samples / args.batch_size)
    total_steps = math.ceil(micro_per_epoch / args.grad_accum) * args.epochs
    if total_steps <= 0:
        raise RuntimeError(f"unit {task.name}: zero optimizer steps")

    rng = np.random.default_rng(args.seed + 10007 * unit_index)
    history: list[dict[str, Any]] = []
    opt_step = 0
    first_step_base_check: dict[str, Any] | None = None
    all_losses_finite = True
    last_lr = args.lr
    t_unit = time.perf_counter()

    log(
        f"  unit {task.name}: train={n_samples} eval={len(task.eval)} "
        f"micro/epoch={micro_per_epoch} opt_steps={total_steps}"
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(n_samples)
        epoch_views: dict[str, str] = {}
        student_view_counts: dict[str, int] = defaultdict(int)
        for sample in samples:
            index = int(rng.integers(0, len(sample.valid_views)))
            view = sample.valid_views[index]
            epoch_views[sample.uid] = view
            student_view_counts[view] += 1

        optimizer.zero_grad(set_to_none=True)
        accum_count = 0
        group_target = 1
        sums = {"loss": 0.0, "ce": 0.0, "kl": 0.0, "ce_weight": 0.0}
        n_micro = 0
        n_kl_tokens = 0
        anchor_view_counts: dict[str, int] = defaultdict(int)
        t_epoch = time.perf_counter()

        for micro_index, start in enumerate(range(0, n_samples, args.batch_size)):
            if accum_count == 0:
                group_start = (micro_index // args.grad_accum) * args.grad_accum
                group_target = min(args.grad_accum, micro_per_epoch - group_start)
            indices = order[start : start + args.batch_size]
            batch = [samples[int(index)] for index in indices]
            pseudo_utts = [PseudoUtterance(sample.uid, sample.target) for sample in batch]
            student_views = {sample.uid: epoch_views[sample.uid] for sample in batch}
            paths = [
                abs_path(resolve_audio(student_views[sample.uid], sample.uid, sample.normal_wav))
                for sample in batch
            ]
            enc_student = encode_side(
                processor, pseudo_utts, paths, supervise_prefix=False
            ).to(args.device)
            out_student = model_out(model, enc_student, labels=False)

            weights = torch.tensor(
                [consensus_weight(sample.consensus_ed, args) for sample in batch],
                dtype=torch.float32,
                device=out_student.logits.device,
            )
            if args.lambda_ce > 0:
                ce_loss, weight_sum = weighted_ce_loss(
                    out_student.logits,
                    enc_student.labels,
                    weights,
                    args.label_smoothing,
                )
            else:
                ce_loss = out_student.logits.new_zeros(())
                weight_sum = float(weights.sum().detach().item())

            kl_indices = [
                index for index, sample in enumerate(batch)
                if kl_enabled(sample, args)
            ]
            if kl_indices and args.lambda_kl > 0:
                teacher_logits, enc_anchor, anchor_counts = _teacher_logits_for_subset(
                    model, processor, batch, student_views, kl_indices, args
                )
                index_tensor = torch.tensor(
                    kl_indices, dtype=torch.long, device=out_student.logits.device
                )
                student_subset_logits = out_student.logits.index_select(0, index_tensor)
                student_subset_labels = enc_student.labels.index_select(0, index_tensor)
                kl_subset_uids = [batch[index].uid for index in kl_indices]
                lhs, las = aligned_token_logits(
                    student_subset_logits,
                    student_subset_labels,
                    teacher_logits,
                    enc_anchor.labels,
                    kl_subset_uids,
                    detach_air=True,
                    skip_eos=False,
                )
                kl_loss = symmetric_kl_from_aligned(lhs, las, args.kl_temp)
                n_kl_tokens += int(lhs.size(0))
                for view, count in anchor_counts.items():
                    anchor_view_counts[view] += count
            else:
                kl_loss = out_student.logits.new_zeros(())

            loss_raw = args.lambda_ce * ce_loss + args.lambda_kl * kl_loss
            loss_value = float(loss_raw.detach().item())
            ce_value = float(ce_loss.detach().item())
            kl_value = float(kl_loss.detach().item())
            finite = all(math.isfinite(value) for value in (loss_value, ce_value, kl_value))
            all_losses_finite = all_losses_finite and finite
            assert finite, (
                f"unit {task.name} epoch {epoch} micro {micro_index}: "
                f"non-finite loss loss={loss_value} ce={ce_value} kl={kl_value}"
            )
            if not loss_raw.requires_grad:
                raise RuntimeError(f"unit {task.name}: loss has no gradient graph")

            (loss_raw / group_target).backward()
            accum_count += 1
            n_micro += 1
            sums["loss"] += loss_value
            sums["ce"] += ce_value
            sums["kl"] += kl_value
            sums["ce_weight"] += weight_sum

            if accum_count >= group_target:
                last_lr = cosine_lr_at(opt_step, total_steps, args.lr)
                for group in optimizer.param_groups:
                    group["lr"] = last_lr
                torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1
                accum_count = 0

                if args.smoke and first_step_base_check is None and initial_probe_logits is not None:
                    _, cur_base = probe_logits(model, probe)
                    diff = max_abs_diff(cur_base, initial_probe_logits[1])
                    first_step_base_check = {
                        "checked": True,
                        "max_abs_diff": diff,
                        "threshold": 1e-3,
                        "passed": diff < 1e-3,
                        "optimizer_step": opt_step,
                    }
                    assert first_step_base_check["passed"], (
                        f"unit {task.name}: disable_adapter equivalence failed after step: "
                        f"max_diff={diff}"
                    )

                if opt_step == 1 or opt_step % args.log_every == 0 or opt_step == total_steps:
                    log(
                        f"    epoch {epoch} step {opt_step}/{total_steps} "
                        f"loss={loss_value:.4f} ce={ce_value:.4f} kl={kl_value:.4f} "
                        f"w_sum={weight_sum:.2f} lr={last_lr:.2e}"
                    )

        if accum_count:
            raise RuntimeError(
                f"unit {task.name} epoch {epoch}: unfinished gradient accumulation "
                f"({accum_count}/{group_target})"
            )
        assert opt_step > 0
        history.append({
            "epoch": epoch,
            "optimizer_steps": opt_step,
            "micro_batches": n_micro,
            "mean_loss": sums["loss"] / max(n_micro, 1),
            "mean_ce": sums["ce"] / max(n_micro, 1),
            "mean_kl": sums["kl"] / max(n_micro, 1),
            "ce_weight_sum": sums["ce_weight"],
            "kl_tokens": n_kl_tokens,
            "student_view_counts": dict(sorted(student_view_counts.items())),
            "anchor_view_counts": dict(sorted(anchor_view_counts.items())),
            "seconds": time.perf_counter() - t_epoch,
        })
        log(
            f"    epoch {epoch} done mean_loss={history[-1]['mean_loss']:.4f} "
            f"mean_ce={history[-1]['mean_ce']:.4f} mean_kl={history[-1]['mean_kl']:.4f}"
        )

    if args.smoke and first_step_base_check is None:
        raise RuntimeError(f"unit {task.name}: smoke did not execute a gradient step")
    if opt_step != total_steps:
        raise RuntimeError(
            f"unit {task.name}: executed {opt_step}/{total_steps} optimizer steps"
        )

    return {
        "unit": task.name,
        "n_eval": len(task.eval),
        "trainable_counts": freeze,
        "optimizer_steps": opt_step,
        "history": history,
        "all_losses_finite": all_losses_finite,
        "frozen_base_after_step": first_step_base_check,
        "adapter_reset_equivalence": reset_check,
        "seconds": time.perf_counter() - t_unit,
    }


# --------------------------------------------------------------------------- #
# Scoring and metrics
# --------------------------------------------------------------------------- #
def hygiene(hyps: Sequence[str]) -> dict[str, Any]:
    n_empty = sum(1 for hyp in hyps if not normalize_text(hyp))
    tag_leaks = sum(1 for hyp in hyps if TAG_RE.search(hyp or ""))
    language_leaks = sum(1 for hyp in hyps if LANGUAGE_PREFIX_RE.match(hyp or ""))
    replacement = sum(1 for hyp in hyps if "\ufffd" in (hyp or ""))
    return {
        "n_empty": n_empty,
        "empty_rate": n_empty / len(hyps) if hyps else 1.0,
        "special_tag_leaks": tag_leaks,
        "language_prefix_leaks": language_leaks,
        "replacement_char_leaks": replacement,
    }


def score_utterances(
    utts: Sequence[Any],
    hyps: Sequence[str],
    args,
    full_2584: bool,
) -> dict[str, Any]:
    if len(utts) != len(hyps):
        raise RuntimeError(f"score length mismatch: {len(utts)} utts vs {len(hyps)} hyps")
    refs = [utt.text for utt in utts]  # final scoring is the only ground-truth read
    overall = cer_stats(refs, hyps)
    by_group = breakdown(utts, refs, hyps, "group", seed=args.seed)
    by_speaker = breakdown(utts, refs, hyps, "speaker_id", seed=args.seed)
    group_cers = [by_group[group]["cer"] for group in GROUPS if group in by_group]
    macro = sum(group_cers) / len(GROUPS) if len(group_cers) == len(GROUPS) else None

    paired = [idx for idx, utt in enumerate(utts) if utt.paired]
    paired_stats = cer_stats(
        [refs[index] for index in paired],
        [hyps[index] for index in paired],
    )
    paired_by_group = breakdown(
        [utts[index] for index in paired],
        [refs[index] for index in paired],
        [hyps[index] for index in paired],
        "group",
        seed=args.seed,
    )
    paired_group_cers = [
        paired_by_group[group]["cer"]
        for group in GROUPS
        if group in paired_by_group
    ]
    paired_macro = (
        sum(paired_group_cers) / len(GROUPS)
        if len(paired_group_cers) == len(GROUPS)
        else None
    )
    if full_2584:
        assert len(paired) == 2269, f"expected 2269 paired utterances, got {len(paired)}"

    payload = {
        "n_utt": len(utts),
        "overall": overall,
        "micro": overall,
        "cer": overall["cer"],
        "macro_4group": macro,
        "by_group": by_group,
        "by_speaker": by_speaker,
        "paired_n": len(paired),
        "paired_micro": paired_stats,
        "paired_macro_4group": paired_macro,
        "paired_2269_micro": paired_stats if full_2584 else None,
        "paired_2269_macro_4group": paired_macro if full_2584 else None,
        "paired_2269_available": full_2584,
    }
    payload.update(hygiene(hyps))
    return payload


def _delta_entry(tta: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    delta = float(tta["cer"]) - float(base["cer"])
    return {
        "zero_shot_cer": float(base["cer"]),
        "tta_cer": float(tta["cer"]),
        "delta_cer": delta,
        "delta_cer_points": 100.0 * delta,
        "n_utt": int(tta.get("n_utt", 0)),
    }


def side_by_side(tta: dict[str, Any], zero: dict[str, Any]) -> dict[str, Any]:
    by_group: dict[str, Any] = {}
    group_deltas: list[float] = []
    for group in GROUPS:
        if group in tta["by_group"] and group in zero["by_group"]:
            entry = _delta_entry(tta["by_group"][group], zero["by_group"][group])
            by_group[group] = entry
            group_deltas.append(entry["delta_cer"])

    by_speaker: dict[str, Any] = {}
    speaker_deltas: list[float] = []
    for speaker in sorted(set(tta["by_speaker"]) & set(zero["by_speaker"])):
        entry = _delta_entry(tta["by_speaker"][speaker], zero["by_speaker"][speaker])
        by_speaker[speaker] = entry
        speaker_deltas.append(entry["delta_cer"])

    def counts(values: Sequence[float]) -> tuple[int, int, int]:
        improved = sum(1 for value in values if value < -1e-12)
        degraded = sum(1 for value in values if value > 1e-12)
        unchanged = len(values) - improved - degraded
        return improved, degraded, unchanged

    group_improved, group_degraded, group_unchanged = counts(group_deltas)
    speaker_improved, speaker_degraded, speaker_unchanged = counts(speaker_deltas)
    macro_delta = None
    if tta.get("macro_4group") is not None and zero.get("macro_4group") is not None:
        macro_delta = float(tta["macro_4group"]) - float(zero["macro_4group"])
    paired_delta = None
    if tta.get("paired_2269_micro") and zero.get("paired_2269_micro"):
        paired_delta = (
            float(tta["paired_2269_micro"]["cer"])
            - float(zero["paired_2269_micro"]["cer"])
        )
    return {
        "overall": _delta_entry(tta["overall"], zero["overall"]),
        "macro_4group": {
            "zero_shot": zero.get("macro_4group"),
            "tta": tta.get("macro_4group"),
            "delta": macro_delta,
            "delta_points": None if macro_delta is None else 100.0 * macro_delta,
        },
        "paired_2269": {
            "zero_shot": None if zero.get("paired_2269_micro") is None else zero["paired_2269_micro"]["cer"],
            "tta": None if tta.get("paired_2269_micro") is None else tta["paired_2269_micro"]["cer"],
            "delta": paired_delta,
            "delta_points": None if paired_delta is None else 100.0 * paired_delta,
        },
        "by_group": by_group,
        "by_speaker": by_speaker,
        "group_improved_count": group_improved,
        "group_degraded_count": group_degraded,
        "group_unchanged_count": group_unchanged,
        "speaker_improved_count": speaker_improved,
        "speaker_degraded_count": speaker_degraded,
        "speaker_unchanged_count": speaker_unchanged,
        "n_groups_compared": len(group_deltas),
        "n_speakers_compared": len(speaker_deltas),
    }


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args(argv: Sequence[str] | None = None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--protocol",
        required=True,
        choices=["split50", "split50_chrono", "group_split50_chrono", "group", "speaker"],
    )
    ap.add_argument("--tune-scope", default="audio_only", choices=["audio_only", "audio_llm"])
    ap.add_argument("--pseudo-pool", default="results/exp/b_mbr/pseudo_pool.jsonl")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    ap.add_argument("--init-adapter", default=None)
    ap.add_argument("--train-views", default="e1gl_a2.00,e1b_a2.00,e1b_a2.20")
    ap.add_argument("--eval-views", default="e1gl_a2.00")
    ap.add_argument("--use-anchor-view", dest="use_anchor_view", action="store_true", default=True)
    ap.add_argument("--no-anchor-view", dest="use_anchor_view", action="store_false")
    ap.add_argument("--max-consensus-ed", type=float, default=0.15)
    ap.add_argument("--weight-temp", type=float, default=0.08)
    ap.add_argument("--kl-all-utts", dest="kl_all_utts", action="store_true", default=True)
    ap.add_argument("--no-kl-all-utts", dest="kl_all_utts", action="store_false")
    ap.add_argument("--lambda-ce", type=float, default=1.0)
    ap.add_argument("--lambda-kl", type=float, default=1.0)
    ap.add_argument("--kl-temp", type=float, default=1.5)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--eval-batch-size", type=int, default=32)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--lora-alpha", type=int, default=16)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--calib-k", type=int, default=0)
    ap.add_argument("--units", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args(argv)

    args.train_views = dedupe(parse_csv(args.train_views))
    args.eval_views = dedupe(parse_csv(args.eval_views))
    parsed_units = dedupe(parse_csv(args.units))
    args.units_requested = list(parsed_units)
    args.units = parsed_units
    if not args.train_views:
        ap.error("--train-views is empty")
    if not args.eval_views:
        ap.error("--eval-views is empty")
    if args.weight_temp <= 0:
        ap.error("--weight-temp must be > 0")
    if args.kl_temp <= 0:
        ap.error("--kl-temp must be > 0")
    if args.max_consensus_ed < 0:
        ap.error("--max-consensus-ed must be >= 0")
    if not (0.0 <= args.label_smoothing < 1.0):
        ap.error("--label-smoothing must be in [0, 1)")
    if args.lambda_ce < 0 or args.lambda_kl < 0:
        ap.error("--lambda-ce/--lambda-kl must be >= 0")
    if args.lambda_ce == 0 and args.lambda_kl == 0:
        ap.error("at least one of --lambda-ce/--lambda-kl must be > 0")
    if args.calib_k < 0:
        ap.error("--calib-k must be >= 0")
    if args.calib_k > 0 and args.protocol not in ("split50", "split50_chrono", "group_split50_chrono"):
        ap.error("--calib-k is only valid for split50 / split50_chrono / group_split50_chrono")
    if args.batch_size < 1 or args.grad_accum < 1 or args.eval_batch_size < 1:
        ap.error("batch sizes and --grad-accum must be >= 1")
    if args.epochs < 1:
        ap.error("--epochs must be >= 1")
    if args.smoke:
        args.epochs = 1
    return args


def _smoke_leakage_assertions(
    args,
    tasks: Sequence[UnitTask],
    samples_by_unit: dict[str, Sequence[TrainSample]],
    pseudo_pool: dict[str, PseudoRecord],
    utts: Sequence[Any],
) -> dict[str, Any]:
    guarded = all(
        isinstance(utt.__dict__.get("text"), _ForbiddenGroundTruth)
        for utt in utts
    )
    assert guarded, "ground-truth guard is not active during smoke adaptation"
    split_checks: dict[str, Any] = {}
    for task in tasks:
        adapt_uids = [utt.uid for utt in task.adapt]
        eval_uids = [utt.uid for utt in task.eval]
        if args.protocol in ("split50", "split50_chrono", "group_split50_chrono"):
            disjoint = set(adapt_uids).isdisjoint(eval_uids)
            assert disjoint, f"smoke leakage: {task.name} train/eval overlap"
            if args.protocol == "split50":
                ordered = not adapt_uids or not eval_uids or max(adapt_uids) < min(eval_uids)
                assert ordered, f"smoke leakage: {task.name} train does not precede eval"
            split_checks[task.name] = {
                "train_eval_disjoint": True,
                "all_train_precede_eval_sorted": True,
            }
        else:
            assert set(eval_uids).issubset(adapt_uids), (
                f"smoke transductive eval outside adapt: {task.name}"
            )
        for sample in samples_by_unit[task.name]:
            record = pseudo_pool.get(sample.uid)
            assert record is not None, f"smoke sample missing pseudo record: {sample.uid}"
            assert sample.target == record.raw, f"smoke target is not pseudo raw: {sample.uid}"
            assert not hasattr(sample, "text"), "training sample exposes a text field"
    return {
        "passed": True,
        "ground_truth_text_guard_active": True,
        "training_targets_from_pseudo_pool_only": True,
        "train_samples_have_no_text_field": True,
        "split50_checks": split_checks,
    }


def _smoke_e2e_assertions(
    tta_by_view: dict[str, dict[str, Any]],
    zero_by_view: dict[str, dict[str, Any]],
    unit_results: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    assert all(result["all_losses_finite"] for result in unit_results), "smoke has non-finite losses"
    for view, payload in tta_by_view.items():
        assert payload["n_empty"] == 0, f"smoke TTA has empty predictions for {view}"
        assert payload["special_tag_leaks"] == 0, f"smoke TTA special tags for {view}"
        assert payload["language_prefix_leaks"] == 0, f"smoke TTA language prefix for {view}"
        assert payload["replacement_char_leaks"] == 0, f"smoke TTA replacement chars for {view}"
        zero = zero_by_view[view]
        assert zero["n_empty"] == 0, f"smoke baseline has empty predictions for {view}"
        assert zero["special_tag_leaks"] == 0, f"smoke baseline special tags for {view}"
        assert zero["language_prefix_leaks"] == 0, f"smoke baseline language prefix for {view}"
        assert zero["replacement_char_leaks"] == 0, f"smoke baseline replacement chars for {view}"
    return {
        "passed": True,
        "finite_losses": True,
        "nonempty_predictions": True,
        "special_tag_leaks": 0,
    }


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    safe_tag = safe_filename_token(args.tag)
    if safe_tag != args.tag:
        log(f"tag filename sanitized: {args.tag!r} -> {safe_tag!r}")

    utts = load_utterances()
    pseudo_path = repo_path(args.pseudo_pool)
    pseudo_pool = load_pseudo_pool(pseudo_path)
    tasks, split_audit = build_unit_tasks(args.protocol, utts, args.calib_k)
    tasks = select_units(tasks, args.units)
    if args.smoke:
        tasks = apply_smoke_subset(tasks, bool(args.units))
    assert_eval_views_exist(tasks, args.eval_views)
    log(f"protocol={args.protocol} units={[task.name for task in tasks]}")

    unit_audits = {
        task.name: finalize_unit_audit(task, args.protocol, pseudo_pool)
        for task in tasks
    }
    all_adapt = [uid for task in tasks for uid in unit_audits[task.name]["train_uids"]]
    all_eval = [uid for task in tasks for uid in unit_audits[task.name]["eval_uids"]]
    leakage_audit = {
        "protocol": args.protocol,
        "pseudo_pool_path": rel(pseudo_path),
        "pseudo_pool_target_field": "qwen_mbr_raw",
        "ground_truth_used_in_training": False,
        "ground_truth_text_access": "guarded during adaptation; read only at final scoring",
        "view_selection_uses_ground_truth": False,
        "early_stopping_uses_ground_truth": False,
        "n_adapt_uids": len(all_adapt),
        "n_eval_uids": len(all_eval),
        "all_adapt_uids_unique": len(all_adapt) == len(set(all_adapt)),
        "all_eval_uids_unique": len(all_eval) == len(set(all_eval)),
        "global_train_eval_disjoint": set(all_adapt).isdisjoint(all_eval),
        "split50": split_audit,
        "units": unit_audits,
    }
    if args.protocol != "split50":
        leakage_audit["transductive_adapt_equals_eval_by_design"] = True
    else:
        assert leakage_audit["global_train_eval_disjoint"], "split50 global leakage"
        assert all(
            audit["all_train_precede_eval_sorted"]
            for audit in unit_audits.values()
        ), "split50 sorted-order leakage"

    samples_by_unit: dict[str, list[TrainSample]] = {}
    sample_audits: dict[str, Any] = {}
    for task in tasks:
        samples, sample_audit = make_train_samples(task, pseudo_pool, args)
        samples_by_unit[task.name] = samples
        sample_audits[task.name] = sample_audit
        if not samples:
            raise RuntimeError(
                f"unit {task.name} has no trainable pseudo-labeled utterances "
                f"(audit={sample_audit})"
            )
    leakage_audit["training_sample_audits"] = sample_audits

    proxies_by_unit: dict[str, list[EvalUtterance]] = {
        task.name: [make_eval_proxy(utt) for utt in task.eval]
        for task in tasks
    }
    proxy_by_uid = {
        proxy.uid: proxy
        for proxies in proxies_by_unit.values()
        for proxy in proxies
    }
    needed_eval_uids = sorted(proxy_by_uid)

    saved_truth = guard_ground_truth(utts)
    model_path = ""
    model = None
    processor = None
    baseline_hyps: dict[str, dict[str, str]] = {}
    baseline_meta: dict[str, Any] = {}
    probe = None
    initial_probe_logits = None
    initial_freeze: dict[str, Any] = {}
    initial_reset_extra = None
    unit_training_results: list[dict[str, Any]] = []
    unit_rows_by_view: dict[str, list[dict[str, Any]]] = {
        view: [] for view in args.eval_views
    }
    smoke_leakage: dict[str, Any] | None = None
    eval_utts_ordered = [utt for task in tasks for utt in task.eval]
    assert len({utt.uid for utt in eval_utts_ordered}) == len(eval_utts_ordered), (
        "evaluated units overlap"
    )
    full_2584 = (
        len(eval_utts_ordered) == len(utts) == 2584
        and {utt.uid for utt in eval_utts_ordered} == {utt.uid for utt in utts}
    )

    try:
        model_path = resolve_model_path(args.model_path)
        processor = load_processor(model_path, "right")
        base_model = load_base_model(model_path, args.device)
        log(f"loaded base model once: {model_path}")

        if args.init_adapter:
            from peft import PeftModel

            init_adapter = Path(args.init_adapter).expanduser().resolve()
            if not init_adapter.exists():
                raise FileNotFoundError(init_adapter)
            model = PeftModel.from_pretrained(base_model, str(init_adapter), is_trainable=True)
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            log(f"warm-started adapter from {init_adapter}")
        else:
            model = inject_adapter(base_model, args)
        initial_freeze = assert_trainable_isolation(model, args)
        log(
            f"audio_only isolation: total={initial_freeze['total_trainable']} "
            f"audio={initial_freeze['audio_tower']} projector={initial_freeze['multi_modal_projector']} "
            f"llm={initial_freeze['language_model']} lm_head={initial_freeze['lm_head']}"
        )
        initial_state = capture_trainable_state(model)

        # Zero-shot predictions are prepared before any unit is trained.  Existing
        # base-model hyp files are preferred; missing rows are generated with the
        # adapter disabled and cached once per view.
        for view in args.eval_views:
            hyps, meta = ensure_baseline_cache(
                view,
                needed_eval_uids,
                proxy_by_uid,
                model,
                processor,
                args,
            )
            baseline_hyps[view] = hyps
            baseline_meta[view] = meta

        probe_sample = min(
            (sample for samples in samples_by_unit.values() for sample in samples),
            key=lambda sample: len(sample.target),
        )
        probe = make_probe(probe_sample, processor, args)
        initial_probe_logits = probe_logits(model, probe)
        log(
            f"adapter-reset probe ready: uid={probe['uid']} view={probe['view']} "
            f"adapter_logits={tuple(initial_probe_logits[0].shape)}"
        )

        for unit_index, task in enumerate(tasks):
            samples = samples_by_unit[task.name]
            for view in args.eval_views:
                missing = [utt.uid for utt in task.eval if utt.uid not in baseline_hyps[view]]
                assert not missing, f"unit {task.name}: baseline not ready for {view}: {missing[:3]}"
            log(f"unit {unit_index + 1}/{len(tasks)} {task.name}: baseline and probe ready")

            unit_result = train_one_unit(
                model,
                processor,
                task,
                samples,
                initial_state,
                probe,
                initial_probe_logits,
                unit_index,
                require_reset_check=True,
                args=args,
            )
            unit_training_results.append(unit_result)

            model.eval()
            for view in args.eval_views:
                rows = transcribe(
                    model,
                    processor,
                    proxies_by_unit[task.name],
                    view,
                    args,
                )
                if len(rows) != len(task.eval):
                    raise RuntimeError(
                        f"unit {task.name}/{view}: transcribe returned {len(rows)} rows "
                        f"for {len(task.eval)} eval utts"
                    )
                for row, utt in zip(rows, task.eval):
                    if row["id"] != utt.uid:
                        raise RuntimeError(f"transcribe order mismatch: {row['id']} != {utt.uid}")
                    row["unit"] = task.name
                    row["protocol"] = args.protocol
                unit_rows_by_view[view].extend(rows)
            log(
                f"  unit {task.name}: adapted and evaluated on "
                f"{len(task.eval)} utts x {len(args.eval_views)} view(s)"
            )

        if args.smoke:
            smoke_leakage = _smoke_leakage_assertions(
                args, tasks, samples_by_unit, pseudo_pool, utts
            )
            if initial_probe_logits is not None:
                reset_trainable_state(model, initial_state)
                cur_adapter, cur_base = probe_logits(model, probe)
                adapter_diff = max_abs_diff(cur_adapter, initial_probe_logits[0])
                base_diff = max_abs_diff(cur_base, initial_probe_logits[1])
                initial_reset_extra = {
                    "checked": True,
                    "adapter_logits_max_abs_diff": adapter_diff,
                    "base_logits_max_abs_diff": base_diff,
                    "threshold": 1e-3,
                    "passed": adapter_diff < 1e-3 and base_diff < 1e-3,
                }
                assert initial_reset_extra["passed"], (
                    f"smoke adapter reset equivalence failed: {initial_reset_extra}"
                )
    finally:
        restore_ground_truth(utts, saved_truth)
        log("restored ground truth after adaptation; final scoring only")

    # ------------------------------------------------------------------ #
    # Final scoring, hypothesis export, and metrics
    # ------------------------------------------------------------------ #
    for view, rows in unit_rows_by_view.items():
        expected = [utt.uid for utt in eval_utts_ordered]
        row_by_id = {row["id"]: row for row in rows}
        if len(row_by_id) != len(rows):
            raise RuntimeError(f"duplicate TTA predictions for {view}")
        missing = [uid for uid in expected if uid not in row_by_id]
        if missing:
            raise RuntimeError(f"missing TTA predictions for {view}: {missing[:4]}")
        unit_rows_by_view[view] = [row_by_id[uid] for uid in expected]

    hyp_paths: dict[str, Path] = {}
    tta_by_view: dict[str, dict[str, Any]] = {}
    zero_by_view: dict[str, dict[str, Any]] = {}
    per_eval_view: dict[str, Any] = {}
    for view in args.eval_views:
        rows = unit_rows_by_view[view]
        for row, utt in zip(rows, eval_utts_ordered):
            row["ref"] = utt.text
            row["hyp_norm"] = normalize_text(row["hyp"])
            row["group"] = utt.group
            row["speaker"] = utt.speaker_id
            row["dur"] = utt.duration
            row["variant"] = view
        hyp_path = OUT / f"hyp_{safe_tag}_{args.protocol}_{safe_filename_token(view)}.jsonl"
        save_jsonl(rows, hyp_path)
        hyp_paths[view] = hyp_path

        tta_hyps = [row["hyp"] for row in rows]
        zero_hyps = [baseline_hyps[view][utt.uid] for utt in eval_utts_ordered]
        tta_stats = score_utterances(eval_utts_ordered, tta_hyps, args, full_2584)
        zero_stats = score_utterances(eval_utts_ordered, zero_hyps, args, full_2584)
        tta_by_view[view] = tta_stats
        zero_by_view[view] = zero_stats
        comparison = side_by_side(tta_stats, zero_stats)
        per_eval_view[view] = {
            "eval_view": view,
            "n_utt": tta_stats["n_utt"],
            "overall": tta_stats["overall"],
            "micro": tta_stats["micro"],
            "cer": tta_stats["cer"],
            "macro_4group": tta_stats["macro_4group"],
            "paired_2269_micro": tta_stats["paired_2269_micro"],
            "paired_2269_macro_4group": tta_stats["paired_2269_macro_4group"],
            "paired_2269_available": tta_stats["paired_2269_available"],
            "by_group": tta_stats["by_group"],
            "by_speaker": tta_stats["by_speaker"],
            "zero_shot": zero_stats,
            "tta": tta_stats,
            "side_by_side": comparison,
            "speaker_improved_count": comparison["speaker_improved_count"],
            "speaker_degraded_count": comparison["speaker_degraded_count"],
            "speaker_unchanged_count": comparison["speaker_unchanged_count"],
            "group_improved_count": comparison["group_improved_count"],
            "group_degraded_count": comparison["group_degraded_count"],
            "hyp_path": rel(hyp_path),
            "baseline_sources": baseline_meta[view],
        }
        log(
            f"[{view}] zero-shot CER={zero_stats['cer']:.4f} -> "
            f"TTA CER={tta_stats['cer']:.4f} "
            f"(delta={comparison['overall']['delta_cer_points']:+.3f} points, "
            f"speakers improved/degraded={comparison['speaker_improved_count']}/"
            f"{comparison['speaker_degraded_count']})"
        )

    smoke_assertions = None
    if args.smoke:
        assert smoke_leakage is not None and smoke_leakage["passed"]
        e2e = _smoke_e2e_assertions(tta_by_view, zero_by_view, unit_training_results)
        base_checks = [
            result["frozen_base_after_step"]
            for result in unit_training_results
            if result["frozen_base_after_step"] is not None
        ]
        assert base_checks, "smoke has no frozen-base after-step check"
        assert all(check["passed"] for check in base_checks), "smoke frozen-base check failed"
        reset_checks = [
            result["adapter_reset_equivalence"]
            for result in unit_training_results
            if result["adapter_reset_equivalence"] is not None
        ]
        if initial_reset_extra is not None:
            reset_checks.append(initial_reset_extra)
        smoke_assertions = {
            "zero_label_leakage": smoke_leakage,
            "audio_only_isolation": {
                "passed": True,
                "language_model": initial_freeze["language_model"],
                "lm_head": initial_freeze["lm_head"],
                "audio_tower": initial_freeze["audio_tower"],
                "multi_modal_projector": initial_freeze["multi_modal_projector"],
                "trainable_counts": initial_freeze,
            },
            "frozen_base_equivalence_after_step": base_checks,
            "adapter_reset_equivalence": reset_checks,
            "e2e": e2e,
        }
        assert smoke_assertions["audio_only_isolation"]["language_model"] == 0
        assert smoke_assertions["audio_only_isolation"]["lm_head"] == 0
        assert smoke_assertions["audio_only_isolation"]["audio_tower"] > 0
        assert smoke_assertions["audio_only_isolation"]["multi_modal_projector"] > 0

    metrics = {
        "experiment": "Phase1B-2/unsupervised-test-time-adaptation",
        "schema_version": 1,
        "model": REPO_ID,
        "model_path": model_path,
        "protocol": args.protocol,
        "tag": args.tag,
        "config": {
            **vars(args),
            "warmup_ratio": WARMUP_RATIO,
            "max_grad_norm": MAX_GRAD_NORM,
            "precision": "bf16",
            "selected_units": [task.name for task in tasks],
        },
        "leakage_audit": leakage_audit,
        "trainable_parameters": initial_freeze,
        "units": unit_training_results,
        "baseline": baseline_meta,
        "per_eval_view": per_eval_view,
        "eval_utts_ordered_n": len(eval_utts_ordered),
        "full_2584_eval": full_2584,
        "generated_at": now_iso(),
    }
    if smoke_assertions is not None:
        metrics["smoke_assertions"] = smoke_assertions
        metrics["smoke"] = True
    metrics_path = OUT / f"metrics_{safe_tag}_{args.protocol}.json"
    save_json(metrics, metrics_path)
    log(f"metrics -> {rel(metrics_path)}")
    for view, path in hyp_paths.items():
        log(f"hyp[{view}] -> {rel(path)}")


if __name__ == "__main__":
    main()
