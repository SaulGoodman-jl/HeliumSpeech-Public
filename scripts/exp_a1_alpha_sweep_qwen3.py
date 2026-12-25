#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3-ASR front-end alpha sweep for Phase 1A-prep."""
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    GROUPS,
    REPO,
    abs_path,
    load_json,
    load_utterances,
    log,
    normalize_text,
    save_json,
    save_jsonl,
)
from exp_a1_zeroshot_newbase import (  # noqa: E402
    clean_hyp,
    infer_batch,
    load_qwen,
    resolve_model_path,
    score_rows,
)

OUT = REPO / "results" / "exp" / "a1"
SWEEP = OUT / "sweep"
MODEL = "qwen3_asr_1.7b"
REPO_ID = "Qwen/Qwen3-ASR-1.7B-hf"
E1B_ALPHAS = [1.80, 1.90, 2.00, 2.10, 2.20, 2.30, 2.40]
E1B_VARIANTS = [f"e1b_a{a:.2f}" for a in E1B_ALPHAS]
VARIANTS = ["raw", *E1B_VARIANTS, "e1gl_a2.00", "e1gl_rm_a2.00"]
REUSED = {"e1gl_a2.00": OUT / "hyp_qwen3_asr_1.7b_auto_e1gl.jsonl"}


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def variant_audio(variant: str, uid: str) -> str:
    if variant == "raw":
        return f"helium/wav/{uid}.wav"
    return f"runs/enhanced/{variant}/wav/{uid}.wav"


def read_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def infer_fallback(model, processor, batch, batch_size: int, max_new_tokens: int):
    try:
        paths = [abs_path(variant_audio(CURRENT_VARIANT, u.uid)) for u in batch]
        parsed, elapsed = infer_batch(
            model, processor, paths, None, None, max_new_tokens
        )
    except Exception as exc:  # noqa: BLE001
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if len(batch) == 1:
            log(f"  !! {batch[0].uid}: {type(exc).__name__}: {exc}")
            return [{
                "language": None,
                "transcription": "",
                "elapsed": 0.0,
                "uid": batch[0].uid,
            }]
        mid = len(batch) // 2
        log(f"  !! batch of {len(batch)} failed ({type(exc).__name__}); splitting")
        return infer_fallback(model, processor, batch[:mid], batch_size, max_new_tokens) + \
            infer_fallback(model, processor, batch[mid:], batch_size, max_new_tokens)
    return [
        {
            "language": p.get("language"),
            "transcription": clean_hyp(p.get("transcription", "")),
            "elapsed": elapsed,
            "uid": u.uid,
        }
        for u, p in zip(batch, parsed)
    ]


CURRENT_VARIANT = ""


def run_variant(
    model,
    processor,
    variant: str,
    utts,
    batch_size: int,
    limit: int | None,
    max_new_tokens: int,
    force: bool,
) -> Path:
    global CURRENT_VARIANT
    selected = utts[:limit] if limit else list(utts)
    out_path = SWEEP / f"hyp_{variant}.jsonl"
    if variant in REUSED:
        src = REUSED[variant]
        rows = read_rows(src)
        by_id = {r["id"]: r for r in rows}
        missing = [u.uid for u in selected if u.uid not in by_id]
        if missing:
            raise SystemExit(f"{src} is missing {len(missing)} utterances, first: {missing[:3]}")
        canonical = [by_id[u.uid] for u in selected]
        save_jsonl(canonical, out_path)
        log(f"[{variant}] reused {src.relative_to(REPO)} -> {out_path.relative_to(REPO)}")
        return out_path

    missing_audio = [u.uid for u in selected if not Path(abs_path(variant_audio(variant, u.uid))).exists()]
    if missing_audio:
        raise SystemExit(f"{variant}: missing audio for {len(missing_audio)}, first: {missing_audio[:3]}")
    if force and out_path.exists():
        out_path.unlink()
    done_rows = read_rows(out_path)
    done = {r["id"] for r in done_rows if r.get("id")}
    todo = [u for u in selected if u.uid not in done]
    log(f"[{variant}] {len(done)} done, {len(todo)} to go -> {out_path.relative_to(REPO)}")
    if not todo:
        by_id = {r["id"]: r for r in done_rows}
        save_jsonl([by_id[u.uid] for u in selected], out_path)
        return out_path

    CURRENT_VARIANT = variant
    order = sorted(range(len(todo)), key=lambda i: todo[i].duration)
    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as fo:
        for start in range(0, len(order), batch_size):
            batch = [todo[i] for i in order[start:start + batch_size]]
            results = infer_fallback(model, processor, batch, batch_size, max_new_tokens)
            for u, result in zip(batch, results):
                hyp = result["transcription"]
                row = {
                    "id": u.uid,
                    "ref": u.text,
                    "hyp": hyp,
                    "hyp_norm": normalize_text(hyp),
                    "group": u.group,
                    "speaker": u.speaker_id,
                    "language": result.get("language"),
                    "dur": u.duration,
                    "latency": result["elapsed"] / len(batch),
                    "variant": variant,
                }
                fo.write(json.dumps(row, ensure_ascii=False) + "\n")
            fo.flush()
            n_done = min(start + batch_size, len(order))
            if n_done % max(batch_size * 10, 1) == 0 or n_done == len(order):
                rate = n_done / max(time.time() - t0, 1e-6)
                log(f"  {n_done}/{len(todo)} ({rate:.1f} utt/s)")
    rows = read_rows(out_path)
    by_id = {r["id"]: r for r in rows}
    missing = [u.uid for u in selected if u.uid not in by_id]
    if missing:
        raise SystemExit(f"{variant}: missing {len(missing)} hypotheses, first: {missing[:3]}")
    save_jsonl([by_id[u.uid] for u in selected], out_path)
    return out_path


def variant_summary(rows: list[dict[str, Any]], utts, variant: str, source: str) -> dict[str, Any]:
    stats = score_rows(rows, utts, variant)
    groups = {}
    for g in GROUPS:
        gs = stats["by_group"].get(g)
        if gs is not None:
            groups[g] = {
                "cer": gs["cer"],
                "sub": gs["sub"],
                "del": gs["del"],
                "ins": gs["ins"],
                "ref_len": gs["ref_len"],
                "n_utt": gs["n_utt"],
            }
    overall = stats["overall"]
    return {
        "variant": variant,
        "audio": "helium/wav" if variant == "raw" else f"runs/enhanced/{variant}/wav",
        "source": source,
        "n_utt": stats["n_utt"],
        "micro_cer": overall["cer"],
        "macro_4group": stats["macro_4group"],
        "groups": groups,
        "overall": {
            "cer": overall["cer"],
            "sub": overall["sub"],
            "del": overall["del"],
            "ins": overall["ins"],
            "ref_len": overall["ref_len"],
            "n_utt": overall["n_utt"],
            "sub_rate": overall["sub_rate"],
            "del_rate": overall["del_rate"],
            "ins_rate": overall["ins_rate"],
            "n_empty": overall["n_empty"],
            "empty_rate": overall["empty_rate"],
        },
        "rtf": stats["rtf"],
        "audio_hours": stats["audio_hours"],
        "hyp_path": str((SWEEP / f"hyp_{variant}.jsonl").relative_to(REPO)),
    }


def _generate_job(job):
    uid, src, dst, alpha = job
    if Path(dst).exists() and Path(dst).stat().st_size > 44:
        return uid, None
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from p3_common import load_wav, save_enh
    from p3_e1 import warp_stft_griffinlim

    try:
        x = load_wav(src)
        y = warp_stft_griffinlim(x, alpha)
        save_enh(f"e1gl_a{alpha:.2f}", uid, y)
        return uid, None
    except Exception as exc:  # noqa: BLE001
        return uid, f"{type(exc).__name__}: {exc}"


def generate_e1gl_best(utts, alpha: float, workers: int) -> Path:
    variant = f"e1gl_a{alpha:.2f}"
    out_dir = REPO / "runs" / "enhanced" / variant / "wav"
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (u.uid, abs_path(u.helium_wav), str(out_dir / f"{u.uid}.wav"), alpha)
        for u in utts
    ]
    todo = [job for job in jobs if not Path(job[2]).exists() or Path(job[2]).stat().st_size <= 44]
    log(f"[{variant}] Griffin-Lim generation: {len(jobs) - len(todo)} done, {len(todo)} to go")
    if todo:
        t0 = time.time()
        errors = []
        with mp.Pool(max(1, workers)) as pool:
            for i, (uid, err) in enumerate(pool.imap_unordered(_generate_job, todo, chunksize=2), 1):
                if err:
                    errors.append((uid, err))
                if i % 100 == 0 or i == len(todo):
                    log(f"  {i}/{len(todo)} ({time.time() - t0:.0f}s)")
        if errors:
            raise RuntimeError(f"generation failed for {len(errors)}: {errors[:3]}")
    n = len(list(out_dir.glob('*.wav')))
    log(f"[{variant}] generated/validated {n} wav files -> {out_dir.relative_to(REPO)}")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-generate-best", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    SWEEP.mkdir(parents=True, exist_ok=True)
    utts = load_utterances()
    selected = utts[:args.limit] if args.limit else utts
    if len(selected) != 2584 and args.limit is None:
        raise SystemExit(f"expected 2584 utterances, got {len(selected)}")

    model = processor = None
    model_path = resolve_model_path(MODEL, args.model_path)
    if not args.score_only:
        log(f"model path: {model_path}")
        model, processor = load_qwen(model_path)
        log("model loaded")

    rows_by_variant: dict[str, list[dict[str, Any]]] = {}
    sources: dict[str, str] = {}
    try:
        for variant in VARIANTS:
            path = run_variant(
                model, processor, variant, selected, args.batch_size,
                args.limit, args.max_new_tokens, args.force,
            )
            rows_by_variant[variant] = read_rows(path)
            sources[variant] = "reused_existing" if variant in REUSED else "new_inference"
    finally:
        if model is not None:
            del model
            gc.collect()
            torch.cuda.empty_cache()

    summaries = {
        v: variant_summary(rows_by_variant[v], selected, v, sources[v])
        for v in VARIANTS
    }
    e1b_macros = {v: summaries[v]["macro_4group"] for v in E1B_VARIANTS}
    best_alpha_variant = min(E1B_VARIANTS, key=lambda v: e1b_macros[v])
    best_alpha = float(best_alpha_variant.split("_a")[-1])
    base_macro = e1b_macros["e1b_a2.00"]
    best_macro = e1b_macros[best_alpha_variant]
    improvement = base_macro - best_macro
    log(
        f"e1b best={best_alpha_variant} macro={best_macro:.6f} "
        f"vs a2.00={base_macro:.6f} delta={improvement:.6f}"
    )

    generated_variant = None
    if best_alpha != 2.00 and improvement >= 0.005 and not args.skip_generate_best:
        generated_variant = f"e1gl_a{best_alpha:.2f}"
        generate_e1gl_best(selected, best_alpha, args.workers)
        if not args.score_only:
            model, processor = load_qwen(model_path)
            try:
                path = run_variant(
                    model, processor, generated_variant, selected, args.batch_size,
                    args.limit, args.max_new_tokens, args.force,
                )
            finally:
                del model
                gc.collect()
                torch.cuda.empty_cache()
            rows_by_variant[generated_variant] = read_rows(path)
            sources[generated_variant] = "new_inference"
            summaries[generated_variant] = variant_summary(
                rows_by_variant[generated_variant], selected, generated_variant, "new_inference"
            )
        else:
            existing = SWEEP / f"hyp_{generated_variant}.jsonl"
            if existing.exists():
                rows_by_variant[generated_variant] = read_rows(existing)
                sources[generated_variant] = "new_inference"
                summaries[generated_variant] = variant_summary(
                    rows_by_variant[generated_variant], selected, generated_variant, "new_inference"
                )

    best_variant = min(summaries, key=lambda v: summaries[v]["macro_4group"])
    result = {
        "experiment": "Phase1A-prep/Part1",
        "schema_version": 1,
        "model": REPO_ID,
        "model_path": model_path,
        "decode": {
            "language": None,
            "language_mode": "auto",
            "dtype": "bfloat16",
            "greedy": True,
            "beam_size": 1,
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
        },
        "n_utt": len(selected),
        "groups": GROUPS,
        "variants": summaries,
        "e1b_alpha_scan": {
            "alphas": E1B_ALPHAS,
            "variants": E1B_VARIANTS,
            "macro_4group": e1b_macros,
            "micro_cer": {v: summaries[v]["micro_cer"] for v in E1B_VARIANTS},
            "best_alpha": best_alpha,
            "best_variant": best_alpha_variant,
            "best_macro_4group": best_macro,
            "a2_00_macro_4group": base_macro,
            "macro_improvement_vs_a2_00": improvement,
            "generate_e1gl": bool(best_alpha != 2.00 and improvement >= 0.005),
            "generated_e1gl_variant": generated_variant,
        },
        "best_variant": best_variant,
        "best_variant_macro_4group": summaries[best_variant]["macro_4group"],
        "best_variant_micro_cer": summaries[best_variant]["micro_cer"],
        "generated_at": now_iso(),
    }
    save_json(result, OUT / "alpha_sweep_qwen3.json")
    log(f"wrote {OUT / 'alpha_sweep_qwen3.json'}")
    for v in [*VARIANTS, *([generated_variant] if generated_variant else [])]:
        s = summaries[v]
        g = " ".join(
            f"{name}={s['groups'][name]['cer']:.4f}" for name in GROUPS if name in s["groups"]
        )
        log(f"  {v:16s} micro={s['micro_cer']:.4f} macro={s['macro_4group']:.4f} {g} rtf={s['rtf']:.4f}")


if __name__ == "__main__":
    main()
