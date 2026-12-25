#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""A-Step1: zero-shot evaluation of new ASR backbones on HeliumSpeech.

The primary model is Qwen3-ASR-1.7B loaded through the native transformers
implementation.  Evaluation is deliberately reference-free at inference time:
the model only receives audio and, optionally, a generic non-leaky prompt.

Usage:
    python scripts/exp_a1_zeroshot_newbase.py --model qwen3_asr_1.7b \
        --env normal --limit 16 --batch-size 8 --tag qwen3_asr_1.7b_smoke \
        --smoke-assert

Outputs:
    results/exp/a1/hyp_<tag>_<env>.jsonl
    results/exp/a1/metrics_<tag>_<env>.json
    results/exp/a1/zeroshot_summary.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DIR_RESULTS,
    GROUPS,
    REPO,
    abs_path,
    breakdown,
    cer_stats,
    load_json,
    load_utterances,
    log,
    normalize_text,
    save_json,
    save_jsonl,
)

OUT = DIR_RESULTS / "exp" / "a1"

MODEL_REPOS = {
    "qwen3_asr_1.7b": "Qwen/Qwen3-ASR-1.7B-hf",
    "fireredasr2_aed": "xukaituo/FireRedASR2-AED",
}

ENV_WAV = {
    "normal": lambda u: u.normal_wav,
    "e1gl": lambda u: f"runs/enhanced/e1gl_a2.00/wav/{u.uid}.wav",
}

TAG_RE = re.compile(r"<\|[^>\n]*\|>|<asr_text>")
LANGUAGE_PREFIX_RE = re.compile(r"^\s*(?:language\s+)?(?:chinese|english)\s*$", re.I)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_jsonl_resilient(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                log(f"  !! ignoring malformed line {line_no} in {path.name}")
    return rows


def select_utterances(utts, env: str, limit: int | None, groups: set[str] | None):
    if env == "normal":
        sel = [u for u in utts if u.paired]
    else:
        sel = list(utts)
    if groups:
        sel = [u for u in sel if u.group in groups]
    if limit:
        sel = sel[:limit]
    return sel


def resolve_model_path(model: str, model_path: str | None) -> str:
    if model_path:
        p = Path(model_path).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(p)
        return str(p)
    from modelscope import snapshot_download

    return str(snapshot_download(MODEL_REPOS[model]))


def load_qwen(model_path: str):
    from transformers import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor

    processor = Qwen3ASRProcessor.from_pretrained(model_path, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model = Qwen3ASRForConditionalGeneration.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        local_files_only=True,
    )
    model.eval()
    return model, processor


def load_firered(model_path: str, firered_root: str, beam_size: int):
    root = Path(firered_root).expanduser().resolve()
    candidates = [root, root / "fireredasr2s"]
    for candidate in candidates:
        if (candidate / "fireredasr2" / "asr.py").exists():
            sys.path.insert(0, str(candidate))
            break
    else:
        raise FileNotFoundError(f"FireRedASR2 source tree not found under {root}")

    from fireredasr2 import FireRedAsr2, FireRedAsr2Config

    config = FireRedAsr2Config(
        use_gpu=True,
        use_half=True,
        beam_size=beam_size,
        decode_max_len=256,
        return_timestamp=False,
    )
    model = FireRedAsr2.from_pretrained("aed", model_path, config)
    return model, None


def clean_hyp(text: str) -> str:
    text = TAG_RE.sub("", text or "")
    text = text.replace("assistant\n", "")
    return text.strip()


def build_inputs(processor, paths: list[str], language: str, prompt: str | None):
    processor_kwargs = {"padding": True}
    if prompt:
        system_text = " ".join(x for x in [language, prompt] if x).strip()
        conversations = []
        for path in paths:
            messages = []
            if system_text:
                messages.append({"role": "system", "content": [{"type": "text", "text": system_text}]})
            messages.append({"role": "user", "content": [{"type": "audio", "path": path}]})
            conversations.append(messages)
        return processor.apply_chat_template(
            conversations,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            processor_kwargs=processor_kwargs,
        )
    return processor.apply_transcription_request(
        audio=paths,
        language=language or None,
        processor_kwargs=processor_kwargs,
    )


def infer_batch(model, processor, paths: list[str], language: str, prompt: str | None, max_new_tokens: int):
    t0 = time.perf_counter()
    inputs = build_inputs(processor, paths, language, prompt)
    inputs = {
        k: (v.to("cuda", dtype=torch.bfloat16) if torch.is_floating_point(v) else v.to("cuda"))
        if torch.is_tensor(v)
        else v
        for k, v in inputs.items()
    }
    with torch.inference_mode():
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
        )
    generated = generated[:, inputs["input_ids"].shape[1] :]
    decoded = processor.batch_decode(generated, skip_special_tokens=True)
    parsed = processor.parse_output(decoded)
    if isinstance(parsed, dict):
        parsed = [parsed]
    elapsed = time.perf_counter() - t0
    return parsed, elapsed


def infer_firered_batch(model, uttids: list[str], paths: list[str]):
    t0 = time.perf_counter()
    results = model.transcribe(list(uttids), list(paths))
    elapsed = time.perf_counter() - t0
    parsed = [
        {"language": None, "transcription": clean_hyp(r.get("text", ""))}
        for r in results
    ]
    return parsed, elapsed


def infer_with_fallback(
    model,
    processor,
    batch,
    env: str,
    language: str,
    prompt: str | None,
    max_new_tokens: int,
    model_kind: str,
):
    batch = list(batch)
    if not batch:
        return []
    try:
        paths = [abs_path(ENV_WAV[env](u)) for u in batch]
        if model_kind == "fireredasr2_aed":
            parsed, elapsed = infer_firered_batch(model, [u.uid for u in batch], paths)
        else:
            parsed, elapsed = infer_batch(
                model,
                processor,
                paths,
                language,
                prompt,
                max_new_tokens,
            )
    except Exception as exc:  # noqa: BLE001 - one bad batch must not kill the run
        if torch.cuda.is_available() and isinstance(exc, torch.cuda.OutOfMemoryError):
            torch.cuda.empty_cache()
        if len(batch) == 1:
            log(f"  !! {batch[0].uid}: {type(exc).__name__}: {exc}")
            return [{"language": None, "transcription": "", "elapsed": 0.0, "uid": batch[0].uid}]
        mid = len(batch) // 2
        log(f"  !! batch of {len(batch)} failed ({type(exc).__name__}); splitting")
        return infer_with_fallback(
            model, processor, batch[:mid], env, language, prompt, max_new_tokens, model_kind
        ) + infer_with_fallback(
            model, processor, batch[mid:], env, language, prompt, max_new_tokens, model_kind
        )
    return [
        {"language": p.get("language"), "transcription": clean_hyp(p.get("transcription", "")), "elapsed": elapsed, "uid": u.uid}
        for u, p in zip(batch, parsed)
    ]


def score_rows(rows: list[dict[str, Any]], utts, env: str):
    by_id = {r["id"]: r for r in rows}
    selected = [u for u in utts if u.uid in by_id]
    refs = [u.text for u in selected]
    hyps = [by_id[u.uid]["hyp"] for u in selected]
    overall = cer_stats(refs, hyps)
    total_dur = sum(u.duration for u in selected)
    total_lat = sum(float(by_id[u.uid].get("latency", 0.0)) for u in selected)
    overall["rtf"] = total_lat / total_dur if total_dur else None
    overall["n_empty"] = sum(1 for h in hyps if not normalize_text(h))
    overall["empty_rate"] = overall["n_empty"] / len(hyps) if hyps else None

    by_group = breakdown(selected, refs, hyps, "group")
    by_speaker = breakdown(selected, refs, hyps, "speaker_id")
    by_content = breakdown(selected, refs, hyps, "content")
    by_batch = breakdown(selected, refs, hyps, "batch")
    group_cers = [by_group[g]["cer"] for g in GROUPS if g in by_group]
    macro_4group = sum(group_cers) / len(GROUPS) if len(group_cers) == len(GROUPS) else None

    paired = [u for u in selected if u.paired]
    paired_rows = [by_id[u.uid] for u in paired]
    paired_overall = cer_stats([u.text for u in paired], [r["hyp"] for r in paired_rows])
    paired_groups = breakdown(paired, [u.text for u in paired], [r["hyp"] for r in paired_rows], "group")
    paired_group_cers = [paired_groups[g]["cer"] for g in GROUPS if g in paired_groups]
    paired_macro = sum(paired_group_cers) / len(GROUPS) if len(paired_group_cers) == len(GROUPS) else None

    return {
        "env": env,
        "n_utt": len(selected),
        "audio_hours": round(total_dur / 3600.0, 4),
        "rtf": overall["rtf"],
        "overall": overall,
        "macro_4group": macro_4group,
        "by_group": by_group,
        "by_speaker": by_speaker,
        "by_content": by_content,
        "by_batch": by_batch,
        "paired_2269_micro": paired_overall,
        "paired_2269_macro_4group": paired_macro,
    }


def smoke_assert(rows: list[dict[str, Any]], env: str, limit: int):
    assert len(rows) == limit, f"smoke rows: expected {limit}, got {len(rows)}"
    empties = sum(1 for r in rows if not normalize_text(r.get("hyp", "")))
    assert empties / limit <= 0.25, f"smoke empty rate {empties}/{limit} > 25%"
    for r in rows:
        assert not re.search(r"<\|[^>]*\|>|<asr_text>", r.get("hyp", "")), f"special tag in {r['id']}: {r['hyp']!r}"
        assert not LANGUAGE_PREFIX_RE.match(r.get("hyp", "")), f"language prefix in {r['id']}: {r['hyp']!r}"
        assert "\ufffd" not in r.get("hyp", ""), f"replacement char in {r['id']}"
    cjk_rows = sum(1 for r in rows if re.search(r"[\u4e00-\u9fff]", r.get("hyp", "")))
    assert cjk_rows / limit >= 0.75, f"smoke Chinese rows {cjk_rows}/{limit} < 75%"
    st = cer_stats([r["ref"] for r in rows], [r["hyp"] for r in rows])
    if env == "normal":
        assert st["cer"] < 0.25, f"normal smoke CER {st['cer']:.4f} >= 0.25"
    log(f"  smoke assertions passed: n={len(rows)} empty={empties} cjk={cjk_rows} CER={st['cer']:.4f}")
    for r in rows[:3]:
        print(f"  REF: {r['ref']}", flush=True)
        print(f"  HYP: {r['hyp']}", flush=True)


def update_summary(metrics: dict[str, Any], hyp_path: Path):
    path = OUT / "zeroshot_summary.json"
    summary = load_json(path) if path.exists() else {
        "experiment": "A-Step1",
        "schema_version": 1,
        "results": {},
    }
    key = f"{metrics['model']}__{metrics['tag']}__{metrics['env']}"
    summary.setdefault("results", {})[key] = {
        "model": metrics["model"],
        "tag": metrics["tag"],
        "env": metrics["env"],
        "language": metrics["language"],
        "prompt": metrics["prompt"],
        "groups": metrics["groups"],
        "model_path": metrics["model_path"],
        "hyp_file": str(hyp_path.relative_to(REPO)),
        "n_utt": metrics["n_utt"],
        "overall": metrics["overall"],
        "macro_4group": metrics["macro_4group"],
        "by_group": metrics["by_group"],
        "by_speaker": metrics["by_speaker"],
        "paired_2269_micro": metrics["paired_2269_micro"],
        "paired_2269_macro_4group": metrics["paired_2269_macro_4group"],
        "rtf": metrics["rtf"],
    }
    summary["updated_at"] = now_iso()
    save_json(summary, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODEL_REPOS))
    ap.add_argument("--env", required=True, choices=sorted(ENV_WAV))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--prompt", default=None, help="optional generic, non-leaky prompt")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--language", default="Chinese", help="Chinese, English, or auto")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--groups", default=None, help="optional comma-separated group filter")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--beam-size", type=int, default=3)
    ap.add_argument(
        "--firered-root",
        default=os.environ.get("FIREREDASR2_ROOT", "/tmp/FireRedASR2S.4y9Yic"),
        help="FireRedASR2S source tree (or its fireredasr2s directory)",
    )
    ap.add_argument("--smoke-assert", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    groups = set(x.strip() for x in args.groups.split(",") if x.strip()) if args.groups else None
    if groups:
        unknown = groups - set(GROUPS)
        if unknown:
            ap.error(f"unknown groups: {sorted(unknown)}")
    language = "" if args.language.lower() == "auto" else args.language

    utts = load_utterances()
    selected = select_utterances(utts, args.env, args.limit, groups)
    if not selected:
        raise SystemExit("no utterances selected")
    missing = [u.uid for u in selected if not Path(abs_path(ENV_WAV[args.env](u))).exists()]
    if missing:
        raise SystemExit(f"missing audio for {len(missing)} utterances, first: {missing[:3]}")

    hyp_path = OUT / f"hyp_{args.tag}_{args.env}.jsonl"
    met_path = OUT / f"metrics_{args.tag}_{args.env}.json"
    log(f"=== A1 {args.model} / {args.env} / {len(selected)} utts -> {hyp_path.name} ===")

    existing = read_jsonl_resilient(hyp_path)
    done = {r["id"] for r in existing if r.get("id")}
    todo = [u for u in selected if u.uid not in done]
    log(f"resume: {len(done)} done, {len(todo)} to go")

    if todo and not args.score_only:
        model_path = resolve_model_path(args.model, args.model_path)
        log(f"model path: {model_path}")
        if args.model == "fireredasr2_aed":
            model, processor = load_firered(model_path, args.firered_root, args.beam_size)
        else:
            model, processor = load_qwen(model_path)
        log("model loaded")

        order = sorted(range(len(todo)), key=lambda i: todo[i].duration)
        rows_written = 0
        t_start = time.time()
        with open(hyp_path, "a", encoding="utf-8") as fo:
            for start in range(0, len(order), args.batch_size):
                batch = [todo[i] for i in order[start : start + args.batch_size]]
                results = infer_with_fallback(
                    model,
                    processor,
                    batch,
                    args.env,
                    language,
                    args.prompt,
                    args.max_new_tokens,
                    args.model,
                )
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
                    }
                    fo.write(json.dumps(row, ensure_ascii=False) + "\n")
                    rows_written += 1
                fo.flush()
                if rows_written % max(args.batch_size * 10, 1) == 0 or rows_written == len(todo):
                    rate = rows_written / max(time.time() - t_start, 1e-6)
                    log(f"  {rows_written}/{len(todo)} ({rate:.1f} utt/s)")
        del model
        torch.cuda.empty_cache()

    rows = read_jsonl_resilient(hyp_path)
    by_id = {r["id"]: r for r in rows}
    selected_rows = [by_id[u.uid] for u in selected if u.uid in by_id]
    missing_rows = [u.uid for u in selected if u.uid not in by_id]
    if missing_rows:
        raise SystemExit(f"missing {len(missing_rows)} hypotheses, first: {missing_rows[:3]}")

    save_jsonl(selected_rows, hyp_path)

    if args.smoke_assert:
        smoke_assert(selected_rows, args.env, len(selected))

    stats = score_rows(selected_rows, selected, args.env)
    metrics = {
        "experiment": "A-Step1",
        "model": args.model,
        "repo": MODEL_REPOS[args.model],
        "tag": args.tag,
        "env": args.env,
        "language": language or "auto",
        "prompt": args.prompt,
        "groups": sorted(groups) if groups else GROUPS,
        "model_path": args.model_path or "modelscope:" + MODEL_REPOS[args.model],
        "hyp_path": str(hyp_path.relative_to(REPO)),
        "n_utt": stats["n_utt"],
        "audio_hours": stats["audio_hours"],
        "rtf": stats["rtf"],
        "overall": stats["overall"],
        "macro_4group": stats["macro_4group"],
        "by_group": stats["by_group"],
        "by_speaker": stats["by_speaker"],
        "paired_2269_micro": stats["paired_2269_micro"],
        "paired_2269_macro_4group": stats["paired_2269_macro_4group"],
        "by_content": stats["by_content"],
        "by_batch": stats["by_batch"],
        "generated_at": now_iso(),
    }
    save_json(metrics, met_path)
    if "smoke" not in args.tag:
        update_summary(metrics, hyp_path)
    log(
        f"[{args.model}/{args.env}] CER={metrics['overall']['cer']:.4f} "
        f"S/D/I={metrics['overall']['sub']}/{metrics['overall']['del']}/{metrics['overall']['ins']} "
        f"macro4={metrics['macro_4group']} RTF={metrics['rtf']} n={metrics['n_utt']}"
    )
    for g in GROUPS:
        if g in metrics["by_group"]:
            log(f"    {g}: CER={metrics['by_group'][g]['cer']:.4f} n={metrics['by_group'][g]['n_utt']}")


if __name__ == "__main__":
    main()
