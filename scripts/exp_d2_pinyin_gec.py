#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase 2 / Scheme D2: open-vocabulary pinyin-aware dual-gated ASR GEC.

The experiment sends batched ASR hypotheses to an OpenAI-compatible chat
endpoint, then applies deterministic length/edit/pinyin guards before scoring
the raw and gated outputs against the repository reference transcripts.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from urllib import request as urlrequest
from urllib.error import HTTPError, URLError

try:
    from pypinyin import Style, lazy_pinyin
except ImportError as exc:  # pragma: no cover - environment check
    raise SystemExit("pypinyin is required: pip install pypinyin==0.55.0") from exc

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from common import (  # noqa: E402
    GROUPS,
    breakdown,
    cer_stats,
    edit_distance,
    load_utterances,
    log,
    normalize_text,
    save_json,
    save_jsonl,
    score_pair,
)

OUT_DIR = REPO / "results" / "exp" / "d2"
DEFAULT_API_BASE = "https://opencode.ai/zen/go/v1"
DEFAULT_MODEL = "deepseek-v4.1-flash"

SYSTEM_PROMPT = """You are an expert Chinese/Mandarin (with occasional English technical acronyms) ASR post-processing and error-correction editor.

Input is a JSON array. Each item has:
- "id": an opaque utterance identifier
- "primary": the best fused ASR transcript for one utterance
- "alts": 0 to 4 alternative ASR hypotheses for the same audio, produced by different acoustic frontends or models

Correct ONLY clear phonetic/homophone transcription mistakes, classical or idiomatic Chinese homophone errors, or misrecognized English acronyms when the pronunciation of "primary" (and clues in "alts") strongly supports the correction.

Strict rules:
1. Preserve the spoken pronunciation and character count as closely as possible.
2. Do NOT paraphrase, normalize style, add explanations, or delete spoken content.
3. NEVER complete truncated sentence endings or insert missing words at the start/end of a cut-off clip.
4. If "primary" is already reasonable, or the evidence for a correction is uncertain, output "primary" unchanged.
5. Use "alts" only as acoustic/phonetic evidence; an alternative is not necessarily correct.
6. Return ONLY a valid JSON array of objects with exactly two keys: "id" and "out".
7. Use exactly the same IDs, in the same order as the input. Do not use markdown code fences."""

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_ASCII_ACRONYM_RE = re.compile(r"^[A-Z0-9]{2,8}$")
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_NUMERAL_CHARS = set("零一二三四五六七八九十百千万两0123456789")
_POLARITY_CHARS = set("不无未禁开关停")
_LEAK_TOKEN_RE = re.compile(
    r"(?:sanzijing|baiyang|jianchabiao|wenben|helium|normal|qianshui|yanjiang|putonghua|H(?:0[1-9]|1[0-2])_)",
    re.IGNORECASE,
)


def _chrono_uid_key(uid: str) -> Tuple[str, int, str]:
    spk = uid.split("_", 1)[0]
    m = re.search(r"_(\d+)$", uid)
    return (spk, int(m.group(1)) if m else 0, uid)


def _extract_numeral_seq(seg: str) -> str:
    return "".join(ch for ch in seg if ch in _NUMERAL_CHARS)


def _extract_polarity_seq(seg: str) -> str:
    return "".join(ch for ch in seg if ch in _POLARITY_CHARS)

_INITIAL_MAP = {
    "zh": "z",
    "ch": "c",
    "sh": "s",
    "l": "n",
    "r": "n",
    "f": "h",
    "p": "b",
    "t": "d",
    "k": "g",
}
_FINAL_MAP = (
    ("iang", "ian"),
    ("uang", "uan"),
    ("iong", "ien"),
    ("ang", "an"),
    ("eng", "en"),
    ("ing", "in"),
    ("ong", "en"),
)


def _has_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text or ""))


def _normalize_syllable(syllable: str) -> str:
    s = (syllable or "").strip().lower().replace("ü", "u").replace("v", "u")
    if not s:
        return ""

    initial = ""
    rest = s
    if s.startswith(("zh", "ch", "sh")):
        raw_initial = s[:2]
        initial = _INITIAL_MAP[raw_initial]
        rest = s[2:]
    elif s[0] in _INITIAL_MAP:
        initial = _INITIAL_MAP[s[0]]
        rest = s[1:]

    for src, dst in _FINAL_MAP:
        if rest.endswith(src):
            rest = rest[: -len(src)] + dst
            break
    return initial + rest


def pinyin_normalize(text: str) -> List[str]:
    """Return confusable-normalized Mandarin syllables for Chinese characters."""
    chinese = "".join(_CJK_RE.findall(text or ""))
    if not chinese:
        return []
    raw = lazy_pinyin(chinese, style=Style.NORMAL, errors="ignore")
    return [p for p in (_normalize_syllable(str(x)) for x in raw) if p]


def fuzzy_pinyin_similarity(a: str, b: str) -> float:
    """Character-level edit similarity over normalized pinyin syllables."""
    py_a = " ".join(pinyin_normalize(a))
    py_b = " ".join(pinyin_normalize(b))
    if not py_a and not py_b:
        return 1.0 if normalize_text(a) == normalize_text(b) else 0.0
    if not py_a or not py_b:
        return 0.0
    s, d, i = edit_distance(py_a, py_b)
    return max(0.0, min(1.0, 1.0 - (s + d + i) / max(len(py_a), len(py_b), 1)))


@dataclass
class GateResult:
    output: str
    reason: str
    accepted_spans: List[Dict[str, Any]] = field(default_factory=list)
    rejected_spans: List[Dict[str, Any]] = field(default_factory=list)
    len_diff: int = 0
    edit_ratio: float = 0.0


def _equal_neighbor(opcodes: Sequence[Tuple[str, int, int, int, int]], idx: int) -> bool:
    if idx > 0:
        tag, i1, i2, _, _ = opcodes[idx - 1]
        if tag == "equal" and i2 > i1:
            return True
    if idx + 1 < len(opcodes):
        tag, i1, i2, _, _ = opcodes[idx + 1]
        if tag == "equal" and i2 > i1:
            return True
    return False


def _span_record(
    opcode: str,
    base_seg: str,
    cand_seg: str,
    rules: Sequence[str],
    similarity: Optional[float],
) -> Dict[str, Any]:
    rec: Dict[str, Any] = {
        "opcode": opcode,
        "base": base_seg,
        "cand": cand_seg,
        "rules": list(rules),
    }
    if similarity is not None:
        rec["pinyin_sim"] = round(float(similarity), 6)
    return rec


def gate_candidate(
    base_raw: str,
    cand_raw: str,
    alt_list: Optional[Sequence[str]],
    *,
    min_pinyin_sim: float = 0.55,
    max_len_diff_ratio: float = 0.18,
    max_edit_ratio: float = 0.50,
    safety_numeral_guard: bool = False,
) -> GateResult:
    """Apply deterministic length, edit, and span-level selective guards."""
    if not isinstance(cand_raw, str) or not cand_raw.strip():
        return GateResult(base_raw if isinstance(base_raw, str) else "", "empty_or_invalid")

    b_norm = normalize_text(base_raw if isinstance(base_raw, str) else "")
    c_norm = normalize_text(cand_raw)
    if not c_norm:
        return GateResult(base_raw if isinstance(base_raw, str) else "", "empty_or_invalid")

    len_diff = abs(len(c_norm) - len(b_norm))
    len_limit = max(2, int(max_len_diff_ratio * len(b_norm)))
    if len_diff > len_limit:
        return GateResult(
            base_raw if isinstance(base_raw, str) else "",
            "len_guard",
            len_diff=len_diff,
        )

    s, d, i = edit_distance(b_norm, c_norm)
    edit_ratio = (s + d + i) / max(len(b_norm), len(c_norm), 1)
    overall_py_sim = fuzzy_pinyin_similarity(b_norm, c_norm) if (_has_cjk(b_norm) and _has_cjk(c_norm)) else 0.0
    # Allow heavy homophone rewrites (e.g. classical Chinese phrases) when overall
    # fuzzy-pinyin pronunciation still matches; block heavy edits with low pinyin match.
    if edit_ratio > max_edit_ratio and not (edit_ratio <= 0.90 and overall_py_sim >= min_pinyin_sim):
        return GateResult(
            base_raw if isinstance(base_raw, str) else "",
            "edit_ratio_guard",
            len_diff=len_diff,
            edit_ratio=edit_ratio,
        )

    alt_norms: List[str] = []
    seen_alts = set()
    for alt in alt_list or []:
        if not isinstance(alt, str):
            continue
        alt_norm = normalize_text(alt)
        if alt_norm and alt_norm not in seen_alts:
            seen_alts.add(alt_norm)
            alt_norms.append(alt_norm)

    opcodes = SequenceMatcher(None, b_norm, c_norm).get_opcodes()
    rebuilt: List[str] = []
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for idx, (opcode, i1, i2, j1, j2) in enumerate(opcodes):
        b_seg = b_norm[i1:i2]
        c_seg = c_norm[j1:j2]
        if opcode == "equal":
            rebuilt.append(b_seg)
            continue

        rules: List[str] = []
        similarity: Optional[float] = None
        is_boundary_indel = (not b_seg or not c_seg) and (idx == 0 or idx == len(opcodes) - 1)
        ascii_to_cjk = bool(b_seg and re.fullmatch(r"[A-Za-z0-9]+", b_seg) and _has_cjk(c_seg) and not re.search(r"[A-Za-z0-9]", c_seg))

        if c_seg and any(c_seg in alt for alt in alt_norms) and abs(len(c_seg) - len(b_seg)) <= 2:
            if not is_boundary_indel or (c_seg and any(alt.startswith(c_seg) or alt.endswith(c_seg) for alt in alt_norms)):
                rules.append("alt_support")

        if _ASCII_ACRONYM_RE.fullmatch(c_seg or "") and len(b_seg) <= len(c_seg) + 2:
            rules.append("ascii_acronym")
        elif (
            opcode in ("insert", "replace")
            and re.fullmatch(r"[A-Z0-9]{1,4}", c_seg or "")
            and ((j1 > 0 and c_norm[j1 - 1].isascii() and c_norm[j1 - 1].isalnum())
                 or (j2 < len(c_norm) and c_norm[j2].isascii() and c_norm[j2].isalnum()))
        ):
            rules.append("ascii_acronym_fix")

        if not ascii_to_cjk and b_seg and c_seg and _has_cjk(b_seg) and _has_cjk(c_seg):
            similarity = fuzzy_pinyin_similarity(b_seg, c_seg)
            if similarity >= min_pinyin_sim:
                rules.append("pinyin_similarity")

        if (not b_seg or not c_seg) and abs(len(c_seg) - len(b_seg)) == 1 and not is_boundary_indel:
            if c_seg and any(c_seg in alt for alt in alt_norms):
                rules.append("one_char_indel_alt_support")

        if rules and safety_numeral_guard:
            has_alt = ("alt_support" in rules) or ("one_char_indel_alt_support" in rules)
            b_nums, c_nums = _extract_numeral_seq(b_seg), _extract_numeral_seq(c_seg)
            b_pol, c_pol = _extract_polarity_seq(b_seg), _extract_polarity_seq(c_seg)
            if (b_nums != c_nums) and not has_alt:
                rules = []
            elif (b_pol != c_pol) and not has_alt:
                rules = []

        if rules:
            rebuilt.append(c_seg)
            accepted.append(_span_record(opcode, b_seg, c_seg, rules, similarity))
        else:
            rebuilt.append(b_seg)
            rejected.append(_span_record(opcode, b_seg, c_seg, rules, similarity))

    base_out = base_raw if isinstance(base_raw, str) else ""
    if rejected:
        if accepted:
            return GateResult(
                "".join(rebuilt),
                "partial_span_revert",
                accepted,
                rejected,
                len_diff,
                edit_ratio,
            )
        return GateResult(base_out, "span_gate_revert", accepted, rejected, len_diff, edit_ratio)

    if accepted:
        return GateResult(cand_raw, "accepted_all", accepted, [], len_diff, edit_ratio)
    return GateResult(cand_raw, "unchanged", [], [], len_diff, edit_ratio)


def _strip_code_fences(text: str) -> str:
    s = (text or "").strip()
    match = _FENCE_RE.search(s)
    if match:
        return match.group(1).strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def parse_batch_response(text: str, expected_ids: Sequence[str]) -> List[Dict[str, str]]:
    """Parse a possibly fenced JSON array and normalize it to expected ID order."""
    cleaned = _strip_code_fences(text)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start < 0 or end <= start:
            raise ValueError("response does not contain a JSON array")
        try:
            parsed = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError("response is not valid JSON") from exc

    if not isinstance(parsed, list):
        raise ValueError("response JSON is not an array")

    expected = [str(x) for x in expected_ids]
    expected_set = set(expected)
    by_id: Dict[str, str] = {}
    for item in parsed:
        if not isinstance(item, dict):
            raise ValueError("response array contains a non-object item")
        item_id = item.get("id")
        item_out = item.get("out")
        if not isinstance(item_id, str) or not isinstance(item_out, str):
            raise ValueError("response items must contain string 'id' and 'out'")
        if item_id not in expected_set:
            raise ValueError(f"response contains unexpected id {item_id!r}")
        if item_id in by_id:
            raise ValueError(f"response contains duplicate id {item_id!r}")
        by_id[item_id] = item_out

    missing = [x for x in expected if x not in by_id]
    if missing:
        raise ValueError(f"response is missing {len(missing)} expected id(s)")
    return [{"id": x, "out": by_id[x]} for x in expected]


def build_system_prompt(domain_hint: str = "") -> str:
    hint = (domain_hint or "").strip()
    if not hint:
        return SYSTEM_PROMPT
    return SYSTEM_PROMPT + "\n\nAdditional generic domain context:\n" + hint


def _build_user_prompt(items: Sequence[Dict[str, Any]]) -> str:
    payload = json.dumps(list(items), ensure_ascii=False, separators=(",", ":"))
    return (
        "Correct the following ASR items. Use only phonetic/homophone evidence. "
        "Return ONLY the JSON array, with the same IDs in the same order.\n" + payload
    )


def _extract_message_content(payload: Dict[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("API response has no choices")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    parts.append(text)
        content = "".join(parts)
    if not isinstance(content, str) or not content.strip():
        raise ValueError("API response message content is empty or malformed")
    return content


def _is_local_url(url: str) -> bool:
    u = (url or "").strip().lower()
    return u.startswith(("http://127.0.0.1", "http://localhost"))


def _chat_batch_once(
    api_key: str,
    items: Sequence[Dict[str, Any]],
    *,
    api_base: str,
    model: str,
    timeout: float,
    domain_hint: str,
    ollama_no_think: bool = False,
) -> List[Dict[str, str]]:
    base = api_base.rstrip("/")
    messages = [
        {"role": "system", "content": build_system_prompt(domain_hint)},
        {"role": "user", "content": _build_user_prompt(items)},
    ]
    if ollama_no_think and _is_local_url(base):
        root = base[:-3] if base.endswith("/v1") else base
        url = root + "/api/chat"
        body: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {"temperature": 0.0},
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
    else:
        url = base + "/chat/completions"
        body = {
            "model": model,
            "temperature": 0.0,
            "messages": messages,
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "openai-python/1.50.0",
        }
    req = urlrequest.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urlrequest.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
    except HTTPError as exc:
        raise RuntimeError(f"HTTP {exc.code} from GEC API") from None
    except URLError as exc:
        raise RuntimeError(f"network error from GEC API: {exc.reason}") from None

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("API response body is not JSON") from exc
    if "message" in payload and isinstance(payload["message"], dict) and "content" in payload["message"]:
        content = str(payload["message"]["content"])
    else:
        content = _extract_message_content(payload)
    return parse_batch_response(content, [str(item["id"]) for item in items])


def call_chat_batch(
    api_key: str,
    items: Sequence[Dict[str, Any]],
    *,
    api_base: str,
    model: str,
    timeout: float,
    max_retries: int,
    domain_hint: str,
    ollama_no_think: bool = False,
) -> List[Dict[str, str]]:
    attempts = max(1, int(max_retries) + 1)
    last_error: Optional[BaseException] = None
    for attempt in range(attempts):
        try:
            return _chat_batch_once(
                api_key,
                items,
                api_base=api_base,
                model=model,
                timeout=timeout,
                domain_hint=domain_hint,
                ollama_no_think=ollama_no_think,
            )
        except Exception as exc:  # retry transport and parse failures
            last_error = exc
            # Deterministic local JSON parse error won't change on identical retry: split early.
            if isinstance(exc, ValueError) and len(items) > 1:
                break
            if attempt + 1 < attempts:
                time.sleep(min(2.0 ** attempt, 20.0))
    if len(items) > 1:
        mid = len(items) // 2
        log(f"  splitting failed batch of {len(items)} ({type(last_error).__name__}) into {mid}+{len(items)-mid}")
        return call_chat_batch(
            api_key, items[:mid], api_base=api_base, model=model,
            timeout=timeout, max_retries=max_retries, domain_hint=domain_hint,
            ollama_no_think=ollama_no_think,
        ) + call_chat_batch(
            api_key, items[mid:], api_base=api_base, model=model,
            timeout=timeout, max_retries=max_retries, domain_hint=domain_hint,
            ollama_no_think=ollama_no_think,
        )
    # Single-item deterministic parse fallback: return primary unchanged safely.
    only = items[0]
    log(f"  single-item fallback to primary for {only.get('id')}: {type(last_error).__name__}: {last_error}")
    return [{"id": str(only["id"]), "out": str(only["primary"])}]


def _resolve_path(path: str) -> Path:
    return Path(path).expanduser().resolve()


def _read_jsonl_objects(path: Path) -> Iterable[Tuple[int, Dict[str, Any]]]:
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{lineno}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"expected a JSON object at {path}:{lineno}")
            yield lineno, obj


def read_primary_hyp(path: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    seen = set()
    for lineno, obj in _read_jsonl_objects(path):
        uid = obj.get("id")
        hyp = obj.get("hyp")
        if not isinstance(uid, str) or not uid:
            raise ValueError(f"missing/invalid id at {path}:{lineno}")
        if not isinstance(hyp, str):
            raise ValueError(f"missing/invalid hyp at {path}:{lineno}")
        if uid in seen:
            raise ValueError(f"duplicate primary id {uid!r} in {path}")
        seen.add(uid)
        rows.append({"id": uid, "primary": hyp})
    return rows


def load_alt_hypotheses(spec: Optional[str]) -> Dict[str, List[Tuple[str, str]]]:
    by_id: Dict[str, List[Tuple[str, str]]] = {}
    if not spec:
        return by_id

    for raw_spec in spec.split(","):
        item = raw_spec.strip()
        if not item:
            continue
        label, sep, raw_path = item.partition(":")
        if not sep or not raw_path:
            raise ValueError(f"--alt-hyps entries must be label:path, got {item!r}")
        label = label.strip() or Path(raw_path).stem
        path = _resolve_path(raw_path.strip())
        for lineno, obj in _read_jsonl_objects(path):
            uid = obj.get("id")
            hyp = obj.get("hyp")
            if not isinstance(uid, str) or not uid or not isinstance(hyp, str):
                raise ValueError(f"missing/invalid id or hyp at {path}:{lineno}")
            by_id.setdefault(uid, []).append((label, hyp))
    return by_id


def load_consensus_pool(path: Optional[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not path:
        return out
    pool_path = _resolve_path(path)
    for lineno, obj in _read_jsonl_objects(pool_path):
        uid = obj.get("id")
        value = obj.get("consensus_ed")
        if not isinstance(uid, str) or not uid:
            continue
        try:
            v = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v):
            out[uid] = v
    return out


def prepare_rows(
    primary_rows: Sequence[Dict[str, str]],
    alt_by_id: Dict[str, List[Tuple[str, str]]],
    consensus: Dict[str, float],
    limit: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for row in primary_rows:
        uid = row["id"]
        primary = row["primary"]
        primary_norm = normalize_text(primary)
        seen = {primary_norm} if primary_norm else set()
        alts: List[str] = []
        labels = []
        for label, text in alt_by_id.get(uid, []):
            alt_norm = normalize_text(text)
            if not alt_norm or alt_norm in seen:
                continue
            seen.add(alt_norm)
            alts.append(text)
            labels.append(label)
            if len(alts) >= 4:
                break
        rows.append(
            {
                "id": uid,
                "primary": primary,
                "alts": alts,
                "alt_labels": labels,
                "consensus_ed": consensus.get(uid),
            }
        )
    if limit > 0:
        rows = rows[:limit]
    return rows


def _cache_path(tag: str) -> Path:
    return OUT_DIR / f"raw_gec_{tag}.jsonl"


def _load_raw_cache(path: Path) -> Dict[str, Dict[str, Any]]:
    cached: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return cached
    for lineno, obj in _read_jsonl_objects(path):
        uid = obj.get("id")
        cand = obj.get("cand_raw")
        if not isinstance(uid, str) or not uid or not isinstance(cand, str):
            log(f"  ignoring incomplete cache row at {path}:{lineno}")
            continue
        cached[uid] = obj
    return cached


def _append_cache(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _cache_record(row: Dict[str, Any], cand: str, status: str, model: Optional[str]) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "primary": row["primary"],
        "alts": list(row.get("alts") or []),
        "alt_labels": list(row.get("alt_labels") or []),
        "cand_raw": cand,
        "status": status,
        "consensus_ed": row.get("consensus_ed"),
        "model": model,
    }


def _should_skip(row: Dict[str, Any], threshold: float) -> bool:
    if threshold < 0:
        return False
    value = row.get("consensus_ed")
    return isinstance(value, (int, float)) and math.isfinite(float(value)) and float(value) <= threshold


def _build_opaque_batch(batch: Sequence[Dict[str, Any]], use_opaque_ids: bool) -> List[Dict[str, Any]]:
    payload: List[Dict[str, Any]] = []
    for idx, r in enumerate(batch, 1):
        out_id = f"u{idx:02d}" if use_opaque_ids else r["id"]
        if use_opaque_ids and _LEAK_TOKEN_RE.search(out_id):
            raise AssertionError(f"opaque ID leaked metadata token: {out_id!r}")
        payload.append({"id": out_id, "primary": r["primary"], "alts": r.get("alts") or []})
    return payload


def run_api_gec(rows: Sequence[Dict[str, Any]], args, cache_path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    cached = _load_raw_cache(cache_path)
    new_rows: List[Dict[str, Any]] = []
    pending: List[Dict[str, Any]] = []

    for row in rows:
        uid = row["id"]
        if uid in cached:
            continue
        if _should_skip(row, args.skip_below_consensus_ed):
            rec = _cache_record(row, row["primary"], "skipped_consensus_ed", args.model)
            _append_cache(cache_path, [rec])
            cached[uid] = rec
            new_rows.append(row)
        else:
            pending.append(row)

    if new_rows:
        log(f"  trigger gate skipped {len(new_rows)} utterance(s) via consensus_ed")

    api_wall_seconds = 0.0
    n_api_utts = len(pending)
    if pending:
        if args.shuffle_seed is not None:
            rng = random.Random(args.shuffle_seed)
            pending = list(pending)
            rng.shuffle(pending)
        api_key = os.environ.get("OPENCODE_API_KEY", "")
        if not api_key and not _is_local_url(args.api_base):
            raise SystemExit(
                "OPENCODE_API_KEY is not set; export it before running remote API GEC"
            )
        if not api_key:
            api_key = "ollama"

        batches = [pending[i : i + args.batch_size] for i in range(0, len(pending), args.batch_size)]
        log(
            f"  calling {args.model} for {len(pending)} item(s) in {len(batches)} batch(es) "
            f"(opaque_ids={bool(args.opaque_ids)}, shuffle_seed={args.shuffle_seed})"
        )
        workers = max(1, min(args.workers, len(batches)))
        t0 = time.perf_counter()
        try:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(
                        call_chat_batch,
                        api_key,
                        _build_opaque_batch(batch, bool(args.opaque_ids)),
                        api_base=args.api_base,
                        model=args.model,
                        timeout=args.timeout,
                        max_retries=args.max_retries,
                        domain_hint=args.domain_hint,
                        ollama_no_think=bool(args.ollama_no_think),
                    ): batch
                    for batch in batches
                }
                first_error: Optional[BaseException] = None
                for fut in as_completed(futures):
                    batch = futures[fut]
                    try:
                        parsed = fut.result()
                    except Exception as exc:
                        if first_error is None:
                            first_error = exc
                        continue
                    recs = [
                        _cache_record(row, parsed_item["out"], "ok", args.model)
                        for row, parsed_item in zip(batch, parsed)
                    ]
                    _append_cache(cache_path, recs)
                    for rec in recs:
                        cached[rec["id"]] = rec
                    log(f"  cached batch of {len(recs)} item(s)")
                if first_error is not None:
                    raise first_error
        except Exception:
            log(f"  API run interrupted; completed batches remain resumable in {cache_path}")
            raise
        api_wall_seconds = time.perf_counter() - t0

    ordered: List[Dict[str, Any]] = []
    for row in rows:
        rec = cached.get(row["id"])
        if rec is None:
            raise RuntimeError(f"no cached GEC result for id {row['id']!r}")
        ordered.append(
            {
                "id": row["id"],
                "primary": row["primary"],
                "alts": list(row.get("alts") or []),
                "alt_labels": list(row.get("alt_labels") or []),
                "cand_raw": rec["cand_raw"],
                "status": rec.get("status", "ok"),
                "consensus_ed": row.get("consensus_ed"),
            }
        )
    timing = {
        "api_wall_seconds": round(api_wall_seconds, 3),
        "n_api_utts": n_api_utts,
        "seconds_per_api_utt": round(api_wall_seconds / n_api_utts, 6) if n_api_utts > 0 else None,
    }
    return ordered, timing


def load_records_for_regate(cache_path: Path, primary_path: Optional[str], limit: int) -> List[Dict[str, Any]]:
    cached = _load_raw_cache(cache_path)
    if not cached:
        raise SystemExit(f"no usable cached GEC rows in {cache_path}")

    if primary_path:
        primary_rows = read_primary_hyp(_resolve_path(primary_path))
        order = [r["id"] for r in primary_rows if r["id"] in cached]
        if not order:
            raise SystemExit(f"no primary IDs overlap cached rows in {cache_path}")
    else:
        order = sorted(cached)

    if limit > 0:
        order = order[:limit]

    records: List[Dict[str, Any]] = []
    for uid in order:
        rec = cached[uid]
        primary = rec.get("primary")
        cand = rec.get("cand_raw")
        if not isinstance(primary, str) or not isinstance(cand, str):
            raise RuntimeError(f"cache row {uid!r} lacks primary/cand_raw")
        records.append(
            {
                "id": uid,
                "primary": primary,
                "alts": list(rec.get("alts") or []),
                "alt_labels": list(rec.get("alt_labels") or []),
                "cand_raw": cand,
                "status": rec.get("status", "ok"),
                "consensus_ed": rec.get("consensus_ed"),
            }
        )
    return records


def apply_gate(records: Sequence[Dict[str, Any]], args) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for rec in records:
        if rec.get("status") == "skipped_consensus_ed":
            gate = GateResult(rec["primary"], "skipped_consensus_ed")
        else:
            gate = gate_candidate(
                rec["primary"],
                rec["cand_raw"],
                rec.get("alts") or [],
                min_pinyin_sim=args.min_pinyin_sim,
                max_len_diff_ratio=args.max_len_diff_ratio,
                max_edit_ratio=args.max_edit_ratio,
                safety_numeral_guard=bool(args.safety_numeral_guard),
            )
        enriched = dict(rec)
        enriched["gated"] = gate.output
        enriched["gate"] = gate
        out.append(enriched)
    return out


def _macro_cer(by_group: Dict[str, dict]) -> Optional[float]:
    vals = [by_group[g]["cer"] for g in GROUPS if g in by_group]
    if len(vals) != len(GROUPS):
        return None
    return float(sum(vals) / len(vals))


def _char_errors(ref: str, hyp: str) -> int:
    s, d, i, _ = score_pair(ref, hyp)
    return s + d + i


def _rewrite_audit(
    utts: Sequence[Any],
    refs: Sequence[str],
    base_hyps: Sequence[str],
    out_hyps: Sequence[str],
) -> Dict[str, Any]:
    n = len(utts)
    n_changed = n_improved = n_worsened = 0
    net_fixed = 0
    for ref, base, out in zip(refs, base_hyps, out_hyps):
        changed = normalize_text(base) != normalize_text(out)
        base_err = _char_errors(ref, base)
        out_err = _char_errors(ref, out)
        n_changed += int(changed)
        n_improved += int(out_err < base_err)
        n_worsened += int(out_err > base_err)
        net_fixed += base_err - out_err

    return {
        "n_utts": n,
        "n_changed": n_changed,
        "n_improved": n_improved,
        "n_worsened": n_worsened,
        "n_same_errors": n - n_improved - n_worsened,
        "negative_rewrite_rate": (n_worsened / n) if n else float("nan"),
        "net_char_errors_fixed": net_fixed,
        "net_char_errors_fixed_note": "positive means fewer character errors",
    }


def _bucketed_rewrite_audit(
    utts: Sequence[Any],
    refs: Sequence[str],
    base_hyps: Sequence[str],
    out_hyps: Sequence[str],
    attr: str,
) -> Dict[str, Dict[str, Any]]:
    buckets: Dict[str, List[int]] = {}
    for idx, utt in enumerate(utts):
        buckets.setdefault(str(getattr(utt, attr)), []).append(idx)

    out: Dict[str, Dict[str, Any]] = {}
    for key, idxs in sorted(buckets.items()):
        b_refs = [refs[i] for i in idxs]
        b_base = [base_hyps[i] for i in idxs]
        b_out = [out_hyps[i] for i in idxs]
        audit = _rewrite_audit([utts[i] for i in idxs], b_refs, b_base, b_out)
        base_stats = cer_stats(b_refs, b_base)
        out_stats = cer_stats(b_refs, b_out)
        audit["primary_cer"] = base_stats["cer"]
        audit["output_cer"] = out_stats["cer"]
        audit["cer_delta"] = out_stats["cer"] - base_stats["cer"]
        out[key] = audit
    return out


def _paired_metrics(utts: Sequence[Any], refs: Sequence[str], hyps: Sequence[str]) -> Dict[str, Any]:
    idxs = [i for i, u in enumerate(utts) if getattr(u, "paired", False)]
    if not idxs:
        return {
            "paired_2269_n": 0,
            "paired_2269_micro": None,
            "paired_2269_macro_4group": None,
            "paired_2269_by_group": {},
        }
    paired_utts = [utts[i] for i in idxs]
    paired_refs = [refs[i] for i in idxs]
    paired_hyps = [hyps[i] for i in idxs]
    paired_micro = cer_stats(paired_refs, paired_hyps)
    paired_by_group = breakdown(paired_utts, paired_refs, paired_hyps, "group")
    return {
        "paired_2269_n": len(idxs),
        "paired_2269_micro": paired_micro,
        "paired_2269_macro_4group": _macro_cer(paired_by_group),
        "paired_2269_by_group": paired_by_group,
    }


def _score_system(
    utts: Sequence[Any],
    refs: Sequence[str],
    primary_hyps: Sequence[str],
    hyps: Sequence[str],
) -> Dict[str, Any]:
    overall = cer_stats(refs, hyps)
    by_group = breakdown(utts, refs, hyps, "group")
    by_speaker = breakdown(utts, refs, hyps, "speaker_id")
    audit = _rewrite_audit(utts, refs, primary_hyps, hyps)
    audit["per_group"] = _bucketed_rewrite_audit(utts, refs, primary_hyps, hyps, "group")
    audit["per_speaker"] = _bucketed_rewrite_audit(utts, refs, primary_hyps, hyps, "speaker_id")
    paired = _paired_metrics(utts, refs, hyps)
    return {
        "n_utt": len(utts),
        "overall": overall,
        "macro_4group": _macro_cer(by_group),
        "by_group": by_group,
        "by_speaker": by_speaker,
        "rewrite_audit": audit,
        **paired,
    }


def _optional_delta(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    return float(b - a)


def _comparison(
    base: Dict[str, Any],
    candidate: Dict[str, Any],
    *,
    utts: Optional[Sequence[Any]] = None,
    refs: Optional[Sequence[str]] = None,
    base_hyps: Optional[Sequence[str]] = None,
    cand_hyps: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    base_paired_micro = base.get("paired_2269_micro")
    cand_paired_micro = candidate.get("paired_2269_micro")
    base_micro_cer = base_paired_micro.get("cer") if isinstance(base_paired_micro, dict) else None
    cand_micro_cer = cand_paired_micro.get("cer") if isinstance(cand_paired_micro, dict) else None
    if utts is not None and refs is not None and base_hyps is not None and cand_hyps is not None:
        audit = _rewrite_audit(utts, refs, base_hyps, cand_hyps)
        audit["per_group"] = _bucketed_rewrite_audit(utts, refs, base_hyps, cand_hyps, "group")
        audit["per_speaker"] = _bucketed_rewrite_audit(utts, refs, base_hyps, cand_hyps, "speaker_id")
    else:
        audit = candidate["rewrite_audit"]
    return {
        "delta_convention": "candidate minus base; negative CER delta is better",
        "overall_cer_delta": _optional_delta(base["overall"]["cer"], candidate["overall"]["cer"]),
        "macro_4group_delta": _optional_delta(base["macro_4group"], candidate["macro_4group"]),
        "paired_2269_micro_delta": _optional_delta(base_micro_cer, cand_micro_cer),
        "paired_2269_macro_4group_delta": _optional_delta(
            base.get("paired_2269_macro_4group"), candidate.get("paired_2269_macro_4group")
        ),
        "n_changed": audit["n_changed"],
        "n_improved": audit["n_improved"],
        "n_worsened": audit["n_worsened"],
        "negative_rewrite_rate": audit["negative_rewrite_rate"],
        "net_char_errors_fixed": audit["net_char_errors_fixed"],
        "per_group": audit["per_group"],
        "per_speaker": audit["per_speaker"],
    }


def _gate_summary(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    reasons = Counter()
    statuses = Counter()
    accepted = rejected = 0
    n_raw_changed = n_gated_changed = n_gate_removed_change = 0
    for rec in records:
        reasons[rec["gate"].reason] += 1
        statuses[rec.get("status", "ok")] += 1
        accepted += len(rec["gate"].accepted_spans)
        rejected += len(rec["gate"].rejected_spans)
        raw_changed = normalize_text(rec["cand_raw"]) != normalize_text(rec["primary"])
        gated_changed = normalize_text(rec["gated"]) != normalize_text(rec["primary"])
        n_raw_changed += int(raw_changed)
        n_gated_changed += int(gated_changed)
        n_gate_removed_change += int(raw_changed and not gated_changed)
    return {
        "n_utts": len(records),
        "statuses": dict(statuses),
        "reasons": dict(reasons),
        "n_accepted_spans": accepted,
        "n_rejected_spans": rejected,
        "n_raw_changed_vs_primary": n_raw_changed,
        "n_gated_changed_vs_primary": n_gated_changed,
        "n_gate_removed_llm_change": n_gate_removed_change,
    }


def evaluate_and_write(
    records: Sequence[Dict[str, Any]],
    args,
    cache_path: Path,
    out_dir: Path,
    timing: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    utt_index = {u.uid: u for u in load_utterances()}
    available: List[Tuple[Dict[str, Any], Any]] = []
    missing_ids: List[str] = []
    for rec in records:
        utt = utt_index.get(rec["id"])
        if utt is None:
            missing_ids.append(rec["id"])
        else:
            available.append((rec, utt))
    if not available:
        raise SystemExit("no GEC rows have matching repository reference IDs")
    if missing_ids:
        log(f"  warning: {len(missing_ids)} row(s) have no reference metadata; first={missing_ids[:3]}")

    utts = [u for _, u in available]
    refs = [u.text for u in utts]
    primary_hyps = [rec["primary"] for rec, _ in available]
    raw_hyps = [rec["cand_raw"] for rec, _ in available]
    gated_hyps = [rec["gated"] for rec, _ in available]

    systems = {
        "primary": _score_system(utts, refs, primary_hyps, primary_hyps),
        "llm_raw": _score_system(utts, refs, primary_hyps, raw_hyps),
        "llm_gated": _score_system(utts, refs, primary_hyps, gated_hyps),
    }

    raw_path = out_dir / f"hyp_gec_raw_{args.tag}.jsonl"
    gated_path = out_dir / f"hyp_gec_gated_{args.tag}.jsonl"
    metrics_path = out_dir / f"metrics_{args.tag}.json"
    save_jsonl([{"id": rec["id"], "hyp": rec["cand_raw"]} for rec in records], raw_path)
    save_jsonl([{"id": rec["id"], "hyp": rec["gated"]} for rec in records], gated_path)

    total_audio_sec = float(sum(getattr(u, "duration", 0.0) or 0.0 for u in utts))
    timing_out = dict(timing or {})
    if timing_out.get("api_wall_seconds") and total_audio_sec > 0 and timing_out.get("n_api_utts") == len(utts):
        timing_out["audio_seconds"] = round(total_audio_sec, 3)
        timing_out["measured_gec_rtf"] = round(float(timing_out["api_wall_seconds"]) / total_audio_sec, 6)

    metrics = {
        "schema_version": 2,
        "experiment": "Phase2-D2-PinyinAwareDualGatedGEC",
        "tag": args.tag,
        "model": args.model,
        "api_base": args.api_base,
        "re_gate_only": bool(args.re_gate_only),
        "n_utts_requested": len(records),
        "n_utt_scored": len(utts),
        "n_missing_refs": len(missing_ids),
        "missing_ref_ids_preview": missing_ids[:20],
        "settings": {
            "batch_size": args.batch_size,
            "workers": args.workers,
            "timeout": args.timeout,
            "max_retries": args.max_retries,
            "domain_hint": args.domain_hint,
            "min_pinyin_sim": args.min_pinyin_sim,
            "max_len_diff_ratio": args.max_len_diff_ratio,
            "max_edit_ratio": args.max_edit_ratio,
            "skip_below_consensus_ed": args.skip_below_consensus_ed,
            "opaque_ids": bool(args.opaque_ids),
            "chronological": bool(args.chronological),
            "shuffle_seed": args.shuffle_seed,
            "safety_numeral_guard": bool(args.safety_numeral_guard),
            "limit": args.limit,
        },
        "timing": timing_out,
        "systems": systems,
        "deltas": {
            "llm_raw_vs_primary": _comparison(systems["primary"], systems["llm_raw"]),
            "llm_gated_vs_primary": _comparison(systems["primary"], systems["llm_gated"]),
            "llm_gated_vs_llm_raw": _comparison(
                systems["llm_raw"],
                systems["llm_gated"],
                utts=utts,
                refs=refs,
                base_hyps=raw_hyps,
                cand_hyps=gated_hyps,
            ),
        },
        "gate_summary": _gate_summary(records),
        "files": {
            "raw_cache": str(cache_path.relative_to(REPO)),
            "hyp_gec_raw": str(raw_path.relative_to(REPO)),
            "hyp_gec_gated": str(gated_path.relative_to(REPO)),
        },
    }
    save_json(metrics, metrics_path)
    log(f"  wrote {raw_path.relative_to(REPO)}")
    log(f"  wrote {gated_path.relative_to(REPO)}")
    log(f"  wrote {metrics_path.relative_to(REPO)}")
    return metrics


def _run_selftest() -> None:
    assert pinyin_normalize("王刚") == pinyin_normalize("王纲")
    assert fuzzy_pinyin_similarity("王刚", "王纲") > 0.99
    assert fuzzy_pinyin_similarity("干咳", "干戈") > 0.99
    assert fuzzy_pinyin_similarity("王刚", "明天") < 0.55

    homophone = gate_candidate("王刚坠成干咳", "王纲坠逞干戈", [])
    assert homophone.output == "王纲坠逞干戈", homophone

    classical = gate_candidate(
        "迎秦氏史间病传二世除汉症",
        "嬴秦氏始兼并传二世楚汉争",
        [],
    )
    assert classical.output == "嬴秦氏始兼并传二世楚汉争", classical

    acronym = gate_candidate(
        "三十六乐扣一BBS共气阀二开",
        "三十六LOCK一BIBS供气阀二开",
        [],
        max_len_diff_ratio=0.30,
    )
    assert acronym.output == "三十六LOCK一BIBS供气阀二开", acronym

    semantic = gate_candidate("今天天气很好", "明天我们去公园玩", [])
    assert semantic.output == "今天天气很好", semantic

    mixed_base = "请记录王刚坠成干咳然后我们明天继续按照原定正常训练计划执行任务"
    mixed_cand = "请记录王纲坠逞干戈然后我们明天继续按照原定彻底否认现实执行任务"
    mixed_expected = "请记录王纲坠逞干戈然后我们明天继续按照原定正常训练计划执行任务"
    mixed = gate_candidate(mixed_base, mixed_cand, [])
    assert mixed.output == mixed_expected, mixed
    assert mixed.accepted_spans and mixed.rejected_spans, mixed
    assert "干戈" in mixed.output and "彻底否认现实" not in mixed.output

    fenced = (
        "```json\n"
        '[{"id":"utt-2","out":"乙"},{"id":"utt-1","out":"甲"}]\n'
        "```"
    )
    parsed = parse_batch_response(fenced, ["utt-1", "utt-2"])
    assert [x["id"] for x in parsed] == ["utt-1", "utt-2"]
    assert parsed[0]["out"] == "甲" and parsed[1]["out"] == "乙"
    parsed_prose = parse_batch_response(
        'Here is the result: [{"id":"a","out":"A"}] done.',
        ["a"],
    )
    assert parsed_prose == [{"id": "a", "out": "A"}]

    opaque = _build_opaque_batch(
        [{"id": "H10_wanglizhi_b2_helium_sanzijing_83m_0000", "primary": "甲", "alts": []}],
        use_opaque_ids=True,
    )
    assert opaque == [{"id": "u01", "primary": "甲", "alts": []}], opaque
    num_blocked = gate_candidate("四号阀关闭", "十号阀关闭", [], safety_numeral_guard=True)
    assert num_blocked.output == "四号阀关闭", num_blocked
    num_supported = gate_candidate("四号阀关闭", "十号阀关闭", ["十号阀关闭"], safety_numeral_guard=True)
    assert num_supported.output == "十号阀关闭", num_supported
    pol_blocked = gate_candidate("供气阀开", "供气阀关", [], safety_numeral_guard=True)
    assert pol_blocked.output == "供气阀开", pol_blocked

    print("selftest passed: pinyin similarity, selective spans, mixed revert, opaque IDs, safety guard, JSON parser")


def _build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Phase 2 / D2 open-vocabulary pinyin-aware dual-gated ASR GEC."
    )
    ap.add_argument("--primary-hyp", default=None, help="primary hypothesis JSONL with id + hyp")
    ap.add_argument(
        "--alt-hyps",
        default=None,
        help="comma-separated label:path alternative-hypothesis JSONL files",
    )
    ap.add_argument("--consensus-pool", default=None, help="optional pseudo_pool.jsonl")
    ap.add_argument("--tag", default=None, help="output tag under output directory")
    ap.add_argument("--out-dir", default=None, help="output directory (default: results/exp/d2)")
    ap.add_argument("--api-base", default=DEFAULT_API_BASE)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--timeout", type=float, default=90.0)
    ap.add_argument("--max-retries", type=int, default=4)
    ap.add_argument("--domain-hint", default="")
    ap.add_argument("--min-pinyin-sim", type=float, default=0.55)
    ap.add_argument("--max-len-diff-ratio", type=float, default=0.18)
    ap.add_argument("--max-edit-ratio", type=float, default=0.50)
    ap.add_argument("--skip-below-consensus-ed", type=float, default=-1.0)
    ap.add_argument("--opaque-ids", dest="opaque_ids", action="store_true", default=True)
    ap.add_argument("--no-opaque-ids", dest="opaque_ids", action="store_false")
    ap.add_argument("--chronological", action="store_true", help="sort rows by (speaker, numeric suffix, uid)")
    ap.add_argument("--shuffle-seed", type=int, default=None, help="shuffle pending rows across corpus before batching")
    ap.add_argument("--safety-numeral-guard", action="store_true", help="block unsupported numeral/polarity edits")
    ap.add_argument("--re-gate-only", action="store_true")
    ap.add_argument("--ollama-no-think", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = _build_arg_parser()
    args = ap.parse_args(argv)

    assert "pro" not in args.model.lower(), "Flash-only quota protection: model must not contain 'pro'"

    if args.selftest:
        _run_selftest()
        return

    if not args.tag:
        ap.error("--tag is required unless --selftest is used")
    if Path(args.tag).name != args.tag:
        ap.error("--tag must not contain path separators")
    if not args.re_gate_only and not args.primary_hyp:
        ap.error("--primary-hyp is required unless --selftest is used")
    if args.batch_size < 1:
        ap.error("--batch-size must be >= 1")
    if args.workers < 1:
        ap.error("--workers must be >= 1")
    if args.timeout <= 0:
        ap.error("--timeout must be > 0")
    if args.max_retries < 1:
        ap.error("--max-retries must be >= 1")
    if args.limit < 0:
        ap.error("--limit must be >= 0")
    for name in ("min_pinyin_sim", "max_len_diff_ratio", "max_edit_ratio"):
        if not 0.0 <= float(getattr(args, name)) <= 1.0:
            ap.error(f"--{name.replace('_', '-')} must be in [0, 1]")

    out_dir = _resolve_path(args.out_dir) if args.out_dir else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"raw_gec_{args.tag}.jsonl"
    timing: Optional[Dict[str, Any]] = None

    if args.re_gate_only:
        if not cache_path.exists():
            raise SystemExit(f"--re-gate-only requires existing cache: {cache_path}")
        records = load_records_for_regate(cache_path, args.primary_hyp, args.limit)
        log(f"re-gating {len(records)} cached row(s) from {cache_path.relative_to(REPO)}")
    else:
        primary_path = _resolve_path(args.primary_hyp)
        if not primary_path.exists():
            raise SystemExit(f"primary hypothesis file not found: {primary_path}")
        primary_rows = read_primary_hyp(primary_path)
        if args.chronological:
            primary_rows = sorted(primary_rows, key=lambda r: _chrono_uid_key(r["id"]))
        alt_by_id = load_alt_hypotheses(args.alt_hyps)
        consensus = load_consensus_pool(args.consensus_pool)
        rows = prepare_rows(primary_rows, alt_by_id, consensus, args.limit)
        if not rows:
            raise SystemExit("no primary utterances selected")
        n_with_alts = sum(1 for r in rows if r["alts"])
        log(
            f"loaded {len(rows)} utterance(s); {n_with_alts} have "
            f"{'alternative hypotheses' if n_with_alts else 'no alternative hypotheses'}"
        )
        records, timing = run_api_gec(rows, args, cache_path)

    records = apply_gate(records, args)
    evaluate_and_write(records, args, cache_path, out_dir, timing=timing)


if __name__ == "__main__":
    main()
