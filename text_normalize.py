#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Canonical text normalization for HeO-Mandarin / HeliumSpeech.

Convention (training transcripts, ASR hypotheses and CER references MUST all
use the same canonical form):

1. Unicode NFKC normalization.
2. All Latin letters -> uppercase (lock -> LOCK, bar -> BAR).
3. Arabic digit sequences -> Chinese numerals (DDC1 -> DDC一, BV10 -> BV十).
   Only integers are converted; the converter handles 0-9999 naturally and
   falls back to digit-by-digit reading for longer sequences.
4. Punctuation/symbols are removed (、 ， 。 etc. are not part of the target
   character set).
5. Whitespace is removed.  Chinese ASR text has no spaces; CER is computed
   on the space-free character sequence.
6. A transcription false start like "T TUP" is collapsed to "TUP".

Allowed characters after normalization:
    Chinese characters (CJK unified ideographs) + uppercase A-Z.

Note: domain equipment acronyms (DDC, TUP, LOCK, SDC, ICU, BIBS, BV, SPHL)
and the unit BAR are kept as uppercase Latin, NOT transliterated to Chinese.

Usage:
    # normalize an "id text" file (e.g. text.txt or ASR hypothesis file)
    python text_normalize.py --has-ids input.txt output.txt

    # normalize plain text, one utterance per line
    python text_normalize.py input.txt output.txt

    # print a few examples to stdout
    python text_normalize.py --demo
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path
from typing import List, Tuple

_DIGIT_CN = {
    "0": "零", "1": "一", "2": "二", "3": "三", "4": "四",
    "5": "五", "6": "六", "7": "七", "8": "八", "9": "九",
}


def _two_digit_cn(n: int) -> str:
    if n < 10:
        return _DIGIT_CN[str(n)]
    if n == 10:
        return "十"
    if n < 20:
        return "十" + _DIGIT_CN[str(n % 10)]
    tens, ones = divmod(n, 10)
    s = _DIGIT_CN[str(tens)] + "十"
    if ones:
        s += _DIGIT_CN[str(ones)]
    return s


def _below_10000_cn(n: int) -> str:
    if n < 100:
        return _two_digit_cn(n)
    if n < 1000:
        h, r = divmod(n, 100)
        s = _DIGIT_CN[str(h)] + "百"
        if r:
            if r < 10:
                s += "零"
            s += _two_digit_cn(r)
        return s
    if n < 10000:
        q, r = divmod(n, 1000)
        s = _DIGIT_CN[str(q)] + "千"
        if r:
            if r < 100:
                s += "零"
            s += _below_10000_cn(r)
        return s
    raise ValueError(n)


def arabic_to_chinese(num_str: str) -> str:
    """Convert an Arabic integer string to its Mandarin reading."""
    num_str = num_str.lstrip("0") or "0"
    n = int(num_str)
    if n == 0:
        return "零"
    if n < 10000:
        return _below_10000_cn(n)
    # Very long numeric IDs: digit-by-digit fallback (rare/never in HeliumSpeech).
    return "".join(_DIGIT_CN[ch] for ch in num_str)


def normalize_text(text: str) -> str:
    """Return the canonical, space-free transcript for a raw utterance text."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", text or "").upper()
    # Collapse false starts such as "T TUP" -> "TUP".
    s = re.sub(r"([A-Z])\s+(?=\1[A-Z]{1,})", "", s)  # drop the false-start letter
    # Convert Arabic integer runs to Chinese numerals before removing spaces.
    s = re.sub(r"[0-9]+", lambda m: arabic_to_chinese(m.group()), s)
    # Keep only Chinese characters and uppercase Latin letters.
    s = re.sub(r"[^\u4e00-\u9fffA-Z]", "", s)
    return s


def normalize_id_text_line(line: str) -> Tuple[str, str]:
    """Normalize one 'id text' line. Returns (id, normalized_text)."""
    line = line.strip()
    if not line:
        return "", ""
    parts = line.split(None, 1)
    if len(parts) != 2:
        raise ValueError(f"expected 'id text', got: {line!r}")
    return parts[0], normalize_text(parts[1])


def demo() -> None:
    examples = [
        "DDC1递物筒",
        "BV6 BV7 BV8 BV9 BV10 BV11",
        "五试验Lock 1声力电话功能良好",
        "一打开控制室TUP的BIBS面板供气阀并调节供气压力为八bar",
        "出水采用B套减压方案",
        "四十四 T TUP 补氧阀",
        "C O 二二氧化碳风机",
        "检查项目和要求、一试验TUP对讲电话功能良好",
    ]
    for raw in examples:
        print(f"{raw}\n  -> {normalize_text(raw)}")


def main() -> None:
    ap = argparse.ArgumentParser(description="HeliumSpeech canonical text normalization.")
    ap.add_argument("input", nargs="?", help="input text file")
    ap.add_argument("output", nargs="?", help="output text file")
    ap.add_argument("--has-ids", action="store_true",
                    help="input format is 'id text' (default: plain text lines)")
    ap.add_argument("--demo", action="store_true", help="print normalization examples")
    args = ap.parse_args()

    if args.demo or (args.input is None and args.output is None):
        demo()
        return
    if args.output is None:
        ap.error("output file is required unless --demo is used")

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    skipped_empty = 0
    with open(in_path, encoding="utf-8") as fi, open(out_path, "w", encoding="utf-8") as fo:
        for line in fi:
            line = line.strip()
            if not line:
                continue
            if args.has_ids:
                uid, norm = normalize_id_text_line(line)
                if not norm:
                    skipped_empty += 1
                    continue
                fo.write(f"{uid} {norm}\n")
            else:
                norm = normalize_text(line)
                if not norm:
                    skipped_empty += 1
                    continue
                fo.write(norm + "\n")

    print(f"wrote {out_path}; skipped {skipped_empty} empty line(s)")


if __name__ == "__main__":
    main()
