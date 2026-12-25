#!/usr/bin/env python3
"""Character / word error rate between a reference transcription and a hypothesis.

Normalisation levels:
  raw        : as-is, only whitespace collapsed
  tashkeel   : diacritics removed, tatweel removed, alef/ya/ta-marbuta unified
  letters    : tashkeel level + punctuation and digits removed

Usage: python3 cer.py ref.txt hyp.txt [--level tashkeel] [--json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata

import numpy as np

TASHKEEL = "\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed"


def normalize(text: str, level: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u0640", "")  # tatweel
    if level in ("tashkeel", "letters"):
        text = re.sub(f"[{TASHKEEL}]", "", text)
    if level in ("letters",):
        text = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text)
        text = re.sub(r"\d", " ", text)
    text = text.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    text = text.replace("ى", "ي").replace("ة", "ه")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance, numpy DP."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = np.arange(len(b) + 1)
    for i, ca in enumerate(a, 1):
        cur = np.empty(len(b) + 1, dtype=np.int32)
        cur[0] = i
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return int(prev[-1])


def score(ref: str, hyp: str, level: str) -> dict:
    r, h = normalize(ref, level), normalize(hyp, level)
    d = edit_distance(r, h)
    rw, hw = r.split(), h.split()
    # word distance via the same DP on token lists
    if not rw and not hw:
        wd = 0
    else:
        prev = np.arange(len(hw) + 1)
        for i, ta in enumerate(rw, 1):
            cur = np.empty(len(hw) + 1, dtype=np.int32)
            cur[0] = i
            for j, tb in enumerate(hw, 1):
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ta != tb))
            prev = cur
        wd = int(prev[-1])
    return {
        "level": level,
        "ref_chars": len(r), "hyp_chars": len(h), "char_errors": d,
        "cer": round(d / len(r), 4) if r else None,
        "ref_words": len(rw), "hyp_words": len(hw), "word_errors": wd,
        "wer": round(wd / len(rw), 4) if rw else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("hyp")
    ap.add_argument("--level", default="tashkeel", choices=["raw", "tashkeel", "letters"])
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    ref = open(a.ref, encoding="utf-8").read()
    hyp = open(a.hyp, encoding="utf-8").read()
    out = score(ref, hyp, a.level)
    if a.json:
        print(json.dumps(out, ensure_ascii=False))
    else:
        print(f'{a.level}: CER {out["cer"]:.2%} ({out["char_errors"]}/{out["ref_chars"]} chars) · '
              f'WER {out["wer"]:.2%} ({out["word_errors"]}/{out["ref_words"]} words)')


if __name__ == "__main__":
    main()
