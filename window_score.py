#!/usr/bin/env python3
"""Score hypothesis files against a reference using the best-matching line window.

Used where the hypothesis has a different line structure from the reference (a page
whose printed lines wrap differently, or an engine that merged/split lines): the
window of consecutive hypothesis lines closest to the reference is scored, so both
engines are measured against the same reference with the same method.

Usage:
  python3 window_score.py ref.txt tashkeel 4 label1=hyp1.txt label2=hyp2.txt
"""
import json
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from cer import score  # noqa: E402


def best_window(ref, hyp_path, n_ref_lines, level):
    lines = [l.rstrip() for l in open(hyp_path, encoding="utf-8").read().split("\n")]
    lines = [l for l in lines if l.strip()]
    best = None
    for size in (n_ref_lines, n_ref_lines + 1, n_ref_lines + 2, n_ref_lines + 3):
        for i in range(0, max(1, len(lines) - size + 1)):
            win = "\n".join(lines[i:i + size])
            s = score(ref, win, level)
            if best is None or (s["cer"] is not None and s["cer"] < best[0]["cer"]):
                best = (s, i, size)
    return best


if __name__ == "__main__":
    ref_path, level = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3])
    ref = open(ref_path, encoding="utf-8").read()
    out = {}
    for label, path in [a.split("=", 1) for a in sys.argv[4:]]:
        s, i, size = best_window(ref, path, n, level)
        s["window"] = {"start_line": i, "lines": size}
        out[label] = s
    print(json.dumps(out, ensure_ascii=False, indent=1))
