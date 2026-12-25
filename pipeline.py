#!/usr/bin/env python3
"""Arabic OCR pipeline: scanned pages -> corrected Arabic text -> RTL Word file with a verification layer.

Stages
  1. render : PDF pages -> PNG (pdftoppm, --dpi, default 300)
  2. layout : Waraqa book pipeline -> per-page line boxes, reading order, roles
  3. read   : Waraqa CTC line reader -> per-line text + per-character probabilities
              -> per-word confidence
  4. export : page .txt files, report.json, and a .docx with true RTL in which
              low-confidence words are marked (highlighted) instead of being
              presented as certain.

The verification layer is the point: the output never silently presents a
plausible-but-wrong word as if it were read with certainty.

Usage
  python3 pipeline.py --pdf book.pdf --pages 11-13 --out out_dir [--title "..."] [--dpi 300]
  python3 pipeline.py --images a.png b.png --out out_dir
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Confidence thresholds. Tuned on real pages (see report.json distributions).
WORD_FLAG = 0.80        # a word whose mean per-character peak probability is below this is marked
LINE_FLAG = 0.85        # a line whose mean confidence is below this is marked and listed
MIN_WORD_CHARS = 2      # single characters are noisy; only flag words of this length or longer

TASHKEEL = "\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed"


def render_pdf(pdf: Path, pages: str | None, out_dir: Path, dpi: int) -> list[Path]:
    """PDF pages -> PNG files, returned in page order."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["pdftoppm", "-r", str(dpi), "-png"]
    if pages:
        first, _, last = pages.partition("-")
        cmd += ["-f", first, "-l", (last or first)]
    cmd += [str(pdf), str(out_dir / "page")]
    subprocess.run(cmd, check=True)
    return sorted(out_dir.glob("page-*.png"))


class Reader:
    """Waraqa line reader with per-character probabilities captured from the CTC decode."""

    def __init__(self, version: str = "v1"):
        from waraqa import Waraqa

        self.model = Waraqa.from_hub(version)
        self._captured: list[tuple[str, list[float]]] = []
        original = self.model._decode

        def _decode(logprobs):
            visual, confidences = original(logprobs)
            self._captured.append((visual, confidences))
            return visual, confidences

        self.model._decode = _decode

    def read(self, image: Image.Image) -> tuple[str, str, list[float], float]:
        """-> (logical text, visual string, per-character probabilities, mean confidence)."""
        self._captured.clear()
        rec = self.model.recognize([image], crop=True, split=False)[0]
        visual, probs = self._captured[0] if self._captured else (rec.visual, [])
        return rec.text, visual, probs, rec.confidence


def word_confidences(text: str, visual: str, probs: list[float],
                     mean_conf: float) -> list[tuple[str, float]]:
    """Map per-character probabilities onto the words of the logical (reading-order) text.

    The reader decodes in visual (left-to-right) order; the logical string is its
    mirror, so the probabilities are reversed and then aligned to the logical text.
    Characters the alignment cannot place get the line's mean confidence.
    """
    if not probs or not visual:
        return [(w, mean_conf) for w in text.split()]
    rev = "".join(reversed(visual))
    rev_probs = list(reversed(probs))
    char_probs = [mean_conf] * len(text)
    sm = difflib.SequenceMatcher(None, rev, text, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                if i1 + k < len(rev_probs) and j1 + k < len(char_probs):
                    char_probs[j1 + k] = rev_probs[i1 + k]
        elif tag == "replace":
            n = min(i2 - i1, j2 - j1)
            for k in range(n):
                char_probs[j1 + k] = rev_probs[i1 + k]
    # aggregate per word
    out, pos = [], 0
    for word in text.split():
        idx = text.find(word, pos)
        if idx < 0:
            out.append((word, mean_conf))
            continue
        chars = text[idx:idx + len(word)]
        chunk = char_probs[idx:idx + len(word)]
        pos = idx + len(word)
        keep = [p for c, p in zip(chars, chunk) if not re.match(f"[{TASHKEEL}\\s]", c)]
        out.append((word, float(np.mean(keep)) if keep else mean_conf))
    return out


def page_lines(page) -> list[dict]:
    """Page -> ordered list of {box, text, role, start} using Waraqa's layout."""
    lines = page.in_order()
    return [
        {"box": list(ln.box), "text": ln.text, "role": str(getattr(ln.role, "value", ln.role)),
         "start": bool(ln.start), "reader": ln.reader}
        for ln in lines
    ]


def crop(page_image: Image.Image, box, pad: int = 4) -> Image.Image:
    w, h = page_image.size
    x0, y0, x1, y1 = box
    return page_image.crop((max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)))


def run(pdf: Path | None, images: list[Path], pages: str | None, out_dir: Path,
        title: str, dpi: int, version: str, keep_book_outputs: bool) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    render_dir = out_dir / "pages_png"
    if pdf is not None:
        page_images = render_pdf(pdf, pages, render_dir, dpi)
    else:
        render_dir.mkdir(parents=True, exist_ok=True)
        page_images = list(images)
    if not page_images:
        raise SystemExit("no page images")

    # 2. layout + baseline page text from the Waraqa book pipeline
    from waraqa.book import convert as book_convert

    book_dir = out_dir / "waraqa_book"
    result = book_convert(page_images, book_dir, page_breaks=True, workers=1)

    reader = Reader(version)
    report = {"title": title, "pages": [], "params": {"dpi": dpi, "reader": version,
              "word_flag": WORD_FLAG, "line_flag": LINE_FLAG}}
    docx_pages = []

    for page, image_path in zip(result.pages, page_images):
        image = Image.open(image_path).convert("L")
        rows = []
        for idx, ln in enumerate(page_lines(page)):
            text, visual, probs, conf = reader.read(crop(image, ln["box"]))
            words = word_confidences(text, visual, probs, conf)
            flagged = [w for w, c in words if c < WORD_FLAG and len(re.sub(f"[{TASHKEEL}]", "", w)) >= MIN_WORD_CHARS]
            rows.append({
                "i": idx, "box": ln["box"], "role": ln["role"], "start": ln["start"],
                "text": text, "conf": round(conf, 4),
                "words": [{"w": w, "c": round(c, 4)} for w, c in words],
                "flagged": flagged,
                "line_flagged": conf < LINE_FLAG,
            })
        page_text = "\n".join(r["text"] for r in rows)
        (out_dir / f"{Path(image_path).stem}.txt").write_text(page_text, encoding="utf-8")
        n_words = sum(len(r["words"]) for r in rows)
        n_flagged_words = sum(len(r["flagged"]) for r in rows)
        report["pages"].append({
            "image": Path(image_path).name, "page_name": page.name, "lines": len(rows),
            "words": n_words, "flagged_words": n_flagged_words,
            "flagged_lines": sum(1 for r in rows if r["line_flagged"]),
            "mean_conf": round(float(np.mean([r["conf"] for r in rows])) if rows else 0.0, 4),
            "rows": rows,
        })
        docx_pages.append((Path(image_path).stem.replace("page-", "").lstrip("0") or "1", rows))

    # 4. export
    from docx_builder import build_docx  # local module

    safe_title = re.sub(r"[^\w\u0600-\u06FF-]+", "_", title)[:60]
    docx_path = out_dir / (safe_title + "_OCR_تحقق.docx")
    build_docx(docx_path, title, docx_pages, report["params"])
    report["docx"] = str(docx_path)
    report["book_txt"] = str(result.text) if result.text else None
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    if not keep_book_outputs:
        for name in ("book.epub", "book.html", "book.md", "book.docx", "book.jsonl", "book.txt"):
            p = book_dir / name
            if p.exists():
                p.unlink()
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf")
    ap.add_argument("--images", nargs="*", default=[])
    ap.add_argument("--pages")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="OCR")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--reader", default="v1")
    ap.add_argument("--keep-book-outputs", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).parent))
    rep = run(Path(a.pdf) if a.pdf else None, [Path(p) for p in a.images], a.pages,
              Path(a.out), a.title, a.dpi, a.reader, a.keep_book_outputs)
    for p in rep["pages"]:
        print(f'{p["image"]}: lines={p["lines"]} words={p["words"]} '
              f'flagged_words={p["flagged_words"]} flagged_lines={p["flagged_lines"]} '
              f'mean_conf={p["mean_conf"]}')
    print("docx:", rep["docx"])


if __name__ == "__main__":
    main()
