"""Extracts text from a PDF and renders its pages to PNG.

Needed because the Read tool cannot render PDFs in this environment
(no poppler). Formulas in the PDF text layer are often garbled, so check
them against the PNG page images.

Usage:
    .venv/Scripts/python src/pdf_extract.py literature/<file>.pdf .cache/pdf [dpi]

Output: <stem>.txt (text with "===== PAGE N =====" markers) and
<stem>_pNN.png for each page.
"""
import sys
from pathlib import Path

import pymupdf


def extract(pdf_path: Path, out_dir: Path, dpi: int = 150) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf_path)
    chunks = []
    for i, page in enumerate(doc, 1):
        chunks.append(f"\n===== PAGE {i} =====\n" + page.get_text())
        page.get_pixmap(dpi=dpi).save(out_dir / f"{pdf_path.stem}_p{i:02d}.png")
    (out_dir / f"{pdf_path.stem}.txt").write_text("".join(chunks), encoding="utf-8")
    print(f"{pdf_path.name}: {doc.page_count} сторінок -> {out_dir}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    extract(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 150)
