"""Running headers of manual pages, read from the PDF text layer (F-84 method 3, F-71).

Service manual pages print, above the body, the page's topic (``STEERING ANGLE SENSOR``,
``PRECAUTIONS``), its chapter (``< PRECAUTION >``) and its model or system variant
(``[QR25DE]``, ``[VDC/TCS/ABS]``). The Vision transcription drops these running headers, so
passage paths carried a previous page's topic (BRC p.127, F-71), chapter-start pages lost
``PRECAUTION`` and 80% of the passages on variant pages lost their variant (yanlin, 2026-12-17).

Positions measured on yanlin (55 manuals, 792 pt pages): topic at y = 0.026 of the page height
(bold, 13.4 pt), chapter at 0.049, variant at 0.045; the body starts at about 0.065. A table of
contents page has no running header and three or more dotted-leader lines ("Removal ....... 44").
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

HEADER_BOTTOM = 0.06
TOPIC_BOTTOM = 0.04
TOPIC_MIN_SIZE = 12.0
TOC_MIN_LEADER_LINES = 3
CACHE_FILE = "page_headers.json"
CACHE_VERSION = 1

_CHAPTER = re.compile(r"^<\s*(.+?)\s*>$")
_VARIANT = re.compile(r"^\[(.+)\]$")
_LEADER = re.compile(r"\.{6,}\s*\d+\s*$")


@dataclass(frozen=True)
class PageHeader:
    topic: str = ""
    chapter: str = ""
    variant: str = ""
    toc: bool = False


def read_pdf_headers(path: Path) -> dict[int, PageHeader]:
    """{1-based page: header} for every page of a PDF; pages without a text layer get an empty header."""
    import pymupdf

    from .variants import assign_variants

    raw: list[tuple[str, str, str, bool]] = []
    with pymupdf.open(path) as document:
        for page in document:
            rect = page.rect
            height = rect.height or 1.0
            topic: list[str] = []
            chapter = variant = ""
            leaders = sum(1 for line in page.get_text("text").splitlines() if _LEADER.search(line.strip()))
            band = pymupdf.Rect(rect.x0, rect.y0, rect.x1, rect.y0 + height * HEADER_BOTTOM)
            for block in page.get_text("dict", clip=band).get("blocks", []):
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        text = " ".join(str(span.get("text", "")).split())
                        top = span["bbox"][1] / height
                        if not text or top >= HEADER_BOTTOM:
                            continue
                        if match := _CHAPTER.match(text):
                            chapter = chapter or match.group(1)
                        elif match := _VARIANT.match(text):
                            variant = variant or match.group(1)
                        elif top < TOPIC_BOTTOM and "Bold" in str(span.get("font", "")) and span.get("size", 0) >= TOPIC_MIN_SIZE:
                            topic.append(text)
            raw.append((" ".join(topic), chapter, variant, leaders >= TOC_MIN_LEADER_LINES))
    # An untagged page inherits the variant within the same chapter, as variant selection does (F-58).
    variants = assign_variants((variant, chapter) for _, chapter, variant, _ in raw)
    return {
        number: PageHeader(topic, chapter, variants[number - 1], toc)
        for number, (topic, chapter, _, toc) in enumerate(raw, start=1)
    }


def project_page_headers(project_path: Path) -> dict[str, dict[int, PageHeader]]:
    """{PDF filename: {page: header}} for the project's PDFs, cached in ``processed`` by PDF stamps."""
    source_directory = Path(project_path) / "source"
    cache_path = Path(project_path) / "processed" / CACHE_FILE
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("version") != CACHE_VERSION:
            cached = {}
    except (OSError, json.JSONDecodeError):
        cached = {}
    documents: dict[str, dict] = {}
    changed = False
    for pdf in sorted(source_directory.glob("*.pdf")) if source_directory.is_dir() else []:
        stamp = f"{pdf.stat().st_size}-{pdf.stat().st_mtime_ns}"
        entry = cached.get("documents", {}).get(pdf.name)
        if not isinstance(entry, dict) or entry.get("stamp") != stamp:
            try:
                pages = {str(number): asdict(header) for number, header in read_pdf_headers(pdf).items()}
            except Exception:  # an unreadable PDF keeps the transcription's own headings
                pages = {}
            entry = {"stamp": stamp, "pages": pages}
            changed = True
        documents[pdf.name] = entry
    if changed or set(documents) != set(cached.get("documents", {})):
        from .variants import _atomic_json

        _atomic_json(cache_path, {"version": CACHE_VERSION, "documents": documents})
    return {
        name: {int(number): PageHeader(**value) for number, value in entry.get("pages", {}).items()}
        for name, entry in documents.items()
    }


PageHeaders = Mapping[str, Mapping[int, PageHeader]]
