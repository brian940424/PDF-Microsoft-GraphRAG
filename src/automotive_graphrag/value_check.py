"""Check that the values and codes an answer states appear in its sources (F-84 method 5).

An answer can carry a value the manual pages do not hold: a wrong value from a graph
description (yanlin `WATER DRAIN PLUG (B)` says 6 N*m, the manual says 39.0 N*m), a value
read from the wrong passage, or a misread figure. This module only records; it never changes
the answer.

Checked items, taken from the answer without its citation markers:
- numbers followed by a unit (54 N*m, 490 kPa, 80.5-83.5 degC, 26 英吋), each end of a range;
- diagnostic trouble codes (B2562, C1A03, U1000);
- identifiers with a digit, such as connector-terminal numbers (M17-32), tool numbers
  (KV991J0070) and part codes.
Items the question already states (its own values and codes) are skipped.

Each item is looked for, in this order, in the passages the answer cites, in the PDF text layer
of the cited pages (read only when a cited passage lacks an item), and in the other passages of
the context. A number matches a number in the text with the same value (62 = 62.0); a code
matches as a whole word.

Limit: a value that is in the sources but belongs to another part, model or manual is "found".
yanlin Q4, five runs (462 items): every item was in the sources, 456 in the cited passages. The
wrong values seen there were of that kind, for example Q0006's 71 degC thermostat opening
temperature, which is the CVT fluid thermostat of TM p.213, not the engine thermostat.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VALUE_CHECK_VERSION = 1

_NUMBER = r"\d+(?:,\d{3})*(?:\.\d+)?"
_UNITS = (
    "N·m", "N-m", "N.m", "Nm", "kg-m", "kg·m", "kgf·m", "kgf-m", "ft-lb", "ft·lb", "in-lb", "in·lb",
    "kg/cm²", "kg/cm2", "kgf/cm²", "kgf/cm2", "kPa", "MPa", "psi", "bar", "mmHg", "inHg",
    "mV", "kV", "V", "mA", "A", "kΩ", "MΩ", "Ω", "ohm", "W", "Hz", "kHz", "MHz",
    "°C", "℃", "°F", "rpm", "r/min", "km/h", "mph", "ms", "sec", "min", "s", "h",
    "mm", "cm", "km", "m", "in", "inch", "ft", "mL", "ml", "L", "qt", "US qt", "Imp qt", "g", "kg", "lb", "oz", "%",
    "英吋", "吋", "公釐", "毫米", "公分", "公尺", "公里", "秒", "毫秒", "分鐘", "小時", "伏特", "安培", "度", "公升",
)
_UNIT = "|".join(re.escape(unit) for unit in sorted(_UNITS, key=len, reverse=True))
# "80.5–83.5°C", "80.5 至 83.5 °C", "54 N·m"; a unit must not run into a following letter.
_VALUE = re.compile(
    rf"(?<![\w.])({_NUMBER})(?:\s*(?:–|-|~|～|至|到|to)\s*({_NUMBER}))?\s*({_UNIT})(?![A-Za-z])"
)
_ANY_NUMBER = re.compile(rf"(?<![\d.]){_NUMBER}(?![\d])")
_DTC = re.compile(r"(?<![A-Za-z0-9])[BCPU][0-9][0-9A-F]{3}(?![A-Za-z0-9])")
# Identifiers with a digit: connector terminals (M17-32), tools (KV991J0070), part codes.
_IDENTIFIER = re.compile(r"(?<![A-Za-z0-9-])(?=[A-Z0-9-]*\d)[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*(?![A-Za-z0-9-])")
# Manual page references ("CO-35") name a page, not a value.
_PAGE_REFERENCE = re.compile(r"^[A-Z]{2,4}-\d{1,3}$")


@dataclass(frozen=True)
class Item:
    kind: str  # "value" or "code"
    text: str  # as written in the answer
    key: str  # normalized number or code


def _number_key(value: str) -> str:
    number = float(value.replace(",", ""))
    return f"{number:g}" if number != int(number) else str(int(number))


def answer_items(answer: str, question: str = "") -> list[Item]:
    """Values with units and codes in the answer that the question does not already state."""
    from .evaluation.source_scoring import strip_citations

    text = strip_citations(answer or "")
    question_numbers = {_number_key(number) for number in _ANY_NUMBER.findall(question or "")}
    question_codes = set(_DTC.findall(question or "")) | set(_IDENTIFIER.findall(question or ""))
    items: dict[tuple[str, str], Item] = {}
    for match in _VALUE.finditer(text):
        for number in (match.group(1), match.group(2)):
            if number is None:
                continue
            key = _number_key(number)
            if key not in question_numbers:
                items.setdefault(("value", key), Item("value", match.group(0).strip(), key))
    for code in [*_DTC.findall(text), *_IDENTIFIER.findall(text)]:
        if code in question_codes or _PAGE_REFERENCE.match(code) or len(code) < 3:
            continue
        items.setdefault(("code", code), Item("code", code, code))
    return list(items.values())


def text_keys(texts: Iterable[str]) -> tuple[set[str], set[str]]:
    """Normalized numbers and codes that appear in the texts."""
    numbers: set[str] = set()
    codes: set[str] = set()
    for text in texts:
        numbers.update(_number_key(number) for number in _ANY_NUMBER.findall(text or ""))
        codes.update(_DTC.findall(text or ""))
        codes.update(_IDENTIFIER.findall(text or ""))
    return numbers, codes


def _found(item: Item, keys: tuple[set[str], set[str]]) -> bool:
    numbers, codes = keys
    return item.key in (numbers if item.kind == "value" else codes)


def check_items(
    items: Sequence[Item], cited_texts: Sequence[str], page_texts: Sequence[str], context_texts: Sequence[str],
) -> dict[str, Any]:
    """Where each item was found: cited passages, cited pages, other context passages, or nowhere."""
    layers = (
        ("cited", text_keys(cited_texts)),
        ("cited_pages", text_keys(page_texts)),
        ("context", text_keys(context_texts)),
    )
    counts = {name: 0 for name, _ in layers}
    uncited: list[dict[str, str]] = []
    missing: list[dict[str, str]] = []
    for item in items:
        place = next((name for name, keys in layers if _found(item, keys)), None)
        if place is None:
            missing.append({"kind": item.kind, "text": item.text})
            continue
        counts[place] += 1
        if place == "context":
            uncited.append({"kind": item.kind, "text": item.text})
    return {
        "version": VALUE_CHECK_VERSION,
        "checked": len(items),
        "found_in_cited": counts["cited"],
        "found_on_cited_pages": counts["cited_pages"],
        "found_in_uncited_context": counts["context"],
        "not_found": missing,
        "uncited": uncited,
    }


def check_answer_values(
    question: str, answer: str, evidence: Sequence[Any], source_directory: Path | None = None,
) -> dict[str, Any]:
    """Check an answer against its evidence (`Evidence` items) and the PDFs in `source_directory`."""
    from .evaluation.source_scoring import cited_evidence

    items = answer_items(answer, question)
    if not items:
        return {}
    cited = list(cited_evidence(answer, evidence))
    cited_ids = {id(item) for item in cited}
    cited_texts = [str(getattr(item, "text", "") or "") for item in cited]
    page_texts: list[str] = []
    cited_keys = text_keys(cited_texts)
    if source_directory is not None and not all(_found(item, cited_keys) for item in items):
        page_texts = list(cited_page_texts(cited, source_directory).values())
    return check_items(
        items, cited_texts, page_texts,
        [str(getattr(item, "text", "") or "") for item in evidence if id(item) not in cited_ids],
    )


def cited_page_texts(cited: Iterable[Any], source_directory: Path) -> Mapping[tuple[str, int], str]:
    """Body text of every page the cited evidence covers, read from the PDF text layer."""
    from .variants import read_page_bodies

    pages: dict[str, set[int]] = {}
    for item in cited:
        document_id = str(getattr(item, "document_id", "") or "")
        item_pages = getattr(item, "pages", ()) or (getattr(item, "page", None),)
        pages.setdefault(document_id, set()).update(page for page in item_pages if isinstance(page, int))
    result: dict[tuple[str, int], str] = {}
    for document_id, numbers in pages.items():
        pdf = Path(source_directory) / document_id
        if not document_id or not pdf.is_file():
            continue
        try:
            bodies = read_page_bodies(pdf, sorted(numbers))
        except Exception:  # an unreadable PDF leaves only the passages to check against
            continue
        result.update({(document_id, page): text for page, text in bodies.items()})
    return result
