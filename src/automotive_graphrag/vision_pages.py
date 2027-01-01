"""Page lists for transcribing chosen pages again with Vision (B-30).

The wiring diagrams of the service manuals are printed sideways: the pixels themselves lie on
their side and the PDF carries no rotation, so nothing in the file tells which pages to turn. An
administrator supplies the pages instead, as a JSON file::

    {"rotate_clockwise_degrees": 90, "pages": {"WW.pdf": [27, 29], "ST.pdf": [12]}}

Other keys are ignored.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .projects import ProjectError

ROTATIONS = (0, 90, 180, 270)


@dataclass(frozen=True)
class PageList:
    pages: dict[str, tuple[int, ...]]
    rotate: int = 0

    @property
    def total(self) -> int:
        return sum(map(len, self.pages.values()))


@dataclass
class PageListResult:
    """What one run over a page list did; pages are {PDF filename: [page, ...]}."""

    completed: dict[str, list[int]] = field(default_factory=dict)
    # Pages that kept their previous text, with the reason.
    failed: dict[str, dict[int, str]] = field(default_factory=dict)
    # Completed pages whose manual correction was replaced and has to be checked again.
    replaced_edits: dict[str, list[int]] = field(default_factory=dict)
    skipped: int = 0
    remaining: int = 0
    abort_reason: str | None = None


def read_page_list(path: str | Path) -> PageList:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProjectError(f"無法讀取頁碼清單：{exc}") from exc
    return parse_page_list(value)


def parse_page_list(value: object) -> PageList:
    pages = value.get("pages") if isinstance(value, Mapping) else None
    if not isinstance(pages, Mapping) or not pages:
        raise ProjectError("頁碼清單缺少 pages（格式：{\"pages\": {\"WW.pdf\": [27, 29]}}）")
    rotate = value.get("rotate_clockwise_degrees", 0)
    if type(rotate) is not int or rotate not in ROTATIONS:
        raise ProjectError("頁碼清單的 rotate_clockwise_degrees 只能是 0、90、180 或 270")
    parsed: dict[str, tuple[int, ...]] = {}
    for filename, numbers in pages.items():
        if not isinstance(numbers, list) or not all(type(number) is int and number > 0 for number in numbers):
            raise ProjectError(f"頁碼清單中 {filename} 的頁碼必須是從 1 起算的整數")
        if numbers:
            parsed[str(filename)] = tuple(sorted(set(numbers)))
    if not parsed:
        raise ProjectError("頁碼清單沒有任何頁碼")
    return PageList(parsed, rotate)


def select_pages(page_list: PageList, text: str | None) -> PageList:
    """The part of `page_list` named by ``WW 27, 29; ST 12``; an empty text selects everything."""
    if not (text or "").strip():
        return page_list
    names = {Path(name).stem.casefold(): name for name in page_list.pages}
    selected: dict[str, set[int]] = {}
    for part in re.split(r"[;；\n]+", str(text)):
        if not part.strip():
            continue
        match = re.fullmatch(r"\s*([^\s:：]+?)(?:\.pdf)?\s*[:：\s]\s*(\d+(?:[\s,，、]+\d+)*)\s*", part, flags=re.IGNORECASE)
        if match is None:
            raise ProjectError(f"無法辨識「{part.strip()}」；請用「WW 27, 29; ST 12」的格式")
        name = names.get(match.group(1).casefold())
        numbers = {int(number) for number in re.findall(r"\d+", match.group(2))}
        outside = sorted(numbers - set(page_list.pages.get(name, ()))) if name else sorted(numbers)
        if outside:
            raise ProjectError(f"{match.group(1)} 第 {'、'.join(map(str, outside))} 頁不在清單內")
        selected.setdefault(name, set()).update(numbers)
    return PageList({name: tuple(sorted(numbers)) for name, numbers in selected.items()}, page_list.rotate)


def page_labels(pages: Mapping[str, object]) -> str:
    """``WW p.27、29；ST p.12``"""
    return "；".join(f"{Path(name).stem} p.{'、'.join(map(str, numbers))}" for name, numbers in pages.items() if numbers)
