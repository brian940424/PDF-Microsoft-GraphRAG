"""Search once more for the part of a question that Basic could not answer (F-52 method 4).

Auto used to redo the whole question with Local and then DRIFT when Basic answered only a part.
Over the recorded Q4 v4 and Q5 v2 runs of SM3E-1L33U3-v2, 62 of 64 such Basic attempts lacked a
gold page, usually one or two, and DRIFT then cost about 900k tokens a question. A query written
for the missing part alone found every lacking page in its top 10 for 16 of 29 recorded cases; the
original query's top 20 did so for 8.

The follow-up is a second Basic search: its passages are appended to those of the first one and the
whole question is answered again. Off unless ``BASIC_FOLLOW_UP`` is set; when on, Auto also tries
Basic first and DRIFT last.
"""

from __future__ import annotations

import dataclasses
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .cross_references import (
    MAX_UNITS_PER_PAGE, _cosine, _locations, page_label_matches, referenced_pages,
)
from .evaluation.source_scoring import cited_text_unit_ids
from .strategy_routing import StrategyDecision

FOLLOW_UP_VERSION = 2
MAX_NAMED_PAGES = 3
_PAGE_NAME = re.compile(r"(?<![A-Za-z0-9])([A-Z]{2,4})-(\d{1,4})(?!\d)")


def follow_up_enabled() -> bool:
    return os.environ.get("BASIC_FOLLOW_UP", "").strip().lower() in {"1", "true", "yes", "on"}


def drift_last(decision: StrategyDecision) -> StrategyDecision:
    """Move DRIFT to the end of the order; Basic takes its place when DRIFT was the first choice."""
    order = decision.attempt_order
    others = [method for method in order if method != "drift"]
    if order[0] != "drift":
        return dataclasses.replace(decision, ranking=(*others, "drift"))
    ranking = ("basic", *(method for method in others if method != "basic"), "drift")
    reason = f"{decision.reason}（DRIFT 成本高，改為先用 Basic 並補搜缺少的部分）"
    return dataclasses.replace(decision, method="basic", reason=reason, ranking=ranking)


def named_page_units(
    answer: str, texts: Mapping[str, str], capture: Mapping[str, Any], root: Path, vectors: list[Any],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Full text-unit ids on the pages the first answer, or a passage it cites, points to.

    A partial answer often stops at "refer to EM-168"; that page is the missing part whatever its
    similarity (EM p.168 ranked 463rd for SM3E Q5 Q0071), so there is no margin. Pages the answer
    names come first, then those of cited passages, closest to the follow-up queries first.
    """
    from .variants import project_path_for_index_root

    locations = _locations(Path(root) / "output")
    units_by_page: dict[tuple[str, int], list[str]] = {}
    for unit, spanned in locations.items():
        for location in spanned:
            units_by_page.setdefault(location, []).append(unit)
    documents = {document for document, _ in units_by_page}
    store = capture["store"]

    def closeness(unit: str) -> float:
        try:
            vector = store.search_by_id(unit).vector
        except Exception:
            return 0.0
        return max((_cosine(query, vector) for query in vectors), default=0.0) if vector is not None else 0.0

    in_answer = [(f"{code}.pdf", int(number)) for code, number in _PAGE_NAME.findall(answer)]
    in_passages = referenced_pages((texts.get(key, "") for key in cited_text_unit_ids(answer)), documents)
    ranked = []
    for location in dict.fromkeys([*in_answer, *in_passages]):
        if location not in units_by_page:
            continue
        scored = sorted(((closeness(unit), unit) for unit in units_by_page[location]), reverse=True)
        ranked.append((location not in in_answer, -scored[0][0], location, [unit for _, unit in scored]))
    units: list[str] = []
    pages: list[dict[str, Any]] = []
    sources = project_path_for_index_root(Path(root)) / "source"
    for _, _, (document, page), page_units in sorted(ranked):
        if len(pages) == MAX_NAMED_PAGES:
            break
        if page_label_matches(sources / document, page, f"{Path(document).stem}-{page}"):
            units.extend(page_units[:MAX_UNITS_PER_PAGE])
            pages.append({"document_id": document, "page": page})
    return units, pages


def merge_follow_up(
    result: Any, source_ids: list[str], extra_queries: list[str], capture: Mapping[str, Any],
    root: Path, text_units: Any = None, answer: str = "",
) -> tuple[Any, dict[str, Any]]:
    """Put the first search's passages before the follow-up's; add further queries' hits and named pages.

    `source_ids` are the ids the answer cites (`human_readable_id`), as recorded in a Basic context.
    """
    import pandas as pd

    frame = result.context_records.get("sources") if isinstance(result.context_records, dict) else None
    if not isinstance(frame, pd.DataFrame) or not {"id", "text"}.issubset(frame.columns):
        return result, {}
    columns = ["id", "human_readable_id", "text"]
    if text_units is None:
        text_units = pd.read_parquet(Path(root) / "output" / "text_units.parquet", columns=columns)
    units = text_units[columns]
    texts = dict(zip(units["human_readable_id"].astype(str), units["text"].astype(str)))
    short_ids = dict(zip(units["id"].astype(str), units["human_readable_id"].astype(str)))

    found = list(frame["id"].astype(str))
    report: dict[str, Any] = {}
    store, embedder = capture.get("store"), capture.get("embedder")
    vectors = [capture["vector"]] if capture.get("vector") is not None else []
    if extra_queries and store is not None and embedder is not None:
        limit = len(capture.get("results") or []) or 10
        try:
            for query in extra_queries:
                vectors.append(embedder(query))
                hits = store.similarity_search_by_vector(query_embedding=vectors[-1], k=limit)
                found.extend(short_ids[str(hit.document.id)] for hit in hits if str(hit.document.id) in short_ids)
        except Exception as exc:  # a failed extra query must not lose the first one's passages
            report["error"] = str(exc)
    if answer and store is not None:
        try:
            units_named, pages = named_page_units(answer, texts, capture, root, vectors)
            found.extend(short_ids[unit] for unit in units_named if unit in short_ids)
            if pages:
                report["named_pages"] = pages
        except Exception as exc:  # reading references must not lose the retrieved passages
            report["named_pages_error"] = str(exc)
    ordered = [key for key in dict.fromkeys([*source_ids, *found]) if key in texts]
    known = set(source_ids)
    merged = pd.DataFrame([{"id": key, "text": texts[key]} for key in ordered], columns=["id", "text"])
    records = {**result.context_records, "sources": merged}
    report["added_ids"] = [key for key in ordered if key not in known]
    return dataclasses.replace(
        result, context_chunks=merged.to_csv(index=False, escapechar="\\", sep="|"), context_records=records,
    ), report
