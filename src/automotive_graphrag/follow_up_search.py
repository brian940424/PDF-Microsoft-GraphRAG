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
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .strategy_routing import StrategyDecision

FOLLOW_UP_VERSION = 1
MAX_FOLLOW_UP_QUERIES = 2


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


def merge_follow_up(
    result: Any, source_ids: list[str], extra_queries: list[str], capture: Mapping[str, Any],
    root: Path, text_units: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """Put the first search's passages before the follow-up's and add the hits of further queries.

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
    if extra_queries and store is not None and embedder is not None:
        limit = len(capture.get("results") or []) or 10
        try:
            for query in extra_queries:
                hits = store.similarity_search_by_vector(query_embedding=embedder(query), k=limit)
                found.extend(short_ids[str(hit.document.id)] for hit in hits if str(hit.document.id) in short_ids)
        except Exception as exc:  # a failed extra query must not lose the first one's passages
            report["error"] = str(exc)
    ordered = [key for key in dict.fromkeys([*source_ids, *found]) if key in texts]
    known = set(source_ids)
    merged = pd.DataFrame([{"id": key, "text": texts[key]} for key in ordered], columns=["id", "text"])
    records = {**result.context_records, "sources": merged}
    report["added_ids"] = [key for key in ordered if key not in known]
    return dataclasses.replace(
        result, context_chunks=merged.to_csv(index=False, escapechar="\\", sep="|"), context_records=records,
    ), report
