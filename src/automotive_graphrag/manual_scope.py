"""Search each named manual and say where a passage is repeated (F-84 method 2).

yanlin Q4 Q0026 asks which of six named manuals (CCS, CHG, CO, DAS, DEF, DLK) list the SRS
power-tool warning. The warning is printed in 69 places, so Basic's top-k held it from only
three of the six manuals and the answer said the other three do not state it. F-59 adds the
other pages to the citations only after the answer, so the answer model never sees them.

Two steps, both for Basic:
- `add_named_manual_passages`: when the question names two or more manuals, the
  `PER_MANUAL` passages of each named manual closest to the retrieval vector join the context,
  so every named manual is represented (offline on Q0026: the warning page of all six manuals
  ranks first or second within its manual).
- `add_duplicate_notes`: a passage that holds a repeated passage (F-59 groups) gets an English
  note listing the other pages with the same text, in the named manuals or, without named
  manuals, in the other manuals already in the context (repeats inside one manual, such as a
  coolant caution printed on 14 CO pages, only add noise there).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

MANUAL_SCOPE_VERSION = 2
"""Part of the query cache key: cached answers from before F-84 method 2 are not reused (v2: DRIFT too)."""
MIN_NAMED_MANUALS = 2
"""Fewer named manuals are not searched one by one: a single code is often a word of the question
("REAR DEF" in Q0028 is the defogger, not the DEF manual), and Basic already searches all."""
PER_MANUAL = 2
MAX_CONTEXT_TOKENS = 12000
"""Basic's ``max_context_tokens`` (GraphRAG default); the added passages stay within it."""
GROUP_MATCH = 0.8
"""Share of a repeated passage's content words that must be in a context passage (yanlin: the
SRS warning groups score 0.93-1.0 in their passages, other groups on the same pages <= 0.4)."""
NOTE_LABEL_WORDS = 8


def manuals_to_search(question: str, manuals: Iterable[str]) -> list[str]:
    """Manual codes named in the question, when there are at least `MIN_NAMED_MANUALS` of them."""
    from .global_rewrite import named_manuals

    named = sorted(named_manuals(question, set(manuals)))
    return named if len(named) >= MIN_NAMED_MANUALS else []


def top_units_per_manual(
    query_vector: Any, unit_vectors: Mapping[str, Any], manual_by_unit: Mapping[str, str],
    manuals: Sequence[str], per_manual: int = PER_MANUAL,
) -> dict[str, list[str]]:
    """The `per_manual` units of each manual closest to the query vector (vectors are normalized)."""
    vector = np.asarray(query_vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if not norm:
        return {}
    vector = vector / norm
    wanted = set(manuals)
    scored: dict[str, list[tuple[float, str]]] = {manual: [] for manual in manuals}
    for unit, unit_vector in unit_vectors.items():
        manual = manual_by_unit.get(unit)
        if manual in wanted:
            scored[manual].append((float(np.asarray(unit_vector) @ vector), unit))
    return {manual: [unit for _, unit in sorted(items, reverse=True)[:per_manual]] for manual, items in scored.items()}


def add_named_manual_passages(
    result: Any, question: str, query_vector: Any, root: Path, text_units: Any = None,
    max_context_tokens: int = MAX_CONTEXT_TOKENS,
) -> tuple[Any, dict[str, Any]]:
    """Append the closest passages of every manual the question names to a GraphRAG Basic context."""
    import pandas as pd

    from .global_rewrite import unit_manuals
    from .global_sources import text_unit_vectors

    frame = result.context_records.get("sources") if isinstance(result.context_records, dict) else None
    if not isinstance(frame, pd.DataFrame) or not {"id", "text"}.issubset(frame.columns) or query_vector is None:
        return result, {}
    output = Path(root).resolve() / "output"
    manual_by_unit = unit_manuals(output)
    manuals = manuals_to_search(question, set(manual_by_unit.values()))
    if not manuals:
        return result, {}
    chosen = top_units_per_manual(query_vector, text_unit_vectors(output / "lancedb"), manual_by_unit, manuals)
    if text_units is None:
        text_units = pd.read_parquet(output / "text_units.parquet", columns=["id", "human_readable_id", "text", "n_tokens"])
    rows = {str(row["id"]): row for row in text_units.to_dict(orient="records")}
    tokens_by_short = {str(row["human_readable_id"]): _tokens(row) for row in rows.values()}
    present = [str(key) for key in frame["id"]]
    used = sum(tokens_by_short.get(key, len(str(text)) // 4) for key, text in zip(present, frame["text"]))
    known = set(present)
    added, report_added, skipped = [], [], []
    for manual in manuals:
        for unit in chosen.get(manual, []):
            row = rows.get(unit)
            if row is None:
                continue
            short = str(row["human_readable_id"])
            if short in known:
                report_added.append({"manual": manual, "id": short, "already_present": True})
                continue
            tokens = _tokens(row)
            if used + tokens > max_context_tokens:
                skipped.append(short)
                continue
            used += tokens
            known.add(short)
            added.append({"id": short, "text": str(row["text"])})
            report_added.append({"manual": manual, "id": short, "tokens": tokens})
    report: dict[str, Any] = {"manuals": manuals, "passages": report_added}
    if skipped:
        report["skipped_for_budget"] = skipped
    if not added:
        return result, report
    frame = pd.concat([frame, pd.DataFrame(added, columns=["id", "text"])], ignore_index=True)
    report["added_ids"] = [item["id"] for item in added]
    return _with_frame(result, frame), report


def _tokens(row: Mapping[str, Any]) -> int:
    value = row.get("n_tokens")
    return int(value) if value is not None and value == value else len(str(row.get("text", ""))) // 4


def _with_frame(result: Any, frame: Any) -> Any:
    records = {**result.context_records, "sources": frame}
    chunks = frame.to_csv(index=False, escapechar="\\", sep="|")
    return dataclasses.replace(result, context_chunks=chunks, context_records=records)


def format_locations(locations: Iterable[tuple[str, int]]) -> str:
    """"CCS p.2; CO p.3, p.27" in manual and page order."""
    pages: dict[str, list[int]] = {}
    for document_id, page in sorted(set(locations)):
        manual = document_id[:-4] if document_id.lower().endswith(".pdf") else document_id
        pages.setdefault(manual, []).append(page)
    return "; ".join(f"{manual} " + ", ".join(f"p.{page}" for page in numbers) for manual, numbers in pages.items())


def duplicate_note(
    document_id: str, pages: Sequence[int], text: str, groups: Sequence[Any], manuals: set[str],
    other_manuals_only: bool = False,
) -> tuple[str, list[tuple[str, int]]]:
    """The note for one passage and the locations it lists; ("", []) when it holds no repeated passage.

    `groups` are F-59 passage groups; only locations in `manuals` (codes) other than the
    passage's own pages are listed; with `other_manuals_only`, no pages of the passage's manual.
    """
    from .duplicate_passages import content_words

    words = content_words(text)
    own = {(document_id, page) for page in pages}
    lines, listed = [], []
    seen_sets: set[tuple[tuple[str, int], ...]] = set()
    for group in groups:
        if not own & set(group.locations):
            continue
        group_words = content_words(group.text)
        if not group_words or len(group_words & words) / len(group_words) < GROUP_MATCH:
            continue
        others = tuple(sorted(
            location for location in group.locations
            if location not in own and location[0][:-4] in manuals
            and not (other_manuals_only and location[0] == document_id)
        ))
        if not others or others in seen_sets:
            continue
        seen_sets.add(others)
        label = " ".join(group.text.split()[:NOTE_LABEL_WORDS])
        lines.append(f'[The passage starting "{label} ..." also appears verbatim in: {format_locations(others)}]')
        listed.extend(others)
    return "\n".join(lines), listed


def add_duplicate_notes(
    result: Any, question: str, root: Path, text_units: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """Note in each Basic source passage where its repeated passages also appear."""
    import pandas as pd

    from .adjacent_passages import _passages
    from .duplicate_passages import project_passage_groups
    from .global_rewrite import unit_manuals
    from .variants import project_path_for_index_root

    frame = result.context_records.get("sources") if isinstance(result.context_records, dict) else None
    if not isinstance(frame, pd.DataFrame) or frame.empty or not {"id", "text"}.issubset(frame.columns):
        return result, {}
    root = Path(root).resolve()
    output = root / "output"
    groups = project_passage_groups(project_path_for_index_root(root), output)
    if not groups:
        return result, {}
    passages = _passages(output, text_units)
    keys = [str(key) for key in frame["id"]]
    named = manuals_to_search(question, set(unit_manuals(output).values()))
    in_context = {passages[key].document_id[:-4] for key in keys if key in passages}
    manuals = set(named) if named else in_context
    texts, notes = [], []
    for key, text in zip(keys, frame["text"]):
        passage = passages.get(key)
        note, listed = (
            duplicate_note(passage.document_id, passage.pages, passage.text, groups, manuals, other_manuals_only=not named)
            if passage else ("", [])
        )
        if note:
            notes.append({"id": key, "locations": format_locations(listed)})
            text = f"{text}\n{note}"
        texts.append(text)
    if not notes:
        return result, {}
    frame = frame.copy()
    frame["text"] = texts
    return _with_frame(result, frame), {"scope": "named manuals" if named else "manuals in context", "notes": notes}
