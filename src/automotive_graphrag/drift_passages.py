"""F-84 methods 1 and 2 for the Local searches inside DRIFT.

Auto sends some Global-style questions to DRIFT (yanlin Q4 Q0027 three times out of four), and
DRIFT answers every follow-up question with GraphRAG Local search. Its source table is filled
to the text-unit budget (``local_search_max_data_tokens`` x ``local_search_text_unit_prop``,
12,000 x 0.9 by default), so nothing is appended as in Basic; the table is reordered within the
same budget, and the passages at its end that no longer fit drop out:

1. the `PER_MANUAL` passages of each manual the question names, closest to the follow-up
   question (method 2, when the question names two or more manuals);
2. the passages Local chose, in its order, each followed by the passages that continue it in
   the same section (method 1, `adjacent_passages`);
3. every passage holding a repeated passage carries the note of where it also appears
   (method 2, `manual_scope.duplicate_note`).

The patch is installed for one DRIFT query (`install_drift_passages`) and removed with
`reset_drift_passages`.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from .adjacent_passages import _next_key, _passages, select_following
from .manual_scope import PER_MANUAL, duplicate_note, manuals_to_search, top_units_per_manual

_PATCH_MARK = "_f84_drift_patch"


def install_drift_passages(question: str, root: Path, report: dict[str, Any], text_units: Any = None) -> None:
    """Patch Local's text-unit context for the follow-up searches of one DRIFT query.

    `question` is the DRIFT question (named manuals are read from it), `text_units` the already
    loaded index table when the graph index cache supplies one, and `report` collects what was
    added over all follow-up searches.
    """
    from graphrag.query.context_builder.source_context import build_text_unit_context as format_text_units
    from graphrag.query.structured_search.local_search.mixed_context import LocalSearchMixedContext

    from .duplicate_passages import project_passage_groups
    from .global_rewrite import unit_manuals
    from .global_sources import config_embedder, text_unit_vectors
    from .variants import project_path_for_index_root

    reset_drift_passages()
    root = Path(root).resolve()
    output = root / "output"
    if text_units is None and not (output / "text_units.parquet").is_file():
        return  # no index to read passages from; DRIFT runs unchanged
    passages = _passages(output, text_units)
    manual_by_unit = unit_manuals(output)
    named = manuals_to_search(question, set(manual_by_unit.values()))
    try:
        groups = project_passage_groups(project_path_for_index_root(root), output)
    except Exception as exc:  # notes are optional
        groups = []
        report["duplicate_groups_error"] = str(exc)
    vectors: dict[str, Any] = {}
    embedded: dict[str, Any] = {}
    stats = {"searches": 0, "following_ids": [], "named_ids": [], "notes": 0}
    report.update({"named_manuals": named, "per_manual": PER_MANUAL if named else 0})

    original_build = LocalSearchMixedContext.build_context
    original_units = LocalSearchMixedContext._build_text_unit_context

    def build_context(self: Any, query: str, *args: Any, **kwargs: Any) -> Any:
        self._f84_query = query
        return original_build(self, query, *args, **kwargs)

    def named_units(self: Any, query: str) -> list[str]:
        if not named or not query:
            return []
        if not vectors:
            vectors.update(text_unit_vectors(output / "lancedb"))
        if query not in embedded:
            embedded[query] = config_embedder(root)([query])[0]
        chosen = top_units_per_manual(embedded[query], vectors, manual_by_unit, named)
        return [unit for manual in named for unit in chosen.get(manual, [])]

    def build_text_unit_context(
        self: Any, selected_entities: list[Any], max_context_tokens: int = 8000,
        return_candidate_context: bool = False, column_delimiter: str = "|", context_name: str = "Sources",
    ) -> Any:
        context_text, context_data = original_units(
            self, selected_entities, max_context_tokens, return_candidate_context, column_delimiter, context_name,
        )
        frame = context_data.get(context_name.lower()) if isinstance(context_data, dict) else None
        if return_candidate_context or frame is None or frame.empty or "id" not in frame.columns:
            return context_text, context_data
        try:
            by_short = getattr(self, "_f84_units_by_short", None)
            if by_short is None:
                by_short = self._f84_units_by_short = {str(unit.short_id): unit for unit in self.text_units.values()}
            chosen = [str(key) for key in frame["id"]]
            front = []
            for unit in named_units(self, getattr(self, "_f84_query", "")):
                short = _short_of(self, unit)
                if short and short not in chosen and short not in front:
                    front.append(short)
            chains, _ = select_following(chosen, passages, _next_key, budget=10**9)
            order = list(front)
            for key in chosen:
                order.append(key)
                order.extend(added for added in chains.get(key, []) if added not in front)
            manuals = set(named) or {passages[key].document_id[:-4] for key in order if key in passages}
            units = []
            for key in dict.fromkeys(order):
                unit = by_short.get(key)
                if unit is None:
                    continue
                passage = passages.get(key)
                note = ""
                if passage is not None and groups:
                    note, _ = duplicate_note(
                        passage.document_id, passage.pages, passage.text, groups, manuals, other_manuals_only=not named,
                    )
                units.append(dataclasses.replace(unit, text=f"{unit.text}\n{note}") if note else unit)
            new_text, new_data = format_text_units(
                text_units=units, tokenizer=self.tokenizer, max_context_tokens=max_context_tokens,
                shuffle_data=False, context_name=context_name, column_delimiter=column_delimiter,
            )
        except Exception as exc:  # reordering must never block an answer
            report["error"] = str(exc)
            return context_text, context_data
        kept = {str(key) for key in new_data.get(context_name.lower(), frame)["id"]}
        stats["searches"] += 1
        stats["named_ids"].extend(key for key in front if key in kept)
        stats["following_ids"].extend(
            added for key in chosen for added in chains.get(key, []) if added in kept and added not in front
        )
        stats["dropped_ids"] = stats.get("dropped_ids", 0) + sum(key not in kept for key in chosen)
        stats["notes"] += sum(1 for unit in units if str(unit.short_id) in kept and unit.text != by_short[str(unit.short_id)].text)
        report.update({
            "searches": stats["searches"],
            "named_ids": sorted(set(stats["named_ids"]), key=_sort_key),
            "following_ids": sorted(set(stats["following_ids"]), key=_sort_key),
            "displaced_passages": stats["dropped_ids"],
            "notes": stats["notes"],
        })
        return str(new_text), new_data

    setattr(build_context, _PATCH_MARK, original_build)
    setattr(build_text_unit_context, _PATCH_MARK, original_units)
    LocalSearchMixedContext.build_context = build_context  # type: ignore[method-assign]
    LocalSearchMixedContext._build_text_unit_context = build_text_unit_context  # type: ignore[method-assign]


def _short_of(builder: Any, unit_id: str) -> str:
    unit = builder.text_units.get(unit_id)
    return str(unit.short_id) if unit is not None else ""


def _sort_key(key: str) -> tuple[int, str]:
    return (int(key), key) if key.isdigit() else (10**12, key)


def reset_drift_passages() -> None:
    """Remove the patch of `install_drift_passages`."""
    from graphrag.query.structured_search.local_search.mixed_context import LocalSearchMixedContext

    for name in ("build_context", "_build_text_unit_context"):
        current = getattr(LocalSearchMixedContext, name)
        original = getattr(current, _PATCH_MARK, None)
        if original is not None:
            setattr(LocalSearchMixedContext, name, original)


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    """The report with the passage lists shortened to counts beyond the first ids (query records stay small)."""
    result = dict(report)
    for key in ("named_ids", "following_ids"):
        ids = list(result.get(key, []))
        if len(ids) > 40:
            result[key] = ids[:40]
            result[f"{key}_total"] = len(ids)
    return result
