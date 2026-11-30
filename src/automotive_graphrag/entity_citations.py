"""Add the source passages of entities an answer cites (F-72).

Local context holds entity descriptions next to the source passages, and the answer model
cites them as ``[Data: Entities (2624)]``. An entity description is an index-time LLM summary
of the passages it was extracted from (``text_unit_ids``), which are often not in the
retrieved Sources, so a sentence built on it pointed at no page, or only at the other pages
cited with it. SM3E Q0014: "the BCM receives vehicle speed from the ABS" cited entity 2624
and AV p.220; the fact is on BCS p.16–27, none of them retrieved.

For each cited entity, its passages are ranked by the share of the citing statement's content
words they contain, and the top ``UNITS_PER_ENTITY`` (plus passages tied with the last one, up
to ``MAX_UNITS_PER_ENTITY``) are added to the evidence, marked ``added_by="entity_citation"``.
Ties matter: the five ABS passages repeat the same CONSULT table row, so word overlap cannot
pick the one page that also lists VEH SPEED 2 (BCS p.22), and all of them are kept. No model
or embedding call is made.

Only entities listed in the query context are used, so a made-up entity number adds nothing.
A passage already retrieved but not cited is marked instead of added again, as in F-59.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .duplicate_passages import content_words
from .evaluation.source_scoring import _CITATION_BLOCK, cited_evidence

ADDED_BY = "entity_citation"
ENTITY_CITATION_VERSION = 1
"""Part of the query cache key: cached answers from before this step have no added evidence."""

UNITS_PER_ENTITY = 2
MAX_UNITS_PER_ENTITY = 5

_ENTITIES_GROUP = re.compile(r"\bEntities\s*\(([^)]*)\)", re.IGNORECASE)


def cited_entity_statements(answer: str) -> list[tuple[str, list[str]]]:
    """(statement, entity ids) for each citation that names entities.

    The statement is the text between the previous citation (or line start) and this one.
    """
    result: list[tuple[str, list[str]]] = []
    previous = 0
    for match in _CITATION_BLOCK.finditer(answer or ""):
        statement = answer[previous:match.start()].rsplit("\n", 1)[-1]
        previous = match.end()
        ids: list[str] = []
        for group in _ENTITIES_GROUP.findall(match.group(1)):
            for part in group.split(","):
                value = part.strip()
                if value.isdigit() and value not in ids:
                    ids.append(value)
        if ids:
            result.append((statement, ids))
    return result


def context_entity_ids(context: Mapping[str, Any] | None) -> set[str]:
    """Entity ids listed in a (possibly nested DRIFT) query context."""
    found: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, dict):
            entities = value.get("entities")
            if isinstance(entities, list):
                found.update(
                    str(item.get("id")) for item in entities
                    if isinstance(item, dict) and item.get("id") is not None and item.get("in_context") is not False
                )
            for key, nested in value.items():
                if key != "entities":
                    visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    visit(context or {})
    return found


def select_units(statement: str, unit_texts: Sequence[tuple[str, str]]) -> list[str]:
    """Passage ids most similar in wording to the statement, ties with the last one kept."""
    words = content_words(statement)
    scored = [
        (len(words & content_words(text)) / len(words) if words else 0.0, order, unit_id)
        for order, (unit_id, text) in enumerate(unit_texts)
    ]
    scored.sort(key=lambda item: (-item[0], item[1]))
    if len(scored) <= UNITS_PER_ENTITY:
        return [unit_id for _, _, unit_id in scored]
    cutoff = scored[UNITS_PER_ENTITY - 1][0]
    return [unit_id for score, _, unit_id in scored if score >= cutoff][:MAX_UNITS_PER_ENTITY]


def entity_units(entities: Any) -> dict[str, list[str]]:
    """Entity ``human_readable_id`` → linked text unit ids, from the entities table."""
    result: dict[str, list[str]] = {}
    if not {"human_readable_id", "text_unit_ids"}.issubset(getattr(entities, "columns", ())):
        return result
    for row in entities[["human_readable_id", "text_unit_ids"]].itertuples(index=False):
        ids = row.text_unit_ids
        result[str(row.human_readable_id)] = [str(value) for value in (ids if ids is not None else [])]
    return result


def with_entity_citations(
    projects: Any, project_id: str, answer: str, evidence: Sequence[Any], context: Mapping[str, Any] | None,
    entities: Any = None, text_units: Any = None,
) -> tuple[tuple[Any, ...], list[dict[str, Any]]]:
    """Append Evidence for the passages of entities the answer cites.

    Returns the evidence (original items first) and one record per added or marked passage.
    """
    statements = cited_entity_statements(answer)
    if not statements:
        return tuple(evidence), []
    allowed = context_entity_ids(context)
    statements = [(statement, [value for value in ids if value in allowed]) for statement, ids in statements]
    statements = [(statement, ids) for statement, ids in statements if ids]
    if not statements:
        return tuple(evidence), []

    import pandas as pd

    from .evidence import Evidence, section_path_with_variant
    from .source_metadata import SourceMetadataService
    from .variants import project_variants

    project_path = projects.path_for(project_id)
    output_directory = project_path / "graphrag" / "output"
    if entities is None:
        path = output_directory / "entities.parquet"
        if not path.is_file():
            return tuple(evidence), []
        entities = pd.read_parquet(path, columns=["human_readable_id", "text_unit_ids"])
    units_by_entity = entity_units(entities)
    metadata = {item.text_unit_id: item for item in SourceMetadataService(projects).load(project_id)}

    wanted: list[tuple[str, str]] = []  # (text unit id, entity id), first-seen order
    for statement, ids in statements:
        for entity_id in ids:
            candidates = [(unit, metadata[unit].text) for unit in units_by_entity.get(entity_id, []) if unit in metadata]
            for unit in select_units(statement, candidates):
                if unit not in {item for item, _ in wanted}:
                    wanted.append((unit, entity_id))
    if not wanted:
        return tuple(evidence), []

    result = list(evidence)
    cited_units = {getattr(item, "text_unit_id", "") for item in cited_evidence(answer, result)}
    position = {getattr(item, "text_unit_id", ""): index for index, item in enumerate(result)}
    records: list[dict[str, Any]] = []
    to_add: list[tuple[str, str]] = []
    for unit, entity_id in wanted:
        if unit in cited_units:
            continue
        index = position.get(unit)
        if index is not None and getattr(result[index], "source_type", "text_unit") == "text_unit":
            result[index] = dataclasses.replace(result[index], added_by=ADDED_BY)
            item = result[index]
            records.append({"entity": entity_id, "document_id": item.document_id, "page": item.page, "retrieved": True})
        elif index is None:
            to_add.append((unit, entity_id))
    if not to_add:
        return tuple(result), records

    if text_units is None:
        text_units = pd.read_parquet(output_directory / "text_units.parquet", columns=["id", "human_readable_id"])
    short_id = {
        str(row["id"]): str(row["human_readable_id"])
        for row in text_units[["id", "human_readable_id"]].to_dict(orient="records")
    }
    try:
        variants = project_variants(project_path, output_directory)
    except Exception:
        variants = {}
    for unit, entity_id in to_add:
        source = metadata[unit]
        variant = variants.get(source.document_id, {}).get(source.page, "")
        rank = len(result) + 1
        result.append(Evidence(
            evidence_id=f"E{rank}", rank=rank, context_id=short_id.get(unit, ""), text_unit_id=unit,
            chunk_id=source.chunk_id, section_id=source.section_id, section_name=source.section_name,
            document_id=source.document_id, page=source.page, block_id=source.block_id, text=source.text,
            section_path=section_path_with_variant(source.section_path, variant), variant=variant,
            added_by=ADDED_BY, pages=source.pages or (source.page,),
        ))
        records.append({"entity": entity_id, "document_id": source.document_id, "page": source.page, "retrieved": False})
    return tuple(result), records
