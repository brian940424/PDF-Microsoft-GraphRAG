"""Run the GraphRAG CLI with three indexing repairs (B-25).

**Replies.** GraphRAG 3.2 appends the gleaning reply directly to the first reply. The first one ends with
``<|COMPLETE|>`` and no ``##``, so the records on both sides of that point become one: the last
record keeps the marker in its description (or loses its relationship strength) and the first
gleaned record is dropped. In the F-87 trial build this hit 542 of 681 passages and lost 143
entities. The marker is turned into a record delimiter before parsing; prompts, model calls and
cache keys stay the same.

**Entity types.** Entities are merged by title and type, but only the first row of a title is kept
at the end, so the descriptions and passages of its other types were lost (INTELLIGENT KEY as
COMPONENT and as SYSTEM). Every title gets its most frequent type before the merge.

**Split passages.** A record over the chunk size is cut by tokens, and only the first piece kept
the heading path of `chunk_context`; the later ones lost the manual, engine and topic they belong
to. The path is repeated on them, which makes those pieces longer than the chunk size by the path.

``python -m automotive_graphrag.graphrag_index index --root ...`` takes the same arguments as
``python -m graphrag``.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from graphrag.index.operations.extract_graph import extract_graph, graph_extractor
from graphrag.index.workflows import create_base_text_units


def separate_replies(result: str, record_delimiter: str = graph_extractor.RECORD_DELIMITER) -> str:
    """`result` with every completion marker replaced by a record delimiter."""
    return result.replace(graph_extractor.COMPLETION_DELIMITER, f"\n{record_delimiter}\n")


def patch_graph_extractor() -> None:
    """Make GraphRAG's extractor parse the replies of each pass separately; safe to call twice."""
    extractor = graph_extractor.GraphExtractor
    original = extractor._process_result
    if getattr(original, "separates_replies", False):
        return

    def process_result(self: Any, result: str, source_id: str, tuple_delimiter: str, record_delimiter: str) -> Any:
        return original(self, separate_replies(result, record_delimiter), source_id, tuple_delimiter, record_delimiter)

    process_result.separates_replies = True
    extractor._process_result = process_result


def unify_entity_types(entities: pd.DataFrame) -> pd.DataFrame:
    """`entities` with one type per title: the most frequent, or the first seen of equally frequent ones."""
    if entities.empty:
        return entities
    counts = entities.groupby(["title", "type"], sort=False).size().reset_index(name="count")
    counts = counts.sort_values("count", ascending=False, kind="stable").drop_duplicates("title")
    return entities.assign(type=entities["title"].map(counts.set_index("title")["type"]))


def patch_entity_merge() -> None:
    """Merge the entities of a title whatever types the passages gave it; safe to call twice."""
    original = extract_graph._merge_entities
    if getattr(original, "unifies_types", False):
        return

    def merge_entities(entity_dfs: list[pd.DataFrame]) -> pd.DataFrame:
        return original([unify_entity_types(pd.concat(entity_dfs, ignore_index=True))])

    merge_entities.unifies_types = True
    extract_graph._merge_entities = merge_entities


def heading_path(text: str) -> str:
    """The path line `chunk_context` put above a record's text, or an empty string."""
    first, _, rest = text.partition("\n")
    return first if " > " in first and rest.startswith("\n") else ""


def patch_text_units() -> None:
    """Repeat the heading path on every piece of a split record; safe to call twice."""
    original = create_base_text_units.chunk_document
    if getattr(original, "repeats_path", False):
        return

    def chunk_document(doc: dict[str, Any], *args: Any, **kwargs: Any) -> list[str]:
        chunks = original(doc, *args, **kwargs)
        path = heading_path(str(doc["text"]))
        if not path:
            return chunks
        return [*chunks[:1], *(f"{path}\n\n{chunk.lstrip()}" for chunk in chunks[1:])]

    chunk_document.repeats_path = True
    create_base_text_units.chunk_document = chunk_document


def apply_patches() -> None:
    patch_graph_extractor()
    patch_entity_merge()
    patch_text_units()


def main() -> None:
    apply_patches()
    from graphrag.cli.main import app

    app(prog_name="graphrag")


if __name__ == "__main__":
    main()
