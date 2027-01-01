"""Run the GraphRAG CLI with a repaired extraction parser (B-25).

GraphRAG 3.2 appends the gleaning reply directly to the first reply. The first one ends with
``<|COMPLETE|>`` and no ``##``, so the records on both sides of that point become one: the last
record keeps the marker in its description (or loses its relationship strength) and the first
gleaned record is dropped. In the F-87 trial build this hit 542 of 681 passages and lost 143
entities. The marker is turned into a record delimiter before parsing; prompts, model calls and
cache keys stay the same.

``python -m automotive_graphrag.graphrag_index index --root ...`` takes the same arguments as
``python -m graphrag``.
"""

from __future__ import annotations

from typing import Any

from graphrag.index.operations.extract_graph import graph_extractor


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


def main() -> None:
    patch_graph_extractor()
    from graphrag.cli.main import app

    app(prog_name="graphrag")


if __name__ == "__main__":
    main()
