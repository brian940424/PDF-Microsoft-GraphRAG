"""Run the GraphRAG CLI with indexing repairs (B-25, B-28, F-87).

**Replies.** GraphRAG 3.2 appends the gleaning reply directly to the first reply. The first one ends with
``<|COMPLETE|>`` and no ``##``, so the records on both sides of that point become one: the last
record keeps the marker in its description (or loses its relationship strength) and the first
gleaned record is dropped. In the F-87 trial build this hit 542 of 681 passages and lost 143
entities. The marker is turned into a record delimiter before parsing; prompts, model calls and
cache keys stay the same.

**Entity types.** Entities are merged by title and type, but only the first row of a title is kept
at the end, so the descriptions and passages of its other types were lost (INTELLIGENT KEY as
COMPONENT and as SYSTEM). Every title gets its most frequent type before the merge.

**Spelling variants.** Names that differ only in spacing, brackets, hyphens or punctuation
(``JOINT CONNECTOR-M05`` and ``JOINT CONNECTOR M05``) are one entity under the most frequent
spelling, and relationship endpoints follow. Signs, decimals and number ranges stay distinct.

**Bare subsection titles.** ``DIAGNOSIS PROCEDURE`` was one entity for 23 manuals, linked to 958
others. A title without an object gets the one its passage's path names, as in ``P0443 EVAP
CANISTER PURGE VOLUME CONTROL SOLENOID VALVE DIAGNOSIS PROCEDURE``.

**Split passages.** A record over the chunk size is cut by tokens, and only the first piece kept
the heading path of `chunk_context`; the later ones lost the manual, engine and topic they belong
to. The path is repeated on them, which makes those pieces longer than the chunk size by the path.

``python -m automotive_graphrag.graphrag_index index --root ...`` takes the same arguments as
``python -m graphrag``.
"""

from __future__ import annotations

import re
from collections.abc import Callable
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


# Subsection titles every manual repeats; they name nothing without the part or code they belong to.
GENERIC_TITLES = frozenset((
    "ADJUSTMENT", "BASIC INSPECTION", "COMPONENT FUNCTION CHECK", "COMPONENT INSPECTION", "DESCRIPTION",
    "DIAGNOSIS AND REPAIR WORK FLOW", "DIAGNOSIS AND REPAIR WORKFLOW", "DIAGNOSIS DESCRIPTION",
    "DIAGNOSIS PROCEDURE", "DISASSEMBLY", "DISASSEMBLY AND ASSEMBLY", "DTC CONFIRMATION PROCEDURE",
    "DTC DETECTION LOGIC", "DTC LOGIC", "DTC/CIRCUIT DIAGNOSIS", "EXPLODED VIEW", "INSPECTION",
    "INSPECTION AFTER DISASSEMBLY", "INSPECTION AFTER INSTALLATION", "INSPECTION AFTER REMOVAL",
    "INSPECTION AND ADJUSTMENT", "INSTALLATION", "PERIODIC MAINTENANCE", "PREPARATION", "REFERENCE VALUE",
    "REMOVAL", "REMOVAL AND INSTALLATION", "SPECIAL REPAIR REQUIREMENT", "SYMPTOM DIAGNOSIS",
    "SYSTEM DESCRIPTION", "WIRING DIAGRAM", "WORK FLOW", "WORK PROCEDURE",
))
# Path parts that are no object either: chapters and the topics that only hold subtopics.
_NO_OBJECT = GENERIC_TITLES | {
    "COMPONENT PARTS", "CONTENTS", "ECU DIAGNOSIS INFORMATION", "PRECAUTION", "PRECAUTIONS",
    "SERVICE DATA AND SPECIFICATIONS (SDS)", "SYSTEM", "UNIT DISASSEMBLY AND ASSEMBLY", "UNIT REMOVAL AND INSTALLATION",
}
_ENGINE = re.compile(r"^[A-Z]{2,}\d{2}[A-Z]{2,}$")


def passage_object(path: str) -> str:
    """The part, system or code a passage's path names, or its manual when it names none."""
    manual, *parts = [part.strip().upper() for part in path.split(" > ")]
    # "DOOR ASSEMBLY : Removal and Installation" names its object itself.
    named = [part.split(" : ", 1)[0].strip() for part in parts if " : " in part]
    for part in (*reversed(named), *parts):
        if part not in _NO_OBJECT and " : " not in part and not _ENGINE.match(part):
            return part
    return manual.split(" [", 1)[0]


def patch_generic_titles() -> None:
    """Name bare subsection titles after the object of their passage; safe to call twice."""
    extractor = graph_extractor.GraphExtractor
    original = extractor.__call__
    if getattr(original, "names_objects", False):
        return

    async def call(self: Any, text: str, *args: Any, **kwargs: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
        entities, relationships = await original(self, text, *args, **kwargs)
        path = heading_path(text)
        if not path:
            return entities, relationships
        owner = passage_object(path)

        def name(title: str) -> str:
            return f"{owner} {title}" if title in GENERIC_TITLES else title

        return (
            entities.assign(title=entities["title"].map(name)),
            relationships.assign(source=relationships["source"].map(name), target=relationships["target"].map(name)),
        )

    call.names_objects = True
    extractor.__call__ = call


def name_key(title: str) -> str:
    """`title` without the spacing and punctuation that manuals vary; equal keys name one entity."""
    key = title.upper().replace("–", "-")
    # Two numbers never join: FUSE (1) 3 is not FUSE 13.
    key = re.sub(r"(?<=\d)[\s()\[\],:.]*[\s()\[\]][\s()\[\],:.]*(?=\d)", "#", key)
    # A hyphen between words or before a connector number; a sign such as ILL- or TEMP -40 stays.
    key = re.sub(r"(?<=[A-Z0-9)\]])\s*-\s*(?=[A-Z(\[])|(?<=[A-Z)\]])-(?=\d)", "", key)
    key = re.sub(r"(?<!\d)[.,:]|[.,:](?!\d)|[\s()\[\]\"]", "", key)
    return key if re.search(r"[A-Z0-9]", key) else title


def spelled_out(title: str) -> tuple[str, tuple[str, ...]] | None:
    """The abbreviation and the words of its full name when a title spells out both, in either order.

    ``BCM (BODY CONTROL MODULE)`` and ``BODY CONTROL MODULE (BCM)`` match letter by letter;
    ``ENGINE (VQ35DE)``, ``ILL (+)`` and ``CAN (L)`` are a part's variants, not full names.
    """
    title = title.upper()
    if match := re.fullmatch(r"([^()]+?)\s*\((.+)\)", title):
        if found := _expansion(match[1], match[2]):
            return found
    # Two letters in brackets are often a signal's name too: LD is a shield wire, not LEFT DISTANCE (LD).
    if match := re.fullmatch(r"(.+?)\s*\(([^()]+)\)", title):
        if len(re.sub(r"[^A-Z0-9]", "", match[2])) > 2:
            return _expansion(match[2], match[1])
    return None


def _expansion(abbreviation: str, full_name: str) -> tuple[str, tuple[str, ...]] | None:
    words = tuple(re.findall(r"[A-Z0-9]+", full_name))
    letters = re.sub(r"[^A-Z0-9]", "", abbreviation)
    initials = {
        "".join(word[0] for word in words),
        "".join(word[0] for word in words if word not in {"A", "AND", "FOR", "IN", "OF", "ON", "THE", "TO", "WITH"}),
    }
    return (abbreviation.strip(), words) if len(words) > 1 and len(letters) > 1 and letters in initials else None


def _merge_abbreviations(counts: pd.DataFrame, preferred: dict[str, str]) -> None:
    """Point ``BCM (BODY CONTROL MODULE)``, either part alone and the reverse order at one name in `preferred` (B-31)."""
    groups: dict[str, dict[tuple[str, ...], list[tuple[str, str, int]]]] = {}
    leading: set[tuple[str, ...]] = set()
    for title, count, key in zip(counts["title"], counts["count"], counts["key"]):
        if found := spelled_out(title):
            abbreviation, words = found
            letters = re.sub(r"[^A-Z0-9]", "", abbreviation)
            groups.setdefault(letters, {}).setdefault(words, []).append((name_key(abbreviation), key, count))
            if title.upper().startswith(abbreviation):
                leading.add(words)
    frequency = counts.groupby("key")["count"].sum()
    for letters, expansions in groups.items():
        # Two full names may be two things, so only one is what the bare abbreviation means: one that
        # follows the abbreviation as in "BCM (BODY CONTROL MODULE)", then the more frequent one.
        words = max(expansions, key=lambda item: (item in leading, sum(count for *_, count in expansions[item])))
        spellings = expansions[words]
        bare = {key for key, _, _ in spellings if key in preferred}
        spelled = {key for _, key, _ in spellings}
        # The chosen full name on its own is the same thing; a longer name such as "... CIRCUIT" is not.
        full_name = name_key(" ".join(words))
        if len(letters) > 2 and full_name in preferred:
            spelled.add(full_name)
        names = bare or spelled
        name = preferred[max(sorted(names), key=lambda key: frequency[key])]
        for key in bare | spelled:
            preferred[key] = name


def spelling_resolver(titles: pd.Series) -> Callable[[str], str]:
    """Map a name to the most frequent spelling among `titles`; an unknown name stays as it is.

    An abbreviation is one name with the titles that give both it and its full name, and with that full name.
    """
    counts = titles.value_counts(sort=False).rename_axis("title").reset_index(name="count")
    counts["key"] = counts["title"].map(name_key)
    counts = counts.sort_values("count", ascending=False, kind="stable")
    first = counts.drop_duplicates("key")
    preferred = dict(zip(first["key"], first["title"]))
    _merge_abbreviations(counts, preferred)
    return lambda title: preferred.get(name_key(title), title)


def patch_entity_merge() -> None:
    """Merge the entities of a title whatever types and spellings the passages gave it; safe to call twice."""
    original = extract_graph._merge_entities
    if getattr(original, "unifies_types", False):
        return

    original_relationships = extract_graph._merge_relationships
    resolve: Callable[[str], str] = str

    def merge_entities(entity_dfs: list[pd.DataFrame]) -> pd.DataFrame:
        nonlocal resolve
        entities = pd.concat(entity_dfs, ignore_index=True)
        resolve = spelling_resolver(entities["title"])
        return original([unify_entity_types(entities.assign(title=entities["title"].map(resolve)))])

    def merge_relationships(relationship_dfs: list[pd.DataFrame]) -> pd.DataFrame:
        # GraphRAG merges the entities first, so `resolve` knows their spellings.
        found = pd.concat(relationship_dfs, ignore_index=True)
        named = found.assign(source=found["source"].map(resolve), target=found["target"].map(resolve))
        joined = (named["source"] == named["target"]) & (found["source"] != found["target"])
        return original_relationships([named[~joined]])

    merge_entities.unifies_types = True
    extract_graph._merge_entities = merge_entities
    extract_graph._merge_relationships = merge_relationships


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
    patch_generic_titles()
    patch_entity_merge()
    patch_text_units()


def main() -> None:
    apply_patches()
    from graphrag.cli.main import app

    app(prog_name="graphrag")


if __name__ == "__main__":
    main()
