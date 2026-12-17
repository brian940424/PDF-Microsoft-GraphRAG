"""Add the passages that directly follow a retrieved Basic passage in the same section (F-84 method 1).

Service manuals split one procedure over consecutive passages and pages. In yanlin Q4 Q0023
Basic retrieved CO p.11-12 (1062) and p.37 (1094), the start of the two "DRAINING ENGINE
COOLANT" procedures, but not the passages right after them that hold the drain plug torques:
1063 (p.13, 54 / 9.8 N*m), 1095 (p.37, 12.3 N*m) and 1096 (p.38 torque table). The answer
said the data does not give them.

For every retrieved passage, the next passages in index order (`human_readable_id` + 1, + 2)
are added when each one
- belongs to the same manual,
- starts on the same page or the page after the previous passage ends, and
- carries a heading path (the first line, "CO > ... > System Inspection > DRAINING ENGINE
  COOLANT") in the same section: equal, a sibling under the same parent heading (DRAINING ->
  REFILLING ENGINE COOLANT), or a direct sub- or parent heading.
At most `MAX_FOLLOWING` passages follow one retrieved passage. Added passages are placed right
after the passage they continue and count against Basic's `max_context_tokens`; the first
following passage of every retrieved passage (in rank order) is added before any second one.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

ADJACENT_PASSAGES_VERSION = 1
"""Part of the query cache key: cached Basic answers from before F-84 method 1 are not reused."""
MAX_FOLLOWING = 2
MAX_CONTEXT_TOKENS = 12000
"""Basic's ``max_context_tokens`` (GraphRAG default); the added passages stay within it."""
PATH_SEPARATOR = " > "


@dataclasses.dataclass(frozen=True)
class Passage:
    key: str
    document_id: str
    pages: tuple[int, ...]
    path: tuple[str, ...]
    tokens: int
    text: str


def heading_path(text: str) -> tuple[str, ...]:
    """The heading path that opens a contextualized passage ("CO > ... > Heading"), or ()."""
    first, separator, _ = text.partition("\n\n")
    if not separator or "\n" in first or PATH_SEPARATOR not in first:
        return ()
    return tuple(part.strip() for part in first.split(PATH_SEPARATOR) if part.strip())


def same_section(left: tuple[str, ...], right: tuple[str, ...]) -> bool:
    """True when two heading paths are equal, siblings, or one is the direct parent of the other."""
    if len(left) < 2 or len(right) < 2:
        return False
    if left == right:
        return True
    if left[:-1] == right[:-1]:
        return len(left) > 2  # siblings directly under the manual code are different sections
    return left[:-1] == right or right[:-1] == left


def continues(previous: Passage, following: Passage) -> bool:
    """True when `following` continues `previous`: same manual, adjacent pages, same section."""
    if not previous.document_id or previous.document_id != following.document_id:
        return False
    if not previous.pages or not following.pages:
        return False
    if following.pages[0] - previous.pages[-1] not in (0, 1):
        return False
    return same_section(previous.path, following.path)


def select_following(
    retrieved: Iterable[str],
    passages: Mapping[str, Passage],
    next_key: Callable[[str], str | None],
    budget: int,
    max_following: int = MAX_FOLLOWING,
    exclude: Iterable[str] = (),
) -> tuple[dict[str, list[str]], list[dict[str, Any]]]:
    """Choose the passages to add after each retrieved one.

    `retrieved` is the retrieved keys in rank order, `next_key(key)` the key of the next passage
    in index order (or None), `budget` the tokens still free and `exclude` keys never to add
    (passages variant selection dropped); the chain stops at them. Returns the added keys per
    retrieved key, in reading order, and the report entries of the added passages.
    """
    order = list(retrieved)
    present = set(order)
    excluded = set(exclude)
    chains: dict[str, list[str]] = {key: [] for key in order}
    cursor = {key: key for key in order}
    open_keys = [key for key in order if key in passages]
    entries: list[dict[str, Any]] = []
    for depth in range(1, max_following + 1):
        still_open = []
        for key in open_keys:
            candidate = next_key(cursor[key])
            previous, following = passages.get(cursor[key]), passages.get(candidate) if candidate else None
            if previous is None or following is None or candidate in excluded or not continues(previous, following):
                continue
            cursor[key] = candidate
            still_open.append(key)
            if candidate in present:
                continue  # already in the context; the chain may still go on past it
            if following.tokens > budget:
                continue
            budget -= following.tokens
            present.add(candidate)
            chains[key].append(candidate)
            entries.append({
                "id": candidate, "after": key, "depth": depth, "document_id": following.document_id,
                "pages": list(following.pages), "tokens": following.tokens,
            })
        open_keys = still_open
    return chains, entries


def _passages(output_directory: Path, text_units: Any) -> dict[str, Passage]:
    import pandas as pd

    columns = ["id", "human_readable_id", "text", "n_tokens"]
    if text_units is None:
        text_units = pd.read_parquet(output_directory / "text_units.parquet", columns=columns)
    metadata: dict[str, dict[str, Any]] = {}
    for line in (output_directory / "source_metadata.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            metadata[str(item["text_unit_id"])] = item
    passages: dict[str, Passage] = {}
    has_tokens = "n_tokens" in text_units.columns
    for row in text_units[[column for column in columns if column in text_units.columns]].to_dict(orient="records"):
        item = metadata.get(str(row["id"]))
        if item is None:
            continue
        pages = item.get("pages") or ([item["page"]] if item.get("page") is not None else [])
        text = str(row["text"])
        tokens = int(row["n_tokens"]) if has_tokens and row.get("n_tokens") is not None else len(text) // 4
        key = str(row["human_readable_id"])
        passages[key] = Passage(
            key, str(item.get("document_id", "")), tuple(int(page) for page in pages), heading_path(text), tokens, text,
        )
    return passages


def _next_key(key: str) -> str | None:
    try:
        return str(int(key) + 1)
    except ValueError:
        return None


def _variant_catalog(root: Path) -> dict[str, dict[int, str]]:
    """{PDF filename: {page: variant}} when a manual has two or more variants, else {}."""
    from .variants import project_path_for_index_root, project_variants

    try:
        catalog = project_variants(project_path_for_index_root(root), (root / "output").resolve())
    except Exception:  # untagged passages still help the answer
        return {}
    return catalog if any(len(set(pages.values())) >= 2 for pages in catalog.values()) else {}


def _variant(catalog: Mapping[str, Mapping[int, str]], passage: Passage) -> str:
    return catalog.get(passage.document_id, {}).get(passage.pages[0], "") if passage.pages else ""


def add_following_passages(
    result: Any, root: Path, text_units: Any = None, exclude: Iterable[str] = (),
    named_variants: Mapping[str, Iterable[str]] | None = None,
    max_context_tokens: int = MAX_CONTEXT_TOKENS,
) -> tuple[Any, dict[str, Any]]:
    """Insert the passages that continue each kept passage into a GraphRAG Basic context.

    Runs after variant selection, so passages it swapped in are continued too; an added passage
    carries the variant tag of its page ("[QR25DE] ..."), as variant selection tags the others.
    `text_units` is the already loaded index table when the graph index cache supplies one and
    `exclude` the keys variant selection dropped. `named_variants` ({PDF filename: variants the
    question names}) keeps out passages of other variants of those manuals. Returns the (possibly unchanged) context result
    and a report for the query record.
    """
    import pandas as pd

    from .variants import with_variant_prefix

    frame = result.context_records.get("sources") if isinstance(result.context_records, dict) else None
    if not isinstance(frame, pd.DataFrame) or frame.empty or not {"id", "text"}.issubset(frame.columns):
        return result, {}
    passages = _passages(root / "output", text_units)
    keys = [str(key) for key in frame["id"]]
    used = sum(passages[key].tokens if key in passages else len(str(text)) // 4 for key, text in zip(keys, frame["text"]))
    catalog = _variant_catalog(root)
    named = {document: set(variants) for document, variants in (named_variants or {}).items() if variants}
    excluded = set(exclude) | {
        key for key, passage in passages.items()
        if passage.document_id in named and _variant(catalog, passage) not in named[passage.document_id]
    }
    chains, entries = select_following(keys, passages, _next_key, max(max_context_tokens - used, 0), exclude=excluded)
    if not entries:
        return result, {}
    rows = []
    for key, text in zip(keys, frame["text"]):
        rows.append({"id": key, "text": text})
        rows.extend(
            {"id": added, "text": with_variant_prefix(passages[added].text, _variant(catalog, passages[added]))}
            for added in chains.get(key, [])
        )
    frame = pd.DataFrame(rows, columns=["id", "text"])
    records = {**result.context_records, "sources": frame}
    chunks = frame.to_csv(index=False, escapechar="\\", sep="|")
    report = {"added": entries, "added_ids": [entry["id"] for entry in entries],
              "added_tokens": sum(entry["tokens"] for entry in entries)}
    return dataclasses.replace(result, context_chunks=chunks, context_records=records), report
