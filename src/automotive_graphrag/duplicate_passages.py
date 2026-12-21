"""Passages repeated on several pages or in several manuals (F-59).

Service manuals print the same caution (for example the SRS power-tool warning or the
CONSULT disconnect caution) in many sections and manuals. The answer model cites one or
two of them. Here every repeated passage is found from the PDF text layers; when an answer
sentence uses a repeated passage on a cited page, all other pages with that passage are
added to the citations by code, marked ``added_by="duplicate_passage"``.

Only manuals this query retrieved from are expanded: the SRS power-tool warning is printed in
about 50 manuals, and listing all of them for a question about six (SM3E Q4 Q0026: 51 pages)
added no gold page; limited to retrieved manuals the saved Q4/Q5 source scores were unchanged
and the most pages added to one answer fell from 51 to 7 (2026-12-21, replaces the 11-16
"list every occurrence" decision).

Pages of other variant chapters of a multi-variant manual (F-58) are not added: only the
variants the question named or, without a named variant, the first chapter that has the
passage. Scoring treats pages with the same page text as equivalent (`PageEquivalence`).

Answers are written in Traditional Chinese while the manuals are English, so an answer
sentence is matched to a passage by embedding similarity (`embedded_groups`), not by shared
words: a repeated passage held by a cited text unit counts as used when an answer sentence
reaches `ANSWER_SIMILARITY` cosine. Cross-language cosines are low and shift with wording, so a
passage scoring between `UNCERTAIN_SIMILARITY` and `ANSWER_SIMILARITY` is decided again on the
answer sentences translated into the manual's language (`TRANSLATED_SIMILARITY`); only those
answers cost a translation call. The English word overlap of `used_groups` is the fallback
when the embedding call fails.
"""

from __future__ import annotations

import dataclasses
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .evaluation.source_scoring import cited_evidence, strip_citations
from .variants import (
    BODY_BOTTOM,
    BODY_TOP,
    DUPLICATE_SIMILARITY,
    _atomic_json,
    _comparable,
    _trigrams,
    project_variants,
    read_page_bodies,
)

ADDED_BY = "duplicate_passage"
CACHE_FILE = "duplicate_passages.json"
# Text blocks shorter than this (normalized characters) are headings or labels, not passages.
PASSAGE_MIN_CHARS = 120
# Two blocks are the same passage when this share of the smaller block's word trigrams is in
# the other (containment, so a block merged with the next heading still matches). SM3E: the
# SRS power-tool warning ("three" vs "3", one block merged with a heading) scores 0.95.
PASSAGE_CONTAINMENT = 0.9
PASSAGE_SIZE_RATIO = 0.6
# An answer sentence uses a passage when this share of its content words appear in it.
# SM3E: sentences built on a passage score 0.82-1.0, other passages on the same page <= 0.58.
ANSWER_MATCH = 0.7
# A repeated passage is a candidate when this share of its word trigrams is in the cited text
# units on its pages (the units also carry Vision text and a heading path, hence below 0.9).
CITED_CONTAINMENT = 0.6
# An answer sentence uses a candidate passage at this embedding cosine or above. Calibrated on
# the saved SM3E-1L33U3-v2 answers of Q4 v4, Q5 and Q4 v2 (2026-12-21): all 28 pairs at
# >= 0.55 were sentences built on the passage; between 0.50 and 0.55 unrelated warnings of the
# same page appear (engine-oil burn warning 0.539); the SRS power-tool warning scores 0.56.
ANSWER_SIMILARITY = 0.55
# Below ANSWER_SIMILARITY but at least this, the sentences are translated and compared again;
# translated sentences use a passage at TRANSLATED_SIMILARITY. Calibrated on the same answers
# translated with gpt-6-luna at low effort: every pair the translation accepted scored >= 0.443
# untranslated; the highest unrelated pair translated was 0.659 (engine-oil burn warning),
# the SRS power-tool warning 0.79-0.84. Translating only this band translated 36% of answers.
UNCERTAIN_SIMILARITY = 0.44
TRANSLATED_SIMILARITY = 0.67
ANSWER_SENTENCE_MIN_CHARS = 8
GROUP_TEXT_CHARS = 6000
Embedder = Callable[[list[str]], Sequence[Sequence[float]]]
# Answer sentences -> the same sentences in the manual's language, or None when it fails.
Translator = Callable[[list[str]], "list[str] | None"]
_STOPWORDS = frozenset(
    "the and for with from that this when then than are was were not all any can may will must into "
    "onto each other only also have has had been use used using before after while which what does "
    "should would there their they them its you your".split()
)


@dataclass(frozen=True, slots=True)
class PassageGroup:
    locations: tuple[tuple[str, int], ...]
    text: str


def content_words(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z][a-z0-9]{2,}", text.lower()) if word not in _STOPWORDS}


def group_passages(blocks: Sequence[tuple[str, int, str]]) -> list[PassageGroup]:
    """Group (document, page, text) blocks that hold the same passage; only groups on 2+ pages."""
    items = []
    for document_id, page, text in blocks:
        normalized = _comparable(text, "")
        if len(normalized) >= PASSAGE_MIN_CHARS:
            items.append((document_id, page, text, _trigrams(normalized)))
    parent = list(range(len(items)))

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    order = sorted(range(len(items)), key=lambda index: len(items[index][3]))
    for position, first in enumerate(order):
        small = items[first][3]
        if not small:
            continue
        for second in order[position + 1:]:
            large = items[second][3]
            # Compare blocks of similar size only: a passage inside a much larger block is a
            # different passage with extra content, not a repeat.
            if len(small) < PASSAGE_SIZE_RATIO * len(large):
                break
            if items[first][:2] != items[second][:2] and len(small & large) / len(small) >= PASSAGE_CONTAINMENT:
                parent[root(first)] = root(second)
    members: dict[int, list[int]] = {}
    for index in range(len(items)):
        members.setdefault(root(index), []).append(index)
    groups = []
    for indexes in members.values():
        locations = tuple(sorted({items[index][:2] for index in indexes}))
        if len(locations) > 1:
            first = min(indexes, key=lambda index: items[index][:2])
            groups.append(PassageGroup(locations, items[first][2]))
    return sorted(groups, key=lambda group: group.locations)


def _pdf_blocks(path: Path) -> list[tuple[int, str]]:
    import pymupdf

    document = pymupdf.open(path)
    try:
        result = []
        for number, page in enumerate(document, start=1):
            rect = page.rect
            band = pymupdf.Rect(rect.x0, rect.y0 + rect.height * BODY_TOP, rect.x1, rect.y0 + rect.height * BODY_BOTTOM)
            result.extend((number, str(block[4])) for block in page.get_text("blocks", clip=band))
        return result
    finally:
        document.close()


def project_passage_groups(project_path: Path, output_directory: Path) -> list[PassageGroup]:
    """Repeated passages across the project's PDFs, cached in the index output by PDF stamps."""
    source_directory = project_path / "source"
    pdfs = sorted(source_directory.glob("*.pdf")) if source_directory.is_dir() else []
    stamps = {pdf.name: f"{pdf.stat().st_size}-{pdf.stat().st_mtime_ns}" for pdf in pdfs}
    cache_path = output_directory / CACHE_FILE
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("stamps") == stamps:
            return [PassageGroup(tuple((str(d), int(p)) for d, p in item["locations"]), str(item["text"]))
                    for item in cached.get("groups", [])]
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        pass
    blocks = []
    for pdf in pdfs:
        try:
            blocks.extend((pdf.name, page, text) for page, text in _pdf_blocks(pdf))
        except Exception:
            continue
    groups = group_passages(blocks)
    _atomic_json(cache_path, {
        "stamps": stamps,
        "groups": [{"locations": [list(location) for location in group.locations], "text": group.text} for group in groups],
    })
    return groups


def used_groups(answer: str, cited_pages: Iterable[tuple[str, int]], groups: Sequence[PassageGroup]) -> list[PassageGroup]:
    """Repeated passages on a cited page that an answer sentence is built on."""
    cited = set(cited_pages)
    sentences = [
        words for sentence in re.split(r"(?<=[.!?。])\s+|\n+", strip_citations(answer))
        if len(words := content_words(sentence)) >= 3
    ]
    result = []
    for group in groups:
        if not cited.intersection(group.locations):
            continue
        passage = content_words(group.text)
        if any(len(words & passage) / len(words) >= ANSWER_MATCH for words in sentences):
            result.append(group)
    return result


def evidence_pages(item: Any) -> set[tuple[str, int]]:
    """Every (document, page) an evidence item spans: a chunk may continue onto the next page."""
    pages = getattr(item, "pages", ()) or (getattr(item, "page", None),)
    return {(str(item.document_id), page) for page in pages if isinstance(page, int)}


def candidate_groups(cited: Sequence[Any], groups: Sequence[PassageGroup]) -> list[PassageGroup]:
    """Repeated passages that a cited text unit holds (trigram containment >= CITED_CONTAINMENT)."""
    result = []
    unit_trigrams: dict[int, set[str]] = {}
    for group in groups:
        locations = set(group.locations)
        units = [index for index, item in enumerate(cited) if evidence_pages(item) & locations]
        if not units:
            continue
        passage = _trigrams(_comparable(group.text, ""))
        if not passage:
            continue
        held: set[str] = set()
        for index in units:
            if index not in unit_trigrams:
                unit_trigrams[index] = _trigrams(_comparable(str(getattr(cited[index], "text", "") or ""), ""))
            held |= unit_trigrams[index]
        if len(passage & held) / len(passage) >= CITED_CONTAINMENT:
            result.append(group)
    return result


def answer_sentences(answer: str) -> list[str]:
    """Answer sentences, then their clauses split at semicolons and colons, without citations.

    A long sentence carrying two requirements or a lead-in ("兩項核心安全要求是：") dilutes the
    similarity to each passage (SM3E Q4 Q0026: 0.524 whole, 0.563 for the clause), while a
    clause alone can lose the context of the whole sentence (Q0015: 0.640 whole, 0.545
    clause); both are compared.
    """
    result: list[str] = []
    for sentence in re.split(r"(?<=[。！？.!?])\s*|\n+", strip_citations(answer)):
        sentence = sentence.strip()
        clauses = [part.strip() for part in re.split(r"(?<=[；;：])\s*|(?<=:)\s+", sentence)]
        for part in [sentence] + (clauses if len(clauses) > 1 else []):
            if len(part) >= ANSWER_SENTENCE_MIN_CHARS and part not in result:
                result.append(part)
    return result


def _unit_rows(vectors: Any) -> Any:
    import numpy as np

    vectors = np.asarray(vectors, dtype=float)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def embedded_groups(
    answer: str, candidates: Sequence[PassageGroup], embed: Embedder,
    translate: Translator | None = None, report: dict[str, Any] | None = None,
) -> list[PassageGroup]:
    """Candidates an answer sentence is built on, by embedding cosine.

    One embedding call for the sentences and candidates; when a candidate falls in the
    uncertain band and `translate` is given, one translation and one more embedding call.
    `report` receives "translated_sentences" or "translation_error".
    """
    sentences = answer_sentences(answer)
    if not sentences or not candidates:
        return []
    vectors = _unit_rows(embed(sentences + [group.text[:GROUP_TEXT_CHARS] for group in candidates]))
    passages = vectors[len(sentences):]
    best = (passages @ vectors[:len(sentences)].T).max(axis=1)
    used = [float(score) >= ANSWER_SIMILARITY for score in best]
    uncertain = [index for index, score in enumerate(best) if UNCERTAIN_SIMILARITY <= float(score) < ANSWER_SIMILARITY]
    if uncertain and translate is not None:
        translated = translate(sentences)
        if translated is None or len(translated) != len(sentences):
            if report is not None:
                report["translation_error"] = "翻譯失敗，邊界段落依原文相似度判斷"
        else:
            if report is not None:
                report["translated_sentences"] = len(sentences)
            translated_best = (passages[uncertain] @ _unit_rows(embed(list(translated))).T).max(axis=1)
            for index, score in zip(uncertain, translated_best):
                used[index] = float(score) >= TRANSLATED_SIMILARITY
    return [group for group, keep in zip(candidates, used) if keep]


def expansion_locations(
    groups: Sequence[PassageGroup], cited_pages: Iterable[tuple[str, int]],
    variants: Mapping[str, Mapping[int, str]], named: Mapping[str, Iterable[str]] | None = None,
) -> list[tuple[str, int]]:
    """Locations to add: every page of each group, limited to one variant chapter per F-58 rule."""
    cited = set(cited_pages)
    named_sets = {document: set(values) for document, values in (named or {}).items()}
    added: list[tuple[str, int]] = []
    for group in groups:
        by_document: dict[str, list[int]] = {}
        for document_id, page in group.locations:
            by_document.setdefault(document_id, []).append(page)
        for document_id, pages in by_document.items():
            tags = variants.get(document_id, {})
            if len(set(tags.values())) >= 2:
                allowed = named_sets.get(document_id)
                if allowed:
                    pages = [page for page in pages if tags.get(page) in allowed]
                else:
                    first = tags.get(min(pages), "")
                    pages = [page for page in pages if tags.get(page, "") == first]
            for page in sorted(pages):
                location = (document_id, page)
                if location not in cited and location not in added:
                    added.append(location)
    return added


def _translator_for(answer: str, graph_root: Path, text_units: Any, translate: Translator | None) -> Translator | None:
    """The translator to use for this answer, or None when answer and manuals share a script."""
    from .query_translation import document_language_sample, needs_rewrite

    script, excerpt = document_language_sample(graph_root, text_units if _has_text(text_units) else None)
    if not needs_rewrite(strip_citations(answer), script):
        return None
    if translate is not None:
        return translate
    import os

    from .connections import API_BASE_ENVIRONMENT_VARIABLE, API_KEY_ENVIRONMENT_VARIABLE
    from .strategy_routing import StrategyRouter

    base, key = os.environ.get(API_BASE_ENVIRONMENT_VARIABLE, ""), os.environ.get(API_KEY_ENVIRONMENT_VARIABLE)
    model = os.environ.get("GRAPHRAG_CHAT_MODEL", "")
    if not (base and key and model):
        return None
    router = StrategyRouter()
    return lambda sentences: router.translate_sentences(sentences, excerpt, model, base, key)[0]


def _has_text(text_units: Any) -> bool:
    return text_units is not None and "text" in getattr(text_units, "columns", ())


def with_duplicate_citations(
    projects: Any, project_id: str, answer: str, evidence: Sequence[Any], context: Mapping[str, Any] | None = None,
    text_units: Any = None, embed: Embedder | None = None, translate: Translator | None = None,
) -> tuple[tuple[Any, ...], list[dict[str, Any]]]:
    """Append Evidence for the other pages of repeated passages the answer used.

    A page already retrieved but not cited is marked instead of added again. Returns the
    evidence (original items first) and a record of each page whose citation was added; when
    the embedding call fails, the English word overlap is used and a ``match_error`` record
    is added. `embed` defaults to the index's text-unit embedding model. `translate` is used
    only when the answer and the manuals are in different scripts; without one, a translator
    on the configured chat model is built (its call is not added to any query's usage).
    A translation adds a ``translation`` record.
    """
    cited = [item for item in cited_evidence(answer, evidence) if isinstance(getattr(item, "page", None), int)]
    if not cited:
        return tuple(evidence), []
    project_path = projects.path_for(project_id)
    output_directory = project_path / "graphrag" / "output"
    groups = project_passage_groups(project_path, output_directory)
    cited_pages = set().union(*(evidence_pages(item) for item in cited))
    candidates = candidate_groups(cited, groups)
    records: list[dict[str, Any]] = []
    try:
        if embed is None and candidates:
            from .global_sources import config_embedder

            embed = config_embedder(project_path / "graphrag")
        if candidates:
            translate = _translator_for(answer, project_path / "graphrag", text_units, translate)
            report: dict[str, Any] = {}
            groups_used = embedded_groups(answer, candidates, embed, translate, report)
            if report:
                records.append({"translation": report})
        else:
            groups_used = []
    except Exception as exc:  # an embedding failure must not block the answer
        records.append({"match_error": str(exc)})
        groups_used = used_groups(answer, cited_pages, groups)
    if not groups_used:
        return tuple(evidence), records
    named = ((context or {}).get("variant_selection") or {}).get("named_variants") or {}
    variants = project_variants(project_path, output_directory)
    retrieved_documents = {
        str(item.document_id) for item in evidence if getattr(item, "source_type", "text_unit") == "text_unit"
    }
    locations = [
        location for location in expansion_locations(groups_used, cited_pages, variants, named)
        if location[0] in retrieved_documents
    ]
    if not locations:
        return tuple(evidence), records
    result = list(evidence)
    wanted = set(locations)
    for index, item in enumerate(result):
        matched = sorted(evidence_pages(item) & wanted)
        if matched and getattr(item, "source_type", "text_unit") == "text_unit":
            # Retrieved but not cited: the citation is added by code.
            result[index] = dataclasses.replace(item, added_by=ADDED_BY)
            wanted.difference_update(matched)
            records.extend({"document_id": document_id, "page": page, "retrieved": True} for document_id, page in matched)
    locations = [location for location in locations if location in wanted]
    if not locations:
        return tuple(result), records

    from .evidence import Evidence, section_path_with_variant
    from .source_metadata import SourceMetadataService

    import pandas as pd

    metadata_by_page: dict[tuple[str, int], list[Any]] = {}
    for item in SourceMetadataService(projects).load(project_id):
        metadata_by_page.setdefault((item.document_id, item.page), []).append(item)
    if text_units is None:
        text_units = pd.read_parquet(output_directory / "text_units.parquet", columns=["id", "human_readable_id"])
    else:
        text_units = text_units[["id", "human_readable_id"]]
    short_id = {str(row["id"]): str(row["human_readable_id"]) for row in text_units.to_dict(orient="records")}
    for document_id, page in locations:
        units = metadata_by_page.get((document_id, page))
        if not units:
            continue
        group = next(group for group in groups_used if (document_id, page) in group.locations)
        passage = content_words(group.text)
        unit = max(units, key=lambda item: len(content_words(item.text) & passage))
        variant = variants.get(document_id, {}).get(page, "")
        rank = len(result) + 1
        result.append(Evidence(
            evidence_id=f"E{rank}", rank=rank, context_id=short_id.get(unit.text_unit_id, ""),
            text_unit_id=unit.text_unit_id, chunk_id=unit.chunk_id, section_id=unit.section_id,
            section_name=unit.section_name, document_id=document_id, page=page, block_id=unit.block_id,
            text=unit.text, section_path=section_path_with_variant(unit.section_path, variant),
            variant=variant, added_by=ADDED_BY,
        ))
        records.append({"document_id": document_id, "page": page, "retrieved": False})
    return tuple(result), records


class PageEquivalence:
    """Pages of one document whose PDF text layers are the same (F-58 standard), for scoring."""

    def __init__(self, project_path: Path) -> None:
        self.source_directory = project_path / "source"
        self._trigrams: dict[tuple[str, int], set[str]] = {}

    def _page(self, document_id: str, page: int) -> set[str]:
        key = (document_id, page)
        if key not in self._trigrams:
            path = self.source_directory / document_id
            try:
                text = read_page_bodies(path, [page]).get(page, "") if path.is_file() else ""
            except Exception:
                text = ""
            self._trigrams[key] = _trigrams(_comparable(text, ""))
        return self._trigrams[key]

    def __call__(self, document_id: str, first: int, second: int) -> bool:
        if first == second:
            return True
        a, b = self._page(document_id, first), self._page(document_id, second)
        return bool(a and b) and len(a & b) / len(a | b) >= DUPLICATE_SIMILARITY

