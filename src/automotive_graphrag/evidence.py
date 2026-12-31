"""Resolve GraphRAG query context sources and reports to displayable evidence."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .evaluation.source_scoring import (
    citation_blocks, citation_markers, cited_evidence, cited_sources, replace_citations, strip_citations,
)
from .projects import ProjectError, ProjectStore
from .source_metadata import SourceMetadataService
from .variants import project_variants


@dataclass(frozen=True, slots=True)
class Evidence:
    evidence_id: str
    rank: int
    context_id: str
    text_unit_id: str
    chunk_id: str
    section_id: str
    section_name: str
    document_id: str
    page: int | None
    block_id: str
    text: str
    score: float | None = None
    source_type: str = "text_unit"
    section_path: str = ""
    variant: str = ""
    # Set when code, not retrieval, added the item: "duplicate_passage" (F-59) counts as cited.
    added_by: str = ""
    pages: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "pages", tuple(int(page) for page in self.pages))


ADDED_BY_LABELS = {
    "duplicate_passage": "程式補入：回答用到的段落在其他頁重複出現",
    "entity_citation": "程式補入：回答引用的實體出自此段（實體描述是建圖時的摘要，請核對原文）",
}


def added_by_line(added_by: object) -> str:
    """Markdown line telling the reader that code, not retrieval, added this evidence."""
    if not added_by:
        return ""
    return f"來源：{ADDED_BY_LABELS.get(str(added_by), f'程式補入（{added_by}）')}  \n"


def evidence_detail_markdown(item: dict[str, object], show_variant: bool = False, cited: bool = False) -> str:
    """Full text of one evidence for the portal and the admin query test: heading, a quoted note, the passage.

    The note gathers the section, the heading path from the text unit's first line, who added it and the ids;
    the passage is laid out by :func:`readable_evidence_body`. ``cited`` marks a passage the answer cites.
    """
    location = (
        ("社群報告涵蓋" if item.get("source_type") == "community_report" else "")
        + f"第 {'、'.join(str(page) for page in (item.get('pages') or [item['page']]))} 頁"
        if item.get("page") is not None
        else "GraphRAG 社群報告（無單一 PDF 頁碼）"
    )
    path, body = split_heading_path(
        str(item.get("text") or ""), str(item.get("section_path") or ""), str(item.get("section_id") or ""),
    )
    notes = [f"章節：{item['section_name']} (`{item['section_id']}`)"]
    if path:
        notes.append(f"路徑：{path}")
    if show_variant and item.get("variant"):
        notes.append(f"版本：{item['variant']}")
    if item.get("added_by"):
        notes.append(added_by_line(item.get("added_by")).rstrip())
    if item.get("chunk_id"):
        notes.append(f"Chunk：`{item['chunk_id']}`")
    if item.get("text_unit_id"):
        notes.append(f"Text Unit：`{str(item['text_unit_id'])[:8]}…`")
    return (
        f"### [{item['evidence_id']}] {item['document_id']} — {location}{'（引用段落）' if cited else ''}\n\n"
        + "  \n".join(f"> {note}" for note in notes)
        + f"\n\n{readable_evidence_body(body)}"
    )


def split_heading_path(text: str, section_path: str = "", section_id: str = "") -> tuple[str, str]:
    """Separate the heading path that indexing puts on a text unit's first line from its body.

    Returns ``("AV > WIRING DIAGRAM > ...", body)``, or ``("", text)`` when the text has no such line.
    """
    head, separator, body = text.partition("\n\n")
    path = head.strip()
    for label in ("> title：", "> title:", "title：", "title:"):
        if path.startswith(label):
            path = path[len(label):].strip()
            break
    if not separator or "\n" in path or " > " not in path:
        return "", text
    first = path.split(" > ", 1)[0].split(" [", 1)[0].strip().casefold()
    roots = {
        value.split(" > ", 1)[0].split(" [", 1)[0].strip().casefold()
        for value in (section_path, section_id) if value
    }
    if roots and first not in roots:
        return "", text
    return path, body.lstrip("\n")


_TOC_ENTRY = re.compile(r"^(?P<title>.*?)\s*\.{3,}\s*(?P<page>\d+)\s*$")


def readable_evidence_body(body: str) -> str:
    """Lay out a text unit for Markdown display: each source line on its own, tables kept whole.

    Indexing keeps PDF lines with single newlines, which Markdown folds into one paragraph.
    A table of contents (lines ending in dot leaders and a page number) becomes a two-column
    table, with entries the PDF wrapped over several lines joined back together.
    """
    lines = body.splitlines()
    if sum(1 for line in lines if _TOC_ENTRY.match(line.strip())) >= 3:
        return literal_symbols(_table_of_contents(lines))
    blocks: list[str] = []
    table: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|"):
            table.append(stripped)
            continue
        if table:
            blocks.append("\n".join(table))
            table = []
        if stripped:
            blocks.append(_literal_line(stripped))
    if table:
        blocks.append("\n".join(table))
    return literal_symbols("\n\n".join(blocks))


def _literal_line(line: str) -> str:
    """Keep a source line's leading ">" as text: manuals write flow steps as ">> GO TO 2.",
    which Markdown would otherwise turn into a quote block."""
    return "\\" + line if line.startswith(">") else line


def _table_of_contents(lines: list[str]) -> str:
    """Header lines first, then one row per entry; headings without a page number get a row of their own."""
    header: list[str] = []
    rows: list[tuple[str, str]] = []
    pending = ""
    pending_raw = ""

    def flush_pending() -> None:
        nonlocal pending
        if pending:
            rows.append((pending, ""))
            pending = ""

    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        entry = _TOC_ENTRY.match(stripped)
        if entry is None:
            if not rows and not pending and not _wraps(raw):
                header.append(stripped)
            elif pending and _wraps(pending_raw):
                pending = _join_wrapped(pending, stripped)
                pending_raw = raw
            else:
                flush_pending()
                pending, pending_raw = stripped, raw
            continue
        title = entry["title"].strip()
        if pending and _wraps(pending_raw):
            title = _join_wrapped(pending, title)
            pending = ""
        else:
            flush_pending()
        rows.append((title, entry["page"]))
    flush_pending()

    def cell(title: str) -> str:
        text = title.replace("|", "\\|")
        return f"**{text}**" if text.upper() == text and any(ch.isalpha() for ch in text) else text

    table = ["| 項目 | 頁 |", "|---|---|", *(f"| {cell(title)} | {page} |" for title, page in rows)]
    return "\n\n".join([*header, "\n".join(table)])


def _wraps(raw: str) -> bool:
    """A PDF line that continues on the next one: it ends in a space or a hyphenated word break."""
    return raw.endswith((" ", "\t")) or raw.rstrip().endswith("-")


def _join_wrapped(head: str, tail: str) -> str:
    head = head.rstrip()
    return head[:-1] + tail if head.endswith("-") else f"{head} {tail}"


# "[CHG P.3；DAS P.70、71]"; a bracket without " P.<digit>" is left alone.
PAGE_CITATION = re.compile(r"\s*\[[^\[\]]*? P\.\d[^\[\]]*\]")


def page_citation_label(marker: str, evidence: Sequence[object]) -> str:
    """One citation marker as manual pages, e.g. "[CHG P.3；DAS P.70、71]"; "" when nothing maps.

    Evidence code added (F-59/F-84 ``added_by``) belongs to no sentence and is left out here; the
    summary above the answer lists it.
    """
    own = [item for item in evidence if not getattr(item, "added_by", "")]
    pages_by_document: dict[str, list[int]] = {}
    for item in cited_evidence(marker, own):
        document = Path(str(getattr(item, "document_id", ""))).stem or str(getattr(item, "document_id", ""))
        pages = pages_by_document.setdefault(document, [])
        for page in getattr(item, "pages", ()) or (getattr(item, "page", None),):
            if isinstance(page, int) and page not in pages:
                pages.append(page)
    if not pages_by_document:
        return ""
    parts = [
        f"{document} P.{'、'.join(str(page) for page in sorted(pages))}" if pages else document
        for document, pages in pages_by_document.items()
    ]
    return f"[{'；'.join(parts)}]"


def answer_with_page_citations(answer: str, evidence: Sequence[object]) -> str:
    """Answer for display: each citation marker becomes the manual pages it cites (F-37 display).

    The stored answer keeps its markers; scoring, F-59 and evidence mapping read those.
    """
    return replace_citations(answer, lambda marker: page_citation_label(marker, evidence))


def streaming_answer_text(partial: str) -> str:
    """A partly generated answer without citation markers, dropping a marker still being written."""
    opening = partial.rfind("[")
    if opening > partial.rfind("]"):
        partial = partial[:opening]
    return strip_citations(partial)


# Code blocks and code spans are matched first so that their asterisks are left alone.
CODE_OR_BOLD = re.compile(
    r"(```.*?(?:```|\Z)|`[^`\n]*`)"
    r"|\*\*(?=[^\s*])([^\n]+?)(?<=[^\s*])\*\*"
    r"|(?<![\\*])\*(?!\*)(?=[^\s*])([^\n*]+?)(?<=[^\s*])\*(?!\*)",
    re.DOTALL,
)


def _is_punctuation(char: str) -> bool:
    return unicodedata.category(char)[0] in "PS"


def _is_letter(char: str) -> bool:
    return bool(char) and not char.isspace() and not _is_punctuation(char)


CODE = re.compile(r"(```.*?(?:```|\Z)|`[^`\n]*`)", re.DOTALL)
# "<START>" would be taken for an HTML tag and dropped; <br>, <sub> and <sup> stay as markup.
TAG_LIKE = re.compile(r"<(?!(?:br|sub|sup)\s*/?>|/(?:sub|sup)>)(?=[A-Za-z/!?])", re.IGNORECASE)
COMPARISON_LINE = re.compile(r"(?m)^([ \t]*)>(?=[ \t]*[\d=])")
INTRAWORD_STAR = re.compile(r"(?<=[0-9A-Za-z])(?<!\*)\*(?!\*)(?=[0-9A-Za-z])")
UNDERSCORE_BOLD = re.compile(r"(?<![A-Za-z0-9_\\])__(?=[^\s_])([^\n]*?[^\s_])__(?![A-Za-z0-9_])")
CITATION_LIKE_LINK = re.compile(r"\](?=\((?!https?://|mailto:|[/#]))")
NEGATIVE_TEMPERATURE = re.compile(r"(?m)^([ \t]*)-(?=[ \t]+\d[\d.]*[ \t]*[°℃])")
YEAR_LINE = re.compile(r"(?m)^([ \t]*\d{4,})\.(?=[ \t])")


def _underscore_bold(match: re.Match[str]) -> str:
    inner = match.group(1)
    if re.fullmatch(r"\w+", inner, re.ASCII):  # __init__: an identifier, keep it as written
        return f"\\_\\_{inner}\\_\\_"
    return f"**{inner}**"


def literal_symbols(text: str) -> str:
    """Keep manual notation from being read as Markdown or HTML, outside code.

    Two "~" in a paragraph strike through what is between them ("20~25 ... 0.1~0.3"), a tag-like
    "<START>" disappears, and a line starting "> 5 V" turns into a quote without its ">".
    """
    parts = CODE.split(text)
    for index in range(0, len(parts), 2):
        part = parts[index].replace("~", "～")
        part = TAG_LIKE.sub("&lt;", part)
        part = COMPARISON_LINE.sub(r"\1\\>", part)
        part = part.replace("$$", "\\$\\$")  # would open a formula
        part = INTRAWORD_STAR.sub(r"\\*", part)  # 2*3*4
        part = UNDERSCORE_BOLD.sub(_underscore_bold, part)
        part = CITATION_LIKE_LINK.sub(r"\\]", part)  # [BR P.34](前輪) is not a link
        part = NEGATIVE_TEMPERATURE.sub(r"\1\\-", part)  # "- 40°C" is not a list item
        parts[index] = YEAR_LINE.sub(r"\1\\.", part)
    return "".join(parts)


def renderable_markdown(text: str) -> str:
    """An answer as the Markdown component should receive it."""
    return renderable_bold(literal_symbols(text))


def renderable_bold(text: str) -> str:
    """Make ``**bold**`` next to CJK text render.

    CommonMark does not close "**扭力：**上" (punctuation inside, a letter outside), nor open the
    mirrored case, so the asterisks show on the page. A space outside the delimiter fixes both.
    """
    def spaced(match: re.Match[str]) -> str:
        inner = match.group(2) or match.group(3)
        if inner is None or "\n" in inner:
            return match.group(0)
        before = text[match.start() - 1] if match.start() else ""
        after = text[match.end():match.end() + 1]
        lead = " " if _is_punctuation(inner[0]) and _is_letter(before) else ""
        trail = " " if _is_punctuation(inner[-1]) and _is_letter(after) else ""
        return f"{lead}{match.group(0)}{trail}"

    return CODE_OR_BOLD.sub(spaced, text)


def answer_for_grading(shown: str, original: str | None) -> str:
    """The answer box text (maybe edited) with the page labels removed and the original citations kept.

    A box without page labels holds an answer pasted from elsewhere: it is graded as written.
    """
    if not PAGE_CITATION.search(shown or ""):
        return (shown or "").strip()
    text = PAGE_CITATION.sub("", shown or "").strip()
    markers = citation_markers(original or "")
    return f"{text} {' '.join(markers)}".strip() if markers else text


def citation_summary(answer: str, evidence: list[object]) -> str:
    """回答引用的來源：對應到的手冊頁碼，以及引用的證據編號（與下方表格的 Evidence ID 相同）。"""
    lines = []
    pages = [
        f"{item['document_name']} 第 {'、'.join(str(page) for page in item['pages'])} 頁"
        if item["pages"] else str(item["document_name"])
        for item in cited_sources(answer, evidence)
    ]
    if pages:
        lines.append(f"**引用頁碼：** {'；'.join(pages)}")
    cited = [str(item.evidence_id) for item in cited_evidence(answer, evidence)]
    if cited:
        lines.append(f"**引用證據：** {' '.join(f'`{evidence_id}`' for evidence_id in cited)}")
    else:
        # 引用對不到任何檢索到的段落時，保留原始標記供人工判讀
        blocks = [f"`[{block.strip()}]`" for block in citation_blocks(answer)]
        if blocks:
            lines.append(f"**引用標記：** {' '.join(blocks)}")
    return "  \n".join(lines)


EVIDENCE_COLUMNS = ["Evidence ID", "來源／文件", "頁碼"]
CITED_LABEL = "（引用段落）"


def evidence_table_rows(answer: str, evidence: list[object]) -> tuple[list[object], list[list[object]], set[str]]:
    """回答引用的證據排在最前，Evidence ID 後標（引用段落），其餘依檢索順序列在後面。

    回傳排序後的證據、表格列與被引用的 Evidence ID。
    """
    cited_ids = {item.evidence_id for item in cited_evidence(answer, evidence)}
    ordered = [item for item in evidence if item.evidence_id in cited_ids]
    ordered += [item for item in evidence if item.evidence_id not in cited_ids]
    rows = [
        [item.evidence_id + (CITED_LABEL if item.evidence_id in cited_ids else ""), item.document_id,
         evidence_page_label(item) or "—"]
        for item in ordered
    ]
    return ordered, rows, cited_ids


def evidence_id_from_row(row: object) -> str | None:
    """點選表格某一列時的 Evidence ID（第一欄去掉（引用段落））。"""
    if not isinstance(row, (list, tuple)) or not row:
        return None
    match = re.match(r"E\d+", str(row[0]))
    return match.group(0) if match else None


def evidence_page_label(evidence: Evidence) -> str | None:
    """Format one or multiple original PDF pages for compact evidence tables."""
    pages = sorted(set(evidence.pages or ((evidence.page,) if evidence.page is not None else ())))
    if not pages:
        return None
    if pages == list(range(pages[0], pages[-1] + 1)) and len(pages) > 1:
        return f"{pages[0]}–{pages[-1]}"
    return ", ".join(str(page) for page in pages)


def section_path_with_variant(section_path: str, variant: str) -> str:
    """Insert the manual variant after the document name: "AV > [NAVIGATION WITH BOSE] > ..."."""
    if not variant or f"[{variant}]" in section_path:
        return section_path
    document, separator, rest = section_path.partition(" > ")
    return f"{document} > [{variant}]" + (f" > {rest}" if separator else "")


class EvidenceService:
    def __init__(self, projects: ProjectStore, metadata: SourceMetadataService | None = None) -> None:
        self.projects = projects
        self.metadata = metadata or SourceMetadataService(projects)

    def from_context(
        self, project_id: str, context: dict[str, Any], text_units: pd.DataFrame | None = None,
    ) -> list[Evidence]:
        raw_sources = self.source_records(context)
        result: list[Evidence] = []
        seen: set[str] = set()
        if isinstance(raw_sources, list) and raw_sources:
            output = self.projects.path_for(project_id) / "graphrag" / "output"
            text_units_path = output / "text_units.parquet"
            if not text_units_path.is_file():
                raise ProjectError("找不到 GraphRAG text_units.parquet")
            if text_units is None:
                try:
                    text_units = pd.read_parquet(text_units_path, columns=["id", "human_readable_id"])
                except (KeyError, ValueError) as exc:
                    # A build killed midway can leave text_units.parquet without these columns.
                    raise ProjectError(
                        "索引輸出不完整（text_units.parquet 缺少 id／human_readable_id 欄位），請重新建圖"
                    ) from exc
            elif not {"id", "human_readable_id"}.issubset(text_units.columns):
                raise ProjectError("索引輸出不完整（text_units 缺少 id／human_readable_id 欄位），請重新建圖")
            else:
                text_units = text_units[["id", "human_readable_id"]]
            full_id_by_short_id = {
                str(row["human_readable_id"]): str(row["id"])
                for row in text_units.to_dict(orient="records")
            }
            metadata_by_text_unit = {item.text_unit_id: item for item in self.metadata.load(project_id)}
            variants = self._variants(project_id)

            for source in raw_sources:
                if not isinstance(source, dict) or source.get("in_context") is False:
                    continue
                context_id = str(source.get("id", ""))
                text_unit_id = full_id_by_short_id.get(context_id, context_id)
                source_metadata = metadata_by_text_unit.get(text_unit_id)
                if source_metadata is None or text_unit_id in seen:
                    continue
                seen.add(text_unit_id)
                # This is the UI display order only; GraphRAG does not provide a relevance score here.
                rank = len(result) + 1
                variant = variants.get(source_metadata.document_id, {}).get(source_metadata.page, "")
                result.append(
                    Evidence(
                        evidence_id=f"E{rank}",
                        rank=rank,
                        context_id=context_id,
                        text_unit_id=text_unit_id,
                        chunk_id=source_metadata.chunk_id,
                        section_id=source_metadata.section_id,
                        section_name=source_metadata.section_name,
                        document_id=source_metadata.document_id,
                        page=source_metadata.page,
                        block_id=source_metadata.block_id,
                        text=source_metadata.text,
                        section_path=section_path_with_variant(source_metadata.section_path, variant),
                        variant=variant,
                        pages=source_metadata.pages or (source_metadata.page,),
                    )
                )
        if result:
            return result

        # Global Search supplies community reports rather than source text units.
        # Preserve the exact report-level context without pretending it maps to a PDF page.
        raw_reports = context.get("reports", [])
        if not isinstance(raw_reports, list):
            return []
        for report in raw_reports:
            if not isinstance(report, dict) or report.get("in_context") is False:
                continue
            context_id = str(report.get("id") or report.get("human_readable_id") or "")
            text = str(report.get("summary") or report.get("content") or report.get("full_content") or "")
            if not context_id or not text or context_id in seen:
                continue
            seen.add(context_id)
            # This is the UI display order only; it is not a relevance rank.
            rank = len(result) + 1
            community = str(report.get("community") or "")
            title = str(report.get("title") or f"Community Report {context_id}")
            manual_pages = report.get("manual_pages")
            if isinstance(manual_pages, dict) and manual_pages:
                # F-70: one row per manual the cited report summarizes. Pages are every page of the
                # community's text units, so they locate the report but are not cited pages.
                for document_id, pages in manual_pages.items():
                    page_numbers = tuple(sorted({int(page) for page in pages or ()}))
                    rank = len(result) + 1
                    result.append(
                        Evidence(
                            evidence_id=f"E{rank}",
                            rank=rank,
                            context_id=context_id,
                            text_unit_id="",
                            chunk_id="",
                            section_id=community or context_id,
                            section_name=title,
                            document_id=str(document_id),
                            page=page_numbers[0] if page_numbers else None,
                            block_id="",
                            text=text,
                            source_type="community_report",
                            section_path=f"{document_id} > {title}",
                            pages=page_numbers,
                        )
                    )
                continue
            result.append(
                Evidence(
                    evidence_id=f"E{rank}",
                    rank=rank,
                    context_id=context_id,
                    text_unit_id="",
                    chunk_id="",
                    section_id=community,
                    section_name=title,
                    document_id="GraphRAG Community Report",
                    page=None,
                    block_id="",
                    text=text,
                    source_type="community_report",
                )
            )
        return result

    def _variants(self, project_id: str) -> dict[str, dict[int, str]]:
        """Variant tags by PDF and page; empty when the PDFs cannot be read."""
        project_path = self.projects.path_for(project_id)
        try:
            return project_variants(project_path, project_path / "graphrag" / "output")
        except Exception:
            return {}

    @staticmethod
    def source_records(context: dict[str, Any]) -> list[dict[str, Any]]:
        """Collect source text-unit rows from direct or nested DRIFT contexts."""
        records: list[dict[str, Any]] = []

        def visit(value: Any) -> None:
            if isinstance(value, dict):
                sources = value.get("sources")
                if isinstance(sources, list):
                    records.extend(item for item in sources if isinstance(item, dict))
                for key, nested in value.items():
                    if key != "sources":
                        visit(nested)
            elif isinstance(value, list):
                for nested in value:
                    visit(nested)

        visit(context)
        return records
