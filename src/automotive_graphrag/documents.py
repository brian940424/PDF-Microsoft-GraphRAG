"""PDF import and page-level preprocessing for GraphRAG input."""

from __future__ import annotations

import difflib
import json
import os
import shutil
import tempfile
import threading
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Protocol

import pymupdf

from .cancellation import JobStopped, raise_if_stopped
from .projects import ProjectError, ProjectStore, project_indexing_locked
from .sectioning import remove_leading_printed_page_number, section_identifier, split_into_sections
from .vision import (
    PageAnalyzer, VisionAbort, VisionSettings, analyze_page, detect_document_language, page_needs_vision, render_page,
    transcription_tokens,
)
from .vision_pages import PageList, PageListResult


class PdfPage(Protocol):
    rect: Any

    def get_text(self, option: str = "text", *, clip: Any = None) -> str: ...


class PdfDocument(Protocol):
    def __iter__(self) -> Iterator[PdfPage]: ...

    def __len__(self) -> int: ...

    def close(self) -> None: ...


MARGIN_OPTION_NAMES = (
    "header_ignore_percent",
    "footer_ignore_percent",
    "left_ignore_percent",
    "right_ignore_percent",
)


@dataclass(frozen=True, slots=True)
class IgnoredMargins:
    """Share of the page height (header/footer) and width (left/right) left out of extraction.

    Left and right margins drop side furniture such as the chapter index tabs that
    service manuals print along the outer page edge.
    """

    header: float = 0.0
    footer: float = 0.0
    left: float = 0.0
    right: float = 0.0

    @classmethod
    def from_options(cls, options: Mapping[str, object]) -> "IgnoredMargins":
        try:
            values = [float(options.get(name, 0) or 0) for name in MARGIN_OPTION_NAMES]
        except (TypeError, ValueError) as exc:
            raise ProjectError("頁首、頁尾與左右忽略比例必須是數字") from exc
        if any(not 0 <= value < 100 for value in values):
            raise ProjectError("頁首、頁尾與左右忽略比例必須介於 0%（含）與 100%（不含）")
        header, footer, left, right = values
        if header + footer >= 100:
            raise ProjectError("頁首與頁尾忽略比例合計必須小於 100%")
        if left + right >= 100:
            raise ProjectError("左右忽略比例合計必須小於 100%")
        return cls(header, footer, left, right)

    @property
    def is_empty(self) -> bool:
        return not (self.header or self.footer or self.left or self.right)

    def report_fields(self) -> dict[str, float]:
        return dict(zip(MARGIN_OPTION_NAMES, (self.header, self.footer, self.left, self.right)))

    def clip(self, page: PdfPage) -> pymupdf.Rect | None:
        """The page area left after the ignored margins, or None for the whole page."""
        if self.is_empty:
            return None
        try:
            rect = pymupdf.Rect(
                float(page.rect.x0), float(page.rect.y0), float(page.rect.x1), float(page.rect.y1),
            )
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError("無法取得 PDF 頁面大小以套用忽略比例") from exc
        return pymupdf.Rect(
            rect.x0 + rect.width * self.left / 100,
            rect.y0 + rect.height * self.header / 100,
            rect.x1 - rect.width * self.right / 100,
            rect.y1 - rect.height * self.footer / 100,
        )


@dataclass(frozen=True, slots=True)
class DocumentInfo:
    filename: str
    pages: int | None
    size_bytes: int
    status: str
    empty_pages: int = 0
    error_pages: int = 0
    error: str | None = None
    processed_at: str | None = None
    indexed: bool = False

    @property
    def preprocessed(self) -> bool:
        return self.processed_at is not None and self.status.startswith("PROCESSED")


# Called with (completed pages, total selected pages, current filename).
ProgressCallback = Callable[[int, int, str], None]

INDEXED_DOCUMENTS_FILE = "indexed_documents.json"
# {PDF filename: {page: text}} of pages transcribed again from a page list, as they were before.
PREVIOUS_TEXTS_FILE = "vision-rerun-previous.json"


@dataclass
class _VisionRun:
    """One PDF's pages sent to Vision again."""

    completed: list[int]
    errors: dict[int, str]
    replaced_edits: list[int]
    still_fallback: list[int]
    abort_reason: str | None = None
SECTIONING_FORMAT_VERSION = 2
# Manual page edits and review marks, kept across preprocessing runs.
PAGE_EDITS_FILE = "page_edits.json"
PAGE_RENDER_SCALE = 1.5


@dataclass(frozen=True, slots=True)
class MarginPreview:
    """One page rendered with its ignored margins shaded, for checking margin settings."""

    page: int
    pages: int
    image_png: bytes
    # Ignored band sizes in PDF points: header, footer, left, right.
    margin_points: tuple[float, float, float, float]
    # Text-layer lines that the margins remove from the page.
    removed_lines: tuple[str, ...]
    # The page's text layer with the margins applied, as preprocessing would read it.
    kept_text: str = ""


# Fill for the ignored margins in the preview, as RGB fractions, and its opacity.
MARGIN_PREVIEW_FILL = (0.86, 0.15, 0.15)
MARGIN_PREVIEW_OPACITY = 0.35
# 前台證據頁面上，標出證據文字的螢光筆顏色
EVIDENCE_HIGHLIGHT_FILL = (1.0, 0.85, 0.0)
EVIDENCE_HIGHLIGHT_OPACITY = 0.4
# 至少連續這麼多個字對上才標記，避免「WARNING:」這類單字在頁面其他處被誤標
EVIDENCE_HIGHLIGHT_MIN_WORDS = 3


@dataclass(frozen=True, slots=True)
class PageReview:
    page: int
    # "vision", "text", "fallback" (vision failed, text layer kept), "empty" or "error".
    source: str
    text: str
    reviewed: bool = False
    edited: bool = False
    # The extraction changed after the page was edited, so the edit may be outdated.
    source_changed: bool = False
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ProcessingReport:
    project_id: str
    documents: int
    pages: int
    successful_pages: int
    empty_pages: int
    error_pages: int
    documents_with_errors: int
    output: str
    completed_at: str
    vision_model: str | None = None
    vision_pages: int = 0
    vision_fallback_pages: int = 0
    vision_abort_reason: str | None = None
    # Tokens reported by the vision API for successfully transcribed pages;
    # `vision_usage_pages` counts the pages whose response included usage.
    vision_prompt_tokens: int = 0
    vision_completion_tokens: int = 0
    vision_usage_pages: int = 0
    edited_pages: int = 0
    stopped: bool = False
    completed_documents: tuple[str, ...] = ()
    unprocessed_documents: tuple[str, ...] = ()


VISION_USAGE_FIELDS = ("vision_prompt_tokens", "vision_completion_tokens", "vision_usage_pages")


def add_vision_usage(target: dict[str, Any], text: str) -> None:
    """Add one transcribed page's reported token usage to a report's vision usage fields."""
    prompt_tokens, completion_tokens = transcription_tokens(text)
    if prompt_tokens is None and completion_tokens is None:
        return
    for field in VISION_USAGE_FIELDS:
        target.setdefault(field, 0)
    target["vision_prompt_tokens"] += prompt_tokens or 0
    target["vision_completion_tokens"] += completion_tokens or 0
    target["vision_usage_pages"] += 1


class DocumentService:
    def __init__(
        self,
        projects: ProjectStore,
        reader_factory: Callable[[str | Path], PdfDocument] = pymupdf.open,
        page_analyzer: PageAnalyzer = analyze_page,
    ) -> None:
        self.projects = projects
        self.reader_factory = reader_factory
        self.page_analyzer = page_analyzer

    def import_pdfs(self, project_id: str, files: Iterable[str | Path]) -> list[DocumentInfo]:
        project = self.projects.get(project_id)
        sources = [Path(file) for file in files]
        if not sources:
            raise ProjectError("請至少選擇一份 PDF")
        for source in sources:
            if source.suffix.lower() != ".pdf":
                raise ProjectError(f"只允許匯入 PDF：{source.name}")
            if not source.is_file():
                raise ProjectError(f"找不到上傳檔案：{source.name}")

        source_directory = self.projects.path_for(project_id) / "source"
        for source in sources:
            self._atomic_copy(source, source_directory / source.name)
        # A replaced PDF must be preprocessed again; other PDFs keep their output.
        self._drop_processed_output(project_id, {source.name for source in sources})

        next_status = "STALE" if project.status in {"INDEXED", "STALE"} else "UPLOADED"
        self.projects.update_status(project_id, next_status)
        return self.list_documents(project_id)

    def list_documents(self, project_id: str) -> list[DocumentInfo]:
        source_directory = self.projects.path_for(project_id) / "source"
        report_by_name = self._document_reports(project_id)
        indexed_by_name = self.indexed_documents(project_id)
        documents: list[DocumentInfo] = []
        for path in sorted(source_directory.glob("*"), key=lambda item: item.name.casefold()):
            if not path.is_file() or path.suffix.lower() != ".pdf":
                continue
            previous = report_by_name.get(path.name, {})
            pages: int | None = previous.get("pages")
            status = previous.get("status", "UPLOADED")
            error = previous.get("error")
            processed_at = previous.get("processed_at") if status.startswith("PROCESSED") else None
            if pages is None:
                document: PdfDocument | None = None
                try:
                    document = self.reader_factory(path)
                    pages = len(document)
                except Exception as exc:
                    status = "ERROR"
                    error = str(exc)
                finally:
                    if document is not None:
                        self._close_document(document)
            documents.append(
                DocumentInfo(
                    filename=path.name,
                    pages=pages,
                    size_bytes=path.stat().st_size,
                    status=status,
                    empty_pages=previous.get("empty_pages", 0),
                    error_pages=previous.get("error_pages", 0),
                    error=error,
                    processed_at=processed_at,
                    indexed=processed_at is not None and indexed_by_name.get(path.name) == processed_at,
                )
            )
        return documents

    def indexed_documents(self, project_id: str) -> dict[str, str]:
        """Return filename -> processed_at of the documents in the last successful graph."""
        path = self.projects.path_for(project_id) / "graphrag" / INDEXED_DOCUMENTS_FILE
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            # Graphs built before this file existed: an INDEXED project covers its processed PDFs.
            if self.projects.get(project_id).status != "INDEXED":
                return {}
            return {
                name: item["processed_at"]
                for name, item in self._document_reports(project_id).items()
                if item.get("processed_at") and str(item.get("status", "")).startswith("PROCESSED")
            }
        except json.JSONDecodeError:
            return {}
        return value if isinstance(value, dict) else {}

    def list_documents_if_available(self, project_id: str | None) -> list[DocumentInfo]:
        """Return an empty list when a UI selection refers to a deleted project."""
        if not project_id:
            return []
        try:
            return self.list_documents(project_id)
        except ProjectError:
            return []

    def processing_options(self, project_id: str) -> dict[str, dict[str, object]]:
        report_by_name = self._document_reports(project_id)
        option_names = (
            *MARGIN_OPTION_NAMES,
            "start_page",
            "end_page",
        )
        return {
            filename: {name: value[name] for name in option_names if name in value}
            for filename, value in report_by_name.items()
        }

    def recover_interrupted_preprocessing(self) -> list[str]:
        """Restore PROCESSING projects left behind when the app process stopped mid-run.

        Preprocessing runs in a thread of the admin process, so at startup no run can
        still be alive. Output is written only when a run finishes, so the files on
        disk are those from before the run; derive the status from them.
        """
        recovered: list[str] = []
        for project in self.projects.list():
            if project.status != "PROCESSING":
                continue
            items = self.list_documents(project.project_id)
            if not items:
                status = "EMPTY"
            elif all(item.preprocessed and item.indexed for item in items):
                status = "INDEXED"
            elif any(item.indexed for item in items) or self.indexed_documents(project.project_id):
                status = "STALE"
            elif any(item.preprocessed for item in items):
                status = "READY"
            else:
                status = "UPLOADED"
            self.projects.update_status(project.project_id, status)
            recovered.append(project.project_id)
        return recovered

    def remove_pdf(self, project_id: str, filename: str) -> None:
        project_path = self.projects.path_for(project_id)
        if not filename or Path(filename).name != filename or Path(filename).suffix.lower() != ".pdf":
            raise ProjectError("PDF 檔名格式不正確")
        if project_indexing_locked(project_path):
            raise ProjectError("建圖工作執行中，無法移除 PDF")
        source = project_path / "source" / filename
        if not source.is_file():
            raise ProjectError(f"找不到 PDF：{filename}")

        source.unlink()
        records = self._drop_processed_output(project_id, {filename})
        (project_path / "graphrag" / "input" / "input.jsonl").unlink(missing_ok=True)
        if not self.projects.document_count(project_id):
            next_status = "EMPTY"
        elif (project_path / "graphrag" / "output").is_dir():
            next_status = "STALE"
        elif records:
            next_status = "READY"
        else:
            next_status = "UPLOADED"
        self.projects.update_status(project_id, next_status)

    def preprocess(
        self,
        project_id: str,
        options_by_filename: Mapping[str, Mapping[str, object]] | None = None,
        filenames: Iterable[str] | None = None,
        progress_callback: ProgressCallback | None = None,
        vision: VisionSettings | None = None,
        stop_event: threading.Event | None = None,
    ) -> ProcessingReport:
        """Preprocess all PDFs, or only `filenames` while keeping other PDFs' previous output.

        With `vision`, pages selected by its scope are transcribed by the vision
        model; a page whose transcription fails keeps its PDF text layer.

        Setting `stop_event` stops before the next page (no new Vision requests; requests already
        sent finish). PDFs finished by then are saved; the PDF in progress and the rest keep their
        previous preprocessing output, and the report lists them as unprocessed.
        """
        project = self.projects.get(project_id)
        project_path = self.projects.path_for(project_id)
        all_sources = sorted((project_path / "source").glob("*.pdf"), key=lambda item: item.name.casefold())
        if not all_sources:
            raise ProjectError("專案中沒有可處理的 PDF")
        source_names = {source.name for source in all_sources}
        unknown_options = set(options_by_filename or {}) - source_names
        if unknown_options:
            raise ProjectError(f"前處理設定含有不存在的 PDF：{', '.join(sorted(unknown_options))}")
        selected_names = set(filenames) if filenames is not None else source_names
        unknown_selection = selected_names - source_names
        if unknown_selection:
            raise ProjectError(f"找不到要前處理的 PDF：{', '.join(sorted(unknown_selection))}")
        if not selected_names:
            raise ProjectError("請至少選擇一份要前處理的 PDF")
        sources = [source for source in all_sources if source.name in selected_names]

        self.projects.update_status(project_id, "PROCESSING")
        processed_directory = project_path / "processed"
        previous_reports = self._document_reports(project_id)
        records: list[dict[str, Any]] = []
        document_reports: list[dict[str, Any]] = []
        totals = {
            "pages": 0, "successful_pages": 0, "empty_pages": 0, "error_pages": 0,
            "vision_pages": 0, "vision_fallback_pages": 0, "edited_pages": 0,
            "vision_prompt_tokens": 0, "vision_completion_tokens": 0, "vision_usage_pages": 0,
        }
        all_edits = self._read_edits(project_id)
        progress = _PageProgress(
            progress_callback,
            {source.name: self._page_estimate(source, previous_reports, options_by_filename) for source in sources},
        )

        stopped = False
        try:
            for source in sources:
                # A PDF stopped half-way is rolled back, so its previous output stays untouched.
                record_count = len(records)
                totals_before = dict(totals)
                document_edits = json.loads(json.dumps(all_edits.get(source.name, {})))
                try:
                    raise_if_stopped(stop_event)
                    document_report = self._process_document(
                        project_id,
                        source,
                        records,
                        totals,
                        (options_by_filename or {}).get(source.name, {}),
                        progress,
                        vision,
                        document_edits,
                        stop_event,
                    )
                except JobStopped:
                    del records[record_count:]
                    totals.clear()
                    totals.update(totals_before)
                    stopped = True
                    break
                all_edits[source.name] = document_edits
                document_reports.append(document_report)
            completed_names = {item["filename"] for item in document_reports}
            unprocessed = tuple(source.name for source in sources if source.name not in completed_names)
            if stopped and not document_reports:
                self.projects.update_status(project_id, project.status)
                return ProcessingReport(
                    project_id=project_id, documents=0, pages=0, successful_pages=0, empty_pages=0,
                    error_pages=0, documents_with_errors=0, output="input.jsonl",
                    completed_at=datetime.now(timezone.utc).isoformat(),
                    vision_model=vision.model if vision else None,
                    stopped=True, unprocessed_documents=unprocessed,
                )
            kept_names = source_names - completed_names
            kept_records = [
                record
                for record in self._read_jsonl(processed_directory / "input.jsonl")
                if record.get("document_id") in kept_names
            ]
            completed_at = datetime.now(timezone.utc).isoformat()
            for document_report in document_reports:
                document_report["processed_at"] = completed_at
            reports_by_name = {
                name: item for name, item in previous_reports.items() if name in kept_names
            }
            reports_by_name.update((item["filename"], item) for item in document_reports)
            report = ProcessingReport(
                project_id=project_id,
                documents=len(document_reports),
                stopped=stopped,
                completed_documents=tuple(item["filename"] for item in document_reports),
                unprocessed_documents=unprocessed,
                documents_with_errors=sum(1 for item in document_reports if item["error"] or item["error_pages"]),
                output="input.jsonl",
                completed_at=completed_at,
                vision_model=vision.model if vision else None,
                vision_abort_reason=next(
                    (item["vision_abort_reason"] for item in document_reports if item.get("vision_abort_reason")), None
                ),
                **totals,
            )
            self._write_jsonl(processed_directory / "input.jsonl", self._sorted_records(kept_records + records))
            self._write_edits(project_id, all_edits)
            self._write_json(
                processed_directory / "report.json",
                {
                    "summary": asdict(report),
                    "documents": [reports_by_name[source.name] for source in all_sources if source.name in reports_by_name],
                },
            )
            self.projects.update_status(project_id, "STALE" if project.status in {"INDEXED", "STALE"} else "READY")
            progress.finish()
            return report
        except Exception as exc:
            self.projects.update_status(
                project_id,
                project.status if isinstance(exc, ProjectError) else "FAILED",
            )
            raise
        except BaseException:
            self.projects.update_status(project_id, project.status)
            raise

    def _process_document(
        self,
        project_id: str,
        source: Path,
        records: list[dict[str, Any]],
        totals: dict[str, int],
        options: Mapping[str, object],
        progress: _PageProgress | None = None,
        vision: VisionSettings | None = None,
        edits: dict[str, dict[str, Any]] | None = None,
        stop_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Extract the selected pages; pages with a manual edit in `edits` keep the edited text.

        Raises JobStopped when `stop_event` is set before the PDF is finished.
        """
        edits = {} if edits is None else edits
        report: dict[str, Any] = {
            "filename": source.name,
            "pages": 0,
            "status": "PROCESSED",
            "empty_pages": 0,
            "error_pages": 0,
            "error": None,
            "page_errors": [],
        }
        document: PdfDocument | None = None
        try:
            document = self.reader_factory(source)
            pages = list(document)
        except Exception as exc:
            if document is not None:
                self._close_document(document)
            report.update(status="ERROR", error=str(exc))
            if progress is not None:
                progress.skip_document(source.name)
            return report

        page_count = len(pages)
        report["pages"] = page_count
        if page_count == 0:
            report.update(status="ERROR", error="PDF 沒有頁面")
            self._close_document(document)
            if progress is not None:
                progress.skip_document(source.name)
            return report
        try:
            margins = IgnoredMargins.from_options(options)
            start_page = self._page_index(options.get("start_page", 0), "起始頁")
            end_value = options.get("end_page", page_count - 1)
            end_page = page_count - 1 if end_value in (None, "") else self._page_index(end_value, "結束頁")
        except Exception:
            self._close_document(document)
            raise
        if start_page > end_page:
            self._close_document(document)
            raise ProjectError(f"{source.name} 的起始頁不可大於結束頁")
        if end_page >= page_count:
            self._close_document(document)
            raise ProjectError(f"{source.name} 的結束頁超出範圍（最後一頁索引為 {page_count - 1}）")
        report.update(
            start_page=start_page,
            end_page=end_page,
            **margins.report_fields(),
            selected_pages=end_page - start_page + 1,
        )
        totals["pages"] += end_page - start_page + 1
        if progress is not None:
            progress.start_document(source.name, end_page - start_page + 1)
        selected = [(index + 1, page) for index, page in enumerate(pages) if start_page <= index <= end_page]
        texts: dict[int, str] = {}
        vision_texts: dict[int, str] = {}
        try:
            if vision is not None:
                report.update(vision_model=vision.model, vision_scope=vision.scope)
                vision_texts = self._transcribe_pages(
                    selected, texts, report, totals, margins, vision, progress, stop_event,
                )
            else:
                for page_number, page in selected:
                    raise_if_stopped(stop_event)
                    if progress is not None:
                        progress.advance()
                    self._read_page_text(page, page_number, texts, report, totals, margins)
        finally:
            self._close_document(document)
        report["edited_pages"] = []
        previous_heading = ""
        for page_number, _ in selected:
            extracted = (vision_texts.get(page_number) or texts[page_number]) if page_number in texts else ""
            extracted = remove_leading_printed_page_number(extracted)
            incoming_heading = previous_heading
            extracted_sections, extracted_heading = split_into_sections(extracted, incoming_heading)
            extracted = "\n\n".join(section_text for _, section_text in extracted_sections)
            entry = edits.get(str(page_number))
            if entry is not None and entry.get("extracted_text", "") != extracted:
                # A changed extraction outdates the review mark; an edit is kept but flagged.
                if "text" in entry:
                    entry["source_changed"] = True
                else:
                    entry["reviewed"] = False
                entry["extracted_text"] = extracted
            if entry is not None and "text" not in entry and not entry.get("reviewed"):
                del edits[str(page_number)]
                entry = None
            if entry is not None and "text" in entry:
                text = entry["text"]
                sections, previous_heading = split_into_sections(text, incoming_heading)
                report["edited_pages"].append(page_number)
                totals["edited_pages"] += 1
            elif page_number not in texts:
                continue
            else:
                text = extracted
                sections, previous_heading = extracted_sections, extracted_heading
            if not text:
                report["empty_pages"] += 1
                totals["empty_pages"] += 1
                continue
            for block_number, (heading, section_text) in enumerate(sections, start=1):
                records.append(
                    self._page_record(
                        project_id, source.name, page_number, section_text,
                        block_number=block_number, heading=heading,
                    )
                )
            totals["successful_pages"] += 1
        if report["error_pages"]:
            report["status"] = "PROCESSED_WITH_ERRORS"
        elif report["empty_pages"] or report.get("vision_fallback_pages"):
            report["status"] = "PROCESSED_WITH_WARNINGS"
        return report

    @classmethod
    def _page_record(
        cls, project_id: str, filename: str, page_number: int, text: str,
        block_number: int = 1, heading: str = "",
    ) -> dict[str, Any]:
        stem = Path(filename).stem
        document_stem = cls._safe_identifier(stem)
        block_id = f"b{block_number:02d}"
        section_name = heading or stem
        return {
            "id": f"{project_id}-{document_stem}-p{page_number:04d}-{block_id}",
            "chunk_id": f"{project_id}-{document_stem}-p{page_number:04d}-{block_id}",
            "project_id": project_id,
            "section_id": section_identifier(heading, document_stem),
            "section_name": section_name,
            "section_path": f"{stem} > {section_name}" if heading else stem,
            "title": f"{filename} - Page {page_number} - {section_name}",
            "text": text,
            "document_id": filename,
            "page": page_number,
            "block_id": block_id,
            "sectioning_version": SECTIONING_FORMAT_VERSION,
        }

    def page_reviews(self, project_id: str, filename: str) -> list[PageReview]:
        """Every selected page of a preprocessed PDF with its final text and review state."""
        document_report = self._processed_report(project_id, filename)
        page_chunks: dict[int, list[dict[str, Any]]] = {}
        for record in self._read_jsonl(self.projects.path_for(project_id) / "processed" / "input.jsonl"):
            if record.get("document_id") == filename:
                page_chunks.setdefault(int(record["page"]), []).append(record)
        texts = {
            page: "\n\n".join(item["text"] for item in sorted(chunks, key=lambda item: item.get("block_id", "")))
            for page, chunks in page_chunks.items()
        }
        edits = self._read_edits(project_id).get(filename, {})
        errors = {item["page"]: item["error"] for item in document_report.get("page_errors", [])}
        fallbacks = {item["page"]: item["error"] for item in document_report.get("vision_fallback_pages", [])}
        vision_pages = set(document_report.get("vision_pages", []))
        reviews: list[PageReview] = []
        for page_number in self._report_page_numbers(document_report):
            entry = edits.get(str(page_number), {})
            text = texts.get(page_number, "")
            if page_number in errors:
                source = "error"
            elif page_number in fallbacks:
                source = "fallback"
            elif page_number in vision_pages:
                source = "vision"
            elif page_number not in texts and "text" not in entry:
                source = "empty"
            else:
                source = "text"
            reviews.append(
                PageReview(
                    page=page_number,
                    source=source,
                    text=text,
                    reviewed=bool(entry.get("reviewed")),
                    edited="text" in entry,
                    source_changed=bool(entry.get("source_changed")),
                    error=errors.get(page_number) or fallbacks.get(page_number),
                )
            )
        return reviews

    def save_page_text(self, project_id: str, filename: str, page_number: int, text: str) -> PageReview:
        """Save a page's reviewed text; text that differs from the extraction is kept as a manual edit."""
        text = text.strip()
        return self._update_page(project_id, filename, page_number, lambda extracted: text)

    def revert_page_text(self, project_id: str, filename: str, page_number: int) -> PageReview:
        """Drop a page's manual edit and use the extracted text again."""
        return self._update_page(project_id, filename, page_number, lambda extracted: extracted, reviewed=False)

    def _update_page(
        self,
        project_id: str,
        filename: str,
        page_number: int,
        new_text: Callable[[str], str],
        reviewed: bool = True,
    ) -> PageReview:
        project = self.projects.get(project_id)
        project_path = self.projects.path_for(project_id)
        if project_indexing_locked(project_path):
            raise ProjectError("建圖工作執行中，無法修改頁面內容")
        document_report = self._processed_report(project_id, filename)
        if page_number not in self._report_page_numbers(document_report):
            raise ProjectError(f"第 {page_number} 頁不在 {filename} 的前處理範圍內")
        processed_directory = project_path / "processed"
        records = self._read_jsonl(processed_directory / "input.jsonl")
        edits = self._read_edits(project_id)
        document_edits = edits.setdefault(filename, {})
        entry = document_edits.get(str(page_number), {})
        page_records = [
            item for item in records
            if item.get("document_id") == filename and item.get("page") == page_number
        ]
        extracted = entry["extracted_text"] if "extracted_text" in entry else "\n\n".join(
            item.get("text", "") for item in sorted(page_records, key=lambda item: item.get("block_id", ""))
        )
        text = new_text(extracted)
        entry = {"extracted_text": extracted, "reviewed": reviewed}
        if text != extracted:
            entry["text"] = text
        if entry["reviewed"] or "text" in entry:
            document_edits[str(page_number)] = entry
        else:
            document_edits.pop(str(page_number), None)
        records = [item for item in records if not (
            item.get("document_id") == filename and item.get("page") == page_number
        )]
        if text:
            sections, _ = split_into_sections(text, self._incoming_heading(records, filename, page_number))
            records.extend(
                self._page_record(project_id, filename, page_number, section_text, block_number, heading)
                for block_number, (heading, section_text) in enumerate(sections, start=1)
            )
        # A new processed_at marks the PDF as changed since the last graph.
        report = self._read_report(project_id)
        for item in report.get("documents", []):
            if item.get("filename") == filename:
                item["processed_at"] = datetime.now(timezone.utc).isoformat()
                item["edited_pages"] = sorted(int(page) for page, value in document_edits.items() if "text" in value)
        self._write_jsonl(processed_directory / "input.jsonl", self._sorted_records(records))
        self._write_edits(project_id, edits)
        self._write_json(processed_directory / "report.json", report)
        if project.status == "INDEXED":
            self.projects.update_status(project_id, "STALE")
        return next(item for item in self.page_reviews(project_id, filename) if item.page == page_number)

    @staticmethod
    def _incoming_heading(records: list[dict[str, Any]], filename: str, page_number: int) -> str:
        """The section heading a page continues: that of the last record before it in the same PDF."""
        previous = [
            item for item in records
            if item.get("document_id") == filename and int(item.get("page") or 0) < page_number
        ]
        last = max(previous, key=lambda item: (int(item.get("page") or 0), item.get("block_id", "")), default=None)
        # Records carry their heading as the section name, except the PDF's default section.
        return last["section_name"] if last and last.get("section_path") != Path(filename).stem else ""

    def extract_page_text(
        self, project_id: str, filename: str, page_number: int, vision: VisionSettings | None = None,
    ) -> str:
        """Extract one page again, from its text layer or with `vision`, without saving it."""
        document_report = self._processed_report(project_id, filename)
        margins = IgnoredMargins.from_options(document_report)
        document = pymupdf.open(self._source_path(project_id, filename))
        try:
            page = self._load_page(document, page_number)
            if vision is None:
                return self._extract_page_text(page, margins).strip()
            language = detect_document_language(
                self._extract_page_text(document[index], margins) for index in self._report_indices(document_report)
            )
            image = render_page(page, margins.clip(page), rotate=self._page_rotation(document_report, page_number))
        finally:
            document.close()
        return self.page_analyzer(image, page_number, language, vision).strip()

    def retry_vision_fallbacks(
        self, project_id: str, filename: str, vision: VisionSettings,
        stop_event: threading.Event | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> tuple[list[int], list[int]]:
        """Transcribe a preprocessed PDF's Vision-failed pages again and save the ones that succeed.

        Returns (recovered pages, pages still failing). A recovered page leaves
        `vision_fallback_pages` for `vision_pages`; a manual edit on it is kept and flagged
        like a re-preprocess would. Setting `stop_event` stops sending new requests and
        saves the pages finished so far.
        """
        document_report = self._processed_report(project_id, filename)
        failed_pages = sorted(int(item["page"]) for item in document_report.get("vision_fallback_pages", []))
        if not failed_pages:
            raise ProjectError(f"{filename} 沒有 Vision 失敗的頁面")
        run = self._transcribe_again(project_id, filename, failed_pages, vision, stop_event, progress_callback)
        return run.completed, run.still_fallback

    def pending_rerun_pages(
        self, project_id: str, page_list: PageList, include_completed: bool = False,
    ) -> dict[str, list[int]]:
        """The listed pages not yet transcribed with the list's rotation; the whole list is checked first."""
        pending: dict[str, list[int]] = {}
        for filename, pages in page_list.pages.items():
            document_report = self._processed_report(project_id, filename)
            outside = sorted(set(pages) - set(self._report_page_numbers(document_report)))
            if outside:
                raise ProjectError(f"{filename} 第 {'、'.join(map(str, outside))} 頁不在前處理範圍內")
            done = {} if include_completed else document_report.get("vision_rerun_pages", {})
            left = [page for page in pages if done.get(str(page)) != page_list.rotate]
            if left:
                pending[filename] = left
        return pending

    def rerun_vision_pages(
        self, project_id: str, page_list: PageList, vision: VisionSettings,
        stop_event: threading.Event | None = None,
        progress_callback: ProgressCallback | None = None,
        include_completed: bool = False,
    ) -> PageListResult:
        """Transcribe the listed pages again, turned by the list's rotation; other pages keep their text (B-30).

        Pages are saved in small batches and noted in the PDF's report (`vision_rerun_pages`), so a
        stopped or interrupted run continues where it ended; `include_completed` runs them again. A
        page that fails keeps its text. The new text replaces a manual correction, which is reported.
        The text every page had before its first rerun is kept in `processed/vision-rerun-previous.json`.
        """
        result = PageListResult()
        pending = self.pending_rerun_pages(project_id, page_list, include_completed)
        total = sum(map(len, pending.values()))
        result.skipped = page_list.total - total
        handled = 0
        size = max(vision.max_workers, 1) * 2
        batches = [
            (filename, pages[start:start + size])
            for filename, pages in pending.items() for start in range(0, len(pages), size)
        ]
        for filename, batch in batches:
            if stop_event is not None and stop_event.is_set():
                break
            callback = None
            if progress_callback is not None:
                def callback(done: int, _total: int, name: str, before: int = handled) -> None:
                    progress_callback(before + done, total, name)
            run = self._transcribe_again(
                project_id, filename, batch, vision, stop_event, callback, rotate=page_list.rotate,
            )
            if run.completed:
                result.completed.setdefault(filename, []).extend(run.completed)
            if run.errors:
                result.failed.setdefault(filename, {}).update(run.errors)
            if run.replaced_edits:
                result.replaced_edits.setdefault(filename, []).extend(run.replaced_edits)
            handled += len(run.completed) + len(run.errors)
            if run.abort_reason:
                result.abort_reason = run.abort_reason
                break
        result.remaining = total - handled
        return result

    @staticmethod
    def _page_rotation(document_report: Mapping[str, Any], page_number: int) -> int:
        """Clockwise degrees an earlier page list turned this page by."""
        return int(document_report.get("vision_rerun_pages", {}).get(str(page_number), 0))

    def _transcribe_again(
        self, project_id: str, filename: str, pages: list[int], vision: VisionSettings,
        stop_event: threading.Event | None, progress_callback: ProgressCallback | None,
        rotate: int | None = None,
    ) -> "_VisionRun":
        """Send `pages` of a preprocessed PDF to Vision and save the ones that succeed.

        With `rotate` the pages come from a page list: they are turned, an empty reply counts as a
        failure and manual edits are replaced. Otherwise edits are kept and flagged.
        """
        project_path = self.projects.path_for(project_id)
        if project_indexing_locked(project_path):
            raise ProjectError("建圖工作執行中，無法修改頁面內容")
        document_report = self._processed_report(project_id, filename)
        margins = IgnoredMargins.from_options(document_report)
        document = pymupdf.open(self._source_path(project_id, filename))
        try:
            language = document_report.get("language") or detect_document_language(
                self._extract_page_text(document[index], margins) for index in self._report_indices(document_report)
            )
            images: dict[int, str] = {}
            errors: dict[int, str] = {}
            for page_number in pages:
                page = self._load_page(document, page_number)
                try:
                    turn = self._page_rotation(document_report, page_number) if rotate is None else rotate
                    images[page_number] = render_page(page, margins.clip(page), rotate=turn)
                except Exception as exc:
                    errors[page_number] = f"頁面渲染失敗：{exc}"
        finally:
            document.close()

        abort = threading.Event()
        abort_reasons: list[str] = []

        def analyze(page_number: int) -> str:
            if (stop_event is not None and stop_event.is_set()) or abort.is_set():
                raise JobStopped()
            try:
                return self.page_analyzer(images[page_number], page_number, language, vision)
            except VisionAbort as exc:
                # The error would repeat on every page (bad key, unknown model).
                abort.set()
                abort_reasons.append(str(exc))
                raise

        transcribed: dict[int, str] = {}
        usage: dict[str, Any] = {}
        total = len(pages)
        done = total - len(images)
        if progress_callback is not None:
            progress_callback(done, total, filename)
        with ThreadPoolExecutor(max_workers=vision.max_workers) as pool:
            futures = {pool.submit(analyze, page_number): page_number for page_number in images}
            for future in as_completed(futures):
                page_number = futures[future]
                try:
                    result = future.result()
                    add_vision_usage(usage, result)
                    if rotate is not None and not result.strip():
                        raise ValueError("Vision 轉寫結果是空白")
                    transcribed[page_number] = result.strip()
                except JobStopped:
                    pass
                except Exception as exc:
                    errors[page_number] = str(exc) or type(exc).__name__
                done += 1
                if progress_callback is not None:
                    progress_callback(done, total, filename)

        processed_directory = project_path / "processed"
        records = self._read_jsonl(processed_directory / "input.jsonl")
        report = self._read_report(project_id)
        stored_report = next(item for item in report.get("documents", []) if item.get("filename") == filename)
        edits = self._read_edits(project_id)
        document_edits = edits.setdefault(filename, {})
        replaced_edits: list[int] = []
        if rotate is not None and transcribed:
            self._keep_previous_texts(processed_directory, records, filename, transcribed)
            replaced_edits = [
                page for page in sorted(transcribed) if "text" in (document_edits.pop(str(page), None) or {})
            ]
            stored_report["edited_pages"] = sorted(int(page) for page, value in document_edits.items() if "text" in value)
            stored_report.setdefault("vision_rerun_pages", {}).update({str(page): rotate for page in sorted(transcribed)})
        for page_number in sorted(transcribed):
            incoming_heading = self._incoming_heading(records, filename, page_number)
            extracted = remove_leading_printed_page_number(transcribed[page_number])
            sections, _ = split_into_sections(extracted, incoming_heading)
            extracted = "\n\n".join(section_text for _, section_text in sections)
            page_records = [
                item for item in records if item.get("document_id") == filename and item.get("page") == page_number
            ]
            was_empty = not page_records
            entry = document_edits.get(str(page_number))
            if entry is not None and entry.get("extracted_text", "") != extracted:
                if "text" in entry:
                    entry["source_changed"] = True
                else:
                    entry["reviewed"] = False
                entry["extracted_text"] = extracted
            if entry is not None and "text" not in entry and not entry.get("reviewed"):
                del document_edits[str(page_number)]
                entry = None
            if entry is None or "text" not in entry:
                records = [item for item in records if item not in page_records]
                records.extend(
                    self._page_record(project_id, filename, page_number, section_text, block_number, heading)
                    for block_number, (heading, section_text) in enumerate(sections, start=1)
                )
                if was_empty and extracted:
                    stored_report["empty_pages"] = max(int(stored_report.get("empty_pages", 0)) - 1, 0)
                elif not was_empty and not extracted:
                    stored_report["empty_pages"] = int(stored_report.get("empty_pages", 0)) + 1
        stored_report["vision_pages"] = sorted({*stored_report.get("vision_pages", []), *transcribed})
        for field, value in usage.items():
            stored_report[field] = int(stored_report.get(field, 0)) + value
        stored_report["vision_fallback_pages"] = [
            {"page": page_number, "error": errors.get(page_number, item.get("error", ""))}
            for item in stored_report.get("vision_fallback_pages", [])
            if (page_number := int(item["page"])) not in transcribed
        ]
        if not stored_report["vision_fallback_pages"]:
            stored_report["vision_abort_reason"] = None
        if stored_report.get("error_pages"):
            stored_report["status"] = "PROCESSED_WITH_ERRORS"
        elif stored_report.get("empty_pages") or stored_report["vision_fallback_pages"]:
            stored_report["status"] = "PROCESSED_WITH_WARNINGS"
        else:
            stored_report["status"] = "PROCESSED"
        if transcribed:
            # A new processed_at marks the PDF as changed since the last graph.
            stored_report["processed_at"] = datetime.now(timezone.utc).isoformat()
        self._write_jsonl(processed_directory / "input.jsonl", self._sorted_records(records))
        self._write_edits(project_id, edits)
        self._write_json(processed_directory / "report.json", report)
        if transcribed and self.projects.get(project_id).status == "INDEXED":
            self.projects.update_status(project_id, "STALE")
        return _VisionRun(
            completed=sorted(transcribed), errors=dict(sorted(errors.items())), replaced_edits=replaced_edits,
            still_fallback=[item["page"] for item in stored_report["vision_fallback_pages"]],
            abort_reason=abort_reasons[0] if abort_reasons else None,
        )

    @classmethod
    def _keep_previous_texts(
        cls, processed_directory: Path, records: list[dict[str, Any]], filename: str, pages: Iterable[int],
    ) -> None:
        """Save the text `pages` have now, unless an earlier rerun already saved theirs."""
        path = processed_directory / PREVIOUS_TEXTS_FILE
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            previous = {}
        texts = previous.setdefault(filename, {})
        for page in sorted(pages):
            page_records = [item for item in records if item.get("document_id") == filename and item.get("page") == page]
            page_records.sort(key=lambda item: item.get("block_id", ""))
            texts.setdefault(str(page), "\n\n".join(item.get("text", "") for item in page_records))
        cls._write_json(path, previous)

    def _view_matrix(self, project_id: str, filename: str, page_number: int) -> pymupdf.Matrix:
        """Scale for showing a page, turned the way a page list had it transcribed."""
        turn = self._page_rotation(self._document_reports(project_id).get(filename, {}), page_number)
        return pymupdf.Matrix(PAGE_RENDER_SCALE, PAGE_RENDER_SCALE).prerotate(turn)

    def margin_preview(
        self, project_id: str, filename: str, page_number: int, options: Mapping[str, object],
    ) -> MarginPreview:
        """Render a 1-based page with the margins in `options` shaded, without saving anything."""
        margins = IgnoredMargins.from_options(options)
        document = pymupdf.open(self._source_path(project_id, filename))
        try:
            page = self._load_page(document, page_number)
            full_lines = [line.strip() for line in self._extract_page_text(page, IgnoredMargins()).splitlines()]
            kept_text = self._extract_page_text(page, margins).strip()
            kept_lines = [line.strip() for line in kept_text.splitlines()]
            removed = tuple(
                line[2:] for line in difflib.ndiff(full_lines, kept_lines) if line.startswith("- ") and line[2:]
            )
            rect = page.rect
            clip = margins.clip(page) or pymupdf.Rect(rect)
            bands = (
                pymupdf.Rect(rect.x0, rect.y0, rect.x1, clip.y0),
                pymupdf.Rect(rect.x0, clip.y1, rect.x1, rect.y1),
                pymupdf.Rect(rect.x0, clip.y0, clip.x0, clip.y1),
                pymupdf.Rect(clip.x1, clip.y0, rect.x1, clip.y1),
            )
            # Drawn on the in-memory copy only; the source PDF is never saved.
            for band in bands:
                if band.width > 0 and band.height > 0:
                    page.draw_rect(
                        band * page.derotation_matrix, color=None, fill=MARGIN_PREVIEW_FILL,
                        fill_opacity=MARGIN_PREVIEW_OPACITY, overlay=True,
                    )
            image = page.get_pixmap(matrix=self._view_matrix(project_id, filename, page_number), alpha=False).tobytes("png")
            return MarginPreview(
                page=page_number,
                pages=len(document),
                image_png=image,
                margin_points=(
                    round(clip.y0 - rect.y0, 1), round(rect.y1 - clip.y1, 1),
                    round(clip.x0 - rect.x0, 1), round(rect.x1 - clip.x1, 1),
                ),
                removed_lines=removed,
                kept_text=kept_text,
            )
        finally:
            document.close()

    def render_page_image(
        self, project_id: str, filename: str, page_number: int, highlight_text: str = "",
    ) -> bytes:
        """The whole 1-based page as PNG, for comparing with its extracted text.

        With `highlight_text`, the runs of words on the page that match it are marked like a
        highlighter pen (drawn on the in-memory copy only; the source PDF is never saved).
        """
        document = pymupdf.open(self._source_path(project_id, filename))
        try:
            page = self._load_page(document, page_number)
            for rect in matched_text_rects(page, highlight_text):
                page.draw_rect(
                    rect * page.derotation_matrix, color=None, fill=EVIDENCE_HIGHLIGHT_FILL,
                    fill_opacity=EVIDENCE_HIGHLIGHT_OPACITY, overlay=True,
                )
            return page.get_pixmap(matrix=self._view_matrix(project_id, filename, page_number), alpha=False).tobytes("png")
        finally:
            document.close()

    def _source_path(self, project_id: str, filename: str) -> Path:
        if not filename or Path(filename).name != filename:
            raise ProjectError("PDF 檔名格式不正確")
        path = self.projects.path_for(project_id) / "source" / filename
        if not path.is_file():
            raise ProjectError(f"找不到 PDF：{filename}")
        return path

    @staticmethod
    def _load_page(document: Any, page_number: int) -> Any:
        if not 1 <= page_number <= len(document):
            raise ProjectError(f"頁碼超出範圍；PDF 共 {len(document)} 頁")
        return document[page_number - 1]

    def _processed_report(self, project_id: str, filename: str) -> dict[str, Any]:
        document_report = self._document_reports(project_id).get(filename)
        if not document_report or not str(document_report.get("status", "")).startswith("PROCESSED"):
            raise ProjectError(f"{filename} 尚未完成前處理")
        return document_report

    @staticmethod
    def _report_indices(document_report: Mapping[str, Any]) -> range:
        """0-based indices of the preprocessed pages; reports before page ranges cover the whole PDF."""
        start = int(document_report.get("start_page", 0))
        end = int(document_report.get("end_page", int(document_report.get("pages") or 0) - 1))
        return range(start, end + 1)

    @classmethod
    def _report_page_numbers(cls, document_report: Mapping[str, Any]) -> list[int]:
        return [index + 1 for index in cls._report_indices(document_report)]

    def _read_edits(self, project_id: str) -> dict[str, dict[str, dict[str, Any]]]:
        path = self.projects.path_for(project_id) / "processed" / PAGE_EDITS_FILE
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}
        return value if isinstance(value, dict) else {}

    def _write_edits(self, project_id: str, edits: Mapping[str, Mapping[str, Any]]) -> None:
        path = self.projects.path_for(project_id) / "processed" / PAGE_EDITS_FILE
        kept = {filename: pages for filename, pages in edits.items() if pages}
        if kept:
            self._write_json(path, kept)
        else:
            path.unlink(missing_ok=True)

    def _read_page_text(
        self,
        page: PdfPage,
        page_number: int,
        texts: dict[int, str],
        report: dict[str, Any],
        totals: dict[str, int],
        margins: IgnoredMargins,
    ) -> None:
        """Store the page's text layer in `texts`, or record a page error."""
        try:
            texts[page_number] = self._extract_page_text(page, margins).strip()
        except Exception as exc:
            report["error_pages"] += 1
            totals["error_pages"] += 1
            report["page_errors"].append({"page": page_number, "error": str(exc)})

    def _transcribe_pages(
        self,
        selected: list[tuple[int, PdfPage]],
        texts: dict[int, str],
        report: dict[str, Any],
        totals: dict[str, int],
        margins: IgnoredMargins,
        vision: VisionSettings,
        progress: _PageProgress | None,
        stop_event: threading.Event | None = None,
    ) -> dict[int, str]:
        """Read every page's text layer and transcribe the pages in scope with the vision model.

        Pages are rendered in this thread (PyMuPDF documents are not thread-safe)
        and only the API calls run concurrently. A failed page keeps its text
        layer and is listed in `vision_fallback_pages`; an error that would
        repeat on every page (bad key, unknown model) stops further requests.
        """
        for page_number, page in selected:
            self._read_page_text(page, page_number, texts, report, totals, margins)
        language = detect_document_language(texts.values())
        report.update(
            language=language, vision_pages=[], vision_fallback_pages=[], **dict.fromkeys(VISION_USAGE_FIELDS, 0),
        )
        vision_texts: dict[int, str] = {}
        stop = threading.Event()
        abort_reasons: list[str] = []

        def advance() -> None:
            if progress is not None:
                progress.advance()

        def fall_back(page_number: int, reason: str) -> None:
            report["vision_fallback_pages"].append({"page": page_number, "error": reason})
            totals["vision_fallback_pages"] += 1
            advance()

        def analyze(page_number: int, image: str) -> str:
            # A page queued before the user stopped must not reach the API.
            raise_if_stopped(stop_event)
            if stop.is_set():
                raise VisionAbort("Vision 解析已中止")
            try:
                return self.page_analyzer(image, page_number, language, vision)
            except VisionAbort as exc:
                # Set here, not in collect(), so queued pages skip the API at once.
                stop.set()
                abort_reasons.append(str(exc))
                raise

        def collect(pending: dict[Future[str], int]) -> None:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                page_number = pending.pop(future)
                try:
                    result = future.result()
                    vision_texts[page_number] = result.strip()
                    add_vision_usage(report, result)
                    add_vision_usage(totals, result)
                except JobStopped:
                    advance()
                except VisionAbort:
                    fall_back(page_number, "Vision 解析已中止")
                except Exception as exc:
                    fall_back(page_number, str(exc) or type(exc).__name__)
                else:
                    report["vision_pages"].append(page_number)
                    totals["vision_pages"] += 1
                    advance()

        pending: dict[Future[str], int] = {}
        with ThreadPoolExecutor(max_workers=vision.max_workers) as pool:
            for page_number, page in selected:
                if stop_event is not None and stop_event.is_set():
                    break
                if page_number not in texts:
                    advance()
                    continue
                try:
                    body = margins.clip(page)
                except ValueError as exc:
                    fall_back(page_number, str(exc))
                    continue
                if not page_needs_vision(page, vision.scope, texts[page_number], body):
                    advance()
                    continue
                if stop.is_set():
                    fall_back(page_number, "Vision 解析已中止")
                    continue
                try:
                    image = render_page(page, body)
                except Exception as exc:
                    fall_back(page_number, f"頁面渲染失敗：{exc}")
                    continue
                pending[pool.submit(analyze, page_number, image)] = page_number
                # Bound the number of rendered images held in memory.
                if len(pending) >= vision.max_workers * 2:
                    collect(pending)
            while pending:
                collect(pending)
        raise_if_stopped(stop_event)
        report["vision_abort_reason"] = abort_reasons[0] if abort_reasons else None
        report["vision_pages"].sort()
        report["vision_fallback_pages"].sort(key=lambda item: item["page"])
        return vision_texts

    @staticmethod
    def _page_index(value: object, label: str) -> int:
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ProjectError(f"{label}必須是整數頁面索引") from exc
        if not number.is_integer() or number < 0:
            raise ProjectError(f"{label}必須是 0 或更大的整數頁面索引")
        return int(number)

    @staticmethod
    def _extract_page_text(page: PdfPage, margins: IgnoredMargins) -> str:
        clip = margins.clip(page)
        if clip is None:
            return page.get_text("text") or ""
        return page.get_text("text", clip=clip) or ""

    @staticmethod
    def _close_document(document: PdfDocument) -> None:
        close = getattr(document, "close", None)
        if callable(close):
            close()

    @staticmethod
    def _page_estimate(
        source: Path,
        previous_reports: Mapping[str, Mapping[str, Any]],
        options_by_filename: Mapping[str, Mapping[str, object]] | None,
    ) -> int:
        """Estimate selected pages before opening the PDF; corrected once the PDF is read."""
        options = (options_by_filename or {}).get(source.name, {})
        pages = previous_reports.get(source.name, {}).get("pages") or 0
        try:
            start = int(float(options.get("start_page", 0) or 0))
            end_value = options.get("end_page")
            end = pages - 1 if end_value in (None, "") else int(float(end_value))
        except (TypeError, ValueError):
            return pages
        return max(end - start + 1, 0) if pages else 0

    @staticmethod
    def _sorted_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return sorted(records, key=lambda record: (
            str(record.get("document_id", "")).casefold(), record.get("page", 0), record.get("block_id", "")
        ))

    @staticmethod
    def _read_jsonl(path: Path) -> list[dict[str, Any]]:
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return []
        return [json.loads(line) for line in lines if line.strip()]

    def _drop_processed_output(self, project_id: str, filenames: set[str]) -> list[dict[str, Any]]:
        """Remove the given PDFs from processed output and return the remaining records."""
        processed_directory = self.projects.path_for(project_id) / "processed"
        edits = self._read_edits(project_id)
        if filenames & set(edits):
            self._write_edits(project_id, {name: pages for name, pages in edits.items() if name not in filenames})
        report = self._read_report(project_id)
        records = self._read_jsonl(processed_directory / "input.jsonl")
        document_reports = report.get("documents", [])
        if not any(item.get("filename") in filenames for item in document_reports):
            return records
        records = [record for record in records if record.get("document_id") not in filenames]
        document_reports = [item for item in document_reports if item.get("filename") not in filenames]
        if document_reports:
            self._write_jsonl(processed_directory / "input.jsonl", records)
            self._write_json(
                processed_directory / "report.json",
                {"summary": report.get("summary", {}), "documents": document_reports},
            )
        else:
            (processed_directory / "input.jsonl").unlink(missing_ok=True)
            (processed_directory / "report.json").unlink(missing_ok=True)
        return records

    def _read_report(self, project_id: str) -> dict[str, Any]:
        report_path = self.projects.path_for(project_id) / "processed" / "report.json"
        try:
            value = json.loads(report_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}
        return value if isinstance(value, dict) else {}

    def _document_reports(self, project_id: str) -> dict[str, dict[str, Any]]:
        report = self._read_report(project_id)
        # Reports written before per-document timestamps share the run's completion time.
        fallback = report.get("summary", {}).get("completed_at")
        reports: dict[str, dict[str, Any]] = {}
        for item in report.get("documents", []):
            if fallback and "processed_at" not in item:
                item = {**item, "processed_at": fallback}
            reports[item["filename"]] = item
        return reports

    @staticmethod
    def _safe_identifier(value: str) -> str:
        safe = "".join(character if character.isalnum() or character in "-_" else "-" for character in value)
        return safe.strip("-") or "document"

    @staticmethod
    def _atomic_copy(source: Path, destination: Path) -> None:
        handle, temporary_name = tempfile.mkstemp(dir=destination.parent, prefix=".upload-", suffix=".pdf")
        os.close(handle)
        try:
            shutil.copy2(source, temporary_name)
            os.replace(temporary_name, destination)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)

    @staticmethod
    def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
        content = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
        DocumentService._atomic_write(path, content)

    @staticmethod
    def _write_json(path: Path, value: dict[str, Any]) -> None:
        DocumentService._atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")

    @staticmethod
    def _atomic_write(path: Path, content: str) -> None:
        handle, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as temporary:
                temporary.write(content)
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary_name, path)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)


def _normalized_word(word: str) -> str:
    return word.strip(".,;:!?()[]{}\"'“”‘’•·…").casefold()


def matched_text_rects(page: Any, text: str, min_words: int = EVIDENCE_HIGHLIGHT_MIN_WORDS) -> list[Any]:
    """Rectangles, one per text line, covering the words of `page` that line up with `text`.

    The page's words and `text`'s words are aligned in reading order, so a phrase repeated
    on the page is marked only where the passage has it; runs shorter than `min_words`
    are skipped as chance matches.
    """
    if not text.strip():
        return []
    page_words = [word for word in page.get_text("words") if _normalized_word(word[4])]
    text_words = [word for word in (_normalized_word(item) for item in text.split()) if word]
    matcher = difflib.SequenceMatcher(
        None, [_normalized_word(word[4]) for word in page_words], text_words, autojunk=False,
    )
    lines: dict[tuple[int, int], Any] = {}
    for block in matcher.get_matching_blocks():
        if block.size < min_words:
            continue
        for word in page_words[block.a:block.a + block.size]:
            key = (word[5], word[6])
            rect = pymupdf.Rect(word[:4])
            lines[key] = lines[key] | rect if key in lines else rect
    return list(lines.values())


class _PageProgress:
    """Aggregate per-page progress across documents for a ProgressCallback."""

    def __init__(self, callback: ProgressCallback | None, estimates: Mapping[str, int]) -> None:
        self.callback = callback
        self.estimates = dict(estimates)
        self.total = sum(self.estimates.values())
        self.completed = 0
        self.filename = ""

    def start_document(self, filename: str, pages: int) -> None:
        # Replace the pre-read estimate with the actual selected page count.
        self.total += pages - self.estimates.pop(filename, 0)
        self.filename = filename
        self._emit()

    def advance(self) -> None:
        self.completed += 1
        self._emit()

    def skip_document(self, filename: str) -> None:
        self.total -= self.estimates.pop(filename, 0)
        self.filename = filename
        self._emit()

    def finish(self) -> None:
        self.total = self.completed
        self._emit()

    def _emit(self) -> None:
        if self.callback is not None:
            self.callback(self.completed, max(self.total, self.completed), self.filename)
