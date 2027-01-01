"""Microsoft GraphRAG workspace initialization and indexing orchestration."""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import yaml

from .cancellation import JobStopped, ProcessStopWatcher, raise_if_stopped
from .connections import ConnectionSettings, configure_completion_model, configure_embedding_model
from .documents import INDEXED_DOCUMENTS_FILE, SECTIONING_FORMAT_VERSION
from .page_headers import PageHeaders, project_page_headers
from .projects import (
    Project, ProjectError, ProjectStore, indexing_lock_held, indexing_lock_path, project_indexing_locked,
)
from .chunk_context import CHUNK_CONTEXT_VERSION, LEGACY_CONTEXT_VERSION, contextualize_records
from .graph_extraction import configure_graph_extraction
from .source_metadata import SourceMetadataService


CommandRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]
MetadataBuilder = Callable[[str], object]
# GraphRAG appends its own log here, relative to the project's `graphrag` directory.
ENGINE_LOG = Path("logs") / "indexing-engine.log"


_PIPELINE_PATTERN = re.compile(r"Starting pipeline with workflows:\s*(.+)")
_WORKFLOW_START_PATTERN = re.compile(r"Starting workflow:\s*(\S+)")
_WORKFLOW_END_PATTERN = re.compile(r"Workflow complete:\s*(\S+)")
_ITEM_PROGRESS_PATTERN = re.compile(r"^\s*(\d+)\s*/\s*(\d+)\s")


@dataclass(frozen=True, slots=True)
class IndexingProgress:
    completed_workflows: int
    total_workflows: int
    current_workflow: str | None
    fraction: float


def parse_indexing_progress(log: str) -> IndexingProgress:
    """Estimate overall progress from `graphrag index` console output."""
    workflows: list[str] = []
    completed: set[str] = set()
    current: str | None = None
    item_fraction = 0.0
    for line in log.splitlines():
        if match := _PIPELINE_PATTERN.search(line):
            workflows = [name.strip() for name in match.group(1).split(",") if name.strip()]
        elif match := _WORKFLOW_START_PATTERN.search(line):
            current, item_fraction = match.group(1), 0.0
        elif match := _WORKFLOW_END_PATTERN.search(line):
            completed.add(match.group(1))
            current, item_fraction = None, 0.0
        elif current and (match := _ITEM_PROGRESS_PATTERN.match(line)):
            done, total = int(match.group(1)), int(match.group(2))
            item_fraction = min(done / total, 1.0) if total else 0.0
    total = len(workflows)
    if not total:
        return IndexingProgress(0, 0, current, 0.0)
    done = len(completed & set(workflows))
    fraction = min((done + (item_fraction if current else 0.0)) / total, 1.0)
    return IndexingProgress(done, total, current, fraction)


# The UI shows a condensed log: `graphrag index --verbose` prints a growing "n / total ...." line
# per item and dumps whole tables as "WorkflowFunctionOutput(...)" (SM3E: 1.6 MB, one 407k-char
# line). Re-sending all of it on every update froze the browser and the progress bar with it.
INDEXING_LOG_DISPLAY_CHARS = 20_000
INDEXING_LOG_LINE_CHARS = 500
_WORKFLOW_OUTPUT_PREFIX = "WorkflowFunctionOutput("
_WORKFLOW_OUTPUT_END = re.compile(r"stop=(?:True|False)\)\s*$")


def condense_indexing_log(log: str, max_chars: int = INDEXING_LOG_DISPLAY_CHARS) -> str:
    """The log as shown in the UI: last item-progress line per run, no table dumps, bounded length."""
    lines: list[str] = []
    previous_was_item = False
    in_dump = False
    for line in log.splitlines():
        # A dump is one line for records, several for a DataFrame repr; it ends with "stop=...)".
        if line.startswith(_WORKFLOW_OUTPUT_PREFIX):
            in_dump = True
        if in_dump:
            in_dump = not _WORKFLOW_OUTPUT_END.search(line)
            continue
        if not line.strip():
            continue
        is_item = bool(_ITEM_PROGRESS_PATTERN.match(line))
        if is_item:
            # Keep only the count; the dots repeat it.
            line = line.rstrip(". ")
            if previous_was_item:
                lines[-1] = line
                continue
        elif len(line) > INDEXING_LOG_LINE_CHARS:
            line = line[:INDEXING_LOG_LINE_CHARS] + " …"
        lines.append(line)
        previous_was_item = is_item
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = "…\n" + text[-max_chars:].split("\n", 1)[-1]
    return text


@dataclass(frozen=True, slots=True)
class IndexingResult:
    project_id: str
    status: str
    started_at: str
    completed_at: str
    duration_seconds: float
    return_code: int
    last_message: str
    log_file: str


class IndexingService:
    MAX_CONTINUATION_PAGES = 2
    def __init__(
        self,
        projects: ProjectStore,
        runner: CommandRunner | None = None,
        chat_model: str | None = None,
        embedding_model: str | None = None,
        connection_settings: ConnectionSettings | None = None,
        metadata_builder: MetadataBuilder | None = None,
    ) -> None:
        self.projects = projects
        self.runner = runner or self._run
        self.chat_model = chat_model
        self.embedding_model = embedding_model
        self.connection_settings = connection_settings or ConnectionSettings(projects.root)
        self.metadata_builder = metadata_builder or SourceMetadataService(projects).build
        self._active_log: Path | None = None
        self._log_callback: Callable[[str], None] | None = None
        self._stop_event: threading.Event | None = None

    def initialize(self, project_id: str) -> Path:
        return self._initialize(project_id, self.chat_model)

    def _initialize(
        self, project_id: str, chat_model_override: str | None,
        reasoning_effort: str = "medium",
    ) -> Path:
        self.connection_settings.apply_to_environment(project_id)
        chat_model = chat_model_override or self.chat_model or self.connection_settings.get_chat_model()
        embedding_model = self.embedding_model or self.connection_settings.get_embedding_model()
        project_path = self.projects.path_for(project_id)
        graph_root = project_path / "graphrag"
        settings = graph_root / "settings.yaml"
        if not settings.exists():
            result = self.runner(
                [
                    sys.executable,
                    "-m",
                    "graphrag",
                    "init",
                    "--root",
                    str(graph_root),
                    "--model",
                    chat_model,
                    "--embedding",
                    embedding_model,
                ]
            )
            if result.returncode:
                raise ProjectError(self._failure_message("GraphRAG 初始化失敗", result))
        if not settings.is_file():
            raise ProjectError("GraphRAG 初始化後未產生 settings.yaml")
        self._configure_jsonl_input(settings)
        self._configure_api_base(settings, self.connection_settings.get_api_base_url())
        self._configure_models(
            settings, chat_model, embedding_model,
            self.connection_settings.reasoning_effort_for(chat_model, reasoning_effort),
        )
        self._configure_graph_extraction(settings)
        self._sync_input(project_path, graph_root)
        return settings

    def build(
        self,
        project_id: str,
        log_callback: Callable[[str], None] | None = None,
        chat_model: str | None = None,
        reasoning_effort: str = "medium",
        stop_event: threading.Event | None = None,
    ) -> IndexingResult:
        """Run `graphrag index`; setting `stop_event` terminates it and restores the previous output."""
        project = self.projects.get(project_id)
        if project.status not in {"READY", "STALE", "FAILED", "INDEXED"}:
            raise ProjectError(f"專案狀態 {project.status} 不允許建圖")
        if chat_model is not None and chat_model not in self.connection_settings.available_chat_models():
            raise ProjectError(f"不支援的建圖模型：{chat_model}")
        project_path = self.projects.path_for(project_id)
        if self.preprocessing_needs_refresh(project_path):
            raise ProjectError("前處理格式已更新，請重新預處理 PDF，再重新建圖")
        graph_root = project_path / "graphrag"
        lock_path = indexing_lock_path(project_path)
        lock_descriptor, stale_lock = self._acquire_lock(lock_path)
        started = datetime.now(timezone.utc)
        started_clock = time.monotonic()
        log_path = graph_root / "indexing.log"
        output = graph_root / "output"
        backup = graph_root / ".last-successful-output"
        previous_index = output.exists() and project.status in {"STALE", "FAILED", "INDEXED"}
        index_started = False
        try:
            self._active_log = log_path
            self._active_log.write_text("", encoding="utf-8")
            self._log_callback = log_callback
            self._stop_event = stop_event
            if stale_lock is not None:
                self._write_log(f"已清除過期的建圖鎖（{stale_lock}）\n")
            self._initialize(project_id, chat_model, reasoning_effort)
            indexed_documents = self._processed_documents(project_path)
            self.projects.update_status(project_id, "INDEXING")
            raise_if_stopped(stop_event)
            index_started = True
            if backup.exists():
                shutil.rmtree(backup)
            if previous_index:
                output.replace(backup)
            engine_log = graph_root / ENGINE_LOG
            log_offset = engine_log.stat().st_size if engine_log.is_file() else 0
            # The wrapper module repairs GraphRAG's extraction parser (B-25) and then runs the same CLI.
            result = self.runner([
                sys.executable, "-m", "automotive_graphrag.graphrag_index", "index", "--root", str(graph_root), "--verbose",
            ])
            if getattr(result, "stopped", False):
                raise JobStopped("建圖已由使用者停止")
            if self.runner != self._run:
                for line in ((result.stdout or "") + (result.stderr or "")).splitlines(keepends=True):
                    self._write_log(line)
            if result.returncode:
                raise subprocess.CalledProcessError(result.returncode, result.args, result.stdout, result.stderr)
            if not output.is_dir():
                raise ProjectError("GraphRAG 建圖完成但找不到 output 目錄")
            self.metadata_builder(project_id)
            self._atomic_text(
                graph_root / INDEXED_DOCUMENTS_FILE,
                json.dumps(indexed_documents, ensure_ascii=False, indent=2) + "\n",
            )
            if backup.exists():
                shutil.rmtree(backup)
            status = "INDEXED"
            self.projects.update_status(project_id, status)
            last_message = self._last_message(result) or "GraphRAG index completed"
            warning = self._failed_items_message(engine_log, log_offset)
            if warning:
                last_message = f"{last_message}｜{warning}"
                self._write_log(f"\n{warning}\n")
            return_code = result.returncode
        except (Exception, JobStopped) as exc:
            # Before `graphrag index` starts, the output is still the previous graph and stays.
            if index_started and output.exists():
                shutil.rmtree(output)
            restored = previous_index and (not index_started or backup.exists())
            if index_started and backup.exists():
                backup.replace(output)
            # Any failure after a stop request (e.g. a killed `graphrag init`) counts as the stop.
            stopped = isinstance(exc, JobStopped) or (stop_event is not None and stop_event.is_set())
            # A user stop with the previous graph restored leaves the project as it was before the build.
            self.projects.update_status(project_id, project.status if stopped and restored else "FAILED")
            status = "STOPPED" if stopped else "FAILED"
            return_code = getattr(exc, "returncode", 1)
            if stopped:
                return_code = -1
                last_message = "建圖已由使用者停止" + ("，已還原上次成功的圖譜" if restored else "")
                self._write_log(f"\n{last_message}\n")
            elif isinstance(exc, subprocess.CalledProcessError):
                failed_result = subprocess.CompletedProcess(
                    exc.cmd,
                    exc.returncode,
                    exc.output,
                    exc.stderr,
                )
                last_message = self._last_message(failed_result) or str(exc)
            else:
                last_message = str(exc)
        finally:
            self._active_log = None
            self._log_callback = None
            self._stop_event = None
            # Unlink while still holding the flock so no other build can lock this inode first.
            lock_path.unlink(missing_ok=True)
            os.close(lock_descriptor)

        completed = datetime.now(timezone.utc)
        indexing_result = IndexingResult(
            project_id=project_id,
            status=status,
            started_at=started.isoformat(),
            completed_at=completed.isoformat(),
            duration_seconds=round(time.monotonic() - started_clock, 3),
            return_code=return_code,
            last_message=last_message,
            log_file=log_path.name,
        )
        self._write_result(graph_root / "last_index_run.json", indexing_result)
        return indexing_result

    @staticmethod
    def _failed_items_message(engine_log: Path, offset: int) -> str:
        """Passages and reports this build lost: GraphRAG logs them and still succeeds (B-29)."""
        if not engine_log.is_file():
            return ""
        passages = reports = 0
        with engine_log.open("rb") as log:
            log.seek(offset if engine_log.stat().st_size >= offset else 0)
            for line in log:
                passages += b"error extracting graph" in line
                reports += b"error generating community report" in line
        failed = [f"{count} {label}" for count, label in ((passages, "個段落抽取失敗"), (reports, "份社群報告產生失敗")) if count]
        return f"⚠️ {'、'.join(failed)}，內容沒有進入圖譜，詳見 {ENGINE_LOG.as_posix()}；重新建圖會補上" if failed else ""

    def recover_interrupted_builds(self) -> list[str]:
        """Mark INDEXING projects whose build process is gone as FAILED.

        A build killed outright never reaches the ``finally`` in :meth:`build`, leaving the
        status at INDEXING, a lock file and possibly partial output. Mirror the failure path:
        drop the partial output, restore the last successful one and clear the stale lock.
        """
        recovered: list[str] = []
        for project in self.projects.list():
            if project.status != "INDEXING":
                continue
            project_path = self.projects.path_for(project.project_id)
            lock_path = indexing_lock_path(project_path)
            if indexing_lock_held(lock_path):
                continue
            graph_root = project_path / "graphrag"
            output = graph_root / "output"
            backup = graph_root / ".last-successful-output"
            if backup.exists():
                if output.exists():
                    shutil.rmtree(output)
                backup.replace(output)
            lock_path.unlink(missing_ok=True)
            self.projects.update_status(project.project_id, "FAILED")
            now = datetime.now(timezone.utc).isoformat()
            message = "建圖程序已中斷（程序被終止），已將狀態改為 FAILED，請重新建圖"
            log_path = graph_root / "indexing.log"
            if log_path.is_file():
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(f"\n{message}\n")
            self._write_result(
                graph_root / "last_index_run.json",
                IndexingResult(
                    project_id=project.project_id,
                    status="FAILED",
                    started_at=project.updated_at,
                    completed_at=now,
                    duration_seconds=0.0,
                    return_code=-1,
                    last_message=message,
                    log_file=log_path.name,
                ),
            )
            recovered.append(project.project_id)
        return recovered

    def last_result(self, project_id: str) -> IndexingResult | None:
        path = self.projects.path_for(project_id) / "graphrag" / "last_index_run.json"
        try:
            return IndexingResult(**json.loads(path.read_text(encoding="utf-8")))
        except FileNotFoundError:
            return None

    def _run(self, command: list[str]) -> subprocess.CompletedProcess[str]:
        process = subprocess.Popen(
            command,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            # Unbuffered output lets the UI follow workflow progress live.
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            # A process group of its own lets a stop terminate graphrag's workers too.
            start_new_session=True,
        )
        output: list[str] = []
        assert process.stdout is not None
        with ProcessStopWatcher(process, self._stop_event) as watcher:
            for line in process.stdout:
                output.append(line)
                self._write_log(line)
            return_code = process.wait()
        completed = subprocess.CompletedProcess(command, return_code, "".join(output), "")
        completed.stopped = watcher.stopped  # type: ignore[attr-defined]
        return completed

    def _write_log(self, text: str) -> None:
        if self._active_log is not None and text:
            with self._active_log.open("a", encoding="utf-8") as log:
                log.write(text)
                log.flush()
        if self._log_callback is not None and text:
            self._log_callback(text)

    @staticmethod
    def _processed_documents(project_path: Path) -> dict[str, str]:
        """Snapshot filename -> processed_at for the PDFs included in this build's input."""
        try:
            report = json.loads((project_path / "processed" / "report.json").read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}
        fallback = report.get("summary", {}).get("completed_at")
        return {
            item["filename"]: item.get("processed_at") or fallback
            for item in report.get("documents", [])
            if str(item.get("status", "")).startswith("PROCESSED") and (item.get("processed_at") or fallback)
        }

    @staticmethod
    def _configure_jsonl_input(settings_path: Path) -> None:
        value = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
        input_config = value.setdefault("input", {})
        storage = input_config.setdefault("storage", {})
        storage.update({"type": "file", "base_dir": "input"})
        input_config.update(
            {
                "type": "jsonl",
                # GraphRAG expands settings with string.Template before YAML parsing.
                "file_pattern": r".*\.jsonl$$",
                "id_column": "id",
                "title_column": "title",
                "text_column": "text",
            }
        )
        IndexingService._atomic_text(settings_path, yaml.safe_dump(value, allow_unicode=True, sort_keys=False))

    @staticmethod
    def _sync_input(project_path: Path, graph_root: Path) -> None:
        source = project_path / "processed" / "input.jsonl"
        if not source.is_file():
            raise ProjectError("找不到前處理輸出 input.jsonl")
        input_directory = graph_root / "input"
        input_directory.mkdir(exist_ok=True)
        destination = input_directory / "input.jsonl"
        handle, temporary_name = tempfile.mkstemp(dir=input_directory, prefix=".input-", suffix=".jsonl")
        os.close(handle)
        try:
            records = IndexingService.graph_input_records(
                [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()],
                project_page_headers(project_path),
            )
            with open(temporary_name, "w", encoding="utf-8") as target:
                target.writelines(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n" for record in records)
            os.replace(temporary_name, destination)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)

    @staticmethod
    def graph_input_records(
        records: list[dict[str, Any]], page_headers: PageHeaders | None = None,
        version: int = CHUNK_CONTEXT_VERSION,
    ) -> list[dict[str, Any]]:
        """Processed page records as GraphRAG input: continuation pages merged, heading context added.

        `page_headers` are the PDF running headers (`project_page_headers`) that give each page its path.
        """
        return contextualize_records(
            IndexingService._merge_continuation_records(records, page_headers), page_headers, version,
        )

    @staticmethod
    def _merge_continuation_records(
        records: list[dict[str, Any]], page_headers: PageHeaders | None = None,
    ) -> list[dict[str, Any]]:
        """Coalesce one neighboring page when its first chunk continues the same section.

        With `page_headers`, pages whose running headers show another topic, or a contents page
        next to a body page, are never coalesced: the merged record would take the first page's
        path (yanlin CHG p.2-3: the SRS warning of p.3 was labeled CONTENTS).
        """
        merged: list[dict[str, Any]] = []
        for record in records:
            # Copy: a merge appends to the previous record, which must not alter the caller's list.
            record = dict(record)
            page = record.get("page")
            if not isinstance(page, int):
                merged.append(record)
                continue
            previous = merged[-1] if merged else None
            previous_pages = list(previous.get("pages") or [previous.get("page")]) if previous else []
            first_line = next((line.strip() for line in str(record.get("text", "")).splitlines() if line.strip()), "")
            continues_section = (
                previous is not None
                and previous.get("document_id") == record.get("document_id")
                and previous.get("section_id") == record.get("section_id")
                and previous.get("section_path") == record.get("section_path")
                and " > " in str(record.get("section_path", ""))
                and isinstance(previous_pages[-1], int)
                and page == previous_pages[-1] + 1
                and record.get("block_id") == "b01"
                and IndexingService._first_nonempty_line(previous.get("text", ""))
                == str(previous.get("section_name", "")).strip()
                and first_line != str(record.get("section_name", "")).strip()
                and len(previous_pages) < IndexingService.MAX_CONTINUATION_PAGES
                and IndexingService._same_printed_section(page_headers, record.get("document_id"), previous_pages[-1], page)
            )
            if not continues_section:
                merged.append(record)
                continue
            previous["text"] = f'{previous.get("text", "")}\n\n{record.get("text", "")}'.strip()
            previous["pages"] = previous_pages + list(record.get("pages") or [page])
            page_labels = ", ".join(str(item) for item in previous["pages"])
            previous["title"] = f'{record.get("document_id", "")} - Pages {page_labels} - {previous.get("section_name", "")}'
        return merged

    @staticmethod
    def _same_printed_section(page_headers: PageHeaders | None, document_id: Any, first: Any, second: Any) -> bool:
        """False when the running headers of two pages show different topics or a contents/body boundary."""
        if not page_headers:
            return True
        headers = page_headers.get(str(document_id), {})
        left, right = headers.get(first), headers.get(second)
        if left is None or right is None:
            return True
        if left.toc != right.toc:
            return False
        return not (left.topic and right.topic and left.topic != right.topic)

    @staticmethod
    def _first_nonempty_line(text: str) -> str:
        return next((line.strip() for line in str(text).splitlines() if line.strip()), "")

    @staticmethod
    def preprocessing_needs_refresh(project_path: Path) -> bool:
        """Detect processed records created before the current section heading rules."""
        source = project_path / "processed" / "input.jsonl"
        if not source.is_file():
            return False
        return any(
            record.get("sectioning_version") != SECTIONING_FORMAT_VERSION
            for line in source.read_text(encoding="utf-8").splitlines()
            if line.strip()
            for record in (json.loads(line),)
        )

    def refresh_status(self, project_id: str) -> Project:
        """Make an INDEXED or STALE status agree with the files: queries need INDEXED (B-18).

        A graph whose input is out of date becomes STALE. A STALE project returns to INDEXED when
        its graph exists, every PDF is in it as last preprocessed, and the input checks pass.
        """
        project = self.projects.get(project_id)
        project_path = self.projects.path_for(project_id)
        if project.status == "INDEXED" and self.input_needs_rebuild(project_path):
            return self.projects.update_status(project_id, "STALE")
        if project.status == "STALE" and self._graph_covers_documents(project_path) and not (
            self.input_needs_rebuild(project_path)
        ):
            return self.projects.update_status(project_id, "INDEXED")
        return project

    def restore_current_graphs(self) -> None:
        """At startup, make STALE projects whose graph is current queryable without opening them."""
        for project in self.projects.list():
            if project.status == "STALE":
                try:
                    self.refresh_status(project.project_id)
                except (OSError, ValueError, KeyError, TypeError):
                    # A project with unreadable files stays STALE; it must not stop the app.
                    continue

    def _graph_covers_documents(self, project_path: Path) -> bool:
        graph_root = project_path / "graphrag"
        # input_needs_rebuild cannot judge a project that lacks either input file.
        if project_indexing_locked(project_path) or not all(path.is_file() for path in (
            graph_root / "output" / "entities.parquet", graph_root / "input" / "input.jsonl",
            project_path / "processed" / "input.jsonl",
        )):
            return False
        try:
            indexed = json.loads((graph_root / INDEXED_DOCUMENTS_FILE).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        sources = {path.name for path in (project_path / "source").glob("*") if path.suffix.lower() == ".pdf"}
        return bool(sources) and sources == set(indexed) and indexed == self._processed_documents(project_path)

    @staticmethod
    def input_needs_rebuild(project_path: Path) -> bool:
        """Detect an existing graph input that predates continuation-page coalescing."""
        source = project_path / "processed" / "input.jsonl"
        indexed = project_path / "graphrag" / "input" / "input.jsonl"
        if IndexingService.preprocessing_needs_refresh(project_path):
            return True
        if not source.is_file() or not indexed.is_file():
            return False
        current_records = [json.loads(line) for line in indexed.read_text(encoding="utf-8").splitlines() if line.strip()]
        source_records = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        legacy_records = IndexingService._merge_continuation_records(source_records)
        # Compare with the format the graph was built with: a newer format applies at the next
        # rebuild and must not block queries on an existing graph (F-87).
        built = max((int(record.get("chunk_context_version") or 0) for record in current_records), default=0)
        version = min(max(built, LEGACY_CONTEXT_VERSION), CHUNK_CONTEXT_VERSION)
        # A graph built before heading context (F-65) or before running-header paths (F-84 method 3)
        # stays usable; the next rebuild adds them. Marking it stale would block every query until
        # then. The checks that do not read the PDFs come first.
        current = IndexingService._without_context_version(current_records)
        if current == IndexingService._without_context_version(legacy_records):
            return False
        if current == IndexingService._without_context_version(IndexingService.graph_input_records(source_records, version=version)):
            return False
        expected = IndexingService.graph_input_records(source_records, project_page_headers(project_path), version)
        return current != IndexingService._without_context_version(expected)

    @staticmethod
    def _without_context_version(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{key: value for key, value in record.items() if key != "chunk_context_version"} for record in records]

    @staticmethod
    def _configure_graph_extraction(settings_path: Path) -> None:
        """Manual-oriented entity types and extraction prompt instead of GraphRAG's defaults (F-69)."""
        value = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
        configure_graph_extraction(value, settings_path.parent)
        IndexingService._atomic_text(settings_path, yaml.safe_dump(value, allow_unicode=True, sort_keys=False))

    @staticmethod
    def _configure_api_base(settings_path: Path, api_base_url: str) -> None:
        value = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
        for section in ("completion_models", "embedding_models"):
            for model in value.get(section, {}).values():
                model["api_base"] = api_base_url
        IndexingService._atomic_text(settings_path, yaml.safe_dump(value, allow_unicode=True, sort_keys=False))

    @staticmethod
    def _configure_models(
        settings_path: Path, chat_model: str, embedding_model: str,
        reasoning_effort: str | None = None,
    ) -> None:
        value = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
        for model in value.get("completion_models", {}).values():
            configure_completion_model(model, chat_model, reasoning_effort)
        for model in value.get("embedding_models", {}).values():
            configure_embedding_model(model, embedding_model)
        IndexingService._atomic_text(settings_path, yaml.safe_dump(value, allow_unicode=True, sort_keys=False))

    @staticmethod
    def _acquire_lock(path: Path) -> tuple[int, str | None]:
        """Take the project's indexing lock; return its descriptor and any stale owner found.

        The lock is an exclusive ``flock`` held for the whole build, so it disappears with the
        process even when ``finally`` never runs. A leftover file that nobody holds is stale and
        is taken over.
        """
        while True:
            try:
                descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o644)
                created = True
            except FileExistsError:
                try:
                    descriptor = os.open(path, os.O_RDWR)
                except FileNotFoundError:
                    continue
                created = False
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                os.close(descriptor)
                raise ProjectError("此專案已有建圖工作正在執行") from exc
            try:
                same_file = os.stat(path).st_ino == os.fstat(descriptor).st_ino
            except FileNotFoundError:
                same_file = False
            if same_file:
                break
            # The previous holder unlinked this file before we locked it; retry on the new path.
            os.close(descriptor)
        stale_lock = None
        if not created:
            previous = os.read(descriptor, 4096).decode("utf-8", errors="replace").strip()
            stale_lock = previous or "空白鎖檔"
        owner = json.dumps(
            {"pid": os.getpid(), "started_at": datetime.now(timezone.utc).isoformat()},
            ensure_ascii=False,
        )
        os.ftruncate(descriptor, 0)
        os.lseek(descriptor, 0, os.SEEK_SET)
        os.write(descriptor, owner.encode("utf-8"))
        os.fsync(descriptor)
        return descriptor, stale_lock

    @staticmethod
    def _failure_message(prefix: str, result: subprocess.CompletedProcess[str]) -> str:
        return f"{prefix}：{IndexingService._last_message(result) or f'exit {result.returncode}'}"

    @staticmethod
    def _last_message(result: subprocess.CompletedProcess[str]) -> str:
        lines = ((result.stderr or "") + "\n" + (result.stdout or "")).strip().splitlines()
        return lines[-1] if lines else ""

    @staticmethod
    def _write_result(path: Path, result: IndexingResult) -> None:
        IndexingService._atomic_text(path, json.dumps(asdict(result), ensure_ascii=False, indent=2) + "\n")

    @staticmethod
    def _atomic_text(path: Path, content: str) -> None:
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
