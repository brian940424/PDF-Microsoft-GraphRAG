import fcntl
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from automotive_graphrag.connections import ConnectionSettings, ConnectionTestResult
from automotive_graphrag.documents import SECTIONING_FORMAT_VERSION
from automotive_graphrag.indexing import IndexingService, condense_indexing_log, parse_indexing_progress
from automotive_graphrag.projects import ProjectError, ProjectStore


class FakeGraphRag:
    def __init__(self, fail_index: bool = False) -> None:
        self.commands: list[list[str]] = []
        self.fail_index = fail_index

    def __call__(self, command: list[str]) -> subprocess.CompletedProcess[str]:
        self.commands.append(command)
        root = Path(command[command.index("--root") + 1])
        if "init" in command:
            (root / "prompts").mkdir(exist_ok=True)
            (root / "settings.yaml").write_text(
                "input: {}\n"
                "completion_models:\n  default_completion_model: {}\n"
                "embedding_models:\n  default_embedding_model: {}\n",
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(command, 0, "initialized\n", "")
        if self.fail_index:
            (root / "output").mkdir(exist_ok=True)
            (root / "output" / "partial.txt").write_text("partial")
            return subprocess.CompletedProcess(command, 2, "", "index failed\n")
        (root / "output").mkdir(exist_ok=True)
        (root / "output" / "entities.parquet").write_bytes(b"index")
        return subprocess.CompletedProcess(command, 0, "index complete\n", "")


class IndexingServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.store = ProjectStore(Path(self.temporary_directory.name) / "projects")
        self.store.create(
            project_id="L33-SM3E",
            display_name="L33 / SM3E",
            vehicle_name="L33",
            manual_version="SM3E",
        )
        project_path = self.store.path_for("L33-SM3E")
        (project_path / "processed" / "input.jsonl").write_text(json.dumps({
            "id": "p1", "title": "Page", "text": "content",
            "sectioning_version": SECTIONING_FORMAT_VERSION,
        }) + "\n")
        self.store.update_status("L33-SM3E", "READY")
        self.connections = ConnectionSettings(
            self.store.root,
            lambda base_url, key: ConnectionTestResult(True, "ok"),
        )
        self.connections.save("https://api.openai.com/v1", "test-key")
        self.metadata_projects: list[str] = []

    def build_metadata(self, project_id: str) -> None:
        self.metadata_projects.append(project_id)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_initialize_uses_cli_and_configures_jsonl_input(self) -> None:
        runner = FakeGraphRag()
        service = IndexingService(
            self.store,
            runner,
            connection_settings=self.connections,
            metadata_builder=self.build_metadata,
        )

        settings_path = service.initialize("L33-SM3E")

        self.assertIn("init", runner.commands[0])
        self.assertEqual(runner.commands[0][runner.commands[0].index("--model") + 1], "gpt-6-luna")
        self.assertEqual(
            runner.commands[0][runner.commands[0].index("--embedding") + 1],
            "text-embedding-3-small",
        )
        settings = yaml.safe_load(settings_path.read_text())
        self.assertEqual(settings["input"]["type"], "jsonl")
        self.assertEqual(settings["input"]["file_pattern"], r".*\.jsonl$$")
        self.assertEqual(settings["input"]["storage"]["base_dir"], "input")
        self.assertEqual(
            settings["completion_models"]["default_completion_model"]["api_base"],
            "https://api.openai.com/v1",
        )
        self.assertEqual(settings["completion_models"]["default_completion_model"]["model"], "gpt-6-luna")
        self.assertEqual(
            settings["embedding_models"]["default_embedding_model"]["model"],
            "text-embedding-3-small",
        )
        graph_input = settings_path.parent / "input" / "input.jsonl"
        self.assertIn('"id":"p1"', graph_input.read_text())
        extraction = settings["extract_graph"]
        self.assertIn("DIAGNOSTIC_CODE", extraction["entity_types"])
        self.assertNotIn("person", [kind.lower() for kind in extraction["entity_types"]])
        self.assertTrue(Path(extraction["prompt"]).is_absolute())
        self.assertIn("{input_text}", Path(extraction["prompt"]).read_text(encoding="utf-8"))

    def test_sync_input_merges_one_continuation_page_and_preserves_both_page_numbers(self) -> None:
        project_path = self.store.path_for("L33-SM3E")
        graph_root = project_path / "graphrag"
        records = [
            {"id": "p125", "title": "Manual - Page 125 - DeX", "text": "DeX 操控方式\n使用外接鍵盤與滑鼠。",
             "document_id": "Manual.pdf", "page": 125, "block_id": "b01", "section_id": "dex",
             "section_name": "DeX 操控方式", "section_path": "Manual > DeX 操控方式",
             "sectioning_version": SECTIONING_FORMAT_VERSION},
            {"id": "p126", "title": "Manual - Page 126 - DeX 操控方式", "text": "也可使用裝置作為觸控板，或使用螢幕鍵盤。",
             "document_id": "Manual.pdf", "page": 126, "block_id": "b01", "section_id": "dex",
             "section_name": "DeX 操控方式", "section_path": "Manual > DeX 操控方式",
             "sectioning_version": SECTIONING_FORMAT_VERSION},
            {"id": "p127", "title": "Manual - Page 127 - 連接裝置", "text": "連接裝置\n另節內容。",
             "document_id": "Manual.pdf", "page": 127, "block_id": "b01", "section_id": "connect",
             "section_name": "連接裝置", "section_path": "Manual > 連接裝置",
             "sectioning_version": SECTIONING_FORMAT_VERSION},
        ]
        (project_path / "processed" / "input.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records), encoding="utf-8",
        )
        graph_input = graph_root / "input"
        graph_input.mkdir(parents=True)
        (graph_input / "input.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records), encoding="utf-8",
        )

        self.assertTrue(IndexingService.input_needs_rebuild(project_path))

        IndexingService._sync_input(project_path, graph_root)

        indexed = [json.loads(line) for line in (graph_root / "input" / "input.jsonl").read_text().splitlines()]
        self.assertFalse(IndexingService.input_needs_rebuild(project_path))
        self.assertEqual([item["id"] for item in indexed], ["p125", "p127"])
        self.assertEqual(indexed[0]["pages"], [125, 126])
        self.assertIn("觸控板", indexed[0]["text"])
        self.assertIn("螢幕鍵盤", indexed[0]["text"])
        self.assertEqual(indexed[0]["page"], 125)
        self.assertEqual(indexed[1]["page"], 127)
        self.assertNotIn("pages", indexed[1])

    def test_graph_input_built_before_heading_context_is_not_stale(self) -> None:
        project_path = self.store.path_for("L33-SM3E")
        records = [
            {"id": "p216", "title": "T", "text": "AV CONTROL UNIT\nReference Value\nINFOID:1\nPHYSICAL VALUES\nBody.",
             "document_id": "AV.pdf", "page": 216, "block_id": "b01", "section_id": "AV", "section_name": "AV",
             "section_path": "AV", "sectioning_version": SECTIONING_FORMAT_VERSION},
            {"id": "p217", "title": "T", "text": "| 25 (G) | Reverse signal | Battery voltage |",
             "document_id": "AV.pdf", "page": 217, "block_id": "b01", "section_id": "AV", "section_name": "AV",
             "section_path": "AV", "sectioning_version": SECTIONING_FORMAT_VERSION},
        ]
        (project_path / "processed" / "input.jsonl").write_text(
            "".join(json.dumps(item) + "\n" for item in records), encoding="utf-8",
        )
        graph_input = project_path / "graphrag" / "input"
        graph_input.mkdir(parents=True)
        legacy = IndexingService._merge_continuation_records(records)
        (graph_input / "input.jsonl").write_text("".join(json.dumps(item) + "\n" for item in legacy), encoding="utf-8")

        self.assertFalse(IndexingService.input_needs_rebuild(project_path))

        IndexingService._sync_input(project_path, project_path / "graphrag")
        indexed = [json.loads(line) for line in (graph_input / "input.jsonl").read_text().splitlines()]
        self.assertTrue(indexed[1]["text"].startswith("AV > AV CONTROL UNIT > Reference Value > PHYSICAL VALUES\n\n"))
        self.assertFalse(IndexingService.input_needs_rebuild(project_path))

        (graph_input / "input.jsonl").write_text(json.dumps({**legacy[0], "text": "other"}) + "\n", encoding="utf-8")
        self.assertTrue(IndexingService.input_needs_rebuild(project_path))

    def test_graph_input_built_with_the_previous_context_format_is_not_stale(self) -> None:
        project_path = self.store.path_for("L33-SM3E")
        records = [{
            "id": "p1", "title": "T", "text": "BRAKE PEDAL\nInspection\nINFOID:1\nBody.\nRevision: July 2013",
            "document_id": "BR.pdf", "page": 1, "block_id": "b01", "section_id": "BR", "section_name": "BR",
            "section_path": "BR", "sectioning_version": SECTIONING_FORMAT_VERSION,
        }]
        (project_path / "processed" / "input.jsonl").write_text(json.dumps(records[0]) + "\n", encoding="utf-8")
        graph_input = project_path / "graphrag" / "input"
        graph_input.mkdir(parents=True)
        old = IndexingService.graph_input_records(records, version=3)
        self.assertNotEqual(old[0]["text"], IndexingService.graph_input_records(records)[0]["text"])
        (graph_input / "input.jsonl").write_text(json.dumps(old[0]) + "\n", encoding="utf-8")
        self.assertFalse(IndexingService.input_needs_rebuild(project_path))

        (graph_input / "input.jsonl").write_text(json.dumps({**old[0], "text": "other"}) + "\n", encoding="utf-8")
        self.assertTrue(IndexingService.input_needs_rebuild(project_path))

    def test_sync_input_limits_continuation_merge_to_two_pages(self) -> None:
        project_path = self.store.path_for("L33-SM3E")
        graph_root = project_path / "graphrag"
        rows = [
            {"id": f"p{page}", "title": "T", "text": f"continued {page}", "document_id": "M.pdf",
             "page": page, "block_id": "b01", "section_id": "s", "section_name": "Section",
             "section_path": "M > Section", "sectioning_version": SECTIONING_FORMAT_VERSION}
            for page in (1, 2, 3)
        ]
        (project_path / "processed" / "input.jsonl").write_text(
            "".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8",
        )

        IndexingService._sync_input(project_path, graph_root)

        indexed = [json.loads(line) for line in (graph_root / "input" / "input.jsonl").read_text().splitlines()]
        self.assertEqual([item["page"] for item in indexed], [1, 2, 3])
        self.assertTrue(all("pages" not in item for item in indexed))

    def test_preprocessing_refresh_is_required_for_old_sectioning_records(self) -> None:
        project_path = self.store.path_for("L33-SM3E")
        source = project_path / "processed" / "input.jsonl"
        source.write_text('{"id":"old","text":"content"}\n', encoding="utf-8")

        self.assertTrue(IndexingService.preprocessing_needs_refresh(project_path))
        self.assertTrue(IndexingService.input_needs_rebuild(project_path))

        source.write_text(json.dumps({"id": "new", "text": "content", "sectioning_version": SECTIONING_FORMAT_VERSION}) + "\n")
        self.assertFalse(IndexingService.preprocessing_needs_refresh(project_path))

    def test_build_requires_reprocessing_when_sectioning_format_is_old(self) -> None:
        project_path = self.store.path_for("L33-SM3E")
        (project_path / "processed" / "input.jsonl").write_text('{"id":"old","text":"content"}\n')
        service = IndexingService(
            self.store, FakeGraphRag(), connection_settings=self.connections, metadata_builder=self.build_metadata
        )

        with self.assertRaisesRegex(ProjectError, "重新預處理 PDF"):
            service.build("L33-SM3E")

    def test_successful_build_sets_indexed_and_saves_result(self) -> None:
        runner = FakeGraphRag()
        service = IndexingService(
            self.store,
            runner,
            connection_settings=self.connections,
            metadata_builder=self.build_metadata,
        )

        result = service.build("L33-SM3E")

        self.assertIn(["-m", "automotive_graphrag.graphrag_index", "index"], [command[1:4] for command in runner.commands])
        self.assertEqual(result.status, "INDEXED")
        self.assertEqual(self.store.get("L33-SM3E").status, "INDEXED")
        self.assertTrue((self.store.path_for("L33-SM3E") / "graphrag" / "output" / "entities.parquet").is_file())
        self.assertEqual(service.last_result("L33-SM3E"), result)
        self.assertEqual(self.metadata_projects, ["L33-SM3E"])
        self.assertFalse((self.store.path_for("L33-SM3E") / "graphrag" / ".indexing.lock").exists())

    def test_build_reports_passages_graphrag_failed_to_extract(self) -> None:
        log = self.store.path_for("L33-SM3E") / "graphrag" / "logs" / "indexing-engine.log"
        log.parent.mkdir(parents=True)
        log.write_text("error extracting graph\n" * 3, encoding="utf-8")
        new_lines: list[str] = []

        class Runner(FakeGraphRag):
            def __call__(self, command: list[str]) -> subprocess.CompletedProcess[str]:
                if "index" in command:
                    with log.open("a", encoding="utf-8") as handle:
                        handle.writelines(new_lines)
                return super().__call__(command)

        service = self.service(Runner())
        # Failures of an earlier build stay in the log and are not counted again.
        self.assertEqual(service.build("L33-SM3E").last_message, "index complete")

        new_lines += ["E - error extracting graph\n", "E - error extracting graph\n", "E - error generating community report\n"]
        result = service.build("L33-SM3E")
        self.assertEqual(result.status, "INDEXED")
        self.assertIn("2 個段落抽取失敗、1 份社群報告產生失敗", result.last_message)

    def test_successful_build_records_indexed_documents(self) -> None:
        processed = self.store.path_for("L33-SM3E") / "processed"
        (processed / "report.json").write_text(
            json.dumps(
                {
                    "summary": {"completed_at": "2026-01-01T00:00:00+00:00"},
                    "documents": [
                        {"filename": "WW.pdf", "status": "PROCESSED", "processed_at": "2026-01-02T00:00:00+00:00"},
                        {"filename": "PG.pdf", "status": "ERROR"},
                    ],
                }
            )
        )
        service = IndexingService(
            self.store, FakeGraphRag(), connection_settings=self.connections, metadata_builder=self.build_metadata
        )

        service.build("L33-SM3E")

        indexed = json.loads((self.store.path_for("L33-SM3E") / "graphrag" / "indexed_documents.json").read_text())
        self.assertEqual(indexed, {"WW.pdf": "2026-01-02T00:00:00+00:00"})

    def test_failed_build_keeps_previous_indexed_documents(self) -> None:
        indexed_path = self.store.path_for("L33-SM3E") / "graphrag" / "indexed_documents.json"
        indexed_path.write_text('{"WW.pdf": "old"}')
        service = IndexingService(
            self.store, FakeGraphRag(fail_index=True), connection_settings=self.connections, metadata_builder=self.build_metadata
        )

        service.build("L33-SM3E")

        self.assertEqual(json.loads(indexed_path.read_text()), {"WW.pdf": "old"})

    def test_condensed_log_keeps_progress_and_drops_table_dumps(self) -> None:
        log = "\n".join([
            "Starting pipeline with workflows: a, b",
            "Starting workflow: a",
            "  1 / 3 ...",
            "  2 / 3 ......",
            "  3 / 3 .........",
            "Workflow complete: a",
            "WorkflowFunctionOutput(result=[{'id': 'x'}], stop=False)",
            "",
            "Starting workflow: b",
            "WorkflowFunctionOutput(result=   id  title",
            "0  x  y",
            "[1 rows x 2 columns], stop=False)",
            "  1 / 2 ...",
            "x" * 800,
        ])

        condensed = condense_indexing_log(log)

        self.assertEqual(condensed.splitlines()[:6], [
            "Starting pipeline with workflows: a, b", "Starting workflow: a", "  3 / 3",
            "Workflow complete: a", "Starting workflow: b", "  1 / 2",
        ])
        self.assertNotIn("WorkflowFunctionOutput", condensed)
        self.assertNotIn("rows x", condensed)
        self.assertTrue(condensed.endswith(" …"))
        self.assertLess(len(condensed.splitlines()[-1]), 510)
        self.assertEqual(parse_indexing_progress(log).completed_workflows, 1)

    def test_condensed_log_is_bounded_to_its_tail(self) -> None:
        log = "\n".join(f"line {index}" for index in range(5000))

        condensed = condense_indexing_log(log, max_chars=200)

        self.assertTrue(condensed.startswith("…\nline "))
        self.assertTrue(condensed.endswith("line 4999"))
        self.assertLessEqual(len(condensed), 205)

    def test_parse_indexing_progress_counts_workflows_and_item_progress(self) -> None:
        log = (
            "Starting pipeline with workflows: load_input_documents, extract_graph, finalize_graph, embed\n"
            "Starting workflow: load_input_documents\n"
            "\n"
            "Workflow complete: load_input_documents\n"
            "Starting workflow: extract_graph\n"
            "  5 / 10 .....\n"
        )

        progress = parse_indexing_progress(log)

        self.assertEqual((progress.completed_workflows, progress.total_workflows), (1, 4))
        self.assertEqual(progress.current_workflow, "extract_graph")
        self.assertAlmostEqual(progress.fraction, 1.5 / 4)
        self.assertEqual(parse_indexing_progress("").fraction, 0.0)

    def test_build_uses_selected_gpt6_luna_model(self) -> None:
        runner = FakeGraphRag()
        service = IndexingService(
            self.store,
            runner,
            connection_settings=self.connections,
            metadata_builder=self.build_metadata,
        )

        result = service.build("L33-SM3E", chat_model="gpt-6-luna")

        self.assertEqual(result.status, "INDEXED")
        settings = yaml.safe_load(
            (self.store.path_for("L33-SM3E") / "graphrag" / "settings.yaml").read_text()
        )
        completion_model = settings["completion_models"]["default_completion_model"]
        self.assertEqual(completion_model["model"], "gpt-6-luna")
        self.assertEqual(completion_model["call_args"]["reasoning_effort"], "medium")
        self.assertNotIn("temperature", completion_model["call_args"])

    def test_indexed_project_can_be_rebuilt_with_selected_model(self) -> None:
        self.store.update_status("L33-SM3E", "INDEXED")
        runner = FakeGraphRag()
        service = IndexingService(
            self.store,
            runner,
            connection_settings=self.connections,
            metadata_builder=self.build_metadata,
        )

        result = service.build("L33-SM3E", chat_model="gpt-6-luna")

        self.assertEqual(result.status, "INDEXED")
        self.assertEqual(self.store.get("L33-SM3E").status, "INDEXED")
        self.assertFalse(
            (self.store.path_for("L33-SM3E") / "graphrag" / ".last-successful-output").exists()
        )

    def test_failed_rebuild_restores_last_successful_output(self) -> None:
        graph_root = self.store.path_for("L33-SM3E") / "graphrag"
        (graph_root / "settings.yaml").write_text("input: {}\n")
        output = graph_root / "output"
        output.mkdir()
        (output / "previous.parquet").write_bytes(b"previous")
        self.store.update_status("L33-SM3E", "INDEXED")
        service = IndexingService(
            self.store,
            FakeGraphRag(fail_index=True),
            connection_settings=self.connections,
            metadata_builder=self.build_metadata,
        )

        result = service.build("L33-SM3E")

        self.assertEqual(result.status, "FAILED")
        self.assertEqual(result.last_message, "index failed")
        self.assertEqual(self.store.get("L33-SM3E").status, "FAILED")
        self.assertEqual((output / "previous.parquet").read_bytes(), b"previous")
        self.assertFalse((output / "partial.txt").exists())

    def service(self, runner: FakeGraphRag | None = None) -> IndexingService:
        return IndexingService(
            self.store,
            runner or FakeGraphRag(),
            connection_settings=self.connections,
            metadata_builder=self.build_metadata,
        )

    def test_existing_lock_prevents_duplicate_index_job(self) -> None:
        lock = self.store.path_for("L33-SM3E") / "graphrag" / ".indexing.lock"
        lock.write_text('{"pid": 1}')

        with lock.open("r") as holder:
            fcntl.flock(holder, fcntl.LOCK_EX)
            with self.assertRaisesRegex(ProjectError, "正在執行"):
                self.service().build("L33-SM3E")

        self.assertEqual(self.store.get("L33-SM3E").status, "READY")
        self.assertEqual(lock.read_text(), '{"pid": 1}')

    def test_lock_held_by_another_process_prevents_index_job(self) -> None:
        lock = self.store.path_for("L33-SM3E") / "graphrag" / ".indexing.lock"
        holder = self._spawn_lock_holder(lock)
        try:
            with self.assertRaisesRegex(ProjectError, "正在執行"):
                self.service().build("L33-SM3E")
        finally:
            holder.kill()
            holder.wait()

    def test_empty_stale_lock_is_replaced(self) -> None:
        graph_root = self.store.path_for("L33-SM3E") / "graphrag"
        (graph_root / ".indexing.lock").write_text("")

        result = self.service().build("L33-SM3E")

        self.assertEqual(result.status, "INDEXED")
        self.assertIn("已清除過期的建圖鎖", (graph_root / "indexing.log").read_text(encoding="utf-8"))
        self.assertFalse((graph_root / ".indexing.lock").exists())

    def test_lock_left_by_killed_build_process_is_replaced(self) -> None:
        graph_root = self.store.path_for("L33-SM3E") / "graphrag"
        lock = graph_root / ".indexing.lock"
        holder = self._spawn_lock_holder(lock)
        holder.send_signal(signal.SIGKILL)
        holder.wait()
        self.assertIn(f'"pid": {holder.pid}', lock.read_text())

        result = self.service().build("L33-SM3E")

        self.assertEqual(result.status, "INDEXED")
        self.assertIn(f'"pid": {holder.pid}', (graph_root / "indexing.log").read_text(encoding="utf-8"))

    def test_startup_recovery_fails_orphaned_build_and_restores_output(self) -> None:
        graph_root = self.store.path_for("L33-SM3E") / "graphrag"
        output = graph_root / "output"
        backup = graph_root / ".last-successful-output"
        backup.mkdir()
        (backup / "previous.parquet").write_bytes(b"previous")
        output.mkdir()
        (output / "text_units.parquet").write_bytes(b"partial")
        (graph_root / ".indexing.lock").write_text("")
        self.store.update_status("L33-SM3E", "INDEXING")

        recovered = self.service().recover_interrupted_builds()

        self.assertEqual(recovered, ["L33-SM3E"])
        self.assertEqual(self.store.get("L33-SM3E").status, "FAILED")
        self.assertEqual((output / "previous.parquet").read_bytes(), b"previous")
        self.assertFalse((output / "text_units.parquet").exists())
        self.assertFalse(backup.exists())
        self.assertFalse((graph_root / ".indexing.lock").exists())
        last = self.service().last_result("L33-SM3E")
        self.assertEqual(last.status, "FAILED")
        self.assertIn("中斷", last.last_message)
        self.assertEqual(self.service().build("L33-SM3E").status, "INDEXED")

    def test_startup_recovery_keeps_build_with_live_lock_holder(self) -> None:
        graph_root = self.store.path_for("L33-SM3E") / "graphrag"
        self.store.update_status("L33-SM3E", "INDEXING")
        holder = self._spawn_lock_holder(graph_root / ".indexing.lock")
        try:
            self.assertEqual(self.service().recover_interrupted_builds(), [])
        finally:
            holder.kill()
            holder.wait()

        self.assertEqual(self.store.get("L33-SM3E").status, "INDEXING")

    @staticmethod
    def _spawn_lock_holder(lock: Path) -> subprocess.Popen[str]:
        """Run a process that takes the indexing lock like a build and then sleeps."""
        script = (
            "import sys, time\n"
            "from pathlib import Path\n"
            "from automotive_graphrag.indexing import IndexingService\n"
            "IndexingService._acquire_lock(Path(sys.argv[1]))\n"
            "print('locked', flush=True)\n"
            "time.sleep(60)\n"
        )
        process = subprocess.Popen(
            [sys.executable, "-c", script, str(lock)],
            stdout=subprocess.PIPE,
            text=True,
            env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        )
        assert process.stdout is not None
        if process.stdout.readline().strip() != "locked":
            process.kill()
            raise AssertionError("lock holder failed to start")
        return process

    def test_build_rejects_project_that_is_not_ready(self) -> None:
        self.store.update_status("L33-SM3E", "UPLOADED")

        with self.assertRaisesRegex(ProjectError, "不允許建圖"):
            IndexingService(
                self.store,
                FakeGraphRag(),
                connection_settings=self.connections,
                metadata_builder=self.build_metadata,
            ).build("L33-SM3E")

    def test_build_rejects_unsupported_model(self) -> None:
        with self.assertRaisesRegex(ProjectError, "不支援的建圖模型"):
            IndexingService(
                self.store,
                FakeGraphRag(),
                connection_settings=self.connections,
                metadata_builder=self.build_metadata,
            ).build("L33-SM3E", chat_model="unsupported-model")


if __name__ == "__main__":
    unittest.main()
