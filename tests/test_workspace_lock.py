import os
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from automotive_graphrag.app import create_app
from automotive_graphrag.connections import API_KEY_ENVIRONMENT_VARIABLE, ConnectionSettings
from automotive_graphrag.projects import ProjectStore

# [停用] 3D 儀表板分頁已移除
LOCKED_TABS = ("1 文件與建圖", "2 問答測試", "3 自動問答測試", "4 檢索實驗")


class WorkspaceLockTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name) / "projects"
        self.environment = patch.dict(os.environ, {API_KEY_ENVIRONMENT_VARIABLE: ""})
        self.environment.start()
        ProjectStore(self.root).create(
            project_id="L33-SM3E",
            display_name="L33 / SM3E",
            vehicle_name="L33",
            manual_version="SM3E",
        )
        self.app = create_app(self.root)
        self.workspace_tab_states = next(
            fn.fn for fn in self.app.fns.values()
            if getattr(fn.fn, "__name__", "") == "workspace_tab_states"
        )

    def tearDown(self) -> None:
        self.environment.stop()
        self.temporary_directory.cleanup()

    def test_tabs_start_locked(self) -> None:
        tab_states = {
            component.get_config().get("label"): component.get_config().get("interactive")
            for component in self.app.blocks.values()
            if hasattr(component, "get_config") and component.get_config().get("label") in LOCKED_TABS
        }
        self.assertEqual(tab_states, dict.fromkeys(LOCKED_TABS, False))

    def test_lock_reason_names_missing_project_and_api_key(self) -> None:
        banner, *tabs = self.workspace_tab_states(None)
        self.assertIn("尚未開啟專案", banner)
        self.assertIn("API Key 尚未設定", banner)
        self.assertTrue(all(tab.interactive is False for tab in tabs))

        banner, *tabs = self.workspace_tab_states("L33-SM3E")
        self.assertNotIn("尚未開啟專案", banner)
        self.assertIn("API Key 尚未設定", banner)
        self.assertTrue(all(tab.interactive is False for tab in tabs))

        banner, *tabs = self.workspace_tab_states("deleted-project")
        self.assertIn("目前開啟的專案已不存在", banner)

    def test_tabs_unlock_when_project_open_and_api_key_set(self) -> None:
        ConnectionSettings(self.root).save("https://api.openai.com/v1", "sk-test-1234")

        banner, *tabs = self.workspace_tab_states(None)
        self.assertIn("尚未開啟專案", banner)
        self.assertNotIn("API Key", banner)

        banner, *tabs = self.workspace_tab_states("L33-SM3E")
        self.assertIn("目前開啟專案", banner)
        self.assertTrue(all(tab.interactive is True for tab in tabs))

    def built_stale_project(self) -> tuple[ProjectStore, Path]:
        """A STALE project whose one PDF is in the graph as last preprocessed."""
        store = ProjectStore(self.root)
        project = store.path_for("L33-SM3E")
        record = json.dumps({
            "id": "p1", "title": "Manual p1", "text": "Body", "document_id": "Manual.pdf", "page": 1, "block_id": "b01",
            "section_id": "s", "section_name": "S", "section_path": "Manual > S", "sectioning_version": 2,
        }) + "\n"
        for folder in ("graphrag/input", "graphrag/output", "processed", "source"):
            (project / folder).mkdir(parents=True, exist_ok=True)
        (project / "processed/input.jsonl").write_text(record, encoding="utf-8")
        (project / "graphrag/input/input.jsonl").write_text(record, encoding="utf-8")
        (project / "graphrag/output/entities.parquet").write_bytes(b"x")
        (project / "source/Manual.pdf").write_bytes(b"%PDF")
        report = {"documents": [{"filename": "Manual.pdf", "status": "PROCESSED", "processed_at": "T1"}]}
        (project / "processed/report.json").write_text(json.dumps(report), encoding="utf-8")
        (project / "graphrag/indexed_documents.json").write_text(json.dumps({"Manual.pdf": "T1"}), encoding="utf-8")
        store.update_status("L33-SM3E", "STALE")
        return store, project

    def test_stale_project_with_a_current_graph_is_queryable_again(self) -> None:
        ConnectionSettings(self.root).save("https://api.openai.com/v1", "sk-test-1234")
        store, _ = self.built_stale_project()

        banner, *_ = self.workspace_tab_states("L33-SM3E")

        self.assertIn("狀態：INDEXED", banner)
        self.assertEqual([item.project_id for item in store.queryable_projects()], ["L33-SM3E"])
        # Restarting the admin app restores it too, without opening the project.
        store.update_status("L33-SM3E", "STALE")
        create_app(self.root)
        self.assertEqual(store.get("L33-SM3E").status, "INDEXED")

    def test_stale_project_stays_stale_unless_everything_is_in_the_graph(self) -> None:
        def write(path: str, text: str):
            return lambda project: (project / path).write_text(text, encoding="utf-8")

        old = '{"id": "p1", "text": "Body", "document_id": "Manual.pdf", "page": 1}\n'
        changes = {
            "pdf preprocessed again": write("graphrag/indexed_documents.json", '{"Manual.pdf": "T0"}'),
            "pdf not in the graph": write("source/New.pdf", "%PDF"),
            "removed pdf still in the graph": lambda project: (project / "source/Manual.pdf").unlink(),
            "no record of the built pdfs": lambda project: (project / "graphrag/indexed_documents.json").unlink(),
            "no graph": lambda project: (project / "graphrag/output/entities.parquet").unlink(),
            "no graph input": lambda project: (project / "graphrag/input/input.jsonl").unlink(),
            "graph input differs": write("graphrag/input/input.jsonl", old.replace("Body", "Other")),
            "old preprocessing format": write("processed/input.jsonl", old),
        }
        for name, change in changes.items():
            with self.subTest(name):
                store, project = self.built_stale_project()
                change(project)
                self.workspace_tab_states("L33-SM3E")
                self.assertEqual(store.get("L33-SM3E").status, "STALE")
                (project / "source/New.pdf").unlink(missing_ok=True)

    def test_old_index_with_continued_sections_is_marked_stale(self) -> None:
        store = ProjectStore(self.root)
        store.update_status("L33-SM3E", "INDEXED")
        ConnectionSettings(self.root).save("https://api.openai.com/v1", "sk-test-1234")
        project_path = store.path_for("L33-SM3E")
        records = [
            {"id": "p125", "title": "Manual p125", "text": "DeX 操控方式\n使用鍵盤滑鼠", "document_id": "Manual.pdf",
             "page": 125, "block_id": "b01", "section_id": "dex", "section_name": "DeX 操控方式",
             "section_path": "Manual > DeX 操控方式"},
            {"id": "p126", "title": "Manual p126", "text": "也可使用觸控板與螢幕鍵盤", "document_id": "Manual.pdf",
             "page": 126, "block_id": "b01", "section_id": "dex", "section_name": "DeX 操控方式",
             "section_path": "Manual > DeX 操控方式"},
        ]
        (project_path / "processed" / "input.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records), encoding="utf-8",
        )
        graph_input = project_path / "graphrag" / "input"
        graph_input.mkdir(parents=True)
        (graph_input / "input.jsonl").write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records), encoding="utf-8",
        )

        banner, *_ = self.workspace_tab_states("L33-SM3E")

        self.assertIn("狀態：STALE（需重新建圖）", banner)
        self.assertEqual(store.get("L33-SM3E").status, "STALE")


if __name__ == "__main__":
    unittest.main()
