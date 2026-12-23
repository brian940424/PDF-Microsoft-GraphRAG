import csv
import json
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr

from automotive_graphrag.app import create_app
from automotive_graphrag.cases import CaseService
from automotive_graphrag.evaluation.source_scoring import strip_citations
from automotive_graphrag.evidence import Evidence, evidence_id_from_row
from automotive_graphrag.projects import ProjectError, ProjectStore
from automotive_graphrag.querying import QueryResult
from automotive_graphrag.portal import (
    UserPortalService, citation_summary, create_portal_app, evidence_table_rows, streaming_answer_text,
)


class StoredQueries:
    def __init__(self, results: list[QueryResult]) -> None:
        self.results = results
        self.calls: list[tuple[str, str, str]] = []
        self.options: list[dict[str, object]] = []

    def history(self, project_id: str) -> list[QueryResult]:
        return [item for item in self.results if item.project_id == project_id]

    def ask(
        self, project_id: str, question: str, method: str = "local", source: str | None = None,
        **options: object,
    ) -> QueryResult:
        self.calls.append((project_id, question, method))
        self.options.append({"source": source, **options})
        return replace(self.results[0], project_id=project_id, question=question, method=method)


class CaseServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.store = ProjectStore(self.root / "projects")
        self.store.create(
            project_id="L33-SM3E",
            display_name="L33 / SM3E",
            vehicle_name="L33",
            manual_version="SM3E",
        )
        now = datetime.now(timezone.utc).isoformat()
        source = Evidence(
            evidence_id="E1",
            rank=1,
            context_id="1",
            text_unit_id="tu-1",
            chunk_id="chunk-1",
            section_id="WW",
            section_name="Wiper",
            document_id="WW.pdf",
            page=25,
            block_id="b01",
            text="檢查雨刷保險絲",
        )
        self.query = QueryResult(
            query_id="query-1",
            project_id="L33-SM3E",
            question="雨刷不會動",
            method="local",
            status="COMPLETED",
            answer="先檢查保險絲。",
            error=None,
            started_at=now,
            completed_at=now,
            duration_seconds=0.1,
            evidence=(source,),
        )
        self.service = CaseService(self.store, StoredQueries([self.query]))  # type: ignore[arg-type]

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_save_uses_persisted_query_and_preserves_evidence(self) -> None:
        record = self.service.save_query("L33-SM3E", "query-1", "後續追蹤")

        self.assertEqual(record.question, "雨刷不會動")
        self.assertEqual(record.evidence[0].document_id, "WW.pdf")
        self.assertEqual(self.service.list("L33-SM3E"), [record])

    def test_rejects_unknown_or_duplicate_query(self) -> None:
        with self.assertRaisesRegex(ProjectError, "找不到"):
            self.service.save_query("L33-SM3E", "invented")
        self.service.save_query("L33-SM3E", "query-1")
        with self.assertRaisesRegex(ProjectError, "已加入"):
            self.service.save_query("L33-SM3E", "query-1")

    def test_export_writes_json_and_csv(self) -> None:
        self.service.save_query("L33-SM3E", "query-1", "追蹤")

        json_path, csv_path = self.service.export("L33-SM3E")

        self.assertEqual(json.loads(json_path.read_text(encoding="utf-8"))[0]["query_id"], "query-1")
        with csv_path.open(encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(rows[0]["note"], "追蹤")

    def test_portal_binds_query_to_enabled_indexed_project(self) -> None:
        self.store.update_status("L33-SM3E", "INDEXED")
        queries = StoredQueries([self.query])
        portal = UserPortalService(self.store, queries)  # type: ignore[arg-type]

        result = portal.ask("L33-SM3E", "新的維修問題")

        self.assertEqual(result.project_id, "L33-SM3E")
        self.assertEqual(queries.calls, [("L33-SM3E", "新的維修問題", "local")])
        self.assertEqual(queries.options[-1], {
            "source": "portal",
            "chat_model": None,
            "response_type": "Single Paragraph",
            "reasoning_effort": "medium",
        })
        self.store.set_portal_defaults("L33-SM3E", {
            "method": "auto",
            "chat_model": "gpt-6-luna",
            "reasoning_effort": "high",
            "response_type": "List of 3-7 Points",
        })
        portal.ask("L33-SM3E", "另一個問題")
        self.assertEqual(queries.calls[-1], ("L33-SM3E", "另一個問題", "auto"))
        self.assertEqual(queries.options[-1], {
            "source": "portal",
            "chat_model": "gpt-6-luna",
            "response_type": "List of 3-7 Points",
            "reasoning_effort": "high",
        })
        self.store.set_enabled("L33-SM3E", False)
        with self.assertRaisesRegex(ProjectError, "未啟用"):
            portal.ask("L33-SM3E", "不可執行")
        self.assertEqual(len(queries.calls), 2)

    def test_portal_forwards_the_answer_chunk_callback(self) -> None:
        self.store.update_status("L33-SM3E", "INDEXED")
        queries = StoredQueries([self.query])
        portal = UserPortalService(self.store, queries)  # type: ignore[arg-type]

        portal.ask("L33-SM3E", "串流問題", on_answer_chunk=print)

        self.assertIs(queries.options[-1]["on_answer_chunk"], print)

    def test_streaming_answer_hides_citations_and_a_citation_still_being_written(self) -> None:
        self.assertEqual(streaming_answer_text("鎖緊至 25 N·m [Data: Sources (12)]。"), "鎖緊至 25 N·m。")
        self.assertEqual(streaming_answer_text("鎖緊至 25 N·m [Data: Sour"), "鎖緊至 25 N·m")
        self.assertEqual(streaming_answer_text("先拆下蓋板"), "先拆下蓋板")

    def test_user_and_admin_apps_expose_separate_controls(self) -> None:
        portal_app = create_portal_app(self.root / "portal-projects")
        admin_app = create_app(self.root / "admin-projects")

        portal_labels = {
            component.get_config().get("label")
            for component in portal_app.blocks.values()
            if hasattr(component, "get_config")
        }
        admin_labels = {
            component.get_config().get("label")
            for component in admin_app.blocks.values()
            if hasattr(component, "get_config")
        }
        self.assertIn("車型／專案", portal_labels)
        self.assertIn("維修問題", portal_labels)
        self.assertIn("檢索到的手冊段落", portal_labels)
        self.assertIn("案例 JSON", portal_labels)
        self.assertNotIn("LiteLLM Base URL", portal_labels)
        self.assertIn("LiteLLM Base URL", admin_labels)
        self.assertIn("前台使用者預設查詢設定（依專案）", admin_labels)
        self.assertIn("預設搜尋策略", admin_labels)
        self.assertIn("預設回答模型", admin_labels)
        self.assertIn("預設推理深度（僅支援推理深度的模型）", admin_labels)
        self.assertIn("預設回答格式", admin_labels)
        portal_defaults_section = next(
            component.get_config()
            for component in admin_app.blocks.values()
            if hasattr(component, "get_config")
            and component.get_config().get("label") == "前台使用者預設查詢設定（依專案）"
        )
        self.assertNotIn("static-section", portal_defaults_section.get("elem_classes", []))
        self.assertNotIn("車型／專案", admin_labels)
        portal_project_dropdowns = [
            component.get_config()
            for component in portal_app.blocks.values()
            if hasattr(component, "get_config")
            and component.get_config().get("label") == "車型／專案"
        ]
        admin_project_dropdowns = [
            component.get_config()
            for component in admin_app.blocks.values()
            if hasattr(component, "get_config")
            and component.get_config().get("label") == "選擇專案"
        ]
        self.assertTrue(portal_project_dropdowns)
        self.assertTrue(admin_project_dropdowns)
        self.assertTrue(all(config.get("allow_custom_value") for config in portal_project_dropdowns))
        # 管理後台只能從清單選擇專案（含「+ 新增專案...」），不接受手動輸入
        self.assertFalse(any(config.get("allow_custom_value") for config in admin_project_dropdowns))

    def test_portal_auto_selects_the_only_queryable_project_and_enables_buttons(self) -> None:
        root = self.root / "single-project-portal"
        store = ProjectStore(root)
        store.create(
            project_id="L33-SM3E",
            display_name="L33 / SM3E",
            vehicle_name="L33",
            manual_version="SM3E",
        )
        store.update_status("L33-SM3E", "INDEXED")

        app = create_portal_app(root)
        configs = [
            component.get_config()
            for component in app.blocks.values()
            if hasattr(component, "get_config")
        ]
        project_dropdown = next(config for config in configs if config.get("label") == "車型／專案")
        ask_button = next(config for config in configs if config.get("value") == "送出問題")
        regenerate_button = next(config for config in configs if config.get("value") == "重新生成（略過快取）")

        self.assertEqual(project_dropdown.get("value"), "L33-SM3E")
        self.assertTrue(ask_button.get("interactive"))
        self.assertTrue(regenerate_button.get("interactive"))

    def test_portal_pulls_citation_markers_out_of_the_answer(self) -> None:
        answer = "優先度第 1 為 U1000。[Data: Sources (773); Relationships (7198)]"
        evidence = [
            Evidence(
                evidence_id="E1", rank=1, context_id="773", text_unit_id="tu-773", chunk_id="c-773",
                section_id="BRC", section_name="BRC", document_id="MA.pdf", page=412, block_id="b1",
                text="U1000 CAN COMM CIRCUIT",
            ),
        ]

        self.assertEqual(strip_citations(answer), "優先度第 1 為 U1000。")
        self.assertEqual(
            citation_summary(answer, evidence),
            "**引用頁碼：** MA.pdf 第 412 頁  \n"
            "**引用證據：** `E1`",
        )
        self.assertEqual(citation_summary("沒有引用的回答", evidence), "")
        # 引用對不到檢索到的段落時，仍顯示原始標記
        self.assertEqual(
            citation_summary("回答。[Data: Reports (5)]", evidence), "**引用標記：** `[Data: Reports (5)]`",
        )

    def test_portal_evidence_table_puts_cited_evidence_first(self) -> None:
        def item(evidence_id: str, context_id: str, page: int) -> Evidence:
            return Evidence(
                evidence_id=evidence_id, rank=int(evidence_id[1:]), context_id=context_id, text_unit_id=f"tu-{context_id}",
                chunk_id=f"c-{context_id}", section_id="BR", section_name="BR", document_id="BR.pdf", page=page,
                block_id="b1", text="text",
            )

        evidence = [item("E1", "681", 11), item("E2", "682", 12), item("E3", "737", 49)]
        ordered, rows, cited_ids = evidence_table_rows("厚度 11.0 mm。[Data: Sources (737)]", evidence)

        self.assertEqual([value.evidence_id for value in ordered], ["E3", "E1", "E2"])
        self.assertEqual(rows, [["E3（引用段落）", "BR.pdf", "49"], ["E1", "BR.pdf", "11"], ["E2", "BR.pdf", "12"]])
        self.assertEqual(cited_ids, {"E3"})
        self.assertEqual([evidence_id_from_row(row) for row in rows], ["E3", "E1", "E2"])
        self.assertIsNone(evidence_id_from_row([]))

    def test_portal_ask_lists_cited_evidence_first(self) -> None:
        # 回答處理函式整段跑過一次：表格元件與排序函式同名時曾在查詢後出錯
        from types import SimpleNamespace
        from unittest import mock

        from automotive_graphrag import portal

        root = self.root / "ask-portal"
        store = ProjectStore(root)
        store.create(project_id="P1", display_name="P1", vehicle_name="L33", manual_version="SM3E")
        store.update_status("P1", "INDEXED")
        evidence = [
            Evidence(
                evidence_id=evidence_id, rank=rank, context_id=context_id, text_unit_id=f"tu-{context_id}",
                chunk_id=f"c-{context_id}", section_id="BR", section_name="BR", document_id="BR.pdf", page=None,
                block_id="b1", text="text",
            )
            for rank, (evidence_id, context_id) in enumerate([("E1", "681"), ("E2", "737")], start=1)
        ]
        result = SimpleNamespace(
            status="COMPLETED", answer="厚度 11.0 mm。[Data: Sources (737)]", evidence=evidence, method="basic",
            execution_metadata={}, duration_seconds=1.0, query_cache_hit=False, query_id="q1", error=None,
        )
        with mock.patch.object(portal.UserPortalService, "ask", lambda self, *args, **kwargs: result):
            app = create_portal_app(root)
            functions = {getattr(block.fn, "__name__", ""): block.fn for block in app.fns.values()}
            *_, outputs = functions["ask"]("P1", "厚度？", False, progress=lambda *args, **kwargs: None)

        self.assertIn("**引用證據：** `E2`", outputs[0])
        self.assertEqual(outputs[2], [["E2（引用段落）", "BR.pdf", "—"], ["E1", "BR.pdf", "—"]])
        self.assertTrue(outputs[4].startswith("### [E2] BR.pdf — GraphRAG 社群報告（無單一 PDF 頁碼）（引用段落）\n"))
        self.assertEqual(outputs[3], "E2")

        # Clicking a row of the evidence table selects that evidence.
        values = outputs[-3]
        click = gr.SelectData(None, {"index": [1, 1], "value": "BR.pdf", "row_value": ["E1", "BR.pdf", "—"]})
        selected, detail, *_ = functions["select_evidence_row"]("P1", values, click)
        self.assertEqual(selected, "E1")
        self.assertTrue(detail.startswith("### [E1] BR.pdf"))

    def test_portal_page_load_lists_projects_indexed_after_startup(self) -> None:
        root = self.root / "late-index-portal"
        store = ProjectStore(root)
        store.create(
            project_id="L33-SM3E",
            display_name="L33 / SM3E",
            vehicle_name="L33",
            manual_version="SM3E",
        )
        app = create_portal_app(root)
        store.update_status("L33-SM3E", "INDEXED")

        load_events = [
            function for function in app.fns.values()
            if any(event == "load" for _target, event in function.targets)
        ]
        self.assertEqual(len(load_events), 1)
        dropdown = load_events[0].fn(None)

        self.assertEqual(dropdown.choices, [("L33 / SM3E｜L33｜SM3E", "L33-SM3E")])
        self.assertEqual(dropdown.value, "L33-SM3E")


if __name__ == "__main__":
    unittest.main()
