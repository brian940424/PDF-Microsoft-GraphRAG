import base64
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import gradio as gr
import pymupdf

from automotive_graphrag.app import create_app
from automotive_graphrag.connections import ConnectionSettings
from automotive_graphrag.documents import DocumentService, matched_text_rects
from automotive_graphrag.projects import ProjectError, ProjectStore
from automotive_graphrag.vision import SCOPE_ALL, PageTranscription, VisionAbort, VisionSettings
from automotive_graphrag.vision_pages import PageList, parse_page_list, read_page_list, select_pages


def write_pdf(path: Path, texts: list[str]) -> None:
    document = pymupdf.open()
    for text in texts:
        page = document.new_page(width=595, height=842)
        if text:
            page.insert_text((72, 420), text, fontname="china-t")
    document.save(path)
    document.close()


class PageReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.store = ProjectStore(self.root / "projects")
        self.store.create(project_id="L33-SM3E", display_name="L33", vehicle_name="L33", manual_version="SM3E")
        self.pdf = self.root / "manual.pdf"
        write_pdf(self.pdf, ["第一頁原文", "", "第三頁原文"])
        self.service = DocumentService(self.store, page_analyzer=lambda image, page, language, settings: f"Vision {page}")
        self.service.import_pdfs("L33-SM3E", [self.pdf])
        self.service.preprocess("L33-SM3E")

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def records(self) -> dict[int, str]:
        path = self.store.path_for("L33-SM3E") / "processed" / "input.jsonl"
        return {item["page"]: item["text"] for item in map(json.loads, path.read_text(encoding="utf-8").splitlines())}

    def reviews(self):
        return {item.page: item for item in self.service.page_reviews("L33-SM3E", "manual.pdf")}

    def test_page_reviews_list_every_selected_page_with_its_source(self) -> None:
        reviews = self.reviews()

        self.assertEqual([reviews[page].source for page in (1, 2, 3)], ["text", "empty", "text"])
        self.assertEqual(reviews[1].text, "第一頁原文")
        self.assertFalse(reviews[1].reviewed or reviews[1].edited)

    def test_save_marks_reviewed_and_edit_reaches_graph_input(self) -> None:
        self.service.save_page_text("L33-SM3E", "manual.pdf", 1, "第一頁原文")
        review = self.service.save_page_text("L33-SM3E", "manual.pdf", 2, "  手動補上的空白頁內容  ")

        reviews = self.reviews()
        self.assertTrue(reviews[1].reviewed)
        self.assertFalse(reviews[1].edited)
        self.assertTrue(review.edited and review.reviewed)
        self.assertEqual(self.records()[2], "手動補上的空白頁內容")

    def test_saved_page_without_heading_keeps_the_previous_section(self) -> None:
        self.service.save_page_text("L33-SM3E", "manual.pdf", 1, "COMPONENT PARTS LOCATION\nFirst page body.")
        # Page 2 is empty; the heading continues across it as in preprocessing.
        self.service.save_page_text("L33-SM3E", "manual.pdf", 3, "Body continued on a later page.")

        path = self.store.path_for("L33-SM3E") / "processed" / "input.jsonl"
        sections = {item["page"]: item["section_name"] for item in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
        self.assertEqual(sections[1], "COMPONENT PARTS LOCATION")
        self.assertEqual(sections[3], "COMPONENT PARTS LOCATION")

    def test_reprocessing_keeps_edits_and_flags_changed_extraction(self) -> None:
        self.service.save_page_text("L33-SM3E", "manual.pdf", 1, "修正後的第一頁")
        self.service.save_page_text("L33-SM3E", "manual.pdf", 3, "第三頁原文")

        report = self.service.preprocess(
            "L33-SM3E", vision=VisionSettings(model="gpt-6-luna", scope=SCOPE_ALL, max_workers=1)
        )

        reviews = self.reviews()
        self.assertEqual(report.edited_pages, 1)
        self.assertEqual(self.records()[1], "修正後的第一頁")
        self.assertEqual(reviews[1].source, "vision")
        self.assertTrue(reviews[1].edited and reviews[1].source_changed)
        # A reviewed page without edits loses its mark when the extraction changes.
        self.assertEqual(self.records()[3], "Vision 3")
        self.assertFalse(reviews[3].reviewed)

    def test_reprocessing_with_same_extraction_keeps_review_mark(self) -> None:
        self.service.save_page_text("L33-SM3E", "manual.pdf", 3, "第三頁原文")

        self.service.preprocess("L33-SM3E")

        self.assertTrue(self.reviews()[3].reviewed)

    def test_revert_restores_extracted_text(self) -> None:
        self.service.save_page_text("L33-SM3E", "manual.pdf", 1, "修正後的第一頁")

        review = self.service.revert_page_text("L33-SM3E", "manual.pdf", 1)

        self.assertFalse(review.edited or review.reviewed)
        self.assertEqual(self.records()[1], "第一頁原文")
        self.assertFalse((self.store.path_for("L33-SM3E") / "processed" / "page_edits.json").exists())

    def test_edit_marks_indexed_document_as_changed(self) -> None:
        processed_at = self.service.list_documents("L33-SM3E")[0].processed_at
        graph = self.store.path_for("L33-SM3E") / "graphrag"
        graph.mkdir(exist_ok=True)
        (graph / "indexed_documents.json").write_text(json.dumps({"manual.pdf": processed_at}), encoding="utf-8")
        self.store.update_status("L33-SM3E", "INDEXED")
        self.assertTrue(self.service.list_documents("L33-SM3E")[0].indexed)

        self.service.save_page_text("L33-SM3E", "manual.pdf", 1, "修正後的第一頁")

        self.assertFalse(self.service.list_documents("L33-SM3E")[0].indexed)
        self.assertEqual(self.store.get("L33-SM3E").status, "STALE")

    def test_reimporting_pdf_drops_its_edits(self) -> None:
        self.service.save_page_text("L33-SM3E", "manual.pdf", 1, "修正後的第一頁")

        self.service.import_pdfs("L33-SM3E", [self.pdf])
        self.service.preprocess("L33-SM3E")

        self.assertEqual(self.records()[1], "第一頁原文")
        self.assertFalse(self.reviews()[1].edited)

    def test_rejects_pages_outside_the_processed_range(self) -> None:
        with self.assertRaises(ProjectError):
            self.service.save_page_text("L33-SM3E", "manual.pdf", 4, "x")
        with self.assertRaises(ProjectError):
            self.service.page_reviews("L33-SM3E", "missing.pdf")

    def test_retry_vision_fallbacks_stops_before_sending_pages(self) -> None:
        import threading

        vision = VisionSettings(model="gpt-6-luna", scope=SCOPE_ALL, max_workers=1)
        self.service.page_analyzer = lambda image, page, language, settings: (_ for _ in ()).throw(RuntimeError("x"))
        self.service.preprocess("L33-SM3E", vision=vision)
        sent: list[int] = []
        self.service.page_analyzer = lambda image, page, language, settings: sent.append(page) or f"Vision {page}"
        stop = threading.Event()
        stop.set()

        recovered, failing = self.service.retry_vision_fallbacks("L33-SM3E", "manual.pdf", vision, stop_event=stop)

        self.assertEqual((sent, recovered, failing), ([], [], [1, 2, 3]))

    def test_extract_page_again_and_render_image(self) -> None:
        vision = VisionSettings(model="gpt-6-luna")

        self.assertEqual(self.service.extract_page_text("L33-SM3E", "manual.pdf", 3), "第三頁原文")
        self.assertEqual(self.service.extract_page_text("L33-SM3E", "manual.pdf", 3, vision), "Vision 3")
        self.assertTrue(self.service.render_page_image("L33-SM3E", "manual.pdf", 1).startswith(b"\x89PNG"))
        # Re-extracting does not save anything.
        self.assertEqual(self.records()[3], "第三頁原文")

    def test_retry_vision_fallbacks_saves_recovered_pages(self) -> None:
        failing = {1, 3}
        attempts: list[int] = []

        def analyzer(image, page, language, settings):
            attempts.append(page)
            if page in failing:
                raise RuntimeError(f"timeout {page}")
            return PageTranscription(f"Vision {page}", {"prompt_tokens": 100, "completion_tokens": 10})

        self.service.page_analyzer = analyzer
        vision = VisionSettings(model="gpt-6-luna", scope=SCOPE_ALL, max_workers=1)
        self.service.preprocess("L33-SM3E", vision=vision)
        self.service.save_page_text("L33-SM3E", "manual.pdf", 1, "修正後的第一頁")
        self.assertEqual([self.reviews()[page].source for page in (1, 3)], ["fallback", "fallback"])

        failing = {1}
        attempts.clear()
        progress: list[tuple[int, int, str]] = []
        recovered, still_failing = self.service.retry_vision_fallbacks(
            "L33-SM3E", "manual.pdf", vision, progress_callback=lambda *update: progress.append(update),
        )
        self.assertEqual(progress, [(0, 2, "manual.pdf"), (1, 2, "manual.pdf"), (2, 2, "manual.pdf")])

        # Only the failed pages are sent again.
        self.assertEqual(sorted(attempts), [1, 3])
        self.assertEqual((recovered, still_failing), ([3], [1]))
        reviews = self.reviews()
        self.assertEqual((reviews[1].source, reviews[1].error), ("fallback", "timeout 1"))
        self.assertEqual((reviews[3].source, self.records()[3]), ("vision", "Vision 3"))
        # The manual edit on a still-failing page is untouched.
        self.assertEqual(self.records()[1], "修正後的第一頁")
        self.assertEqual(self.service.list_documents("L33-SM3E")[0].status, "PROCESSED_WITH_WARNINGS")
        # The retry's usage is added to the usage of the first preprocess.
        stored = json.loads((self.store.path_for("L33-SM3E") / "processed" / "report.json").read_text())["documents"][0]
        self.assertEqual(
            (stored["vision_prompt_tokens"], stored["vision_completion_tokens"], stored["vision_usage_pages"]),
            (200, 20, 2),
        )

        failing = set()
        self.assertEqual(self.service.retry_vision_fallbacks("L33-SM3E", "manual.pdf", vision), ([1], []))
        reviews = self.reviews()
        self.assertEqual(reviews[1].source, "vision")
        # A recovered page with a manual edit keeps the edit and is flagged.
        self.assertTrue(reviews[1].edited and reviews[1].source_changed)
        self.assertEqual(self.records()[1], "修正後的第一頁")
        # With no Vision failures left the warning status clears.
        self.assertEqual(self.service.list_documents("L33-SM3E")[0].status, "PROCESSED")
        with self.assertRaises(ProjectError):
            self.service.retry_vision_fallbacks("L33-SM3E", "manual.pdf", vision)

    def processed_lines(self) -> dict[tuple[str, int], list[str]]:
        """Every input.jsonl line as written, by (PDF, page)."""
        lines: dict[tuple[str, int], list[str]] = {}
        path = self.store.path_for("L33-SM3E") / "processed" / "input.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            lines.setdefault((record["document_id"], record["page"]), []).append(line)
        return lines

    def report(self, filename: str = "manual.pdf") -> dict:
        path = self.store.path_for("L33-SM3E") / "processed" / "report.json"
        return next(item for item in json.loads(path.read_text())["documents"] if item["filename"] == filename)

    def add_second_pdf(self) -> None:
        other = self.root / "other.pdf"
        write_pdf(other, [f"乙{page}" for page in range(1, 7)])
        self.service.import_pdfs("L33-SM3E", [other])
        self.service.preprocess("L33-SM3E", filenames=["other.pdf"])

    def test_page_list_changes_only_listed_pages_and_turns_them(self) -> None:
        self.add_second_pdf()
        # A correction written straight into input.jsonl, as in the r4 project file.
        path = self.store.path_for("L33-SM3E") / "processed" / "input.jsonl"
        path.write_text(path.read_text(encoding="utf-8").replace("第三頁原文", "直接寫入的修正"), encoding="utf-8")
        self.service.save_page_text("L33-SM3E", "manual.pdf", 1, "人工修正")
        self.service.save_page_text("L33-SM3E", "other.pdf", 3, "清單外的人工修正")
        before = self.processed_lines()
        shapes: dict[int, tuple[int, int]] = {}

        def analyzer(image, page, language, settings):
            pixmap = pymupdf.Pixmap(base64.b64decode(image))
            shapes[page] = (pixmap.width, pixmap.height)
            return f"NEW SECTION\n轉正 {page}"

        self.service.page_analyzer = analyzer
        page_list = PageList({"manual.pdf": (1,), "other.pdf": (2, 5)}, rotate=90)
        vision = VisionSettings(model="gpt-6-luna", max_workers=1)
        result = self.service.rerun_vision_pages("L33-SM3E", page_list, vision)

        self.assertEqual(result.completed, {"manual.pdf": [1], "other.pdf": [2, 5]})
        self.assertEqual((result.failed, result.remaining, result.skipped), ({}, 0, 0))
        self.assertTrue(all(width > height for width, height in shapes.values()))
        after = self.processed_lines()
        listed = {("manual.pdf", 1), ("other.pdf", 2), ("other.pdf", 5)}
        self.assertEqual({key: value for key, value in before.items() if key not in listed},
                         {key: value for key, value in after.items() if key not in listed})
        for key in listed:
            self.assertIn(f"轉正 {key[1]}", "".join(after[key]))
        # The correction of a listed page gives way to the new text and is named for checking.
        self.assertEqual(result.replaced_edits, {"manual.pdf": [1]})
        self.assertEqual(self.report()["edited_pages"], [])
        self.assertEqual(self.report("other.pdf")["edited_pages"], [3])
        previous = json.loads((path.parent / "vision-rerun-previous.json").read_text(encoding="utf-8"))
        self.assertEqual(previous, {"manual.pdf": {"1": "人工修正"}, "other.pdf": {"2": "乙2", "5": "乙5"}})

        # Later single-page runs and the page shown for checking use the same rotation.
        self.service.extract_page_text("L33-SM3E", "manual.pdf", 1, vision)
        self.assertGreater(*shapes[1])
        shown = pymupdf.Pixmap(self.service.render_page_image("L33-SM3E", "manual.pdf", 1))
        self.assertGreater(shown.width, shown.height)
        shown = pymupdf.Pixmap(self.service.render_page_image("L33-SM3E", "manual.pdf", 3))
        self.assertLess(shown.width, shown.height)

    def test_page_list_keeps_failed_pages_and_resumes(self) -> None:
        self.add_second_pdf()
        before = self.processed_lines()
        sent: list[int] = []
        stop = threading.Event()

        def analyzer(image, page, language, settings):
            sent.append(page)
            if page == 1:
                raise RuntimeError("timeout")
            if page == 2:
                return "  "
            if page == 4:
                stop.set()
            return f"轉正 {page}"

        self.service.page_analyzer = analyzer
        page_list = PageList({"other.pdf": (1, 2, 3, 4, 5, 6)}, rotate=90)
        vision = VisionSettings(model="gpt-6-luna", max_workers=1)
        result = self.service.rerun_vision_pages("L33-SM3E", page_list, vision, stop_event=stop)

        # Stopped after page 4: finished pages are saved, failed ones keep their text.
        self.assertEqual(sent, [1, 2, 3, 4])
        self.assertEqual((result.completed, result.remaining), ({"other.pdf": [3, 4]}, 2))
        self.assertEqual(result.failed, {"other.pdf": {1: "timeout", 2: "Vision 轉寫結果是空白"}})
        after = self.processed_lines()
        for page in (1, 2, 5, 6):
            self.assertEqual(after["other.pdf", page], before["other.pdf", page])
        self.assertEqual(self.service.pending_rerun_pages("L33-SM3E", page_list), {"other.pdf": [1, 2, 5, 6]})

        # A new service (the app was restarted) continues with the failed and unsent pages only.
        sent.clear()
        service = DocumentService(self.store, page_analyzer=lambda image, page, *_: sent.append(page) or f"第二次 {page}")
        result = service.rerun_vision_pages("L33-SM3E", page_list, vision)
        self.assertEqual((sent, result.skipped, result.remaining), ([1, 2, 5, 6], 2, 0))
        sent.clear()
        self.assertEqual(service.rerun_vision_pages("L33-SM3E", page_list, vision).skipped, 6)
        self.assertEqual(sent, [])
        service.rerun_vision_pages("L33-SM3E", page_list, vision, include_completed=True)
        self.assertEqual(sent, [1, 2, 3, 4, 5, 6])
        # The saved earlier text stays that from before the first rerun.
        previous = self.store.path_for("L33-SM3E") / "processed" / "vision-rerun-previous.json"
        self.assertEqual(json.loads(previous.read_text(encoding="utf-8"))["other.pdf"]["3"], "乙3")

    def test_page_list_stops_on_an_error_every_page_would_repeat(self) -> None:
        self.add_second_pdf()
        before = self.processed_lines()

        def analyzer(image, page, language, settings):
            raise VisionAbort("金鑰無效")

        self.service.page_analyzer = analyzer
        page_list = PageList({"manual.pdf": (1, 3), "other.pdf": (1, 2, 3)}, rotate=90)
        result = self.service.rerun_vision_pages("L33-SM3E", page_list, VisionSettings(model="m", max_workers=1))

        self.assertEqual((result.abort_reason, result.failed, result.remaining), ("金鑰無效", {"manual.pdf": {1: "金鑰無效"}}, 4))
        self.assertEqual(self.processed_lines(), before)

    def test_page_list_is_checked_before_any_page_is_sent(self) -> None:
        self.service.page_analyzer = lambda *_: self.fail("nothing may be sent")
        vision = VisionSettings(model="gpt-6-luna")
        for pages in ({"manual.pdf": (1, 9)}, {"manual.pdf": (1,), "missing.pdf": (1,)}):
            with self.subTest(pages=pages), self.assertRaises(ProjectError):
                self.service.rerun_vision_pages("L33-SM3E", PageList(pages, 90), vision)

    def test_read_and_select_page_list(self) -> None:
        path = self.root / "pages.json"
        path.write_text(json.dumps({
            "rotate_clockwise_degrees": 90, "pages": {"WW.pdf": [29, 27, 27], "ST.pdf": [12]},
            "mixed_orientation_not_included": {"EC.pdf": [40]},
        }), encoding="utf-8")
        page_list = read_page_list(path)
        self.assertEqual(page_list, PageList({"WW.pdf": (27, 29), "ST.pdf": (12,)}, 90))
        self.assertEqual(select_pages(page_list, " ").total, 3)
        self.assertEqual(select_pages(page_list, "ww 27; ST.pdf 12"), PageList({"WW.pdf": (27,), "ST.pdf": (12,)}, 90))
        for text in ("WW 28", "EC 40", "WW", "27, 29"):
            with self.subTest(text=text), self.assertRaises(ProjectError):
                select_pages(page_list, text)
        for value in ([], {}, {"pages": {}}, {"pages": {"A.pdf": [0]}}, {"pages": {"A.pdf": ["1"]}},
                      {"pages": {"A.pdf": [1]}, "rotate_clockwise_degrees": 45}):
            with self.subTest(value=value), self.assertRaises(ProjectError):
                parse_page_list(value)


class PageReviewUiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name) / "projects"
        store = ProjectStore(self.root)
        store.create(project_id="L33-SM3E", display_name="L33", vehicle_name="L33", manual_version="SM3E")
        write_pdf(store.path_for("L33-SM3E") / "source" / "A.pdf", ["甲頁", "", "丙頁"])
        DocumentService(store).preprocess("L33-SM3E")
        app = create_app(self.root)
        self.functions = {getattr(fn.fn, "__name__", ""): fn.fn for fn in app.fns.values()}

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_filter_save_and_step_through_pages(self) -> None:
        refresh = self.functions["review_refresh"]
        page, image, text, info = refresh("L33-SM3E", "A.pdf", "全部", None)
        self.assertEqual((page, text), (1, "甲頁"))
        self.assertEqual(image.size[0] > 0, True)
        self.assertIn("**A.pdf　第 1 頁**", info)
        self.assertIn("⬜ 未檢查", info)

        save_next = self.functions["review_save_next"]
        message, page, _, text, _ = save_next("L33-SM3E", "A.pdf", "全部", 1, "甲頁（修正）")
        self.assertIn("已標示為手動修改", message)
        # Saving moves on to the next page matching the filter.
        self.assertEqual((page, text), (2, ""))
        page, *_ = refresh("L33-SM3E", "A.pdf", "已修改", 3)
        self.assertEqual(page, 1)
        self.assertEqual(refresh("L33-SM3E", "A.pdf", "未檢查", 1)[0], 2)

        # With the "unchecked" filter the saved page drops out and the next unchecked page follows.
        message, page, *_ = save_next("L33-SM3E", "A.pdf", "未檢查", 2, "")
        self.assertEqual(page, 3)
        message, page, *_ = save_next("L33-SM3E", "A.pdf", "全部", 3, "丙頁")
        self.assertEqual(page, 3)
        self.assertIn("已是最後一頁", message)
        self.assertIn("沒有符合「未檢查」的頁面", refresh("L33-SM3E", "A.pdf", "未檢查", 1)[3])
        self.assertEqual(self.functions["review_previous_page"]("L33-SM3E", "A.pdf", "全部", 3)[0], 2)
        # A failed save stays on the page.
        message, *rest = save_next("L33-SM3E", None, "全部", 1, "x")
        self.assertTrue(message.startswith("❌"))

    def test_retry_vision_button_requires_a_vision_model(self) -> None:
        retry = self.functions["review_retry_vision"]
        # Outputs: status, progress, review screen, page, image, text, info, filter, then the job buttons.
        (message, *rest), = list(retry("L33-SM3E", "A.pdf", "全部", 1, None, "__vision_disabled__", None))
        self.assertTrue(message.startswith("❌"))
        self.assertEqual(len(rest), 9)
        (message, *_), = list(retry("L33-SM3E", None, "全部", 1, None, None, None))
        self.assertTrue(message.startswith("❌"))

    def test_page_list_is_summarised_and_needs_a_vision_model(self) -> None:
        path = self.root.parent / "pages.json"
        path.write_text(json.dumps({"rotate_clockwise_degrees": 90, "pages": {"A.pdf": [1, 3]}}), encoding="utf-8")
        summary = self.functions["page_list_summary"]
        self.assertIn("已完成 0 頁、未完成 2 頁：A p.1、3", summary("L33-SM3E", str(path), ""))
        self.assertIn("未完成 1 頁", summary("L33-SM3E", str(path), "A 3"))
        self.assertTrue(summary("L33-SM3E", str(path), "B 3").startswith("❌"))
        self.assertEqual(summary("L33-SM3E", None, ""), "")
        path.write_text(json.dumps({"rotate_clockwise_degrees": 0, "pages": {"A.pdf": [1]}}), encoding="utf-8")
        self.assertIn("共 1 本 1 頁，不旋轉｜已完成 0 頁", summary("L33-SM3E", str(path), ""))

        rerun = self.functions["rerun_listed_pages"]
        (message, *_), = list(rerun("L33-SM3E", None, "", False, None, None))
        self.assertIn("匯入頁碼清單", message)
        (message, *_), = list(rerun("L33-SM3E", str(path), "", False, "__vision_disabled__", None))
        self.assertIn("請先選擇 Vision 模型", message)

    def test_page_list_button_reports_finished_and_failed_pages(self) -> None:
        path = self.root.parent / "pages.json"
        path.write_text(json.dumps({"rotate_clockwise_degrees": 90, "pages": {"A.pdf": [1, 3]}}), encoding="utf-8")
        original = DocumentService.rerun_vision_pages

        def analyzer(image, page, language, settings):
            if page == 3:
                raise RuntimeError("timeout")
            return "轉正甲頁"

        def rerun(service, *args, **kwargs):
            service.page_analyzer = analyzer
            return original(service, *args, **kwargs)

        with (
            mock.patch.object(DocumentService, "rerun_vision_pages", rerun),
            mock.patch.object(ConnectionSettings, "get_api_key", return_value="sk-test"),
            mock.patch.object(ConnectionSettings, "available_chat_models", return_value=["gpt-6-luna"]),
        ):
            updates = list(self.functions["rerun_listed_pages"](
                "L33-SM3E", str(path), "", False, "gpt-6-luna", None, "low",
            ))

        message = updates[-1][0]
        self.assertIn("1 頁成功、1 頁失敗", message)
        self.assertIn("A p.3：timeout", message)
        self.assertIn("未完成 1 頁：A p.3", self.functions["page_list_summary"]("L33-SM3E", str(path), ""))
        self.assertEqual(self.functions["review_refresh"]("L33-SM3E", "A.pdf", "全部", 1)[2], "轉正甲頁")
        self.assertEqual(self.functions["review_refresh"]("L33-SM3E", "A.pdf", "全部", 3)[2], "丙頁")

    def test_options_table_rows_choose_the_reviewed_pdf(self) -> None:
        write_pdf(ProjectStore(self.root).path_for("L33-SM3E") / "source" / "B.pdf", ["乙頁", "乙二"])
        rows = [["A.pdf", 3, 0, 0, 0, 0, 0, 2], ["B.pdf", 2, 0, 0, 0, 0, 0, 1]]
        sync = self.functions["review_sync"]

        filename, page, _, text, info, filter_update = sync("L33-SM3E", rows, None, "全部", None)
        # Filter choices carry page counts; A.pdf has a blank page 2 and no Vision failures,
        # so a newly reviewed PDF opens on the blank/error filter.
        self.assertEqual((filename, page, text), ("A.pdf", 2, ""))
        self.assertEqual(filter_update["value"], "空白／錯誤")
        self.assertIn(("全部（3）", "全部"), filter_update["choices"])
        self.assertIn(("空白／錯誤（1）", "空白／錯誤"), filter_update["choices"])
        self.assertIn(("Vision 失敗（0）", "Vision 失敗"), filter_update["choices"])
        page, _, text, _ = self.functions["review_refresh"]("L33-SM3E", "A.pdf", "全部", None, rows)
        self.assertEqual((page, text), (1, "甲頁"))
        # Editing the table while A.pdf stays listed keeps the PDF, page and editor text.
        result = sync("L33-SM3E", rows, "A.pdf", "全部", 3)
        self.assertFalse(isinstance(result[0], str))
        self.assertFalse(isinstance(result[3], str))
        # A PDF no longer in the table falls back to the first row.
        self.assertEqual(sync("L33-SM3E", rows[1:], "A.pdf", "全部", 3)[:2], ("B.pdf", 1))
        # After preprocessing (force) the filter resets to the default, so the blank page comes up.
        self.assertEqual(sync("L33-SM3E", rows, "A.pdf", "全部", 3, force=True)[:2], ("A.pdf", 2))

        pick = self.functions["review_pick"]
        clicked = gr.SelectData(None, {"index": [1, 5], "value": 0, "row_value": rows[1]})
        filename, page, _, text, info, _ = pick("L33-SM3E", rows, "A.pdf", "全部", clicked)
        self.assertEqual((filename, page, text), ("B.pdf", 1, "乙頁"))
        self.assertIn("尚未前處理", info)
        # Clicking a cell of the PDF already under review (e.g. to edit a margin) changes nothing.
        same = gr.SelectData(None, {"index": [1, 5], "value": 0, "row_value": rows[1]})
        self.assertTrue(all(not isinstance(value, str) for value in pick("L33-SM3E", rows, "B.pdf", "全部", same)))

    def test_review_shades_margins_from_unsaved_table_and_keeps_editor_text(self) -> None:
        rows = [["A.pdf", 3, 0, 0, 0, 10, 0, 2]]
        page, image, text, info = self.functions["review_refresh"]("L33-SM3E", "A.pdf", "全部", None, rows)
        self.assertEqual((page, text), (1, "甲頁"))
        self.assertGreater(image.size[0], 0)
        self.assertIn("右 59.5 pt", info)
        self.assertIn("與上次前處理不同", info)
        # Without table values the saved (zero) margins apply and nothing is shaded.
        self.assertNotIn("忽略範圍", self.functions["review_page_view"]("L33-SM3E", "A.pdf", 1)[2])

        # Editing the table redraws the image but leaves the editor alone for preprocessed PDFs.
        *_, image, text, info, _ = self.functions["review_sync"]("L33-SM3E", rows, "A.pdf", "全部", 1)
        self.assertGreater(image.size[0], 0)
        self.assertFalse(isinstance(text, str))
        self.assertIn("右 59.5 pt", info)
        rows[0][4], rows[0][5] = 60, 50
        self.assertIn("❌ 忽略比例", self.functions["review_sync"]("L33-SM3E", rows, "A.pdf", "全部", 1)[4])

    def test_pdf_not_yet_preprocessed_previews_clipped_text_layer(self) -> None:
        store = ProjectStore(self.root)
        source = store.path_for("L33-SM3E") / "source" / "B.pdf"
        document = pymupdf.open()
        for _ in range(3):
            page = document.new_page(width=612, height=792)
            page.insert_text((52, 300), "Body text", fontname="helv")
            page.insert_text((575, 100), "TAB", fontname="helv")
        document.save(source)
        document.close()

        rows = [["B.pdf", 3, 0, 0, 0, 8, 1, 2]]
        page, _, text, info = self.functions["review_refresh"]("L33-SM3E", "B.pdf", "全部", None, rows)
        # Only pages inside the table's range (indexes 1–2) are listed.
        self.assertEqual((page, text), (2, "Body text"))
        self.assertEqual(self.functions["review_previous_page"]("L33-SM3E", "B.pdf", "全部", 2, rows)[0], 2)
        self.assertIn("｜ 尚未前處理", info)
        self.assertIn("**裁掉文字**：`TAB`", info)
        *_, text, _, _ = self.functions["review_sync"]("L33-SM3E", [["B.pdf", 3, 0, 0, 0, 0, 1, 2]], "B.pdf", "全部", 2)
        self.assertEqual(text, "Body text\nTAB")
        message, page, *_ = self.functions["review_save_next"]("L33-SM3E", "B.pdf", "全部", 2, "x", rows)
        self.assertIn("尚未前處理", message)
        self.assertFalse(isinstance(page, int))

    def test_review_is_read_only_after_indexing_until_reprocess_is_requested(self) -> None:
        mode = self.functions["review_mode_view"]
        locked, reprocess, preprocess, vision, retry, text_layer, revert, save_next, text, *settings, page_list = mode("L33-SM3E")
        # Preprocessed but not yet in the graph: the full preprocessing review.
        self.assertFalse(locked)
        self.assertFalse(reprocess["visible"])
        self.assertEqual(preprocess["elem_classes"], [])
        self.assertEqual(save_next["value"], "儲存並前往下一頁 ▶")
        self.assertTrue(text["interactive"])

        store = ProjectStore(self.root)
        processed_at = DocumentService(store).list_documents("L33-SM3E")[0].processed_at
        graph = store.path_for("L33-SM3E") / "graphrag"
        graph.mkdir(parents=True, exist_ok=True)
        (graph / "indexed_documents.json").write_text(json.dumps({"A.pdf": processed_at}), encoding="utf-8")

        locked, reprocess, preprocess, vision, retry, text_layer, revert, save_next, text, *settings, page_list = mode("L33-SM3E")
        # Indexed: only previous/next stay, the editor and Vision settings are read-only,
        # and 開始前處理 gives way to 重新前處理.
        self.assertTrue(locked)
        self.assertTrue(reprocess["visible"])
        for button in (preprocess, vision, retry, text_layer, revert, page_list):
            self.assertEqual(button["elem_classes"], ["mode-hidden"])
        self.assertEqual(save_next["value"], "下一頁 ▶")
        self.assertFalse(text["interactive"])
        self.assertTrue(all(not setting["interactive"] for setting in settings))

        # 下一頁 only steps through pages; nothing is saved.
        message, page, _, text_value, _ = self.functions["review_save_next"](
            "L33-SM3E", "A.pdf", "全部", 1, "不該被儲存", None, True,
        )
        self.assertEqual((message, page, text_value), ("", 2, ""))
        self.assertEqual(self.functions["review_refresh"]("L33-SM3E", "A.pdf", "全部", 1)[2], "甲頁")
        self.assertIn("已是最後一頁", self.functions["review_save_next"]("L33-SM3E", "A.pdf", "全部", 3, "", None, True)[0])
        # The table refresh after 下一頁 keeps the PDF selection; resetting it to the (empty)
        # pending PDFs would hide the review section.
        _, rows, targets, _ = self.functions["document_view_keeping_options"]("L33-SM3E")
        self.assertIsInstance(rows, type(gr.skip()))
        self.assertIsInstance(targets, type(gr.skip()))

        # 重新前處理 restores the preprocessing interface.
        locked, reprocess, preprocess, *_rest, save_next, text, _, _, _, _ = mode("L33-SM3E", True)
        self.assertFalse(locked)
        self.assertFalse(reprocess["visible"])
        self.assertEqual(preprocess["elem_classes"], [])
        self.assertEqual(save_next["value"], "儲存並前往下一頁 ▶")
        self.assertTrue(text["interactive"])

    def test_settings_and_review_section_is_open_whenever_pdfs_are_selected(self) -> None:
        update = self.functions["processing_section_update"]
        self.assertEqual((update("L33-SM3E", ["A.pdf"]).visible, update("L33-SM3E", ["A.pdf"]).open), (True, True))
        self.assertEqual(update("L33-SM3E", []).visible, False)
        write_pdf(ProjectStore(self.root).path_for("L33-SM3E") / "source" / "B.pdf", ["乙頁"])
        self.assertEqual(update("L33-SM3E", ["A.pdf", "B.pdf"]).open, True)
        _, section = self.functions["processing_options_view"]("L33-SM3E", ["B.pdf"], None)
        self.assertEqual((section.visible, section.open), (True, True))

if __name__ == "__main__":
    unittest.main()


class EvidenceHighlightTests(unittest.TestCase):
    def test_marks_only_the_lines_aligned_with_the_evidence(self) -> None:
        document = pymupdf.open()
        page = document.new_page()
        page.insert_text((72, 72), "WARNING: keep away from heat")
        page.insert_text((72, 100), "Check the brake fluid level")
        page.insert_text((72, 128), "WARNING: wear eye protection now")

        rects = matched_text_rects(page, "Section > Brake\nWARNING: wear eye protection now")

        self.assertEqual(len(rects), 1)
        self.assertGreater(rects[0].y0, 110)
        self.assertEqual(matched_text_rects(page, ""), [])
        self.assertEqual(matched_text_rects(page, "WARNING: fire"), [])
