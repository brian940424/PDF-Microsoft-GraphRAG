import base64
import io
import json
import tempfile
import threading
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import pymupdf

from automotive_graphrag.documents import DocumentService
from automotive_graphrag.projects import ProjectError, ProjectStore
from automotive_graphrag.vision import (
    SCOPE_ALL,
    SCOPE_FIGURES,
    PageTranscription,
    VisionAbort,
    VisionSettings,
    analyze_page,
    detect_document_language,
    page_needs_vision,
    serialize_result,
    system_prompt,
)


def write_pdf(path: Path) -> None:
    """Page 1: text only; page 2: text and an illustration; page 3: no text layer (like a scan)."""
    document = pymupdf.open()
    document.new_page(width=595, height=842).insert_text((72, 420), "雨刷馬達拆卸步驟說明", fontname="china-t")
    page = document.new_page(width=595, height=842)
    page.insert_text((72, 100), "雨刷連桿位置圖", fontname="china-t")
    page.draw_circle((300, 420), 80)
    document.new_page(width=595, height=842)
    document.save(path)
    document.close()


class RecordingAnalyzer:
    def __init__(self, fail_pages: dict[int, Exception] | None = None) -> None:
        self.fail_pages = fail_pages or {}
        self.calls: list[tuple[int, str | None]] = []
        self.images: list[str] = []
        self.lock = threading.Lock()

    def __call__(self, image: str, page_number: int, language: str | None, settings: VisionSettings) -> str:
        with self.lock:
            self.calls.append((page_number, language))
            self.images.append(image)
        if page_number in self.fail_pages:
            raise self.fail_pages[page_number]
        return f"Vision 第 {page_number} 頁"


class VisionPreprocessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.store = ProjectStore(self.root / "projects")
        self.store.create(project_id="L33-SM3E", display_name="L33", vehicle_name="L33", manual_version="SM3E")
        self.pdf = self.root / "manual.pdf"
        write_pdf(self.pdf)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def preprocess(self, analyzer: RecordingAnalyzer, scope: str = SCOPE_FIGURES, max_workers: int = 4):
        service = DocumentService(self.store, page_analyzer=analyzer)
        service.import_pdfs("L33-SM3E", [self.pdf])
        report = service.preprocess(
            "L33-SM3E", vision=VisionSettings(model="gpt-6-luna", scope=scope, max_workers=max_workers)
        )
        processed = self.store.path_for("L33-SM3E") / "processed"
        records = {
            record["page"]: record["text"]
            for record in map(json.loads, (processed / "input.jsonl").read_text(encoding="utf-8").splitlines())
        }
        document_report = json.loads((processed / "report.json").read_text(encoding="utf-8"))["documents"][0]
        return report, records, document_report

    def test_figures_scope_sends_only_illustrated_and_textless_pages(self) -> None:
        analyzer = RecordingAnalyzer()

        report, records, document_report = self.preprocess(analyzer)

        self.assertEqual(sorted(page for page, _ in analyzer.calls), [2, 3])
        self.assertEqual(records, {1: "雨刷馬達拆卸步驟說明", 2: "Vision 第 2 頁", 3: "Vision 第 3 頁"})
        self.assertEqual((report.vision_model, report.vision_pages, report.vision_fallback_pages), ("gpt-6-luna", 2, 0))
        self.assertEqual(report.empty_pages, 0)
        self.assertEqual(document_report["vision_pages"], [2, 3])
        self.assertEqual(document_report["status"], "PROCESSED")
        self.assertTrue(base64.b64decode(analyzer.images[0]).startswith(b"\x89PNG"))

    def test_all_scope_sends_every_page_with_detected_language(self) -> None:
        analyzer = RecordingAnalyzer()

        _, records, _ = self.preprocess(analyzer, scope=SCOPE_ALL)

        self.assertEqual(sorted(analyzer.calls), [(1, None), (2, None), (3, None)])
        self.assertEqual(records[1], "Vision 第 1 頁")

    def test_failed_page_falls_back_to_text_layer(self) -> None:
        analyzer = RecordingAnalyzer({2: ValueError("bad json")})

        report, records, document_report = self.preprocess(analyzer)

        self.assertEqual(records[2], "雨刷連桿位置圖")
        self.assertEqual(report.vision_fallback_pages, 1)
        self.assertEqual(document_report["vision_fallback_pages"], [{"page": 2, "error": "bad json"}])
        self.assertEqual(document_report["status"], "PROCESSED_WITH_WARNINGS")

    def test_abort_error_stops_further_requests(self) -> None:
        analyzer = RecordingAnalyzer({2: VisionAbort("HTTP 401"), 3: VisionAbort("HTTP 401")})

        report, records, document_report = self.preprocess(analyzer, max_workers=1)

        self.assertEqual(analyzer.calls, [(2, None)])
        self.assertEqual(report.vision_abort_reason, "HTTP 401")
        self.assertEqual(report.vision_fallback_pages, 2)
        # The textless page has no fallback text, so it counts as empty.
        self.assertEqual(sorted(records), [1, 2])
        self.assertEqual(report.empty_pages, 1)

    def test_reported_token_usage_is_summed_into_reports(self) -> None:
        usage = {2: {"prompt_tokens": 1500, "completion_tokens": 400}, 3: {"prompt_tokens": 1200, "completion_tokens": 100}}

        def analyzer(image: str, page_number: int, language: str | None, settings: VisionSettings) -> str:
            return PageTranscription(f"Vision 第 {page_number} 頁 ", usage[page_number])

        report, records, document_report = self.preprocess(analyzer)

        self.assertEqual(records[2], "Vision 第 2 頁")
        expected = {"vision_prompt_tokens": 2700, "vision_completion_tokens": 500, "vision_usage_pages": 2}
        self.assertEqual({field: getattr(report, field) for field in expected}, expected)
        self.assertEqual({field: document_report[field] for field in expected}, expected)

    def test_analyzer_without_usage_reports_zero_measured_pages(self) -> None:
        report, _, document_report = self.preprocess(RecordingAnalyzer())

        self.assertEqual((report.vision_usage_pages, report.vision_prompt_tokens), (0, 0))
        self.assertEqual(document_report["vision_usage_pages"], 0)

    def test_settings_reject_missing_model_and_unknown_scope(self) -> None:
        with self.assertRaises(ProjectError):
            VisionSettings(model="")
        with self.assertRaises(ProjectError):
            VisionSettings(model="gpt-6-luna", scope="everything")


class SideMarginVisionTests(unittest.TestCase):
    def test_image_inside_ignored_side_margin_does_not_send_page_to_vision(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = ProjectStore(root / "projects")
            store.create(project_id="L33-SM3E", display_name="L33", vehicle_name="L33", manual_version="SM3E")
            pdf = root / "tab.pdf"
            document = pymupdf.open()
            page = document.new_page(width=612, height=792)
            page.insert_text((52, 300), "Remove the two pedal bolts.", fontname="helv")
            pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 8, 8), False)
            pixmap.clear_with(0)
            page.insert_image(pymupdf.Rect(570, 100, 600, 130), stream=pixmap.tobytes("png"))
            document.save(pdf)
            document.close()
            analyzer = RecordingAnalyzer()
            service = DocumentService(store, page_analyzer=analyzer)
            service.import_pdfs("L33-SM3E", [pdf])
            vision = VisionSettings(model="gpt-6-luna", scope=SCOPE_FIGURES)

            service.preprocess("L33-SM3E", vision=vision)
            self.assertEqual([page for page, _ in analyzer.calls], [1])

            analyzer.calls.clear()
            service.preprocess("L33-SM3E", {"tab.pdf": {"right_ignore_percent": 8}}, vision=vision)
            self.assertEqual(analyzer.calls, [])


class PageNeedsVisionTests(unittest.TestCase):
    def test_textless_page_and_all_scope_always_need_vision(self) -> None:
        document = pymupdf.open()
        page = document.new_page()
        self.assertTrue(page_needs_vision(page, SCOPE_FIGURES, ""))
        self.assertTrue(page_needs_vision(page, SCOPE_ALL, "text"))
        self.assertFalse(page_needs_vision(page, SCOPE_FIGURES, "text"))

    def test_illustration_outside_body_clip_is_ignored(self) -> None:
        document = pymupdf.open()
        page = document.new_page(width=595, height=842)
        page.draw_circle((300, 60), 50)
        self.assertTrue(page_needs_vision(page, SCOPE_FIGURES, "text"))
        self.assertFalse(page_needs_vision(page, SCOPE_FIGURES, "text", pymupdf.Rect(0, 200, 595, 842)))

    def test_compact_raster_illustration_is_detected(self) -> None:
        document = pymupdf.open()
        page = document.new_page(width=595, height=842)
        page.insert_text((72, 100), "Figure 1", fontname="helv")
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 8, 8), False)
        pixmap.clear_with(255)
        page.insert_image(pymupdf.Rect(100, 300, 125, 325), stream=pixmap.tobytes("png"))

        self.assertTrue(page_needs_vision(page, SCOPE_FIGURES, "Figure 1"))
        # Image detections in ignored header/footer margins must still be excluded.
        self.assertFalse(
            page_needs_vision(page, SCOPE_FIGURES, "Figure 1", pymupdf.Rect(0, 400, 595, 842))
        )

    def test_nearby_small_vector_paths_are_combined_into_a_figure(self) -> None:
        document = pymupdf.open()
        page = document.new_page(width=595, height=842)
        page.insert_text((72, 100), "Vector figure", fontname="helv")
        for x in (100, 130, 160):
            for y in (300, 330, 360):
                page.draw_rect(pymupdf.Rect(x, y, x + 12, y + 12))

        self.assertTrue(page_needs_vision(page, SCOPE_FIGURES, "Vector figure"))

    def test_off_page_vector_paths_do_not_hide_an_on_page_figure(self) -> None:
        document = pymupdf.open()
        page = document.new_page(width=595, height=842)
        page.insert_text((72, 100), "Placed vector figure", fontname="helv")
        # Simulate a placed-PDF path whose source bounds extend left of its
        # clipping region, alongside the visible part of the illustration.
        page.draw_line((-500, 300), (143, 400))
        page.draw_circle((260, 380), 100)

        self.assertTrue(page_needs_vision(page, SCOPE_FIGURES, "Placed vector figure"))

    def test_small_vector_page_edge_tab_is_not_an_illustration(self) -> None:
        document = pymupdf.open()
        page = document.new_page(width=612, height=792)
        page.insert_text((72, 100), "Plain text page with a chapter tab", fontname="helv")
        page.draw_rect(pymupdf.Rect(564, 453, 612, 485), color=(0, 0, 0), fill=(0, 0, 0))

        self.assertFalse(page_needs_vision(page, SCOPE_FIGURES, "Plain text page with a chapter tab"))

    def test_large_vector_illustration_touching_page_edge_is_kept(self) -> None:
        document = pymupdf.open()
        page = document.new_page(width=612, height=792)
        page.insert_text((72, 100), "Edge illustration", fontname="helv")
        page.draw_circle((560, 450), 70)

        self.assertTrue(page_needs_vision(page, SCOPE_FIGURES, "Edge illustration"))


class AnalyzePageTests(unittest.TestCase):
    settings = VisionSettings(model="gpt-6-luna", api_base_url="https://api.example/v1/", api_key="sk-test")

    def test_sends_image_and_serializes_json_content(self) -> None:
        content = {
            "page_number": 3,
            "content": [
                {"type": "text", "data": "雨刷規格"},
                {"type": "table", "data": "| 項目 | 值 |\n|---|---|\n| 電壓 | 12V |"},
                {"type": "diagram", "data": "連桿位於馬達右側"},
            ],
        }
        response = {"choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}}]}
        with mock.patch("urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
            text = analyze_page("aW1n", 3, "Traditional Chinese", self.settings)

        request = urlopen.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, "https://api.example/v1/chat/completions")
        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertEqual(payload["temperature"], 0)
        self.assertIn("written in Traditional Chinese", payload["messages"][0]["content"])
        self.assertIn("Do not transcribe page numbers", payload["messages"][0]["content"])
        self.assertIn("Do not treat the page's or image's left, right, top, or bottom", payload["messages"][0]["content"])
        self.assertIn("preserve each measurement's labeled endpoints and direction", payload["messages"][0]["content"])
        self.assertIn("if the figure does not make it clear, state that it is unclear", payload["messages"][0]["content"])
        self.assertIn("match each marker to the legend entry with the same label", payload["messages"][0]["content"])
        self.assertIn("Preserve view and removal qualifiers from the legend", payload["messages"][0]["content"])
        self.assertIn("explicitly flag the apparent inconsistency", payload["messages"][0]["content"])
        self.assertEqual(payload["messages"][1]["content"][1]["image_url"]["url"], "data:image/png;base64,aW1n")
        self.assertEqual(text, "雨刷規格\n\n| 項目 | 值 |\n|---|---|\n| 電壓 | 12V |\n\n連桿位於馬達右側")
        self.assertIsNone(text.usage)

    def test_returns_reported_token_usage(self) -> None:
        content = {"page_number": 1, "content": [{"type": "text", "data": "text"}]}
        response = {
            "choices": [{"message": {"content": json.dumps(content)}}],
            "usage": {"prompt_tokens": 1650, "completion_tokens": 512, "total_tokens": 2162},
        }
        with mock.patch("urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
            text = analyze_page("aW1n", 1, None, self.settings)
        self.assertEqual(text, "text")
        self.assertEqual((text.usage["prompt_tokens"], text.usage["completion_tokens"]), (1650, 512))

    def analyze_replies(self, *texts: str):
        replies = [
            json.dumps({
                "choices": [{"message": {"content": json.dumps({"page_number": 1, "content": [
                    {"type": "diagram", "data": text}, {"type": "text", "data": "DETAILED FLOW"},
                ]})}}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            }).encode() for text in texts
        ]
        with mock.patch("urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.side_effect = replies
            return analyze_page("aW1n", 1, None, self.settings), urlopen.call_count

    def test_item_cut_at_an_open_quote_is_requested_again(self) -> None:
        text, calls = self.analyze_replies("Step 3 (“Perform the", "Step 3 (“Perform the ‘System Diagnosis’.”)")
        self.assertEqual(calls, 2)
        self.assertIn("System Diagnosis", text)
        self.assertEqual((text.usage["prompt_tokens"], text.usage["completion_tokens"]), (200, 20))

    def test_item_cut_at_an_open_quote_twice_is_a_failed_page(self) -> None:
        with self.assertRaisesRegex(ValueError, "未結束的引號"):
            self.analyze_replies("6. “Check", "6. “Check")

    def test_finished_items_with_unpaired_quotes_are_accepted(self) -> None:
        for data in ("Check “C/U TEMP“ of “EPS“.", "“In the above example,", "Press “OK” to start", "Plain text"):
            self.assertEqual(self.analyze_replies(data)[1], 1, data)

    def test_selected_reasoning_effort_is_sent_without_sampling_temperature(self) -> None:
        content = {"page_number": 1, "content": [{"type": "text", "data": "text"}]}
        response = {"choices": [{"message": {"content": json.dumps(content)}}]}
        settings = VisionSettings(
            model="gpt-6-luna", reasoning_effort="high",
            api_base_url="https://api.example/v1", api_key="sk-test",
        )
        with mock.patch("urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
            analyze_page("aW1n", 1, None, settings)
        payload = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(payload["reasoning_effort"], "high")
        self.assertNotIn("temperature", payload)

    def test_model_without_reasoning_support_never_receives_the_parameter(self) -> None:
        content = {"page_number": 1, "content": [{"type": "text", "data": "text"}]}
        response = {"choices": [{"message": {"content": json.dumps(content)}}]}
        settings = VisionSettings(
            model="plain-model", reasoning_effort=None,
            api_base_url="https://api.example/v1", api_key="sk-test",
        )
        with mock.patch("urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
            analyze_page("aW1n", 1, None, settings)
        payload = json.loads(urlopen.call_args.args[0].data)
        self.assertNotIn("reasoning_effort", payload)
        self.assertEqual(payload["temperature"], 0)

    def test_authentication_error_aborts(self) -> None:
        error = urllib.error.HTTPError("url", 401, "Unauthorized", {}, io.BytesIO(b"invalid key"))
        with mock.patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaises(VisionAbort):
                analyze_page("aW1n", 1, None, self.settings)

    def test_cloudflare_tunnel_error_is_retried(self) -> None:
        content = {"page_number": 1, "content": [{"type": "text", "data": "ok"}]}
        success = mock.MagicMock()
        success.__enter__.return_value.read.return_value = json.dumps(
            {"choices": [{"message": {"content": json.dumps(content)}}]}
        ).encode()
        tunnel_down = urllib.error.HTTPError("url", 530, "", {}, io.BytesIO(b"error code: 1033"))
        with mock.patch("urllib.request.urlopen", side_effect=[tunnel_down, success]) as urlopen, \
                mock.patch("automotive_graphrag.vision.time.sleep"):
            text = analyze_page("aW1n", 1, None, self.settings)
        self.assertEqual(text, "ok")
        self.assertEqual(urlopen.call_count, 2)

    def test_rejects_malformed_content(self) -> None:
        response = {"choices": [{"message": {"content": '{"content": [{"type": "chart", "data": "x"}]}'}}]}
        with mock.patch("urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
            with self.assertRaises(ValueError):
                analyze_page("aW1n", 1, None, self.settings)


    def _respond(self, choice: dict) -> str:
        response = {"choices": [choice]}
        with mock.patch("urllib.request.urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
            with self.assertRaises(ValueError) as caught:
                analyze_page("aW1n", 1, None, self.settings)
        return str(caught.exception)

    def test_content_filter_truncation_is_reported(self) -> None:
        truncated = '{"page_number": 1, "content": [{"type": "text", "data": "ok"}, {"type": "text", "data": "cut'
        message = self._respond({"message": {"content": truncated}, "finish_reason": "content_filter"})
        self.assertIn("內容過濾器", message)

    def test_length_truncation_is_reported(self) -> None:
        message = self._respond({"message": {"content": '{"content": [{"type": "te'}, "finish_reason": "length"})
        self.assertIn("長度上限", message)

    def test_truncated_reply_is_not_mistaken_for_its_first_item(self) -> None:
        truncated = '{"page_number": 1, "content": [{"type": "text", "data": "ok"}, {"type": "text", "data": "cut'
        message = self._respond({"message": {"content": truncated}, "finish_reason": "stop"})
        self.assertEqual(message, "Vision 模型回傳的不是有效 JSON")


class HelperTests(unittest.TestCase):
    def test_prompt_separates_arrow_icons_from_figure_directions(self) -> None:
        # Manuals print the inline icon pointing left everywhere (F-11: AV p.203 read "left" for "right").
        prompt = system_prompt("English")
        self.assertIn("[filled arrow]", prompt)
        self.assertIn("only from where its arrowhead points in that figure", prompt)
        numbers = [int(line.split(".")[0]) for line in prompt.splitlines() if line.split(".")[0].isdigit()]
        self.assertEqual(numbers, list(range(1, 12)))

    def test_detect_document_language(self) -> None:
        self.assertEqual(detect_document_language(["這個車門開關的說明" * 3]), "Traditional Chinese")
        self.assertEqual(detect_document_language(["这个车门开关的说明" * 3]), "Simplified Chinese")
        self.assertEqual(detect_document_language(["Remove the wiper motor " * 10]), "English")
        self.assertIsNone(detect_document_language(["短"]))

    def test_serialize_skips_blank_items(self) -> None:
        result = {"content": [{"type": "text", "data": "a"}, {"type": "text", "data": "  "}, {"type": "diagram", "data": "b"}]}
        self.assertEqual(serialize_result(result), "a\nb")


if __name__ == "__main__":
    unittest.main()
