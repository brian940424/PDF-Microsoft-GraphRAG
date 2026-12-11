import io
import unittest

from PIL import Image

from automotive_graphrag.evidence_pages import evidence_page_view, no_evidence_page
from automotive_graphrag.projects import ProjectError


class FakeDocuments:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple] = []

    def render_page_image(self, project_id, filename, page, highlight_text=""):
        self.calls.append((project_id, filename, page, highlight_text))
        if self.fail:
            raise ProjectError("找不到 PDF")
        buffer = io.BytesIO()
        Image.new("RGB", (2, 3), "white").save(buffer, format="PNG")
        return buffer.getvalue()


def values(**item) -> list[dict]:
    return [{"evidence_id": "E1", "document_id": "BR.pdf", "page": 30, "pages": [30, 31, 32], "text": "pad", **item}]


class EvidencePageTests(unittest.TestCase):
    def test_multi_page_evidence_pages_through_its_pages(self) -> None:
        documents = FakeDocuments()
        image, previous, caption, following, index = evidence_page_view(documents, "P1", "E1", values(), 1)

        self.assertIsNotNone(image)
        self.assertEqual(caption, "BR.pdf 第 31 頁（2 / 3）")
        self.assertTrue(previous.visible and previous.interactive)
        self.assertTrue(following.visible and following.interactive)
        self.assertEqual(index, 1)
        self.assertEqual(documents.calls, [("P1", "BR.pdf", 31, "pad")])  # only the shown page is rendered

    def test_index_is_kept_within_the_pages(self) -> None:
        _, previous, caption, following, index = evidence_page_view(FakeDocuments(), "P1", "E1", values(), 9)
        self.assertEqual(index, 2)
        self.assertFalse(following.interactive)
        self.assertTrue(previous.interactive)
        self.assertIn("3 / 3", caption)

    def test_single_page_has_no_page_buttons(self) -> None:
        _, previous, caption, following, _ = evidence_page_view(FakeDocuments(), "P1", "E1", values(pages=[30]))
        self.assertFalse(previous.visible)
        self.assertFalse(following.visible)
        self.assertEqual(caption, "BR.pdf 第 30 頁")

    def test_evidence_without_a_page_or_selection_shows_nothing(self) -> None:
        self.assertEqual(evidence_page_view(FakeDocuments(), "P1", "E1", values(page=None, pages=[]))[2],
                         "此證據沒有對應的 PDF 頁面")
        self.assertIsNone(evidence_page_view(FakeDocuments(), "P1", "E9", values())[0])
        self.assertIsNone(evidence_page_view(FakeDocuments(), None, "E1", values())[0])
        self.assertIsNone(no_evidence_page()[0])

    def test_render_failure_is_reported_in_the_caption(self) -> None:
        image, _, caption, _, _ = evidence_page_view(FakeDocuments(fail=True), "P1", "E1", values(pages=[30]))
        self.assertIsNone(image)
        self.assertIn("❌ 找不到 PDF", caption)


if __name__ == "__main__":
    unittest.main()
