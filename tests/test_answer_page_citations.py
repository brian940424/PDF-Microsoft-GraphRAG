import unittest

from automotive_graphrag.evidence import (
    Evidence, answer_for_grading, answer_with_page_citations, page_citation_label,
)


def evidence(rank: int, document: str, page: int, context_id: str, **changes) -> Evidence:
    values = dict(
        evidence_id=f"E{rank}", rank=rank, context_id=context_id, text_unit_id=f"t{context_id}", chunk_id="c",
        section_id="s", section_name="s", document_id=document, page=page, block_id="b01", text="text",
    )
    values.update(changes)
    return Evidence(**values)


ITEMS = [
    evidence(1, "CHG.pdf", 3, "1124"),
    evidence(2, "DAS.pdf", 70, "1368", pages=(70, 71)),
    evidence(3, "CO.pdf", 11, "1187", pages=(11, 12)),
    evidence(4, "DAS.pdf", 8, "1300", added_by="duplicate_passage"),
]


class PageCitationDisplayTests(unittest.TestCase):
    def test_each_marker_becomes_the_pages_it_cites(self) -> None:
        answer = "先關閉點火開關。[Data: Sources (1124, 1368, +more)]\n再拆下水箱蓋。[Data: Sources (1187)]"

        self.assertEqual(
            answer_with_page_citations(answer, ITEMS),
            "先關閉點火開關。〔CHG p.3；DAS p.70、71〕\n再拆下水箱蓋。〔CO p.11、12〕",
        )

    def test_agentic_marker_and_unmapped_marker(self) -> None:
        self.assertEqual(answer_with_page_citations("扭力 25 N·m [E1]。", ITEMS), "扭力 25 N·m〔CHG p.3〕。")
        self.assertEqual(answer_with_page_citations("無對應。[Data: Sources (9999)]", ITEMS), "無對應。")

    def test_code_added_evidence_is_not_shown_inline(self) -> None:
        self.assertEqual(page_citation_label("[Data: Sources (1124)]", ITEMS), "〔CHG p.3〕")

    def test_grading_restores_the_original_markers(self) -> None:
        original = "先關閉點火開關。[Data: Sources (1124)]"
        shown = answer_with_page_citations(original, ITEMS)

        self.assertEqual(answer_for_grading(shown, original), "先關閉點火開關。 [Data: Sources (1124)]")
        self.assertEqual(answer_for_grading("先關閉點火開關，再等三分鐘。〔CHG p.3〕", original),
                         "先關閉點火開關，再等三分鐘。 [Data: Sources (1124)]")

    def test_pasted_answer_without_page_labels_is_graded_as_written(self) -> None:
        pasted = "Claude 的回答 [Data: Sources (1368)]"

        self.assertEqual(answer_for_grading(pasted, "原答案 [Data: Sources (1124)]"), pasted)


if __name__ == "__main__":
    unittest.main()
