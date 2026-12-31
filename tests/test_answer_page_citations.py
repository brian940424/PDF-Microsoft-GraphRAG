import unittest

from automotive_graphrag.evidence import (
    Evidence, answer_for_grading, answer_with_page_citations, page_citation_label, readable_evidence_body, renderable_bold,
    renderable_markdown,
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


class RenderableBoldTests(unittest.TestCase):
    def test_bold_ending_in_punctuation_gets_a_space(self) -> None:
        self.assertEqual(renderable_bold("**螺栓扭力：**上、下滑銷"), "**螺栓扭力：** 上、下滑銷")

    def test_bold_starting_with_punctuation_gets_a_space(self) -> None:
        self.assertEqual(renderable_bold("注意**（重要）**事項"), "注意 **（重要）** 事項")

    def test_bold_that_already_renders_is_unchanged(self) -> None:
        for text in ("**扭力**為 26.5 N·m", "**扭力：** 26.5", "1. **扭力：**\n2. 下一步", "。**注意：**。"):
            self.assertEqual(renderable_bold(text), text)

    def test_code_is_left_alone(self) -> None:
        for text in ("`**a：**b`", "```\n**a：**b\n```"):
            self.assertEqual(renderable_bold(text), text)


class LiteralSymbolTests(unittest.TestCase):
    def test_ranges_are_not_struck_through(self) -> None:
        self.assertEqual(renderable_markdown("扭力 20~25，間隙 0.1~0.3"), "扭力 20～25，間隙 0.1～0.3")

    def test_tag_like_text_is_kept(self) -> None:
        self.assertEqual(renderable_markdown("按下<START>開關"), "按下&lt;START>開關")
        self.assertEqual(renderable_markdown("A<br>B <5 V"), "A<br>B <5 V")

    def test_leading_comparison_is_not_a_quote(self) -> None:
        self.assertEqual(renderable_markdown("> 5 V 表示正常"), "\\> 5 V 表示正常")
        self.assertEqual(renderable_markdown("> ⚠️ 注意"), "> ⚠️ 注意")

    def test_code_keeps_its_symbols(self) -> None:
        self.assertEqual(renderable_markdown("`a~b<c>`"), "`a~b<c>`")

    def test_asterisk_italic_with_cjk_punctuation_renders(self) -> None:
        self.assertEqual(renderable_markdown("*注意：*請勿扭轉"), " *注意：* 請勿扭轉".lstrip() if False else "*注意：* 請勿扭轉")
        self.assertEqual(renderable_markdown("品質 5* 級與 *號"), "品質 5* 級與 *號")

    def test_multiplication_keeps_its_asterisks(self) -> None:
        self.assertEqual(renderable_markdown("面積 = 2*3*4"), "面積 = 2\\*3\\*4")
        self.assertEqual(renderable_markdown("5 * 6 = 30"), "5 * 6 = 30")

    def test_underscores(self) -> None:
        self.assertEqual(renderable_markdown("呼叫 __init__"), "呼叫 \\_\\_init\\_\\_")
        self.assertEqual(renderable_markdown("__注意：__請"), "**注意：** 請")
        self.assertEqual(renderable_markdown("CAN_H 與 ABS_ECU_1"), "CAN_H 與 ABS_ECU_1")

    def test_double_dollar_does_not_open_a_formula(self) -> None:
        self.assertEqual(renderable_markdown("符號 $$ 與 $$"), "符號 \\$\\$ 與 \\$\\$")
        self.assertEqual(renderable_markdown("費用 $5 到 $10"), "費用 $5 到 $10")

    def test_citation_like_brackets_are_not_links(self) -> None:
        self.assertEqual(renderable_markdown("卡鉗 [BR P.34](前輪)"), "卡鉗 [BR P.34\\](前輪)")
        self.assertEqual(renderable_markdown("[手冊](https://x.y)"), "[手冊](https://x.y)")

    def test_negative_temperature_and_year_are_not_lists(self) -> None:
        self.assertEqual(renderable_markdown("- 40°C 至 120°C"), "\\- 40°C 至 120°C")
        self.assertEqual(renderable_markdown("- 40 個螺栓"), "- 40 個螺栓")
        self.assertEqual(renderable_markdown("2015. 年式以後"), "2015\\. 年式以後")
        self.assertEqual(renderable_markdown("1. 拆卸"), "1. 拆卸")

    def test_evidence_text_gets_the_same_treatment(self) -> None:
        self.assertEqual(readable_evidence_body("按<OFF>鍵\n範圍 1~2 與 3~4"), "按&lt;OFF>鍵\n\n範圍 1～2 與 3～4")


class PageCitationDisplayTests(unittest.TestCase):
    def test_each_marker_becomes_the_pages_it_cites(self) -> None:
        answer = "先關閉點火開關。[Data: Sources (1124, 1368, +more)]\n再拆下水箱蓋。[Data: Sources (1187)]"

        self.assertEqual(
            answer_with_page_citations(answer, ITEMS),
            "先關閉點火開關。[CHG P.3；DAS P.70、71]\n再拆下水箱蓋。[CO P.11、12]",
        )

    def test_agentic_marker_and_unmapped_marker(self) -> None:
        self.assertEqual(answer_with_page_citations("扭力 25 N·m [E1]。", ITEMS), "扭力 25 N·m[CHG P.3]。")
        self.assertEqual(answer_with_page_citations("無對應。[Data: Sources (9999)]", ITEMS), "無對應。")

    def test_code_added_evidence_is_not_shown_inline(self) -> None:
        self.assertEqual(page_citation_label("[Data: Sources (1124)]", ITEMS), "[CHG P.3]")

    def test_grading_restores_the_original_markers(self) -> None:
        original = "先關閉點火開關。[Data: Sources (1124)]"
        shown = answer_with_page_citations(original, ITEMS)

        self.assertEqual(answer_for_grading(shown, original), "先關閉點火開關。 [Data: Sources (1124)]")
        self.assertEqual(answer_for_grading("先關閉點火開關，再等三分鐘。[CHG P.3]", original),
                         "先關閉點火開關，再等三分鐘。 [Data: Sources (1124)]")

    def test_pasted_answer_without_page_labels_is_graded_as_written(self) -> None:
        pasted = "Claude 的回答 [Data: Sources (1368)]"

        self.assertEqual(answer_for_grading(pasted, "原答案 [Data: Sources (1124)]"), pasted)


if __name__ == "__main__":
    unittest.main()
