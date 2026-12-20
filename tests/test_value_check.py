import unittest
from types import SimpleNamespace
from unittest import mock

from automotive_graphrag.value_check import answer_items, check_answer_values, check_items

DRAIN = "Cylinder block drain plug (A): 54.0 N·m (5.5 kg-m, 40 ft-lb). Water drain plug (B): 9.8 N·m."


def evidence(context_id, text, document="CO.pdf", pages=(13,)):
    return SimpleNamespace(context_id=context_id, text=text, document_id=document, page=pages[0], pages=pages, added_by="")


class AnswerItemsTests(unittest.TestCase):
    def test_values_with_units_ranges_and_codes(self) -> None:
        answer = (
            "洩水塞 A 為 54 N·m，開啟溫度 80.5–83.5°C，真空度 26 英吋；"
            "DTC B2562 優先，檢查 M17-32 端子。[Data: Sources (1063, 1096)]"
        )

        items = {(item.kind, item.key) for item in answer_items(answer)}

        self.assertEqual(items, {
            ("value", "54"), ("value", "80.5"), ("value", "83.5"), ("value", "26"),
            ("code", "B2562"), ("code", "M17-32"),
        })

    def test_skips_what_the_question_states_and_bare_numbers(self) -> None:
        question = "在海拔 500 公尺、QR25DE 車型上，真空錶應抽到多少？"
        answer = "1. 在 500 公尺時抽到 26 inHg。QR25DE 參照 CO-35。"

        items = {(item.kind, item.key) for item in answer_items(answer, question)}

        self.assertEqual(items, {("value", "26")})


class CheckTests(unittest.TestCase):
    def test_layers_in_order(self) -> None:
        items = answer_items("A 為 54 N·m，B 為 9.8 N·m，C 為 27 N·m，D 為 6 N·m。")

        report = check_items(items, [DRAIN], ["Union bolt (C): 27.0 N·m"], ["Drain plug (D) 6.0 N·m"])

        self.assertEqual((report["found_in_cited"], report["found_on_cited_pages"], report["found_in_uncited_context"]), (2, 1, 1))
        self.assertEqual(report["not_found"], [])
        self.assertEqual(report["uncited"], [{"kind": "value", "text": "6 N·m"}])

    def test_value_missing_from_all_sources_is_reported(self) -> None:
        items = answer_items("加拿大規格為 6 N·m。")

        report = check_items(items, [DRAIN], [], [])

        self.assertEqual(report["not_found"], [{"kind": "value", "text": "6 N·m"}])

    def test_pdf_pages_are_read_only_when_a_cited_passage_lacks_an_item(self) -> None:
        cited = evidence("1063", DRAIN)
        with mock.patch("automotive_graphrag.value_check.cited_page_texts", return_value={}) as pages:
            report = check_answer_values("扭力？", "A 為 54 N·m。[Data: Sources (1063)]", [cited], source_directory=mock.sentinel.dir)
        pages.assert_not_called()
        self.assertEqual(report["found_in_cited"], 1)

        with mock.patch("automotive_graphrag.value_check.cited_page_texts", return_value={("CO.pdf", 13): "Union bolt 27.0 N·m"}) as pages:
            report = check_answer_values("扭力？", "C 為 27 N·m。[Data: Sources (1063)]", [cited], source_directory=mock.sentinel.dir)
        pages.assert_called_once()
        self.assertEqual(report["found_on_cited_pages"], 1)

    def test_no_items_no_report(self) -> None:
        self.assertEqual(check_answer_values("哪些手冊？", "六份手冊都有。[Data: Sources (1)]", []), {})


if __name__ == "__main__":
    unittest.main()
