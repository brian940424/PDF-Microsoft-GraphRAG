import unittest

from automotive_graphrag.evidence import evidence_detail_markdown, readable_evidence_body, split_heading_path


class SplitHeadingPathTests(unittest.TestCase):
    def test_leading_path_line_is_separated_from_body(self) -> None:
        text = "AV > WIRING DIAGRAM > DISPLAY AUDIO WITHOUT BOSE > Connector Color WHITE\n\n| Connector No. | D119 |"
        self.assertEqual(
            split_heading_path(text, "AV", "AV"),
            ("AV > WIRING DIAGRAM > DISPLAY AUDIO WITHOUT BOSE > Connector Color WHITE", "| Connector No. | D119 |"),
        )

    def test_quoted_title_prefix_is_accepted(self) -> None:
        text = "> title：AV > WIRING DIAGRAM\n\nBody."
        self.assertEqual(split_heading_path(text, "AV", "AV"), ("AV > WIRING DIAGRAM", "Body."))

    def test_text_without_a_path_line_is_unchanged(self) -> None:
        for text in ("Connector No. E35\nConnector Color BLACK", "BRC > OTHER\n\nBody.", "設定\n開啟功能。"):
            self.assertEqual(split_heading_path(text, "AV", "AV"), ("", text))



class ReadableEvidenceBodyTests(unittest.TestCase):
    def test_each_line_becomes_its_own_paragraph_and_tables_stay_whole(self) -> None:
        body = "REMOVAL\n1. Remove the lamp.\n| A | B |\n|---|---|\n| 1 | 2 |\nINSTALLATION"
        self.assertEqual(
            readable_evidence_body(body),
            "REMOVAL\n\n1. Remove the lamp.\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\nINSTALLATION",
        )

    def test_leading_greater_than_stays_text_not_a_quote(self) -> None:
        body = "1. PRELIMINARY INSPECTION\n>> GO TO 2.\n  > NG\nA > B stays as is"
        self.assertEqual(
            readable_evidence_body(body),
            "1. PRELIMINARY INSPECTION\n\n\\>> GO TO 2.\n\n\\> NG\n\nA > B stays as is",
        )

    def test_table_of_contents_becomes_a_table_with_wrapped_entries_joined(self) -> None:
        body = (
            "SECTION ACC\nCONTENTS\nBASE AUDIO\nPRECAUTION ........ 2\n"
            "Precaution for Supplemental Restraint System \n(SRS) \"SEAT BELT PRE-TEN-\nSIONER\" ......2\n"
            "Exploded View ..... 3\nREAR SPEAKER\nDiagnosis Procedure ..... 35"
        )
        self.assertEqual(
            readable_evidence_body(body),
            "SECTION ACC\n\nCONTENTS\n\nBASE AUDIO\n\n| 項目 | 頁 |\n|---|---|\n"
            "| **PRECAUTION** | 2 |\n"
            "| Precaution for Supplemental Restraint System (SRS) \"SEAT BELT PRE-TENSIONER\" | 2 |\n"
            "| Exploded View | 3 |\n| **REAR SPEAKER** |  |\n| Diagnosis Procedure | 35 |",
        )



class EvidenceDetailMarkdownTests(unittest.TestCase):
    ITEM = {
        "evidence_id": "E1", "document_id": "BR.pdf", "page": 12, "pages": [12],
        "section_name": "BR", "section_id": "BR", "section_path": "BR",
        "text": "BR > PAD WEAR > Inspection\n\nPAD WEAR\nCheck pad thickness.",
        "chunk_id": "c-1", "text_unit_id": "0123456789abcdef", "variant": "WITH BOSE", "added_by": None,
    }

    def test_notes_sit_above_the_laid_out_passage(self) -> None:
        self.assertEqual(
            evidence_detail_markdown(self.ITEM),
            "### [E1] BR.pdf — 第 12 頁\n\n> 章節：BR (`BR`)  \n> 路徑：BR > PAD WEAR > Inspection  \n"
            "> Chunk：`c-1`  \n> Text Unit：`01234567…`\n\nPAD WEAR\n\nCheck pad thickness.",
        )

    def test_admin_also_shows_the_variant(self) -> None:
        self.assertIn("> 版本：WITH BOSE  \n", evidence_detail_markdown(self.ITEM, show_variant=True))


if __name__ == "__main__":
    unittest.main()
