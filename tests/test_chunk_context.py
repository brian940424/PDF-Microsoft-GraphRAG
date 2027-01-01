import unittest

from automotive_graphrag.chunk_context import (
    CAPS,
    SPLIT_MIN_CHARS,
    TITLE,
    contextualize_records,
    heading_lines,
    strip_page_footer,
)
from automotive_graphrag.page_headers import PageHeader


def _record(page: int, text: str, document: str = "AV.pdf") -> dict:
    return {
        "id": f"P-AV-p{page:04d}-b01", "chunk_id": f"P-AV-p{page:04d}-b01", "title": f"{document} - Page {page}",
        "text": text, "document_id": document, "page": page, "block_id": "b01", "section_path": "AV",
    }


TABLE_HEADER = "| Terminal | Signal name | Value |\n|---|---|---|"


def _table_rows(start: int, count: int) -> str:
    return "\n".join(
        f"| {number} (G) | Signal {number} with a reasonably long description of the condition | Battery voltage |"
        for number in range(start, start + count)
    )


class HeadingLinesTests(unittest.TestCase):
    def test_classifies_manual_headings(self) -> None:
        lines = [
            "ECU DIAGNOSIS INFORMATION", "AV CONTROL UNIT", "Reference Value", "INFOID:0000000008542262",
            "TERMINAL LAYOUT", "Terminal layout diagram.", "AWMIA1310ZZ", "NOTE:",
            "GPS (Global Positioning System)", "BRAKE MASTER CYLINDER ..........26",
            "| 25 (G) | Ground | Reverse signal |",
        ]
        found = heading_lines(lines)
        self.assertEqual(found, {0: CAPS, 1: CAPS, 2: TITLE, 4: CAPS, 8: CAPS})

    def test_short_title_directly_under_caps_heading_without_infoid(self) -> None:
        found = heading_lines(["BCM (BODY CONTROL MODULE)", "Reference Value", "NOTE:", "Body text follows here."])
        self.assertEqual(found, {0: CAPS, 1: TITLE})


    def test_sentence_step_or_row_above_an_infoid_is_not_a_title(self) -> None:
        for line in (
            "To judge the malfunction, the diagnosis checks the A/F signal.", "2. Disconnect the connector",
            "| 4 | C1109 |", "NO >> Replace VDC OFF switch", "• The sensor detects oil temperature",
        ):
            with self.subTest(line=line):
                self.assertEqual(heading_lines(["CAUTION:", line, "INFOID:1"]), {})
        self.assertIn(1, heading_lines(["CAUTION:", "2. Disconnect the connector", "INFOID:1"], version=3))

    def test_title_above_a_sentence_and_its_infoid_is_recovered(self) -> None:
        lines = ["Body ends here.", "Fuel Injector", "The fuel injector is a solenoid valve.", "INFOID:1", "Text."]
        self.assertEqual(heading_lines(lines), {1: TITLE})
        steps = ["Component Inspection", "1. CHECK INJECTOR", "1. Turn ignition OFF.", "2. Disconnect connector.", "INFOID:1"]
        self.assertEqual(heading_lines(steps), {0: TITLE})


class PageFooterTests(unittest.TestCase):
    def test_removes_repeated_footer_and_own_folio_only(self) -> None:
        lines = ["CO-13", "Refer to the 2013 Altima Sedan owner manual.", "2013 Altima Sedan", "Body.", "CO-14",
                 "Revision: July 2013", "2013 Altima Sedan", "Revision: July 2013", "2013 Altima Sedan"]
        self.assertEqual(
            strip_page_footer(lines, "CO.pdf", [13]),
            ["Refer to the 2013 Altima Sedan owner manual.", "2013 Altima Sedan", "Body.", "CO-14"],
        )

    def test_publication_notice_keeps_its_revision(self) -> None:
        lines = ["Edition: June 2012", "Revision: July 2013", "Publication No. SM3E-1L33U3"]
        self.assertEqual(strip_page_footer(lines, "GI.pdf", [1]), lines)


class ContextualizeRecordsTests(unittest.TestCase):
    def test_footer_is_removed_only_in_the_current_format(self) -> None:
        records = [_record(10, "BRAKE PEDAL\nInspection\nINFOID:1\nCheck the pedal.\nRevision: July 2013\n2013 Altima Sedan")]
        self.assertNotIn("Revision", contextualize_records(records)[0]["text"])
        old = contextualize_records(records, version=3)[0]
        self.assertIn("Revision: July 2013", old["text"])
        self.assertEqual(old["chunk_context_version"], 3)
        self.assertIn("Revision: July 2013", records[0]["text"])

    def test_engines_printed_as_body_headings_get_their_own_path(self) -> None:
        header = PageHeader("GENERATOR", "REMOVAL AND INSTALLATION")
        headers = {
            "EM.pdf": {1: PageHeader("OIL PAN", "", "QR25DE"), 2: PageHeader("OIL PAN", "", "VQ35DE")},
            "AV.pdf": {1: header, 2: header, 3: header, 4: PageHeader("SDS")},
        }
        records = [
            _record(1, "GENERATOR\nRemoval and Installation\nQR25DE\nINFOID:1\nTorque 11 (1.1, 8).\nVQ35DE\nTorque 28 (2.9, 21)."),
            _record(2, "< REMOVAL AND INSTALLATION >\nReplace the generator."),
            _record(3, "Inspection\nINFOID:2\nCheck the belt."),
            _record(4, "Starter type."),
        ]

        result = contextualize_records(records, headers)

        paths = [item["text"].splitlines()[0].split(" > ")[0] for item in result]
        self.assertEqual(paths, ["AV [QR25DE]", "AV [VQ35DE]", "AV [VQ35DE]", "AV", "AV"])
        self.assertIn("11 (1.1, 8)", result[0]["text"])
        self.assertNotIn("28 (2.9, 21)", result[0]["text"])
        old = contextualize_records(records, headers, version=4)
        self.assertEqual(len(old), 4)
        self.assertNotIn("[", old[0]["text"].splitlines()[0])

    def test_bare_engine_label_outside_removal_chapters_is_not_a_heading(self) -> None:
        headers = {"AV.pdf": {1: PageHeader("IDENTIFICATION"), 2: PageHeader("OIL PAN", "", "VQ35DE")}}
        result = contextualize_records([_record(1, "Engine serial.\nVQ35DE\nAn engine is shown.\nCVT Number")], headers)
        self.assertEqual([item["text"].splitlines()[0] for item in result], ["AV > IDENTIFICATION"])

    def test_heading_only_passage_joins_the_next_one_of_the_page(self) -> None:
        header = {"AV.pdf": {page: PageHeader("WATER PUMP", "REMOVAL AND INSTALLATION") for page in (1, 2)}}
        records = [
            {**_record(1, "< REMOVAL AND INSTALLATION >\nREMOVAL AND INSTALLATION"), "id": "a"},
            {**_record(1, "WATER PUMP\nExploded View\nINFOID:1\nThe pump has 3 bolts."), "id": "b"},
            {**_record(1, "INSPECTION AFTER REMOVAL"), "id": "c"},
            {**_record(2, "Check the pump for rust."), "id": "d"},
        ]

        result = contextualize_records(records, header)

        # The heading that ends page 1 stays: its text is on page 2, whose path carries it.
        self.assertEqual([item["id"] for item in result], ["b", "c", "d"])
        context, body = result[0]["text"].split("\n\n", 1)
        self.assertEqual(context, "AV > REMOVAL AND INSTALLATION > WATER PUMP > Exploded View")
        self.assertTrue(body.startswith("< REMOVAL AND INSTALLATION >\nREMOVAL AND INSTALLATION\nWATER PUMP\n"))
        self.assertIn("INSPECTION AFTER REMOVAL", result[2]["text"].splitlines()[0])
        self.assertEqual(len(contextualize_records(records, header, version=4)), 4)

    def test_contents_page_keeps_entries_without_dot_leaders(self) -> None:
        records = [_record(1, "PRECAUTION .............. 3\nBASIC INSPECTION ........ 6")]
        text = contextualize_records(records, {"AV.pdf": {1: PageHeader(toc=True)}})[0]["text"]
        self.assertEqual(text, "AV > CONTENTS\n\nPRECAUTION 3\nBASIC INSPECTION 6")

    def test_continuation_table_page_inherits_component_heading(self) -> None:
        records = [
            _record(216, "ECU DIAGNOSIS INFORMATION\nAV CONTROL UNIT\nReference Value\nINFOID:1\n"
                         "TERMINAL LAYOUT\nTerminal layout diagram.\nPHYSICAL VALUES\n" + TABLE_HEADER + "\n" + _table_rows(1, 2)),
            _record(217, TABLE_HEADER + "\n" + _table_rows(25, 2)),
        ]

        result = contextualize_records(records)

        self.assertEqual(
            result[1]["text"].splitlines()[0],
            "AV > ECU DIAGNOSIS INFORMATION > AV CONTROL UNIT > Reference Value > PHYSICAL VALUES",
        )
        self.assertEqual(result[1]["id"], "P-AV-p0217-b01")
        self.assertIn("| 25 (G) |", result[1]["text"])

    def test_heading_after_body_replaces_only_the_sub_topic(self) -> None:
        records = [
            _record(210, "NAVIGATION SYSTEM FUNCTION\nDescription\nINFOID:2\nMAP-MATCHING\n" + "Map body. " * 60),
            _record(211, "GPS (Global Positioning System)\n" + "Satellite body. " * 40),
        ]

        result = contextualize_records(records)

        self.assertEqual(
            result[1]["text"].splitlines()[0],
            "AV > NAVIGATION SYSTEM FUNCTION > Description > GPS (Global Positioning System)",
        )

    def test_long_page_splits_at_headings_and_keeps_page_identity(self) -> None:
        text = (
            "NAVIGATION SYSTEM FUNCTION\nDescription\nINFOID:3\nMAP-MATCHING\n" + "Map matching body. " * 80
            + "\nGPS (Global Positioning System)\n" + "Four or more satellites. " * 80
        )
        self.assertGreater(len(text), SPLIT_MIN_CHARS)

        result = contextualize_records([_record(211, text)])

        self.assertEqual([item["id"] for item in result], ["P-AV-p0211-b01-c01", "P-AV-p0211-b01-c02"])
        self.assertTrue(all(item["chunk_id"] == "P-AV-p0211-b01" and item["page"] == 211 for item in result))
        self.assertTrue(result[1]["text"].startswith("AV > NAVIGATION SYSTEM FUNCTION > Description > GPS"))
        self.assertIn("Four or more satellites.", result[1]["text"])
        self.assertNotIn("Four or more satellites.", result[0]["text"])

    def test_long_table_splits_into_row_groups_that_repeat_the_header(self) -> None:
        rows = _table_rows(100, 30) + "\n|  |  | 0 V |"
        result = contextualize_records([
            _record(30, "BCM (BODY CONTROL MODULE)\nReference Value\nPHYSICAL VALUES\n" + TABLE_HEADER + "\n" + rows, "BCS.pdf"),
        ])

        self.assertGreater(len(result), 1)
        for item in result:
            self.assertIn("| Terminal | Signal name | Value |", item["text"])
            self.assertTrue(item["text"].startswith("AV > BCM (BODY CONTROL MODULE) > Reference Value > PHYSICAL VALUES"))
        joined = "\n".join(item["text"] for item in result)
        for number in range(100, 130):
            self.assertEqual(joined.count(f"| {number} (G) |"), 1)
        # The empty-first-cell continuation row stays with terminal 129.
        self.assertIn("| 129 (G) |", result[-1]["text"])
        self.assertTrue(result[-1]["text"].rstrip().endswith("|  |  | 0 V |"))

    def test_record_without_new_heading_context_is_unchanged(self) -> None:
        record = {**_record(5, "設定\n開啟功能。"), "section_path": "Manual > 設定"}

        result = contextualize_records([record])

        self.assertEqual(result[0]["text"], "設定\n開啟功能。")

    def test_heading_trail_does_not_leak_between_documents(self) -> None:
        result = contextualize_records([
            _record(1, "AV CONTROL UNIT\nReference Value\nINFOID:4\nBody."),
            _record(1, "Plain first page of another manual.", "BR.pdf"),
        ])

        self.assertEqual(result[1]["text"], "Plain first page of another manual.")

    def test_dtc_detection_table_restarts_trail_when_its_heading_was_lost(self) -> None:
        # BRC p.88: extraction lost "C1155 BR FLUID LEVEL LOW", so the trail kept C1154 (F-69).
        detection = (
            "DTC DETECTION LOGIC\n"
            "| DTC | Display item | Malfunction detected condition | Possible cause |\n|---|---|---|---|\n"
            "| C1155 | BR FLUID LEVEL LOW | Brake fluid level is low. | • Brake fluid level switch |\n"
            "Check the self-diagnosis results."
        )
        result = contextualize_records([
            _record(86, "C1154 PNP SWITCH\nDescription\nINFOID:6\nThe transmission range switch signal.\n"
                        "DTC DETECTION LOGIC\n| DTC | Display | Condition | Possible Cause |\n|---|---|---|---|\n"
                        "| C1154 | PNP POS SIG | Signal line is open. | • Harness |\nYES >> GO TO 2.", "BRC.pdf"),
            _record(88, detection, "BRC.pdf"),
            _record(89, "4. CHECK BRAKE FLUID LEVEL SWITCH GROUND CIRCUIT\nContinuity check.", "BRC.pdf"),
        ])

        # The code's own heading is on p.86, so that page is neither cut nor relabeled.
        self.assertEqual(result[0]["id"], "P-AV-p0086-b01")
        self.assertEqual(result[0]["text"].splitlines()[0], "AV > C1154 PNP SWITCH > Description")
        self.assertEqual(
            result[1]["text"].splitlines()[0], "AV > C1155 BR FLUID LEVEL LOW > DTC Logic > DTC DETECTION LOGIC",
        )
        self.assertTrue(result[2]["text"].startswith("AV > C1155 BR FLUID LEVEL LOW > DTC Logic"))

    def test_dtc_table_inside_a_page_cuts_it_at_the_new_code(self) -> None:
        text = (
            "C1101, C1102 WHEEL SENSOR\nDTC Logic\nINFOID:7\nNO >> Inspection End.\n"
            "DTC DETECTION LOGIC\n| DTC | Display Item | Malfunction detected condition | Possible causes |\n"
            "|---|---|---|---|\n| C1105 | RR RH SENSOR-2 | Open circuit. | • Harness |\n"
            "| C1106 | RR LH SENSOR-2 | Open circuit. | • Harness |\nCheck the self-diagnosis results."
        )

        result = contextualize_records([_record(63, text, "BRC.pdf")])

        self.assertEqual([item["id"] for item in result], ["P-AV-p0063-b01-c01", "P-AV-p0063-b01-c02"])
        self.assertIn("Inspection End.", result[0]["text"])
        self.assertTrue(result[0]["text"].startswith("AV > C1101, C1102 WHEEL SENSOR > DTC Logic"))
        self.assertTrue(result[1]["text"].startswith("AV > C1105, C1106 > DTC Logic > DTC DETECTION LOGIC"))
        self.assertNotIn("Inspection End.", result[1]["text"])

    def test_dtc_tables_without_a_display_column_do_not_switch_codes(self) -> None:
        text = (
            "ABS ACTUATOR AND ELECTRIC UNIT (CONTROL UNIT)\nReference Value\nINFOID:8\nFail-safe list.\n"
            "| DTC | Malfunction detected condition | Fail-safe condition |\n|---|---|---|\n"
            "| C1155 | When brake fluid level low signal is detected. | VDC suspended. |"
        )

        result = contextualize_records([_record(40, text, "BRC.pdf")])

        self.assertEqual(len(result), 1)
        self.assertTrue(result[0]["text"].startswith("AV > ABS ACTUATOR AND ELECTRIC UNIT (CONTROL UNIT) > Reference Value"))

    def test_input_records_are_not_modified(self) -> None:
        record = _record(1, "AV CONTROL UNIT\nReference Value\nINFOID:5\nBody.")
        original = dict(record)

        contextualize_records([record])

        self.assertEqual(record, original)


if __name__ == "__main__":
    unittest.main()
