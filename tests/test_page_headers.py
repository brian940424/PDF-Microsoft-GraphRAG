import tempfile
import unittest
from pathlib import Path

import pymupdf

from automotive_graphrag.chunk_context import contextualize_records
from automotive_graphrag.documents import SECTIONING_FORMAT_VERSION
from automotive_graphrag.indexing import IndexingService
from automotive_graphrag.page_headers import PageHeader, project_page_headers, read_pdf_headers


def write_pdf(path: Path, pages: list[dict]) -> None:
    document = pymupdf.open()
    for spec in pages:
        page = document.new_page(width=612, height=792)
        if spec.get("topic"):
            page.insert_text((216, 31), spec["topic"], fontname="hebo", fontsize=13.4)
        if spec.get("chapter"):
            page.insert_text((52, 48), f"< {spec['chapter']} >", fontname="helv", fontsize=11)
        if spec.get("variant"):
            page.insert_text((476, 45), f"[{spec['variant']}]", fontname="hebo", fontsize=11)
        y = 80
        for line in spec.get("body", []):
            page.insert_text((52, y), line, fontname="helv", fontsize=10.4)
            y += 14
    document.save(path)
    document.close()


class ReadPdfHeadersTests(unittest.TestCase):
    def test_topic_chapter_variant_and_contents(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "CO.pdf"
            write_pdf(pdf, [
                {"body": [f"Entry {n} .................................... {n}" for n in range(4)]},
                {"topic": "PRECAUTIONS", "chapter": "PRECAUTION", "variant": "QR25DE", "body": ["PRECAUTION"]},
                {"topic": "ENGINE COOLANT", "chapter": "PRECAUTION", "body": ["Drain the coolant."]},
            ])

            headers = read_pdf_headers(pdf)

        self.assertEqual(headers[1], PageHeader(toc=True))
        self.assertEqual(headers[2], PageHeader("PRECAUTIONS", "PRECAUTION", "QR25DE", False))
        # An untagged page keeps the variant within the same chapter.
        self.assertEqual(headers[3].variant, "QR25DE")

    def test_project_headers_are_cached_by_pdf_stamp(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "source").mkdir()
            write_pdf(project / "source" / "BRC.pdf", [{"topic": "STEERING ANGLE SENSOR", "chapter": "REMOVAL AND INSTALLATION"}])

            first = project_page_headers(project)
            self.assertTrue((project / "processed" / "page_headers.json").is_file())
            second = project_page_headers(project)

        self.assertEqual(first, second)
        self.assertEqual(first["BRC.pdf"][1].topic, "STEERING ANGLE SENSOR")


def record(document: str, page: int, text: str, block: str = "b01", section: str = "") -> dict:
    return {
        "id": f"{document}-{page}-{block}", "document_id": document, "page": page, "block_id": block,
        "section_id": section or document, "section_name": section or document,
        "section_path": f"{document[:-4]} > {section}" if section else document[:-4], "text": text,
    }


class HeaderPathTests(unittest.TestCase):
    def test_path_comes_from_the_running_header(self) -> None:
        headers = {"CO.pdf": {13: PageHeader("ENGINE COOLANT", "PERIODIC MAINTENANCE", "QR25DE")}}
        records = [record("CO.pdf", 13, "DRAINING ENGINE COOLANT\nINFOID:0001\n1. Remove the drain plug.", section="CHECKING RADIATOR CAP")]

        text = contextualize_records(records, headers)[0]["text"]

        self.assertTrue(text.startswith("CO [QR25DE] > PERIODIC MAINTENANCE > ENGINE COOLANT > DRAINING ENGINE COOLANT\n\n"))
        self.assertNotIn("CHECKING RADIATOR CAP", text.split("\n\n")[0])

    def test_new_printed_topic_drops_the_carried_headings(self) -> None:
        # BRC p.127 starts at "Exploded View" without its own topic heading (F-71).
        headers = {"BRC.pdf": {
            126: PageHeader("YAW RATE/SIDE/DECEL G SENSOR", "REMOVAL AND INSTALLATION"),
            127: PageHeader("STEERING ANGLE SENSOR", "REMOVAL AND INSTALLATION"),
        }}
        records = [
            record("BRC.pdf", 126, "Removal and Installation\nINFOID:0002\nRemove the sensor."),
            record("BRC.pdf", 127, "Exploded View\nINFOID:0003\n1. Steering angle sensor"),
        ]

        paths = [item["text"].split("\n\n")[0] for item in contextualize_records(records, headers)]

        self.assertEqual(paths[1], "BRC > REMOVAL AND INSTALLATION > STEERING ANGLE SENSOR > Exploded View")
        self.assertNotIn("YAW RATE", paths[1])

    def test_contents_page_is_labeled_and_feeds_no_heading(self) -> None:
        headers = {"DLK.pdf": {1: PageHeader(toc=True), 2: PageHeader("PRECAUTIONS", "PRECAUTION")}}
        records = [
            record("DLK.pdf", 1, "UNIT DISASSEMBLY AND ASSEMBLY . 229\nRemoval ......... 230"),
            record("DLK.pdf", 2, "Precaution for Work\nINFOID:0004\nUse a shop cloth."),
        ]

        paths = [item["text"].split("\n\n")[0] for item in contextualize_records(records, headers)]

        self.assertEqual(paths, ["DLK > CONTENTS", "DLK > PRECAUTION > PRECAUTIONS > Precaution for Work"])

    def test_without_headers_the_transcription_headings_are_kept(self) -> None:
        records = [record("CO.pdf", 13, "DRAINING ENGINE COOLANT\nINFOID:0001\n1. Remove.", section="CHECKING RADIATOR CAP")]

        self.assertTrue(contextualize_records(records)[0]["text"].startswith("CO > CHECKING RADIATOR CAP"))


class MergeTests(unittest.TestCase):
    def pages(self) -> list[dict]:
        first = record("CHG.pdf", 2, "SECTION\nContents", block="b03", section="SECTION")
        first["text"] = "SECTION"
        second = record("CHG.pdf", 3, "WARNING: power tools", block="b01", section="SECTION")
        return [first, second]

    def test_contents_and_body_pages_are_not_merged(self) -> None:
        headers = {"CHG.pdf": {2: PageHeader(toc=True), 3: PageHeader("PRECAUTIONS", "PRECAUTION")}}

        self.assertEqual(len(IndexingService._merge_continuation_records(self.pages())), 1)
        self.assertEqual(len(IndexingService._merge_continuation_records(self.pages(), headers)), 2)

    def test_pages_with_another_topic_are_not_merged(self) -> None:
        headers = {"CHG.pdf": {2: PageHeader("P0863 TCM COMMUNICATION"), 3: PageHeader("P0890 TCM")}}
        same = {"CHG.pdf": {2: PageHeader("P0890 TCM"), 3: PageHeader("P0890 TCM")}}

        self.assertEqual(len(IndexingService._merge_continuation_records(self.pages(), headers)), 2)
        self.assertEqual(len(IndexingService._merge_continuation_records(self.pages(), same)), 1)


if __name__ == "__main__":
    unittest.main()


class StaleCheckTests(unittest.TestCase):
    def test_graph_built_without_running_headers_stays_usable(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "source").mkdir()
            (project / "processed").mkdir()
            (project / "graphrag" / "input").mkdir(parents=True)
            write_pdf(project / "source" / "CO.pdf", [{"topic": "ENGINE COOLANT", "chapter": "PERIODIC MAINTENANCE", "variant": "QR25DE"}])
            source = [record("CO.pdf", 1, "DRAINING ENGINE COOLANT\nINFOID:0001\n1. Remove the drain plug.")]
            for item in source:
                item["sectioning_version"] = SECTIONING_FORMAT_VERSION
            (project / "processed" / "input.jsonl").write_text("\n".join(json.dumps(item) for item in source), encoding="utf-8")
            indexed = project / "graphrag" / "input" / "input.jsonl"

            # Built by the previous version: no running headers, context version 2.
            old = [{**item, "chunk_context_version": 2} for item in IndexingService.graph_input_records(source)]
            indexed.write_text("\n".join(json.dumps(item) for item in old), encoding="utf-8")
            self.assertFalse(IndexingService.input_needs_rebuild(project))
            self.assertFalse((project / "processed" / "page_headers.json").exists())  # no PDF was read

            # Built with running headers.
            new = IndexingService.graph_input_records(source, project_page_headers(project))
            indexed.write_text("\n".join(json.dumps(item) for item in new), encoding="utf-8")
            self.assertFalse(IndexingService.input_needs_rebuild(project))

            # Neither: the input changed after the build.
            indexed.write_text(json.dumps({**new[0], "text": "edited"}), encoding="utf-8")
            self.assertTrue(IndexingService.input_needs_rebuild(project))

    def test_graph_built_with_the_previous_context_format_stays_usable(self) -> None:
        import json

        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            for name in ("source", "processed", "graphrag/input"):
                (project / name).mkdir(parents=True)
            write_pdf(project / "source" / "CHG.pdf", [
                {"topic": "GENERATOR", "chapter": "REMOVAL AND INSTALLATION"}, {"topic": "BELT", "variant": "QR25DE"},
            ])
            source = [record("CHG.pdf", 1, "GENERATOR\nQR25DE\nTorque 11 (1.1, 8).")]
            source[0]["sectioning_version"] = SECTIONING_FORMAT_VERSION
            (project / "processed" / "input.jsonl").write_text(json.dumps(source[0]), encoding="utf-8")
            headers = project_page_headers(project)
            old = IndexingService.graph_input_records(source, headers, 4)
            self.assertNotEqual(old[0]["text"], IndexingService.graph_input_records(source, headers)[0]["text"])

            (project / "graphrag" / "input" / "input.jsonl").write_text(json.dumps(old[0]), encoding="utf-8")

            self.assertFalse(IndexingService.input_needs_rebuild(project))
