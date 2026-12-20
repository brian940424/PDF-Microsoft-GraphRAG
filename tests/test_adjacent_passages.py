import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from automotive_graphrag.adjacent_passages import (
    Passage,
    add_following_passages,
    continues,
    heading_path,
    same_section,
    select_following,
)

BASE = "CO > CHECKING RADIATOR CAP > PERIODIC MAINTENANCE > ENGINE COOLANT > System Inspection"
DRAIN = f"{BASE} > DRAINING ENGINE COOLANT"
REFILL = f"{BASE} > REFILLING ENGINE COOLANT"


def passage(key: str, path: str, pages: tuple[int, ...], document: str = "CO.pdf", tokens: int = 100) -> Passage:
    text = f"{path}\n\nbody {key}"
    return Passage(key, document, pages, heading_path(text), tokens, text)


def next_key(key: str) -> str | None:
    return str(int(key) + 1)


class HeadingPathTests(unittest.TestCase):
    def test_reads_the_opening_path(self) -> None:
        self.assertEqual(heading_path(f"{DRAIN}\n\nDRAINING ENGINE COOLANT\n1. Remove")[-1], "DRAINING ENGINE COOLANT")

    def test_text_without_path_has_none(self) -> None:
        self.assertEqual(heading_path("ACC-1\nENGINE"), ())
        self.assertEqual(heading_path("Plain body\n\nmore"), ())

    def test_same_section_accepts_equal_sibling_and_direct_child(self) -> None:
        self.assertTrue(same_section(heading_path(f"{DRAIN}\n\nx"), heading_path(f"{DRAIN}\n\nx")))
        self.assertTrue(same_section(heading_path(f"{DRAIN}\n\nx"), heading_path(f"{REFILL}\n\nx")))
        self.assertTrue(same_section(heading_path(f"{BASE}\n\nx"), heading_path(f"{DRAIN}\n\nx")))

    def test_same_section_rejects_other_sections(self) -> None:
        self.assertFalse(same_section(("CO", "COOLING FAN"), ("CO", "WATER PUMP")))
        self.assertFalse(same_section(("CO", "COOLING FAN", "Exploded View"), ("CO", "WATER PUMP", "Exploded View")))
        self.assertFalse(same_section((), ("CO", "WATER PUMP")))


class ContinuesTests(unittest.TestCase):
    def test_same_or_next_page_in_same_manual(self) -> None:
        self.assertTrue(continues(passage("1", DRAIN, (11, 12)), passage("2", DRAIN, (13,))))
        self.assertTrue(continues(passage("1", DRAIN, (37,)), passage("2", REFILL, (37,))))

    def test_page_gap_or_other_manual_stops(self) -> None:
        self.assertFalse(continues(passage("1", DRAIN, (11,)), passage("2", DRAIN, (13,))))
        self.assertFalse(continues(passage("1", DRAIN, (11,)), passage("2", DRAIN, (11,), document="EM.pdf")))


class SelectFollowingTests(unittest.TestCase):
    def setUp(self) -> None:
        # Q0023: 1062 and 1094 retrieved; 1063, 1095 and 1096 hold the torques.
        self.passages = {p.key: p for p in [
            passage("1062", DRAIN, (11, 12)), passage("1063", DRAIN, (13,)), passage("1064", REFILL, (14,)),
            passage("1065", "CO > COOLING FAN > Exploded View", (15,)),
            passage("1094", DRAIN, (37,)), passage("1095", REFILL, (37,)), passage("1096", REFILL, (38,)),
            passage("1097", REFILL, (39,)),
        ]}

    def test_adds_up_to_two_following_passages_per_retrieved_one(self) -> None:
        chains, entries = select_following(["1062", "1094"], self.passages, next_key, 10_000)

        self.assertEqual(chains, {"1062": ["1063", "1064"], "1094": ["1095", "1096"]})
        self.assertEqual([entry["id"] for entry in entries], ["1063", "1095", "1064", "1096"])
        self.assertEqual(entries[0]["after"], "1062")
        self.assertEqual(entries[2]["depth"], 2)

    def test_first_following_passages_come_before_second_within_budget(self) -> None:
        chains, _ = select_following(["1062", "1094"], self.passages, next_key, 250)

        self.assertEqual(chains, {"1062": ["1063"], "1094": ["1095"]})

    def test_stops_at_another_section(self) -> None:
        chains, _ = select_following(["1064"], self.passages, next_key, 10_000)

        self.assertEqual(chains, {"1064": []})

    def test_does_not_repeat_retrieved_passages_but_goes_past_them(self) -> None:
        chains, entries = select_following(["1094", "1095"], self.passages, next_key, 10_000)

        self.assertEqual(chains, {"1094": [], "1095": ["1096", "1097"]})
        self.assertEqual(len(entries), 2)

    def test_excluded_passage_ends_the_chain(self) -> None:
        chains, _ = select_following(["1094"], self.passages, next_key, 10_000, exclude={"1095"})

        self.assertEqual(chains, {"1094": []})


@dataclasses.dataclass
class FakeResult:
    context_chunks: str
    context_records: dict


class AddFollowingPassagesTests(unittest.TestCase):
    def test_inserts_following_passages_after_their_source(self) -> None:
        rows = [
            ("u1062", 1062, f"{DRAIN}\n\nDRAINING ENGINE COOLANT\n1. Remove", 216, (11, 12)),
            ("u1063", 1063, f"{DRAIN}\n\nDrain plug A: 54 N*m", 546, (13,)),
            ("u1064", 1064, "CO > COOLING FAN > Exploded View\n\nfan", 100, (14,)),
            ("u2000", 2000, "BCS > BCM > Removal\n\nRemove BCM", 100, (5,)),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "output").mkdir()
            (root / "output" / "source_metadata.jsonl").write_text("\n".join(json.dumps({
                "text_unit_id": unit, "document_id": "BCS.pdf" if short == 2000 else "CO.pdf",
                "page": pages[0], "pages": list(pages),
            }) for unit, short, _, _, pages in rows), encoding="utf-8")
            text_units = pd.DataFrame(
                [(unit, short, text, tokens) for unit, short, text, tokens, _ in rows],
                columns=["id", "human_readable_id", "text", "n_tokens"],
            )
            frame = pd.DataFrame({"id": ["1062", "2000"], "text": [rows[0][2], rows[3][2]]})
            result = FakeResult("", {"sources": frame})

            updated, report = add_following_passages(result, root, text_units)

        self.assertEqual(list(updated.context_records["sources"]["id"]), ["1062", "1063", "2000"])
        self.assertIn("54 N*m", updated.context_chunks)
        self.assertEqual(report["added_ids"], ["1063"])
        self.assertEqual(report["added"][0]["after"], "1062")
        self.assertEqual(report["added_tokens"], 546)

    def test_tags_variant_and_skips_variants_the_question_does_not_name(self) -> None:
        rows = [
            ("u1", 1, f"{DRAIN}\n\n[QR25DE] drain", 100, (13,)),
            ("u2", 2, f"{REFILL}\n\nrefill QR25DE", 100, (14,)),
            ("u3", 3, f"{REFILL}\n\nrefill VQ35DE", 100, (15,)),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "output").mkdir()
            (root / "output" / "source_metadata.jsonl").write_text("\n".join(json.dumps({
                "text_unit_id": unit, "document_id": "CO.pdf", "page": pages[0], "pages": list(pages),
            }) for unit, _, _, _, pages in rows), encoding="utf-8")
            text_units = pd.DataFrame(
                [(unit, short, text, tokens) for unit, short, text, tokens, _ in rows],
                columns=["id", "human_readable_id", "text", "n_tokens"],
            )
            result = FakeResult("", {"sources": pd.DataFrame({"id": ["1"], "text": [rows[0][2]]})})
            catalog = {"CO.pdf": {13: "QR25DE", 14: "QR25DE", 15: "VQ35DE"}}
            with mock.patch("automotive_graphrag.adjacent_passages._variant_catalog", return_value=catalog):
                updated, report = add_following_passages(result, root, text_units, named_variants={"CO.pdf": ["QR25DE"]})

        self.assertEqual(report["added_ids"], ["2"])
        self.assertTrue(updated.context_records["sources"]["text"].iloc[1].startswith("[QR25DE] "))

    def test_unchanged_when_nothing_follows(self) -> None:
        result = FakeResult("", {"sources": pd.DataFrame(columns=["id", "text"])})

        updated, report = add_following_passages(result, Path("/nonexistent"))

        self.assertIs(updated, result)
        self.assertEqual(report, {})


if __name__ == "__main__":
    unittest.main()
