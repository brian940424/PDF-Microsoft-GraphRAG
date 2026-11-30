import unittest
from dataclasses import replace

from automotive_graphrag.evaluation.source_scoring import (
    cited_evidence,
    cited_source_ids,
    cited_sources,
    combined_score,
    partial_hit_floor,
    source_score,
    strip_citations,
    validate_source_weight,
)
from automotive_graphrag.evidence import Evidence
from automotive_graphrag.question_sets import GoldEvidence


def evidence(context_id: str, page: int | None, document_id: str = "A.pdf", rank: int = 1,
             source_type: str = "text_unit") -> Evidence:
    return Evidence(
        evidence_id=f"E{rank}", rank=rank, context_id=context_id, text_unit_id=f"tu-{context_id}",
        chunk_id="", section_id="", section_name="", document_id=document_id, page=page,
        block_id="", text="", source_type=source_type,
    )


def gold(pages: tuple[int, ...], document_id: str = "A.pdf") -> GoldEvidence:
    return GoldEvidence(document_id=document_id, pages=pages, chunk_ids=())


class CitationParsingTests(unittest.TestCase):
    def test_parses_graphrag_sources_and_agentic_ids(self) -> None:
        answer = (
            "步驟一 [Data: Sources (12, 34, +more); Entities (5)]。"
            "步驟二 [Data: Reports (7); Sources (56)]。另見 [E3]。"
        )
        sources, evidence_ids = cited_source_ids(answer)
        self.assertEqual(sources, {"12", "34", "56"})
        self.assertEqual(evidence_ids, {"E3"})

    def test_sources_without_data_wrapper_are_citations(self) -> None:
        # SM3E v4 Q12 / Q22: the model wrote "[Sources: 857]" and both cited gold pages.
        answer = "Check the ECM first [Sources: 857]. Voice goes over Bluetooth [Source: 365, 373]; see [Sources (12)]."
        sources, _ = cited_source_ids(answer)
        self.assertEqual(sources, {"857", "365", "373", "12"})
        self.assertEqual(strip_citations(answer), "Check the ECM first. Voice goes over Bluetooth; see.")
        retrieved = [evidence("857", 117, "BRC.pdf"), evidence("365", 303, "AV.pdf", 2), evidence("373", 306, "AV.pdf", 3)]
        self.assertEqual(source_score("x [Sources: 857]", retrieved, [gold((117,), "BRC.pdf")]), 1.0)
        self.assertEqual(source_score("x [Sources: 365, 373]", retrieved, [gold((302, 306), "AV.pdf")]), 1.0)

    def test_entity_and_report_ids_are_not_sources(self) -> None:
        sources, _ = cited_source_ids("[Data: Entities (1, 2); Reports (3)]")
        self.assertEqual(sources, set())

    def test_cited_evidence_keeps_only_cited_text_units(self) -> None:
        retrieved = [evidence("1", 10, rank=1), evidence("2", 11, rank=2), evidence("3", None, rank=3)]
        cited = cited_evidence("[Data: Sources (2)] 與 [E3]", retrieved)
        self.assertEqual([item.context_id for item in cited], ["2", "3"])


class AnswerSplitTests(unittest.TestCase):
    def test_strip_citations_keeps_only_answer_text(self) -> None:
        self.assertEqual(strip_citations("會產生雜訊 [Data: Sources (85)]."), "會產生雜訊.")
        self.assertEqual(
            strip_citations("步驟一 [Data: Sources (1, +more); Entities (5)]，步驟二 [E3]，步驟三 [來源未映射]。"),
            "步驟一，步驟二，步驟三。",
        )
        self.assertEqual(strip_citations("沒有引用 [注意] 事項"), "沒有引用 [注意] 事項")
        self.assertEqual(strip_citations(""), "")

    def test_cited_sources_use_the_question_set_shape(self) -> None:
        retrieved = [
            evidence("1", 12, "A.pdf", rank=1), evidence("2", 10, "A.pdf", rank=2),
            evidence("3", 7, "B.pdf", rank=3), evidence("4", 8, "B.pdf", rank=4),
        ]
        self.assertEqual(cited_sources("[Data: Sources (1, 2, 3)]", retrieved), [
            {"document_id": "A.pdf", "document_name": "A.pdf", "pages": [10, 12]},
            {"document_id": "B.pdf", "document_name": "B.pdf", "pages": [7]},
        ])
        self.assertEqual(cited_sources("沒有引用", retrieved), [])


class PrintedPageCitationTests(unittest.TestCase):
    def test_number_matching_no_record_falls_back_to_the_retrieved_page(self) -> None:
        retrieved = [evidence("170", 171, rank=1), evidence("172", 173, rank=2)]
        cited = cited_evidence("[Data: Sources (171)]", retrieved)
        self.assertEqual([item.context_id for item in cited], ["170"])
        self.assertEqual(source_score("[Data: Sources (171)]", retrieved, [gold((171,))]), 1.0)

    def test_retrieved_record_id_wins_over_a_matching_page(self) -> None:
        retrieved = [evidence("170", 171, rank=1), evidence("171", 172, rank=2)]
        cited = cited_evidence("[Data: Sources (171)]", retrieved)
        self.assertEqual([item.context_id for item in cited], ["171"])

    def test_number_matching_neither_record_nor_page_stays_unresolved(self) -> None:
        retrieved = [evidence("170", 171), evidence("9", None, rank=2)]
        self.assertEqual(cited_evidence("[Data: Sources (500)]", retrieved), [])
        self.assertEqual(source_score("[Data: Sources (500)]", retrieved, [gold((171,))]), 0)

    def test_community_report_page_is_never_a_fallback_target(self) -> None:
        report = evidence("9", 171, "GraphRAG Community Report", source_type="community_report")
        self.assertEqual(cited_evidence("[Data: Sources (171)]", [evidence("1", 5), report]), [])


class SourceScoreTests(unittest.TestCase):
    def test_cross_page_evidence_covers_all_pages_for_source_metrics(self) -> None:
        cross_page = replace(evidence("1", 125), pages=(125, 126))

        self.assertEqual(source_score("[Data: Sources (1)]", [cross_page], [gold((126,))]), 1.0)
        self.assertEqual(
            cited_sources("[Data: Sources (1)]", [cross_page]),
            [{"document_id": "A.pdf", "document_name": "A.pdf", "pages": [125, 126]}],
        )

    def test_not_applicable_without_gold_or_text_units(self) -> None:
        self.assertIsNone(source_score("[Data: Sources (1)]", [evidence("1", 10)], []))
        report = evidence("9", None, "GraphRAG Community Report", source_type="community_report")
        self.assertIsNone(source_score("[Data: Reports (9)]", [report], [gold((10,))]))

    def test_exact_and_adjacent_page_hits(self) -> None:
        retrieved = [evidence("1", 10)]
        self.assertEqual(source_score("[Data: Sources (1)]", retrieved, [gold((10,))]), 1.0)
        self.assertEqual(source_score("[Data: Sources (1)]", retrieved, [gold((11,))]), 1.0)
        self.assertEqual(source_score("[Data: Sources (1)]", retrieved, [gold((12,))]), 0.5)

    def test_page_recall_over_multiple_gold_pages(self) -> None:
        retrieved = [evidence("1", 10), evidence("2", 20, rank=2), evidence("3", 40, rank=3)]
        # Single-document projects (no document-only credit) keep the plain recall.
        self.assertAlmostEqual(
            source_score("[Data: Sources (1)]", retrieved, [gold((10, 20, 30))], 0.0), 0.3333
        )
        self.assertAlmostEqual(
            source_score("[Data: Sources (1, 2)]", retrieved, [gold((10, 20, 30))]), 0.6667
        )
        self.assertEqual(source_score("[Data: Sources (1, 2)]", retrieved, [gold((10, 20))]), 1.0)

    def test_partial_page_hit_never_scores_below_document_only(self) -> None:
        # F-73: 1 of 3 gold pages (0.333) used to score below the wrong page of the right document (0.5).
        retrieved = [evidence("1", 10), evidence("2", 40, rank=2)]
        self.assertEqual(source_score("[Data: Sources (1)]", retrieved, [gold((10, 20, 30))]), 0.5)
        self.assertEqual(source_score("[Data: Sources (2)]", retrieved, [gold((10, 20, 30))]), 0.5)
        self.assertEqual(
            source_score("[Data: Sources (1)]", retrieved, [gold((10, 20, 30, 60))]), 0.5
        )

    def test_partial_hit_floor_on_saved_scores(self) -> None:
        self.assertEqual(partial_hit_floor(0.3333), 0.5)
        self.assertEqual(partial_hit_floor(0.25, 0.5), 0.5)
        self.assertEqual(partial_hit_floor(0.6667), 0.6667)
        self.assertEqual(partial_hit_floor(1.0), 1.0)
        self.assertEqual(partial_hit_floor(0.0), 0.0)
        self.assertIsNone(partial_hit_floor(None))
        self.assertEqual(partial_hit_floor(0.3333, 0.0), 0.3333)

    def test_wrong_document_or_no_citation_scores_zero(self) -> None:
        retrieved = [evidence("1", 10, "B.pdf"), evidence("2", 10, rank=2)]
        self.assertEqual(source_score("[Data: Sources (1)]", retrieved, [gold((10,))]), 0.0)
        self.assertEqual(source_score("沒有引用", retrieved, [gold((10,))]), 0.0)
        # A cited id missing from the retrieved context cannot be resolved.
        self.assertEqual(source_score("[Data: Sources (99)]", retrieved, [gold((10,))]), 0.0)

    def test_document_only_credit_can_be_turned_off(self) -> None:
        retrieved = [evidence("1", 10)]
        self.assertEqual(source_score("[Data: Sources (1)]", retrieved, [gold((50,))], 0.0), 0.0)
        self.assertEqual(source_score("[Data: Sources (1)]", retrieved, [gold((10,))], 0.0), 1.0)
        self.assertEqual(source_score("[Data: Sources (1)]", retrieved, [gold((10, 50))], 0.0), 0.5)

    def test_document_only_gold(self) -> None:
        retrieved = [evidence("1", 10)]
        self.assertEqual(source_score("[Data: Sources (1)]", retrieved, [gold(())]), 1.0)
        self.assertEqual(source_score("[Data: Sources (1)]", retrieved, [gold((), "B.pdf")]), 0.0)


class CombinedScoreTests(unittest.TestCase):
    def test_weighted_mix_and_fallback(self) -> None:
        # Without an eligible judge the source score never changes the result.
        self.assertEqual(combined_score(1.0, 0.0), 1.0)
        self.assertEqual(combined_score(0.0, 1.0), 0.0)
        self.assertEqual(combined_score(0.75, None, bonus_share=1.0), 0.75)
        self.assertIsNone(combined_score(None, 1.0, bonus_share=1.0))

    def test_bonus_scales_with_source_weight_and_judge_share(self) -> None:
        self.assertEqual(combined_score(0.0, 0.5, bonus_share=1.0), 0.05)
        self.assertEqual(combined_score(0.5, 1.0, 0.2, bonus_share=1.0), 0.7)
        self.assertEqual(combined_score(0.5, 1.0, bonus_share=0.5), 0.55)
        self.assertEqual(combined_score(0.0, 0.0, bonus_share=1.0), 0.0)

    def test_bonus_is_capped_at_full_score(self) -> None:
        self.assertEqual(combined_score(0.5, 1.0, 1.0, bonus_share=1.0), 1.0)

    def test_weight_validation(self) -> None:
        self.assertEqual(validate_source_weight("0.2"), 0.2)
        for bad in (-0.1, 1.5, "x"):
            with self.assertRaises(ValueError):
                validate_source_weight(bad)


if __name__ == "__main__":
    unittest.main()
