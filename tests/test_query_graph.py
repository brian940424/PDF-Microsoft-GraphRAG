import html
import json
import re
import unittest

import pandas as pd

from automotive_graphrag import query_graph
from automotive_graphrag.global_reports import keep_cited_reports
from automotive_graphrag.drift_compat import _record_primer_reports
from automotive_graphrag.query_graph import (
    build_query_graph,
    graph_section_visible,
    cited_ids,
    context_records,
    query_graph_iframe,
    render_query_graph_page,
)


def index_tables() -> dict[str, pd.DataFrame]:
    """A tiny index: three brake entities from passage tu1, a wiper entity from tu2."""
    entities = pd.DataFrame([
        {"id": "u-pad", "human_readable_id": 1, "title": "BRAKE PAD", "type": "COMPONENT",
         "description": "Pad", "text_unit_ids": ["tu1"], "degree": 4},
        {"id": "u-rotor", "human_readable_id": 2, "title": "DISC ROTOR", "type": "COMPONENT",
         "description": "Rotor", "text_unit_ids": ["tu1"], "degree": 2},
        {"id": "u-limit", "human_readable_id": 3, "title": "WEAR LIMIT", "type": "SPECIFICATION",
         "description": "2.0 mm", "text_unit_ids": ["tu1"], "degree": 1},
        {"id": "u-wiper", "human_readable_id": 4, "title": "WIPER MOTOR", "type": "COMPONENT",
         "description": "Wiper", "text_unit_ids": ["tu2"], "degree": 1},
    ])
    relationships = pd.DataFrame([
        {"id": "r-a", "human_readable_id": 10, "source": "BRAKE PAD", "target": "DISC ROTOR",
         "description": "Pad presses rotor", "weight": 2.0, "text_unit_ids": ["tu1"]},
        {"id": "r-b", "human_readable_id": 11, "source": "BRAKE PAD", "target": "WEAR LIMIT",
         "description": "Pad wear limit", "weight": 1.0, "text_unit_ids": ["tu1"]},
        {"id": "r-c", "human_readable_id": 12, "source": "WIPER MOTOR", "target": "BRAKE PAD",
         "description": "Unrelated", "weight": 1.0, "text_unit_ids": ["tu2"]},
    ])
    communities = pd.DataFrame([
        {"community": 0, "level": 0, "parent": -1, "title": "Community 0",
         "entity_ids": ["u-pad", "u-rotor", "u-limit", "u-wiper"], "size": 4},
        {"community": 1, "level": 1, "parent": 0, "title": "Community 1",
         "entity_ids": ["u-pad", "u-rotor", "u-limit"], "size": 3},
        {"community": 2, "level": 1, "parent": 0, "title": "Community 2", "entity_ids": ["u-wiper"], "size": 1},
    ])
    community_reports = pd.DataFrame([
        {"community": 0, "title": "Chassis", "summary": "All", "rank": 5.0},
        {"community": 1, "title": "Brakes", "summary": "Brake pads and rotors", "rank": 8.0},
        {"community": 2, "title": "Wipers", "summary": "Wiper system", "rank": 3.0},
    ])
    text_units = pd.DataFrame([
        {"id": "tu1", "human_readable_id": 101, "entity_ids": ["u-pad", "u-rotor", "u-limit"],
         "relationship_ids": ["r-a", "r-b"]},
        {"id": "tu2", "human_readable_id": 102, "entity_ids": ["u-wiper"], "relationship_ids": ["r-c"]},
    ])
    return {
        "entities": entities, "relationships": relationships, "communities": communities,
        "community_reports": community_reports, "text_units": text_units,
    }


def evidence(unit: str, cited: bool, page: int = 30) -> dict:
    return {"evidence_id": "E1", "text_unit_id": unit, "document_id": "BR.pdf", "section_path": "BR > PAD",
            "page": page, "pages": [page], "cited": cited}


def element(graph: dict, element_id: str) -> dict:
    return next(item for item in graph["elements"] if item["data"]["id"] == element_id)


class CitationParsingTests(unittest.TestCase):
    def test_reads_every_context_table_from_data_blocks(self) -> None:
        found = cited_ids(
            "Pad [Data: Entities (1, 3); Relationships (10)]. Rotor [Data: Reports (1); Sources (101, +more)]."
        )
        self.assertEqual(found["entities"], {"1", "3"})
        self.assertEqual(found["relationships"], {"10"})
        self.assertEqual(found["reports"], {"1"})
        self.assertEqual(found["sources"], {"101"})

    def test_context_records_merge_nested_contexts_once_per_id(self) -> None:
        context = {"entities": [{"id": "1"}], "steps": [{"entities": [{"id": "1"}, {"id": "2"}]}]}
        self.assertEqual([item["id"] for item in context_records(context, "entities")], ["1", "2"])


class EntityGraphTests(unittest.TestCase):
    def test_local_context_marks_cited_and_passage_related_elements(self) -> None:
        context = {
            "entities": [{"id": "1", "entity": "BRAKE PAD"}, {"id": "2", "entity": "DISC ROTOR"},
                         {"id": "4", "entity": "WIPER MOTOR"}],
            "relationships": [{"id": "10", "source": "BRAKE PAD", "target": "DISC ROTOR"},
                              {"id": "11", "source": "BRAKE PAD", "target": "WEAR LIMIT"},
                              {"id": "12", "source": "WIPER MOTOR", "target": "BRAKE PAD"}],
            "reports": [{"id": "1", "title": "Brakes", "content": "Brake pads"}],
        }
        graph = build_query_graph(
            "Pad limit 2 mm [Data: Entities (2); Sources (101)]", context, "local", index_tables(),
            [evidence("tu1", cited=True)],
        )

        self.assertEqual(graph["mode"], "entity")
        rotor = element(graph, "e2")
        self.assertTrue(rotor["data"]["cited"])
        self.assertIn("cited", rotor["classes"])
        pad = element(graph, "e1")
        self.assertTrue(pad["data"]["related"])  # its passage tu1 is cited
        self.assertEqual(pad["data"]["pages"], ["E1 BR p.30（回答引用）"])
        wiper = element(graph, "e4")
        self.assertFalse(wiper["data"]["related"])
        self.assertIn("unrelated", wiper["classes"])
        limit = element(graph, "e3")  # only a relationship endpoint
        self.assertFalse(limit["data"]["in_context"])
        self.assertIn("outside", limit["classes"])
        self.assertTrue(element(graph, "r11")["data"]["related"])
        self.assertFalse(element(graph, "r12")["data"]["related"])
        # The context report is the region that holds the brake entities.
        self.assertEqual(pad["data"]["parent"], "c1")
        self.assertNotIn("parent", wiper["data"])
        self.assertEqual(graph["stats"]["regions"], 1)

    def test_local_without_context_reports_draws_no_regions(self) -> None:
        context = {"entities": [{"id": "1", "entity": "BRAKE PAD"}, {"id": "4", "entity": "WIPER MOTOR"}]}
        graph = build_query_graph("[Data: Sources (101)]", context, "local", index_tables(),
                                  [evidence("tu1", cited=True)])
        self.assertEqual(graph["stats"]["regions"], 0)
        self.assertNotIn("parent", element(graph, "e1")["data"])

    def test_basic_draws_nothing(self) -> None:
        graph = build_query_graph("[Data: Sources (101)]", {"sources": [{"id": "101", "text": "x"}]}, "basic",
                                  index_tables(), [evidence("tu1", cited=True)])
        self.assertEqual(graph["mode"], "empty")
        self.assertEqual(graph["elements"], [])

    def test_too_many_entities_keep_cited_ones_first(self) -> None:
        original = query_graph.MAX_ENTITIES
        query_graph.MAX_ENTITIES = 2
        try:
            context = {"entities": [{"id": str(n), "entity": title} for n, title in
                                    ((1, "BRAKE PAD"), (2, "DISC ROTOR"), (3, "WEAR LIMIT"), (4, "WIPER MOTOR"))]}
            graph = build_query_graph("[Data: Entities (4)]", context, "local", index_tables(), [])
        finally:
            query_graph.MAX_ENTITIES = original
        kept = {item["data"]["id"] for item in graph["elements"] if item["data"]["kind"] == "entity"}
        self.assertIn("e4", kept)
        self.assertEqual(len(kept), 2)
        self.assertEqual(graph["truncated"], 2)

    def test_record_from_before_a_rebuild_is_flagged(self) -> None:
        # Entity 1 was "OLD NAME" when this answer was made; the rebuilt index calls it BRAKE PAD.
        context = {"entities": [{"id": "1", "entity": "OLD NAME"}, {"id": "2", "entity": "DISC ROTOR"}]}
        graph = build_query_graph("", context, "local", index_tables(), [])
        self.assertEqual(graph["stale"], 1)
        self.assertIn("重新建過圖", graph["message"])

        fresh = build_query_graph("", {"entities": [{"id": "2", "entity": "DISC ROTOR"}]}, "local",
                                  index_tables(), [])
        self.assertEqual(fresh["stale"], 0)
        self.assertEqual(fresh["message"], "")

    def test_without_graph_data_says_why(self) -> None:
        graph = build_query_graph("answer", {"sources": []}, "local", {}, [])
        self.assertEqual(graph["mode"], "empty")
        self.assertIn("沒有實體", query_graph_iframe(graph))

    def test_basic_answers_hide_the_graph_section(self) -> None:
        self.assertFalse(graph_section_visible({"method": "basic"}))
        self.assertTrue(graph_section_visible({"method": "local"}))
        self.assertFalse(graph_section_visible(None))


class CommunityGraphTests(unittest.TestCase):
    def test_global_reports_are_nested_and_marked_by_citation_or_cited_passage(self) -> None:
        context = {"reports": [{"id": "1", "title": "Brakes", "rank": "8"}],
                   "report_index": [{"id": "0", "title": "Chassis", "rank": 5.0},
                                    {"id": "1", "title": "Brakes", "rank": 8.0},
                                    {"id": "2", "title": "Wipers", "rank": 3.0}]}
        graph = build_query_graph("[Data: Reports (2)] and [Data: Sources (101)]", context, "global",
                                  index_tables(), [evidence("tu1", cited=True)])

        self.assertEqual(graph["mode"], "community")
        self.assertEqual(graph["stats"]["reports"], 3)
        self.assertTrue(element(graph, "c2")["data"]["cited"])
        self.assertTrue(element(graph, "c1")["data"]["related"])  # holds entities of cited passage tu1
        self.assertEqual(element(graph, "c1")["data"]["parent"], "c0")
        self.assertIn("region", element(graph, "c0")["classes"])

    def test_global_places_main_members_inside_related_reports(self) -> None:
        context = {"report_index": [{"id": "0", "title": "Chassis", "rank": 5.0},
                                    {"id": "1", "title": "Brakes", "rank": 8.0},
                                    {"id": "2", "title": "Wipers", "rank": 3.0}]}
        graph = build_query_graph("[Data: Reports (2)] [Data: Sources (101)]", context, "global",
                                  index_tables(), [evidence("tu1", cited=True)])

        pad = element(graph, "e1")
        self.assertEqual(pad["data"]["parent"], "c1")  # the deepest related report that lists it
        self.assertTrue(pad["data"]["related"])
        self.assertIn("indirect", pad["classes"])
        self.assertEqual(element(graph, "e4")["data"]["parent"], "c2")
        self.assertFalse(element(graph, "e4")["data"]["related"])
        # The page can offer "view source" only if member entities name the evidence rows they come from.
        self.assertEqual(pad["data"]["page_count"], 1)
        self.assertTrue(pad["data"]["pages"][0].startswith("E1 "))
        self.assertEqual(element(graph, "e4")["data"]["pages"], [])  # its passage is not in this answer's evidence
        self.assertEqual({item["data"]["id"] for item in graph["elements"] if item["data"]["kind"] == "relationship"},
                         {"r10", "r11", "r12"})
        self.assertEqual(graph["stats"]["entities"], 4)

    def test_old_global_record_without_report_list_explains_itself(self) -> None:
        graph = build_query_graph("[Data: Sources (101)]", {"reports": [], "reports_in_context_count": 9},
                                  "global", index_tables(), [evidence("tu1", cited=True)])
        self.assertEqual(graph["mode"], "empty")
        self.assertIn("重新提問", graph["message"])

    def test_drift_draws_primer_and_follow_up_reports_with_folded_members(self) -> None:
        context = {"entities": [], "sources": [{"id": "101", "text": "x"}],
                   "reports": [{"id": "2", "title": "Wipers", "content": "w"}],
                   "drift_primer_reports": [{"id": "1", "order": 1}, {"id": "2", "order": 2}]}
        graph = build_query_graph("[Data: Sources (101)]", context, "drift", index_tables(),
                                  [evidence("tu1", cited=True)])

        self.assertEqual(graph["mode"], "community")
        reports = [item for item in graph["elements"] if item["data"]["kind"] == "report"]
        self.assertEqual({item["data"]["id"] for item in reports}, {"c1", "c2"})  # no other report is invented
        # Members of the related report are drawn; those of the unrelated one wait folded for a click.
        self.assertEqual(graph["stats"]["entities"], 3)
        self.assertEqual(graph["stats"]["folded_entities"], 1)
        self.assertEqual(element(graph, "e1")["data"]["parent"], "c1")
        self.assertNotIn("collapsed", element(graph, "e1")["data"])
        self.assertTrue(element(graph, "e4")["data"]["collapsed"])
        self.assertEqual(element(graph, "e4")["data"]["parent"], "c2")
        self.assertTrue(element(graph, "r12")["data"]["collapsed"])  # an edge to a folded member folds too
        self.assertNotIn("collapsed", element(graph, "r10")["data"])
        self.assertNotIn("region", element(graph, "c2")["classes"])  # a report with only folded members is a leaf
        self.assertIn("region", element(graph, "c1")["classes"])
        brakes = element(graph, "c1")
        self.assertEqual(brakes["data"]["label"], "Brakes")  # title from the index
        self.assertEqual(brakes["data"]["stage"], "起手")
        self.assertIn("primer", brakes["classes"])
        self.assertTrue(brakes["data"]["related"])
        self.assertEqual(element(graph, "c2")["data"]["stage"], "起手＋子查詢")

    def test_old_drift_record_without_reports_explains_itself(self) -> None:
        graph = build_query_graph("[Data: Sources (101)]", {"entities": [], "sources": []}, "drift",
                                  index_tables(), [evidence("tu1", cited=True)])
        self.assertEqual(graph["mode"], "empty")
        self.assertIn("DRIFT", graph["message"])

    def test_keep_cited_reports_stores_a_compact_report_index(self) -> None:
        reports = [{"id": str(n), "title": f"R{n}", "rank": str(n), "content": "long text"} for n in range(5)]
        context = keep_cited_reports({"reports": reports}, "[Data: Reports (3)]", None)
        self.assertEqual([item["id"] for item in context["reports"]], ["3"])
        self.assertEqual([item["id"] for item in context["report_index"]], ["4", "3", "2", "1", "0"])
        self.assertNotIn("content", context["report_index"][0])


class DriftPrimerTests(unittest.TestCase):
    def test_primer_reports_are_recorded_without_changing_the_result(self) -> None:
        import asyncio
        from types import SimpleNamespace

        top_k = pd.DataFrame([{"short_id": "7", "community_id": "7", "full_content": "x"},
                              {"short_id": "3", "community_id": "3", "full_content": "y"}])

        async def build_context(query, **kwargs):
            return top_k, {"llm_calls": 0}

        engine = SimpleNamespace(context_builder=SimpleNamespace(build_context=build_context))
        sink: list = []
        _record_primer_reports(engine, sink)
        result = asyncio.run(engine.context_builder.build_context("q"))

        self.assertIs(result[0], top_k)
        self.assertEqual([(item["id"], item["order"]) for item in sink], [("7", 1), ("3", 2)])


class PageTests(unittest.TestCase):
    def test_page_loads_local_scripts_and_cannot_be_closed_by_data(self) -> None:
        graph = build_query_graph("", {"entities": [{"id": "1", "entity": "</script><b>x"}]}, "local", {}, [])
        page = render_query_graph_page(graph)
        self.assertNotIn("cdn", page)
        self.assertIn('src="gradio_api/file=', page)
        data = re.search(r'id="graph-data">(.*?)</script>', page, re.S).group(1)
        self.assertEqual(json.loads(data)["elements"][0]["data"]["label"], "</script><b>x")
        frame = query_graph_iframe(graph)
        self.assertTrue(frame.startswith("<iframe"))
        self.assertIn(html.escape("<\\/script>"), frame)

    def test_page_offers_svg_and_png_export_without_extra_scripts(self) -> None:
        page = render_query_graph_page(build_query_graph("", {"entities": [{"id": "1", "entity": "PAD"}]}, "local", {}, []))
        self.assertIn('id="export-svg"', page)
        self.assertIn('id="export-png"', page)
        # SVG is written by the page itself; the cytoscape-svg plugin is GPLv3 and is not bundled.
        scripts = re.findall(r'<script src="([^"]+)"', page)
        self.assertEqual(len(scripts), len(query_graph.SCRIPT_FILES))
        self.assertFalse(any("svg" in src for src in scripts))

    def test_page_has_focus_filter_fullscreen_and_evidence_jump(self) -> None:
        graph = build_query_graph("", {"entities": [{"id": "1", "entity": "PAD"}]}, "local", {}, [])
        page = render_query_graph_page(graph)
        for marker in ('id="depth"', 'id="unfocus"', 'id="fullscreen"', 'id="hint"', "graph-evidence", "ResizeObserver"):
            self.assertIn(marker, page)
        self.assertIn("allowfullscreen", query_graph_iframe(graph))

    def test_page_is_usable_on_narrow_screens(self) -> None:
        graph = build_query_graph("", {"entities": [{"id": "1", "entity": "PAD"}]}, "local", {}, [])
        page = render_query_graph_page(graph)
        # Below 760px the side panel becomes a bottom sheet that the person opens and closes.
        for marker in ("@media (max-width:760px)", 'id="sheetbtn"', "sheet-open", 'id="fsexit"', "graph-fullscreen", "pointer:coarse"):
            self.assertIn(marker, page)
        # The frame must follow the screen width instead of keeping a fixed desktop height.
        self.assertIn("clamp(", query_graph_iframe(graph))
        # Iframes that cannot go fullscreen natively (iPhone) are pinned over the page by the host script.
        self.assertIn("graph-fullscreen", query_graph.GRAPH_EVIDENCE_JUMP_JS)

    def test_static_scripts_are_present(self) -> None:
        for name in query_graph.SCRIPT_FILES:
            self.assertTrue((query_graph.STATIC_DIR / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()


def test_answer_links_map_cited_sentences_to_nodes():
    graph = {"elements": [{"data": {"id": "e3"}}, {"data": {"id": "r7"}}, {"data": {"id": "c1"}}]}
    answer = "煞車片要更換。[Data: Entities (3, 99); Relationships (7)] 另一句沒有引用。 報告說明。[Data: Reports (1)]"
    links = query_graph.answer_links(answer, graph)
    assert [item["ids"] for item in links] == [["e3", "r7"], ["c1"]]
    assert links[0]["text"].startswith("煞車片要更換")
