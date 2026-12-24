"""Draw the graph context one answer used as a zoomable 2D map (F-82).

GraphRAG keeps the entities, relationships and community reports it put in the prompt in the
query context (``QueryResult.context``), but only the source passages and reports become
Evidence. This module turns that context into a Cytoscape.js graph: community reports are
regions, entities are places inside them and relationships are the roads between them.

Nothing here calls a model or reruns retrieval. Entity types, degrees and passage ids come from
the index tables already held by ``GraphIndexManager``; only the rows the context names are
looked up, so the cost does not grow with the size of the whole graph.

"Related to the answer" means the answer cites the element itself (``[Data: Entities (…)]``)
or one of its source passages is a cited Evidence item. Local answers mostly cite Sources only,
so without the second rule almost nothing would be marked.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .evaluation.source_scoring import _CITATION_BLOCK

STATIC_DIR = Path(__file__).resolve().parent / "static" / "graph"
SCRIPT_FILES = ("cytoscape.min.js", "layout-base.js", "cose-base.js", "cytoscape-fcose.js")

MAX_ENTITIES = 150
MAX_REPORTS = 200
DESCRIPTION_LIMIT = 500
SUMMARY_LIMIT = 800
EDGE_LABEL_LIMIT = 40
GRAPH_HEIGHT_PX = 680

TYPE_COLORS = (  # mid-saturation: readable on white and on dark; gold and coral are kept for "related" / "cited"
    "#3b82f6", "#10b981", "#8b5cf6", "#ec4899", "#06b6d4",
    "#84cc16", "#6366f1", "#14b8a6", "#0ea5e9", "#a855f7",
)
OTHER_TYPE_COLOR = "#94a3b8"
REGION_COLORS = (
    "#3b82f6", "#10b981", "#f59e0b", "#8b5cf6", "#ec4899",
    "#06b6d4", "#84cc16", "#f97316", "#6366f1", "#14b8a6",
)

_GROUP = re.compile(r"\b(Entities|Relationships|Reports|Sources?)\s*\(([^)]*)\)", re.IGNORECASE)
_GROUP_KEYS = {"entities": "entities", "relationships": "relationships", "reports": "reports",
               "sources": "sources", "source": "sources"}

METHOD_MESSAGES = {
    "basic": "Basic 模式只使用文字段落，沒有實體、關係或社群報告可畫。",
}


# Runs in the Gradio page (not in the graph iframe): the graph's "查看原文" buttons post
# {type: "graph-evidence", evidenceId: "E7"}; this finds that row in the evidence table, clicks it
# (the full pointer sequence, which fires the table's own select handler) and scrolls the passage and page preview into view.
GRAPH_EVIDENCE_JUMP_JS = r"""() => {
  if (window.__graphEvidenceJump) return;
  window.__graphEvidenceJump = true;
  // Where the browser cannot fullscreen an iframe (iPhone), pin it over the whole screen instead.
  const pin = (frame, on) => {
    if (on && frame.dataset.pinned == null) {
      frame.dataset.pinned = frame.style.cssText;
      frame.style.cssText += ";position:fixed;inset:0;width:100vw;height:100dvh;max-height:none;min-height:0;z-index:2147483000;border:0;border-radius:0";
      document.documentElement.style.overflow = "hidden";
    } else if (!on && frame.dataset.pinned != null) {
      frame.style.cssText = frame.dataset.pinned; delete frame.dataset.pinned;
      document.documentElement.style.overflow = "";
    }
    frame.contentWindow.postMessage({type: "graph-fullscreen-state", on: on}, "*");
  };
  window.addEventListener("message", (event) => {
    const data = event.data;
    if (!data || (data.type !== "graph-evidence" && data.type !== "graph-fullscreen")) return;
    const frame = [...document.querySelectorAll('iframe[title="知識圖譜脈絡"]')]
      .find((item) => item.contentWindow === event.source);
    if (!frame) return;
    if (data.type === "graph-fullscreen") { pin(frame, !!data.on); return; }
    if (!/^E\d+$/.test(String(data.evidenceId || ""))) return;
    pin(frame, false);
    if (document.fullscreenElement) document.exitFullscreen();
    const root = frame.closest(".gradio-container") || document;
    const wanted = new RegExp("^" + data.evidenceId + "(?!\\d)");
    // Gradio keeps a hidden <td> copy of the table for measuring; only the role=gridcell cells react to clicks.
    const matches = (item) => wanted.test((item.textContent || "").trim());
    const cell = [...root.querySelectorAll("[role=gridcell]")].find(matches)
      || [...root.querySelectorAll("table td")].find(matches);
    if (!cell) return;
    // A bare click() is ignored by the table; it reacts to the whole pointer sequence a mouse produces.
    for (const [type, Ctor] of [["pointerdown", PointerEvent], ["mousedown", MouseEvent], ["pointerup", PointerEvent],
                                ["mouseup", MouseEvent], ["click", MouseEvent]]) {
      cell.dispatchEvent(new Ctor(type, {bubbles: true, cancelable: true, view: window, button: 0,
                                         buttons: type.endsWith("down") ? 1 : 0}));
    }
    setTimeout(() => {
      const target = document.getElementById("portal-evidence-text") || document.getElementById("admin-evidence-text") || cell;
      target.scrollIntoView({behavior: "smooth", block: "start"});
    }, 400);
  });
}"""


def static_paths() -> list[Path]:
    """Directories Gradio must serve for the graph page's scripts."""
    return [STATIC_DIR]


def cited_ids(answer: str | None) -> dict[str, set[str]]:
    """Ids the answer cites in ``[Data: …]`` blocks, by context table."""
    found: dict[str, set[str]] = {key: set() for key in ("entities", "relationships", "reports", "sources")}
    for block in _CITATION_BLOCK.finditer(answer or ""):
        for name, values in _GROUP.findall(block.group(1)):
            key = _GROUP_KEYS[name.lower()]
            found[key].update(part.strip() for part in values.split(",") if part.strip().isdigit())
    return found


def context_records(context: Any, key: str) -> list[dict[str, Any]]:
    """Records of one context table, gathered from nested (DRIFT, Agentic) contexts, first id wins."""
    result: list[dict[str, Any]] = []
    seen: set[str] = set()

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            records = value.get(key)
            if isinstance(records, list):
                for item in records:
                    if isinstance(item, Mapping) and item.get("id") is not None:
                        record_id = str(item["id"])
                        if record_id not in seen:
                            seen.add(record_id)
                            result.append(dict(item))
            for nested_key, nested in value.items():
                if nested_key != key:
                    visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    visit(context or {})
    return result


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in {"false", "0", "", "no"}
    return bool(value) if value is not None else True


def _number(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clip(text: Any, limit: int) -> str:
    value = str(text or "").strip()
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


def _id_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    try:
        return [str(item) for item in value]
    except TypeError:
        return []


def _rows_by(frame: Any, column: str, values: set[str]) -> dict[str, dict[str, Any]]:
    """Rows of ``frame`` whose ``column`` (compared as text) is in ``values``, keyed by that text."""
    if frame is None or not values or column not in getattr(frame, "columns", ()):
        return {}
    keys = frame[column].astype(str)
    subset = frame[keys.isin(values)]
    return {str(row[column]): row for row in subset.to_dict("records")}


def _evidence_sources(evidence_values: Sequence[Mapping[str, Any]] | None) -> tuple[set[str], dict[str, str]]:
    """Cited passage ids and a page label for every retrieved passage."""
    cited: set[str] = set()
    labels: dict[str, str] = {}
    for item in evidence_values or ():
        unit = str(item.get("text_unit_id") or "")
        if not unit:
            continue
        pages = sorted({int(page) for page in item.get("pages") or () if page is not None})
        if not pages and item.get("page") is not None:
            pages = [int(item["page"])]
        page_text = ""
        if pages:
            page_text = f"p.{pages[0]}" if len(pages) == 1 else f"p.{pages[0]}–{pages[-1]}"
        document = str(item.get("section_path") or "").split(" > ", 1)[0] or str(item.get("document_id") or "")
        label = " ".join(part for part in (document, page_text) if part) or str(item.get("evidence_id") or unit)
        if item.get("cited"):
            cited.add(unit)
            label += "（回答引用）"
        labels.setdefault(unit, f"{item.get('evidence_id', '')} {label}".strip())
    return cited, labels


def _palette(keys: Sequence[str], colors: Sequence[str]) -> dict[str, str]:
    return {key: colors[index % len(colors)] for index, key in enumerate(keys)}


def answer_links(answer: str | None, graph: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Answer sentences that carry ``[Data: …]`` citations, with the graph nodes each one points at."""
    present = {str(element["data"].get("id")) for element in graph.get("elements", [])}
    prefix = {"entities": "e", "relationships": "r", "reports": "c"}
    links: list[dict[str, Any]] = []
    for line in re.split(r"(?<=[。！？])(?!\s*\[)|(?<=[.!?])(?!\s*\[)\s+|\n+", answer or ""):
        ids: list[str] = []
        for block in _CITATION_BLOCK.finditer(line):
            for name, values in _GROUP.findall(block.group(1)):
                key = _GROUP_KEYS[name.lower()]
                if key not in prefix:
                    continue
                for part in values.split(","):
                    node_id = prefix[key] + part.strip()
                    if part.strip().isdigit() and node_id in present and node_id not in ids:
                        ids.append(node_id)
        text = _CITATION_BLOCK.sub("", line).strip(" -*#\t")
        if ids and text:
            links.append({"text": _clip(text, 160), "ids": ids})
    return links[:20]


def build_query_graph(
    answer: str | None,
    context: Mapping[str, Any] | None,
    method: str | None,
    dataframes: Mapping[str, Any] | None = None,
    evidence_values: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Graph data for the page: only what this method put in front of the model.

    Local: the entities, relationships and reports in its context. Global: the reports it read,
    with the main members of the reports the answer rests on (used through the report text).
    DRIFT: the reports of its primer and follow-up searches (its follow-ups carry no entities, so the
    members shown inside them come from the index; those of reports the answer did not use start folded).
    Basic uses no graph data.
    """
    graph = _build_query_graph(answer, context, method, dataframes, evidence_values)
    graph["answer_links"] = answer_links(answer, graph)
    return graph


def _build_query_graph(
    answer: str | None,
    context: Mapping[str, Any] | None,
    method: str | None,
    dataframes: Mapping[str, Any] | None = None,
    evidence_values: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    method = (method or "").lower()
    dataframes = dataframes or {}
    if method == "basic":
        return _empty(method, METHOD_MESSAGES["basic"])
    cited = cited_ids(answer)
    cited_units, unit_labels = _evidence_sources(evidence_values)
    reports = context_records(context, "reports")
    if method == "global":
        known = {str(item["id"]) for item in reports}
        reports += [item for item in context_records(context, "report_index") if str(item["id"]) not in known]
        if not reports:
            return _empty(method, "這筆 Global 紀錄沒有保存讀過的社群報告清單（較早的紀錄只保存回答引用的報告）。重新提問即可畫出圖譜。")
        return _community_graph(method, reports, cited, cited_units, dataframes, with_members=True, unit_labels=unit_labels)
    if method == "drift":
        records = _drift_report_records(context, reports)
        if not records:
            return _empty(method, "這筆 DRIFT 紀錄沒有保存起手階段用到的社群報告，子查詢也沒有放入報告。重新提問即可畫出圖譜。")
        return _community_graph(
            method, records, cited, cited_units, dataframes, with_members=True, expand_rest=True, unit_labels=unit_labels,
        )
    entities = context_records(context, "entities")
    relationships = context_records(context, "relationships")
    if entities or relationships:
        return _entity_graph(method, entities, relationships, reports, cited, cited_units, unit_labels, dataframes)
    if reports:
        return _community_graph(method, reports, cited, cited_units, dataframes, with_members=False)
    return _empty(method, "這次查詢的 context 沒有實體、關係或社群報告可畫。")


def _empty(method: str, message: str) -> dict[str, Any]:
    return {"mode": "empty", "method": method, "elements": [], "message": message, "stats": {}}


def _drift_report_records(context: Any, reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Primer reports (picked by similarity to the question) first, then follow-up search reports."""
    records: dict[str, dict[str, Any]] = {}
    for item in context_records(context, "drift_primer_reports"):
        records[str(item["id"])] = {**item, "stage": "primer"}
    for item in reports:
        key = str(item["id"])
        if key in records:
            records[key] = {**item, **records[key], "stage": "both"}
        else:
            records[key] = {**item, "stage": "follow_up"}
    return list(records.values())


def _passage_entity_uuids(units: set[str], dataframes: Mapping[str, Any]) -> set[str]:
    """Entities the index extracted from these passages."""
    found: set[str] = set()
    for row in _rows_by(dataframes.get("text_units"), "id", units).values():
        found.update(_id_list(row.get("entity_ids")))
    return found


def _memberships(dataframes: Mapping[str, Any], entity_uuids: set[str]) -> list[tuple[str, str, int]]:
    """(entity uuid, community, level) for every community that lists one of these entities."""
    communities = dataframes.get("communities")
    if communities is None or not entity_uuids or "entity_ids" not in getattr(communities, "columns", ()):
        return []
    exploded = communities[["community", "level", "entity_ids"]].explode("entity_ids")
    exploded = exploded[exploded["entity_ids"].astype(str).isin(entity_uuids)]
    return [
        (str(uuid), str(community), int(level))
        for uuid, community, level in zip(exploded["entity_ids"], exploded["community"], exploded["level"])
    ]


def _entity_graph(
    method: str,
    entity_records: list[dict[str, Any]],
    relationship_records: list[dict[str, Any]],
    report_records: list[dict[str, Any]],
    cited: dict[str, set[str]],
    cited_units: set[str],
    unit_labels: dict[str, str],
    dataframes: Mapping[str, Any],
) -> dict[str, Any]:
    entities_frame = dataframes.get("entities")
    by_id = _rows_by(entities_frame, "human_readable_id", {str(item["id"]) for item in entity_records})
    context_titles = {str(row.get("title")) for row in by_id.values()}
    context_titles.update(str(item.get("entity")) for item in entity_records if item.get("entity"))
    endpoint_titles = {
        str(item.get(side)) for item in relationship_records for side in ("source", "target") if item.get(side)
    }
    by_title = _rows_by(entities_frame, "title", endpoint_titles - context_titles)
    relationship_rows = _rows_by(
        dataframes.get("relationships"), "human_readable_id", {str(item["id"]) for item in relationship_records},
    )

    # A record made before the graph was rebuilt names entities by numbers that now mean other entities.
    stale = sum(
        1 for item in entity_records
        if str(item["id"]) not in by_id
        or (item.get("entity") and str(item["entity"]) != str(by_id[str(item["id"])].get("title")))
    ) if entities_frame is not None else 0

    nodes: dict[str, dict[str, Any]] = {}  # keyed by entity title, which relationships refer to

    def add_entity(title: str, record: Mapping[str, Any] | None, row: Mapping[str, Any] | None, in_context: bool):
        if not title or title in nodes:
            return
        row = row or {}
        record = record or {}
        hrid = str(row.get("human_readable_id", record.get("id", "")))
        units = _id_list(row.get("text_unit_ids"))
        nodes[title] = {
            "id": f"e{hrid}" if hrid else f"e:{title}",
            "hrid": hrid,
            "label": title,
            "type": str(row.get("type") or "") or "未知類型",
            "description": _clip(row.get("description") or record.get("description"), DESCRIPTION_LIMIT),
            "degree": int(_number(row.get("degree", record.get("number of relationships")), 0)),
            "uuid": str(row.get("id") or ""),
            "units": units,
            "in_context": in_context,
            "cited": hrid in cited["entities"],
            "from_cited_source": bool(cited_units.intersection(units)),
        }

    for record in entity_records:
        row = by_id.get(str(record["id"]))
        title = str((row or {}).get("title") or record.get("entity") or "")
        add_entity(title, record, row, _truthy(record.get("in_context", True)))
    for title in sorted(endpoint_titles):
        if title not in nodes:
            add_entity(title, None, by_title.get(title), False)

    edges: list[dict[str, Any]] = []
    for record in relationship_records:
        head, tail = str(record.get("source") or ""), str(record.get("target") or "")
        if head not in nodes or tail not in nodes:
            continue
        hrid = str(record["id"])
        row = relationship_rows.get(hrid, {})
        units = _id_list(row.get("text_unit_ids"))
        is_cited = hrid in cited["relationships"]
        edges.append({
            "id": f"r{hrid}",
            "hrid": hrid,
            "source": head,
            "target": tail,
            "description": _clip(row.get("description") or record.get("description"), DESCRIPTION_LIMIT),
            "weight": _number(row.get("weight", record.get("weight")), 1.0),
            "in_context": _truthy(record.get("in_context", True)),
            "cited": is_cited,
            "related": is_cited or bool(cited_units.intersection(units)),
        })
        if is_cited:
            nodes[head]["cited_edge"] = nodes[tail]["cited_edge"] = True

    for node in nodes.values():
        node["related"] = node["cited"] or node["from_cited_source"] or bool(node.pop("cited_edge", False))

    ordered = sorted(
        nodes.values(),
        key=lambda node: (node["cited"], node["related"], node["in_context"], node["degree"]),
        reverse=True,
    )
    kept = ordered[:MAX_ENTITIES]
    truncated = len(ordered) - len(kept)
    kept_titles = {node["label"] for node in kept}
    edges = [edge for edge in edges if edge["source"] in kept_titles and edge["target"] in kept_titles]

    regions = _regions(report_records, cited, dataframes, kept)

    type_order = sorted({node["type"] for node in kept}, key=lambda value: (-sum(n["type"] == value for n in kept), value))
    type_colors = _palette(type_order[: len(TYPE_COLORS)], TYPE_COLORS)
    elements: list[dict[str, Any]] = []
    for region in regions:
        elements.append({"data": region["data"], "classes": region["classes"]})
    max_degree = max((node["degree"] for node in kept), default=1) or 1
    title_to_id = {node["label"]: node["id"] for node in kept}
    for node in kept:
        pages = [unit_labels[unit] for unit in node["units"] if unit in unit_labels]
        data = {
            "id": node["id"],
            "kind": "entity",
            "label": node["label"],
            "type": node["type"],
            "description": node["description"],
            "degree": node["degree"],
            "size": round(16 + 38 * (node["degree"] / max_degree) ** 0.5, 1),
            "color": type_colors.get(node["type"], OTHER_TYPE_COLOR),
            "related": node["related"],
            "cited": node["cited"],
            "in_context": node["in_context"],
            "hrid": node["hrid"],
            "pages": pages[:12],
            "page_count": len(pages),
        }
        parent = node.get("region")
        if parent:
            data["parent"] = parent
        classes = ["entity", "related" if node["related"] else "unrelated"]
        if node["cited"]:
            classes.append("cited")
        if not node["in_context"]:
            classes.append("outside")
        elements.append({"data": data, "classes": " ".join(classes)})
    max_weight = max((edge["weight"] for edge in edges), default=1.0) or 1.0
    for edge in edges:
        classes = ["relationship", "related" if edge["related"] else "unrelated"]
        if edge["cited"]:
            classes.append("cited")
        elements.append({
            "data": {
                "id": edge["id"],
                "kind": "relationship",
                "source": title_to_id[edge["source"]],
                "target": title_to_id[edge["target"]],
                "label": _clip(edge["description"], EDGE_LABEL_LIMIT),
                "description": edge["description"],
                "weight": edge["weight"],
                "width": round(1 + 3 * edge["weight"] / max_weight, 2),
                "related": edge["related"],
                "cited": edge["cited"],
                "hrid": edge["hrid"],
                "source_label": edge["source"],
                "target_label": edge["target"],
            },
            "classes": " ".join(classes),
        })

    stats = {
        "entities": len(kept),
        "entities_in_context": sum(node["in_context"] for node in kept),
        "relationships": len(edges),
        "regions": len(regions),
        "related_entities": sum(node["related"] for node in kept),
        "related_relationships": sum(edge["related"] for edge in edges),
        "cited_entities": sum(node["cited"] for node in kept),
        "cited_relationships": sum(edge["cited"] for edge in edges),
        "cited_reports": sum(region["data"]["cited"] for region in regions),
    }
    legend = [{"label": value, "color": type_colors[value]} for value in type_order[: len(TYPE_COLORS)]]
    message = ""
    if stale:
        message = (f"這筆查詢紀錄早於目前的圖譜（之後重新建過圖）：{stale} 個實體對不到目前的索引，"
                   "圖中的類型、社群與出處可能不正確。重新提問即可得到正確的圖。")
    return {
        "mode": "entity", "method": method, "elements": elements, "stats": stats,
        "truncated": truncated, "legend": legend, "message": message, "stale": stale,
    }


def _regions(
    report_records: list[dict[str, Any]],
    cited: dict[str, set[str]],
    dataframes: Mapping[str, Any],
    kept: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Context reports as regions; each kept entity goes into the deepest region that lists it."""
    if not report_records:
        return []
    report_ids = {str(item["id"]) for item in report_records}
    community_rows = _rows_by(dataframes.get("communities"), "community", report_ids)
    regions: dict[str, dict[str, Any]] = {}
    colors = _palette(sorted(report_ids, key=lambda value: int(value) if value.isdigit() else 0), REGION_COLORS)
    for record in report_records:
        community = str(record["id"])
        row = community_rows.get(community, {})
        regions[community] = {
            "level": int(_number(row.get("level"), 0)),
            "parent": str(row.get("parent")) if row.get("parent") is not None else "",
            "members": set(_id_list(row.get("entity_ids"))),
            "data": {
                "id": f"c{community}",
                "kind": "region",
                "label": str(record.get("title") or row.get("title") or f"Community {community}"),
                "community": community,
                "level": int(_number(row.get("level"), 0)),
                "rank": _number(record.get("rank"), 0.0),
                "summary": _clip(record.get("content") or record.get("summary"), SUMMARY_LIMIT),
                "cited": community in cited["reports"],
                "color": colors.get(community, REGION_COLORS[0]),
            },
        }
    for node in kept:
        owners = [key for key, region in regions.items() if node["uuid"] and node["uuid"] in region["members"]]
        if owners:
            owner = max(owners, key=lambda key: regions[key]["level"])
            node["region"] = f"c{owner}"
            node.setdefault("communities", owners)
    for community, region in regions.items():
        if region["parent"] in regions and region["parent"] != community:
            region["data"]["parent"] = f"c{region['parent']}"
    used = {node.get("region") for node in kept}
    for region in regions.values():
        region["data"]["member_count"] = sum(node.get("region") == region["data"]["id"] for node in kept)
        classes = ["region", "cited" if region["data"]["cited"] else "uncited"]
        if region["data"]["id"] not in used:
            classes.append("empty")
        region["classes"] = " ".join(classes)
    return sorted(regions.values(), key=lambda region: region["level"])


MEMBERS_PER_REPORT = 6
STAGE_LABELS = {"primer": "起手", "follow_up": "子查詢", "both": "起手＋子查詢"}


def _community_graph(
    method: str,
    report_records: list[dict[str, Any]],
    cited: dict[str, set[str]],
    cited_units: set[str],
    dataframes: Mapping[str, Any],
    with_members: bool,
    expand_rest: bool = False,
    unit_labels: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Reports as regions nested by the community hierarchy (Global, DRIFT).

    A report is related to the answer when the answer cites it, or when its community holds an
    entity extracted from a cited passage (Global answers are rewritten onto source passages, F-70).
    ``with_members`` (Global) puts the main members of each related report inside its region: the
    model read about them in the report text, not as entity records. ``expand_rest`` also prepares the
    members of the unrelated reports, marked ``collapsed`` so the page keeps them folded until clicked.
    """
    ordered = sorted(
        report_records,
        key=lambda item: (str(item["id"]) in cited["reports"], _number(item.get("rank"), 0.0)),
        reverse=True,
    )
    kept = ordered[:MAX_REPORTS]
    truncated = len(ordered) - len(kept)
    ids = {str(item["id"]) for item in kept}
    rows = _rows_by(dataframes.get("communities"), "community", ids)
    report_rows = _rows_by(dataframes.get("community_reports"), "community", ids)
    passage_uuids = _passage_entity_uuids(cited_units, dataframes)
    touched = {community for _, community, _ in _memberships(dataframes, passage_uuids)}
    top_level: dict[str, str] = {}
    for community in ids:
        current, guard = community, 0
        while str(rows.get(current, {}).get("parent", "-1")) in ids and guard < 10:
            current, guard = str(rows[current]["parent"]), guard + 1
        top_level[community] = current
    colors = _palette(sorted(set(top_level.values()), key=lambda value: int(value) if value.isdigit() else 0),
                      REGION_COLORS)
    ranks = {str(item["id"]): _number(item.get("rank", report_rows.get(str(item["id"]), {}).get("rank")), 0.0)
             for item in kept}
    max_rank = max(ranks.values(), default=1.0) or 1.0
    elements: list[dict[str, Any]] = []
    for item in kept:
        community = str(item["id"])
        row = rows.get(community, {})
        report_row = report_rows.get(community, {})
        rank = ranks[community]
        data = {
            "id": f"c{community}",
            "kind": "report",
            "label": str(item.get("title") or report_row.get("title") or row.get("title") or f"Community {community}"),
            "community": community,
            "level": int(_number(row.get("level"), 0)),
            "rank": rank,
            "size": round(64 + 56 * rank / max_rank, 1),
            "summary": _clip(item.get("content") or item.get("summary") or report_row.get("summary"), SUMMARY_LIMIT),
            "cited": community in cited["reports"],
            "related": community in cited["reports"] or community in touched,
            "color": colors.get(top_level[community], REGION_COLORS[0]),
            "member_count": int(_number(row.get("size"), 0)),
        }
        if item.get("stage"):
            data["stage"] = STAGE_LABELS.get(str(item["stage"]), str(item["stage"]))
        parent = str(row.get("parent", "-1"))
        if parent in ids and parent != community:
            data["parent"] = f"c{parent}"
        classes = ["report", "cited" if data["cited"] else "uncited", "related" if data["related"] else "unrelated"]
        if item.get("stage") == "primer":
            classes.append("primer")
        elements.append({"data": data, "classes": " ".join(classes)})

    member_elements, legend = (
        _report_members(elements, rows, passage_uuids, dataframes, expand_rest, unit_labels or {}) if with_members else ([], [])
    )
    elements += member_elements
    folded = {element["data"]["id"] for element in elements if element["data"].get("collapsed")}
    parents = {element["data"].get("parent") for element in elements if element["data"]["id"] not in folded}
    for element in elements:
        if element["data"]["id"] in parents:
            element["classes"] += " region"
    reports_only = [item for item in elements if item["data"]["kind"] == "report"]
    stats = {
        "reports": len(kept),
        "cited_reports": sum(item["data"]["cited"] for item in reports_only),
        "related_reports": sum(item["data"]["related"] for item in reports_only),
        "entities": sum(item["data"]["kind"] == "entity" and not item["data"].get("collapsed") for item in elements),
        "relationships": sum(
            item["data"]["kind"] == "relationship" and not item["data"].get("collapsed") for item in elements),
        "folded_entities": sum(item["data"]["kind"] == "entity" and bool(item["data"].get("collapsed")) for item in elements),
    }
    return {
        "mode": "community", "method": method, "elements": elements, "stats": stats,
        "truncated": truncated, "legend": legend, "message": "",
    }


def _report_members(
    report_elements: list[dict[str, Any]],
    community_rows: dict[str, dict[str, Any]],
    passage_uuids: set[str],
    dataframes: Mapping[str, Any],
    expand_rest: bool = False,
    unit_labels: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Main members of each related report, each entity placed once in the deepest such report.

    With ``expand_rest`` the unrelated reports get members too (after the related ones, so the
    entity cap cuts them first); those are marked ``collapsed`` for the page to fold.
    """
    focus = sorted(
        (element["data"] for element in report_elements if element["data"]["related"]),
        key=lambda data: data["level"], reverse=True,
    )
    if expand_rest:
        focus += sorted(
            (element["data"] for element in report_elements if not element["data"]["related"]),
            key=lambda data: (data["level"], data["rank"]), reverse=True,
        )
    related_regions = {element["data"]["id"] for element in report_elements if element["data"]["related"]}
    wanted: set[str] = set()
    for data in focus:
        wanted.update(_id_list(community_rows.get(data["community"], {}).get("entity_ids")))
    entity_rows = _rows_by(dataframes.get("entities"), "id", wanted)
    placed: dict[str, str] = {}
    for data in focus:
        members = [
            uuid for uuid in _id_list(community_rows.get(data["community"], {}).get("entity_ids"))
            if uuid in entity_rows and uuid not in placed
        ]
        members.sort(key=lambda uuid: (uuid in passage_uuids, _number(entity_rows[uuid].get("degree"), 0)),
                      reverse=True)
        for uuid in members[:MEMBERS_PER_REPORT]:
            if len(placed) >= MAX_ENTITIES:
                break
            placed[uuid] = data["id"]
    if not placed:
        return [], []
    chosen = [entity_rows[uuid] for uuid in placed]
    type_order = sorted({str(row.get("type") or "未知類型") for row in chosen},
                        key=lambda value: (-sum(str(r.get("type") or "未知類型") == value for r in chosen), value))
    type_colors = _palette(type_order[: len(TYPE_COLORS)], TYPE_COLORS)
    max_degree = max((_number(row.get("degree"), 0) for row in chosen), default=1) or 1
    elements: list[dict[str, Any]] = []
    title_to_id: dict[str, str] = {}
    for uuid, region in placed.items():
        row = entity_rows[uuid]
        node_id = f"e{row.get('human_readable_id')}"
        title_to_id[str(row.get("title"))] = node_id
        related = uuid in passage_uuids
        kind_type = str(row.get("type") or "未知類型")
        folded = region not in related_regions
        pages = [(unit_labels or {})[unit] for unit in _id_list(row.get("text_unit_ids")) if unit in (unit_labels or {})]
        elements.append({
            "data": {
                "id": node_id, "kind": "entity", "label": str(row.get("title") or ""), "type": kind_type,
                "description": _clip(row.get("description"), DESCRIPTION_LIMIT),
                "degree": int(_number(row.get("degree"), 0)),
                "size": round(16 + 34 * (_number(row.get("degree"), 0) / max_degree) ** 0.5, 1),
                "color": type_colors.get(kind_type, OTHER_TYPE_COLOR),
                "related": related, "cited": False, "in_context": False, "indirect": True,
                "hrid": str(row.get("human_readable_id")), "pages": pages[:12], "page_count": len(pages), "parent": region,
                **({"collapsed": True} if folded else {}),
            },
            "classes": "entity indirect " + ("related" if related else "unrelated"),
        })
    relationships = dataframes.get("relationships")
    if relationships is not None and {"source", "target"}.issubset(relationships.columns):
        titles = set(title_to_id)
        subset = relationships[relationships["source"].astype(str).isin(titles)
                               & relationships["target"].astype(str).isin(titles)]
        max_weight = max((_number(value, 1.0) for value in subset.get("weight", [])), default=1.0) or 1.0
        folded_titles = {
            title for title, node_id in title_to_id.items()
            if any(e["data"]["id"] == node_id and e["data"].get("collapsed") for e in elements)
        }
        for row in subset.to_dict("records"):
            description = _clip(row.get("description"), DESCRIPTION_LIMIT)
            hidden = str(row["source"]) in folded_titles or str(row["target"]) in folded_titles
            elements.append({
                "data": {
                    "id": f"r{row.get('human_readable_id')}", "kind": "relationship",
                    "source": title_to_id[str(row["source"])], "target": title_to_id[str(row["target"])],
                    "label": _clip(description, EDGE_LABEL_LIMIT), "description": description,
                    "weight": _number(row.get("weight"), 1.0),
                    "width": round(1 + 3 * _number(row.get("weight"), 1.0) / max_weight, 2),
                    "related": False, "cited": False, "indirect": True,
                    "hrid": str(row.get("human_readable_id")),
                    "source_label": str(row["source"]), "target_label": str(row["target"]),
                    **({"collapsed": True} if hidden else {}),
                },
                "classes": "relationship indirect unrelated",
            })
    legend = [{"label": value, "color": type_colors[value]} for value in type_order[: len(TYPE_COLORS)]]
    return elements, legend


def graph_section_visible(graph_source: Mapping[str, Any] | None) -> bool:
    """The graph section is shown for every answer except Basic ones, which use no graph data."""
    return bool(graph_source) and str(graph_source.get("method") or "").lower() != "basic"


def _script_url(name: str) -> str:
    # Relative to the page: an iframe srcdoc resolves URLs against its parent, so this also
    # works when the app is served under a root path.
    return "gradio_api/file=" + quote(str(STATIC_DIR / name))


def render_query_graph_page(graph: Mapping[str, Any]) -> str:
    payload = json.dumps(graph, ensure_ascii=False).replace("</", "<\\/")
    scripts = "\n".join(f'<script src="{html.escape(_script_url(name))}"></script>' for name in SCRIPT_FILES)
    return PAGE_TEMPLATE.replace("__SCRIPTS__", scripts).replace("__DATA__", payload)


def query_graph_iframe(graph: Mapping[str, Any] | None) -> str:
    """HTML for a ``gr.HTML``: an iframe, because Gradio does not run scripts inside gr.HTML."""
    if not graph:
        return _placeholder("沒有可畫的查詢結果。")
    if graph.get("mode") == "empty":
        return _placeholder(str(graph.get("message") or "沒有可畫的圖譜資料。"))
    page = html.escape(render_query_graph_page(graph), quote=True)
    return (
        f'<iframe title="知識圖譜脈絡" srcdoc="{page}" allowfullscreen '
        f'style="width:100%;height:clamp(440px,130vw,min({GRAPH_HEIGHT_PX}px,calc(100vh - 140px)));border:1px solid #d8dee8;border-radius:12px;background:#ffffff">'
        "</iframe>"
    )


def _placeholder(message: str) -> str:
    return (
        '<div style="padding:24px;border:1px dashed #cbd5e1;border-radius:12px;color:#475569;'
        f'background:#f8fafc">{html.escape(message)}</div>'
    )


PAGE_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<style>
:root{--bg:#f4f6fa;--surface:#ffffff;--surface2:#f7f9fc;--panel:#ffffff;--field:#eef2f7;--line:rgba(15,23,42,.12);--text:#1b2433;--strong:#0f172a;--muted:#5d6b82;--t1:#334155;--t2:#273244;--accent:#2f6fe4;--accenttext:#2f6fe4;--gold:#e8a600;--goldtext:#8a5a00;--coral:#e5484d;--coraltext:#b4232a;--hover:rgba(15,23,42,.06);--soft:rgba(15,23,42,.04);--card:#f3f6fb;--track:#c5cedd;--overlay:rgba(255,255,255,.92);--wrapbg:radial-gradient(ellipse at 50% 42%,#ffffff 0%,#f6f8fc 65%,#eef2f8 100%)}
body.dark{--bg:#0f1623;--surface:#0b111b;--surface2:#0d1421;--panel:#121a29;--field:var(--field);--line:var(--hover);--text:#e6ebf5;--strong:#fff;--muted:#9aa7bd;--t1:var(--t1);--t2:var(--t2);--accent:#4c8dff;--accenttext:var(--accenttext);--gold:#f5c451;--goldtext:var(--goldtext);--coral:#ff6b6b;--coraltext:var(--coraltext);--hover:var(--hover);--soft:var(--soft);--card:var(--card);--track:var(--track);--overlay:var(--overlay);--wrapbg:radial-gradient(ellipse at 50% 42%,#172238 0%,#0f1623 62%,#0b111b 100%)}
*{box-sizing:border-box}
html,body{margin:0;height:100%;overflow:hidden;font-family:system-ui,-apple-system,"Segoe UI","Noto Sans TC","PingFang TC","Microsoft JhengHei",sans-serif;color:var(--text);background:var(--bg)}
body{display:flex;flex-direction:column}
button{font-family:inherit}
#bar{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:center;padding:8px 14px;border-bottom:1px solid var(--line);background:var(--surface);font-size:13px}
#bar input[type=search]{width:230px;padding:6px 10px;border:1px solid var(--line);border-radius:8px;background:var(--field);color:var(--text);font-size:13px}
#bar input[type=search]::placeholder{color:var(--muted)}
#bar input[type=search]:focus{outline:none;border-color:var(--accent)}
#bar button,#bar select{padding:5px 11px;border:1px solid var(--line);border-radius:8px;background:transparent;color:var(--text);cursor:pointer;font-size:13px}
#bar select{background:var(--field)}
#bar button:hover{background:var(--hover)}
#bar button:disabled{opacity:.4;cursor:default}
#bar .spacer{flex:1}
#bar label.sw{display:inline-flex;align-items:center;gap:7px;color:var(--t1);cursor:pointer;user-select:none}
#bar label.sw input{appearance:none;width:30px;height:17px;border-radius:999px;background:var(--track);position:relative;cursor:pointer;transition:background .2s;margin:0}
#bar label.sw input::after{content:"";position:absolute;top:2px;left:2px;width:13px;height:13px;border-radius:50%;background:var(--t1);transition:transform .2s}
#bar label.sw input:checked{background:var(--accent)}
#bar label.sw input:checked::after{transform:translateX(13px);background:#fff}
#bar label.sw input:disabled{opacity:.4;cursor:default}
#unfocus{border-color:rgba(76,141,255,.6)!important;color:var(--accenttext)!important}
#stats{color:var(--muted);font-size:12px}
#hint{display:flex;flex-wrap:wrap;gap:4px 16px;padding:6px 14px;border-bottom:1px solid var(--line);background:var(--surface2);color:var(--muted);font-size:12px}
#hint b{color:var(--t1);font-weight:600}
#wrap{position:relative;flex:1 1 auto;min-height:0;background:var(--wrapbg)}
#cy{position:absolute;inset:0 320px 0 0;z-index:1}
#panel{z-index:5;position:absolute;top:0;right:0;bottom:0;width:320px;overflow:auto;padding:16px 18px 24px;border-left:1px solid var(--line);background:var(--panel);color:var(--t1);font-size:13px;line-height:1.65}
#panel h3{margin:2px 0 8px;font-size:17px;line-height:1.35;font-weight:600;color:var(--strong);word-break:break-word}
#panel .eyebrow{font-size:11px;letter-spacing:.08em;color:var(--muted);font-weight:600}
#panel .sect{margin:18px 0 6px;font-size:11px;letter-spacing:.08em;font-weight:600;color:var(--muted);text-transform:uppercase}
#panel .chips{display:flex;flex-wrap:wrap;gap:6px;margin:6px 0 10px}
#panel .tag{display:inline-flex;align-items:center;gap:6px;padding:2px 9px;border-radius:999px;border:1px solid var(--line);background:var(--soft);color:var(--t1);font-size:12px}
#panel .step{display:flex;gap:8px;align-items:baseline;padding:2px 0}
#panel .step b{flex:none;width:20px;height:20px;border-radius:50%;background:var(--accent);color:#fff;font-size:11px;text-align:center;line-height:20px}
#panel .sent{display:block;width:100%;margin:0 0 6px;padding:7px 10px;border:1px solid var(--line);border-radius:8px;background:transparent;color:var(--t2);text-align:left;cursor:pointer;font-size:12.5px;line-height:1.55}
#panel .sent:hover{border-color:var(--accent);background:rgba(76,141,255,.08)}
#panel .sent small{display:block;margin-top:3px;color:var(--accent)}
#modebar{position:absolute;z-index:12;left:50%;top:12px;transform:translateX(-50%);padding:6px 14px;border-radius:999px;background:var(--accent);color:#fff;font-size:12.5px;box-shadow:0 4px 14px rgba(0,0,0,.4);display:none}
#panel .tag.link{cursor:pointer;border-color:var(--accent);color:var(--accenttext)}
#panel .tag.link:hover{background:rgba(76,141,255,.2)}
#panel .tag.hot{border-color:rgba(255,107,107,.55);color:var(--coraltext)}
#panel .tag.warm{border-color:rgba(245,196,81,.55);color:var(--goldtext)}
#panel .tag i{width:8px;height:8px;border-radius:50%;display:inline-block}
#panel .muted{color:var(--muted)}
#panel p{margin:6px 0}
#panel ul{margin:4px 0;padding-left:0;list-style:none}
#panel .desc{white-space:pre-wrap;color:var(--t2)}
#panel .note{margin:0 0 12px;padding:8px 10px;background:rgba(245,196,81,.08);border:1px solid rgba(245,196,81,.35);border-radius:8px;color:var(--goldtext)}
#panel .tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:12px 0 4px}
#panel .tile{padding:9px 10px;border:1px solid var(--line);border-radius:10px;background:var(--card)}
#panel .tile b{display:block;font-size:22px;line-height:1.1;font-weight:600;color:var(--strong)}
#panel .tile span{font-size:11px;color:var(--muted)}
#panel .howto{margin:6px 0;padding:0}
#panel .howto li{position:relative;padding:3px 0 3px 16px;color:var(--t1)}
#panel .howto li::before{content:"";position:absolute;left:2px;top:.85em;width:6px;height:6px;border-radius:50%;background:var(--accent)}
#panel .rel{display:flex;flex-direction:column;align-items:stretch;gap:2px;width:100%;margin:0;padding:6px 9px;border:0;border-radius:8px;background:transparent;color:inherit;text-align:left;cursor:pointer;font-size:13px}
#panel .rel:hover{background:var(--hover)}
#panel .rel{flex-direction:row;align-items:center;justify-content:space-between;border:1px solid var(--line);margin-bottom:4px}
#panel .rel .go{color:var(--accent);font-size:12px;opacity:.7}
#panel .rel:hover{border-color:var(--accent)}
#panel .rel:hover .go{opacity:1}
#panel .rel small{color:var(--muted);font-size:12px}
#panel .src{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:6px 0;border-bottom:1px solid var(--line)}
#panel button.act{display:inline-block;margin:6px 8px 6px 0;padding:5px 12px;border:1px solid var(--line);border-radius:8px;background:transparent;color:var(--text);cursor:pointer;font-size:12.5px}
#panel button.act:hover{background:var(--hover)}
#panel button.act.primary{background:var(--accent);border-color:var(--accent);color:#fff}
#panel button.act.primary:hover{background:#6aa0ff}
#panel button.act.evidence{background:var(--coral);border-color:var(--coral);color:#fff;font-weight:600;box-shadow:0 0 0 3px rgba(255,107,107,.18)}
#panel button.act.evidence:hover{background:#ff8585}
#panel button.act.small{margin:0;padding:2px 9px;font-size:12px;white-space:nowrap}
#minimap{z-index:10;position:absolute;left:14px;top:14px;width:168px;height:112px;background:var(--overlay);border:1px solid var(--line);border-radius:10px;cursor:crosshair;opacity:0;pointer-events:none;transition:opacity .25s}
#minimap.show{opacity:1;pointer-events:auto}
#legend{display:flex;flex-wrap:wrap;gap:6px 22px;align-items:center;padding:8px 14px;border-top:1px solid var(--line);background:var(--surface);font-size:12px}
#legend .grp{display:flex;flex-wrap:wrap;align-items:center;gap:5px}
#legend .ttl{margin:0 6px 0 0;font-size:11px;letter-spacing:.06em;color:var(--muted)}
.chip{display:inline-flex;align-items:center;gap:6px;padding:3px 10px;border-radius:999px;border:1px solid var(--line);background:var(--soft);color:var(--t1);font-size:12px;cursor:pointer}
.chip:hover{background:var(--hover)}
.chip.active{border-color:var(--accent);color:var(--strong)}
.chip.off{opacity:.4;text-decoration:line-through}
.chip i{display:inline-block;width:10px;height:10px;border-radius:50%;flex:none}
#zoomhud{z-index:10;position:absolute;right:334px;bottom:14px;display:flex;align-items:center;gap:2px;padding:3px;background:var(--overlay);border:1px solid var(--line);border-radius:12px}
#zoomhud button{height:30px;min-width:30px;padding:0 9px;border:0;border-radius:9px;background:transparent;color:var(--text);cursor:pointer;font-size:15px}
#zoomhud button:hover{background:var(--hover)}
#zoomhud #fit,#zoomhud #box-zoom{font-size:12.5px}
#zoomhud #box-zoom.on{background:var(--accent);color:#fff}
#zoom-pct{min-width:54px;text-align:center;font-size:12.5px;font-variant-numeric:tabular-nums;color:var(--t1)}
@keyframes pulse{0%{transform:scale(1);color:var(--strong)}40%{transform:scale(1.18);color:var(--accent)}100%{transform:scale(1)}}
#zoom-pct.pulse{animation:pulse .35s ease-out}
#tip{position:absolute;z-index:20;display:none;max-width:320px;padding:5px 9px;border-radius:8px;background:#05080f;border:1px solid var(--line);color:#fff;font-size:12px;line-height:1.45;pointer-events:none}
#error{display:none;padding:24px;color:#fda4af}
@keyframes ripple{from{transform:translate(-50%,-50%) scale(.2);opacity:.6}to{transform:translate(-50%,-50%) scale(1);opacity:0}}
.ripple{position:absolute;z-index:15;width:84px;height:84px;border-radius:50%;border:2px solid var(--accent);background:rgba(76,141,255,.12);pointer-events:none;animation:ripple .55s ease-out forwards}
.selbox{position:absolute;z-index:16;border:1.5px solid var(--accent);background:rgba(76,141,255,.13);border-radius:3px;pointer-events:none}
#theme{min-width:64px}
#panel .rel .nm{display:flex;align-items:center;gap:8px;min-width:0}
#panel .rel .nm i{width:10px;height:10px;border-radius:50%;flex:none;border:1px solid rgba(0,0,0,.15)}

#sheetbtn,#fsexit{display:none}
@media (max-width:760px){
  #bar{flex-wrap:nowrap;overflow-x:auto;gap:8px;padding:7px 10px;-webkit-overflow-scrolling:touch}
  #bar>*{flex:none}
  #search{order:-2}
  #fullscreen{order:-1}
  #bar,#legend{scrollbar-width:none}
  #bar::-webkit-scrollbar,#legend::-webkit-scrollbar{display:none}
  #bar .spacer,#hint,#stats,#export-svg,#export-png,#bar label[title^="聚焦"]{display:none}
  #bar input[type=search]{width:150px;font-size:16px}
  #bar button,#bar select{padding:7px 12px;font-size:13px}
  #cy{inset:0}
  body.sheet-open #cy{bottom:46%}
  #panel{top:auto;left:0;right:0;bottom:0;width:auto;height:46%;display:none;border-left:0;border-top:1px solid var(--line);border-radius:14px 14px 0 0;box-shadow:0 -8px 24px rgba(0,0,0,.18);padding:14px 16px 28px;-webkit-overflow-scrolling:touch}
  body.sheet-open #panel{display:block}
  #sheetbtn{display:block;position:absolute;z-index:11;left:10px;bottom:10px;height:36px;padding:0 14px;border:1px solid var(--line);border-radius:999px;background:var(--accent);color:#fff;font-size:13px;font-weight:600;cursor:pointer;box-shadow:0 3px 10px rgba(0,0,0,.25)}
  body.sheet-open #sheetbtn{bottom:calc(46% + 10px)}
  #zoomhud{right:10px;bottom:10px}
  body.pinned #fsexit{display:block;position:absolute;z-index:30;top:10px;right:10px;height:36px;padding:0 14px;border:1px solid var(--line);border-radius:999px;background:var(--strong);color:var(--surface);font-size:13px;font-weight:600;cursor:pointer;box-shadow:0 3px 10px rgba(0,0,0,.3)}
  body.sheet-open #zoomhud{bottom:calc(46% + 10px)}
  #zoomhud button{height:36px;min-width:36px}
  #zoom-pct,#box-zoom,#minimap,#tip{display:none!important}
  #modebar{max-width:92%;white-space:normal;text-align:center;border-radius:14px}
  #legend{flex-wrap:nowrap;overflow-x:auto;gap:6px 14px;padding:7px 10px;-webkit-overflow-scrolling:touch}
  #legend .grp{flex-wrap:nowrap;flex:none}
  #legend .ttl{white-space:nowrap}
  .chip{white-space:nowrap;padding:5px 11px}
}
@media (pointer:coarse){ #box-zoom{display:none!important} #panel button.act{padding:8px 14px} }
</style>
__SCRIPTS__
</head><body>
<div id="bar">
  <input type="search" id="search" list="labels" placeholder="搜尋項目或群組，按 Enter 定位">
  <datalist id="labels"></datalist>
  <label class="sw" title="只留下和答案有關的項目"><input type="checkbox" id="only-related"><span>只看答案相關</span></label>
  <span class="spacer"></span>
  <span id="stats"></span>
  <label title="聚焦時，除了選到的項目，還顯示幾層鄰居">聚焦範圍
    <select id="depth"><option value="1">1 層鄰居</option><option value="2">2 層鄰居</option><option value="3">3 層鄰居</option></select>
  </label>
  <button id="theme" type="button" title="切換淺色／深色">深色</button>
  <button id="by-type" type="button" title="把項目依類型排成一欄一欄，方便比較" hidden>依類型排列</button>
  <button id="unfocus" type="button" hidden>清除聚焦</button>
  <button id="fullscreen" type="button" title="放大到整個畫面（Esc 離開）">全螢幕</button>
  <button id="export-svg" type="button" title="匯出目前顯示的圖（受「只看答案相關」影響）">SVG</button>
  <button id="export-png" type="button" title="匯出目前顯示的圖（受「只看答案相關」影響）">PNG</button>
</div>
<div id="hint">
  <span><b>拖曳空白處</b> 平移</span>
  <span><b>框選放大</b> 按鈕後拖出方框</span>
  <span><b>滾輪</b> 縮放</span>
  <span><b>點項目</b> 看詳情；聚焦後再點別的項目就會加進來</span>
  <span><b>Esc</b> 清除聚焦</span>
</div>
<div id="wrap">
  <div id="cy"></div>
  <div id="tip"></div>
  <div id="modebar"></div>
  <aside id="panel"></aside>
  <button id="sheetbtn" type="button">看說明 ▴</button>
  <button id="fsexit" type="button">✕ 退出全螢幕</button>
  <canvas id="minimap" width="336" height="224"></canvas>
  <div id="zoomhud">
    <button id="zoom-out" type="button" title="縮小">－</button>
    <span id="zoom-pct">100%</span>
    <button id="zoom-in" type="button" title="放大">＋</button>
    <button id="box-zoom" type="button" title="按一下後，在圖上拖出方框放大那一塊">框選放大</button>
    <button id="fit" type="button" title="回到全圖">全圖</button>
  </div>
</div>
<div id="legend"></div>
<div id="error">無法載入圖譜套件（static/graph）。請確認管理後台已用新程式重新啟動。</div>
<script type="application/json" id="graph-data">__DATA__</script>
<script>
(function () {
  "use strict";
  var graph = JSON.parse(document.getElementById("graph-data").textContent);
  if (typeof cytoscape === "undefined" || typeof cytoscapeFcose === "undefined") {
    document.getElementById("wrap").style.display = "none";
    document.getElementById("bar").style.display = "none";
    document.getElementById("error").style.display = "block";
    return;
  }
  cytoscape.use(cytoscapeFcose);
  var isEntity = graph.mode === "entity";
  var stats = graph.stats || {};

  var THEMES = {
    light: {bg: "#ffffff", label: "#1f2937", muted: "#64748b", gold: "#e8a600", goldText: "#8a5a00", coral: "#e5484d", coralText: "#b4232a",
      reportBg: "#eef2f9", reportText: "#1f2937", reportBorder: "#8493ab", relBg: "#fff6dc", citedBg: "#ffe9ea", primer: "#2f6fe4", accent: "#2f6fe4",
      regionBg: "#64748b", regionBgOp: 0.07, regionBorderOp: 0.4, regionText: "#334155", edge: "#94a3b8", edgeText: "#64748b"},
    dark: {bg: "#0f1623", label: "#dbe4f3", muted: "#8a97ab", gold: "#f5c451", goldText: "#f3d98c", coral: "#ff6b6b", coralText: "#ffb4b4",
      reportBg: "#18233a", reportText: "#c7d1e3", reportBorder: "#4a5a78", relBg: "#2a2512", citedBg: "#35181c", primer: "#8fb0ff", accent: "#4c8dff",
      regionBg: "#ffffff", regionBgOp: 0.035, regionBorderOp: 0.16, regionText: "#aebbd2", edge: "#5b6b86", edgeText: "#9aa7bd"}
  };
  var themeName = "light", T = THEMES.light;
  function makeStyle() {
  return [
    {selector: "node", style: {"label": function (n) {
        var c = n.data("foldedCount");
        return n.data("label") + (c ? "\n＋" + c + " 個成員" : "");
      }, "font-size": function (n) { return entityFont(); }, "min-zoomed-font-size": 6,
      "color": T.label, "text-outline-color": T.bg, "text-outline-width": 2.5, "text-wrap": "ellipsis", "text-max-width": 140}},
    {selector: "node.entity", style: {"width": "data(size)", "height": "data(size)", "background-color": "data(color)",
      "text-valign": "bottom", "text-margin-y": 4, "border-width": 0, "text-max-width": 150,
      "underlay-color": "data(color)", "underlay-opacity": 0.2, "underlay-padding": 6, "underlay-shape": "ellipse"}},
    {selector: "node.entity.unrelated", style: {"opacity": 0.55, "underlay-opacity": 0.08}},
    {selector: "node.entity.outside", style: {"background-opacity": 0.4, "border-width": 1, "border-style": "dashed", "border-color": T.muted}},
    {selector: "node.entity.related", style: {"border-width": 2.5, "border-color": T.gold, "underlay-opacity": 0.3}},
    {selector: "node.entity.cited", style: {"border-width": 3.5, "border-color": T.coral, "underlay-color": T.coral, "underlay-opacity": 0.4, "underlay-padding": 8}},
    {selector: "node.report", style: {"shape": "ellipse", "width": "data(size)", "height": "data(size)",
      "background-color": T.reportBg, "background-opacity": 0.95, "text-valign": "center", "text-wrap": "wrap",
      "text-max-width": function (n) { return Math.round(n.data("size") * 0.72); }, "font-size": function (n) { return reportFont(); },
      "color": T.reportText, "min-zoomed-font-size": 5, "border-width": 1.5, "border-color": T.reportBorder,
      "underlay-color": T.reportBorder, "underlay-opacity": 0.14, "underlay-padding": 5, "underlay-shape": "ellipse"}},
    {selector: "node.report.related", style: {"background-color": T.relBg, "border-width": 3, "border-color": T.gold,
      "underlay-color": T.gold, "underlay-opacity": 0.22}},
    {selector: "node.report.primer", style: {"border-width": 3, "border-style": "double", "border-color": T.primer}},
    {selector: "node.report.cited", style: {"background-color": T.citedBg, "border-width": 3.5, "border-color": T.coral,
      "underlay-color": T.coral, "underlay-opacity": 0.3}},
    {selector: "node.report.expandable", style: {"border-style": "dashed", "border-color": T.accent, "color": T.reportText,
      "underlay-color": T.accent, "underlay-opacity": 0.22}},
    {selector: "node.region, :parent", style: {"shape": "round-rectangle", "background-color": T.regionBg,
      "background-opacity": T.regionBgOp, "border-width": 1, "border-style": "solid", "border-color": T.regionBg, "border-opacity": T.regionBorderOp,
      "text-valign": "top", "text-halign": "center", "text-wrap": "wrap", "font-size": function (n) { return regionFont(); },
      "font-weight": 600, "min-zoomed-font-size": 5, "color": T.regionText, "padding": 20, "text-max-width": 360,
      "underlay-opacity": 0}},
    {selector: "node.region.related", style: {"border-width": 2, "border-color": T.gold, "border-opacity": 0.75,
      "background-color": T.gold, "background-opacity": 0.05, "color": T.goldText}},
    {selector: "node.region.cited", style: {"border-width": 2.5, "border-color": T.coral, "border-opacity": 0.9,
      "background-color": T.coral, "background-opacity": 0.06, "color": T.coralText}},
    {selector: "node.region.empty", style: {"width": 120, "height": 50, "text-valign": "center", "font-size": 12}},
    {selector: "edge", style: {"width": "data(width)", "line-color": T.edge, "curve-style": "bezier", "opacity": 0.6,
      "label": "data(label)", "font-size": 6, "min-zoomed-font-size": 8, "text-rotation": "autorotate",
      "color": T.edgeText, "text-background-color": T.bg, "text-background-opacity": 0.85, "text-background-padding": 1}},
    {selector: "edge.unrelated", style: {"opacity": 0.32}},
    {selector: "edge.related", style: {"line-color": T.gold, "opacity": 0.9}},
    {selector: "edge.cited", style: {"line-color": T.coral, "opacity": 1}},
    {selector: ".hidden", style: {"display": "none"}},
    {selector: ".flat", style: {"background-opacity": 0, "border-width": 0, "label": ""}},
    {selector: "edge.onpath", style: {"line-color": T.accent, "width": 5, "opacity": 1, "z-index": 9}},
    {selector: "node.onpath", style: {"overlay-color": T.accent, "overlay-opacity": 0.28, "overlay-padding": 7}},
    {selector: ".dim", style: {"opacity": 0.16}},
    {selector: ".faded", style: {"opacity": 0.14}},
    {selector: ":selected", style: {"overlay-color": T.accent, "overlay-opacity": 0.22, "overlay-padding": 8}},
    {selector: ".focus", style: {"overlay-color": T.accent, "overlay-opacity": 0.15, "overlay-padding": 4}}
  ];
  }

  // Members of reports the answer did not use start folded: they are kept here until the report is clicked.
  var foldedNodes = {}, foldedEdges = [], initial = [];
  graph.elements.forEach(function (item) {
    var d = item.data;
    if (!d.collapsed) { initial.push(item); return; }
    if (d.kind === "relationship") { foldedEdges.push(item); return; }
    (foldedNodes[d.parent] = foldedNodes[d.parent] || []).push(item);
  });
  initial.forEach(function (item) {
    var count = (foldedNodes[item.data.id] || []).length;
    if (count) { item.data.foldedCount = count; item.classes = (item.classes || "") + " expandable"; }
  });

  // Label sizes follow the zoom so names stay readable when the whole map is in view.
  var zoomNow = 1;
  function entityFont() { return Math.min(16, Math.max(11, 8 / zoomNow)); }
  function reportFont() { return Math.min(16, Math.max(11, 6.5 / zoomNow)); }
  function regionFont() { return Math.min(44, Math.max(16, 11 / zoomNow)); }
  var cy = cytoscape({container: document.getElementById("cy"), elements: initial, style: makeStyle(), pixelRatio: Math.max(2, window.devicePixelRatio || 1),
    minZoom: 0.05, maxZoom: 4, boxSelectionEnabled: false});
  var lastBucket = 0;
  cy.on("zoom", function () {
    zoomNow = cy.zoom();
    var bucket = Math.round(Math.log(zoomNow) / Math.log(1.25));
    if (bucket !== lastBucket) { lastBucket = bucket; cy.style().update(); }
  });

  var themeBtn = document.getElementById("theme");
  themeBtn.addEventListener("click", function () {
    themeName = themeName === "light" ? "dark" : "light"; T = THEMES[themeName];
    document.body.classList.toggle("dark", themeName === "dark");
    themeBtn.textContent = themeName === "light" ? "深色" : "淺色";
    cy.style(makeStyle()); cy.style().update(); drawMinimap();
  });

  function layout(eles, done, keep) {
    var run = eles.layout({name: "fcose", quality: "default", animate: false, randomize: !keep,
      nodeRepulsion: isEntity ? 7000 : 4500, idealEdgeLength: 80, nestingFactor: 0.12, gravity: 0.3,
      packComponents: true, nodeDimensionsIncludeLabels: true, numIter: 2500, tile: true});
    run.one("layoutstop", function () { lockParents(); updateBounds(); if (done) done(); });
    run.run();
  }
  // Groups are not dragged around by hand: their members would leave the view with them.
  function lockParents() { cy.nodes().forEach(function (n) { n.grabbable(!n.isParent()); }); }

  // Keep the map near the middle of the frame: the view centre may not leave the graph's own box,
  // zooming out stops a little below "fit everything", and nodes cannot be dragged out of that box.
  var worldBox = null, clamping = false;
  function updateBounds() {
    var bb = cy.elements().boundingBox({includeLabels: false});
    var padX = Math.max(80, bb.w * 0.08), padY = Math.max(80, bb.h * 0.08);
    worldBox = {x1: bb.x1 - padX, x2: bb.x2 + padX, y1: bb.y1 - padY, y2: bb.y2 + padY};
    var fitZoom = Math.min(cy.width() / Math.max(1, worldBox.x2 - worldBox.x1), cy.height() / Math.max(1, worldBox.y2 - worldBox.y1));
    cy.scratch("worldBox", worldBox);  // read by tests / debugging
    cy.minZoom(Math.max(0.02, fitZoom * 0.8));
    cy.maxZoom(3.5);
  }
  function clampView() {
    if (clamping || !worldBox) return;
    var z = cy.zoom(), p = cy.pan(), w = cy.width(), h = cy.height();
    var cx = (w / 2 - p.x) / z, cyy = (h / 2 - p.y) / z;
    var nx = Math.min(worldBox.x2, Math.max(worldBox.x1, cx)), ny = Math.min(worldBox.y2, Math.max(worldBox.y1, cyy));
    // The graph has empty gaps, so being inside its box is not enough: some item must stay on screen.
    // Pull the view back just far enough that the nearest item is within the frame (not at its very edge).
    var near = null, best = Infinity;
    cy.nodes().forEach(function (n) {
      if (n.isParent() || n.hasClass("hidden")) return;
      var q = n.position(), d = (q.x - nx) * (q.x - nx) + (q.y - ny) * (q.y - ny);
      if (d < best) { best = d; near = q; }
    });
    if (near) {
      var reach = Math.max(40, Math.min(w, h) / 2 - 70) / z, dist = Math.sqrt(best);
      if (dist > reach) { nx = near.x - (near.x - nx) / dist * reach; ny = near.y - (near.y - ny) / dist * reach; }
    }
    if (nx !== cx || ny !== cyy) {
      clamping = true;
      cy.pan({x: w / 2 - nx * z, y: h / 2 - ny * z});
      clamping = false;
    }
  }
  function keepIn(node) {
    if (!worldBox) return;
    var pos = node.position();
    var x = Math.min(worldBox.x2, Math.max(worldBox.x1, pos.x)), y = Math.min(worldBox.y2, Math.max(worldBox.y1, pos.y));
    if (x !== pos.x || y !== pos.y) node.position({x: x, y: y});
  }
  cy.on("pan zoom", clampView);
  lockParents();
  var MAX_FIT_ZOOM = 1.4, baseZoom = 1, zoomPct = null;
  var userMoved = false;
  function fit(eles) {
    eles = eles || cy.elements(":visible");
    userMoved = false;
    updateBounds();
    cy.fit(eles, window.innerWidth <= 760 ? 28 : 72);
    // A few nodes would otherwise fill the frame at maximum zoom.
    if (cy.zoom() > MAX_FIT_ZOOM) { cy.zoom(MAX_FIT_ZOOM); cy.center(eles); }
    clampView();
    baseZoom = cy.zoom();
    updateZoomText();
  }

  // The frame may be laid out after the graph is drawn (hidden section, fullscreen): refit until the person moves it.
  var cyBox = document.getElementById("cy");
  ["wheel", "mousedown", "touchstart"].forEach(function (name) {
    cyBox.addEventListener(name, function () { userMoved = true; }, {passive: true});
  });
  if (typeof ResizeObserver !== "undefined") {
    var resizeTimer = null;
    new ResizeObserver(function () {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(function () {
        cy.resize();
        if (!userMoved && !focusRoot) fit();
        drawMinimap();
      }, 120);
    }).observe(cyBox);
  }

  // ---------- 只看與回答相關 ----------
  var relatedCount = cy.elements(".related").length;
  var onlyBox = document.getElementById("only-related");
  // Filtered-out elements are taken out of the graph rather than hidden: fcose fails on a
  // compound node laid out without some of its children.
  var removed = cy.collection();
  function applyFilter() {
    if (removed.length) { removed.restore(); removed = cy.collection(); }
    if (onlyBox.checked) {
      var drop = cy.nodes(".entity.unrelated, .report.unrelated");
      // Deepest first: a region with no member left and no citation of its own goes too.
      cy.nodes(".region").sort(function (a, b) { return b.data("level") - a.data("level"); }).forEach(function (region) {
        var left = region.children().difference(drop);
        if (!left.length && !region.hasClass("cited")) drop = drop.union(region);
      });
      // Removing a parent removes its children: keep the ancestors of everything that stays.
      var stay = cy.nodes().difference(drop);
      drop = drop.difference(stay.ancestors());
      removed = cy.remove(drop.union(drop.descendants()));
    }
    layout(cy.elements(), function () { fit(); drawMinimap(); });
  }
  onlyBox.addEventListener("change", applyFilter);
  if (!relatedCount) {
    onlyBox.disabled = true;
    onlyBox.parentNode.title = "回答沒有引用任何實體、關係、社群報告或其出處段落";
  }

  // ---------- 項目類型與狀態的白話說明 ----------
  var TYPE_INFO = {
    COMPONENT: ["零件", "車上的零件或總成，例如煞車來令片、卡鉗、感知器、控制模組。"],
    DTC_CODE: ["故障碼", "診斷故障碼（DTC），例如 P0705。看到它就知道是哪個系統回報了問題。"],
    SPECIFICATION: ["規格", "手冊規定的數值或限制，例如扭力、間隙、磨損極限。"],
    PROCEDURE: ["作業程序", "要執行的一個步驟或流程，例如拆卸卡鉗、排放油液。"],
    TOOL: ["工具", "作業需要用到的專用工具或設備。"],
    SYSTEM: ["系統", "由多個零件組成的系統，例如煞車系統、CAN 網路。"],
    WARNING: ["警告", "安全提醒或注意事項。"],
    CAUTION: ["注意", "操作時要小心的地方。"],
    NOTE: ["備註", "補充說明。"],
    PERSON: ["人員", "文件中提到的人。"],
    ORGANIZATION: ["組織", "文件中提到的公司或單位。"],
    GEO: ["地點", "文件中提到的地點。"],
    EVENT: ["事件", "文件中提到的事件。"]
  };
  function typeName(type) { return String(type); }
  function typeZh(type) { var info = TYPE_INFO[String(type).toUpperCase()]; return info ? info[0] : ""; }
  var STATUS_INFO = {
    cited: {name: "答案直接引用", color: "#ff6b6b", ring: true,
      text: "答案文字裡直接標出了這一項，是模型明確拿來回答的依據。", pick: ".cited"},
    related: {name: isEntity ? "出處被答案引用" : "含有答案引用的內容", color: "#f5c451", ring: true,
      text: isEntity ? "答案沒有直接標它，但它是從答案所引用的手冊段落整理出來的，所以和答案有關。"
                     : "這個群組裡有項目來自答案引用的手冊段落，所以和答案有關。", pick: ".related"},
    dim: {name: "查到但答案沒用到", color: "#5b6b86", ring: false,
      text: "檢索時一起撈到，但答案沒有引用它，也和引用的段落無關。可以放心先略過。", pick: ".unrelated"},
    group: {name: "主題群組", color: "#6aa0ff", ring: true, dashed: true,
      text: "系統會先把相關的項目分成一個個主題群組，每組有一份摘要。虛線大圓點裡還有成員，點一下就會展開；展開後群組變成一個框，裡面是它的成員。", pick: ".report, .region"},
    primer: {name: "起手群組", color: "#8fb0ff", ring: true,
      text: "DRIFT 先挑和問題最像的幾個群組當起點，再往下追問細節。", pick: ".primer"}
  };

  // ---------- 統計（簡短版，詳細數字在右側面板） ----------
  var shortStats = isEntity
    ? stats.regions + " 群組 · " + stats.entities + " 項目 · " + stats.relationships + " 關係"
    : stats.reports + " 群組 · " + (stats.entities || 0) + " 項目（成員）";
  document.getElementById("stats").textContent = shortStats + (graph.truncated ? " · 已截斷 " + graph.truncated + " 個" : "");

  // ---------- 圖例：每個項目都能點，右側會說明它代表什麼 ----------
  var legend = document.getElementById("legend");
  var legendChips = {};
  function chip(row, key, label, paint) {
    var b = document.createElement("button"); b.type = "button"; b.className = "chip";
    var dot = document.createElement("i"); paint(dot);
    b.appendChild(dot); b.appendChild(document.createTextNode(label));
    row.appendChild(b); legendChips[key] = b;
    return b;
  }
  (function buildLegend() {
    var types = graph.legend || [];
    if (types.length) {
      var t1 = document.createElement("div"); t1.className = "ttl"; t1.textContent = "項目類型（點一下看說明）";
      var row1 = document.createElement("div"); row1.className = "grp";
      row1.appendChild(t1); legend.appendChild(row1);
      types.forEach(function (item) {
        var b = chip(row1, "type:" + item.label, item.label, function (dot) {
          dot.style.background = item.color; dot.style.boxShadow = "0 0 6px " + item.color + "88";
        });
        b.addEventListener("click", function () { showTypeInfo(item.label, item.color); });
      });
    }
    var t2 = document.createElement("div"); t2.className = "ttl"; t2.textContent = "顏色與外框代表什麼";
    var row2 = document.createElement("div"); row2.className = "grp";
    row2.appendChild(t2); legend.appendChild(row2);
    var keys = ["cited", "related", "dim", "group"].concat(graph.method === "drift" ? ["primer"] : []);
    keys.forEach(function (key) {
      var info = STATUS_INFO[key];
      var b = chip(row2, "status:" + key, info.name, function (dot) {
        if (info.ring) {
          dot.style.background = "transparent"; dot.style.border = "2px " + (info.dashed ? "dashed " : "solid ") + info.color;
        } else { dot.style.background = info.color; dot.style.opacity = ".7"; }
      });
      b.addEventListener("click", function () { showStatusInfo(key); });
    });
  })();
  function setActiveChip(key) {
    Object.keys(legendChips).forEach(function (k) { legendChips[k].classList.toggle("active", k === key); });
  }

  // ---------- 右側面板 ----------
  var panel = document.getElementById("panel");
  function el(tag, text, cls) { var node = document.createElement(tag); if (text != null) node.textContent = text; if (cls) node.className = cls; return node; }
  function tag(text, cls, color) {
    var t = el("span", null, "tag" + (cls ? " " + cls : ""));
    if (color) { var dot = el("i"); dot.style.background = color; t.appendChild(dot); }
    t.appendChild(document.createTextNode(text)); return t;
  }
  function action(text, handler, primary, small, danger) {
    var b = el("button", text, "act" + (primary ? " primary" : "") + (small ? " small" : "") + (danger ? " evidence" : "")); b.type = "button"; b.addEventListener("click", handler); return b;
  }
  function evidenceId(label) { var m = /^(E\d+)\s/.exec(label); return m ? m[1] : ""; }
  var narrowQuery = window.matchMedia ? window.matchMedia("(max-width:760px)") : {matches: false};
  var sheetReady = false, sheetBtn = document.getElementById("sheetbtn");
  function setSheet(open) {
    if (!narrowQuery.matches && open) return;
    document.body.classList.toggle("sheet-open", open);
    sheetBtn.textContent = open ? "收起說明 ▾" : "看說明 ▴";
    cy.resize();
    var chosen = cy.$(":selected");
    if (open && chosen.nonempty()) cy.animate({center: {eles: chosen.first()}}, {duration: 200});
  }
  sheetBtn.addEventListener("click", function () { setSheet(!document.body.classList.contains("sheet-open")); });
  if (narrowQuery.addEventListener) narrowQuery.addEventListener("change", function () { if (!narrowQuery.matches) setSheet(false); });
  function begin(eyebrow) {
    if (sheetReady) setSheet(true);
    panel.innerHTML = ""; setActiveChip(null);
    if (eyebrow) panel.appendChild(el("div", eyebrow, "eyebrow"));
  }
  function tile(value, label) { var t = el("div", null, "tile"); t.appendChild(el("b", String(value))); t.appendChild(el("span", label)); return t; }
  function intro() {
    begin("這次回答用到的圖譜");
    if (graph.message) panel.appendChild(el("p", graph.message, "note"));
    panel.appendChild(el("h3", isEntity ? "答案參考了哪些資料" : "答案參考了哪些主題"));
    var tiles = el("div", null, "tiles");
    if (isEntity) {
      tiles.appendChild(tile(stats.regions, "主題群組")); tiles.appendChild(tile(stats.entities, "項目"));
      tiles.appendChild(tile(stats.relationships, "關係"));
    } else {
      tiles.appendChild(tile(stats.reports, "主題群組")); tiles.appendChild(tile(stats.related_reports, "與答案相關"));
      tiles.appendChild(tile(stats.entities || 0, "成員項目"));
    }
    panel.appendChild(tiles);
    var lead = {
      drift: "DRIFT 會先挑幾個和問題最像的主題群組起手，再往下追問細節。",
      global: "Global 只讀各主題群組的摘要，答案是由這些摘要整合出來的。",
      entity: "每個圓點是一個零件、故障碼或規格，連線代表它們在手冊裡有關聯。"
    };
    panel.appendChild(el("p", isEntity ? lead.entity : (lead[graph.method] || lead.global), "desc"));
    panel.appendChild(el("div", "怎麼看這張圖", "sect"));
    var ul = el("ul", null, "howto");
    ["圓點越大，代表它和越多項目有關。",
     "金色外框是答案用到的，珊瑚紅外框是答案直接引用的，暗淡的是查到但沒用到。",
     "點下方圖例，可以看每一種類型代表什麼。",
     "點任一項目看詳情，再按「只看它和鄰居」聚焦。"].forEach(function (t) { ul.appendChild(el("li", t)); });
    panel.appendChild(ul);
    var links = (graph.answer_links || []).map(function (l) {
      return {text: l.text, nodes: cy.nodes().filter(function (n) { return l.ids.indexOf(n.id()) >= 0; })};
    }).filter(function (l) { return l.nodes.length; });
    if (links.length) {
      panel.appendChild(el("div", "答案句子對照（點一下看圖上對應處）", "sect"));
      links.forEach(function (l) {
        var b = el("button", l.text, "sent"); b.type = "button";
        b.appendChild(el("small", "對應 " + l.nodes.length + " 個項目 →"));
        b.addEventListener("click", function () { focusOn(l.nodes, false); });
        panel.appendChild(b);
      });
    }
    if (stats.folded_entities) panel.appendChild(el("p", "另有 " + stats.folded_entities + " 個成員收在虛線大圓點裡，點一下就會展開。", "muted"));
  }
  function showTypeInfo(type, color) {
    begin("項目類型");
    setActiveChip("type:" + type);
    var info = TYPE_INFO[String(type).toUpperCase()];
    panel.appendChild(el("h3", typeName(type)));
    var chips = el("div", null, "chips");
    if (typeZh(type)) chips.appendChild(tag("中文：" + typeZh(type), "", color));
    var members = cy.nodes(".entity").filter(function (n) { return n.data("type") === type; });
    chips.appendChild(tag("本圖 " + members.length + " 個"));
    panel.appendChild(chips);
    panel.appendChild(el("p", info ? info[1] : "索引自動歸類為「" + type + "」的項目。", "desc"));
    panel.appendChild(el("p", "下面的例子可以點，會飛到那個項目並顯示詳情。", "muted"));
    if (members.length) {
      panel.appendChild(el("div", "例子（連線最多的，點一下前往）", "sect"));
      var list = el("ul");
      members.sort(function (a, b) { return b.data("degree") - a.data("degree"); }).slice(0, 5).forEach(function (n) {
        var b = el("button", null, "rel"); b.type = "button"; var nm2 = el("span", null, "nm"), dot2 = el("i"); dot2.style.background = n.data("color") || "#94a3b8";
        nm2.appendChild(dot2); nm2.appendChild(document.createTextNode(n.data("label"))); b.appendChild(nm2); b.appendChild(el("span", "前往 →", "go"));
        b.addEventListener("click", function () { pick(n); });
        list.appendChild(b);
      });
      panel.appendChild(list);
      var hidden = legendChips["type:" + type] && legendChips["type:" + type].classList.contains("off");
      panel.appendChild(action("只看這一類", function () { focusOn(members); }, true));
      panel.appendChild(action(hidden ? "重新顯示這一類" : "先隱藏這一類", function () { toggleType(type); showTypeInfo(type, color); }));
    }
  }
  function toggleType(type) {
    var b = legendChips["type:" + type]; if (!b) return;
    var off = b.classList.toggle("off");
    cy.nodes(".entity").filter(function (n) { return n.data("type") === type; }).toggleClass("hidden", off);
    drawMinimap();
  }
  function showStatusInfo(key) {
    var info = STATUS_INFO[key];
    begin("顏色與外框");
    setActiveChip("status:" + key);
    panel.appendChild(el("h3", info.name));
    var chips = el("div", null, "chips");
    var count = cy.elements(info.pick).nodes().length;
    chips.appendChild(tag("本圖 " + count + " 個", key === "cited" ? "hot" : (key === "related" ? "warm" : "")));
    panel.appendChild(chips);
    panel.appendChild(el("p", info.text, "desc"));
    if (count) panel.appendChild(action("標出這些項目", function () { focusOn(cy.elements(info.pick).nodes()); }, true));
  }
  function pick(node) {
    // Used by lists in the panel: glide to the item and show it.
    if (node.removed()) return;
    cy.elements().unselect(); node.select();
    userMoved = true;
    cy.animate({zoom: Math.max(cy.zoom(), 1.1), center: {eles: node}}, {duration: reduceMotion ? 0 : 450, easing: "ease-in-out-cubic"});
    show(node);
  }
  function show(ele) {
    var d = ele.data();
    setActiveChip(null);
    if (d.kind === "entity") {
      begin("項目 · " + typeName(d.type) + (typeZh(d.type) ? "（" + typeZh(d.type) + "）" : ""));
      panel.appendChild(el("h3", d.label));
      var tags = el("div", null, "chips");
      var typeTag = tag(typeName(d.type) + " ↩", "link", d.color);
      typeTag.title = "回到這個類型的說明"; typeTag.addEventListener("click", function () { showTypeInfo(d.type, d.color); });
      tags.appendChild(typeTag);
      tags.appendChild(tag("連線 " + d.degree));
      if (d.cited) tags.appendChild(tag("答案直接引用 Entities (" + d.hrid + ")", "hot"));
      else if (d.related) tags.appendChild(tag("出處被答案引用", "warm"));
      if (d.indirect) tags.appendChild(tag("透過群組間接使用"));
      else if (!d.in_context) tags.appendChild(tag("僅為關係端點"));
      panel.appendChild(tags);
      if (ele.parent().length) panel.appendChild(el("p", "所屬群組：" + ele.parent().data("label"), "muted"));
      panel.appendChild(el("div", "說明", "sect"));
      panel.appendChild(el("p", d.description || "索引沒有為這個項目留下說明文字。", d.description ? "desc" : "muted"));
      panel.appendChild(action(focusRoot ? "加入聚焦" : "只看它和鄰居", function () { focusOn(ele, !!focusRoot); }, true));
      panel.appendChild(action("找到另一個項目的路徑", function () { startPath(ele); }));
      panel.appendChild(el("div", "本次檢索到的出處", "sect"));
      if (d.pages && d.pages.length) {
        d.pages.forEach(function (page) {
          var row = el("div", null, "src"), id = evidenceId(page);
          row.appendChild(el("span", page));
          if (id && window.parent !== window) {
            row.appendChild(action("查看原文 ↗", function () { window.parent.postMessage({type: "graph-evidence", evidenceId: id}, "*"); }, false, true, true));
          }
          panel.appendChild(row);
        });
        if (d.page_count > d.pages.length) panel.appendChild(el("p", "另有 " + (d.page_count - d.pages.length) + " 筆", "muted"));
      } else {
        panel.appendChild(el("p", "這個項目的出處段落不在本次檢索到的證據裡。", "muted"));
      }
      var neighbors = ele.connectedEdges(":visible");
      if (neighbors.length) {
        panel.appendChild(el("div", "相關項目（" + neighbors.length + "）", "sect"));
        var rel = el("ul");
        neighbors.slice(0, 15).forEach(function (edge) {
          var other = edge.source().id() === ele.id() ? edge.target() : edge.source();
          var b = el("button", null, "rel"); b.type = "button";
          var nm = el("span", null, "nm"), dot = el("i"); dot.style.background = other.data("color") || "#94a3b8";
          nm.appendChild(dot); nm.appendChild(document.createTextNode(other.data("label"))); b.appendChild(nm);
          if (edge.data("description")) b.appendChild(el("small", edge.data("description")));
          b.addEventListener("click", function () { pick(other); });
          rel.appendChild(b);
        });
        panel.appendChild(rel);
      }
    } else if (d.kind === "relationship") {
      begin("關係");
      panel.appendChild(el("h3", d.source_label + " → " + d.target_label));
      var rtags = el("div", null, "chips");
      rtags.appendChild(tag("權重 " + d.weight));
      if (d.cited) rtags.appendChild(tag("答案直接引用 Relationships (" + d.hrid + ")", "hot"));
      else if (d.related) rtags.appendChild(tag("出處被答案引用", "warm"));
      panel.appendChild(rtags);
      panel.appendChild(el("p", d.description, "desc"));
      panel.appendChild(action("只看這條關係的兩端", function () { focusOn(ele.connectedNodes(), !!focusRoot); }, true));
    } else {
      begin("主題群組");
      panel.appendChild(el("h3", d.label));
      var ctags = el("div", null, "chips");
      ctags.appendChild(tag("群組 " + d.community));
      ctags.appendChild(tag("層級 " + d.level));
      if (d.stage) ctags.appendChild(tag(d.stage));
      if (d.rank) ctags.appendChild(tag("重要度 rank " + d.rank));
      if (d.cited) ctags.appendChild(tag("答案直接引用 Reports (" + d.community + ")", "hot"));
      else if (d.related) ctags.appendChild(tag("含有答案引用的內容", "warm"));
      panel.appendChild(ctags);
      if (d.kind === "region") panel.appendChild(el("p", "本圖中的成員：" + (d.member_count || 0), "muted"));
      if (foldedNodes[d.id] && foldedNodes[d.id].length) {
        panel.appendChild(action("展開成員（" + foldedNodes[d.id].length + "）", function () { expand(ele); }, true));
      } else if (ele.isParent() && ele.children(".entity.indirect").length) {
        panel.appendChild(action("收合成員", function () { collapse(ele); }));
      }
      panel.appendChild(action(focusRoot ? "加入聚焦" : "只看它和鄰居", function () { focusOn(ele, !!focusRoot); }, !foldedNodes[d.id]));
      if (d.summary) { panel.appendChild(el("div", "摘要", "sect")); panel.appendChild(el("p", d.summary, "desc")); }
    }
  }
  intro();
  sheetReady = true;
  cy.on("tap", "node, edge", function (event) { show(event.target); });
  cy.on("tap", function (event) { if (event.target === cy) { intro(); cy.elements().unselect(); setSheet(false); } });

  // ---------- 聚焦（可累加）、懸停高亮、提示 ----------
  var focusRoot = null, unfocusBtn = document.getElementById("unfocus"), depthSel = document.getElementById("depth");
  function neighborhood(eles, depth) {
    var set = eles.union(eles.descendants()).union(eles.ancestors());
    var frontier = eles.union(eles.descendants());
    for (var i = 0; i < depth; i++) {
      var nb = frontier.neighborhood().nodes().filter(":visible");
      set = set.union(nb).union(nb.ancestors());
      frontier = nb;
    }
    var nodes = set.nodes();
    return set.union(nodes.edgesWith(nodes));
  }
  // While focused, clicking any dimmed item adds it (and its neighbours) instead of having to clear first.
  function focusOn(eles, additive) {
    focusRoot = (additive && focusRoot) ? focusRoot.union(eles) : eles;
    cy.elements().removeClass("dim faded onpath");
    var set = neighborhood(focusRoot, parseInt(depthSel.value, 10) || 1);
    cy.elements().not(set).addClass("dim");
    unfocusBtn.hidden = false;
    unfocusBtn.textContent = "清除聚焦（" + focusRoot.nodes().filter(function (n) { return !n.isParent(); }).length + "）";
    cy.animate({fit: {eles: set.nodes(), padding: 70}, duration: reduceMotion ? 0 : 380, easing: "ease-in-out-cubic"});
    userMoved = true;
  }
  function unfocus() {
    focusRoot = null; unfocusBtn.hidden = true;
    cy.elements().removeClass("dim faded onpath"); setMode("");
    fit(); drawMinimap();
  }
  unfocusBtn.addEventListener("click", unfocus);
  depthSel.addEventListener("change", function () { if (focusRoot) focusOn(focusRoot); });
  window.addEventListener("keydown", function (event) { if (event.key === "Escape") { if (boxMode) setBoxMode(false); if (focusRoot) unfocus(); } });

  var tip = document.getElementById("tip");
  cy.on("mouseover", "node, edge", function (event) {
    var ele = event.target, d = ele.data();
    if (ele.isNode() && !ele.isParent() && !focusRoot) {
      var nb = ele.closedNeighborhood().union(ele.ancestors());
      cy.elements().not(nb).addClass("faded");
    }
    var text = d.kind === "relationship" ? d.source_label + " → " + d.target_label : d.label;
    if (d.type) text += "（" + typeName(d.type) + "）";
    if (d.foldedCount) text += "｜點一下展開 " + d.foldedCount + " 個成員";
    else if (focusRoot && ele.hasClass("dim")) text += "｜點一下加入聚焦";
    tip.textContent = text; tip.style.display = "block";
  });
  cy.on("mousemove", "node, edge", function (event) {
    var pos = event.renderedPosition;
    tip.style.left = Math.min(pos.x + 14, cyBox.clientWidth - 200) + "px";
    tip.style.top = (pos.y + 14) + "px";
  });
  cy.on("mouseout", "node, edge", function () { cy.elements().removeClass("faded"); tip.style.display = "none"; });

  // ---------- 互動手感：點擊波紋、平滑聚到點上、拖曳牽動鄰居、輕微飄動 ----------
  var reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  function ripple(pos) {
    var dot = document.createElement("div");
    dot.className = "ripple"; dot.style.left = pos.x + "px"; dot.style.top = pos.y + "px";
    cyBox.parentNode.appendChild(dot);
    setTimeout(function () { dot.remove(); }, 650);
  }
  cy.on("tap", function (event) {
    var pos = event.renderedPosition || (event.target !== cy && event.target.isNode && event.target.isNode() ? event.target.renderedPosition() : null);
    if (!reduceMotion && pos) ripple(pos);
  });
  // Tapping an item glides the view to it (zooming in a little when the map is far out).
  // ---------- 路徑：找兩個項目之間怎麼連起來 ----------
  var pathFrom = null, modebar = document.getElementById("modebar");
  function setMode(text) { modebar.textContent = text; modebar.style.display = text ? "block" : "none"; if (!text) pathFrom = null; }
  function startPath(node) { pathFrom = node; setMode("路徑模式：請點另一個項目（Esc 取消）"); }
  function showPath(a, b) {
    var res = cy.elements().not(".hidden").aStar({root: a, goal: b, directed: false});
    setMode("");
    if (!res.found) { begin("路徑"); panel.appendChild(el("h3", a.data("label") + " ↔ " + b.data("label"))); panel.appendChild(el("p", "這兩個項目在目前的圖裡沒有連線，可能屬於不同的主題群組。", "muted")); return; }
    var path = res.path;
    focusRoot = path.nodes(); unfocusBtn.hidden = false; unfocusBtn.textContent = "清除聚焦（路徑）";
    cy.elements().removeClass("dim faded onpath");
    cy.elements().not(path.union(path.nodes().ancestors())).addClass("dim");
    path.addClass("onpath");
    cy.animate({fit: {eles: path.nodes(), padding: 170}, duration: reduceMotion ? 0 : 400, easing: "ease-in-out-cubic"});
    userMoved = true;
    begin("路徑");
    panel.appendChild(el("h3", a.data("label") + " ↔ " + b.data("label")));
    var hops = path.nodes().length - 1;
    var chips = el("div", null, "chips"); chips.appendChild(tag("相隔 " + hops + " 步")); panel.appendChild(chips);
    path.nodes().forEach(function (n, i) {
      var row = el("div", null, "step"); row.appendChild(el("b", String(i + 1)));
      var btn = el("button", null, "rel"); btn.type = "button";
      var nm3 = el("span", null, "nm"), dot3 = el("i"); dot3.style.background = n.data("color") || "#94a3b8";
      nm3.appendChild(dot3); nm3.appendChild(document.createTextNode(n.data("label"))); btn.appendChild(nm3); btn.addEventListener("click", function () { pick(n); });
      row.appendChild(btn); panel.appendChild(row);
      var next = path.nodes()[i + 1];
      if (next) {
        var e = n.edgesWith(next)[0];
        if (e && e.data("description")) panel.appendChild(el("p", "↓ " + e.data("description"), "muted"));
      }
    });
  }
  window.addEventListener("keydown", function (event) { if (event.key === "Escape" && pathFrom) setMode(""); });

  // ---------- 依類型排列 ----------
  var byTypeBtn = document.getElementById("by-type"), byType = false;
  byTypeBtn.hidden = !isEntity;
  byTypeBtn.addEventListener("click", function () {
    byType = !byType; byTypeBtn.classList.toggle("on", byType); byTypeBtn.textContent = byType ? "還原排列" : "依類型排列";
    if (focusRoot) unfocus();
    if (!byType) { cy.nodes(":parent").removeClass("flat"); layout(cy.elements(), function () { userMoved = false; fit(); drawMinimap(); }); return; }
    cy.nodes(":parent").addClass("flat");
    var groups = {};
    cy.nodes(".entity").not(".hidden").forEach(function (n) { (groups[n.data("type")] = groups[n.data("type")] || []).push(n); });
    var x = 0, perCol = 9, gapX = 210, gapY = 78;
    Object.keys(groups).forEach(function (type) {
      var list = groups[type].sort(function (p, q) { return q.data("degree") - p.data("degree"); });
      var cols = Math.ceil(list.length / perCol);
      list.forEach(function (n, i) { n.position({x: x + Math.floor(i / perCol) * gapX, y: (i % perCol) * gapY}); });
      x += cols * gapX + 90;
    });
    updateBounds(); userMoved = false; fit(); drawMinimap();
  });

  cy.on("tap", "node", function (event) {
    var node = event.target;
    if (pathFrom && !node.isParent() && node !== pathFrom) { showPath(pathFrom, node); return; }
    if (foldedNodes[node.id()] && foldedNodes[node.id()].length) { expand(node); return; }  // a folded dot opens on click
    if (focusRoot) { if (node.hasClass("dim")) focusOn(node, true); return; }  // add to the focus instead of clearing it
    userMoved = true;
    var zoom = Math.max(cy.zoom(), node.isParent() ? Math.min(cy.zoom() * 1.3, 1.1) : 1.1);
    cy.animate({zoom: zoom, center: {eles: node}}, {duration: reduceMotion ? 0 : 450, easing: "ease-in-out-cubic"});
  });
  // Double-tap empty space to zoom in on that spot.
  cy.on("dbltap", function (event) {
    if (event.target !== cy) return;
    userMoved = true;
    cy.animate({zoom: {level: Math.min(cy.zoom() * 1.8, 4), renderedPosition: event.renderedPosition || {x: cy.width() / 2, y: cy.height() / 2}}},
      {duration: reduceMotion ? 0 : 350, easing: "ease-out-cubic"});
  });
  // Dragging an item pulls its neighbours along a little, like a springy net.
  var dragLast = null;
  cy.on("grab", "node", function (event) { dragLast = {x: event.target.position("x"), y: event.target.position("y")}; });
  cy.on("drag", "node", function (event) {
    var node = event.target;
    if (!dragLast || node.isParent()) return;
    keepIn(node);
    var dx = node.position("x") - dragLast.x, dy = node.position("y") - dragLast.y;
    dragLast = {x: node.position("x"), y: node.position("y")};
    node.neighborhood().nodes().filter(function (n) { return !n.isParent() && !n.grabbed(); }).forEach(function (n) {
      n.position({x: n.position("x") + dx * 0.25, y: n.position("y") + dy * 0.25});
      keepIn(n);
    });
  });
  cy.on("free", "node", function () { dragLast = null; });
  // A slow, small drift of every free item so the map feels alive; paused while dragging, focused or hidden.
  var driftOn = true;
  var driftNodes = null, driftStart = performance.now(), lastDrift = 0, dragging2 = false;
  cy.on("grab", function () { dragging2 = true; }); cy.on("free", function () { dragging2 = false; });
  function drift(now) {
    requestAnimationFrame(drift);
    if (reduceMotion || !driftOn || document.hidden || dragging2 || focusRoot || now - lastDrift < 40) return;
    lastDrift = now;
    var t = (now - driftStart) / 1000;
    cy.batch(function () {
      cy.nodes().forEach(function (n) {
        if (n.isParent() || n.grabbed()) return;
        var seed = n._drift || (n._drift = {a: Math.random() * 6.28, b: Math.random() * 6.28, dx: 0, dy: 0});
        var nx = Math.sin(t * 0.55 + seed.a) * 4.5 + Math.sin(t * 1.3 + seed.b) * 1.2, ny = Math.cos(t * 0.45 + seed.b) * 4.5 + Math.cos(t * 1.1 + seed.a) * 1.2;
        var p = n.position();
        n.position({x: p.x + (nx - seed.dx), y: p.y + (ny - seed.dy)});
        seed.dx = nx; seed.dy = ny;
      });
    });
  }
  requestAnimationFrame(drift);

  // ---------- 滑鼠操作：空白處拖曳＝框選放大；空白鍵或右鍵拖曳＝平移；滾輪平滑縮放 ----------
  cy.userPanningEnabled(true); cy.userZoomingEnabled(false); cy.boxSelectionEnabled(false);
  var boxMode = false, boxBtn = document.getElementById("box-zoom");
  function setBoxMode(on) { boxMode = on; boxBtn.classList.toggle("on", on); cy.userPanningEnabled(!on); cyBox.style.cursor = on ? "crosshair" : ""; }
  boxBtn.addEventListener("click", function () { setBoxMode(!boxMode); });
  // Touch screens have no right button or space bar: give them Cytoscape's own pan and pinch.
  window.addEventListener("touchstart", function () { cy.userZoomingEnabled(true); }, {once: true, passive: true});
  if (window.matchMedia && window.matchMedia("(pointer:coarse)").matches) cy.userZoomingEnabled(true);
  var spaceDown = false, panning = null, boxEl = null, boxStart = null;
  function setCursor() { cyBox.style.cursor = panning ? "grabbing" : (spaceDown ? "grab" : ""); }
  window.addEventListener("keydown", function (event) {
    if (event.code === "Space" && !/INPUT|SELECT|TEXTAREA|BUTTON/.test(event.target.tagName)) { spaceDown = true; setCursor(); event.preventDefault(); }
  });
  window.addEventListener("keyup", function (event) { if (event.code === "Space") { spaceDown = false; setCursor(); } });
  cy.on("mouseover", "node, edge", function () { cyBox.style.cursor = "pointer"; });
  cy.on("mouseout", "node, edge", function () { cyBox.style.cursor = boxMode ? "crosshair" : ""; });

  cyBox.addEventListener("contextmenu", function (event) { event.preventDefault(); });
  cyBox.addEventListener("mousedown", function (event) {
    if (event.button === 1 || event.button === 2 || (event.button === 0 && spaceDown)) {
      event.stopPropagation(); event.preventDefault();
      panning = {x: event.clientX, y: event.clientY}; userMoved = true; setCursor();
    }
  }, true);
  window.addEventListener("mousemove", function (event) {
    if (panning) { cy.panBy({x: event.clientX - panning.x, y: event.clientY - panning.y}); panning = {x: event.clientX, y: event.clientY}; }
    if (boxStart) drawBox(event);
  });

  function boxRect(event) {
    var r = cyBox.getBoundingClientRect(), x = event.clientX - r.left, y = event.clientY - r.top;
    var x1 = Math.max(0, Math.min(boxStart.x, x)), y1 = Math.max(0, Math.min(boxStart.y, y));
    return {x: x1, y: y1, w: Math.min(r.width, Math.max(boxStart.x, x)) - x1, h: Math.min(r.height, Math.max(boxStart.y, y)) - y1};
  }
  function drawBox(event) {
    var b = boxRect(event);
    boxEl.style.left = b.x + "px"; boxEl.style.top = b.y + "px"; boxEl.style.width = b.w + "px"; boxEl.style.height = b.h + "px";
  }
  cy.on("mousedown", function (event) {
    var oe = event.originalEvent;
    if (!boxMode || event.target !== cy || !oe || oe.button !== 0 || spaceDown) return;
    var r = cyBox.getBoundingClientRect();
    boxStart = {x: oe.clientX - r.left, y: oe.clientY - r.top};
    boxEl = document.createElement("div"); boxEl.className = "selbox";
    cyBox.parentNode.appendChild(boxEl); drawBox(oe);
  });
  window.addEventListener("mouseup", function (event) {
    if (panning) { panning = null; setCursor(); }
    if (!boxStart) return;
    var b = boxRect(event); boxStart = null; boxEl.remove(); boxEl = null;
    if (b.w < 14 || b.h < 14) return;  // a plain click, not a box
    setBoxMode(false);
    var z = cy.zoom(), p = cy.pan();
    var target = Math.min(cy.maxZoom(), z * Math.min(cy.width() / b.w, cy.height() / b.h) * 0.92);
    var mx = (b.x + b.w / 2 - p.x) / z, my = (b.y + b.h / 2 - p.y) / z;
    userMoved = true; zoomTarget = null;
    cy.animate({zoom: target, pan: {x: cy.width() / 2 - mx * target, y: cy.height() / 2 - my * target}},
      {duration: reduceMotion ? 0 : 520, easing: "ease-in-out-cubic"});
  });

  // Wheel: ease toward the target zoom around the pointer, so each notch visibly glides.
  var zoomTarget = null, zoomAnchor = null, zoomRaf = 0;
  function clampZoom(value) { return Math.min(cy.maxZoom(), Math.max(cy.minZoom(), value)); }
  function stepZoom() {
    zoomRaf = 0;
    if (zoomTarget == null) return;
    var z = cy.zoom(), diff = zoomTarget - z;
    if (reduceMotion || Math.abs(diff) / z < 0.004) { cy.zoom({level: zoomTarget, renderedPosition: zoomAnchor}); zoomTarget = null; return; }
    cy.zoom({level: z + diff * 0.2, renderedPosition: zoomAnchor});
    zoomRaf = requestAnimationFrame(stepZoom);
  }
  cyBox.addEventListener("wheel", function (event) {
    // At the zoom limit the wheel goes on to scroll the page, so the graph never traps the scrollbar.
    if ((event.deltaY > 0 && cy.zoom() <= cy.minZoom() * 1.001) || (event.deltaY < 0 && cy.zoom() >= cy.maxZoom() * 0.999)) return;
    event.preventDefault(); userMoved = true;
    var r = cyBox.getBoundingClientRect();
    zoomAnchor = {x: event.clientX - r.left, y: event.clientY - r.top};
    zoomTarget = clampZoom((zoomTarget || cy.zoom()) * Math.exp(-event.deltaY * (event.ctrlKey ? 0.01 : 0.0024)));
    if (!zoomRaf) zoomRaf = requestAnimationFrame(stepZoom);
  }, {passive: false});

  // Zoom readout: 100% is the "whole graph" view; it pulses on every change.
  zoomPct = document.getElementById("zoom-pct");
  var lastPct = "";
  function updateZoomText() {
    if (!zoomPct) return;
    document.getElementById("minimap").classList.toggle("show", cy.zoom() / baseZoom > 1.12);
    var text = Math.round(cy.zoom() / baseZoom * 100) + "%";
    if (text === lastPct) return;
    lastPct = text; zoomPct.textContent = text;
    zoomPct.classList.remove("pulse"); void zoomPct.offsetWidth; zoomPct.classList.add("pulse");
  }
  cy.on("zoom", updateZoomText);
  function zoomBy(factor) {
    zoomTarget = null; userMoved = true;
    cy.animate({zoom: {level: clampZoom(cy.zoom() * factor), renderedPosition: {x: cy.width() / 2, y: cy.height() / 2}}},
      {duration: reduceMotion ? 0 : 260, easing: "ease-out-cubic"});
  }
  document.getElementById("zoom-in").addEventListener("click", function () { zoomBy(1.4); });
  document.getElementById("zoom-out").addEventListener("click", function () { zoomBy(1 / 1.4); });

  // ---------- 展開／收合社群成員 ----------
  function flushEdges() {
    foldedEdges = foldedEdges.filter(function (item) {
      var d = item.data;
      if (cy.getElementById(d.source).empty() || cy.getElementById(d.target).empty()) return true;
      cy.add(item); return false;
    });
  }
  function expand(report) {
    var id = report.id(), items = foldedNodes[id];
    if (!items || !items.length) return;
    var at = report.position();
    items.forEach(function (item, i) {
      item.position = {x: at.x + 30 * Math.cos(i), y: at.y + 30 * Math.sin(i)};
    });
    cy.add(items);
    delete foldedNodes[id];
    report.data("foldedCount", 0).removeClass("expandable").addClass("region");
    flushEdges();
    layout(cy.elements(), function () { cy.animate({fit: {eles: report, padding: 90}, duration: 350}); drawMinimap(); }, true);
    show(report);
    userMoved = true;
  }
  function collapse(report) {
    var kids = report.children(".entity.indirect");
    if (!kids.length) return;
    foldedEdges = foldedEdges.concat(kids.connectedEdges().map(function (e) { return {group: "edges", data: e.data(), classes: e.classes().join(" ")}; }));
    foldedNodes[report.id()] = kids.map(function (n) { return {group: "nodes", data: n.data(), classes: n.classes().join(" ")}; });
    var count = kids.length;
    cy.remove(kids);
    report.data("foldedCount", count).addClass("expandable");
    if (!report.isParent()) report.removeClass("region");
    layout(cy.elements(), function () { drawMinimap(); }, true);
    show(report);
  }

  // ---------- 全螢幕 ----------
  var fsBtn = document.getElementById("fullscreen");
  var nativeFs = !!(window.frameElement && window.frameElement.requestFullscreen), pinnedFs = false;
  if (window.parent === window) fsBtn.style.display = "none";
  function showPinned(on) {
    pinnedFs = on; fsBtn.textContent = on ? "退出全螢幕" : "全螢幕"; document.body.classList.toggle("pinned", on);
    // The frame changes size: show the whole graph again unless a node is being examined.
    setTimeout(function () { cy.resize(); if (!focusRoot) fit(); }, 350);
  }
  window.addEventListener("message", function (event) {
    if (event.data && event.data.type === "graph-fullscreen-state") showPinned(!!event.data.on);
  });
  document.getElementById("fsexit").addEventListener("click", function () { fsBtn.click(); });
  fsBtn.addEventListener("click", function () {
    if (nativeFs) {
      var host = window.parent.document;
      if (host.fullscreenElement) host.exitFullscreen(); else window.frameElement.requestFullscreen();
    } else {
      showPinned(!pinnedFs); window.parent.postMessage({type: "graph-fullscreen", on: pinnedFs}, "*");
    }
  });

  // ---------- 搜尋定位 ----------
  var labels = document.getElementById("labels");
  var byLabel = {};
  cy.nodes().forEach(function (node) {
    var label = node.data("label");
    if (!label || byLabel[label]) return;
    byLabel[label] = node;
    var option = document.createElement("option"); option.value = label; labels.appendChild(option);
  });
  var search = document.getElementById("search");
  function locate() {
    var query = search.value.trim().toLowerCase();
    if (!query) return;
    var node = byLabel[search.value] || cy.nodes().filter(function (n) {
      return String(n.data("label") || "").toLowerCase().indexOf(query) >= 0;
    })[0];
    if (!node) return;
    if (node.removed()) { onlyBox.checked = false; applyFilter(); }
    cy.elements().unselect(); node.select();
    var zoom = Math.max(cy.zoom(), node.isParent() ? 0.8 : 1.8);
    cy.animate({zoom: zoom, center: {eles: node}, duration: 400});
    show(node);
  }
  search.addEventListener("keydown", function (event) { if (event.key === "Enter") locate(); });
  search.addEventListener("change", locate);
  document.getElementById("fit").addEventListener("click", function () { fit(); drawMinimap(); });

  // ---------- 匯出 ----------
  // SVG is written here from each element's position and style: the cytoscape-svg plugin is GPLv3.
  function download(blob, extension) {
    var stamp = new Date().toISOString().slice(0, 19).replace(/[-:T]/g, "");
    var link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "query-graph-" + (graph.method || "graph") + "-" + stamp + "." + extension;
    document.body.appendChild(link); link.click(); link.remove();
    setTimeout(function () { URL.revokeObjectURL(link.href); }, 1000);
  }
  function xml(text) {
    return String(text == null ? "" : text).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  }
  function num(value) { return Math.round(parseFloat(value) * 100) / 100; }
  function dash(style) { return style === "dashed" ? ' stroke-dasharray="6 4"' : style === "dotted" ? ' stroke-dasharray="2 3"' : ""; }
  // Rough text width: CJK glyphs are about one em, Latin about 0.6 em.
  function textWidth(text, size) {
    var width = 0;
    for (var i = 0; i < text.length; i++) width += text.charCodeAt(i) > 255 ? size : size * 0.6;
    return width;
  }
  function clipText(text, size, maxWidth) {
    text = String(text || "");
    if (textWidth(text, size) <= maxWidth) return text;
    while (text.length > 1 && textWidth(text + "…", size) > maxWidth) text = text.slice(0, -1);
    return text + "…";
  }
  function exportSvg() {
    var bb = cy.elements().boundingBox({includeLabels: true}), pad = 24;
    var box = {x1: bb.x1, y1: bb.y1, x2: bb.x2, y2: bb.y2};
    var out = [];
    var labels = [];
    var areas = cy.nodes().filter(function (n) { return n.isParent() || n.hasClass("report"); })
      .sort(function (a, b) { return a.ancestors().length - b.ancestors().length; });
    areas.forEach(function (n) {
      var b = n.boundingBox({includeLabels: false, includeOverlays: false});
      var bw = num(n.style("border-width"));
      out.push('<rect x="' + num(b.x1 + bw / 2) + '" y="' + num(b.y1 + bw / 2) + '" width="' + num(b.w - bw) + '" height="' + num(b.h - bw) +
        '" rx="8" fill="' + n.style("background-color") + '" fill-opacity="' + num(n.style("background-opacity")) +
        '" stroke="' + n.style("border-color") + '" stroke-width="' + bw + '"' + dash(n.style("border-style")) +
        ' opacity="' + num(n.style("opacity")) + '"/>');
      var size = num(n.style("font-size"));
      if (n.isParent() || n.style("text-valign") === "top") {
        labels.push([b.x1 + b.w / 2, b.y1 - 6, size, n.data("label"), "600"]);
      } else {
        labels.push([b.x1 + b.w / 2, b.y1 + b.h / 2 + size / 3, size, n.data("label"), "400"]);
      }
    });
    cy.edges().forEach(function (e) {
      var s = e.source().position(), t = e.target().position();
      out.push('<line x1="' + num(s.x) + '" y1="' + num(s.y) + '" x2="' + num(t.x) + '" y2="' + num(t.y) +
        '" stroke="' + e.style("line-color") + '" stroke-width="' + num(e.style("width")) + '" opacity="' + num(e.style("opacity")) + '"/>');
    });
    cy.nodes().filter(function (n) { return !n.isParent() && !n.hasClass("report"); }).forEach(function (n) {
      var p = n.position(), r = n.width() / 2, bw = num(n.style("border-width"));
      out.push('<circle cx="' + num(p.x) + '" cy="' + num(p.y) + '" r="' + num(r) + '" fill="' + n.style("background-color") +
        '" fill-opacity="' + num(n.style("background-opacity")) + '"' +
        (bw ? ' stroke="' + n.style("border-color") + '" stroke-width="' + bw + '"' + dash(n.style("border-style")) : "") +
        ' opacity="' + num(n.style("opacity")) + '"/>');
      var size = num(n.style("font-size"));
      labels.push([p.x, p.y + r + 3 + size, size, clipText(n.data("label"), size, 140), "400"]);
    });
    labels.forEach(function (l) {
      var half = textWidth(String(l[3] || ""), l[2]) / 2;  // SVG text is not wrapped: widen the frame to fit it
      box.x1 = Math.min(box.x1, l[0] - half); box.x2 = Math.max(box.x2, l[0] + half);
      box.y1 = Math.min(box.y1, l[1] - l[2]); box.y2 = Math.max(box.y2, l[1] + l[2] / 3);
      out.push('<text x="' + num(l[0]) + '" y="' + num(l[1]) + '" font-size="' + l[2] + '" font-weight="' + l[4] +
        '" text-anchor="middle" fill="' + T.label + '" stroke="' + T.bg + '" stroke-width="3" paint-order="stroke">' + xml(l[3]) + '</text>');
    });
    var w = box.x2 - box.x1 + 2 * pad, h = box.y2 - box.y1 + 2 * pad;
    var svg = '<?xml version="1.0" encoding="UTF-8"?>\n' +
      '<svg xmlns="http://www.w3.org/2000/svg" width="' + num(w) + '" height="' + num(h) + '" viewBox="' +
      num(box.x1 - pad) + ' ' + num(box.y1 - pad) + ' ' + num(w) + ' ' + num(h) + '" font-family="system-ui, \'Noto Sans TC\', sans-serif">\n' +
      '<rect x="' + num(box.x1 - pad) + '" y="' + num(box.y1 - pad) + '" width="' + num(w) + '" height="' + num(h) + '" fill="' + T.bg + '"/>\n' +
      out.join("\n") + "\n</svg>\n";
    download(new Blob([svg], {type: "image/svg+xml"}), "svg");
  }
  function exportPng() {
    // The whole graph at twice the model scale, so entity and relationship labels are drawn too.
    download(cy.png({full: true, scale: 2, bg: T.bg, output: "blob", maxWidth: 8000, maxHeight: 8000}), "png");
  }
  document.getElementById("export-svg").addEventListener("click", exportSvg);
  document.getElementById("export-png").addEventListener("click", exportPng);

  // ---------- 小地圖 ----------
  var mini = document.getElementById("minimap"), ctx = mini.getContext("2d");
  var miniBox = null, pending = false;
  function drawMinimap() {
    pending = false;
    var W = mini.width, H = mini.height, eles = cy.elements(":visible");
    ctx.clearRect(0, 0, W, H);
    if (!eles.length) return;
    var bb = eles.boundingBox(), pad = 10;
    var scale = Math.min((W - 2 * pad) / Math.max(bb.w, 1), (H - 2 * pad) / Math.max(bb.h, 1));
    var ox = pad + ((W - 2 * pad) - bb.w * scale) / 2 - bb.x1 * scale;
    var oy = pad + ((H - 2 * pad) - bb.h * scale) / 2 - bb.y1 * scale;
    miniBox = {scale: scale, ox: ox, oy: oy};
    cy.nodes(":visible").forEach(function (node) {
      var b = node.boundingBox({includeLabels: false});
      ctx.globalAlpha = node.isParent() ? 0.15 : 0.9;
      ctx.fillStyle = node.data("color") || node.style("background-color") || "#64748b";
      if (node.isParent() || node.hasClass("report")) {
        ctx.fillRect(ox + b.x1 * scale, oy + b.y1 * scale, b.w * scale, b.h * scale);
      } else {
        ctx.beginPath();
        ctx.arc(ox + node.position("x") * scale, oy + node.position("y") * scale, Math.max(1.5, b.w * scale / 2), 0, 2 * Math.PI);
        ctx.fill();
      }
    });
    ctx.globalAlpha = 1;
    var ext = cy.extent();
    ctx.strokeStyle = T.accent; ctx.lineWidth = 2;
    ctx.strokeRect(ox + ext.x1 * scale, oy + ext.y1 * scale, ext.w * scale, ext.h * scale);
  }
  function scheduleMinimap() { if (!pending) { pending = true; requestAnimationFrame(drawMinimap); } }
  cy.on("viewport position", scheduleMinimap);
  var dragging = false;
  function panTo(event) {
    if (!miniBox) return;
    var rect = mini.getBoundingClientRect();
    var mx = ((event.clientX - rect.left) * mini.width / rect.width - miniBox.ox) / miniBox.scale;
    var my = ((event.clientY - rect.top) * mini.height / rect.height - miniBox.oy) / miniBox.scale;
    var zoom = cy.zoom();
    cy.pan({x: cy.width() / 2 - mx * zoom, y: cy.height() / 2 - my * zoom});
  }
  mini.addEventListener("mousedown", function (event) { dragging = true; panTo(event); });
  window.addEventListener("mousemove", function (event) { if (dragging) panTo(event); });
  window.addEventListener("mouseup", function () { dragging = false; });

  // Many reports make the whole map too small to read: start with the ones the answer rests on;
  // unticking the box shows them all.
  if (!isEntity && relatedCount && cy.nodes(".report").length > 30) {
    onlyBox.checked = true;
    applyFilter();
  } else {
    layout(cy.elements(), function () { fit(); drawMinimap(); });
  }
})();
</script>
</body></html>
"""
