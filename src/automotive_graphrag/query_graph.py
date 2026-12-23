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

TYPE_COLORS = (  # neon tones: the page is dark
    "#38bdf8", "#34d399", "#fbbf24", "#a78bfa", "#f472b6",
    "#22d3ee", "#a3e635", "#fb7185", "#818cf8", "#2dd4bf",
)
OTHER_TYPE_COLOR = "#64748b"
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
  window.addEventListener("message", (event) => {
    const data = event.data;
    if (!data || data.type !== "graph-evidence" || !/^E\d+$/.test(String(data.evidenceId || ""))) return;
    const frame = [...document.querySelectorAll('iframe[title="知識圖譜脈絡"]')]
      .find((item) => item.contentWindow === event.source);
    if (!frame) return;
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
        f'style="width:100%;height:{GRAPH_HEIGHT_PX}px;border:1px solid #1e293b;border-radius:12px;background:#0d1224">'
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
*{box-sizing:border-box}
html,body{margin:0;height:100%;overflow:hidden;font-family:system-ui,-apple-system,"Segoe UI","Noto Sans TC",sans-serif;color:#cbd5e1;background:#05060f}
body{display:flex;flex-direction:column}
#bar{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;padding:8px 12px;border-bottom:1px solid rgba(148,163,184,.2);background:rgba(8,10,30,.96);font-size:13px}
#bar input[type=search]{width:220px;padding:4px 8px;border:1px solid rgba(148,163,184,.35);border-radius:6px;background:rgba(15,23,60,.7);color:#e2e8f0;font-size:13px}
#bar input[type=search]::placeholder{color:#64748b}
#bar button,#bar select{padding:4px 10px;border:1px solid rgba(148,163,184,.35);border-radius:6px;background:rgba(15,23,60,.7);color:#e2e8f0;cursor:pointer;font-size:13px}
#bar button:hover{background:rgba(56,189,248,.18);border-color:#38bdf8}
#bar button.on{background:rgba(56,189,248,.28);border-color:#38bdf8;color:#fff;box-shadow:0 0 10px rgba(56,189,248,.5)}
#bar button:disabled,#bar select:disabled{opacity:.4;cursor:default}
#bar .sep{width:1px;height:20px;background:rgba(148,163,184,.25)}
#stats{color:#94a3b8;margin-left:auto}
#hint{padding:5px 12px;border-bottom:1px solid rgba(148,163,184,.15);background:rgba(15,23,60,.75);color:#94a3b8;font-size:12px}
#wrap{position:relative;flex:1 1 auto;min-height:0;background:#0d1224}
#cy{position:absolute;inset:0 300px 0 0;z-index:1}
#panel{z-index:5;position:absolute;top:0;right:0;bottom:0;width:300px;overflow:auto;padding:12px 14px;border-left:1px solid rgba(148,163,184,.22);background:rgba(10,14,40,.9);color:#cbd5e1;font-size:13px;line-height:1.55;backdrop-filter:blur(6px)}
#panel h3{margin:0 0 4px;font-size:15px;color:#f1f5f9}
#panel .tag{display:inline-block;margin:2px 4px 2px 0;padding:1px 7px;border-radius:999px;background:rgba(148,163,184,.16);color:#cbd5e1;font-size:12px}
#panel .tag.hot{background:rgba(251,113,133,.2);color:#fda4af}
#panel .tag.warm{background:rgba(251,191,36,.18);color:#fcd34d}
#panel .muted{color:#94a3b8}
#panel ul{margin:4px 0;padding-left:18px}
#panel .desc{white-space:pre-wrap}
#panel .note{margin:0 0 10px;padding:6px 10px;background:rgba(251,191,36,.1);border:1px solid rgba(251,191,36,.4);border-radius:8px;color:#fcd34d}
#panel button.act{display:block;margin:8px 0;padding:4px 10px;border:1px solid rgba(148,163,184,.4);border-radius:6px;background:rgba(15,23,60,.8);color:#e2e8f0;cursor:pointer;font-size:12px}
#panel button.act:hover{background:rgba(56,189,248,.2);border-color:#38bdf8}
#panel button.act.primary{background:linear-gradient(135deg,#0ea5e9,#6366f1);border-color:#38bdf8;color:#fff;box-shadow:0 0 12px rgba(56,189,248,.4)}
#minimap{z-index:10;position:absolute;left:12px;top:12px;width:180px;height:120px;background:rgba(8,10,30,.8);border:1px solid rgba(148,163,184,.3);border-radius:8px;cursor:crosshair}
#legend{z-index:10;position:absolute;left:12px;bottom:12px;max-width:50%;display:flex;flex-wrap:wrap;gap:4px 10px;padding:6px 10px;background:rgba(8,10,30,.78);border:1px solid rgba(148,163,184,.25);border-radius:8px;font-size:12px;color:#cbd5e1}
#legend span{display:inline-flex;align-items:center;gap:4px}
#legend i{display:inline-block;width:10px;height:10px;border-radius:50%}
#legend i.sq{border-radius:2px}
#legend span.filter{cursor:pointer;user-select:none}
#legend span.off{opacity:.35;text-decoration:line-through}
#tip{position:absolute;z-index:20;display:none;max-width:320px;padding:4px 8px;border-radius:6px;background:rgba(15,23,42,.95);border:1px solid rgba(56,189,248,.5);color:#fff;font-size:12px;line-height:1.4;pointer-events:none}
#error{display:none;padding:24px;color:#fda4af}
@keyframes ripple{from{transform:translate(-50%,-50%) scale(.2);opacity:.7}to{transform:translate(-50%,-50%) scale(1);opacity:0}}
.ripple{position:absolute;z-index:15;width:90px;height:90px;border-radius:50%;border:2px solid #38bdf8;background:rgba(56,189,248,.15);box-shadow:0 0 18px rgba(56,189,248,.6);pointer-events:none;animation:ripple .6s ease-out forwards}
.selbox{position:absolute;z-index:16;border:1.5px dashed #38bdf8;background:rgba(56,189,248,.12);pointer-events:none}
</style>
__SCRIPTS__
</head><body>
<div id="bar">
  <label><input type="checkbox" id="only-related"> 只看與回答相關</label>
  <input type="search" id="search" list="labels" placeholder="搜尋實體或社群，按 Enter 定位">
  <datalist id="labels"></datalist>
  <button id="fit" type="button">回到全圖</button>
  <button id="box-zoom" type="button" title="拖曳拉出一個框，放大那一塊（按住 Shift 再拖曳也可以）">框選放大</button>
  <span class="sep"></span>
  <label title="點選項目後，只留下它和附近的項目">聚焦範圍
    <select id="depth"><option value="1">1 層鄰居</option><option value="2">2 層鄰居</option><option value="3">3 層鄰居</option></select>
  </label>
  <button id="unfocus" type="button" disabled>取消聚焦</button>
  <span class="sep"></span>
  <button id="fullscreen" type="button" title="放大到整個畫面（Esc 離開）">全螢幕</button>
  <button id="export-svg" type="button" title="匯出目前顯示的圖（受「只看與回答相關」影響）">匯出 SVG</button>
  <button id="export-png" type="button" title="匯出目前顯示的圖（受「只看與回答相關」影響）">匯出 PNG</button>
  <span id="stats"></span>
</div>
<div id="hint">怎麼看：大圓點是主題群組（點一下展開成員），小圓點是項目；橘框是答案用到的，紅框是答案直接引用的，暗淡的是查到但沒用到。拖曳框選可放大一塊，滑鼠移過去會亮出相鄰項目。</div>
<div id="wrap">
  <div id="cy"></div>
  <div id="tip"></div>
  <aside id="panel"></aside>
  <canvas id="minimap" width="360" height="240"></canvas>
  <div id="legend"></div>
</div>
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

  var style = [
    {selector: "node", style: {"label": function (n) {
        var c = n.data("foldedCount");
        return n.data("label") + (c ? "\n＋" + c + " 個成員" : "");
      }, "font-size": function (n) { return entityFont(); }, "min-zoomed-font-size": 6,
      "color": "#e2e8f0", "text-outline-color": "#0d1224", "text-outline-width": 2.5, "text-wrap": "ellipsis", "text-max-width": 140}},
    {selector: "node.entity", style: {"width": "data(size)", "height": "data(size)", "background-color": "data(color)",
      "text-valign": "bottom", "text-margin-y": 4, "border-width": 0, "text-max-width": 150,
      "underlay-color": "data(color)", "underlay-opacity": 0.38, "underlay-padding": 7, "underlay-shape": "ellipse"}},
    {selector: "node.entity.unrelated", style: {"opacity": 0.5, "underlay-opacity": 0.14}},
    {selector: "node.entity.outside", style: {"background-opacity": 0.4, "border-width": 1, "border-style": "dashed", "border-color": "#94a3b8"}},
    {selector: "node.entity.related", style: {"border-width": 2.5, "border-color": "#fbbf24", "underlay-opacity": 0.5}},
    {selector: "node.entity.cited", style: {"border-width": 4, "border-color": "#fb7185", "underlay-color": "#fb7185", "underlay-opacity": 0.6, "underlay-padding": 10}},
    {selector: "node.report", style: {"shape": "ellipse", "width": "data(size)", "height": "data(size)",
      "background-color": "#1e293b", "background-opacity": 0.92, "text-valign": "center", "text-wrap": "wrap",
      "text-max-width": function (n) { return Math.round(n.data("size") * 0.72); }, "font-size": function (n) { return reportFont(); },
      "color": "#cbd5e1", "min-zoomed-font-size": 5, "border-width": 1.5, "border-color": "#64748b",
      "underlay-color": "#64748b", "underlay-opacity": 0.18, "underlay-padding": 6, "underlay-shape": "ellipse"}},
    {selector: "node.report.related", style: {"background-color": "#3b2a08", "border-width": 3, "border-color": "#fbbf24",
      "underlay-color": "#fbbf24", "underlay-opacity": 0.35}},
    {selector: "node.report.primer", style: {"border-width": 3, "border-style": "double", "border-color": "#60a5fa"}},
    {selector: "node.report.cited", style: {"background-color": "#4c0f1f", "border-width": 4, "border-color": "#fb7185",
      "underlay-color": "#fb7185", "underlay-opacity": 0.45}},
    {selector: "node.report.expandable", style: {"border-style": "dashed", "border-color": "#38bdf8", "color": "#e0f2fe",
      "underlay-color": "#38bdf8", "underlay-opacity": 0.3}},
    {selector: "node.region, :parent", style: {"shape": "round-rectangle", "background-color": "#38bdf8",
      "background-opacity": 0.05, "border-width": 1.5, "border-style": "dashed", "border-color": "#38bdf8", "border-opacity": 0.55,
      "text-valign": "top", "text-halign": "center", "text-wrap": "wrap", "font-size": function (n) { return regionFont(); },
      "font-weight": 600, "min-zoomed-font-size": 5, "color": "#bae6fd", "padding": 20, "text-max-width": 360,
      "underlay-opacity": 0}},
    {selector: "node.region.related", style: {"border-style": "solid", "border-width": 2.5, "border-color": "#fbbf24", "border-opacity": 0.9,
      "background-color": "#fbbf24", "background-opacity": 0.08, "color": "#fde68a"}},
    {selector: "node.region.cited", style: {"border-style": "solid", "border-width": 3, "border-color": "#fb7185", "border-opacity": 1,
      "background-color": "#fb7185", "background-opacity": 0.1, "color": "#fecdd3"}},
    {selector: "node.region.empty", style: {"width": 120, "height": 50, "text-valign": "center", "font-size": 12}},
    {selector: "edge", style: {"width": "data(width)", "line-color": "#94a3b8", "curve-style": "bezier", "opacity": 0.5,
      "label": "data(label)", "font-size": 6, "min-zoomed-font-size": 8, "text-rotation": "autorotate",
      "color": "#94a3b8", "text-background-color": "#0d1224", "text-background-opacity": 0.8, "text-background-padding": 1}},
    {selector: "edge.unrelated", style: {"opacity": 0.3}},
    {selector: "edge.related", style: {"line-color": "#fbbf24", "opacity": 0.9}},
    {selector: "edge.cited", style: {"line-color": "#fb7185", "opacity": 1}},
    {selector: ".hidden", style: {"display": "none"}},
    {selector: ".dim", style: {"opacity": 0.06, "events": "no"}},
    {selector: ".faded", style: {"opacity": 0.12}},
    {selector: ":selected", style: {"overlay-color": "#38bdf8", "overlay-opacity": 0.22, "overlay-padding": 8}},
    {selector: ".focus", style: {"overlay-color": "#38bdf8", "overlay-opacity": 0.15, "overlay-padding": 4}}
  ];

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
  var cy = cytoscape({container: document.getElementById("cy"), elements: initial, style: style,
    minZoom: 0.05, maxZoom: 4, boxSelectionEnabled: false});
  var lastBucket = 0;
  cy.on("zoom", function () {
    zoomNow = cy.zoom();
    var bucket = Math.round(Math.log(zoomNow) / Math.log(1.25));
    if (bucket !== lastBucket) { lastBucket = bucket; cy.style().update(); }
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
  var MAX_FIT_ZOOM = 1.4;
  var userMoved = false;
  function fit(eles) {
    eles = eles || cy.elements(":visible");
    userMoved = false;
    updateBounds();
    cy.fit(eles, 72);
    // A few nodes would otherwise fill the frame at maximum zoom.
    if (cy.zoom() > MAX_FIT_ZOOM) { cy.zoom(MAX_FIT_ZOOM); cy.center(eles); }
    clampView();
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

  // ---------- 統計 ----------
  var parts = [];
  if (isEntity) {
    parts.push("實體 " + stats.entities + "（與回答相關 " + stats.related_entities + "）");
    parts.push("關係 " + stats.relationships + "（相關 " + stats.related_relationships + "）");
    parts.push("社群報告 " + stats.regions + "（引用 " + stats.cited_reports + "）");
  } else {
    parts.push("社群報告 " + stats.reports + "（回答引用 " + stats.cited_reports + "，與回答相關 " + stats.related_reports + "）");
    if (stats.entities) parts.push("成員實體 " + stats.entities + "、關係 " + stats.relationships + "（透過報告間接使用）");
  }
  if (stats.folded_entities) parts.push("另有 " + stats.folded_entities + " 個成員收合中（點虛線大圓點展開）");
  if (graph.truncated) parts.push("已截斷 " + graph.truncated + " 個");
  document.getElementById("stats").textContent = parts.join("｜");

  // ---------- 圖例 ----------
  var legend = document.getElementById("legend");
  function legendItem(color, text, ring, type) {
    var span = document.createElement("span"), dot = document.createElement("i");
    dot.style.background = ring ? "transparent" : color;
    if (!ring) dot.style.boxShadow = "0 0 6px " + color;
    if (ring) dot.style.border = "2.5px solid " + color;
    span.appendChild(dot); span.appendChild(document.createTextNode(text)); legend.appendChild(span);
    if (type != null) {
      // Click a type to hide or show every entity of it (display only: nothing is re-laid out).
      span.className = "filter"; span.title = "點一下隱藏／顯示這個類型";
      span.addEventListener("click", function () {
        var off = span.classList.toggle("off");
        cy.nodes(".entity").filter(function (n) { return n.data("type") === type; }).toggleClass("hidden", off);
        drawMinimap();
      });
    }
  }
  (graph.legend || []).forEach(function (item) { legendItem(item.color, item.label, false, item.label); });
  (function () {
    var square = document.createElement("span"), mark = document.createElement("i");
    mark.style.background = "#1e293b"; mark.style.border = "1.5px dashed #38bdf8";
    square.appendChild(mark); square.appendChild(document.createTextNode("大圓點＝主題群組，點一下展開"));
    legend.appendChild(square);
  })();
  legendItem("#64748b", "暗淡＝查到但答案沒用到");
  legendItem("#dc2626", "回答直接引用", true);
  if (isEntity) legendItem("#f59e0b", "出處段落被回答引用", true);
  else legendItem("#f59e0b", "含有回答引用段落中的實體", true);
  if (graph.method === "drift") legendItem("#1e3a8a", "起手報告", true);

  // ---------- 詳情側欄 ----------
  var panel = document.getElementById("panel");
  function el(tag, text, cls) { var node = document.createElement(tag); if (text != null) node.textContent = text; if (cls) node.className = cls; return node; }
  function tag(text, cls) { return el("span", text, "tag" + (cls ? " " + cls : "")); }
  function intro() {
    panel.innerHTML = "";
    if (graph.message) panel.appendChild(el("p", graph.message, "note"));
    var intros = {
      entity: "大方框是主題群組（社群報告），圓點是零件、故障碼等項目，連線是它們之間的關係。紅框是答案直接引用的；橘框是答案引用的手冊段落有提到它；淡色的只是一起查到、答案沒用到。圓點越大代表和越多項目有關。",
      global: "Global 只讀各主題群組的摘要。圓點越大代表這個群組越重要。紅框是答案引用的群組，橘框是含有答案所引用段落中項目的群組；群組裡的圓點是這個主題的主要項目，模型是透過群組摘要間接用到它們。",
      drift: "DRIFT 會先挑幾個和問題最像的主題群組（深藍雙線框）起手，再追問細節。紅框是答案引用的群組，橘框是含有答案所引用段落中項目的群組。虛線的大圓點裡還有成員，直接點一下就會展開；展開後可在右側按「收合成員」收起來。"
    };
    panel.appendChild(el("h3", isEntity ? "這次回答用到的圖譜" : "這次回答用到的社群報告"));
    panel.appendChild(el("p", isEntity ? intros.entity : (intros[graph.method] || intros.global), "muted"));
    panel.appendChild(el("p", "滾輪縮放、拖曳平移；點一個項目看詳情，再按「只看它和鄰居」可以聚焦；拖曳「框選放大」可以放大一塊；點下方圖例的類型可以隱藏或顯示。", "muted"));
  }
  function action(text, handler, primary) {
    var b = el("button", text, "act" + (primary ? " primary" : "")); b.type = "button"; b.addEventListener("click", handler); return b;
  }
  function evidenceId(label) { var m = /^(E\d+)\s/.exec(label); return m ? m[1] : ""; }
  function show(ele) {
    var d = ele.data();
    panel.innerHTML = "";
    if (d.kind === "entity") {
      panel.appendChild(el("h3", d.label));
      var tags = el("div");
      tags.appendChild(tag(d.type));
      tags.appendChild(tag("連線數 " + d.degree));
      if (d.cited) tags.appendChild(tag("回答引用 Entities (" + d.hrid + ")", "hot"));
      else if (d.related) tags.appendChild(tag("出處段落被回答引用", "warm"));
      if (d.indirect) tags.appendChild(tag("社群成員，透過報告間接使用"));
      else if (!d.in_context) tags.appendChild(tag("不在 context，僅為關係端點"));
      panel.appendChild(tags);
      if (ele.parent().length) panel.appendChild(el("p", "所屬社群：" + ele.parent().data("label"), "muted"));
      if (d.description) panel.appendChild(el("p", d.description, "desc"));
      panel.appendChild(el("strong", "本次檢索到的出處"));
      if (d.pages && d.pages.length) {
        var list = el("ul");
        d.pages.forEach(function (page) {
          var item = el("li", page + " "), id = evidenceId(page);
          if (id && window.parent !== window) {
            item.appendChild(action("查看原文", function () { window.parent.postMessage({type: "graph-evidence", evidenceId: id}, "*"); }));
          }
          list.appendChild(item);
        });
        if (d.page_count > d.pages.length) list.appendChild(el("li", "另有 " + (d.page_count - d.pages.length) + " 筆"));
        panel.appendChild(list);
      } else {
        panel.appendChild(el("p", "這個實體的出處段落都不在本次 Evidence 中。", "muted"));
      }
      panel.appendChild(action("只看它和鄰居", function () { focusOn(ele); }, true));
      var neighbors = ele.connectedEdges(":visible");
      if (neighbors.length) {
        panel.appendChild(el("strong", "關係（" + neighbors.length + "）"));
        var rel = el("ul");
        neighbors.slice(0, 15).forEach(function (edge) {
          var other = edge.source().id() === ele.id() ? edge.target() : edge.source();
          rel.appendChild(el("li", other.data("label") + "：" + edge.data("label")));
        });
        panel.appendChild(rel);
      }
    } else if (d.kind === "relationship") {
      panel.appendChild(el("h3", d.source_label + " → " + d.target_label));
      var rtags = el("div");
      rtags.appendChild(tag("權重 " + d.weight));
      if (d.cited) rtags.appendChild(tag("回答引用 Relationships (" + d.hrid + ")", "hot"));
      else if (d.related) rtags.appendChild(tag("出處段落被回答引用", "warm"));
      panel.appendChild(rtags);
      panel.appendChild(el("p", d.description, "desc"));
      panel.appendChild(action("只看這條關係的兩端", function () { focusOn(ele.connectedNodes()); }, true));
    } else {
      panel.appendChild(el("h3", d.label));
      var ctags = el("div");
      ctags.appendChild(tag("社群 " + d.community));
      ctags.appendChild(tag("層級 " + d.level));
      if (d.rank) ctags.appendChild(tag("rank " + d.rank));
      if (d.stage) ctags.appendChild(tag(d.stage));
      if (d.cited) ctags.appendChild(tag("回答引用 Reports (" + d.community + ")", "hot"));
      else if (d.related) ctags.appendChild(tag("含有回答引用段落中的實體", "warm"));
      panel.appendChild(ctags);
      if (d.kind === "region") panel.appendChild(el("p", "本圖中的成員實體：" + (d.member_count || 0), "muted"));
      if (foldedNodes[d.id] && foldedNodes[d.id].length) {
        panel.appendChild(action("展開成員（" + foldedNodes[d.id].length + "）", function () { expand(ele); }, true));
      } else if (ele.isParent() && ele.children(".entity.indirect").length) {
        panel.appendChild(action("收合成員", function () { collapse(ele); }));
      }
      panel.appendChild(action("只看它和鄰居", function () { focusOn(ele); }, !foldedNodes[d.id]));
      if (d.summary) panel.appendChild(el("p", d.summary, "desc"));
    }
  }
  intro();
  cy.on("tap", "node, edge", function (event) { show(event.target); });
  cy.on("tap", function (event) { if (event.target === cy) { intro(); cy.elements().unselect(); } });

  // ---------- 聚焦、懸停高亮、提示 ----------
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
  function focusOn(eles) {
    focusRoot = eles;
    cy.elements().removeClass("dim faded");
    var set = neighborhood(eles, parseInt(depthSel.value, 10) || 1);
    cy.elements().not(set).addClass("dim");
    unfocusBtn.disabled = false;
    cy.animate({fit: {eles: set.nodes(), padding: 60}, duration: 350});
    if (cy.zoom() > MAX_FIT_ZOOM) cy.zoom(MAX_FIT_ZOOM);
    userMoved = true;
  }
  function unfocus() {
    focusRoot = null; unfocusBtn.disabled = true;
    cy.elements().removeClass("dim faded");
    fit(); drawMinimap();
  }
  unfocusBtn.addEventListener("click", unfocus);
  depthSel.addEventListener("change", function () { if (focusRoot) focusOn(focusRoot); });

  var tip = document.getElementById("tip");
  cy.on("mouseover", "node, edge", function (event) {
    var ele = event.target, d = ele.data();
    if (ele.isNode() && !ele.isParent() && !focusRoot) {
      var nb = ele.closedNeighborhood().union(ele.ancestors());
      cy.elements().not(nb).addClass("faded");
    }
    var text = d.kind === "relationship" ? d.source_label + " → " + d.target_label : d.label;
    if (d.type) text += "（" + d.type + "）";
    if (d.foldedCount) text += "｜點一下可展開 " + d.foldedCount + " 個成員";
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
  cy.on("tap", "node", function (event) {
    var node = event.target;
    if (foldedNodes[node.id()] && foldedNodes[node.id()].length) { expand(node); return; }  // a square opens on click
    if (focusRoot) return;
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
  var driftNodes = null, driftStart = performance.now(), lastDrift = 0, dragging2 = false;
  cy.on("grab", function () { dragging2 = true; }); cy.on("free", function () { dragging2 = false; });
  function drift(now) {
    requestAnimationFrame(drift);
    if (reduceMotion || document.hidden || dragging2 || focusRoot || now - lastDrift < 40) return;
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

  // ---------- 框選放大 ----------
  var boxMode = false, boxBtn = document.getElementById("box-zoom"), boxEl = null, boxStart = null;
  function setBox(on) { boxMode = on; boxBtn.classList.toggle("on", on); cyBox.style.cursor = on ? "crosshair" : ""; }
  boxBtn.addEventListener("click", function () { setBox(!boxMode); });
  window.addEventListener("keydown", function (event) { if (event.key === "Escape" && boxMode) setBox(false); });
  function boxRect(event) {
    var r = cyBox.getBoundingClientRect(), x = event.clientX - r.left, y = event.clientY - r.top;
    var x1 = Math.max(0, Math.min(boxStart.x, x)), y1 = Math.max(0, Math.min(boxStart.y, y));
    return {x: x1, y: y1, w: Math.min(r.width, Math.max(boxStart.x, x)) - x1, h: Math.min(r.height, Math.max(boxStart.y, y)) - y1};
  }
  function drawBox(event) {
    var b = boxRect(event);
    boxEl.style.left = b.x + "px"; boxEl.style.top = b.y + "px"; boxEl.style.width = b.w + "px"; boxEl.style.height = b.h + "px";
  }
  // Capture phase: the drag belongs to the box, so Cytoscape must not also pan or grab.
  cyBox.addEventListener("mousedown", function (event) {
    if (event.button !== 0 || !(boxMode || event.shiftKey)) return;
    event.stopPropagation(); event.preventDefault();
    var r = cyBox.getBoundingClientRect();
    boxStart = {x: event.clientX - r.left, y: event.clientY - r.top};
    boxEl = document.createElement("div"); boxEl.className = "selbox";
    cyBox.parentNode.appendChild(boxEl); drawBox(event);
  }, true);
  window.addEventListener("mousemove", function (event) { if (boxStart) drawBox(event); });
  window.addEventListener("mouseup", function (event) {
    if (!boxStart) return;
    var b = boxRect(event); boxStart = null; boxEl.remove(); boxEl = null;
    setBox(false);
    if (b.w < 14 || b.h < 14) return;
    var z = cy.zoom(), p = cy.pan();
    var target = Math.min(cy.maxZoom(), z * Math.min(cy.width() / b.w, cy.height() / b.h) * 0.92);
    var mx = (b.x + b.w / 2 - p.x) / z, my = (b.y + b.h / 2 - p.y) / z;
    userMoved = true;
    cy.animate({zoom: target, pan: {x: cy.width() / 2 - mx * target, y: cy.height() / 2 - my * target}},
      {duration: reduceMotion ? 0 : 500, easing: "ease-in-out-cubic"});
  });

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
  if (!(window.frameElement && window.frameElement.requestFullscreen)) fsBtn.style.display = "none";
  fsBtn.addEventListener("click", function () {
    var host = window.parent.document;
    if (host.fullscreenElement) host.exitFullscreen(); else window.frameElement.requestFullscreen();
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
        '" text-anchor="middle" fill="#e2e8f0" stroke="#0d1224" stroke-width="3" paint-order="stroke">' + xml(l[3]) + '</text>');
    });
    var w = box.x2 - box.x1 + 2 * pad, h = box.y2 - box.y1 + 2 * pad;
    var svg = '<?xml version="1.0" encoding="UTF-8"?>\n' +
      '<svg xmlns="http://www.w3.org/2000/svg" width="' + num(w) + '" height="' + num(h) + '" viewBox="' +
      num(box.x1 - pad) + ' ' + num(box.y1 - pad) + ' ' + num(w) + ' ' + num(h) + '" font-family="system-ui, \'Noto Sans TC\', sans-serif">\n' +
      '<rect x="' + num(box.x1 - pad) + '" y="' + num(box.y1 - pad) + '" width="' + num(w) + '" height="' + num(h) + '" fill="#0d1224"/>\n' +
      out.join("\n") + "\n</svg>\n";
    download(new Blob([svg], {type: "image/svg+xml"}), "svg");
  }
  function exportPng() {
    // The whole graph at twice the model scale, so entity and relationship labels are drawn too.
    download(cy.png({full: true, scale: 2, bg: "#0d1224", output: "blob", maxWidth: 8000, maxHeight: 8000}), "png");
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
    ctx.strokeStyle = "#38bdf8"; ctx.lineWidth = 2;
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
