"""Vision-model transcription of PDF pages for preprocessing.

Pages are rendered to PNG and sent to an OpenAI-compatible Chat Completions
endpoint, which returns the page text with tables as Markdown and figures
described in words, so GraphRAG can index content that the text layer misses.
"""

from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

import pymupdf

from .connections import REASONING_EFFORT_OPTIONS, extract_json_object, llm_request_headers
from .llm_usage import usage_tokens
from .projects import ProjectError


# Each request carries a full-page PNG of several MB; fewer parallel uploads
# keep a Cloudflare Tunnel in front of the LLM gateway from dropping.
DEFAULT_VISION_CONCURRENCY = 4
RENDER_SCALE = 2.0
REQUEST_TIMEOUT_SECONDS = 180
# Backoff 2+4+8+16 s gives a reconnecting tunnel about 30 s to recover.
MAX_RETRIES = 4
RETRY_BASE_DELAY_SECONDS = 2.0
# HTTP errors that fail identically on every page (bad key, no access, unknown
# model); stop sending requests instead of retrying each page.
ABORT_HTTP_CODES = {401, 403, 404}
# Transient gateway errors, including Cloudflare's 52x origin errors and 530
# (e.g. error 1033: no healthy cloudflared connection for the tunnel).
RETRY_HTTP_CODES = {429, 500, 502, 503, 504, 520, 521, 522, 523, 524, 530}

# Which pages are sent to the vision model: every page, or only pages with a
# detected figure/table, only tables, or only diagrams (images and vector
# illustrations). Pages without a text layer, such as scans, are always sent.
SCOPE_ALL = "all"
SCOPE_FIGURES = "figures"
SCOPE_TABLES = "tables"
SCOPE_DIAGRAMS = "diagrams"
VISION_SCOPES = (SCOPE_FIGURES, SCOPE_TABLES, SCOPE_DIAGRAMS, SCOPE_ALL)
DEFAULT_VISION_SCOPE = SCOPE_FIGURES
VISION_REASONING_EFFORT_OPTIONS = ("none", *REASONING_EFFORT_OPTIONS)
FIGURE_KINDS = ("table", "image", "drawing")
DIAGRAM_KINDS = ("image", "drawing")
SCOPE_KINDS: dict[str, tuple[str, ...]] = {
    SCOPE_ALL: FIGURE_KINDS,
    SCOPE_FIGURES: FIGURE_KINDS,
    SCOPE_TABLES: ("table",),
    SCOPE_DIAGRAMS: DIAGRAM_KINDS,
}

SYSTEM_PROMPT = """You are an expert assistant for transcribing technical document pages. Convert the supplied page image into a JSON object with page_number and content fields.
Follow these rules strictly:
1. Transcribe all visible text completely, in its original language and script, without translating, summarizing, or omitting anything, except the page furniture listed in rule 2.
2. Do not transcribe page numbers (for example "12", "- 12 -", "Page 12", "第 12 頁", or "12 / 300"), or running headers and footers repeated on every page, such as the document title, chapter name, or copyright line printed at the top or bottom edge of the page. Numbers that belong to the content, such as step numbers, callout numbers, part numbers, and values in tables, must still be transcribed.
3. Convert every table, including specification tables, into Markdown table syntax.
4. For each diagram, figure, photo, exploded view, wiring diagram, flowchart, or screen illustration, write a description in the same language as the page text. State what the figure shows and which view it is (for example front, back, side, top, bottom, or screen), then go through its labeled components, callouts, or steps one by one, copying every label exactly as printed; never translate a label. For every labeled component, state where it is on the object: its position (top, bottom, left, right, center, corner, edge, front or back face) and its position relative to nearby labeled components (above, below, beside, between, next to). For a flowchart or sequence of steps, state the order and the connections between them. Do not invent labels that are not visible, and do not guess positions that the figure does not show.
5. For diagrams showing a spatial layout, measurements, or calibration setup, identify the object's coordinate frame from the labels and directions in the figure. Do not treat the page's or image's left, right, top, or bottom as the object's left, right, front, or rear. Distinguish front/rear from left/right, preserve each measurement's labeled endpoints and direction, and describe positions relative to the object and to other labeled points. Do not infer a direction or relationship from visual alignment alone; if the figure does not make it clear, state that it is unclear.
6. For component-location diagrams with numbered or lettered callouts, match each marker to the legend entry with the same label. Preserve view and removal qualifiers from the legend, and describe a component by its identified vehicle assembly and stated view rather than guessing from nearby controls or its apparent position in the illustration. If the marker-to-component mapping is unclear, say so.
7. Copy measurements and units exactly as printed. If a value and its parenthetical unit conversion appear inconsistent, transcribe both as shown and explicitly flag the apparent inconsistency; do not silently correct, swap, or reassign either value.
8. Add content items in visual top-to-bottom order. Each item must have a type of text, table, or diagram and a string data field.
9. Return exactly one valid JSON object and no Markdown fences or explanation.
10. An arrow glyph printed as an icon inside a sentence or legend (for example "in direction shown (←)", "Remove bolts (←)", or "⇦ : Front") only names which arrow style in the figure is meant. Manuals print this icon pointing the same way everywhere, so it says nothing about the real direction. Transcribe the icon as [filled arrow], [outlined arrow], or a similar bracketed style name that contains no direction word (not "left-pointing arrow"), never as a directional character. State the direction of each arrow in a figure only from where its arrowhead points in that figure (for example right, down, upper left, or inward toward the part), and check every arrow separately. When a legend says an arrow means the front (or another side) of the vehicle or engine, that side is where the matching arrow points in the figure, not where the legend icon points. Keep arrow characters that show a sequence or path between items, such as "A → B"."""

# Characters that differ between Traditional and Simplified Chinese, in pairs.
_TRADITIONAL_CHARS = set("這個們來時為說國後發會對過還沒樣經開關門問間見話讓認請設車機長東書業電動網線圖頁點擊選單裝")
_SIMPLIFIED_CHARS = set("这个们来时为说国后发会对过还没样经开关门问间见话让认请设车机长东书业电动网线图页点击选单装")

# Vector paths closer than this many points belong to the same illustration.
# PDF generators often split one vector illustration into many nearby paths.
FIGURE_CLUSTER_TOLERANCE = 24.0
FIGURE_MIN_SIZE = 18.0
# Unlike vector paths, a raster image is a direct figure signal. Keep small
# icons and page artifacts out while admitting compact embedded illustrations.
IMAGE_MIN_PAGE_AREA_RATIO = 0.001
# Small vector marks flush to the paper edge are usually chapter tabs, crop
# marks, or page furniture rather than illustrations.
EDGE_DECORATION_MAX_PAGE_AREA_RATIO = 0.01
PAGE_EDGE_TOLERANCE = 1.0
# A table must have ruled top and bottom edges covering this share of its width;
# callout leader lines around an illustration are often mistaken for a grid.
TABLE_BORDER_COVERAGE = 0.9
TABLE_BORDER_TOLERANCE = 2.0
# Horizontal rules at least this share of the page width can bound an open-sided table.
TABLE_RULE_MIN_WIDTH = 0.3
# Requests per page when the reply stops inside a quotation.
TRUNCATION_ATTEMPTS = 2


@dataclass(frozen=True, slots=True)
class VisionSettings:
    model: str
    scope: str = DEFAULT_VISION_SCOPE
    api_base_url: str = ""
    api_key: str = ""
    max_workers: int = DEFAULT_VISION_CONCURRENCY
    # None means the model does not accept reasoning_effort at all.
    reasoning_effort: str | None = "none"

    def __post_init__(self) -> None:
        if not self.model:
            raise ProjectError("Vision 模型為必填")
        if self.scope not in VISION_SCOPES:
            raise ProjectError(f"不支援的 Vision 解析範圍：{self.scope}")
        if self.max_workers < 1:
            raise ProjectError("Vision 並行數必須大於 0")
        if self.reasoning_effort is not None and self.reasoning_effort not in VISION_REASONING_EFFORT_OPTIONS:
            raise ProjectError("不支援的 Vision 推理深度")


class PageTranscription(str):
    """A transcribed page's text that also carries the API's token usage, if it reported one."""

    usage: Mapping[str, Any] | None

    def __new__(cls, text: str, usage: Mapping[str, Any] | None = None) -> "PageTranscription":
        value = super().__new__(cls, text)
        value.usage = usage
        return value


def transcription_tokens(text: str) -> tuple[int | None, int | None]:
    """Prompt and completion tokens of one page analysis; None when no usage was reported."""
    return usage_tokens(getattr(text, "usage", None))


class VisionAbort(Exception):
    """A vision error that will repeat on every page, so the run stops calling the API."""


# Called with (PNG Base64, 1-based page number, document language, settings); returns page text.
PageAnalyzer = Callable[[str, int, "str | None", VisionSettings], str]


def render_page(
    page: pymupdf.Page, clip: pymupdf.Rect | None = None, scale: float = RENDER_SCALE, rotate: int = 0,
) -> str:
    """Render a page, or the clipped body area, as a Base64-encoded PNG.

    `rotate` turns the image clockwise by that many degrees; `clip` stays in page coordinates.
    """
    pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale).prerotate(rotate), clip=clip, alpha=False)
    return base64.b64encode(pixmap.tobytes("png")).decode("ascii")


def detect_document_language(texts: Iterable[str]) -> str | None:
    """Guess the main language of a document from its PDF text layer.

    Pages that hold only figure labels give the vision model too little text
    to tell Traditional Chinese from Japanese or Simplified Chinese, so the
    document-wide language is stated in the prompt instead.
    """
    kana = hangul = han = latin = traditional = simplified = 0
    for text in texts:
        for char in text:
            if "぀" <= char <= "ヿ":
                kana += 1
            elif "가" <= char <= "힣":
                hangul += 1
            elif "一" <= char <= "鿿":
                han += 1
                traditional += char in _TRADITIONAL_CHARS
                simplified += char in _SIMPLIFIED_CHARS
            elif char.isascii() and char.isalpha():
                latin += 1
    if hangul > max(han, latin) * 0.5 and hangul >= 20:
        return "Korean"
    if kana >= 20 and kana > han * 0.1:
        return "Japanese"
    if han >= 20 and han * 3 >= latin:
        if traditional > simplified:
            return "Traditional Chinese"
        if simplified > traditional:
            return "Simplified Chinese"
        return None
    if latin >= 100 and not (han or kana or hangul):
        return "English"
    return None


def system_prompt(language: str | None = None) -> str:
    if not language:
        return SYSTEM_PROMPT
    return (
        f"{SYSTEM_PROMPT}\n11. This document is written in {language}. Write every diagram "
        f"description in {language}, even when the page contains only figure labels; "
        "never switch to another language or script."
    )


def analyze_page(image_base64: str, page_number: int, language: str | None, settings: VisionSettings) -> str:
    """Send one rendered page to the vision model and return its serialized text."""
    payload: dict[str, Any] = {
        "model": settings.model,
        "messages": [
            {"role": "system", "content": system_prompt(language)},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"Analyze page {page_number}."},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}},
                ],
            },
        ],
        "response_format": {"type": "json_object"},
        # Transcription rarely benefits from reasoning; reasoning requests only
        # accept temperature when the effort is none.
    }
    if settings.reasoning_effort is not None:
        payload["reasoning_effort"] = settings.reasoning_effort
    if settings.reasoning_effort in {None, "none"}:
        payload["temperature"] = 0
    url = f"{settings.api_base_url.rstrip('/')}/chat/completions"
    usages: list[Mapping[str, Any]] = []
    for _ in range(TRUNCATION_ATTEMPTS):
        response = _post_json(url, payload, settings.api_key)
        if isinstance(response, dict) and isinstance(response.get("usage"), Mapping):
            usages.append(response["usage"])
        result = _page_result(response, page_number)
        if not any(ends_in_open_quote(item["data"]) for item in result["content"]):
            return PageTranscription(serialize_result(result), _total_usage(usages))
    raise ValueError("Vision 轉寫停在未結束的引號，後面的內容可能遺失")


def ends_in_open_quote(text: str) -> bool:
    """Whether the text stops inside a quotation, as when an unescaped quote ended the JSON string (B-23).

    The figure text ``Perform the "System Diagnosis"`` was transcribed as ``“Perform the``: valid
    JSON without the rest of the flowchart. Only a word at the very end counts; a sentence mark or
    a closing bracket after the last quote means the item was finished.
    """
    text = text.rstrip()
    return bool(text) and text[-1].isalnum() and text.rfind("“") > text.rfind("”")


def _total_usage(usages: list[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """Token usage of all requests sent for a page."""
    if len(usages) < 2:
        return usages[0] if usages else None
    return {
        field: sum(int(usage.get(field) or 0) for usage in usages)
        for field in ("prompt_tokens", "completion_tokens", "total_tokens")
    }


def _page_result(response: Any, page_number: int) -> dict[str, Any]:
    try:
        choice = response["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("Vision API 回傳缺少 choices/message/content") from exc
    # A cut-off reply is invalid JSON; name the cause instead of a parse error.
    finish_reason = choice.get("finish_reason")
    if finish_reason == "content_filter":
        raise ValueError("Vision 模型輸出被內容過濾器截斷（finish_reason=content_filter）")
    if finish_reason == "length":
        raise ValueError("Vision 模型輸出超過長度上限而被截斷（finish_reason=length）")
    result = extract_json_object(content, required_key="content") if isinstance(content, str) else None
    if result is None:
        raise ValueError("Vision 模型回傳的不是有效 JSON")
    return validate_result(result, page_number)


def _post_json(url: str, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = llm_request_headers(api_key)
    for attempt in range(MAX_RETRIES + 1):
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            message = f"Vision API 回傳 HTTP {exc.code}：{detail}"
            if exc.code in ABORT_HTTP_CODES:
                raise VisionAbort(message) from exc
            if exc.code not in RETRY_HTTP_CODES or attempt == MAX_RETRIES:
                raise ValueError(message) from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if attempt == MAX_RETRIES:
                raise ValueError(f"無法連線至 Vision API：{exc}") from exc
        time.sleep(RETRY_BASE_DELAY_SECONDS * 2**attempt)
    raise AssertionError("unreachable")


def validate_result(value: Any, page_number: int) -> dict[str, Any]:
    if not isinstance(value, dict) or not isinstance(value.get("content"), list):
        raise ValueError("Vision 模型回傳的 JSON 缺少 content 陣列")
    if value.get("page_number") not in (None, page_number):
        raise ValueError("Vision 模型回傳的頁碼不正確")
    validated: list[dict[str, str]] = []
    for item in value["content"]:
        if (
            not isinstance(item, dict)
            or item.get("type") not in {"text", "table", "diagram"}
            or not isinstance(item.get("data"), str)
        ):
            raise ValueError("Vision 模型回傳的 content 項目格式不正確")
        validated.append({"type": item["type"], "data": item["data"]})
    return {"page_number": page_number, "content": validated}


def serialize_result(result: dict[str, Any]) -> str:
    """Join content items, separating tables from neighbouring items with a blank line."""
    blocks = [(item["type"], item["data"].strip()) for item in result["content"] if item["data"].strip()]
    serialized: list[str] = []
    for index, (item_type, data) in enumerate(blocks):
        if index:
            serialized.append("\n\n" if "table" in {blocks[index - 1][0], item_type} else "\n")
        serialized.append(data)
    return "".join(serialized)


def page_needs_vision(page: pymupdf.Page, scope: str, text: str, body: pymupdf.Rect | None = None) -> bool:
    """Whether a page goes to the vision model under ``scope``.

    Pages without a text layer always do. Detection errors count as a figure so
    the page is still transcribed. ``find_tables()`` is by far the slowest
    check, so it only runs on pages without images or vector illustrations.
    """
    if scope == SCOPE_ALL or not text:
        return True
    kinds = SCOPE_KINDS[scope]
    diagram_kinds = tuple(kind for kind in DIAGRAM_KINDS if kind in kinds)
    try:
        return bool(
            (diagram_kinds and _figure_candidates(page, diagram_kinds, body))
            or ("table" in kinds and _figure_candidates(page, ("table",), body))
        )
    except Exception:
        return True


def _figure_candidates(
    page: pymupdf.Page, kinds: tuple[str, ...], body: pymupdf.Rect | None = None,
) -> list[tuple[str, pymupdf.Rect]]:
    page_rect = page.rect
    body = body or page_rect
    found: dict[str, list[pymupdf.Rect]] = {}
    drawings = page.get_drawings() if {"table", "drawing"} & set(kinds) else []
    if "table" in kinds:
        segments = _horizontal_segments(drawings)
        tables = page.find_tables(add_lines=_table_side_lines(segments, page_rect.width) or None)
        found["table"] = [
            rect for rect in (pymupdf.Rect(table.bbox) for table in tables.tables)
            if _has_table_border(rect, segments)
        ]
    if "image" in kinds:
        found["image"] = [pymupdf.Rect(info["bbox"]) & page_rect for info in page.get_image_info()]
    if "drawing" in kinds:
        drawing_rects = []
        for drawing in drawings:
            if _is_rule_drawing(drawing, page_rect.width):
                continue
            # Placed-PDF/vector paths can have bounds far outside the page's
            # clipping region. Clip each path before clustering, or an off-page
            # path can pull a whole figure's merged center outside the page.
            rect = pymupdf.Rect(drawing["rect"]) & page_rect
            if not rect.is_empty and (rect.width > 0 or rect.height > 0):
                drawing_rects.append(rect)
        found["drawing"] = _merge_nearby(
            drawing_rects,
            FIGURE_CLUSTER_TOLERANCE,
        )
    return [
        (kind, rect)
        for kind, rects in found.items()
        for rect in rects
        if not rect.is_empty and body.contains((rect.tl + rect.br) / 2)
        and not (kind == "drawing" and _is_small_page_edge_decoration(rect, page_rect))
        and (
            kind == "table"
            or (
                kind == "image"
                and rect.width * rect.height >= page_rect.width * page_rect.height * IMAGE_MIN_PAGE_AREA_RATIO
            )
            or (kind == "drawing" and min(rect.width, rect.height) >= FIGURE_MIN_SIZE)
        )
    ]


def _is_small_page_edge_decoration(rect: pymupdf.Rect, page_rect: pymupdf.Rect) -> bool:
    """Ignore small vector marks touching a page edge, such as chapter tabs."""
    page_area = page_rect.width * page_rect.height
    if page_area <= 0 or rect.width * rect.height >= page_area * EDGE_DECORATION_MAX_PAGE_AREA_RATIO:
        return False
    tolerance = PAGE_EDGE_TOLERANCE
    return (
        rect.x0 <= page_rect.x0 + tolerance
        or rect.y0 <= page_rect.y0 + tolerance
        or rect.x1 >= page_rect.x1 - tolerance
        or rect.y1 >= page_rect.y1 - tolerance
    )


def _is_rule_drawing(drawing: dict[str, Any], page_width: float) -> bool:
    """Long horizontal/vertical lines and rectangles: frames, rules and table borders."""
    rect = drawing["rect"]
    if max(rect.width, rect.height) < page_width * 0.2:
        return False
    for item in drawing["items"]:
        if item[0] == "l":
            start, end = item[1], item[2]
            if abs(start.x - end.x) > 1 and abs(start.y - end.y) > 1:
                return False
        elif item[0] == "qu":
            if not item[1].is_rectangular:
                return False
        elif item[0] != "re":
            return False
    return True


def _horizontal_segments(drawings: list[dict[str, Any]]) -> list[tuple[float, float, float]]:
    """Horizontal lines and rectangle edges as ``(x0, x1, y)``."""
    segments: list[tuple[float, float, float]] = []
    for drawing in drawings:
        for item in drawing["items"]:
            if item[0] == "l":
                start, end = item[1], item[2]
                if abs(start.y - end.y) <= 1:
                    segments.append((min(start.x, end.x), max(start.x, end.x), (start.y + end.y) / 2))
            elif item[0] == "re" or (item[0] == "qu" and item[1].is_rectangular):
                rect = item[1] if item[0] == "re" else item[1].rect
                segments.extend(((rect.x0, rect.x1, rect.y0), (rect.x0, rect.x1, rect.y1)))
    return segments


def _edge_coverage(segments: list[tuple[float, float, float]], x0: float, x1: float, y: float) -> float:
    spans = sorted(
        (max(start, x0), min(end, x1)) for start, end, line_y in segments
        if abs(line_y - y) <= TABLE_BORDER_TOLERANCE and end > x0 and start < x1
    )
    covered, reached = 0.0, x0
    for start, end in spans:
        if end > reached:
            covered += end - max(start, reached)
            reached = end
    return covered / (x1 - x0) if x1 > x0 else 0.0


def _has_table_border(rect: pymupdf.Rect, segments: list[tuple[float, float, float]]) -> bool:
    return all(
        _edge_coverage(segments, rect.x0, rect.x1, y) >= TABLE_BORDER_COVERAGE
        for y in (rect.y0, rect.y1)
    )


def _table_side_lines(
    segments: list[tuple[float, float, float]], page_width: float,
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Left and right edges for tables ruled only horizontally.

    Many manuals draw tables with horizontal rules and inner column lines but
    no outer vertical border, which ``find_tables()`` cannot bound. Touching
    segments on one line are joined into rules; two or more long rules that
    share both ends get vertical lines at those ends, spanning first to last.
    """
    rules: list[list[float]] = []
    for x0, x1, y in sorted(segments, key=lambda segment: (segment[2], segment[0])):
        for rule in rules:
            if abs(rule[2] - y) <= TABLE_BORDER_TOLERANCE and x0 <= rule[1] + 1 and x1 >= rule[0] - 1:
                rule[0], rule[1] = min(rule[0], x0), max(rule[1], x1)
                break
        else:
            rules.append([x0, x1, y])
    groups: dict[tuple[int, int], list[float]] = {}
    for x0, x1, y in rules:
        if x1 - x0 >= page_width * TABLE_RULE_MIN_WIDTH:
            groups.setdefault((round(x0), round(x1)), []).append(y)
    lines = []
    for (x0, x1), ys in groups.items():
        if len(ys) >= 2:
            top, bottom = min(ys), max(ys)
            lines += [((x0, top), (x0, bottom)), ((x1, top), (x1, bottom))]
    return lines


def _merge_nearby(rects: list[pymupdf.Rect], tolerance: float) -> list[pymupdf.Rect]:
    merged = [pymupdf.Rect(rect) for rect in rects]
    changed = True
    while changed:
        changed = False
        result: list[pymupdf.Rect] = []
        for rect in merged:
            for index, existing in enumerate(result):
                if (existing + (-tolerance, -tolerance, tolerance, tolerance)).intersects(rect):
                    result[index] = existing | rect
                    changed = True
                    break
            else:
                result.append(rect)
        merged = result
    return merged
