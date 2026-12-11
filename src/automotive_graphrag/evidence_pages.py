"""The original PDF page of a selected evidence item, shared by the portal and the admin Q&A tab.

One page at a time, rendered only when shown; a multi-page passage gets previous/next buttons.
The layout classes (``evidence-pane`` and friends) are styled in ``ui_styles.BASE_CSS``.
"""

from __future__ import annotations

import io
from typing import Any

import gradio as gr
from PIL import Image

from .projects import ProjectError


def no_evidence_page(message: str = "") -> tuple[Any, ...]:
    """Empty pager: no page, no page buttons."""
    return None, gr.Button(visible=False), message, gr.Button(visible=False), 0


def evidence_page_view(
    documents: Any, project_id: str | None, evidence_id: str | None, values: list[dict[str, object]] | None,
    index: int = 0,
) -> tuple[Any, ...]:
    """(image, previous button, caption, next button, page index) for one page of the selected evidence."""
    item = next((value for value in values or [] if value.get("evidence_id") == evidence_id), None)
    if not project_id or item is None:
        return no_evidence_page()
    if item.get("page") is None:
        return no_evidence_page("此證據沒有對應的 PDF 頁面")
    filename = str(item["document_id"])
    pages = [int(page) for page in (item.get("pages") or [item["page"]])]
    index = max(0, min(int(index or 0), len(pages) - 1))
    page = pages[index]
    caption = f"{filename} 第 {page} 頁"
    try:
        image = Image.open(io.BytesIO(
            documents.render_page_image(project_id, filename, page, str(item.get("text") or ""))
        ))
    except ProjectError as exc:
        image = None
        caption = f"{caption}：❌ {exc}"
    multiple = len(pages) > 1
    if multiple:
        caption = f"{caption}（{index + 1} / {len(pages)}）"
    return (
        image,
        gr.Button(visible=multiple, interactive=index > 0),
        caption,
        gr.Button(visible=multiple, interactive=index < len(pages) - 1),
        index,
    )
