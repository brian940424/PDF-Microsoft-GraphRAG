"""Focused end-user vehicle support portal."""

from __future__ import annotations

import io
import math
import os
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import gradio as gr
from PIL import Image

from .cases import CaseService
from .connections import ConnectionSettings
from .documents import DocumentService
from .downloads import stage_downloads
from .evaluation.source_scoring import citation_blocks, cited_sources, strip_citations
from .evidence import added_by_line, evidence_page_label, readable_evidence_body, split_heading_path
from .projects import Project, ProjectError, ProjectStore
from .querying import QueryResult, QueryService
from .ui_styles import BASE_CSS


# 前台只列使用者對照證據需要的欄位；排序、Chunk ID、Score 屬除錯資訊，留在後台問答測試
EVIDENCE_COLUMNS = ["Evidence ID", "來源／文件", "頁碼"]
# 表頭加五列的高度，超過五筆時表格內捲動
EVIDENCE_TABLE_MAX_HEIGHT = 230

PORTAL_CSS = BASE_CSS + """
/* 維修問答區開頭的專案說明，與下方問答欄保持距離 */
#portal-project-header {
    padding-bottom: var(--spacing-md);
}
/* 問答區佔一個螢幕高度（同後台逐頁檢查 #review-screen）；兩欄等高，
   問題框與回答框撐滿剩餘高度，按鈕列與查詢資訊維持原高 */
#portal-qa-pane {
    height: calc(100vh - 2 * var(--size-4, 16px));
    min-height: 480px;
}
#portal-qa-pane > .column {
    min-height: 0;
    flex-wrap: nowrap !important;
}
.portal-question-group,
.portal-question-group > .styler {
    flex: 1 1 0 !important;
    display: flex !important;
    flex-direction: column;
    min-height: 0;
}
.portal-question-group .form:has(#portal-question) {
    flex: 1 1 0 !important;
    display: flex !important;
    flex-direction: column;
    min-height: 0;
}
#portal-question {
    flex: 1 1 0 !important;
    display: flex;
    flex-direction: column;
    min-height: 0;
}
#portal-question > label,
#portal-question .input-container {
    flex: 1 1 auto;
    display: flex;
    flex-direction: column;
    min-height: 0;
}
#portal-question textarea {
    flex: 1 1 0;
    height: auto !important;
    min-height: 0;
    overflow-y: auto !important;
}
/* 回答框撐滿右欄剩餘高度，回答過長時在框內捲動 */
#portal-answer {
    flex: 1 1 0 !important;
    min-height: 0;
    overflow-y: auto;
}
/* 尚未回答時顯示提示文字，而不是一塊空白框 */
#portal-answer .md:empty::before {
    content: "送出問題後，回答會顯示在這裡。";
    color: var(--body-text-color-subdued);
}
/* 回答下方的查詢資訊維持內容高度，剩餘高度留給回答框 */
#portal-query-summary {
    flex: 0 0 auto !important;
}
/* 證據全文與原文頁面兩欄等高：高度由右欄（一張直式 A4 頁面＋換頁列）決定，
   左欄不撐高（contain: size），全文過長時在框內捲動 */
#portal-evidence-pane {
    align-items: stretch !important;
}
#portal-evidence-text {
    contain: size;
    overflow-y: auto;
}
/* 證據原文每行各成一段，段距縮小以免拉得太開 */
#portal-evidence-text p {
    margin: 0 0 0.45em;
}
#portal-evidence-text .md:empty::before {
    content: "選擇證據後，全文會顯示在這裡。";
    color: var(--body-text-color-subdued);
}
#portal-evidence-page {
    aspect-ratio: 210 / 297;
    height: auto !important;
}
#portal-evidence-page img {
    width: 100%;
    height: 100%;
    object-fit: contain;
}
#portal-evidence-pager {
    align-items: center;
    flex-wrap: nowrap !important;
}
#portal-evidence-pager > button {
    flex: 0 0 auto !important;
    min-width: 0 !important;
}
#portal-evidence-page-indicator {
    flex: 1 1 auto !important;
    text-align: center;
}
"""


def citation_summary(answer: str, evidence: list[object]) -> str:
    """回答引用的來源：對應到的手冊頁碼，以及從回答中拉出的原始引用標記。"""
    lines = []
    pages = [
        f"{item['document_name']} 第 {'、'.join(str(page) for page in item['pages'])} 頁"
        if item["pages"] else str(item["document_name"])
        for item in cited_sources(answer, evidence)
    ]
    if pages:
        lines.append(f"**引用頁碼：** {'；'.join(pages)}")
    blocks = [f"`[{block.strip()}]`" for block in citation_blocks(answer)]
    if blocks:
        lines.append(f"**引用標記：** {' '.join(blocks)}")
    return "  \n".join(lines)


def streaming_answer_text(partial: str) -> str:
    """A partly generated answer without citation markers, dropping a marker still being written."""
    opening = partial.rfind("[")
    if opening > partial.rfind("]"):
        partial = partial[:opening]
    return strip_citations(partial)


def project_header_text(project: Project) -> str:
    return (
        f"專案：`{project.display_name}` | 車型：`{project.vehicle_name}`｜手冊版本：`{project.manual_version}`"
    )


class UserPortalService:
    """Validate user-facing project selection before dispatching a query."""

    def __init__(self, projects: ProjectStore, queries: QueryService | None = None) -> None:
        self.projects = projects
        self.queries = queries or QueryService(projects)

    def choices(self) -> list[tuple[str, str]]:
        return [
            (
                f"{project.display_name}｜{project.vehicle_name}｜{project.manual_version}",
                project.project_id,
            )
            for project in self.projects.queryable_projects()
        ]

    def selected_project(self, project_id: str) -> Project:
        project = self.projects.get(project_id)
        if project.status != "INDEXED" or not project.enabled:
            raise ProjectError("此專案目前未啟用或索引不可用，請聯絡管理者")
        return project

    def ask(
        self, project_id: str, question: str, bypass_cache: bool = False,
        on_answer_chunk: Callable[[str], None] | None = None,
    ) -> QueryResult:
        self.selected_project(project_id)
        defaults = self.projects.get_portal_defaults(project_id)
        chat_model = defaults["chat_model"] or None
        connection_settings = getattr(self.queries, "connection_settings", None)
        if chat_model and connection_settings is not None:
            available_models = connection_settings.available_chat_models()
            if available_models and chat_model not in available_models:
                chat_model = None
        options = {
            "chat_model": chat_model,
            "response_type": defaults["response_type"],
            "reasoning_effort": defaults["reasoning_effort"],
            "source": "portal",
        }
        if bypass_cache:
            options["bypass_cache"] = True
        if on_answer_chunk is not None:
            options["on_answer_chunk"] = on_answer_chunk
        return self.queries.ask(project_id, question, defaults["method"], **options)


def create_portal_app(project_root: str | Path | None = None) -> gr.Blocks:
    os.environ.setdefault("GRAPHRAG_MAX_LOADED_PROJECTS", "2")
    store = ProjectStore(project_root or os.environ.get("PROJECTS_ROOT", "projects"))
    connections = ConnectionSettings(store.root)
    queries = QueryService(store, connection_settings=connections)
    portal = UserPortalService(store, queries)
    cases = CaseService(store, queries)
    documents = DocumentService(store)

    def no_evidence_page(message: str = ""):
        """換頁元件的空白狀態：沒有頁面、不顯示換頁按鈕。"""
        return None, gr.Button(visible=False), message, gr.Button(visible=False), 0

    def evidence_page_view(
        project_id: str | None, evidence_id: str | None, values: list[dict[str, object]], index: int = 0,
    ):
        """選取證據所在的原始 PDF 頁面（一次一頁，換頁時才渲染），供與證據文字對照。"""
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

    def evidence_view(project_id: str | None, evidence_id: str | None, values: list[dict[str, object]]):
        return evidence_detail(evidence_id, values), *evidence_page_view(project_id, evidence_id, values)

    def evidence_detail(evidence_id: str | None, values: list[dict[str, object]]) -> str:
        for item in values or []:
            if item.get("evidence_id") == evidence_id:
                location = (
                    ("社群報告涵蓋" if item.get("source_type") == "community_report" else "")
                    + f"第 {'、'.join(str(page) for page in (item.get('pages') or [item['page']]))} 頁"
                    if item.get("page") is not None
                    else "GraphRAG 社群報告（無單一 PDF 頁碼）"
                )
                path, body = split_heading_path(
                    str(item.get("text") or ""), str(item.get("section_path") or ""), str(item.get("section_id") or ""),
                )
                # Section, heading path and ids sit together in one quoted note above the passage.
                notes = [f"章節：{item['section_name']} (`{item['section_id']}`)"]
                if path:
                    notes.append(f"title：{path}")
                if item.get("added_by"):
                    notes.append(added_by_line(item.get("added_by")).rstrip())
                if item.get("chunk_id"):
                    notes.append(f"Chunk：`{item['chunk_id']}`")
                if item.get("text_unit_id"):
                    notes.append(f"Text Unit：`{str(item['text_unit_id'])[:8]}…`")
                return (
                    f"### [{item['evidence_id']}] {item['document_id']} — {location}\n\n"
                    + "  \n".join(f"> {note}" for note in notes)
                    + f"\n\n{readable_evidence_body(body)}"
                )
        return ""

    def project_view(project_id: str | None):
        # 依序對應 project_outputs 中 project_header 之後的元件
        def view(header: str, status: str, enabled: bool):
            return (
                header, status, "", [], gr.Dropdown(choices=[]), "", *no_evidence_page(), [], "",
                gr.Button(interactive=enabled), gr.Button(interactive=enabled),
            )

        if not project_id:
            if not portal.choices():
                return view("### 目前沒有可查詢的專案", "請管理者確認至少一個專案已完成建圖並啟用。", False)
            return view("### 尚未選擇車型／專案", "", False)
        try:
            project = portal.selected_project(project_id)
        except ProjectError as exc:
            return view("### 專案無法使用", f"❌ {exc}", False)
        return view(project_header_text(project), "", True)

    def ask(project_id: str | None, question: str, bypass_cache: bool = False, progress=gr.Progress()):
        empty = ("", [], gr.Dropdown(choices=[]), "", *no_evidence_page(), [], "")
        yield ("⏳ 正在查詢維修手冊，完成後將顯示回答與 Evidence…", *empty)
        if not project_id:
            yield ("❌ 請先選擇車型／專案", *empty)
            return
        # 查詢本身沒有階段回報，比照後台問答測試：背景執行緒查詢，依經過時間推估進度（上限 95%）
        # 回答生成時逐段顯示（Basic／Local），完成後再補上來源與 Evidence。
        outcome: dict[str, object] = {}
        chunks: list[str] = []

        def run_query() -> None:
            try:
                outcome["result"] = portal.ask(project_id, question, bypass_cache, on_answer_chunk=chunks.append)
            except Exception as exc:  # noqa: BLE001 - 交回主執行緒處理
                outcome["error"] = exc

        worker = threading.Thread(target=run_query, daemon=True)
        started = time.monotonic()
        worker.start()
        shown = 0
        while worker.is_alive():
            elapsed = time.monotonic() - started
            if len(chunks) > shown:
                shown = len(chunks)
                yield (
                    f"⏳ 生成回答中…已經過 {elapsed:.0f} 秒，完成後將顯示來源與 Evidence",
                    streaming_answer_text("".join(chunks[:shown])),
                    *empty[1:],
                )
            elif not shown:
                progress(
                    min(0.95, 1 - math.exp(-elapsed / 30)),
                    desc=f"⏳ 查詢維修手冊並生成回答中…已經過 {elapsed:.0f} 秒",
                )
            worker.join(timeout=0.25)
        if not shown:
            # A progress update puts Gradio back in its pending state, whose opaque
            # overlay would cover the streamed answer until the final result arrives.
            progress(1.0, desc="完成")
        error = outcome.get("error")
        if isinstance(error, ProjectError):
            yield (f"❌ {error}", *empty)
            return
        if error is not None:
            raise error
        result = outcome["result"]
        if result.status != "COMPLETED":
            yield (f"❌ 查詢失敗：{result.error}", *empty)
            return
        values = [asdict(item) for item in result.evidence]
        rows = [
            [item.evidence_id, item.document_id, evidence_page_label(item) or "—"]
            for item in result.evidence
        ]
        selected = result.evidence[0].evidence_id if result.evidence else None
        selector = gr.Dropdown(
            choices=[item.evidence_id for item in result.evidence],
            value=selected,
        )
        detail, *page_view = evidence_view(project_id, selected, values) if selected else ("", *no_evidence_page())
        warning = "" if result.evidence else "\n\n> ⚠️ 此回答沒有可回連的來源證據，請人工確認。"
        with gr.Group():
            summary = (
                f"✅ 回答完成｜策略 {result.method}｜模型 {result.execution_metadata.get('model', '預設')}｜耗時 {result.duration_seconds:.3f} 秒" + (
                    f"｜⚡ 來自快取（原耗時 {result.execution_metadata.get('original_latency_sec', '未知')} 秒）"
                    if result.query_cache_hit else ""
                )
            )
            citations = citation_summary(result.answer, result.evidence)
        yield (
            f"{summary}\n\n{citations}" if citations else summary,
            f"{strip_citations(result.answer)}{warning}",
            rows,
            selector,
            detail,
            *page_view,
            values,
            result.query_id,
        )

    def save_case(project_id: str | None, query_id: str, note: str):
        if not project_id or not query_id:
            return "❌ 請先完成一筆問答"
        try:
            record = cases.save_query(project_id, query_id, note)
        except ProjectError as exc:
            return f"❌ {exc}"
        return f"✅ 已加入案例紀錄 {record.case_id}"

    def export_cases(project_id: str | None):
        if not project_id:
            return "❌ 請先選擇車型／專案", None, None
        try:
            json_path, csv_path = cases.export(project_id)
            json_path, csv_path = stage_downloads((json_path, csv_path))
        except ProjectError as exc:
            return f"❌ {exc}", None, None
        return "✅ 已匯出案例紀錄", str(json_path), str(csv_path)

    available_projects = portal.choices()
    initial_project_id = available_projects[0][1] if len(available_projects) == 1 else None
    if initial_project_id:
        initial_header = project_header_text(portal.selected_project(initial_project_id))
    elif available_projects:
        initial_header = "### 尚未選擇車型／專案"
    else:
        initial_header = "### 目前沒有可查詢的專案\n請管理者確認至少一個專案已完成建圖並啟用。"

    def refreshed_project_dropdown(current: str | None):
        choices = portal.choices()
        available_ids = {project_id for _label, project_id in choices}
        value = current if current in available_ids else (choices[0][1] if len(choices) == 1 else None)
        return gr.Dropdown(choices=choices, value=value, allow_custom_value=True)

    with gr.Blocks(title="汽車維修手冊問答助手") as demo:
        gr.Markdown("# 汽車維修手冊問答助手")
        gr.Markdown("選擇車型與手冊版本後輸入維修問題；回答下方會列出採用的原始手冊證據。")
        evidence_state = gr.State([])
        query_id_state = gr.State("")

        with gr.Accordion("選擇車型", open=True, elem_classes=["static-section", "bold-title"]):
            with gr.Group():
                project_selector = gr.Dropdown(
                    choices=available_projects,
                    label="車型／專案",
                    allow_custom_value=True,
                    value=initial_project_id,
                )
                with gr.Row(elem_classes="button-row"):
                    refresh_button = gr.Button("重新整理可用專案", elem_classes="rounded-button")

        with gr.Accordion("維修問答", open=True, elem_classes=["static-section", "bold-title"]):
            project_header = gr.Markdown(initial_header, elem_id="portal-project-header")
            with gr.Row(equal_height=True, elem_id="portal-qa-pane"):
                with gr.Column():
                    with gr.Group(elem_classes="portal-question-group"):
                        question = gr.Textbox(
                            label="維修問題",
                            lines=8,
                            placeholder="例如：更換前煞車來令片的步驟與螺栓扭力規格是什麼？",
                            elem_id="portal-question",
                        )
                        with gr.Row(elem_classes="button-row"):
                            ask_button = gr.Button(
                                "送出問題", variant="primary", interactive=bool(initial_project_id),
                                elem_classes="rounded-button",
                            )
                            regenerate_button = gr.Button(
                                "重新生成（略過快取）", interactive=bool(initial_project_id),
                                elem_classes="rounded-button",
                            )
                            clear_button = gr.Button("清除", elem_classes="rounded-button")
                with gr.Column():
                    answer = gr.Markdown(
                        label="系統回答",
                        show_label=True,
                        container=True,
                        buttons=["copy"],
                        elem_id="portal-answer",
                    )
                    # 同後台問答測試：回答下方顯示查詢資訊，回答中的引用標記拉到這裡
                    status = gr.Markdown(
                        label="查詢資訊", elem_id="portal-query-summary", elem_classes="collapse-when-empty",
                    )

        with gr.Accordion("回答依據的手冊證據", open=True, elem_classes=["bold-title"]):
            with gr.Group():
                evidence_table = gr.Dataframe(
                    headers=EVIDENCE_COLUMNS,
                    interactive=False,
                    datatype=["str", "str", "str"],
                    max_height=EVIDENCE_TABLE_MAX_HEIGHT,
                    label="回答採用的 Evidence",
                )
                evidence_selector = gr.Dropdown(label="查看證據全文")
            with gr.Row(equal_height=True, elem_id="portal-evidence-pane"):
                evidence_markdown = gr.Markdown(container=True, elem_id="portal-evidence-text")
                with gr.Column():
                    evidence_page = gr.Image(
                        label="原文 PDF 頁面", type="pil", interactive=False, elem_id="portal-evidence-page",
                    )
                    with gr.Row(elem_id="portal-evidence-pager", elem_classes="button-row"):
                        evidence_page_prev = gr.Button("◀ 上一頁", visible=False, elem_classes="rounded-button")
                        evidence_page_indicator = gr.Markdown(elem_id="portal-evidence-page-indicator")
                        evidence_page_next = gr.Button("下一頁 ▶", visible=False, elem_classes="rounded-button")
                    evidence_page_index = gr.State(0)

        with gr.Accordion("案例紀錄", open=False, elem_classes=["bold-title"]):
            with gr.Group():
                case_note = gr.Textbox(label="案例備註", lines=2, placeholder="記錄車輛狀況、處置結果等，方便日後查找")
                with gr.Row(elem_classes="button-row"):
                    save_case_button = gr.Button("將本次問答加入案例", variant="primary", elem_classes="rounded-button")
                    export_cases_button = gr.Button("匯出此專案案例", elem_classes="rounded-button")
            case_result = gr.Markdown(elem_classes="collapse-when-empty")
            with gr.Row():
                cases_json = gr.File(label="案例 JSON")
                cases_csv = gr.File(label="案例 CSV")

        page_outputs = [
            evidence_page, evidence_page_prev, evidence_page_indicator, evidence_page_next, evidence_page_index,
        ]
        project_outputs = [
            project_header,
            status,
            answer,
            evidence_table,
            evidence_selector,
            evidence_markdown,
            *page_outputs,
            evidence_state,
            query_id_state,
            ask_button,
            regenerate_button,
        ]
        answer_outputs = [
            status, answer, evidence_table, evidence_selector, evidence_markdown, *page_outputs,
            evidence_state, query_id_state,
        ]
        refresh_button.click(
            refreshed_project_dropdown,
            inputs=project_selector,
            outputs=project_selector,
        ).then(project_view, inputs=project_selector, outputs=project_outputs)
        # 元件的初始選項在程序啟動時就固定；每次載入頁面重新讀取，啟動後才建好的專案也能出現
        demo.load(
            refreshed_project_dropdown,
            inputs=project_selector,
            outputs=project_selector,
        ).then(project_view, inputs=project_selector, outputs=project_outputs)
        project_selector.change(project_view, inputs=project_selector, outputs=project_outputs)
        ask_button.click(ask, inputs=[project_selector, question], outputs=answer_outputs)
        regenerate_button.click(
            lambda project_id, prompt, progress=gr.Progress(): (yield from ask(project_id, prompt, True, progress)),
            inputs=[project_selector, question],
            outputs=answer_outputs,
        )
        evidence_selector.input(
            evidence_view,
            inputs=[project_selector, evidence_selector, evidence_state],
            outputs=[evidence_markdown, *page_outputs],
        )
        page_inputs = [project_selector, evidence_selector, evidence_state, evidence_page_index]
        evidence_page_prev.click(
            lambda project_id, evidence_id, values, index: evidence_page_view(project_id, evidence_id, values, index - 1),
            inputs=page_inputs,
            outputs=page_outputs,
        )
        evidence_page_next.click(
            lambda project_id, evidence_id, values, index: evidence_page_view(project_id, evidence_id, values, index + 1),
            inputs=page_inputs,
            outputs=page_outputs,
        )
        clear_button.click(
            lambda: ("", "", "", [], gr.Dropdown(choices=[]), "", *no_evidence_page(), [], "", ""),
            outputs=[
                question, status, answer, evidence_table, evidence_selector, evidence_markdown, *page_outputs,
                evidence_state, query_id_state, case_note,
            ],
        )
        save_case_button.click(
            save_case,
            inputs=[project_selector, query_id_state, case_note],
            outputs=case_result,
        )
        export_cases_button.click(
            export_cases,
            inputs=project_selector,
            outputs=[case_result, cases_json, cases_csv],
        )
    return demo


def main() -> None:
    from .graph_query_worker import start_query_preload

    app = create_portal_app()
    # Built after the UI, so the background imports do not race the UI's own imports.
    start_query_preload()
    app.queue(default_concurrency_limit=1).launch(css=PORTAL_CSS)


if __name__ == "__main__":
    main()
