"""Focused end-user vehicle support portal."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

import gradio as gr

from .cases import CaseService
from .connections import ConnectionSettings
from .downloads import stage_downloads
from .evidence import added_by_line, evidence_page_label
from .projects import Project, ProjectError, ProjectStore
from .querying import QueryResult, QueryService
from .ui_styles import BASE_CSS


EVIDENCE_COLUMNS = ["Context 順序", "Evidence ID", "來源／文件", "頁碼", "Chunk ID", "Score"]

PORTAL_CSS = BASE_CSS + """
/* 內容隨螢幕寬度伸縮，寬螢幕上最多 1280px 並置中；
   必須指定 width，否則在 flex 外層下 margin:auto 會讓容器縮成內容寬度 */
.gradio-container {
    width: 100% !important;
    max-width: 1280px !important;
    margin: 0 auto !important;
}
/* 重新整理按鈕維持一般按鈕高度，與下拉選單的輸入框底部對齊，不被撐成整塊 */
#portal-project-row {
    align-items: flex-end;
}
#portal-project-row > button {
    align-self: flex-end;
    margin-bottom: var(--block-padding);
}
/* 按鈕文字不換行 */
.button-row button {
    white-space: nowrap;
}
/* 專案資訊列與上方選單保持距離 */
#portal-project-header {
    padding: var(--spacing-sm) var(--block-padding) 0;
}
/* 問題與回答兩欄等高：回答框撐滿右欄，過長時在框內捲動 */
#portal-answer {
    flex: 1 1 auto;
}
/* 尚未回答時顯示提示文字，而不是一塊空白框 */
#portal-answer .md:empty::before {
    content: "送出問題後，回答會顯示在這裡。";
    color: var(--body-text-color-subdued);
}
/* 手機等窄螢幕縮小外距，讓內容多一點寬度 */
@media (max-width: 640px) {
    .gradio-container {
        padding-left: var(--spacing-md) !important;
        padding-right: var(--spacing-md) !important;
    }
    /* 按鈕換行後一律撐滿整列，避免寬窄不一 */
    #portal-project-row > button,
    .button-row button {
        flex: 1 1 100% !important;
    }
    #portal-project-row > button {
        margin-bottom: 0;
    }
}
"""


def project_header_text(project: Project) -> str:
    return (
        f"### {project.display_name}\n"
        f"車型：`{project.vehicle_name}`｜手冊版本：`{project.manual_version}`"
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

    def ask(self, project_id: str, question: str, bypass_cache: bool = False) -> QueryResult:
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
        return self.queries.ask(project_id, question, defaults["method"], **options)


def create_portal_app(project_root: str | Path | None = None) -> gr.Blocks:
    os.environ.setdefault("GRAPHRAG_MAX_LOADED_PROJECTS", "2")
    store = ProjectStore(project_root or os.environ.get("PROJECTS_ROOT", "projects"))
    connections = ConnectionSettings(store.root)
    queries = QueryService(store, connection_settings=connections)
    portal = UserPortalService(store, queries)
    cases = CaseService(store, queries)

    def evidence_detail(evidence_id: str | None, values: list[dict[str, object]]) -> str:
        for item in values or []:
            if item.get("evidence_id") == evidence_id:
                location = (
                    ("社群報告涵蓋" if item.get("source_type") == "community_report" else "")
                    + f"第 {'、'.join(str(page) for page in (item.get('pages') or [item['page']]))} 頁"
                    if item.get("page") is not None
                    else "GraphRAG 社群報告（無單一 PDF 頁碼）"
                )
                identifiers = []
                if item.get("chunk_id"):
                    identifiers.append(f"Chunk：`{item['chunk_id']}`")
                if item.get("text_unit_id"):
                    identifiers.append(f"Text Unit：`{item['text_unit_id']}`")
                identifier_text = ("  \n".join(identifiers) + "\n\n") if identifiers else "\n\n"
                return (
                    f"### [{item['evidence_id']}] {item['document_id']} — {location}\n\n"
                    f"章節：{item['section_name']} (`{item['section_id']}`)  \n"
                    + added_by_line(item.get("added_by"))
                    + f"{identifier_text}{item['text']}"
                )
        return ""

    def project_view(project_id: str | None):
        empty = (
            "", "", [], gr.Dropdown(choices=[]), "", [], "",
            gr.Button(interactive=False), gr.Button(interactive=False),
        )
        if not project_id:
            if not portal.choices():
                return (
                    "### 目前沒有可查詢的專案", "請管理者確認至少一個專案已完成建圖並啟用。", "", [],
                    gr.Dropdown(choices=[]), "", [], "", gr.Button(interactive=False), gr.Button(interactive=False),
                )
            return ("### 尚未選擇車型／專案", *empty)
        try:
            project = portal.selected_project(project_id)
        except ProjectError as exc:
            return (
                "### 專案無法使用", f"❌ {exc}", "", [], gr.Dropdown(choices=[]), "", [], "",
                gr.Button(interactive=False), gr.Button(interactive=False),
            )
        return (project_header_text(project), *empty[:-2], gr.Button(interactive=True), gr.Button(interactive=True))

    def ask(project_id: str | None, question: str, bypass_cache: bool = False):
        empty = ("", [], gr.Dropdown(choices=[]), "", [], "")
        yield ("⏳ 正在查詢維修手冊，完成後將顯示回答與 Evidence…", *empty)
        if not project_id:
            yield ("❌ 請先選擇車型／專案", *empty)
            return
        try:
            result = portal.ask(project_id, question, bypass_cache)
        except ProjectError as exc:
            yield (f"❌ {exc}", *empty)
            return
        if result.status != "COMPLETED":
            yield (f"❌ 查詢失敗：{result.error}", *empty)
            return
        values = [asdict(item) for item in result.evidence]
        rows = [
            [item.rank, item.evidence_id, item.document_id, evidence_page_label(item) or "—", item.chunk_id or "—", item.score]
            for item in result.evidence
        ]
        selected = result.evidence[0].evidence_id if result.evidence else None
        selector = gr.Dropdown(
            choices=[item.evidence_id for item in result.evidence],
            value=selected,
        )
        detail = evidence_detail(selected, values) if selected else ""
        warning = "" if result.evidence else "\n\n> ⚠️ 此回答沒有可回連的來源證據，請人工確認。"
        yield (
            f"✅ 回答完成｜策略 {result.method}｜模型 {result.execution_metadata.get('model', '預設')}｜耗時 {result.duration_seconds:.3f} 秒" + (
                f"｜⚡ 來自快取（原耗時 {result.execution_metadata.get('original_latency_sec', '未知')} 秒）"
                if result.query_cache_hit else ""
            ),
            f"{result.answer}{warning}",
            rows,
            selector,
            detail,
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

        with gr.Accordion("① 選擇車型", open=True, elem_classes=["static-section", "bold-title"]):
            with gr.Row(elem_id="portal-project-row"):
                project_selector = gr.Dropdown(
                    choices=available_projects,
                    label="車型／專案",
                    allow_custom_value=True,
                    value=initial_project_id,
                    scale=4,
                    min_width=240,
                )
                refresh_button = gr.Button(
                    "重新整理可用專案", scale=0, min_width=160, elem_classes="rounded-button",
                )
            project_header = gr.Markdown(initial_header, elem_id="portal-project-header")

        with gr.Accordion("② 維修問答", open=True, elem_classes=["static-section", "bold-title"]):
            with gr.Row(equal_height=True):
                # 兩欄各至少 360px；螢幕放不下兩欄時自動改成上下排
                with gr.Column(min_width=360):
                    with gr.Group():
                        question = gr.Textbox(
                            label="維修問題",
                            lines=8,
                            placeholder="例如：更換前煞車來令片的步驟與螺栓扭力規格是什麼？",
                        )
                        with gr.Row(elem_classes="button-row"):
                            ask_button = gr.Button(
                                "送出問題", variant="primary", interactive=bool(initial_project_id),
                                min_width=120, elem_classes="rounded-button",
                            )
                            regenerate_button = gr.Button(
                                "重新生成（略過快取）", interactive=bool(initial_project_id),
                                min_width=200, elem_classes="rounded-button",
                            )
                            clear_button = gr.Button("清除", scale=0, min_width=80, elem_classes="rounded-button")
                    status = gr.Markdown(elem_classes="collapse-when-empty")
                with gr.Column(min_width=360):
                    answer = gr.Markdown(
                        label="系統回答",
                        show_label=True,
                        container=True,
                        padding=True,
                        min_height=280,
                        max_height=640,
                        buttons=["copy"],
                        elem_id="portal-answer",
                    )

        with gr.Accordion("③ 回答依據的手冊證據", open=True, elem_classes=["bold-title"]):
            with gr.Group():
                evidence_table = gr.Dataframe(
                    headers=EVIDENCE_COLUMNS,
                    interactive=False,
                    datatype=["number", "str", "str", "number", "str", "number"],
                    label="回答採用的 Evidence",
                )
                evidence_selector = gr.Dropdown(label="查看證據全文")
            evidence_markdown = gr.Markdown(
                container=True, padding=True, max_height=480, elem_classes="collapse-when-empty",
            )

        with gr.Accordion("④ 案例紀錄", open=False, elem_classes=["bold-title"]):
            with gr.Group():
                case_note = gr.Textbox(label="案例備註", lines=2, placeholder="記錄車輛狀況、處置結果等，方便日後查找")
                with gr.Row(elem_classes="button-row"):
                    save_case_button = gr.Button("將本次問答加入案例", variant="primary", elem_classes="rounded-button")
                    export_cases_button = gr.Button("匯出此專案案例", elem_classes="rounded-button")
            case_result = gr.Markdown(elem_classes="collapse-when-empty")
            with gr.Row():
                cases_json = gr.File(label="案例 JSON")
                cases_csv = gr.File(label="案例 CSV")

        project_outputs = [
            project_header,
            status,
            answer,
            evidence_table,
            evidence_selector,
            evidence_markdown,
            evidence_state,
            query_id_state,
            ask_button,
            regenerate_button,
        ]
        answer_outputs = [
            status, answer, evidence_table, evidence_selector, evidence_markdown, evidence_state, query_id_state,
        ]
        refresh_button.click(
            refreshed_project_dropdown,
            inputs=project_selector,
            outputs=project_selector,
        ).then(project_view, inputs=project_selector, outputs=project_outputs)
        project_selector.change(project_view, inputs=project_selector, outputs=project_outputs)
        ask_button.click(ask, inputs=[project_selector, question], outputs=answer_outputs)
        regenerate_button.click(
            lambda project_id, prompt: ask(project_id, prompt, True),
            inputs=[project_selector, question],
            outputs=answer_outputs,
        )
        evidence_selector.input(
            evidence_detail,
            inputs=[evidence_selector, evidence_state],
            outputs=evidence_markdown,
        )
        clear_button.click(
            lambda: ("", "", "", [], gr.Dropdown(choices=[]), "", [], "", ""),
            outputs=[question, status, answer, evidence_table, evidence_selector, evidence_markdown, evidence_state, query_id_state, case_note],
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
    create_portal_app().queue(default_concurrency_limit=1).launch(css=PORTAL_CSS)


if __name__ == "__main__":
    main()
