"""Gradio entry point for the v1.0 project management interface."""

from __future__ import annotations

import html
import inspect
import io
import json
import math
import os
import queue
import shutil
import threading
import time
from dataclasses import asdict, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import gradio as gr
from PIL import Image

from .automatic_evaluation import (
    RUBRIC_MAX_LEVEL,
    AutomaticEvaluationService,
    JudgeScore,
    extra_error_share,
    judge_scores_from_dicts,
    question_set_cost,
)
from .automatic_qa import AutomaticQATestService
from .cancellation import Job, JobAlreadyRunning, JobRegistry, JobStopped
from .connections import (
    DEFAULT_API_BASE_URL,
    DEFAULT_CHAT_MODELS,
    DEFAULT_REASONING_EFFORT,
    GPT6_LUNA_MODEL,
    ConnectionSettings,
    JudgeModelPreferences,
    MAX_JUDGE_MODELS,
    judge_model_label,
    parse_judge_models,
)
# [停用] 3D 儀表板已停用，相關程式碼保留為註解；要恢復時取消註解即可（dashboard3d.py 模組本身未變動）
# from .dashboard3d import dashboard_iframe
from .documents import (
    MARGIN_OPTION_NAMES as PROCESSING_MARGIN_OPTIONS,
    DocumentInfo,
    DocumentService,
    IgnoredMargins,
    PageReview,
)
from .downloads import stage_downloads
from .evidence import (
    EVIDENCE_COLUMNS, Evidence, answer_for_grading, answer_with_page_citations, citation_summary,
    evidence_detail_markdown, evidence_id_from_row, evidence_table_rows, streaming_answer_text,
)
from .ground_truth import GroundTruthService
from .indexing import IndexingService, condense_indexing_log, parse_indexing_progress
from .evaluation.source_scoring import cited_sources, strip_citations
from .project_archive import export_project as build_project_archive
from .project_archive import import_project as restore_project_archive
from .projects import ProjectError, ProjectStore
from .querying import QueryService
from .query_graph import GRAPH_EVIDENCE_JUMP_JS, build_query_graph, graph_section_visible, query_graph_iframe, static_paths as query_graph_static_paths
from .query_cache import QueryResultCache
from .semantic_query_cache import read_project_mode, semantic_config, write_project_mode
from .ui_styles import BASE_CSS
from .evaluation_history import answer_model_summary, history_directory
from .evidence_pages import evidence_page_view
from .graph_index_cache import GraphIndexManager
from .question_generation import GeneratedQuestion, QuestionGenerationService
from .strategy_questions import DEFAULT_STRATEGY_MIX
from .question_sets import (
    ANSWER_SCOPE_LABELS, DESIGN_STRATEGY_LABELS, BatchQuestion, GoldEvidence, QuestionSetService, infer_answer_scope, question_design_label,
)
from .reviews import ReviewService
from .retrieval_evaluation import RetrievalEvaluationService
from .retrieval_evaluation import compute_source_metrics
from .retrieval_experiments import (
    DEFAULT_EXPERIMENT_RESPONSE_TYPE,
    EVIDENCE_METHODS,
    EXPERIMENT_AUTO_METHOD,
    EXPERIMENT_AGENTIC_METHOD,
    EXPERIMENT_REASONING_EFFORT_OPTIONS,
    EXPERIMENT_RESPONSE_TYPE_OPTIONS,
    EXPERIMENT_STRATEGY_PARAMETER_SPECS,
    ExperimentGroup,
    RetrievalExperimentService,
)
from .source_sampling import SourceSample, SourceSamplingService
from .vision import DEFAULT_VISION_SCOPE, SCOPE_ALL, SCOPE_DIAGRAMS, SCOPE_FIGURES, SCOPE_TABLES, VISION_REASONING_EFFORT_OPTIONS, VisionSettings
from .vision_pages import PageListResult, page_labels, read_page_list, select_pages

# [停用] 3D 儀表板已停用，相關程式碼保留為註解；要恢復時取消註解即可（dashboard3d.py 模組本身未變動）
# # 開啟專案後、切到 3D 儀表板分頁前顯示；切換分頁時才產生儀表板
# DASHBOARD_PENDING_HTML = (
#     '<div style="padding:48px 24px;text-align:center;border:1px dashed #c9d4ea;background:#f4f6fb;'
#     'border-radius:16px;color:#6b7280">⏳ 正在載入 3D 儀表板…</div>'
# )


NEW_PROJECT_OPTION = "__new_project__"
NEW_PROJECT_LABEL = "+ 新增專案..."
IMPORT_PROJECT_OPTION = "__import_project__"
IMPORT_PROJECT_LABEL = "↑ 匯入專案..."
SPECIAL_PROJECT_OPTIONS = {NEW_PROJECT_OPTION, IMPORT_PROJECT_OPTION}
UPLOAD_PDF_OPTION = "__upload_pdf__"
UPLOAD_PDF_LABEL = "+ 上傳 PDF..."
SELECT_ALL_PDF_OPTION = "__select_all_pdf__"
SELECT_ALL_PDF_LABEL = "✓ 全選所有 PDF"
# Choices of the PDF dropdown that are actions, not PDFs: picking one never stays selected.
PDF_ACTION_OPTIONS = (UPLOAD_PDF_OPTION, SELECT_ALL_PDF_OPTION)
AUTOQA_IMPORT_OPTION = "__import_question_set__"
AUTOQA_IMPORT_LABEL = "+ 匯入題目集..."
AUTOQA_GENERATE_OPTION = "__generate_questions__"
AUTOQA_GENERATE_LABEL = "+ 自動生成題目..."
AUTOQA_ACTION_OPTIONS = (AUTOQA_IMPORT_OPTION, AUTOQA_GENERATE_OPTION)
EXPERIMENT_IMPORT_OPTION = AUTOQA_IMPORT_OPTION
DISPLAY_TIMEZONE = timezone(timedelta(hours=8), "Asia/Taipei")
"""Timestamps are stored in UTC and shown in Taiwan time (no daylight saving), whatever the host's zone."""


def display_time(value: object, fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    """ISO timestamp in Taiwan time; naive values are taken as UTC and unparsable ones kept as is."""
    if not value:
        return ""
    try:
        moment = datetime.fromisoformat(str(value))
    except ValueError:
        return str(value)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(DISPLAY_TIMEZONE).strftime(fmt)


def finished_stamp() -> str:
    """Suffix marking when a long job ended, so a status message left on screen shows its age."""
    return f"（完成時間 {datetime.now(DISPLAY_TIMEZONE):%Y-%m-%d %H:%M:%S}）"


def project_table_rows(store: ProjectStore) -> list[list[str | int]]:
    """Project table rows with the update time shown in Taiwan time.

    「啟用」欄顯示前台實際可否查詢：除了管理者的啟用設定，也必須已完成建圖（INDEXED），
    與 ProjectStore.queryable_projects() 的條件一致；儲存的啟用設定本身不變。
    """
    return [
        [*row[:4], bool(row[4]) and row[3] == "INDEXED", display_time(row[5])]
        for row in store.table_rows()
    ]


def apply_margins_to_all_rows(rows: object | None, margins: list[object]) -> list[list[object]]:
    """Set the same ignore percentages on every row of the processing options table.

    ``margins`` follows PROCESSING_MARGIN_OPTIONS (header, footer, left, right); a blank value
    keeps that column as it is in each row. Raises ProjectError if a resulting row is invalid.
    """
    updated: list[list[object]] = []
    for row in rows if rows is not None else []:
        row = list(row)
        if len(row) >= len(PROCESSING_COLUMNS) and row[0] not in (None, ""):
            for offset, value in enumerate(margins):
                if isinstance(value, str):
                    value = value.strip()
                if value in (None, ""):
                    continue
                try:
                    row[2 + offset] = float(value)
                except (TypeError, ValueError) as exc:
                    raise ProjectError(f"忽略比例必須是數字：{value}") from exc
            try:
                IgnoredMargins.from_options(dict(zip(PROCESSING_MARGIN_OPTIONS, row[2:2 + len(margins)])))
            except ProjectError as exc:
                raise ProjectError(f"{row[0]}：{exc}") from exc
        updated.append(row)
    return updated


PROJECT_COLUMNS = ["Project ID", "顯示名稱", "文件數", "索引狀態", "啟用", "更新時間"]
DOCUMENT_COLUMNS = ["檔名", "頁數", "大小 (bytes)", "前處理", "建圖", "前處理狀態", "空白頁", "錯誤頁", "錯誤"]
PROCESSING_COLUMNS = [
    "PDF", "總頁數", "忽略 Header (%)", "忽略 Footer (%)", "忽略左側 (%)", "忽略右側 (%)", "起始頁索引", "結束頁索引",
]
VISION_DISABLED = "__vision_disabled__"
REVIEW_FILTERS = ["全部", "未檢查", "已修改", "Vision", "文字層", "Vision 失敗", "空白／錯誤"]
# Lines of removed text listed under a page in the page review.
REVIEW_REMOVED_LINES_SHOWN = 12
PAGE_SOURCE_LABELS = {
    "vision": "Vision",
    "text": "文字層",
    "fallback": "Vision 失敗→文字層",
    "empty": "空白",
    "error": "錯誤",
    "pending": "尚未前處理",
}
VISION_SCOPE_CHOICES = [
    ("僅含圖表或表格的頁面（純文字頁用文字層，省 token）", SCOPE_FIGURES),
    ("只讀表格（僅含表格的頁面）", SCOPE_TABLES),
    ("只讀圖表（僅含圖片或向量圖的頁面）", SCOPE_DIAGRAMS),
    ("全部頁面", SCOPE_ALL),
]
REASONING_EFFORT_CHOICES = [(value, value) for value in ("low", "medium", "high")]
VISION_REASONING_EFFORT_CHOICES = [(value, value) for value in VISION_REASONING_EFFORT_OPTIONS]
# 同前台：只列對照證據需要的欄位，Chunk 與 Text Unit 在證據全文的標頭裡
# 表頭加五列的高度，超過五筆時表格內捲動
EVIDENCE_TABLE_MAX_HEIGHT = 230
SOURCE_COLUMNS = ["PDF", "Page", "Chunk ID", "Section", "Text"]
RETRIEVAL_COLUMNS = ["題號", "Gold Evidence", "檢索證據", "Evidence Hit", "Evidence Precision", "Document Hit"]
SAMPLE_COLUMNS = ["PDF", "Page", "Section", "Content Type", "Characters", "Chunk ID"]
GENERATED_QUESTION_COLUMNS = ["Question ID", "Question", "Difficulty", "Status", "Sources"]
QUERY_METHOD_LABELS = {"local": "Local", "global": "Global", "drift": "DRIFT", "basic": "Basic", "agentic": "Agentic Search（實驗）"}
PROJECT_STATUS_LABELS = {
    "EMPTY": "空專案",
    "UPLOADED": "已上傳",
    "PROCESSING": "前處理中",
    "READY": "可建圖",
    "INDEXING": "建圖中",
    "INDEXED": "可使用",
    "STALE": "需重新建圖",
    "FAILED": "失敗",
}
QUERY_HISTORY_LIMIT = 50
STANDARD_QUERY_METHOD_CHOICES = [("自動", "auto")] + [(label, method) for method, label in QUERY_METHOD_LABELS.items() if method != "agentic"]
QUERY_METHOD_CHOICES = [*STANDARD_QUERY_METHOD_CHOICES, (QUERY_METHOD_LABELS["agentic"], "agentic")]
AUTOQA_QUERY_METHOD_CHOICES = [*STANDARD_QUERY_METHOD_CHOICES, (QUERY_METHOD_LABELS["agentic"], "agentic")]
AUTOMATIC_EVALUATION_COLUMNS = [
    "Question ID",
    "分數",
    "Judge Reason",
]
INDEXING_LOG_AUTOSCROLL_JS = """() => {
    let previousLog = null;
    window.setInterval(() => {
        const log = document.querySelector("#indexing-log textarea");
        if (!log || log.value === previousLog) return;
        previousLog = log.value;
        log.scrollTop = log.scrollHeight;
    }, 100);
}"""
APP_CSS = BASE_CSS + """
/* 建圖完成後的檢視模式隱藏編輯按鈕；用 class 而非 visible，避免工作按鈕的狀態輪詢把按鈕重新顯示 */
.mode-hidden {
    display: none !important;
}
/* 按鈕列總寬與上方元件對齊 */
.button-row.flush-row {
    padding-left: 0 !important;
    padding-right: 0 !important;
}
/* 區塊內容與邊框、周圍元件保持距離 */
.padded-block {
    padding: var(--spacing-xl) var(--block-padding) !important;
    margin: var(--spacing-xl) var(--block-padding) !important;
    width: auto !important;
}
/* 問答頁回答框撐滿到與左欄同高，下方查詢資訊維持原本高度；回答過長時在框內捲動 */
#query-answer {
    flex: 1 1 auto;
    display: flex;
    flex-direction: column;
}
#query-answer > label,
#query-answer .input-container {
    flex: 1 1 auto;
    display: flex;
    flex-direction: column;
}
#query-answer textarea {
    flex: 1 0 auto;
    height: auto !important;
    overflow-y: auto !important;
}
#query-summary {
    flex: 0 0 auto !important;
}
/* 逐頁檢查兩欄等高：右欄的解析結果撐滿到與原頁同高，頁碼固定在底部；文字過長時在框內捲動 */
.review-editor,
.review-editor > .styler,
.review-editor > .styler > .form {
    flex: 1 1 0 !important;
    display: flex !important;
    flex-direction: column;
    min-width: 0;
}
#review-text {
    flex: 1 1 auto !important;
    display: flex;
    flex-direction: column;
}
#review-text > label,
#review-text .input-container {
    flex: 1 1 auto;
    display: flex;
    flex-direction: column;
}
#review-text textarea {
    flex: 1 1 0;
    height: auto !important;
    min-height: 0;
    overflow-y: auto !important;
}
/* 逐頁檢查整塊佔一個螢幕高度：資訊列與按鈕列維持原高，剩餘高度給原頁與解析結果 */
#review-screen {
    height: calc(100vh - 2 * var(--size-4, 16px));
    min-height: 560px;
    flex-wrap: nowrap !important;
}
#review-screen > * {
    flex: 0 0 auto;
}
#review-screen > #review-pane {
    flex: 1 1 0 !important;
    min-height: 0;
}
#review-image {
    flex: 1 1 0 !important;
    min-width: 0;
    display: flex;
    flex-direction: column;
}
#review-image > label,
#review-image .image-container,
#review-image .image-frame {
    flex: 1 1 0;
    min-height: 0;
}
#review-image .image-frame {
    display: flex;
    align-items: center;
    justify-content: center;
}
#review-image img {
    max-height: 100%;
    max-width: 100%;
    object-fit: contain;
}
/* 匯入／匯出題目集兩欄等高：檔案區撐滿，按鈕固定在底部 */
.file-action-group,
.file-action-group .gr-group,
.file-action-group .styler {
    flex: 1 1 auto;
    display: flex !important;
    flex-direction: column;
}
/* 兩欄固定平分寬度；否則上傳後長檔名會撐寬內容，讓 Row 換行成上下兩列 */
.file-action-row > .file-action-group {
    flex: 1 1 0 !important;
    min-width: 0 !important;
}
/* File 的 height 在有檔案後只是清單的 max-height；固定檔案區高度讓上傳前後一致 */
.file-action-group .no-dashed-file {
    flex: 0 0 50px;
    height: 50px;
    min-height: 50px;
    min-width: 0;
    overflow: hidden;
}
/* Gradio 的上傳提示與空狀態內建 240px 最小高度，會把整列撐高 */
.file-action-group .no-dashed-file .wrap {
    min-height: 0 !important;
    padding-top: 0 !important;
}
/* 上傳提示壓成一行：隱藏圖示與「- or -」，文字置中 */
.file-action-group .no-dashed-file .upload-container .wrap {
    display: block !important;
    text-align: center;
    line-height: 50px;
    white-space: nowrap;
}
.file-action-group .no-dashed-file .upload-container .icon-wrap,
.file-action-group .no-dashed-file .upload-container .or {
    display: none !important;
}
/* 標籤下方剩約 24px，空狀態圖示與檔案清單都壓到一列 */
.file-action-group .no-dashed-file .empty {
    min-height: 0 !important;
    height: 24px !important;
}
.file-action-group .no-dashed-file .file-preview,
.file-action-group .no-dashed-file .file-preview tr {
    margin: 0 !important;
    padding: 0 !important;
}
.file-action-group .no-dashed-file .file-preview td {
    margin: 0 !important;
    padding: 2px 10px !important;
}
.file-action-group .no-dashed-file table {
    table-layout: fixed;
    width: 100%;
}
.file-action-group .no-dashed-file td {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
/* Gradio 在 File 沒有檔案時以行內樣式畫虛線框，這裡強制移除 */
.no-dashed-file {
    border-style: none !important;
}
"""


EXPERIMENT_STRATEGY_LABELS = {
    "local": "Microsoft GraphRAG Local",
    "global": "Microsoft GraphRAG Global",
    "drift": "Microsoft GraphRAG DRIFT",
    "basic": "Microsoft GraphRAG Basic",
    "auto": "自動（逐題選擇策略）",
    "agentic": "Agentic Search（實驗）",
}


def _sort_experiment_results(raw_results, groups, questions, dataset_ids=()):
    """Order rows by group, dataset, then source question order."""
    group_order = {
        str(group.get("group_id", "")): index
        for index, group in enumerate(groups)
        if isinstance(group, dict)
    }
    question_order = {}
    for index, entry in enumerate(questions):
        if isinstance(entry, tuple) and len(entry) == 2:
            dataset_id, question = entry
            question_order[(str(dataset_id), question.question_id)] = index
        else:
            question_order[("", entry.question_id)] = index
    dataset_order = {str(dataset_id): index for index, dataset_id in enumerate(dataset_ids)}
    return sorted(
        raw_results,
        key=lambda item: (
            group_order.get(str(item.get("group_id", "")), len(group_order)),
            dataset_order.get(str(item.get("dataset_id", "")), len(dataset_order)),
            question_order.get(
                (str(item.get("dataset_id", "")), str(item.get("question_id", ""))),
                question_order.get(("", str(item.get("question_id", ""))), len(question_order)),
            ),
            str(item.get("question_id", "")),
        ),
    )


def _experiment_dataset_summary_rows(run, groups, question_sets):
    """Build one persisted-run summary row for each experiment-group/dataset pair."""
    strategy_labels = EXPERIMENT_STRATEGY_LABELS
    raw_results = (run or {}).get("results", [])
    run_ids = list((run or {}).get("question_set_ids", []))
    rows = []
    for group in groups:
        group_id = group.get("group_id", "")
        method = group.get("method", "")
        for question_set in question_sets:
            selected = [
                item for item in raw_results
                if item.get("group_id") == group_id
                and (item.get("dataset_id") or (run_ids[0] if len(run_ids) == 1 else ""))
                    == question_set.question_set_id
            ]
            answered = sum(bool(str(item.get("actual_answer", "") or "").strip()) for item in selected)
            correct, partial, incorrect, score_sum = RetrievalExperimentService._grade_counts(
                item.get("evaluation_result") for item in selected
            )
            judged = correct + partial + incorrect
            metric_samples = []
            if method in EVIDENCE_METHODS or method in {EXPERIMENT_AUTO_METHOD, EXPERIMENT_AGENTIC_METHOD}:
                for item in selected:
                    if item.get("status") == "failed":
                        continue
                    if method == EXPERIMENT_AUTO_METHOD and (item.get("routed_method") or item.get("method")) not in EVIDENCE_METHODS:
                        continue
                    question = next((q for q in question_set.questions if q.question_id == item.get("question_id")), None)
                    if question is None:
                        continue
                    gold = question.gold_evidence or question.answer_source_evidence
                    if not gold:
                        continue
                    try:
                        result = RetrievalExperimentService._result_from_dict(item)
                    except (TypeError, ValueError, KeyError):
                        continue
                    if method == EXPERIMENT_AGENTIC_METHOD and not any(
                        evidence.source_type == "text_unit" for evidence in result.retrieved_evidence
                    ):
                        continue
                    metric_samples.append((result.retrieved_evidence, gold))
            metrics = compute_source_metrics(tuple(metric_samples)) if metric_samples else (None, None, None, 0)
            average_answer_em = RetrievalExperimentService._mean_present(item.get("answer_em") for item in selected)
            average_answer_f1 = RetrievalExperimentService._mean_present(item.get("answer_f1") for item in selected)
            average_term_hit = RetrievalExperimentService._mean_present(item.get("answer_term_hit") for item in selected)
            average_term_coverage = RetrievalExperimentService._mean_present(
                item.get("answer_term_coverage") for item in selected
            )
            rows.append([
                group.get("name", group_id),
                f"{question_set.name} ({question_set.question_set_id[:8]})",
                strategy_labels.get(method, method or "未設定"),
                group.get("answer_model", ""),
                len(question_set.questions), answered, judged,
                f"{score_sum / (2 * len(question_set.questions)):.1%}" if question_set.questions else "—",
                f"{metrics[0]:.1%}" if metrics[0] is not None else "不可計算",
                f"{metrics[1]:.1%}" if metrics[1] is not None else "不可計算",
                f"{metrics[2]:.1%}" if metrics[2] is not None else "不可計算",
                f"{average_answer_em:.1%}" if average_answer_em is not None else "—",
                f"{average_answer_f1:.1%}" if average_answer_f1 is not None else "—",
                f"{average_term_hit:.1%}" if average_term_hit is not None else "—",
                f"{average_term_coverage:.1%}" if average_term_coverage is not None else "—",
            ])
    return rows


def _experiment_strategy_cell(item, strategy_labels):
    """Show the strategy GraphRAG actually ran, plus the router's reason for auto groups."""
    routed = item.get("routed_method")
    if not routed:
        method = item.get("method", "")
        return strategy_labels.get(method, method)
    reason = item.get("routing_reason") or ""
    return f"自動 → {strategy_labels.get(routed, routed)}" + (f"：{reason}" if reason else "")


def _experiment_trace_cell(trace):
    metadata = trace.get("agentic_metadata", {}) if isinstance(trace, dict) else {}
    steps = trace.get("agentic_steps", []) if isinstance(trace, dict) else []
    if not steps and not metadata:
        return ""
    step_text = "；".join(
        f"{index}. {step.get('method', '未知')}：{step.get('query', '')}（Evidence {len(step.get('evidence', []))} 筆）"
        for index, step in enumerate(steps, start=1) if isinstance(step, dict)
    )
    stop_reason = metadata.get("stop_reason", "") if isinstance(metadata, dict) else ""
    return f"{step_text}｜停止：{stop_reason}" if stop_reason else step_text


EXPERIMENT_COST_HEADERS = ("平均搜尋次數", "平均 LLM 呼叫", "平均 Token", "路由首選命中率")
EXPERIMENT_CLASSIC_HEADERS = ("Average EM", "Average F1", "Average Term Hit", "Average Term Coverage")
EXPERIMENT_SUMMARY_HEADERS = (
    "實驗組名稱", "檢索策略", "回答模型", "評測模型（評審）", "題數", "已完成", "得分正確率", "來源分數", "綜合得分率",
    "Evidence Hit Rate", "Evidence Precision", "Document Hit Rate", "無檢索證據題數", "平均延遲（秒）", "P95 延遲（秒）",
    *EXPERIMENT_COST_HEADERS, *EXPERIMENT_CLASSIC_HEADERS,
)
EXPERIMENT_DATASET_SUMMARY_HEADERS = (
    "實驗組名稱", "題目集", "檢索策略", "回答模型", "題數", "已回答", "已評判", "得分正確率",
    "Evidence Hit Rate", "Evidence Precision", "Document Hit Rate", *EXPERIMENT_CLASSIC_HEADERS,
)


def experiment_summary_update(headers, rows, visible, drop=()):
    """A summary table update without the `drop` columns (Agentic or classic metrics not in use)."""
    keep = [index for index, header in enumerate(headers) if header not in set(drop)]
    return gr.update(
        value={
            "headers": [headers[index] for index in keep],
            "data": [[row[index] for index in keep] for row in rows],
        },
        datatype=["str"] * len(keep),
        visible=visible,
    )


def _score_percent(value, scale: float = 1) -> str:
    """Display a score on a 0–``scale`` range as a percentage; stored values stay unchanged."""
    percent = float(value) / scale * 100
    return f"{percent:.1f}".rstrip("0").rstrip(".") + "%"


def _experiment_grade_label(value):
    score = RetrievalExperimentService._parse_grade(value)
    if score is None:
        return value or ""
    return _score_percent(score, 2)


def _judge_panel_markup(averages, disagreements, scale: float = 1) -> str:
    """Per-judge average scores; empty for a single judge, whose average is the overall score."""
    if not isinstance(averages, dict) or len(averages) < 2:
        return ""
    scores = "、".join(f"{judge_model_label(model)} {_score_percent(score, scale)}" for model, score in averages.items())
    return f"各評審平均 {scores}｜評審不一致 {int(disagreements or 0)} 題"


def _experiment_item_judges(item) -> list[dict]:
    """Each judge's score (0–2), reason and error; legacy single-judge results are rebuilt from the item."""
    judges = [judge for judge in (item.get("judge_scores") or []) if isinstance(judge, dict)]
    if judges:
        return judges
    score = RetrievalExperimentService._parse_grade(item.get("evaluation_result"))
    if score is None and not item.get("judge_model"):
        return []
    return [{
        "model": item.get("judge_model") or "", "score": score,
        "reason": item.get("evaluation_reason") or "", "error": item.get("error"),
    }]


def _experiment_judge_cell(item) -> str:
    """Markdown bullet list of each judge's score; reasons are in the 各評審評分細節 table."""
    if item.get("evaluation_result") in (None, "待評測", "未啟用"):
        return ""
    lines = [
        f"* {judge_model_label(judge.get('model'))} : "
        + (_score_percent(judge["score"], 2) if isinstance(judge.get("score"), (int, float)) else "失敗")
        for judge in _experiment_item_judges(item)
    ]
    if item.get("manual_override"):
        lines.append("* 人工修改得分")
    if isinstance(item.get("source_score"), (int, float)):
        lines.append(f"* 來源分數 : {_score_percent(item['source_score'])}")
        if not item.get("manual_override") and extra_error_share(judge_scores_from_dicts(item.get("judge_scores"))):
            lines.append("* 來源加分 : 適用")
    return "\n".join(lines)


def _autoqa_source_pages(sources) -> str:
    """「文件 p.頁碼」 text for source dicts shaped like the question set's answer_sources."""
    return "；".join(
        f"{source['document_name']} p.{', '.join(map(str, source['pages']))}"
        if source["pages"] else source["document_name"]
        for source in sources
    ) or "—"


def _autoqa_source_cell(question) -> str:
    """The sources the answer cites next to the gold answer sources they are scored against."""
    gold = [
        {"document_name": source.document_name or source.document_id, "pages": source.pages}
        for source in (question.answer_source_evidence or question.gold_evidence)
    ]
    cited = cited_sources(question.answer, question.retrieved_evidence)
    return f"* 系統引用：{_autoqa_source_pages(cited)}\n* 正確來源：{_autoqa_source_pages(gold)}"


def _experiment_question_cells(item) -> list:
    """實驗組名稱／資料集／題號／來源文件／題目／系統回答／正確答案 shared by every ④ per-question table."""
    design = question_design_label(item.get("design_strategy") or "", item.get("answer_scope") or "")
    documents = ", ".join(item.get("source_documents", []))
    return [
        item.get("group_name"),
        f"{item.get('dataset_name') or '資料集'} ({str(item.get('dataset_id') or '')[:8]})",
        item.get("question_id"),
        f"{documents}\n［{design}］" if design else documents, item.get("question"),
        item.get("actual_answer"), item.get("correct_answer"),
    ]


EXPERIMENT_CATEGORY_HEADERS = (
    "實驗組名稱", "檢索策略", "分組方式", "類別", "題數", "已評判", "全對題數", "得分正確率", "來源分數",
    "Evidence Hit Rate", "Document Hit Rate",
)


def _experiment_category_rows(breakdown) -> list[list]:
    """Rows of RetrievalExperimentService.category_breakdown for the 依題型分組 table."""
    percent = lambda value, empty="—": f"{value:.1%}" if isinstance(value, (int, float)) else empty
    return [
        [
            item.get("group_name"),
            EXPERIMENT_STRATEGY_LABELS.get(item.get("method"), item.get("method") or "未設定"),
            item.get("dimension_label"), item.get("category_label"),
            item.get("question_count"), item.get("evaluated_count"), item.get("correct_count"),
            percent(item.get("score_accuracy")), percent(item.get("average_source_score"), "不適用"),
            percent(item.get("evidence_hit_rate"), "不可計算"), percent(item.get("document_hit_rate"), "不可計算"),
        ]
        for item in breakdown
    ]


def _question_design_summary(questions) -> str:
    """「Basic 3、Local 2；單頁 4（推算 3）」 counts of a question set's design metadata, "" when unclassified."""
    strategies: dict[str, int] = {}
    scopes: dict[str, int] = {}
    inferred = 0
    for item in questions:
        if item.design_strategy:
            strategies[item.design_strategy] = strategies.get(item.design_strategy, 0) + 1
        if item.answer_scope:
            scopes[item.answer_scope] = scopes.get(item.answer_scope, 0) + 1
            inferred += item.answer_scope_inferred
    parts = []
    if strategies:
        parts.append("設計策略 " + "、".join(
            f"{label} {strategies[key]}" for key, label in DESIGN_STRATEGY_LABELS.items() if key in strategies
        ))
    if scopes:
        parts.append("答案範圍 " + "、".join(
            f"{label} {scopes[key]}" for key, label in ANSWER_SCOPE_LABELS.items() if key in scopes
        ) + (f"（{inferred} 題由答案來源推算）" if inferred else ""))
    return "；".join(parts)


def _experiment_judge_detail_models(results) -> list[str]:
    return list(dict.fromkeys(
        judge.get("model") for item in results for judge in _experiment_item_judges(item)
        if item.get("evaluation_result") not in (None, "待評測", "未啟用") and judge.get("model")
    ))


def _experiment_judge_detail_rows(results, model, strategy_labels) -> list[list]:
    """One row per question with the selected judge's score and reason."""
    rows = []
    for item in results:
        if item.get("evaluation_result") in (None, "待評測", "未啟用"):
            continue
        for judge in _experiment_item_judges(item):
            if judge.get("model") != model:
                continue
            rows.append([
                *_experiment_question_cells(item),
                _score_percent(judge["score"], 2) if isinstance(judge.get("score"), (int, float)) else "失敗",
                judge.get("reason") or judge.get("error") or "—",
                _experiment_strategy_cell(item, strategy_labels),
            ])
    return rows


def _experiment_classic_metric_rows(results) -> list[list]:
    percent = lambda value: f"{value:.1%}" if isinstance(value, (int, float)) else "—"
    return [
        [
            *_experiment_question_cells(item),
            percent(item.get("answer_em")), percent(item.get("answer_f1")),
            percent(item.get("answer_term_hit")), percent(item.get("answer_term_coverage")),
        ]
        for item in results
        if any(item.get(key) is not None for key in ("answer_em", "answer_f1", "answer_term_hit", "answer_term_coverage"))
    ]


# Long-running jobs whose start button turns into a stop button while they run (F-45).
JOB_BUTTON_LABELS = {
    "preprocess": ("開始前處理", "停止前處理"),
    "index": ("建立 Graph", "停止建圖"),
    "qa_generate": ("生成題目", "停止生成題目"),
    "qa_answer": ("檢索並生成回答", "停止生成回答"),
    "qa_evaluate": ("評測回答", "停止評測回答"),
    "retrieval_answer": ("檢索並生成答案", "停止生成答案"),
    "retrieval_evaluate": ("評測答案", "停止評測答案"),
    "vision_retry": ("重跑 Vision 失敗頁", "停止重跑 Vision"),
    "vision_pages": ("重跑清單頁面", "停止重跑清單"),
}
JOB_STOPPING_LABEL = "停止中…"


def create_app(project_root: str | Path | None = None) -> gr.Blocks:
    os.environ.setdefault("GRAPHRAG_MAX_LOADED_PROJECTS", "1")
    gr.set_static_paths(query_graph_static_paths())  # scripts of the query graph (F-82)
    store = ProjectStore(project_root or os.environ.get("PROJECTS_ROOT", "projects"))
    connections = ConnectionSettings(store.root)
    documents = DocumentService(store)
    indexing = IndexingService(store, connection_settings=connections)
    indexing.recover_interrupted_builds()
    documents.recover_interrupted_preprocessing()
    querying = QueryService(store, connection_settings=connections)
    question_sets = QuestionSetService(store, querying)
    reviews = ReviewService(store, question_sets)
    ground_truth = GroundTruthService(store, question_sets)
    retrieval_evaluation = RetrievalEvaluationService(store, question_sets)
    source_sampling = SourceSamplingService(store)
    question_generation = QuestionGenerationService(store, source_sampling, connections)
    judge_model_preferences = JudgeModelPreferences(store.root)
    automatic_evaluation = AutomaticEvaluationService(
        store, question_sets, connections
    )
    retrieval_experiments = RetrievalExperimentService(
        store, question_sets, connections, automatic_evaluation
    )
    automatic_qa = AutomaticQATestService(
        store, source_sampling, question_generation, querying, question_sets,
        automatic_evaluation, retrieval_evaluation,
    )
    jobs = JobRegistry()

    def job_button_updates(project_id: str | None, kind: str):
        """(start, stop) button updates for `kind`; only visibility changes, so a start button
        disabled for other reasons (e.g. 評測回答 before answers exist) stays disabled."""
        _start_label, stop_label = JOB_BUTTON_LABELS[kind]
        job = jobs.get(project_id, kind)
        if job is None:
            return gr.update(visible=True), gr.update(visible=False, value=stop_label, interactive=True)
        if job.stop_requested:
            return gr.update(visible=False), gr.update(visible=True, value=JOB_STOPPING_LABEL, interactive=False)
        return gr.update(visible=False), gr.update(visible=True, value=stop_label, interactive=True)

    def running_job_views(project_id: str | None):
        """Button pairs for every job kind, a notice and the polling timer, for a page opened
        (or reloaded) while jobs started earlier are still running."""
        running = [kind for kind in JOB_BUTTON_LABELS if jobs.is_running(project_id, kind)]
        buttons = [update for kind in JOB_BUTTON_LABELS for update in job_button_updates(project_id, kind)]
        notice = gr.update(
            value="⏳ 執行中（重新整理前啟動）：" + "、".join(JOB_BUTTON_LABELS[kind][0] for kind in running)
            + "。重新整理後不會顯示即時進度，可按對應的停止鍵停止；完成後請重新整理查看結果。",
            visible=bool(running),
        )
        return (*buttons, notice, gr.Timer(active=bool(running)))

    def job_handler(kind: str, handler, output_count: int, message_index: int = 0):
        """Wrap a streaming handler so it runs as a registered, stoppable job.

        The first yield hides the start button and shows the stop button; the event's ``.then``
        restores them. The job is passed to `handler` as ``job`` and released when the worker it
        is handed to ends, or when the handler returns without handing it off.
        """
        def run(*args):
            project_id = args[0] if args else None
            if not project_id:
                outputs = iter(handler(*args))
                for update in outputs:
                    yield (*update, gr.skip(), gr.skip())
                return
            try:
                job = jobs.begin(project_id, kind)
            except JobAlreadyRunning as exc:
                update = [gr.skip()] * output_count
                update[message_index] = f"❌ {exc}"
                yield (*update, *job_button_updates(project_id, kind))
                return
            stop_label = JOB_BUTTON_LABELS[kind][1]
            try:
                first = True
                for update in handler(*args, job=job):
                    if first:
                        first = False
                        yield (*update, gr.update(visible=False),
                               gr.update(visible=True, value=stop_label, interactive=True))
                    else:
                        yield (*update, gr.skip(), gr.skip())
            finally:
                job.release_unless_handed_off()

        run.__name__ = handler.__name__
        run.__qualname__ = handler.__qualname__
        run.__wrapped__ = handler
        # Gradio fills every defaulted parameter of the visible signature, so `job` must not appear in it.
        signature = inspect.signature(handler)
        run.__signature__ = signature.replace(
            parameters=[parameter for name, parameter in signature.parameters.items() if name != "job"]
        )
        return run

    def bind_job(kind: str, start_button, stop_button, handler, inputs, outputs, message_index: int = 0, **kwargs):
        """Bind a start/stop button pair; returns the event after the buttons are restored."""
        project_input = inputs[0]
        stop_button.click(
            lambda project_id: (jobs.stop(project_id, kind), job_button_updates(project_id, kind))[1],
            inputs=project_input,
            outputs=[start_button, stop_button],
            concurrency_limit=None,
            show_progress="hidden",
        )
        return start_button.click(
            job_handler(kind, handler, len(outputs), message_index),
            inputs=inputs,
            outputs=[*outputs, start_button, stop_button],
            **kwargs,
        ).then(
            lambda project_id: job_button_updates(project_id, kind),
            inputs=project_input,
            outputs=[start_button, stop_button],
            show_progress="hidden",
        )

    def start_worker(job: Job | None, target) -> threading.Thread:
        """Run `target` in a daemon thread; with a job, the job ends when the thread does."""
        if job is not None:
            return job.run_in_thread(target)
        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        return thread

    def stop_event_of(job: Job | None):
        return job.stop_event if job is not None else None

    def connection_status(project_id: str | None = None) -> str:
        try:
            access = "已設定" if connections.get_access_headers() else "未設定"
            return f"**目前狀態**：LiteLLM Key {connections.masked_api_key(project_id)}｜Cloudflare Access {access}"
        except ProjectError as exc:
            return f"❌ {exc}"

    def chat_model_choices() -> list[str]:
        try:
            return list(connections.available_chat_models())
        except ProjectError:
            return list(DEFAULT_CHAT_MODELS)

    def model_supports_reasoning(model: object) -> bool:
        try:
            return connections.supports_reasoning(model)
        except ProjectError:
            return False

    def chat_model_update(value: str | None = None):
        """Chat model menu with the current model list; keeps ``value`` while it is available."""
        choices = chat_model_choices()
        return gr.update(choices=choices, value=value if value in choices else connections.get_chat_model())

    def vision_model_choices() -> list[tuple[str, str]]:
        return [("停用（僅擷取 PDF 文字層）", VISION_DISABLED), *((model, model) for model in chat_model_choices())]

    def default_vision_model() -> str:
        return GPT6_LUNA_MODEL if GPT6_LUNA_MODEL in chat_model_choices() else connections.get_chat_model()

    def vision_model_update(value: str | None = None):
        choices = vision_model_choices()
        available = {model for _label, model in choices}
        return gr.update(choices=choices, value=value if value in available else default_vision_model())

    def save_connection(
        api_base_url: str, api_key: str, chat_model: str, embedding_model: str,
        models: list[str] | None, reasoning_models: list[str] | None, embedding_models: list[str] | None,
    ):
        try:
            # None state means the proxy was not tested in this session: keep the saved lists.
            connections.save(
                api_base_url, api_key, chat_model, embedding_model,
                models or [], reasoning_models, embedding_models,
            )
        except ProjectError as exc:
            return f"❌ {exc}", api_base_url, api_key, chat_model, embedding_model
        return (
            "✅ 連線設定已儲存",
            api_base_url,
            api_key,
            chat_model,
            embedding_model,
        )

    def test_connection(api_base_url: str, api_key: str):
        unchanged = (gr.update(), gr.update(), gr.update(), gr.skip(), gr.skip())
        try:
            result = connections.test(api_base_url or None, api_key or None)
        except ProjectError as exc:
            return (f"❌ {exc}", *unchanged)
        if not result.success:
            return (f"❌ {result.message}", *unchanged)
        selected = [model for model in chat_model_choices() if model in result.models] or list(result.models)
        current_chat = connections.get_chat_model()
        current_embedding = connections.get_embedding_model()
        message = f"✅ {result.message}。請勾選可用模型後按「儲存連線設定」"
        if not result.embedding_models:
            message += "。⚠️ proxy 未提供 Embedding 模型，建圖與多數查詢會失敗；請在 LiteLLM `config.yaml` 加入"
            embedding_update = gr.update()
            embedding_state = gr.skip()
        else:
            if current_embedding not in result.embedding_models:
                message += f"。⚠️ proxy 未提供目前的 Embedding 模型 `{current_embedding}`，更換模型後必須重新建圖"
            embedding_update = gr.update(
                choices=list(result.embedding_models),
                value=current_embedding if current_embedding in result.embedding_models else result.embedding_models[0],
            )
            embedding_state = list(result.embedding_models)
        return (
            message,
            gr.update(choices=list(result.models), value=selected),
            gr.update(
                choices=list(result.models),
                value=current_chat if current_chat in result.models else (result.models[0] if result.models else None),
            ),
            embedding_update,
            list(result.reasoning_models),
            embedding_state,
        )

    def judge_model_choices() -> list[tuple[str, str]]:
        try:
            models = list(automatic_evaluation.judge_model_choices())
        except ProjectError:
            models = list(DEFAULT_CHAT_MODELS)
        return [(judge_model_label(model), model) for model in models]

    def judge_model_update(value: object = None):
        """Multi-select judge panel; keeps the still-available models of ``value``."""
        choices = judge_model_choices()
        values = {model for _label, model in choices}
        selected = [model for model in parse_judge_models(value) if model in values][:MAX_JUDGE_MODELS]
        return gr.update(choices=choices, value=selected or [connections.get_chat_model()])

    def autoqa_judge_model_state() -> tuple[list[str], str]:
        default_model = connections.get_chat_model()
        try:
            saved = judge_model_preferences.get_autoqa_models()
        except ProjectError as exc:
            return [default_model], (
                f"⚠️ 無法讀取評測模型偏好：{exc}。目前使用預設 `{default_model}`；"
                f"偏好檔：`{judge_model_preferences.path.resolve()}`"
            )
        if not saved:
            return [default_model], (
                f"目前沒有已保存的評測模型，使用預設 `{default_model}`；選擇後保存至 "
                f"`{judge_model_preferences.path.resolve()}`。"
            )
        available = {model for _label, model in judge_model_choices()}
        selected = [model for model in saved if model in available][:MAX_JUDGE_MODELS]
        unavailable = [model for model in saved if model not in available]
        if unavailable:
            missing = "、".join(judge_model_label(model) for model in unavailable)
            if selected:
                return selected, (
                    f"⚠️ 已還原可用評測模型；下列已保存模型不在目前設定中：{missing}。"
                    f"請檢查 LiteLLM 設定及 `PROJECTS_ROOT`：`{judge_model_preferences.path.resolve()}`"
                )
            return [], (
                f"⚠️ 已保存的評測模型 {missing} 不在目前設定中，為避免改呼叫普通同名模型，未自動替換。"
                f"請檢查 LiteLLM 設定及 `PROJECTS_ROOT`：`{judge_model_preferences.path.resolve()}`"
            )
        return selected, (
            f"已還原評測模型：{'、'.join(judge_model_label(model) for model in selected)}；"
            f"偏好檔：`{judge_model_preferences.path.resolve()}`"
        )

    def refresh_autoqa_judge_model_selection():
        value, status = autoqa_judge_model_state()
        return gr.update(choices=judge_model_choices(), value=value), status

    def save_autoqa_judge_model_selection(models: object) -> str:
        available = {model for _label, model in judge_model_choices()}
        selected = list(parse_judge_models(models))
        unavailable = [model for model in selected if model not in available]
        if unavailable:
            missing = "、".join(judge_model_label(model) for model in unavailable)
            return (
                f"❌ 未儲存：評測模型 {missing} 不在目前可用清單。請確認 LiteLLM 模型已儲存，"
                f"且此服務使用正確的 `PROJECTS_ROOT`。"
            )
        try:
            judge_model_preferences.save_autoqa_models(selected)
        except ProjectError as exc:
            return f"❌ {exc}"
        return f"✅ 評測模型選擇已儲存至 `{judge_model_preferences.path.resolve()}`"

    def judge_supports_reasoning(model: object) -> bool:
        """True when any selected judge accepts a reasoning depth."""
        try:
            return any(automatic_evaluation.supports_judge_reasoning(item) for item in parse_judge_models(model))
        except ProjectError:
            return GPT6_LUNA_MODEL in parse_judge_models(model)

    judge_panel_info = (
        f"可多選（最多 {MAX_JUDGE_MODELS} 個）：每題由每個模型以相同評分指令各評一次後取平均；"
        "選 N 個評審時，呼叫次數與費用約為單一評審的 N 倍"
    )

    def refresh_projects() -> list[list[str | int]]:
        return project_table_rows(store)

    def project_choices() -> list[tuple[str, str]]:
        return [(project.display_name, project.project_id) for project in store.list()]

    def project_selector_choices() -> list[tuple[str, str]]:
        return [*project_choices(), (NEW_PROJECT_LABEL, NEW_PROJECT_OPTION), (IMPORT_PROJECT_LABEL, IMPORT_PROJECT_OPTION)]

    def selected_project_id(project_id: str | None) -> str | None:
        return None if project_id in SPECIAL_PROJECT_OPTIONS else project_id

    def api_key_ready(project_id: str | None) -> bool:
        try:
            return connections.has_api_key(project_id)
        except ProjectError:
            return False

    def workspace_lock_reason(project_id: str | None) -> str | None:
        """Return why tabs 1~5 are locked, or None when a project is open and the API is configured."""
        reasons = []
        if not project_id:
            reasons.append("尚未開啟專案")
        else:
            try:
                store.get(project_id)
            except ProjectError:
                reasons.append("目前開啟的專案已不存在")
        if not api_key_ready(project_id):
            reasons.append("API Key 尚未設定")
        if not reasons:
            return None
        steps = []
        if any("專案" in reason for reason in reasons):
            steps.append("選取並開啟專案")
        if not api_key_ready(project_id):
            steps.append("設定 API Key 並儲存連線設定")
        return (
            f"🔒 {'，且'.join(reasons)}，分頁 1～5 已鎖定。"
            f"請先到「專案與連線設定」{'，並'.join(steps)}。"
        )

    def active_project_label(project_id: str | None) -> str:
        if not project_id:
            return workspace_lock_reason(project_id)
        try:
            project = store.get(project_id)
        except ProjectError:
            return workspace_lock_reason(project_id)
        if project.status == "INDEXED" and IndexingService.input_needs_rebuild(store.path_for(project_id)):
            store.update_status(project_id, "STALE")
            project = store.get(project_id)
        reason = workspace_lock_reason(project_id)
        if reason:
            if project.status == "STALE":
                if IndexingService.preprocessing_needs_refresh(store.path_for(project_id)):
                    return f"{reason} 前處理格式已更新，請重新預處理 PDF，再重新建圖。"
                return f"{reason} 目前專案索引需重新建圖。"
            return reason
        return (
            f"目前開啟專案：**{project.display_name}** (`{project.project_id}`)｜"
            f"狀態：{project.status}（{PROJECT_STATUS_LABELS.get(project.status, project.status)}）"
        )

    def workspace_tab_states(project_id: str | None):
        unlocked = workspace_lock_reason(project_id) is None
        return (
            active_project_label(project_id),
            # [停用] 3D 儀表板分頁移除後剩 4 個工作分頁
            *(gr.Tab(interactive=unlocked) for _ in range(4)),
        )

    # [停用] 3D 儀表板已停用，相關程式碼保留為註解；要恢復時取消註解即可（dashboard3d.py 模組本身未變動）
    # def render_dashboard(project_id: str | None) -> str:
    #     if not project_id:
    #         return dashboard_iframe(None, None)
    #     try:
    #         return dashboard_iframe(store.get(project_id), store.path_for(project_id))
    #     except ProjectError as exc:
    #         return f"<p>❌ {html.escape(str(exc))}</p>"
    def open_project(project_id: str | None):
        project_id = selected_project_id(project_id)
        if not project_id:
            return None, active_project_label(None), {}, connections.get_api_key() or "", "請先選取專案", connection_status()
        try:
            project = store.get(project_id)
        except ProjectError as exc:
            return None, active_project_label(None), {}, connections.get_api_key() or "", f"❌ {exc}", connection_status()
        key = connections.get_api_key(project.project_id) or ""
        return (
            project.project_id,
            active_project_label(project.project_id),
            asdict(project),
            key,
            f"⏳ 正在載入專案 {project.project_id}…",
            connection_status(project.project_id),
        )

    def ask_question(
        project_id: str | None,
        question: str,
        method: str,
        chat_model: str | None,
        response_type: str,
        reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        bypass_cache: bool = False,
        progress=gr.Progress(),
    ):
        hidden = gr.Group(visible=False)
        if not project_id:
            yield "", "❌ 請先選擇已完成建圖的專案", [], None, "", [], hidden, None
            return
        # querying.ask 沒有階段回報，改以背景執行緒搭配經過時間推估進度（上限 95%）；
        # Basic／Local 生成回答時逐段顯示，最後再換成完整結果與 Evidence。
        outcome: dict[str, object] = {}
        chunks: list[str] = []

        def run_query() -> None:
            try:
                outcome["result"] = querying.ask(
                    project_id, question, method, chat_model=chat_model, response_type=response_type,
                    source="manual", reasoning_effort=reasoning_effort,
                    bypass_cache=bypass_cache, on_answer_chunk=chunks.append,
                )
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
                    streaming_answer_text("".join(chunks[:shown])), f"⏳ 生成回答中…已經過 {elapsed:.0f} 秒",
                    *(gr.skip() for _ in range(6)),
                )
            elif not shown:
                if method == "agentic":
                    stage = "Agentic Search 規劃與檢索中"
                else:
                    stage = "模型選擇查詢方法中" if method == "auto" and elapsed < 5 else "GraphRAG 檢索與生成回答中"
                progress(min(0.95, 1 - math.exp(-elapsed / 30)), desc=f"⏳ {stage}…已經過 {elapsed:.0f} 秒")
            worker.join(timeout=0.25)
        if not shown:
            # A progress update puts Gradio back in its pending state, whose opaque
            # overlay would cover the streamed answer until the final result arrives.
            progress(1.0, desc="完成")
        if isinstance(outcome.get("error"), ProjectError):
            yield "", f"❌ {outcome['error']}", [], None, "", [], hidden, None
            return
        if "error" in outcome:
            raise outcome["error"]
        yield query_result_outputs(outcome["result"])

    def grade_manual_answer(
        project_id: str | None,
        question: str,
        system_answer: str,
        reference_answer: str,
        answer_sources: str,
        judge_models: object,
        evaluation_mode: str | None,
        reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
        evidence_values: list | None = None,
        answer_state: dict | None = None,
    ) -> str:
        """Score the answer shown in the Q&A tab like a question-set evaluation; nothing is saved.

        The box shows manual pages in place of citation markers; the markers of the original
        answer (``answer_state``) are put back so the source score still reads them.
        """
        if not project_id:
            return "❌ 請先選擇已完成建圖的專案"
        missing = [
            label for label, value in (("問題", question), ("系統回答", system_answer), ("正確答案", reference_answer))
            if not (value or "").strip()
        ]
        if missing:
            return f"❌ 請先填寫：{'、'.join(missing)}"
        models = list(parse_judge_models(judge_models))
        if not models:
            return "❌ 請至少選擇一個評測模型"
        system_answer = answer_for_grading(system_answer, (answer_state or {}).get("answer"))
        try:
            gold = parse_autoqa_sources(answer_sources, ())
            retrieved = [Evidence(**item) for item in evidence_values or []]
            result = automatic_evaluation.evaluate_manual_answer(
                project_id, question.strip(), reference_answer.strip(), system_answer.strip(), models,
                retrieved=retrieved, answer_sources=gold,
                evaluation_mode=evaluation_mode or "strict",
                reasoning_effort=reasoning_effort or DEFAULT_REASONING_EFFORT,
            )
        except ProjectError as exc:
            return f"❌ 評分失敗：{exc}"

        def level(score: float) -> str:
            return f"Level {round(score * RUBRIC_MAX_LEVEL)}（{score:.0%}）"

        verdict = "✅ 正確" if result.is_correct else "❌ 不正確"
        if not gold:
            source = "—（未填答案來源）"
        elif result.source_score is None:
            source = "—（本次回答沒有可比對的文字證據）"
        else:
            source = f"{result.source_score:.0%}"
        mode_label = "寬鬆" if evaluation_mode == "lenient" else "嚴格"
        lines = [
            f"**LLM 分數：{level(result.score)}｜{verdict}**",
            f"**來源分數：** {source}｜**綜合分數：** {result.final_score:.0%}",
            f"* 系統引用：{_autoqa_source_pages(cited_sources(system_answer, retrieved))}",
            "* 正確來源：" + _autoqa_source_pages([
                {"document_name": item.document_name or item.document_id, "pages": item.pages} for item in gold
            ]),
            f"評分方式：{mode_label}｜評審：{len(result.judges)} 個",
            "",
        ]
        for judge in result.judges:
            name = judge_model_label(judge.model)
            if judge.score is None:
                lines.append(f"\t- **`{name}`**：⚠️ 失敗（不計入平均）｜{judge.error}")
            else:
                extra = "（含正確答案未提及的內容）" if judge.extra_content_error else ""
                lines.append(f"- **`{name}`**：{level(judge.score)}{extra}｜{judge.reason}")
        return "\n".join(lines)

    def query_result_outputs(query_result):
        hidden = gr.Group(visible=False)
        method_label = QUERY_METHOD_LABELS.get(query_result.method, query_result.method)
        if query_result.requested_method == "auto":
            method_label = f"自動 → {method_label}"
        summary = (
            f"狀態：{query_result.status}｜方法：{method_label}｜"
            f"耗時：{query_result.duration_seconds:.3f} 秒｜執行時間：{display_time(query_result.completed_at)}"
        )
        if query_result.query_cache_hit:
            summary += f"｜⚡ 來自快取（原耗時 {query_result.execution_metadata.get('original_latency_sec', '未知')} 秒）"
        elif query_result.execution_metadata.get("semantic_cache_hit"):
            summary += f"｜♻️ 語意相似快取（相似度 {query_result.execution_metadata.get('semantic_cache_score', '—')}；本次未重新檢索）"
        if query_result.routing_reason:
            detail_label = "Agentic 搜尋狀態" if query_result.requested_method == "agentic" else "選擇原因"
            summary += f"\n\n**{detail_label}：** {query_result.routing_reason}"
        if query_result.status == "FAILED":
            return "", f"❌ {summary}｜{query_result.error}", [], None, "", [], hidden, None
        # 被引用的證據排最前，Evidence ID 標（引用段落），預設打開第一筆；點表格的列即可切換
        ordered, evidence_rows, cited_ids = evidence_table_rows(query_result.answer, query_result.evidence)
        evidence_values = [{**asdict(item), "cited": item.evidence_id in cited_ids} for item in query_result.evidence]
        selected = ordered[0].evidence_id if ordered else None
        detail = evidence_markdown(selected, evidence_values) if selected else ""
        citations = citation_summary(query_result.answer, query_result.evidence)
        return (
            answer_with_page_citations(query_result.answer, query_result.evidence),
            f"✅ {summary}" + (f"\n\n{citations}" if citations else ""),
            evidence_rows,
            selected,
            detail,
            # [停用] 原始 GraphRAG Query Context 已停用（只顯示區塊名稱與筆數，資訊已由知識圖譜脈絡與 Evidence 取代）；恢復時取消註解並補回各回傳值中的 {}
            # querying.context_summary(query_result.context),
            evidence_values,
            gr.Group(visible=True),
            {
                "project_id": query_result.project_id, "query_id": query_result.query_id,
                "method": query_result.method, "answer": query_result.answer, "context": query_result.context,
            },
        )

    def render_query_graph(graph_source: dict | None, evidence_values: list | None) -> str:
        """Draw the entities, relationships and reports the shown answer used (F-82); only when opened."""
        if not graph_source:
            return query_graph_iframe(None)
        project_id = str(graph_source.get("project_id") or "")
        try:
            dataframes, _, _ = GraphIndexManager.instance().get(project_id, store.path_for(project_id))
            graph = build_query_graph(
                graph_source.get("answer"), graph_source.get("context"), graph_source.get("method"),
                dataframes, evidence_values,
            )
        except (ProjectError, OSError, ValueError, KeyError) as exc:
            return f"<p>❌ 無法產生知識圖譜脈絡：{html.escape(str(exc))}</p>"
        return query_graph_iframe(graph)

    def manual_query_history(project_id: str | None) -> list:
        """Manual Q&A records, newest first; untagged legacy records are included."""
        if not project_id:
            return []
        try:
            records = querying.history(project_id)
        except ProjectError:
            return []
        manual = [item for item in records if item.source in (None, "manual")]
        return list(reversed(manual))[:QUERY_HISTORY_LIMIT]

    def load_query_history(project_id: str | None):
        records = manual_query_history(project_id)
        rows = [
            [
                display_time(item.completed_at),
                item.question if len(item.question) <= 60 else item.question[:60] + "…",
                QUERY_METHOD_LABELS.get(item.method, item.method)
                + ("（自動）" if item.requested_method == "auto" else ""),
                item.status,
                round(item.duration_seconds, 1),
            ]
            for item in records
        ]
        return rows, [item.query_id for item in records]

    def clear_query_history(project_id: str | None, confirmed: bool):
        """Remove manual Q&A records only; AutoQA and portal records feed other reports."""
        if not confirmed:
            return load_query_history(project_id)
        if not project_id:
            raise gr.Error("請先開啟專案")
        try:
            removed = querying.clear_history(project_id, (None, "manual"))
        except ProjectError as exc:
            raise gr.Error(str(exc)) from exc
        gr.Info(f"已清除 {removed} 筆手動問答紀錄")
        return load_query_history(project_id)

    def select_query_history(project_id: str | None, query_ids: list[str], evt: gr.SelectData):
        row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
        query_id = query_ids[row] if query_ids and 0 <= row < len(query_ids) else None
        record = next(
            (item for item in manual_query_history(project_id) if item.query_id == query_id), None
        )
        if record is None:
            raise gr.Error("找不到這筆問答紀錄，請重新整理歷史清單")
        method = record.requested_method or record.method
        return (
            record.question,
            gr.update(value=method),
            gr.update(value=record.response_type),
            *query_result_outputs(record),
        )

    def evidence_markdown(evidence_id: str | None, evidence_values: list[dict[str, object]]) -> str:
        item = next((value for value in evidence_values or [] if value.get("evidence_id") == evidence_id), None)
        return evidence_detail_markdown(item, show_variant=True, cited=bool(item.get("cited"))) if item else ""

    def question_set_choices(project_id: str | None) -> list[tuple[str, str]]:
        if not project_id:
            return []
        try:
            return [(item.name, item.question_set_id) for item in question_sets.list(project_id)]
        except ProjectError:
            return []

    def review_view(project_id: str | None, question_set_id: str | None, index: int = 0):
        if not project_id or not question_set_id:
            return "", "", None, "", 0, gr.Number(value=1, maximum=1), "尚未選擇題目集"
        records = reviews.records(project_id, question_set_id)
        if not records:
            return "", "", None, "", 0, gr.Number(value=1, maximum=1), "題目集沒有題目"
        safe_index = min(max(int(index), 0), len(records) - 1)
        record = records[safe_index]
        progress = reviews.progress(project_id, question_set_id)
        question_text = f"### {record.question_id}\n\n{record.question}"
        answer_text = record.answer or f"*沒有回答（狀態：{record.answer_status}）*"
        progress_text = f"審查進度：{progress.reviewed} / {progress.total}｜目前第 {safe_index + 1} 題"
        return (
            question_text,
            answer_text,
            record.human_label,
            record.reviewer_note,
            safe_index,
            gr.Number(value=safe_index + 1, minimum=1, maximum=len(records)),
            progress_text,
        )

    def save_current_review(
        project_id: str,
        question_set_id: str,
        index: int,
        label: str | None,
        note: str,
        require_label: bool,
    ) -> str:
        if not label:
            if require_label:
                raise ProjectError("請先選擇正確性標籤")
            return ""
        records = reviews.records(project_id, question_set_id)
        if not records:
            raise ProjectError("題目集沒有題目")
        safe_index = min(max(int(index), 0), len(records) - 1)
        reviews.save(project_id, question_set_id, records[safe_index].question_id, label, note)
        return "已自動儲存目前評測"

    def navigate_review(
        project_id: str | None,
        question_set_id: str | None,
        index: int,
        label: str | None,
        note: str,
        offset: int,
        require_label: bool = False,
    ):
        if not project_id or not question_set_id:
            return *review_view(None, None), "❌ 請先選擇專案與題目集"
        try:
            saved = save_current_review(project_id, question_set_id, index, label, note, require_label)
            view = review_view(project_id, question_set_id, int(index) + offset)
        except ProjectError as exc:
            return *review_view(project_id, question_set_id, index), f"❌ {exc}"
        return *view, f"✅ {saved}" if saved else ""

    def jump_review(
        project_id: str | None,
        question_set_id: str | None,
        index: int,
        label: str | None,
        note: str,
        target_number: float,
    ):
        target_index = max(int(target_number or 1) - 1, 0)
        return navigate_review(project_id, question_set_id, index, label, note, target_index - int(index))

    def export_reviews(project_id: str | None, question_set_id: str | None):
        if not project_id or not question_set_id:
            return "❌ 請先選擇專案與題目集", None, None
        try:
            json_path, csv_path = reviews.export(project_id, question_set_id)
            json_path, csv_path = stage_downloads((json_path, csv_path))
        except ProjectError as exc:
            return f"❌ {exc}", None, None
        return "✅ 已匯出人工評測 JSON 與 CSV", str(json_path), str(csv_path)

    def source_rows(project_id: str | None) -> list[list[str | int]]:
        if not project_id:
            return []
        try:
            sources = ground_truth.available_sources(project_id)
        except ProjectError:
            return []
        seen: set[str] = set()
        rows: list[list[str | int]] = []
        for source in sources:
            if source.chunk_id in seen:
                continue
            seen.add(source.chunk_id)
            rows.append(
                [source.document_id, source.page, source.chunk_id, source.section_name, source.text]
            )
        return rows

    def ground_truth_set_view(project_id: str | None, question_set_id: str | None):
        if not project_id or not question_set_id:
            return gr.Dropdown(choices=[]), "", "[]", source_rows(project_id), ""
        try:
            question_set = question_sets.get(project_id, question_set_id)
        except ProjectError as exc:
            return gr.Dropdown(choices=[]), "", "[]", source_rows(project_id), f"❌ {exc}"
        choices = [(item.question_id, item.question_id) for item in question_set.questions]
        return gr.Dropdown(choices=choices), "", "[]", source_rows(project_id), ""

    def ground_truth_question_view(
        project_id: str | None,
        question_set_id: str | None,
        question_id: str | None,
    ):
        if not project_id or not question_set_id or not question_id:
            return "", "[]"
        question_set = question_sets.get(project_id, question_set_id)
        item = next((item for item in question_set.questions if item.question_id == question_id), None)
        if item is None:
            return "", "[]"
        evidence_json = json.dumps([asdict(value) for value in item.gold_evidence], ensure_ascii=False, indent=2)
        return f"### {item.question_id}\n\n{item.question}", evidence_json

    def save_ground_truth(
        project_id: str | None,
        question_set_id: str | None,
        question_id: str | None,
        evidence_json: str,
    ):
        if not project_id or not question_set_id or not question_id:
            return "❌ 請先選擇專案、題目集與題目", evidence_json
        try:
            value = json.loads(evidence_json)
        except json.JSONDecodeError as exc:
            return f"❌ JSON 格式錯誤：第 {exc.lineno} 行第 {exc.colno} 欄，{exc.msg}", evidence_json
        try:
            updated = ground_truth.save(project_id, question_set_id, question_id, value)
        except ProjectError as exc:
            return f"❌ {exc}", evidence_json
        item = next(item for item in updated.questions if item.question_id == question_id)
        normalized = json.dumps([asdict(gold) for gold in item.gold_evidence], ensure_ascii=False, indent=2)
        return f"✅ 已儲存 {len(item.gold_evidence)} 組 Gold Evidence", normalized

    def run_retrieval_evaluation(
        project_id: str | None,
        question_set_id: str | None,
        top_k: float,
        rerun_queries: bool,
        method: str,
    ):
        if not project_id or not question_set_id:
            return "❌ 請先選擇專案與題目集", "", [], gr.Dropdown(choices=[]), []
        try:
            result = retrieval_evaluation.evaluate(
                project_id,
                question_set_id,
                top_k=int(top_k),
                rerun_queries=rerun_queries,
                method=method,
            )
        except ProjectError as exc:
            return f"❌ {exc}", "", [], gr.Dropdown(choices=[]), []
        display_metric = lambda value: f"{value:.1%}" if value is not None else "不可計算"
        summary = (
            f"Evidence Hit Rate `{display_metric(result.evidence_hit_rate)}`｜"
            f"Evidence Precision `{display_metric(result.evidence_precision)}`｜"
            f"Document Hit Rate `{display_metric(result.document_hit_rate)}`｜"
            f"無檢索證據題數 `{result.no_evidence_question_count}`｜{result.retrieval_metrics_status}｜"
            f"平均延遲 `{result.average_latency_seconds if result.average_latency_seconds is not None else 'N/A'}` 秒"
        )
        item_values = [asdict(item) for item in result.items]
        rows = [
            [
                item.question_id,
                sum(len(gold.chunk_ids) or len(gold.pages) for gold in item.gold_evidence),
                len(item.retrieved_evidence),
                "是" if item.evidence_hit else ("否" if item.evidence_hit is False else "不可計算"),
                f"{item.evidence_precision:.1%}" if item.evidence_precision is not None else "不可計算",
                "是" if item.document_hit else ("否" if item.document_hit is False else "不可計算"),
            ]
            for item in result.items
        ]
        selector = gr.Dropdown(
            choices=[(item.question_id, item.question_id) for item in result.items],
            value=result.items[0].question_id if result.items else None,
        )
        return "✅ Retrieval 評估完成" + finished_stamp(), summary, rows, selector, item_values

    def retrieval_item_detail(question_id: str | None, items: list[dict[str, object]]):
        for item in items or []:
            if item.get("question_id") == question_id:
                return item
        return {}

    def export_retrieval_evaluation(project_id: str | None, question_set_id: str | None):
        if not project_id or not question_set_id:
            return "❌ 請先選擇專案與題目集", None, None
        try:
            json_path, csv_path = retrieval_evaluation.export(project_id, question_set_id)
            json_path, csv_path = stage_downloads((json_path, csv_path))
        except ProjectError as exc:
            return f"❌ {exc}", None, None
        return "✅ 已匯出 Retrieval 評估 JSON 與 CSV", str(json_path), str(csv_path)

    def run_automatic_evaluation(
        project_id: str | None,
        question_set_id: str | None,
        rerun_answers: bool,
        only_failures: bool,
    ):
        if not project_id or not question_set_id:
            return "❌ 請先選擇專案與題目集", "", [], gr.Dropdown(choices=[]), []
        try:
            result = automatic_evaluation.evaluate(
                project_id,
                question_set_id,
                rerun_answers=rerun_answers,
                only_previous_failures=only_failures,
            )
        except ProjectError as exc:
            return f"❌ {exc}", "", [], gr.Dropdown(choices=[]), []
        rows = [
            [
                item.question_id,
                _score_percent(item.score),
                item.judge_reason,
            ]
            for item in result.items
        ]
        values = [asdict(item) for item in result.items]
        first_id = result.items[0].question_id if result.items else None
        selector = gr.Dropdown(
            choices=[(item.question_id, item.question_id) for item in result.items],
            value=first_id,
        )
        summary = (
            f"模型 `{judge_model_label(result.model)}`｜Prompt `{result.prompt_version}`｜題數 {result.question_count}｜"
            f"平均分數 {_score_percent(result.average_score or 0)}"
        )
        return "✅ 自動評測完成（LLM Judge 結果仍需人工抽查）" + finished_stamp(), summary, rows, selector, values

    def automatic_evaluation_detail(question_id: str | None, items: list[dict[str, object]]):
        return next((item for item in items or [] if item.get("question_id") == question_id), {})

    def export_automatic_evaluation(project_id: str | None, question_set_id: str | None):
        if not project_id or not question_set_id:
            return "❌ 請先選擇專案與題目集", None, None
        try:
            json_path, csv_path = automatic_evaluation.export(project_id, question_set_id)
            json_path, csv_path = stage_downloads((json_path, csv_path))
        except ProjectError as exc:
            return f"❌ {exc}", None, None
        return "✅ 已匯出自動評測 JSON 與 CSV", str(json_path), str(csv_path)

    def automatic_qa_result_rows(question_set, judge, judge_error=None):
        """Rows of the 模型評測結果概覽 table; a failed evaluation still lists every question."""
        judge_error = judge_error or (judge.judge_error if judge else None)
        if not judge and not judge_error:
            return []
        judges = {item.question_id: item for item in judge.items} if judge else {}
        rows = []
        for question in question_set.questions:
            judged = judges.get(question.question_id)
            rows.append([
                question.question_id,
                _autoqa_source_cell(question), question.question, strip_citations(question.answer), question.reference_answer,
                _score_percent(judged.score) if judged else "",
                (_score_percent(judged.source_score) if judged.source_score is not None else "不適用") if judged else "",
                _score_percent(judged.final_score) if judged else "",
                autoqa_judge_scores(judged, judge.model) if judged else (
                    "待評測" if judge and getattr(judge, "stopped", False) else None
                ) or (
                    judge_error or question.error
                    or ("未啟用 LLM Judge" if judge and not judge.enable_llm_judge else "尚無評判結果")
                ),
                autoqa_strategy_cell(question_set, question),
            ])
        return rows

    def autoqa_item_judges(item, panel_model):
        return item.judges or (JudgeScore(str(panel_model), 1.0 if item.is_correct else 0.0, item.judge_reason),)

    def autoqa_judge_detail_models(judge):
        """Judge models that scored at least one question, in panel order."""
        if not judge:
            return []
        return list(dict.fromkeys(
            score.model for item in judge.items for score in autoqa_item_judges(item, judge.model)
        ))

    def autoqa_judge_detail_rows(question_set, judge, model):
        """One row per question with the selected judge model's score and reason."""
        if not judge or not judge.items or not model:
            return []
        judged = {item.question_id: item for item in judge.items}
        rows = []
        for question in question_set.questions:
            item = judged.get(question.question_id)
            if not item:
                continue
            for score in autoqa_item_judges(item, judge.model):
                if score.model != model:
                    continue
                rows.append([
                    question.question_id, _autoqa_source_cell(question), question.question,
                    strip_citations(question.answer), question.reference_answer,
                    _score_percent(score.score) if score.score is not None else "失敗",
                    score.reason or score.error or "—",
                    autoqa_strategy_cell(question_set, question),
                ])
        return rows

    def autoqa_classic_metric_rows(question_set, judge):
        """Per-question EM／F1／Term Hit／Term Coverage rows from the saved evaluation."""
        if not judge or not judge.classic_items:
            return []
        classic = {item.question_id: item for item in judge.classic_items}
        percent = lambda value: f"{value:.1%}" if value is not None else "—"
        rows = []
        for question in question_set.questions:
            item = classic.get(question.question_id)
            if not item:
                continue
            rows.append([
                question.question_id, _autoqa_source_cell(question), question.question,
                strip_citations(question.answer), question.reference_answer,
                percent(item.answer_em), percent(item.answer_f1),
                percent(item.answer_term_hit), percent(item.answer_term_coverage),
            ])
        return rows

    def autoqa_judge_detail_view(project_id, question_set_id, model):
        """Rows of the 各評審評分細節 table for the judge picked in the dropdown."""
        try:
            question_set = question_sets.get(project_id, question_set_id)
            judge = automatic_evaluation.last_result(project_id, question_set_id)
        except ProjectError:
            return gr.update(value=[], visible=False)
        rows = autoqa_judge_detail_rows(question_set, judge, model)
        return gr.update(value=rows, visible=bool(rows))

    def autoqa_result_tables(project_id, question_set_id, judge_rows, detail_model,
                             enable_llm_judge, enable_classic_metrics):
        """Show each ③ result table only when its checkbox is on; the judge table keeps its current rows."""
        if judge_rows is None:
            judge_rows = []
        elif hasattr(judge_rows, "itertuples"):
            judge_rows = list(judge_rows.itertuples(index=False, name=None))
        has_judge_rows = any(str(cell).strip() for row in judge_rows for cell in row)
        detail_rows, metric_rows, detail_models = [], [], []
        if (enable_llm_judge or enable_classic_metrics) and project_id and question_set_id:
            try:
                question_set = question_sets.get(project_id, question_set_id)
                judge = automatic_evaluation.last_result(project_id, question_set_id)
            except ProjectError:
                judge = None
            if judge and enable_llm_judge:
                detail_models = autoqa_judge_detail_models(judge)
                if detail_model not in detail_models:
                    detail_model = detail_models[0] if detail_models else None
                detail_rows = autoqa_judge_detail_rows(question_set, judge, detail_model)
            if judge and enable_classic_metrics:
                metric_rows = autoqa_classic_metric_rows(question_set, judge)
        return (
            gr.update(visible=bool(enable_llm_judge and has_judge_rows)),
            gr.update(visible=bool(detail_rows)),
            gr.update(
                choices=[(judge_model_label(model), model) for model in detail_models],
                value=detail_model if detail_models else None,
                visible=bool(detail_rows),
            ),
            gr.update(value=detail_rows, visible=bool(detail_rows)),
            gr.update(visible=bool(metric_rows)),
            gr.update(value=metric_rows, visible=bool(metric_rows)),
        )

    def autoqa_judge_scores(item, panel_model) -> str:
        """Markdown bullet list of each judge's score; reasons are in the 各評審評分細節 table."""
        judges = item.judges or (JudgeScore(str(panel_model), 1.0 if item.is_correct else 0.0),)
        lines = [
            f"* {judge_model_label(judge.model)} : {_score_percent(judge.score)}" if judge.score is not None
            else f"* {judge_model_label(judge.model)} : 失敗"
            for judge in judges
        ]
        if item.manual:
            lines.append("* 人工修改平均分數")
        return "\n".join(lines)

    def autoqa_summary_markup(question_set, judge, retrieval=None, retrieval_error=None,
                              answer_model=None, generation_model=None, notes=()) -> str:
        """One layout for every ③ summary: a title line, then one bullet per metric group."""
        total = len(question_set.questions)
        title = (
            f"**題目集：** {question_set.name}（{total} 題）｜"
            f"**檢索模式：** {autoqa_method_summary(question_set)}"
        )
        items = []
        if judge and judge.enable_llm_judge:
            score = _score_percent(judge.average_score) if judge.average_score is not None else "—"
            combined = (
                f"**{_score_percent(judge.average_combined_score)}**"
                if judge.average_combined_score is not None else "—"
            )
            source = (
                _score_percent(judge.average_source_score) if judge.average_source_score is not None else "不適用"
            )
            items.append(
                f"- **綜合分數：** {combined}（答對不看來源；已涵蓋正解但因補充內容判錯時，"
                f"依來源分數最多加 {judge.source_weight:.0%}；其餘只計 LLM）"
            )
            items.append(
                f"- **LLM Judge：** 平均分數 {score}（評判 {len(judge.items)}/{total} 題）｜"
                f"評審 {judge_model_label(judge.model)}"
            )
            items.append(f"- **引用來源：** 平均來源分數 {source}（回答引用頁 vs. 題目集答案來源，容許 ±1 頁）")
            panel = _judge_panel_markup(judge.judge_average_scores, judge.disagreement_count)
            if panel:
                items.append(f"- **評審比較：** {panel}")
        if judge and judge.enable_classic_metrics:
            em = f"{judge.average_answer_em:.1%}" if judge.average_answer_em is not None else "—"
            f1 = f"{judge.average_answer_f1:.1%}" if judge.average_answer_f1 is not None else "—"
            term_hit = f"{judge.average_answer_term_hit:.1%}" if judge.average_answer_term_hit is not None else "—"
            term_coverage = (
                f"{judge.average_answer_term_coverage:.1%}" if judge.average_answer_term_coverage is not None else "—"
            )
            items.append(
                f"- **傳統指標：** Average EM {em}｜Average F1 {f1}｜"
                f"Average Term Hit {term_hit}｜Average Term Coverage {term_coverage}"
            )
        if retrieval:
            metrics = (retrieval.evidence_hit_rate, retrieval.evidence_precision, retrieval.document_hit_rate)
            if all(value is None for value in metrics):
                status = retrieval.retrieval_metrics_status
                if status.startswith("不可計算："):
                    status = f"不可計算（{status.removeprefix('不可計算：')}）"
                items.append(f"- **Retrieval：** {status}")
            else:
                show = lambda value: f"{value:.1%}" if value is not None else "不可計算"
                latency = (
                    f"｜平均延遲 {retrieval.average_latency_seconds:.2f}s"
                    if retrieval.average_latency_seconds is not None else ""
                )
                items.append(
                    f"- **Retrieval：** Evidence Hit Rate {show(metrics[0])}｜"
                    f"Evidence Precision {show(metrics[1])}｜Document Hit Rate {show(metrics[2])}{latency}"
                )
        elif retrieval_error:
            items.append(f"- **Retrieval：** {retrieval_error}")
        models = [f"生題 {generation_model}"] if generation_model and generation_model != "—" else []
        # The recorded model, not the one now selected on the page, which may have changed since.
        answer_model = answer_model_summary(question_set.questions) or answer_model
        if answer_model:
            models.append(f"回答 {answer_model}")
        cost_line = autoqa_cost_line(question_set)
        if cost_line:
            items.append(cost_line)
        if models:
            items.append("- **模型：** " + "｜".join(models))
        if not judge:
            items.append("- 尚無已儲存的評判結果")
        items.extend(f"- **提醒：** {note}" for note in notes if note)
        return title + ("\n\n" + "\n".join(items) if items else "")

    def autoqa_cost_line(question_set):
        """Search cost of the saved answers; empty when the answers predate cost recording."""
        cost = question_set_cost(question_set.questions)
        parts = []
        if cost["average_search_count"] is not None:
            parts.append(f"平均搜尋 {cost['average_search_count']:.2f} 次")
        if cost["average_llm_call_count"] is not None:
            parts.append(f"平均 LLM 呼叫 {cost['average_llm_call_count']:.2f} 次")
        if cost["average_total_tokens"] is not None:
            parts.append(
                f"平均 {cost['average_total_tokens']:,.0f} Token（{cost['measured_query_count']} 題有用量）"
            )
        if cost["first_choice_hit_rate"] is not None:
            detail = "、".join(
                f"{QUERY_METHOD_LABELS.get(method, method)} {bucket['found']}/{bucket['first']}"
                for method, bucket in cost["first_choice_by_method"].items()
            )
            parts.append(f"路由首選命中 {cost['first_choice_hit_rate']:.0%}（{detail}）")
        return "- **搜尋成本：** " + "｜".join(parts) if parts else ""

    def autoqa_strategy_cell(question_set, question):
        if not question.routed_method:
            return QUERY_METHOD_LABELS.get(question_set.method, question_set.method)
        label = QUERY_METHOD_LABELS.get(question.routed_method, question.routed_method)
        return f"自動 → {label}" + (f"：{question.routing_reason}" if question.routing_reason else "")

    def autoqa_method_summary(question_set):
        """Name the saved strategy; for auto, also count which strategy each question was routed to."""
        if question_set.method != "auto":
            return QUERY_METHOD_LABELS.get(question_set.method, question_set.method)
        counts = {}
        for item in question_set.questions:
            if item.routed_method:
                counts[item.routed_method] = counts.get(item.routed_method, 0) + 1
        detail = "、".join(
            f"{QUERY_METHOD_LABELS.get(method, method)} {count} 題" for method, count in counts.items()
        )
        return "自動" + (f"（{detail}）" if detail else "")

    def autoqa_question_set_choices(project_id, selected_id):
        if not project_id:
            return gr.update(choices=[], value=None)
        try:
            saved_sets = question_sets.list(project_id)
        except ProjectError:
            return gr.update(choices=[], value=None)
        choices = []
        for item in saved_sets:
            created = display_time(item.imported_at, "%Y-%m-%d %H:%M")
            choices.append((
                f"{item.name}｜{len(item.questions)} 題｜{created}｜{item.question_set_id[:8]}",
                item.question_set_id,
            ))
        ids = {value for _label, value in choices}
        choices += [(AUTOQA_IMPORT_LABEL, AUTOQA_IMPORT_OPTION), (AUTOQA_GENERATE_LABEL, AUTOQA_GENERATE_OPTION)]
        return gr.update(choices=choices, value=selected_id if selected_id in ids else None)

    def select_autoqa_question_set(project_id, selected):
        """Load a saved question set; the import/generate options only reveal their section."""
        if not selected or selected in AUTOQA_ACTION_OPTIONS:
            return (gr.skip(),) * 8
        return automatic_qa_saved_view(project_id, selected)

    def autoqa_question_set_section_views(project_id, selected):
        """Import and generate sections show only when their option is chosen; generation also
        stays visible while it runs so its stop button can be reached after a reload."""
        saved = bool(selected) and selected not in AUTOQA_ACTION_OPTIONS
        generating = selected == AUTOQA_GENERATE_OPTION or jobs.is_running(project_id, "qa_generate")
        return (
            gr.update(visible=selected == AUTOQA_IMPORT_OPTION),
            gr.update(visible=generating),
            gr.update(visible=saved),
            gr.update(visible=saved),
            # The previous set's questions are hidden while importing or generating; loading a set
            # (including the new one) shows the table again with its rows.
            gr.update(visible=False) if selected in AUTOQA_ACTION_OPTIONS else gr.skip(),
        )

    def autoqa_question_rows(question_set):
        rows = []
        for item in question_set.questions:
            question_sources = item.question_source_evidence or item.gold_evidence
            answer_sources = item.answer_source_evidence or item.gold_evidence
            rows.append([
                item.question_id,
                item.question,
                item.reference_answer,
                format_autoqa_sources(question_sources),
                format_autoqa_sources(answer_sources),
            ])
        return rows

    def autoqa_rows_update(rows):
        return gr.update(value=rows, visible=bool(rows))

    def format_autoqa_sources(evidence):
        return "；".join(
            f"{item.document_name or item.document_id}: {', '.join(str(page) for page in item.pages)}"
            for item in evidence
        )

    def parse_autoqa_sources(value, existing):
        text = str(value or "").strip()
        if not text:
            return ()
        if text.startswith("["):
            try:
                records = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ProjectError("來源欄位 JSON 格式錯誤") from exc
            parsed = QuestionSetService._parse_source_pages(records, "source_records")
        else:
            parsed = []
            for record in text.replace("\n", "；").split("；"):
                record = record.strip()
                if not record:
                    continue
                if ":" not in record:
                    raise ProjectError("來源格式請使用「文件名稱: 頁碼, 頁碼」")
                document_name, page_text = record.rsplit(":", 1)
                document_name = document_name.strip()
                pages = []
                try:
                    pages = [int(page.strip()) for page in page_text.split(",") if page.strip()]
                except ValueError as exc:
                    raise ProjectError("來源頁碼請以逗號分隔正整數") from exc
                if not document_name or not pages or any(page < 1 for page in pages):
                    raise ProjectError("來源格式請使用「文件名稱: 頁碼, 頁碼」")
                old = next(
                    (source for source in existing if source.document_name == document_name or source.document_id == document_name),
                    None,
                )
                parsed.append(GoldEvidence(
                    old.document_id if old else document_name,
                    tuple(dict.fromkeys(pages)),
                    old.chunk_ids if old else (),
                    document_name,
                ))
        result = []
        for item in parsed:
            previous = next(
                (source for source in existing if source.document_id == item.document_id and source.pages == item.pages),
                None,
            )
            result.append(GoldEvidence(
                item.document_id,
                item.pages,
                previous.chunk_ids if previous else item.chunk_ids,
                item.document_name,
            ))
        return tuple(result)

    def save_autoqa_edits(project_id, question_set_id, rows):
        if not project_id or not question_set_id:
            raise ProjectError("請先生成或匯入題目集")
        current = question_sets.get(project_id, question_set_id)
        by_id = {item.question_id: item for item in current.questions}
        shown_rows = {row[0]: row for row in autoqa_question_rows(current)}
        updated = []
        changed = False
        if rows is None:
            editable_rows = []
        elif hasattr(rows, "itertuples"):
            editable_rows = rows.itertuples(index=False, name=None)
        else:
            editable_rows = list(rows)
        for row in editable_rows:
            if len(row) < 5:
                raise ProjectError("編輯表格欄位不完整")
            question_id = str(row[0])
            if question_id not in by_id:
                raise ProjectError(f"題目集找不到題號：{question_id}")
            old = by_id[question_id]
            # Cells equal to what the table showed keep the stored values untouched, so an
            # unedited row (or source cell) is never rewritten through the text round trip.
            edited = [str(value or "").strip() for value in row[1:5]]
            shown = [str(value or "").strip() for value in shown_rows[question_id][1:5]]
            if edited == shown:
                updated.append(old)
                continue
            changed = True
            question_edited = edited[2] != shown[2]
            answer_edited = edited[3] != shown[3]
            question_sources = (
                parse_autoqa_sources(row[3], old.question_source_evidence or old.gold_evidence)
                if question_edited else old.question_source_evidence
            )
            answer_sources = (
                parse_autoqa_sources(row[4], old.answer_source_evidence or old.gold_evidence)
                if answer_edited else old.answer_source_evidence
            )
            source_documents = (
                tuple(dict.fromkeys(
                    source.document_id for source in (
                        *(question_sources or old.gold_evidence), *(answer_sources or old.gold_evidence)
                    )
                ))
                if question_edited or answer_edited else old.source_documents
            )
            # A scope inferred from the old answer sources follows the edited sources; a hand-set scope stays.
            rescope = answer_edited and (old.answer_scope_inferred or not old.answer_scope)
            new_scope = infer_answer_scope(answer_sources) if rescope else old.answer_scope
            updated.append(replace(
                old,
                question=edited[0],
                reference_answer=edited[1],
                gold_evidence=answer_sources if answer_edited else old.gold_evidence,
                question_source_evidence=question_sources,
                answer_source_evidence=answer_sources,
                source_documents=source_documents,
                answer_scope=new_scope,
                answer_scope_inferred=bool(new_scope) if rescope else old.answer_scope_inferred,
            ))
        if not changed:
            return current
        return question_sets.update_questions(project_id, question_set_id, updated)

    def automatic_qa_summary(report):
        notes = [report.judge_error or (report.judge.judge_error if report.judge else None)]
        if report.generation_errors:
            notes.append("部分 PDF 生題未完成：" + "；".join(report.generation_errors))
        return autoqa_summary_markup(
            report.question_set, report.judge, report.retrieval, report.retrieval_error,
            answer_model=report.answer_model, generation_model=report.generation_model, notes=notes,
        )

    def automatic_qa_saved_view(project_id, question_set_id=None):
        if not project_id:
            return "請先於「專案與連線設定」開啟專案", autoqa_rows_update([]), "", "", autoqa_rows_update([]), "尚未生成回答。", gr.update(interactive=False), DEFAULT_EXPERIMENT_RESPONSE_TYPE
        try:
            saved_sets = question_sets.list(project_id)
            if not saved_sets:
                return "此專案尚無已儲存的自動問答題目集", autoqa_rows_update([]), "", "", autoqa_rows_update([]), "尚未生成回答。", gr.update(interactive=False), DEFAULT_EXPERIMENT_RESPONSE_TYPE
            question_set = next(
                (item for item in saved_sets if item.question_set_id == question_set_id), saved_sets[0]
            )
            judge = automatic_evaluation.last_result(project_id, question_set.question_set_id)
            retrieval = retrieval_evaluation.last_result(project_id, question_set.question_set_id)
        except ProjectError as exc:
            return f"❌ 載入自動問答資料失敗：{exc}", autoqa_rows_update([]), "", "", autoqa_rows_update([]), "載入失敗。", gr.update(interactive=False), DEFAULT_EXPERIMENT_RESPONSE_TYPE

        result_rows = automatic_qa_result_rows(question_set, judge)
        answers_ready = bool(question_set.questions) and all(
            item.status == "COMPLETED" and item.answer.strip()
            for item in question_set.questions
        )

        summary = autoqa_summary_markup(
            question_set, judge, retrieval, notes=[judge.judge_error if judge else None]
        )
        return (
            (
                f"✅ 已載入題目集「{question_set.name}」及已儲存的測試資料"
                if question_set.question_set_id == question_set_id
                else f"✅ 已自動載入最近題目集「{question_set.name}」及已儲存的測試資料"
            ),
            autoqa_rows_update(autoqa_question_rows(question_set)),
            question_set.question_set_id,
            summary,
            autoqa_rows_update(result_rows),
            "✅ 已載入完成的回答，可以開始評測。" if answers_ready else "尚未生成完成所有回答。",
            gr.update(interactive=answers_ready),
            question_set.response_type,
        )

    def delete_autoqa_question_set(project_id, question_set_id, confirmed):
        """Delete the selected question set with its saved evaluation records, then show the latest one."""
        unchanged = (gr.skip(),) * 8
        if not project_id or not question_set_id or question_set_id in AUTOQA_ACTION_OPTIONS:
            return "❌ 請先在「題目集」選擇要刪除的題目集", *unchanged, False
        if not confirmed:
            return gr.skip(), *unchanged, False
        busy = [
            JOB_BUTTON_LABELS[kind][0]
            for kind in ("qa_generate", "qa_answer", "qa_evaluate", "retrieval_answer", "retrieval_evaluate")
            if jobs.is_running(project_id, kind)
        ]
        if busy:
            return f"❌ 「{'、'.join(busy)}」執行中，請等待完成或停止後再刪除題目集", *unchanged, False
        try:
            question_set = question_sets.get(project_id, question_set_id)
            if retrieval_experiments.uses_question_set(project_id, question_set_id):
                return (
                    f"❌ 題目集「{question_set.name}」正用於「4 檢索實驗」，請先在該分頁取消選取並按「使用所選題目集」後再刪除",
                    *unchanged, False,
                )
            question_sets.delete(project_id, question_set_id)
            runs = store.path_for(project_id) / "runs"
            for name in (f"automatic-evaluation-{question_set_id}.json", f"retrieval-evaluation-{question_set_id}.json"):
                (runs / name).unlink(missing_ok=True)
            history = history_directory(store.path_for(project_id), question_set_id)
            if history.is_dir():
                shutil.rmtree(history)
        except (ProjectError, OSError) as exc:
            return f"❌ 刪除題目集失敗：{exc}", *unchanged, False
        _message, *view = automatic_qa_saved_view(project_id)
        return f"✅ 已刪除題目集「{question_set.name}」", *view, False

    def automatic_qa_metric_flag_values(project_id, question_set_id=None):
        if not project_id or not question_set_id:
            return True, False
        result = automatic_evaluation.last_result(project_id, question_set_id)
        if result is None:
            return True, False
        return result.enable_llm_judge, result.enable_classic_metrics

    def experiment_view(project_id: str | None, message: str = ""):
        if not project_id:
            return (
                message or "請先在「專案與連線設定」開啟專案", [], gr.update(value=[], visible=False),
                gr.update(value=[], visible=False), gr.update(value=[], visible=False), gr.update(value=[], visible=False), 5,
                judge_model_update(),
                "尚未生成答案。", gr.update(interactive=False), "strict",
            )
        try:
            state = retrieval_experiments.load(project_id)
            question_set_ids = retrieval_experiments._normalize_question_set_ids(
                state.get("question_set_ids", state.get("question_set_id", ""))
            )
            datasets = [question_sets.get(project_id, item) for item in question_set_ids]
            question_rows = []
            question_by_key = {}
            question_entries = []
            for question_set in datasets:
                for item in question_set.questions:
                    question_by_key[(question_set.question_set_id, item.question_id)] = item
                    question_entries.append((question_set.question_set_id, item))
                    question_sources = item.question_source_evidence or item.gold_evidence
                    answer_sources = item.answer_source_evidence or item.gold_evidence
                    question_rows.append([
                        f"{question_set.name} ({question_set.question_set_id[:8]})",
                        item.question_id, item.question, item.reference_answer,
                        format_autoqa_sources(question_sources), format_autoqa_sources(answer_sources),
                    ])
            run = state.get("run") or {}
            raw_results = run.get("results", [])
            configured_groups = state.get("groups", [])
            group_by_id = {item.get("group_id"): item for item in configured_groups}
            expected_answers = len(group_by_id) * len(question_entries)
            has_all_answers = expected_answers > 0 and len(raw_results) == expected_answers and all(
                str(item.get("actual_answer", "") or "").strip()
                for item in raw_results
            )
            run_dataset_ids = retrieval_experiments._normalize_question_set_ids(
                run.get("question_set_ids", run.get("question_set_id", ""))
            )
            answers_match_settings = has_all_answers and all(
                item.get("group_id") in group_by_id
                and item.get("answer_model") == group_by_id[item.get("group_id")].get("answer_model")
                and item.get("method") == group_by_id[item.get("group_id")].get("method")
                and item.get("response_type", DEFAULT_EXPERIMENT_RESPONSE_TYPE)
                == group_by_id[item.get("group_id")].get("response_type", DEFAULT_EXPERIMENT_RESPONSE_TYPE)
                and item.get("answer_reasoning_effort", DEFAULT_REASONING_EFFORT)
                == group_by_id[item.get("group_id")].get("answer_reasoning_effort", DEFAULT_REASONING_EFFORT)
                and (item.get("dataset_id") or (run_dataset_ids[0] if len(run_dataset_ids) == 1 else ""),
                     item.get("question_id")) in question_by_key
                and item.get("question") == question_by_key[(
                    item.get("dataset_id") or (run_dataset_ids[0] if len(run_dataset_ids) == 1 else ""),
                    item.get("question_id"),
                )].question
                and item.get("correct_answer") == question_by_key[(
                    item.get("dataset_id") or (run_dataset_ids[0] if len(run_dataset_ids) == 1 else ""),
                    item.get("question_id"),
                )].reference_answer
                for item in raw_results
            )
            answers_ready = (
                run_dataset_ids == question_set_ids
                and has_all_answers
                and answers_match_settings
            )
            if run.get("status") == "answers_partial":
                generation_status = "⚠️ 答案生成未全部完成；請重新執行檢索並生成答案。"
            elif answers_ready:
                generation_status = "✅ 已保存所有組別的答案，可以進行評測。"
            elif has_all_answers:
                generation_status = "⚠️ 題目或實驗組設定已變更；請重新檢索並生成答案。"
            elif run.get("status") in {"generating_answers", "running"}:
                generation_status = "⏳ 答案生成尚在執行中。"
            else:
                generation_status = "尚未完成檢索並生成所有答案。"
            strategy_labels = EXPERIMENT_STRATEGY_LABELS
            summaries = [
                [
                    item.get("group_name"),
                    strategy_labels.get(
                        item.get("method") or item.get("retrieval_mode") or item.get("strategy"),
                        item.get("method") or item.get("retrieval_mode") or item.get("strategy") or "未設定",
                    ),
                    item.get("answer_model"), judge_model_label(item.get("judge_model")),
                    item.get("question_count"), item.get("completed_count"),
                    f"{item['score_accuracy']:.1%}" if item.get("score_accuracy") is not None else "—",
                    f"{item['average_source_score']:.1%}" if item.get("average_source_score") is not None else "不適用",
                    f"{item['combined_score_accuracy']:.1%}" if item.get("combined_score_accuracy") is not None else "—",
                    f"{item['evidence_hit_rate']:.1%}" if item.get("evidence_hit_rate") is not None else "不可計算",
                    f"{item['evidence_precision']:.1%}" if item.get("evidence_precision") is not None else "不可計算",
                    f"{item['document_hit_rate']:.1%}" if item.get("document_hit_rate") is not None else "不可計算",
                    item.get("no_evidence_question_count", 0),
                    f"{item['average_latency_seconds']:.2f}" if item.get("average_latency_seconds") is not None else "—",
                    f"{item['p95_latency_seconds']:.2f}" if item.get("p95_latency_seconds") is not None else "—",
                    f"{item['average_search_steps']:.2f}" if item.get("average_search_steps") is not None else "—",
                    (
                        f"{item['average_llm_calls']:.2f}" if item.get("average_llm_calls") is not None
                        else f"{item['average_agent_model_calls']:.2f}（僅 Agent）"
                        if item.get("average_agent_model_calls") is not None else "—"
                    ),
                    f"{item['average_total_tokens']:,.0f}" if item.get("average_total_tokens") is not None else "—",
                    f"{item['first_choice_hit_rate']:.1%}" if item.get("first_choice_hit_rate") is not None else "—",
                    f"{item['average_answer_em']:.1%}" if item.get("average_answer_em") is not None else "—",
                    f"{item['average_answer_f1']:.1%}" if item.get("average_answer_f1") is not None else "—",
                    f"{item['average_answer_term_hit']:.1%}" if item.get("average_answer_term_hit") is not None else "—",
                    f"{item['average_answer_term_coverage']:.1%}" if item.get("average_answer_term_coverage") is not None else "—",
                ]
                for item in run.get("groups", [])
            ]
            dataset_summaries = _experiment_dataset_summary_rows(
                run, configured_groups, datasets
            )
            ordered_raw_results = _sort_experiment_results(
                raw_results, configured_groups, question_entries, question_set_ids
            )
            results = [
                [
                    *_experiment_question_cells(item),
                    _experiment_grade_label(item.get("evaluation_result")) if item.get("evaluation_result") not in (None, "待評測") else "",
                    _experiment_judge_cell(item),
                    _experiment_strategy_cell(item, strategy_labels),
                    _experiment_trace_cell(item.get("execution_trace", {})),
                ]
                for item in ordered_raw_results
                if str(item.get("actual_answer", "") or "").strip()
                or item.get("evaluation_result") not in (None, "待評測")
            ]
            status = message or (
                f"最近實驗狀態：{run.get('status', '尚未執行')}｜資料集：{run.get('question_set_name', '尚未匯入')}"
            )
            panel_lines = [
                f"{item.get('group_name')}：{panel}"
                for item in run.get("groups", [])
                if (panel := _judge_panel_markup(item.get("judge_average_scores"), item.get("judge_disagreement_count"), scale=2))
            ]
            if panel_lines:
                status += "\n\n**評審分數：** " + "；".join(panel_lines)
            # 摘要與逐題結果等評測完才顯示；傳統指標與搜尋成本欄位只在有值時出現
            evaluated = bool(results)
            show_classic = bool(run.get("enable_classic_metrics"))
            show_cost = any(
                item.get(key) is not None
                for item in run.get("groups", [])
                for key in ("average_search_steps", "average_llm_calls", "average_agent_model_calls")
            )
            return (
                status, question_set_ids, gr.update(value=question_rows, visible=bool(question_rows)),
                experiment_summary_update(
                    EXPERIMENT_SUMMARY_HEADERS, summaries, evaluated,
                    drop=(() if show_cost else EXPERIMENT_COST_HEADERS)
                    + (() if show_classic else EXPERIMENT_CLASSIC_HEADERS),
                ),
                experiment_summary_update(
                    EXPERIMENT_DATASET_SUMMARY_HEADERS, dataset_summaries, evaluated,
                    drop=() if show_classic else EXPERIMENT_CLASSIC_HEADERS,
                ),
                gr.update(value=results, visible=evaluated), state.get("max_concurrency", 5),
                judge_model_update(state.get("judge_model")),
                generation_status, gr.update(interactive=answers_ready), state.get("evaluation_mode", "strict"),
            )
        except ProjectError as exc:
            return (f"❌ {exc}", [], gr.update(value=[], visible=False), gr.update(value=[], visible=False), gr.update(value=[], visible=False), gr.update(value=[], visible=False), 5,
                    judge_model_update(),
                    "載入實驗狀態失敗。", gr.update(interactive=False), "strict")

    def experiment_ordered_results(project_id):
        """Saved run results in the same order as the 逐題實驗結果 table."""
        state = retrieval_experiments.load(project_id)
        question_set_ids = retrieval_experiments._normalize_question_set_ids(
            state.get("question_set_ids", state.get("question_set_id", ""))
        )
        question_entries = [
            (question_set.question_set_id, item)
            for question_set in (question_sets.get(project_id, value) for value in question_set_ids)
            for item in question_set.questions
        ]
        raw_results = (state.get("run") or {}).get("results", [])
        return _sort_experiment_results(raw_results, state.get("groups", []), question_entries, question_set_ids)

    def experiment_judge_detail_view(project_id, model):
        try:
            results = experiment_ordered_results(project_id) if project_id else []
        except ProjectError:
            results = []
        rows = _experiment_judge_detail_rows(results, model, EXPERIMENT_STRATEGY_LABELS)
        return gr.update(value=rows, visible=bool(rows))

    def experiment_result_tables(project_id, detail_model, enable_llm_judge, enable_classic_metrics):
        """Show the ④ judge-detail and classic-metric tables only when their checkbox is on."""
        try:
            results = experiment_ordered_results(project_id) if project_id else []
        except ProjectError:
            results = []
        detail_models = _experiment_judge_detail_models(results) if enable_llm_judge else []
        if detail_model not in detail_models:
            detail_model = detail_models[0] if detail_models else None
        detail_rows = _experiment_judge_detail_rows(results, detail_model, EXPERIMENT_STRATEGY_LABELS) if detail_model else []
        metric_rows = _experiment_classic_metric_rows(results) if enable_classic_metrics else []
        category_rows = []
        if project_id and results:
            try:
                run = retrieval_experiments.load(project_id).get("run") or {}
                category_rows = _experiment_category_rows(retrieval_experiments.category_breakdown(
                    run, retrieval_experiments._run_question_sets(project_id, run),
                ))
            except ProjectError:
                category_rows = []
        # Shown only after judging, like the other summaries; unclassified question sets have no rows.
        category_visible = bool(category_rows) and any(
            item.get("evaluation_result") not in (None, "待評測") for item in results
        )
        return (
            gr.update(value=category_rows, visible=category_visible),
            gr.update(visible=bool(detail_rows)),
            gr.update(
                choices=[(judge_model_label(model), model) for model in detail_models],
                value=detail_model, visible=bool(detail_rows),
            ),
            gr.update(value=detail_rows, visible=bool(detail_rows)),
            gr.update(visible=bool(metric_rows)),
            gr.update(value=metric_rows, visible=bool(metric_rows)),
        )

    def experiment_progress_markup(completed: int, total: int, status: str) -> str:
        total = max(int(total), 0)
        completed = min(max(int(completed), 0), total) if total else 0
        percent = round(completed * 100 / total) if total else 0
        maximum = max(total, 1)
        return (
            '<div style="width:100%;padding:0.25rem 0">'
            f'<progress value="{completed}" max="{maximum}" '
            'style="width:100%;height:1rem;accent-color:var(--color-accent)"></progress>'
            '<div style="display:flex;justify-content:space-between;gap:1rem">'
            f'<span>已處理 {completed} / {total} 題</span><span>{percent}%｜{status}</span></div></div>'
        )

    def experiment_progress_update(completed: int, total: int, status: str, visible: bool = True):
        """進度條只在開始生成答案後顯示。"""
        return gr.update(value=experiment_progress_markup(completed, total, status), visible=visible)

    hidden_progress = gr.update(visible=False)

    def open_project_progress_update(completed: int, total: int, stage: str):
        percent = round(completed * 100 / total) if total else 0
        return gr.update(
            visible=True,
            value=(
                '<div style="width:100%;padding:0.25rem 0">'
                f'<progress value="{completed}" max="{max(total, 1)}" '
                'style="width:100%;height:1rem;accent-color:var(--color-accent)"></progress>'
                '<div style="display:flex;justify-content:space-between;gap:1rem">'
                f'<span>⏳ {html.escape(stage)}</span><span>{completed} / {total} 步驟｜{percent}%</span></div></div>'
            ),
        )

    def open_project_finished(project_id: str | None, message: str):
        """全部分頁載入完成才顯示「已開啟」，並收起進度條。"""
        if project_id and (message or "").startswith("⏳"):
            message = f"✅ 已開啟專案 {project_id}，後續分頁將使用此專案"
        return hidden_progress, message

    def stream_with_progress(task, render, job: Job | None = None):
        """在背景執行 task(report)，每次 report(...) 時 yield render(...)，最後回傳 task 的結果。

        有 job 時工作結束才解除登記；頁面重新整理只會停止 yield，背景工作仍可被停止鍵停止。"""
        updates: queue.Queue = queue.Queue()
        outcome: dict[str, object] = {}

        def target() -> None:
            try:
                outcome["value"] = task(lambda *args: updates.put(args))
            except BaseException as exc:
                outcome["error"] = exc

        worker = start_worker(job, target)
        while worker.is_alive() or not updates.empty():
            try:
                yield render(*updates.get(timeout=0.5))
            except queue.Empty:
                continue
        worker.join()
        if "error" in outcome:
            raise outcome["error"]
        return outcome["value"]

    def experiment_evaluation_progress_for_project(project_id: str | None):
        if not project_id:
            return hidden_progress
        try:
            run = retrieval_experiments.load(project_id).get("run")
            if not isinstance(run, dict):
                return hidden_progress
            judged = sum(
                RetrievalExperimentService._parse_grade(item.get("evaluation_result")) is not None
                for item in run.get("results", [])
            )
            status = {"evaluating": "評測中", "completed": "評測完成", "stopped": "已停止"}.get(
                str(run.get("status", ""))
            )
            if status is None or (not judged and status != "評測中"):
                return hidden_progress
            total = len(run.get("groups", [])) * int(run.get("question_count", 0))
            return experiment_progress_update(judged, total, status)
        except (ProjectError, TypeError, ValueError):
            return hidden_progress

    def experiment_progress_views(project_id: str | None):
        return experiment_progress_for_project(project_id), experiment_evaluation_progress_for_project(project_id)

    def experiment_progress_for_project(project_id: str | None):
        if not project_id:
            return experiment_progress_update(0, 0, "請先開啟專案", visible=False)
        try:
            state = retrieval_experiments.load(project_id)
            run = state.get("run")
            if not isinstance(run, dict):
                return experiment_progress_update(0, 0, "尚未開始", visible=False)
            status = {
                "generating_answers": "答案生成中",
                "answers_completed": "答案生成完成",
                "answers_partial": "部分完成",
                "stopped": "已停止",
                "completed": "實驗完成",
                "evaluating": "評測中",
                "running": "執行中",
            }.get(str(run.get("status", "")), "準備中")
            total = len(run.get("groups", [])) * int(run.get("question_count", 0))
            return experiment_progress_update(len(run.get("results", [])), total, status)
        except (ProjectError, TypeError, ValueError):
            return experiment_progress_update(0, 0, "尚未開始", visible=False)

    def resolve_experiment_question_set_id(project_id: str, question_set_id: str | list[str] | None) -> list[str]:
        """Prefer the project's persisted datasets over stale/empty browser State."""
        state = retrieval_experiments.load(project_id)
        saved_ids = retrieval_experiments._normalize_question_set_ids(
            state.get("question_set_ids", state.get("question_set_id", ""))
        )
        selected_ids = retrieval_experiments._normalize_question_set_ids(question_set_id)
        resolved_ids = saved_ids or selected_ids
        if not resolved_ids:
            raise ProjectError("此專案尚未匯入題目集，請先匯入 JSON 或 CSV 題目集")
        return resolved_ids

    def import_experiment_questions(project_id: str | None, filepaths: str | list[str] | None):
        if not project_id or not filepaths:
            return experiment_view(project_id, "❌ 請先開啟專案並選擇 JSON 或 CSV 題目集")
        try:
            selected_files = filepaths if isinstance(filepaths, list) else [filepaths]
            imported, import_errors = retrieval_experiments.import_question_sets_with_errors(
                project_id, selected_files
            )
        except (ProjectError, OSError) as exc:
            return experiment_view(project_id, f"❌ 題目集匯入失敗：{exc}")
        if not imported:
            details = "\n- ".join(import_errors) or "沒有可匯入的題目集"
            return experiment_view(project_id, f"❌ 題目集匯入失敗：\n- {details}")
        details = "、".join(
            f"{item.name}（{len(item.questions)} 題"
            + (f"；{design}" if (design := _question_design_summary(item.questions)) else "")
            + "）"
            for item in imported
        )
        message = f"✅ 已匯入並加入實驗：{details}"
        if import_errors:
            message += "\n⚠️ 以下檔案未匯入：\n- " + "\n- ".join(import_errors)
        return experiment_view(project_id, message)

    def experiment_question_set_choices(project_id, applied_ids):
        """All saved question sets plus the import option; the value is the applied selection."""
        choices = autoqa_question_set_choices(project_id, None).get("choices", [])
        saved = [(label, value) for label, value in choices if value not in AUTOQA_ACTION_OPTIONS]
        ids = {value for _label, value in saved}
        return gr.update(
            choices=[*saved, (AUTOQA_IMPORT_LABEL, EXPERIMENT_IMPORT_OPTION)],
            value=[item for item in (applied_ids or []) if item in ids],
        )

    def experiment_selector_input(selected):
        """Choosing the import option opens the upload area and drops the option from the selection."""
        selected = list(selected or [])
        if EXPERIMENT_IMPORT_OPTION not in selected:
            return gr.skip(), gr.skip()
        return gr.update(value=[item for item in selected if item != EXPERIMENT_IMPORT_OPTION]), gr.update(visible=True)

    def experiment_has_results(project_id):
        if not project_id:
            return False
        try:
            return bool(retrieval_experiments.load(project_id).get("run"))
        except ProjectError:
            return False

    def experiment_jobs_running(project_id):
        return [
            JOB_BUTTON_LABELS[kind][0] for kind in ("retrieval_answer", "retrieval_evaluate")
            if jobs.is_running(project_id, kind)
        ]

    def apply_experiment_question_sets(project_id, selected, confirmed):
        if not confirmed:
            return (gr.skip(),) * 11
        if not project_id:
            return experiment_view(project_id)
        busy = experiment_jobs_running(project_id)
        if busy:
            return experiment_view(project_id, f"❌ 「{'、'.join(busy)}」執行中，請等待完成或停止後再變更題目集")
        ids = [item for item in (selected or []) if item != EXPERIMENT_IMPORT_OPTION]
        try:
            before = retrieval_experiments.load(project_id)
            after = retrieval_experiments.set_question_sets(project_id, ids)
        except ProjectError as exc:
            return experiment_view(project_id, f"❌ 題目集未變更：{exc}")
        if after.get("question_set_ids") == before.get("question_set_ids"):
            return experiment_view(project_id, "題目集未變更")
        message = f"✅ 已改用 {len(ids)} 份題目集" if ids else "✅ 已清空實驗題目集"
        if before.get("run"):
            message += "；原本的實驗結果已清除"
        return experiment_view(project_id, message)

    def import_experiment_questions_checked(project_id, filepaths, confirmed):
        """Outputs: the experiment view, then the import section and file input (closed after success)."""
        if not confirmed:
            return (gr.skip(),) * 13
        busy = experiment_jobs_running(project_id) if project_id else []
        if busy:
            message = f"❌ 「{'、'.join(busy)}」執行中，請等待完成或停止後再匯入"
            return (*experiment_view(project_id, message), gr.skip(), gr.skip())
        view = import_experiment_questions(project_id, filepaths)
        if str(view[0]).startswith("✅"):
            return (*view, gr.update(visible=False), gr.update(value=None))
        return (*view, gr.skip(), gr.skip())

    def save_experiment_globals(
        project_id: str | None, concurrency, judge_model: str | None, evaluation_mode: str | None,
        enable_llm_judge: bool = True, enable_classic_metrics: bool = False,
    ):
        if not project_id:
            return "請先開啟專案"
        try:
            state = retrieval_experiments.load(project_id)
            old_limit = int(state.get("max_concurrency", 5))
            try:
                limit = int(concurrency) if concurrency not in (None, "") else old_limit
            except (TypeError, ValueError, OverflowError):
                limit = old_limit
            groups = [ExperimentGroup(**item) for item in state["groups"]]
            retrieval_experiments.save_configuration(
                project_id, groups, retrieval_experiments._normalize_question_set_ids(
                    state.get("question_set_ids", state.get("question_set_id", ""))
                ), limit,
                judge_model=judge_model or str(state.get("judge_model", connections.get_chat_model())),
                enable_llm_judge=enable_llm_judge,
                enable_classic_metrics=enable_classic_metrics,
            )
            retrieval_experiments.set_evaluation_mode(
                project_id, evaluation_mode or str(state.get("evaluation_mode", "strict"))
            )
        except (ProjectError, TypeError, ValueError) as exc:
            return f"❌ 設定尚未儲存：{exc}"
        return "✅ 實驗組設定已自動儲存"

    def experiment_metric_flag_values(project_id):
        if not project_id:
            return True, False
        try:
            state = retrieval_experiments.load(project_id)
        except ProjectError:
            return True, False
        return bool(state.get("enable_llm_judge", True)), bool(state.get("enable_classic_metrics", False))

    def refresh_experiment_groups(revision: int | None):
        return int(revision or 0) + 1

    def add_experiment_group(project_id: str | None, revision: int | None):
        if not project_id:
            return "❌ 請先開啟專案", int(revision or 0)
        try:
            retrieval_experiments.add_group(project_id)
        except ProjectError as exc:
            return f"❌ {exc}", int(revision or 0)
        return "✅ 已新增實驗組並套用預設回答模型與 Local 策略", refresh_experiment_groups(revision)

    def remove_experiment_group(project_id: str | None, group_id: str | None, revision: int | None):
        if not project_id or not group_id:
            return "❌ 找不到要移除的實驗組", int(revision or 0)
        try:
            retrieval_experiments.remove_group(project_id, group_id)
        except ProjectError as exc:
            return f"❌ {exc}", int(revision or 0)
        return f"✅ 已移除實驗組 {group_id}", refresh_experiment_groups(revision)

    def make_remove_experiment_group_handler(group_id: str):
        def remove_group_from_card(project_id: str | None, revision: int | None):
            return remove_experiment_group(project_id, group_id, revision)

        # Keep a recognizable handler name for diagnostics and tests.
        remove_group_from_card.__name__ = "remove_experiment_group"
        return remove_group_from_card

    def make_save_experiment_answer_model_handler(group_id: str):
        def save_answer_model_from_card(
            project_id: str | None, answer_model: str | None, revision: int | None
        ):
            return save_experiment_answer_model(project_id, group_id, answer_model, revision)

        save_answer_model_from_card.__name__ = "save_experiment_answer_model"
        return save_answer_model_from_card

    def make_save_experiment_method_handler(group_id: str):
        def save_method_from_card(project_id: str | None, method: str, revision: int | None):
            return save_experiment_method(project_id, group_id, method, revision)

        save_method_from_card.__name__ = "save_experiment_method"
        return save_method_from_card

    def make_save_experiment_response_type_handler(group_id: str):
        def save_response_type_from_card(
            project_id: str | None, response_type: str, revision: int | None
        ):
            return save_experiment_response_type(project_id, group_id, response_type, revision)

        save_response_type_from_card.__name__ = "save_experiment_response_type"
        return save_response_type_from_card

    def make_save_experiment_reasoning_effort_handler(group_id: str):
        def save_reasoning_effort_from_card(
            project_id: str | None, reasoning_effort: str, revision: int | None
        ):
            return save_experiment_reasoning_effort(project_id, group_id, reasoning_effort, revision)

        save_reasoning_effort_from_card.__name__ = "save_experiment_reasoning_effort"
        return save_reasoning_effort_from_card

    def make_save_experiment_strategy_parameter_handler(group_id: str, method: str, name: str):
        def save_strategy_parameter_from_card(project_id: str | None, value, revision: int | None):
            if not project_id:
                return "請先開啟專案", int(revision or 0)
            try:
                retrieval_experiments.set_group_strategy_parameter(project_id, group_id, method, name, value)
            except ProjectError as exc:
                return f"❌ {exc}", int(revision or 0)
            return f"✅ {group_id} 策略參數已儲存", refresh_experiment_groups(revision)

        save_strategy_parameter_from_card.__name__ = "save_experiment_strategy_parameter"
        return save_strategy_parameter_from_card

    def save_experiment_answer_model(project_id: str | None, group_id: str | None, answer_model: str | None, revision: int | None):
        if not project_id or not group_id or not answer_model:
            return "請先選取實驗組與回答模型", int(revision or 0)
        try:
            retrieval_experiments.set_group_answer_model(project_id, group_id, answer_model)
        except ProjectError as exc:
            return f"❌ {exc}", int(revision or 0)
        return f"✅ {group_id} 回答模型已儲存", refresh_experiment_groups(revision)

    def save_experiment_method(project_id: str | None, group_id: str | None, method: str, revision: int | None):
        if not project_id or not group_id:
            return "請先選取實驗組", int(revision or 0)
        try:
            retrieval_experiments.set_group_method(project_id, group_id, method)
        except ProjectError as exc:
            return f"❌ {exc}", int(revision or 0)
        return f"✅ {group_id} 檢索策略已儲存", refresh_experiment_groups(revision)

    def save_experiment_response_type(
        project_id: str | None, group_id: str | None, response_type: str, revision: int | None
    ):
        if not project_id or not group_id:
            return "請先選取實驗組", int(revision or 0)
        try:
            retrieval_experiments.set_group_response_type(project_id, group_id, response_type)
        except ProjectError as exc:
            return f"❌ {exc}", int(revision or 0)
        return f"✅ {group_id} 回答格式已儲存", refresh_experiment_groups(revision)

    def save_experiment_reasoning_effort(
        project_id: str | None, group_id: str | None, reasoning_effort: str, revision: int | None
    ):
        if not project_id or not group_id:
            return "請先選取實驗組", int(revision or 0)
        try:
            retrieval_experiments.set_group_reasoning_effort(
                project_id, group_id, reasoning_effort
            )
        except ProjectError as exc:
            return f"❌ {exc}", int(revision or 0)
        return f"✅ {group_id} 推理深度已儲存", refresh_experiment_groups(revision)

    def update_model_method_compatibility(answer_model: str | None, method: str | None):
        """Keep all supported models and query strategies, including auto, selectable together."""
        answer_model = answer_model or connections.get_chat_model()
        method = method or "local"
        return (
            gr.update(choices=chat_model_choices(), value=answer_model),
            gr.update(choices=STANDARD_QUERY_METHOD_CHOICES, value=method),
        )

    def update_autoqa_model_method_compatibility(answer_model: str | None, method: str | None):
        """Keep Agentic Search selectable in automatic QA for every supported model."""
        answer_model = answer_model or connections.get_chat_model()
        return (
            gr.update(choices=chat_model_choices(), value=answer_model),
            gr.update(choices=AUTOQA_QUERY_METHOD_CHOICES, value=method or "auto"),
        )

    def update_query_method_compatibility(answer_model: str | None, method: str | None):
        """Same as update_model_method_compatibility, keeping the single-query auto option."""
        answer_model = answer_model or connections.get_chat_model()
        return (
            gr.update(choices=chat_model_choices(), value=answer_model),
            gr.update(choices=QUERY_METHOD_CHOICES, value=method or "auto"),
        )

    def generate_retrieval_experiment_answers(
        project_id: str | None, question_set_id: str | None, concurrency,
        judge_model: str | None, bypass_cache: bool = True, job: Job | None = None,
    ):
        if not project_id:
            view = list(experiment_view(None, "❌ 請先開啟專案"))
            view[9] = gr.update(interactive=False)
            yield (*view, experiment_progress_update(0, 0, "請先開啟專案", visible=False), hidden_progress)
            return
        try:
            question_set_id = resolve_experiment_question_set_id(project_id, question_set_id)
        except ProjectError as exc:
            view = list(experiment_view(project_id, f"❌ {exc}"))
            view[9] = gr.update(interactive=False)
            yield (*view, *experiment_progress_views(project_id))
            return
        pending = list(experiment_view(project_id))
        pending[0] = "⏳ 正在依各實驗組策略檢索並生成答案…"
        pending[8] = "⏳ 答案生成中；完成前無法評測。"
        pending[9] = gr.update(interactive=False)
        yield (*pending, experiment_progress_update(0, 0, "準備開始"), hidden_progress)
        try:
            state = retrieval_experiments.load(project_id)
            groups = [ExperimentGroup(**item) for item in state["groups"]]
            limit = int(concurrency)
            judge_model = judge_model or str(state.get("judge_model", connections.get_chat_model()))
            retrieval_experiments.save_configuration(project_id, groups, question_set_id, limit, judge_model)
            question_count = sum(len(question_sets.get(project_id, item).questions) for item in question_set_id)
            total = len(groups) * question_count
            pending[0] = f"⏳ 正在依各實驗組策略檢索並生成答案：0/{total} 題"
            yield (*pending, experiment_progress_update(0, total, "答案生成中"), hidden_progress)
            progress_updates: queue.Queue = queue.Queue(maxsize=1)

            def publish_progress(run_update):
                if progress_updates.full():
                    try:
                        progress_updates.get_nowait()
                    except queue.Empty:
                        pass
                try:
                    progress_updates.put_nowait(run_update)
                except queue.Full:
                    pass

            outcome: dict[str, object] = {}

            def generate_task() -> None:
                try:
                    outcome["run"] = retrieval_experiments.generate_answers(
                        project_id,
                        question_set_id,
                        groups,
                        limit,
                        update_callback=publish_progress,
                        judge_model=judge_model,
                        stop_event=stop_event_of(job),
                        bypass_cache=bool(bypass_cache),
                    )
                except BaseException as exc:
                    outcome["error"] = exc

            worker = start_worker(job, generate_task)
            while True:
                try:
                    progress_run = progress_updates.get(timeout=0.5)
                except queue.Empty:
                    if not worker.is_alive():
                        break
                    continue
                completed = len(progress_run.results)
                progress_view = list(experiment_view(project_id))
                progress_view[0] = f"⏳ 檢索並生成回答中：{completed}/{total} 題"
                progress_view[8] = f"⏳ 已處理 {completed}/{total} 題；完成前無法評測。"
                progress_view[9] = gr.update(interactive=False)
                yield (
                    *progress_view,
                    experiment_progress_update(completed, total, "停止中" if job and job.stop_requested else "答案生成中"),
                    hidden_progress,
                )
            worker.join()
            if "error" in outcome:
                raise outcome["error"]
            run = outcome["run"]
        except (ProjectError, TypeError, ValueError, OSError) as exc:
            view = list(experiment_view(project_id, f"❌ 答案生成失敗：{exc}"))
            view[9] = gr.update(interactive=False)
            yield (*view, *experiment_progress_views(project_id))
            return
        if run.status == "answers_completed":
            message = f"✅ 檢索並生成答案完成：{len(run.results)}/{len(groups) * run.question_count} 筆。"
        elif run.status == "stopped":
            message = f"🛑 已停止：完成 {len(run.results)} / {len(groups) * run.question_count} 筆，已保存部分答案。"
        else:
            message = f"⚠️ 答案生成部分完成：{len(run.results)}/{len(groups) * run.question_count} 筆；請檢查失敗項目並重試。"
        message += finished_stamp()
        progress_status = {
            "answers_completed": "答案生成完成",
            "stopped": "已停止",
            "answers_partial": "部分完成",
        }.get(run.status, "完成")
        yield (*experiment_view(project_id, message),
               experiment_progress_update(len(run.results), total, progress_status), hidden_progress)

    def evaluate_retrieval_experiment_answers(
        project_id: str | None, question_set_id: str | None, concurrency,
        judge_model: str | None, evaluation_mode: str | None,
        judge_reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        enable_llm_judge: bool = True, enable_classic_metrics: bool = False,
        job: Job | None = None,
    ):
        if not project_id:
            view = list(experiment_view(None, "❌ 請先開啟專案"))
            view[9] = gr.update(interactive=False)
            yield (*view, hidden_progress)
            return
        try:
            question_set_id = resolve_experiment_question_set_id(project_id, question_set_id)
        except ProjectError as exc:
            view = list(experiment_view(project_id, f"❌ {exc}"))
            view[9] = gr.update(interactive=False)
            yield (*view, experiment_evaluation_progress_for_project(project_id))
            return
        pending = list(experiment_view(project_id))
        pending[0] = "⏳ 正在評測已保存的答案…"
        pending[9] = gr.update(interactive=False)
        yield (*pending, experiment_progress_update(0, 0, "準備開始"))
        total = 0
        try:
            state = retrieval_experiments.load(project_id)
            total = len(state.get("groups", [])) * sum(
                len(question_sets.get(project_id, item).questions) for item in question_set_id
            )
            limit = int(concurrency)
            selected_judge_model = judge_model or str(state.get("judge_model", connections.get_chat_model()))
            retrieval_experiments.save_configuration(
                project_id,
                [ExperimentGroup(**item) for item in state["groups"]],
                question_set_id,
                limit,
                selected_judge_model,
            )
            yield (*pending, experiment_progress_update(0, total, "評測中"))

            def evaluate_task(report):
                finished = [0]

                def on_update(_run):
                    finished[0] += 1
                    report(finished[0])

                return retrieval_experiments.evaluate_answers(
                    project_id,
                    question_set_id,
                    judge_model=selected_judge_model,
                    max_concurrency=limit,
                    update_callback=on_update,
                    evaluation_mode=evaluation_mode,
                    judge_reasoning_effort=judge_reasoning_effort,
                    enable_llm_judge=enable_llm_judge,
                    enable_classic_metrics=enable_classic_metrics,
                    stop_event=stop_event_of(job),
                )

            def render_evaluation(finished):
                pending[0] = f"⏳ 正在評測已保存的答案：{finished}/{total} 筆"
                status = "停止中" if job and job.stop_requested else "評測中"
                return (*pending, experiment_progress_update(finished, total, status))

            run = yield from stream_with_progress(evaluate_task, render_evaluation, job)
        except (ProjectError, TypeError, ValueError, OSError) as exc:
            view = list(experiment_view(project_id, f"❌ 評測失敗：{exc}"))
            yield (*view, experiment_evaluation_progress_for_project(project_id))
            return
        evaluated = sum(
            RetrievalExperimentService._parse_grade(item.evaluation_result) is not None
            or (enable_classic_metrics and item.answer_em is not None and item.answer_f1 is not None)
            for item in run.results
        )
        evaluation_label = "答案與傳統指標已計算" if enable_classic_metrics and not enable_llm_judge else "答案已評判"
        if run.status == "stopped":
            message = f"🛑 已停止：完成 {evaluated} / {len(run.results)} 筆，已保存完成的評測。"
        else:
            message = f"✅ 評測完成：{evaluated}/{len(run.results)} 筆{evaluation_label}。"
        message += finished_stamp()
        yield (
            *experiment_view(project_id, message),
            experiment_progress_update(evaluated, len(run.results), "已停止" if run.status == "stopped" else "評測完成"),
        )

    def export_retrieval_experiment(project_id: str | None):
        if not project_id:
            return "❌ 請先開啟專案", None, None
        try:
            paths = stage_downloads(retrieval_experiments.export(project_id))
        except (ProjectError, OSError) as exc:
            return f"❌ 匯出失敗：{exc}", None, None
        return "✅ 已匯出精簡摘要與逐題結果 JSON", *(str(path) for path in paths)

    def update_retrieval_experiment_judgments(project_id: str | None, table_data):
        if not project_id:
            return "❌ 請先開啟專案", [], [], []
        if hasattr(table_data, "to_numpy"):
            table_rows = table_data.to_numpy().tolist()
        elif isinstance(table_data, dict):
            table_rows = table_data.get("data", [])
        else:
            table_rows = table_data or []
        judgments = []
        run = retrieval_experiments.load(project_id).get("run") or {}
        dataset_display_to_id = {
            f"{item.get('dataset_name') or '資料集'} ({str(item.get('dataset_id') or '')[:8]})": item.get("dataset_id", "")
            for item in run.get("results", [])
        }
        for row in table_rows:
            if not isinstance(row, (list, tuple)) or len(row) < 7:
                continue
            is_multidataset_row = len(row) >= 9
            grade = row[7] if is_multidataset_row else row[6]
            if is_multidataset_row:
                display = str(row[1])
                dataset_id = str(dataset_display_to_id.get(display, ""))
                question_id = str(row[2])
                judgments.append((str(row[0]), dataset_id, question_id, grade))
            else:
                dataset_id = ""
                question_id = str(row[1])
                judgments.append((str(row[0]), question_id, grade))
        try:
            retrieval_experiments.update_manual_judgments(project_id, judgments)
        except ProjectError as exc:
            return f"❌ 儲存人工判斷失敗：{exc}", [], [], []
        view = experiment_view(project_id, "✅ 人工判斷已儲存，實驗組摘要已更新。")
        return view[0], view[3], view[4], view[5]

    def autosave_automatic_questions(project_id, question_set_id, rows):
        if not project_id or not question_set_id:
            return "尚未建立題目集"
        try:
            save_autoqa_edits(project_id, question_set_id, rows)
        except (ProjectError, TypeError, ValueError) as exc:
            return f"❌ 自動儲存失敗：{exc}"
        return "✅ 題目與來源已自動儲存至目前專案"

    def generate_automatic_qa(
        project_id, count, parallel_generation, generation_model, generation_effort, method,
        by_strategy=False, basic_share=0, local_share=0, drift_share=0, global_share=0, job: Job | None = None,
    ):
        # 輸出最後三項依序為生題、回答、評測進度條；換題目後舊的回答與評測進度一併隱藏
        if not project_id:
            yield ("❌ 請先開啟專案", autoqa_rows_update([]), "", "", autoqa_rows_update([]), "尚未生成回答。",
                   gr.update(interactive=False), hidden_progress, hidden_progress, hidden_progress)
            return
        unchanged = (gr.update(),) * 6

        def render_generation(fraction, description):
            return ("⏳ 正在生成題目…", *unchanged,
                    gr.update(value=task_progress_markup(fraction, "生題中", description), visible=True),
                    hidden_progress, hidden_progress)

        strategy_mix = (
            {"basic": basic_share, "local": local_share, "drift": drift_share, "global": global_share}
            if by_strategy else None
        )
        try:
            yield render_generation(0, "準備開始")
            question_set = yield from stream_with_progress(
                lambda report: automatic_qa.generate_question_set(
                    project_id,
                    int(count),
                    parallel_generation,
                    generation_model,
                    method,
                    reasoning_effort=generation_effort,
                    progress_callback=report,
                    stop_event=stop_event_of(job),
                    strategy_mix=strategy_mix,
                ),
                render_generation,
                job,
            )
        except JobStopped:
            yield ("🛑 已停止：尚未生成任何題目，未建立題目集", *unchanged,
                   gr.update(value=task_progress_markup(0, "已停止", "完成 0 題"), visible=True),
                   hidden_progress, hidden_progress)
            return
        except (ProjectError, ValueError) as exc:
            yield ("❌ " + str(exc), autoqa_rows_update([]), "", "", autoqa_rows_update([]), "尚未生成回答。",
                   gr.update(interactive=False), hidden_progress, hidden_progress, hidden_progress)
            return
        generated = len(question_set.questions)
        stopped = job is not None and job.stop_requested
        if stopped:
            target = int(count) * max(len(documents.list_documents_if_available(project_id)), 1)
            headline = f"🛑 已停止：完成 {generated} / {target} 題，已將部分題目存成題目集。"
            generation_progress = task_progress_markup(generated / target if target else 0, "已停止", f"完成 {generated} / {target} 題")
        else:
            headline = f"✅ 已生成 {generated} 題。請檢查並可直接編輯下表，再選擇匯出或開始測試。"
            if strategy_mix is not None:
                headline += f"\n\n{question_set.description}"
            generation_progress = task_progress_markup(1, "生成完成", f"共 {generated} 題")
        yield (
            f"{headline}\n\n{question_set.description}",
            autoqa_rows_update(autoqa_question_rows(question_set)),
            question_set.question_set_id,
            "",
            autoqa_rows_update([]),
            "尚未生成回答。完成前不能評測。",
            gr.update(interactive=False),
            gr.update(value=generation_progress, visible=True),
            hidden_progress,
            hidden_progress,
        )

    def generate_automatic_answers(
        project_id, question_set_id, rows, answer_model, answer_effort, method, concurrency, response_type,
        bypass_cache=False,
        job: Job | None = None,
    ):
        # 輸出最後兩項為回答與評測進度條；重新生成回答後舊的評測進度隱藏
        if not project_id or not question_set_id:
            yield ("❌ 請先生成或匯入題目集", "", autoqa_rows_update([]), gr.update(interactive=False),
                   hidden_progress, hidden_progress)
            return
        yield ("⏳ 正在檢索並生成回答；完成前無法進行評測…", "", autoqa_rows_update([]), gr.update(interactive=False),
               experiment_progress_update(0, 0, "準備開始"), hidden_progress)

        def render_answers(completed, total):
            return (f"⏳ 正在檢索並生成回答：{completed}/{total} 題；完成前無法進行評測…",
                    gr.update(), gr.update(), gr.update(),
                    experiment_progress_update(completed, total, "回答生成中"), hidden_progress)

        try:
            save_autoqa_edits(project_id, question_set_id, rows)
            report = yield from stream_with_progress(
                lambda progress: automatic_qa.answer_existing(
                    project_id, question_set_id, answer_model, method, int(concurrency), response_type,
                    reasoning_effort=answer_effort,
                    progress_callback=progress,
                    stop_event=stop_event_of(job),
                    bypass_cache=bool(bypass_cache),
                ),
                render_answers,
                job,
            )
        except (ProjectError, ValueError) as exc:
            yield ("❌ " + str(exc), "", autoqa_rows_update([]), gr.update(interactive=False),
                   hidden_progress, hidden_progress)
            return
        ready = bool(report.question_set.questions) and all(
            item.status == "COMPLETED" and item.answer.strip()
            for item in report.question_set.questions
        )
        completed = sum(
            item.status == "COMPLETED" and bool(item.answer.strip())
            for item in report.question_set.questions
        )
        if report.stopped:
            status = (
                f"🛑 已停止：完成 {completed} / {len(report.question_set.questions)} 題；"
                "其餘題目維持未完成，全部完成後才能評測。"
            )
        elif ready:
            status = f"✅ 檢索並生成回答完成：{completed}/{len(report.question_set.questions)} 題。現在可以評測。"
        else:
            status = f"⚠️ 回答生成尚未全部完成：{completed}/{len(report.question_set.questions)} 題；請確認失敗題目後重試。"
        status += finished_stamp()
        total = len(report.question_set.questions)
        yield (
            status,
            f"回答模型：{answer_model}｜檢索模式：{method}｜回答格式：{response_type}｜尚未評測。",
            autoqa_rows_update([]),
            gr.update(interactive=ready),
            experiment_progress_update(
                completed, total, "已停止" if report.stopped else ("回答生成完成" if ready else "部分完成"),
            ),
            hidden_progress,
        )

    def evaluate_automatic_answers(
        project_id, question_set_id, rows, answer_model, judge_model, judge_effort,
        method, concurrency, response_type, enable_llm_judge=True, enable_classic_metrics=False,
        job: Job | None = None,
    ):
        if not project_id or not question_set_id:
            yield "❌ 請先生成或匯入題目集", "", autoqa_rows_update([]), hidden_progress
            return
        if enable_llm_judge and not parse_judge_models(judge_model):
            yield "❌ 請至少選擇一個目前可用的評測模型。", "", autoqa_rows_update([]), hidden_progress
            return
        yield "⏳ 正在評測回答…", gr.update(), gr.update(), experiment_progress_update(0, 0, "準備開始")

        def render_judging(completed, total):
            return (f"⏳ 正在評測回答：{completed}/{total} 題…", gr.update(), gr.update(),
                    experiment_progress_update(completed, total, "評測中"))

        try:
            save_autoqa_edits(project_id, question_set_id, rows)
            report = yield from stream_with_progress(
                lambda progress: automatic_qa.evaluate_existing(
                    project_id, question_set_id, answer_model, judge_model, method,
                    concurrency=int(concurrency),
                    response_type=response_type,
                    reasoning_effort=judge_effort,
                    progress_callback=progress,
                    enable_llm_judge=enable_llm_judge,
                    enable_classic_metrics=enable_classic_metrics,
                    stop_event=stop_event_of(job),
                ),
                render_judging,
                job,
            )
        except (ProjectError, ValueError) as exc:
            yield "❌ " + str(exc), "", autoqa_rows_update([]), hidden_progress
            return
        stopped = bool(getattr(report, "stopped", False))
        status = "✅ 評測完成。" + (
            "各評審理由可在匯出的 JSON／CSV 查看。"
            if report.judge and report.judge.enable_llm_judge else ""
        )
        judged = max(
            len(report.judge.items) if report.judge else 0,
            len(report.judge.classic_items) if report.judge else 0,
        )
        total = len(report.question_set.questions)
        if stopped:
            status = f"🛑 已停止：完成 {judged} / {total} 題；未評的題目維持「待評測」，Retrieval 指標未計算。"
        status += finished_stamp()
        yield (
            status, automatic_qa_summary(report),
            autoqa_rows_update(automatic_qa_result_rows(report.question_set, report.judge, report.judge_error)),
            experiment_progress_update(
                judged, total, "已停止" if stopped else ("評測完成" if report.judge else "評測失敗"),
            ),
        )

    def import_automatic_question_set(project_id, uploaded):
        if not project_id or not uploaded:
            return "❌ 請先開啟專案並選擇 JSON 或 CSV 題目集", autoqa_rows_update([]), "", "", autoqa_rows_update([]), "尚未生成回答。", gr.update(interactive=False)
        source = uploaded if isinstance(uploaded, (str, Path)) else getattr(uploaded, "name", None)
        if not source:
            return "❌ 無法讀取上傳檔案", autoqa_rows_update([]), "", "", autoqa_rows_update([]), "尚未生成回答。", gr.update(interactive=False)
        try:
            question_set = question_sets.import_file(project_id, source)
        except ProjectError as exc:
            return "❌ " + str(exc), autoqa_rows_update([]), "", "", autoqa_rows_update([]), "匯入失敗。", gr.update(interactive=False)
        return (
            "✅ 已匯入題目集「" + question_set.name + "」，可先編輯再測試。",
            autoqa_rows_update(autoqa_question_rows(question_set)),
            question_set.question_set_id,
            "",
            autoqa_rows_update([]),
            "尚未生成回答。",
            gr.update(interactive=False),
        )

    def current_question_set_markup(project_id, question_set_id):
        if not project_id or not question_set_id:
            return "**目前題目集：** 尚未載入；請先生成或匯入題目集"
        try:
            question_set = question_sets.get(project_id, question_set_id)
        except ProjectError as exc:
            return f"**目前題目集：** ❌ {exc}"
        created = display_time(question_set.imported_at, "%Y-%m-%d %H:%M")
        return (
            f"**目前題目集：** {question_set.name}｜{len(question_set.questions)} 題｜"
            f"建立於 {created}｜ID `{question_set.question_set_id[:8]}`"
        )

    def export_automatic_question_set(project_id, question_set_id, rows):
        if not project_id or not question_set_id:
            return "❌ 請先生成或匯入題目集", None, None
        try:
            save_autoqa_edits(project_id, question_set_id, rows)
            json_path = question_sets.export_json(project_id, question_set_id)
            csv_path = question_sets.export_csv(project_id, question_set_id)
            json_path, csv_path = stage_downloads((json_path, csv_path))
        except (ProjectError, ValueError) as exc:
            return "❌ " + str(exc), None, None
        return "✅ 已匯出目前編輯後的題目集 JSON／CSV（CSV 可用 Excel 修改後再匯入）", str(json_path), str(csv_path)

    def sampling_section_choices(project_id: str | None):
        if not project_id:
            return gr.Dropdown(choices=[], value=None)
        try:
            sections = source_sampling.available_sections(project_id)
        except ProjectError:
            sections = []
        return gr.Dropdown(
            choices=[(f"{section_id} — {name}", section_id) for section_id, name in sections],
            value=[],
        )

    @staticmethod
    def sample_rows(samples: list[SourceSample]) -> list[list[str | int]]:
        return [
            [
                item.document_id,
                item.page,
                item.section_name,
                item.content_type,
                item.character_count,
                item.chunk_id,
            ]
            for item in samples
        ]

    def source_sample_detail(sample_id: str | None, values: list[dict[str, object]]) -> str:
        for item in values or []:
            if item.get("sample_id") == sample_id:
                return (
                    f"### {item['document_id']} — 第 {item['page']} 頁\n\n"
                    f"類型：{item['content_type']}  \nChunk：`{item['chunk_id']}`\n\n{item['text']}"
                )
        return ""

    def scan_source_samples(
        project_id: str | None,
        section_ids: list[str] | None,
        page_from: float | None,
        page_to: float | None,
        content_type: str,
        minimum_characters: float,
    ):
        if not project_id:
            return "❌ 請先選擇專案", [], gr.Dropdown(choices=[]), "", []
        try:
            samples = source_sampling.scan(
                project_id,
                section_ids,
                int(page_from) if page_from is not None else None,
                int(page_to) if page_to is not None else None,
                content_type,
                int(minimum_characters),
            )
        except ProjectError as exc:
            return f"❌ {exc}", [], gr.Dropdown(choices=[]), "", []
        values = [asdict(item) for item in samples]
        selector = gr.Dropdown(
            choices=[(f"{item.document_id} p.{item.page} — {item.content_type}", item.sample_id) for item in samples],
            value=samples[0].sample_id if samples else None,
        )
        detail = source_sample_detail(samples[0].sample_id, values) if samples else ""
        return f"✅ 找到 {len(samples)} 筆候選原文", sample_rows(samples), selector, detail, values

    def create_source_sample_batch(
        project_id: str | None,
        section_ids: list[str] | None,
        page_from: float | None,
        page_to: float | None,
        content_type: str,
        minimum_characters: float,
        count: float,
        seed: float,
    ):
        if not project_id:
            return "❌ 請先選擇專案", [], gr.Dropdown(choices=[]), "", [], ""
        try:
            batch = source_sampling.sample(
                project_id,
                int(count),
                section_ids,
                int(page_from) if page_from is not None else None,
                int(page_to) if page_to is not None else None,
                content_type,
                int(minimum_characters),
                int(seed),
            )
        except ProjectError as exc:
            return f"❌ {exc}", [], gr.Dropdown(choices=[]), "", [], ""
        samples = list(batch.samples)
        values = [asdict(item) for item in samples]
        selector = gr.Dropdown(
            choices=[(f"{item.document_id} p.{item.page} — {item.content_type}", item.sample_id) for item in samples],
            value=samples[0].sample_id if samples else None,
        )
        detail = source_sample_detail(samples[0].sample_id, values) if samples else ""
        return (
            f"✅ 已建立取樣批次 {batch.sample_batch_id}，共 {len(samples)} 筆",
            sample_rows(samples),
            selector,
            detail,
            values,
            batch.sample_batch_id,
        )

    def export_source_samples(project_id: str | None, sample_batch_id: str):
        if not project_id or not sample_batch_id:
            return "❌ 尚未建立取樣批次", None, None
        try:
            json_path, csv_path = source_sampling.export(project_id, sample_batch_id)
            json_path, csv_path = stage_downloads((json_path, csv_path))
        except ProjectError as exc:
            return f"❌ {exc}", None, None
        return "✅ 已匯出原文取樣 JSON 與 CSV", str(json_path), str(csv_path)

    @staticmethod
    def generated_question_rows(questions: list[GeneratedQuestion]) -> list[list[str | int]]:
        return [
            [
                item.question_id,
                item.question,
                item.difficulty,
                item.generation_status,
                len(item.source_sample_ids),
            ]
            for item in questions
        ]

    def generated_question_detail(question_id: str | None, values: list[dict[str, object]]):
        for item in values or []:
            if item.get("question_id") == question_id:
                return (
                    str(item.get("question", "")),
                    str(item.get("reference_answer", "")),
                    str(item.get("generation_status", "pending_review")),
                    {
                        "source_sample_ids": item.get("source_sample_ids", []),
                        "gold_evidence": item.get("gold_evidence", []),
                    },
                )
        return "", "", "pending_review", {}

    def generate_questions(
        project_id: str | None,
        sample_batch_id: str,
        count: float,
        difficulty: str,
        maximum_source_characters: float,
    ):
        empty = ([], gr.Dropdown(choices=[]), "", "", "pending_review", {}, [], "")
        if not project_id or not sample_batch_id:
            return ("❌ 請先選擇專案並建立取樣批次", *empty)
        try:
            batch = question_generation.generate(
                project_id,
                sample_batch_id,
                int(count),
                difficulty,
                int(maximum_source_characters),
            )
        except ProjectError as exc:
            return (f"❌ {exc}", *empty)
        questions = list(batch.questions)
        values = [asdict(item) for item in questions]
        first_id = questions[0].question_id if questions else None
        selector = gr.Dropdown(
            choices=[(item.question_id, item.question_id) for item in questions],
            value=first_id,
        )
        detail = generated_question_detail(first_id, values)
        return (
            f"✅ 已用 {batch.model} 單次呼叫生成 {len(questions)} 題；請逐題人工審核",
            generated_question_rows(questions),
            selector,
            *detail,
            values,
            batch.generation_batch_id,
        )

    def update_generated_question(
        project_id: str | None,
        generation_batch_id: str,
        question_id: str | None,
        question: str,
        reference_answer: str,
        generation_status: str,
    ):
        if not project_id or not generation_batch_id or not question_id:
            return "❌ 尚未選擇生成題目", [], gr.Dropdown(choices=[]), [], ""
        try:
            batch = question_generation.update_question(
                project_id,
                generation_batch_id,
                question_id,
                question,
                reference_answer,
                generation_status,
            )
        except ProjectError as exc:
            return f"❌ {exc}", [], gr.Dropdown(), [], generation_batch_id
        questions = list(batch.questions)
        values = [asdict(item) for item in questions]
        selector = gr.Dropdown(
            choices=[(item.question_id, item.question_id) for item in questions],
            value=question_id,
        )
        return "✅ 題目與審核狀態已儲存", generated_question_rows(questions), selector, values, generation_batch_id

    def export_generated_question_set(project_id: str | None, generation_batch_id: str):
        if not project_id or not generation_batch_id:
            return "❌ 尚未建立題目生成批次", None
        try:
            path = question_generation.export_question_set(project_id, generation_batch_id)
            (path,) = stage_downloads((path,))
        except ProjectError as exc:
            return f"❌ {exc}", None
        return "✅ 已匯出所有已核准題目的 question_set JSON", str(path)

    def project_details(project_id: str | None) -> dict[str, str]:
        if not project_id:
            return {}
        try:
            return asdict(store.get(project_id))
        except ProjectError:
            return {}

    def project_details_view(project_id: str | None):
        # 沒有專案資料時隱藏，避免顯示空白的 JSON 區塊
        details = project_details(project_id)
        return gr.JSON(value=details, visible=bool(details))

    def project_cache_status(project_id: str | None) -> str:
        if not project_id:
            return "查詢快取：尚未選擇專案"
        try:
            count = QueryResultCache(store.path_for(project_id)).count()
        except (OSError, ValueError):
            return "查詢快取：目前無法讀取"
        if count < 0:
            return "查詢快取資料庫損毀；執行清除可重建資料庫"
        resident = project_id in GraphIndexManager.instance().loaded_projects()
        memory_status = "圖譜已常駐記憶體" if resident else "圖譜尚未載入記憶體"
        return f"{memory_status}｜本專案查詢快取：{count} 筆"

    def clear_project_query_cache(project_id: str | None):
        if not project_id:
            return "❌ 請先選擇專案", project_cache_status(None)
        try:
            count = QueryResultCache(store.path_for(project_id)).clear()
            released = GraphIndexManager.instance().clear(project_id)
        except (OSError, ValueError) as exc:
            return f"❌ 清除查詢快取失敗：{exc}", project_cache_status(project_id)
        if count < 0:
            return f"✅ 已移除損毀的查詢快取資料庫並釋放 {released} 組記憶體索引", project_cache_status(project_id)
        return f"✅ 已清除 {count} 筆查詢快取並釋放 {released} 組記憶體索引", project_cache_status(project_id)

    def project_enabled_value(project_id: str | None) -> bool:
        try:
            return store.get(project_id).enabled if project_id else True
        except ProjectError:
            return True

    def portal_default_model_choices() -> list[tuple[str, str]]:
        current_model = connections.get_chat_model()
        return [(f"使用全域預設（{current_model}）", ""), *((model, model) for model in chat_model_choices())]

    def portal_defaults_view(project_id: str | None):
        project_id = selected_project_id(project_id)
        if not project_id:
            return (
                gr.update(value="local", choices=STANDARD_QUERY_METHOD_CHOICES),
                gr.update(value="", choices=portal_default_model_choices()),
                gr.update(value=DEFAULT_REASONING_EFFORT, choices=REASONING_EFFORT_CHOICES),
                gr.update(value=DEFAULT_EXPERIMENT_RESPONSE_TYPE, choices=list(EXPERIMENT_RESPONSE_TYPE_OPTIONS)),
            )
        try:
            defaults = store.get_portal_defaults(project_id)
        except ProjectError:
            return (
                gr.update(), gr.update(), gr.update(), gr.update(),
            )
        model_choices = portal_default_model_choices()
        valid_models = {value for _label, value in model_choices}
        model = defaults["chat_model"] if defaults["chat_model"] in valid_models else ""
        return (
            gr.update(value=defaults["method"], choices=STANDARD_QUERY_METHOD_CHOICES),
            gr.update(value=model, choices=model_choices),
            gr.update(value=defaults["reasoning_effort"], choices=REASONING_EFFORT_CHOICES),
            gr.update(value=defaults["response_type"], choices=list(EXPERIMENT_RESPONSE_TYPE_OPTIONS)),
        )

    def save_portal_defaults(project_id, method, chat_model, reasoning_effort, response_type):
        project_id = selected_project_id(project_id)
        if not project_id:
            return "❌ 請先選擇專案"
        try:
            store.set_portal_defaults(project_id, {
                "method": method,
                "chat_model": chat_model or "",
                "reasoning_effort": reasoning_effort,
                "response_type": response_type,
            })
        except ProjectError as exc:
            return f"❌ {exc}"
        return f"✅ 已儲存專案 {project_id} 的前台預設查詢設定"

    def semantic_mode_view(project_id):
        project_id = selected_project_id(project_id)
        return read_project_mode(store.path_for(project_id)) if project_id else "off"

    def semantic_cache_status_view(project_id):
        project_id = selected_project_id(project_id)
        if not project_id:
            return "語意快取：尚未選擇專案"
        project_path = store.path_for(project_id)
        mode = read_project_mode(project_path)
        config = semantic_config()
        master = config is not None
        threshold = f"{config['threshold']} / margin {config['margin']}" if config and config["calibrated"] else "未校準（serving 停用）"
        cache = QueryResultCache(project_path)
        semantic_count = cache.semantic_count()
        hits = 0
        rejects = 0
        try:
            records = (project_path / "runs" / "queries.jsonl").read_text(encoding="utf-8").splitlines()
            for line in records:
                record = json.loads(line)
                metadata = record.get("execution_metadata", {})
                if metadata.get("semantic_cache_hit"):
                    hits += 1
                if metadata.get("semantic_cache_reject_reason"):
                    rejects += 1
        except (OSError, json.JSONDecodeError, AttributeError):
            pass
        top_k = config["top_k"] if config else "5（global default）"
        global_status = "開啟" if master else "關閉"
        return (
            f"模式：**{mode}**｜全域總開關：**{global_status}**  \n"
            f"Embedding：LiteLLM proxy / `{connections.get_embedding_model()}`｜Threshold / margin：**{threshold}**｜Top-K：**{top_k}**  \n"
            f"Semantic entries：**{semantic_count}**｜TTL：{cache.ttl_seconds} 秒｜專案共用容量上限：{cache.max_bytes} bytes  \n"
            f"查詢紀錄統計：semantic hits **{hits}**｜拒絕／未命中原因 **{rejects}**（由 `queries.jsonl` 累計）"
        )

    def save_semantic_mode(project_id, mode):
        project_id = selected_project_id(project_id)
        if not project_id:
            return "❌ 請先選擇專案"
        try:
            write_project_mode(store.path_for(project_id), mode)
        except (OSError, ValueError) as exc:
            return f"❌ 語意快取設定失敗：{exc}"
        master = os.environ.get("GRAPHRAG_ENABLE_SEMANTIC_QUERY_CACHE", "false").lower() in {"1", "true", "yes", "on"}
        if not master and mode != "off":
            return f"✅ 已設定 {project_id} 為 {mode}。全域總開關目前關閉，需設定 GRAPHRAG_ENABLE_SEMANTIC_QUERY_CACHE=true 才會執行。"
        config = semantic_config()
        if mode == "serving" and (config is None or not config["calibrated"]):
            return f"✅ 已設定 {project_id} 為 serving；但校準 threshold／margin 尚未設定或無效，系統會安全停用語意查找。"
        return f"✅ 已儲存專案 {project_id} 的語意快取模式：{mode}"

    def save_portal_defaults_and_semantic_mode(project_id, method, chat_model, reasoning_effort, response_type,
                                               semantic_mode):
        if not selected_project_id(project_id):
            return "❌ 請先選擇專案"
        defaults_message = save_portal_defaults(project_id, method, chat_model, reasoning_effort, response_type)
        semantic_message = save_semantic_mode(project_id, semantic_mode)
        return f"{defaults_message}  \n{semantic_message}"

    def update_project_enabled(project_id: str | None, enabled: bool):
        project_id = selected_project_id(project_id)
        if not project_id:
            return "❌ 請先選擇專案", project_table_rows(store), {}
        try:
            project = store.set_enabled(project_id, enabled)
        except ProjectError as exc:
            return f"❌ {exc}", project_table_rows(store), project_details(project_id)
        state = "啟用" if project.enabled else "停用"
        return f"✅ 已{state}專案 {project.project_id}", project_table_rows(store), asdict(project)

    def refresh_project_views(project_id: str | None, active_id: str | None):
        available_ids = {project.project_id for project in store.list()}
        selected = project_id if project_id in available_ids or project_id in SPECIAL_PROJECT_OPTIONS else None
        active = active_id if active_id in available_ids else None
        choices = project_selector_choices()
        return (
            project_table_rows(store),
            gr.Dropdown(choices=choices, value=selected),
            project_details(selected),
            active,
            active_project_label(active),
        )

    def delete_project(project_id: str | None, confirmed: bool, active_id: str | None):
        project_id = selected_project_id(project_id)
        if not project_id:
            return "❌ 請先選擇專案", *refresh_project_views(None, active_id), False
        if not confirmed:
            return "已取消刪除", *refresh_project_views(project_id, active_id), False
        try:
            store.delete(project_id)
        except ProjectError as exc:
            return f"❌ {exc}", *refresh_project_views(project_id, active_id), False
        next_active = None if project_id == active_id else active_id
        return f"✅ 已刪除專案 {project_id}", *refresh_project_views(None, next_active), False

    def export_selected_project(project_id: str | None, include_cache: bool, progress=gr.Progress()):
        project_id = selected_project_id(project_id)
        if not project_id:
            return "❌ 請先選擇專案", gr.File(value=None, visible=False)

        def report(done: int, total: int, name: str) -> None:
            desc = f"📦 打包中 {done / 1024 / 1024:.1f} / {total / 1024 / 1024:.1f} MB"
            progress(done / total if total else 0.0, desc=f"{desc}｜{name}" if name else desc)

        try:
            archive = build_project_archive(
                store, project_id, include_cache=bool(include_cache), progress_callback=report
            )
        except ProjectError as exc:
            return f"❌ {exc}", gr.File(value=None, visible=False)
        size_mb = archive.stat().st_size / 1024 / 1024
        return (
            f"✅ 已匯出專案 {project_id}（{size_mb:.1f} MB），請下載下方檔案",
            gr.File(value=str(archive), visible=True),
        )

    def import_project_archive(
        uploaded, new_project_id: str | None, new_display_name: str | None, active_id: str | None
    ):
        path = uploaded if isinstance(uploaded, str) or uploaded is None else getattr(uploaded, "name", None)
        # 失敗時保留已上傳的檔案與輸入的新 ID／名稱，讓使用者改名後可直接重試
        keep_inputs = (gr.update(), gr.update(), gr.update())
        if not path:
            return "❌ 請先選擇要匯入的專案檔", *refresh_project_views(None, active_id), *keep_inputs
        try:
            project = restore_project_archive(
                store, path, project_id=new_project_id, display_name=new_display_name
            )
        except ProjectError as exc:
            return f"❌ {exc}", *refresh_project_views(None, active_id), *keep_inputs
        return (
            f"✅ 已匯入專案 {project.display_name}（`{project.project_id}`），可按「開啟專案」開始使用",
            *refresh_project_views(project.project_id, active_id),
            None,
            "",
            "",
        )

    def processing_option_rows(
        project_id: str | None,
        targets: list[str] | None,
        edited_rows: object | None = None,
    ) -> list[list[str | int | float]]:
        """Rows for the selected PDFs only; unsaved edits in `edited_rows` win over saved options."""
        if not project_id or not targets:
            return []
        selected = set(targets)
        saved = {**documents.processing_options(project_id), **parse_processing_options(edited_rows)}
        rows: list[list[str | int | float]] = []
        for document in documents.list_documents_if_available(project_id):
            if document.filename not in selected:
                continue
            options = saved.get(document.filename, {})
            pages = document.pages or 0
            rows.append(
                [
                    document.filename,
                    pages,
                    *(float(options.get(name, 0)) for name in PROCESSING_MARGIN_OPTIONS),
                    int(options.get("start_page", 0)),
                    int(options.get("end_page", max(pages - 1, 0))),
                ]
            )
        return rows

    def parse_processing_options(rows: object | None) -> dict[str, dict[str, object]]:
        options: dict[str, dict[str, object]] = {}
        if rows is None:
            return options
        # Gradio's Dataframe(type="array") may submit a NumPy array; avoid
        # truth-value checks, which are ambiguous for arrays with multiple rows.
        for row in rows:
            if len(row) < len(PROCESSING_COLUMNS) or row[0] in (None, ""):
                continue
            filename = Path(str(row[0])).name
            margins = row[2:2 + len(PROCESSING_MARGIN_OPTIONS)]
            start_page, end_page = row[2 + len(PROCESSING_MARGIN_OPTIONS):len(PROCESSING_COLUMNS)]
            options[filename] = {
                **{name: value if value not in (None, "") else 0 for name, value in zip(PROCESSING_MARGIN_OPTIONS, margins)},
                "start_page": start_page if start_page not in (None, "") else 0,
                "end_page": end_page,
            }
        return options

    def document_view(project_id: str | None):
        items = documents.list_documents_if_available(project_id)
        choices = [
            *([(SELECT_ALL_PDF_LABEL, SELECT_ALL_PDF_OPTION)] if items else []),
            *(item.filename for item in items),
            (UPLOAD_PDF_LABEL, UPLOAD_PDF_OPTION),
        ]
        # Preselect PDFs that still need preprocessing or are not in the current graph.
        pending = [item.filename for item in items if not item.preprocessed or not item.indexed]
        return (
            gr.update(value=[document_row(item) for item in items], visible=bool(items)),
            processing_option_rows(project_id, pending),
            gr.Dropdown(choices=choices, value=pending, multiselect=True),
            gr.update(visible=not items),
        )

    def active_project_views(project_id: str | None):
        documents_view = document_view(project_id)
        choices = question_set_choices(project_id) if project_id else []
        return (
            *documents_view,
            gr.Dropdown(choices=choices, value=None),
            sampling_section_choices(project_id),
        )

    def import_documents(project_id: str | None, files: list[str] | None):
        if not project_id:
            return "❌ 請先到「專案與連線設定」開啟專案", *document_view(None), gr.skip(), gr.skip()
        try:
            documents.import_pdfs(project_id, files or [])
        except ProjectError as exc:
            return f"❌ {exc}", *document_view(project_id), gr.skip(), gr.skip()
        return f"✅ 已匯入 {len(files or [])} 份 PDF", *document_view(project_id), gr.Group(visible=False), None

    def toggle_pdf_upload(project_id: str | None, targets: list[str] | None):
        """Action options run instead of staying selected: upload opens the upload panel, select all picks every PDF."""
        targets = targets or []
        if SELECT_ALL_PDF_OPTION in targets:
            return [item.filename for item in documents.list_documents_if_available(project_id)], gr.skip()
        if UPLOAD_PDF_OPTION not in targets:
            return gr.skip(), gr.skip()
        return [target for target in targets if target not in PDF_ACTION_OPTIONS], gr.Group(visible=True)

    def documents_tab_visibility(project_id: str | None, targets: list[str] | None):
        # Gradio drops hide updates sent while this tab is inactive (e.g. when opening a project
        # from tab 0), so re-apply visibility whenever the tab is selected.
        has_documents = bool(documents.list_documents_if_available(project_id))
        has_targets = any(target not in PDF_ACTION_OPTIONS for target in targets or [])
        return (
            gr.update(visible=has_documents),
            gr.update(visible=not has_documents),
            gr.Accordion(visible=has_targets),
        )

    def processing_section_update(project_id: str | None, targets: list[str] | None):
        """Show the section, opened, for selected PDFs; only indexing collapses it."""
        targets = [target for target in targets or [] if target not in PDF_ACTION_OPTIONS]
        return gr.Accordion(visible=bool(targets), open=True)

    def processing_options_view(project_id: str | None, targets: list[str] | None, edited_rows):
        targets = [target for target in targets or [] if target not in PDF_ACTION_OPTIONS]
        return processing_option_rows(project_id, targets, edited_rows), processing_section_update(project_id, targets)

    def preprocess_options(project_id: str, option_rows) -> dict[str, dict[str, object]]:
        """Saved options for every PDF, overridden by the rows shown for the selected PDFs."""
        existing = {item.filename for item in documents.list_documents_if_available(project_id)}
        saved = {name: options for name, options in documents.processing_options(project_id).items() if name in existing}
        return {**saved, **parse_processing_options(option_rows)}

    def task_progress_markup(fraction: float, status: str, detail: str = "") -> str:
        percent = round(min(max(fraction, 0.0), 1.0) * 100)
        return (
            '<div style="width:100%;padding:0.25rem 0">'
            f'<progress value="{percent}" max="100" '
            'style="width:100%;height:1rem;accent-color:var(--color-accent)"></progress>'
            '<div style="display:flex;justify-content:space-between;gap:1rem">'
            f'<span>{html.escape(detail)}</span><span>{percent}%｜{html.escape(status)}</span></div></div>'
        )

    def review_margin_options(
        project_id: str, filename: str, option_rows: object | None,
    ) -> tuple[dict[str, object], bool]:
        """Margins to show: unsaved values in the options table win over the last preprocessing run.

        The flag tells whether the table's margins differ from the ones the shown text was extracted with.
        """
        saved = documents.processing_options(project_id).get(filename, {})
        table = parse_processing_options(option_rows).get(filename)
        if table is None:
            return saved, False
        try:
            changed = IgnoredMargins.from_options(table) != IgnoredMargins.from_options(saved)
        except ProjectError:
            changed = True
        return table, changed

    def is_preprocessed(project_id: str, filename: str) -> bool:
        return any(
            item.filename == filename and item.preprocessed for item in documents.list_documents_if_available(project_id)
        )

    def filtered_reviews(
        project_id: str | None, filename: str | None, review_filter: str | None, option_rows: object | None = None,
    ) -> list[PageReview]:
        if not project_id or not filename:
            return []
        document = next((item for item in documents.list_documents_if_available(project_id) if item.filename == filename), None)
        if document is None:
            return []
        if document.preprocessed:
            reviews = documents.page_reviews(project_id, filename)
        else:
            # Not preprocessed yet: list the pages in the range typed in the options table.
            options, _ = review_margin_options(project_id, filename, option_rows)
            pages = document.pages or 0
            try:
                start = int(float(options.get("start_page") or 0))
                end_value = options.get("end_page")
                end = pages - 1 if end_value in (None, "") else int(float(end_value))
            except (TypeError, ValueError):
                start, end = 0, pages - 1
            reviews = [
                PageReview(page=index + 1, source="pending", text="")
                for index in range(max(start, 0), min(end, pages - 1) + 1)
            ]
        return [item for item in reviews if review_matches(item, review_filter)]

    def review_filter_update(
        project_id: str | None, filename: str | None, review_filter: str | None, option_rows: object | None = None,
        reset: bool = False,
    ):
        """Filter choices labelled with page counts, and the filter to use.

        ``reset`` picks the default for a newly reviewed PDF: Vision failures first, then
        blank/error pages, otherwise all pages.
        """
        try:
            reviews = filtered_reviews(project_id, filename, "全部", option_rows)
        except ProjectError:
            reviews = []
        counts = {name: sum(review_matches(item, name) for item in reviews) for name in REVIEW_FILTERS}
        if reset or review_filter not in REVIEW_FILTERS:
            review_filter = next((name for name in ("Vision 失敗", "空白／錯誤") if counts[name]), "全部")
        choices = [(f"{name}（{counts[name]}）", name) for name in REVIEW_FILTERS]
        return gr.update(choices=choices, value=review_filter), review_filter

    def markdown_code(text: str) -> str:
        """Inline code span, so text such as ``< REMOVAL >`` is not read as HTML or Markdown."""
        return f"`{text.replace('`', "'")}`"

    def review_margin_view(project_id: str, filename: str, page: int, option_rows: object | None):
        """The page image with ignored margins shaded, info lines on what they remove, and the clipped text layer."""
        options, changed = review_margin_options(project_id, filename, option_rows)
        try:
            preview = documents.margin_preview(project_id, filename, page, options)
        except ProjectError as exc:
            image = Image.open(io.BytesIO(documents.render_page_image(project_id, filename, page)))
            return image, [f"❌ 忽略比例無效：{exc}"], ""
        lines: list[str] = []
        sides = [
            f"{side} {points:g} pt"
            for side, points in zip(("上", "下", "左", "右"), preview.margin_points)
            if points
        ]
        if sides:
            lines.append(f"🟥 **忽略範圍**：{'、'.join(sides)}（紅色區域不讀取、不送 Vision）")
            removed = preview.removed_lines[:REVIEW_REMOVED_LINES_SHOWN]
            more = len(preview.removed_lines) - len(removed)
            shown = " ".join(markdown_code(line[:60]) for line in removed) or "無"
            lines.append(f"✂️ **裁掉文字**：{shown}{f' …另 {more} 行' if more > 0 else ''}")
        if changed:
            lines.append("⚠️ 表格中的比例與上次前處理不同，右側解析結果要重新前處理才會更新")
        return Image.open(io.BytesIO(preview.image_png)), lines, preview.kept_text

    def review_page_view(project_id: str | None, filename: str | None, page: object, option_rows: object | None = None):
        """Image, text and info lines of one page."""
        try:
            page_number = int(page)
            review = next(
                (item for item in filtered_reviews(project_id, filename, "全部", option_rows) if item.page == page_number),
                None,
            ) if project_id and filename else None
        except (TypeError, ValueError, ProjectError):
            review = None
        if review is None:
            return None, "", ""
        image, margin_lines, kept_text = review_margin_view(project_id, filename, review.page, option_rows)
        status = [f"📄 **{filename}　第 {review.page} 頁**", PAGE_SOURCE_LABELS[review.source]]
        notes: list[str] = []
        if review.source == "pending":
            notes.append("ℹ️ 右側為套用目前比例的文字層預覽，前處理後才會寫入")
            text = kept_text
        else:
            status.append("✅ 已檢查" if review.reviewed else "⬜ 未檢查")
            if review.edited:
                status.append("✏️ 已手動修改")
            if review.source_changed:
                notes.append("⚠️ 修改後重新前處理過且解析結果已變，請確認修改是否仍正確")
            if review.error:
                notes.append(f"❌ 錯誤：{' '.join(review.error.split())[:200]}")
            text = review.text
        # Markdown line breaks keep the info compact instead of one paragraph per line.
        return image, text, "  \n".join([" ｜ ".join(status), *margin_lines, *notes])

    def review_margin_refresh(project_id: str | None, filename: str | None, page: object, option_rows: object | None):
        """Redraw the margins after the options table changes, keeping unsaved edits in the editor."""
        image, text, info = review_page_view(project_id, filename, page, option_rows)
        pending = bool(project_id and filename) and not is_preprocessed(project_id, filename)
        return image, (text if pending else gr.skip()), info

    def review_refresh(
        project_id: str | None, filename: str | None, review_filter: str | None, page: object,
        option_rows: object | None = None,
    ):
        """Page, image, text and info, keeping the current page when it still matches the filter."""
        try:
            reviews = filtered_reviews(project_id, filename, review_filter, option_rows)
        except ProjectError as exc:
            return None, None, "", f"❌ {exc}"
        pages = [item.page for item in reviews]
        if not pages:
            return None, None, "", (f"{filename} 沒有符合「{review_filter}」的頁面" if filename else "")
        try:
            current = int(page)
        except (TypeError, ValueError):
            current = None
        selected = current if current in pages else pages[0]
        return selected, *review_page_view(project_id, filename, selected, option_rows)

    def review_sync(
        project_id: str | None, option_rows: object | None, filename: str | None, review_filter: str | None,
        page: object, force: bool = False,
    ):
        """Keep the reviewed PDF in step with the options table rows.

        The PDF stays while it is still in the table; edits to the table then only redraw the
        page (unsaved text in the editor is kept). Otherwise the first row is reviewed.
        """
        names = list(parse_processing_options(option_rows))
        if filename in names and not force:
            try:
                pages = [item.page for item in filtered_reviews(project_id, filename, review_filter, option_rows)]
                current = int(page)
            except (TypeError, ValueError, ProjectError):
                pages, current = [], None
            if current in pages:
                filter_update, _ = review_filter_update(project_id, filename, review_filter, option_rows)
                return (
                    gr.skip(), gr.skip(), *review_margin_refresh(project_id, filename, current, option_rows),
                    filter_update,
                )
        if filename not in names:
            filename, page = (names[0] if names else None), None
        filter_update, review_filter = review_filter_update(project_id, filename, review_filter, option_rows, reset=True)
        return filename, *review_refresh(project_id, filename, review_filter, page, option_rows), filter_update

    def review_pick(
        project_id: str | None, option_rows: object | None, filename: str | None, review_filter: str | None,
        evt: gr.SelectData,
    ):
        """Clicking a row of the options table reviews that PDF; clicks within the current PDF's row change nothing."""
        picked = Path(str((evt.row_value or [None])[0])).name if evt.row_value else None
        if not picked or picked == filename:
            return (gr.skip(),) * 6
        filter_update, review_filter = review_filter_update(project_id, picked, review_filter, option_rows, reset=True)
        return picked, *review_refresh(project_id, picked, review_filter, None, option_rows), filter_update

    def review_step(
        project_id: str | None, filename: str | None, review_filter: str | None, page: object, step: int,
        option_rows: object | None = None,
    ):
        try:
            pages = [item.page for item in filtered_reviews(project_id, filename, review_filter, option_rows)]
        except ProjectError:
            pages = []
        if not pages:
            return None, None, "", ""
        try:
            current = int(page)
        except (TypeError, ValueError):
            current = pages[0]
        later = [number for number in pages if (number > current if step > 0 else number < current)]
        target = (min(later) if step > 0 else max(later)) if later else current
        return target, *review_page_view(project_id, filename, target, option_rows)

    def review_previous_page(
        project_id: str | None, filename: str | None, review_filter: str | None, page: object,
        option_rows: object | None = None,
    ):
        return review_step(project_id, filename, review_filter, page, -1, option_rows)

    def review_save(project_id: str | None, filename: str | None, page: object, text: str | None, revert: bool = False):
        if not project_id or not filename or page in (None, ""):
            return "❌ 請先選擇 PDF 與頁面"
        if not is_preprocessed(project_id, filename):
            return "❌ 此 PDF 尚未前處理，請先執行前處理再儲存"
        try:
            if revert:
                review = documents.revert_page_text(project_id, filename, int(page))
                return f"✅ 第 {review.page} 頁已還原為解析結果；需重新建立 Graph 才會套用"
            review = documents.save_page_text(project_id, filename, int(page), text or "")
        except (ProjectError, ValueError) as exc:
            return f"❌ {exc}"
        edited = "，內容與解析結果不同，已標示為手動修改" if review.edited else ""
        return f"✅ 第 {review.page} 頁已儲存並標示已檢查{edited}；需重新建立 Graph 才會套用"

    def review_save_next(
        project_id: str | None, filename: str | None, review_filter: str | None, page: object, text: str | None,
        option_rows: object | None = None, locked: bool = False,
    ):
        """Save the page, then move to the next page matching the filter.

        In the read-only view after indexing (``locked``) the page is not saved, only stepped.
        """
        if locked:
            target, *view = review_step(project_id, filename, review_filter, page, 1, option_rows)
            last = target is not None and page not in (None, "") and target == int(page)
            return ("已是最後一頁" if last else ""), target, *view
        message = review_save(project_id, filename, page, text)
        if message.startswith("❌"):
            return message, *(gr.skip(),) * 4
        target, *view = review_step(project_id, filename, review_filter, page, 1, option_rows)
        if target == int(page):
            message += "；已是最後一頁"
        return message, target, *view

    def review_mode_view(project_id: str | None, reprocess_requested: bool = False):
        """Read-only page review once every PDF is in the graph, until 重新前處理 is pressed.

        Outputs: locked flag, 重新前處理, 開始前處理, the editing buttons (Vision, retry Vision,
        text layer, revert), the save/next button, the editor, the Vision settings and the
        page list section.
        """
        items = documents.list_documents_if_available(project_id)
        locked = bool(items) and all(item.preprocessed and item.indexed for item in items) and not reprocess_requested
        # Hidden with a class: running_job_views re-shows idle start buttons by visibility.
        hidden = gr.update(elem_classes=["mode-hidden"] if locked else [])
        return (
            locked,
            gr.update(visible=locked),
            hidden,
            hidden, hidden, hidden, hidden,
            gr.update(
                value="下一頁 ▶" if locked else "儲存並前往下一頁 ▶",
                variant="secondary" if locked else "primary",
            ),
            gr.update(
                interactive=not locked,
                label=(
                    "解析結果（已建圖，僅供對照；要修改請按「重新前處理」）" if locked
                    else "解析結果（可直接修改，此為送去建圖的文字）"
                ),
            ),
            gr.update(interactive=not locked), gr.update(interactive=not locked), gr.update(interactive=not locked),
            hidden,
        )

    def review_extract(
        project_id: str | None, filename: str | None, page: object, use_vision: bool,
        vision_model: str | None = None, vision_scope: str | None = None,
        reasoning_effort: str = "none",
    ):
        """Extract the page again into the editor without saving it."""
        if not project_id or not filename or page in (None, ""):
            return gr.skip(), "❌ 請先選擇 PDF 與頁面"
        if not is_preprocessed(project_id, filename):
            return gr.skip(), "❌ 此 PDF 尚未前處理，請先執行前處理"
        try:
            vision = vision_settings(project_id, vision_model, vision_scope, reasoning_effort) if use_vision else None
            if use_vision and vision is None:
                return gr.skip(), "❌ 請先在「前處理設定」選擇 Vision 模型"
            text = documents.extract_page_text(project_id, filename, int(page), vision)
        except Exception as exc:
            return gr.skip(), f"❌ {exc}"
        source = "Vision" if use_vision else "文字層"
        return text, f"⏳ 已以{source}重新解析第 {int(page)} 頁，**尚未儲存**；確認後請按「儲存並標示已檢查」"

    def review_retry_vision(
        project_id: str | None, filename: str | None, review_filter: str | None, page: object,
        option_rows: object | None, vision_model: str | None, vision_scope: str | None,
        reasoning_effort: str = "none", job: Job | None = None,
    ):
        """Transcribe the PDF's Vision-failed pages again and save the recovered ones.

        Yields (status, progress, review screen, page, image, text, info, filter): the page
        review is replaced by a progress bar while it runs and comes back refreshed at the end.
        """
        skip_review = (gr.skip(),) * 5

        def fail(message: str):
            return message, gr.skip(), gr.skip(), *skip_review

        if not project_id or not filename:
            yield fail("❌ 請先選擇 PDF")
            return
        if not is_preprocessed(project_id, filename):
            yield fail("❌ 此 PDF 尚未前處理，請先執行前處理")
            return
        if jobs.is_running(project_id, "preprocess"):
            yield fail("❌ 前處理執行中，請待完成後再重跑")
            return
        if jobs.is_running(project_id, "vision_pages"):
            yield fail("❌ 重跑清單頁面執行中，請待完成後再重跑")
            return
        try:
            vision = vision_settings(project_id, vision_model, vision_scope, reasoning_effort)
        except ProjectError as exc:
            yield fail(f"❌ {exc}")
            return
        if vision is None:
            yield fail("❌ 請先在「前處理設定」選擇 Vision 模型")
            return

        updates: queue.Queue[tuple[int, int, str]] = queue.Queue()
        result_holder: list[tuple[list[int], list[int]]] = []
        error_holder: list[BaseException] = []

        def worker_task() -> None:
            try:
                result_holder.append(documents.retry_vision_fallbacks(
                    project_id, filename, vision, stop_event=stop_event_of(job),
                    progress_callback=lambda done, total, name: updates.put((done, total, name)),
                ))
            except BaseException as exc:
                error_holder.append(exc)

        worker = start_worker(job, worker_task)
        progress = task_progress_markup(0, "重跑 Vision 中", f"{filename}｜準備頁面…")
        yield "⏳ 重跑 Vision 失敗頁中…", progress, gr.update(visible=False), *skip_review
        while worker.is_alive() or not updates.empty():
            try:
                done, total, name = updates.get(timeout=0.25)
                while not updates.empty():
                    done, total, name = updates.get_nowait()
            except queue.Empty:
                continue
            progress = task_progress_markup(done / total if total else 0, "重跑 Vision 中", f"{name}｜已處理 {done} / {total} 頁")
            yield gr.skip(), progress, gr.skip(), *skip_review
        worker.join()
        stopped = job is not None and job.stop_requested
        if error_holder:
            message = f"❌ {error_holder[0]}"
            recovered, failing = [], []
        else:
            recovered, failing = result_holder[0]
            message = f"{'🛑 已停止' if stopped else '✅ 已重跑 Vision'}：{len(recovered)} 頁成功"
            if failing:
                message += f"，{len(failing)} 頁仍失敗（第 {'、'.join(map(str, failing))} 頁）"
            if recovered:
                message += "；需重新建立 Graph 才會套用"
        progress = task_progress_markup(
            1 if not (stopped or error_holder) else 0,
            "已停止" if stopped else ("重跑失敗" if error_holder else "重跑 Vision 完成"),
            f"成功 {len(recovered)} 頁、仍失敗 {len(failing)} 頁" if not error_holder else "",
        )
        filter_update, review_filter = review_filter_update(
            project_id, filename, review_filter, option_rows,
            reset=review_filter == "Vision 失敗" and not failing,
        )
        yield (
            message, progress, gr.update(visible=True),
            *review_refresh(project_id, filename, review_filter, page, option_rows), filter_update,
        )

    def page_list_summary(project_id: str | None, list_file: str | None, selection: str | None) -> str:
        """How much of an imported page list is done; also tells after a page reload."""
        if not project_id or not list_file:
            return ""
        try:
            chosen = select_pages(read_page_list(list_file), selection)
            pending = documents.pending_rerun_pages(project_id, chosen)
        except (ProjectError, OSError, ValueError) as exc:
            return f"❌ {exc}"
        left = sum(map(len, pending.values()))
        message = f"共 {len(chosen.pages)} 本 {chosen.total} 頁，送出前順時針轉 {chosen.rotate} 度｜已完成 {chosen.total - left} 頁、未完成 {left} 頁"
        return message + (f"：{page_labels(pending)}" if 0 < left <= 50 else "")

    def rerun_listed_pages(
        project_id: str | None, list_file: str | None, selection: str | None, include_completed: bool,
        vision_model: str | None, vision_scope: str | None, reasoning_effort: str = "none", job: Job | None = None,
    ):
        """Transcribe the pages of an imported list again; yields (status, progress)."""
        if not project_id or not list_file:
            yield "❌ 請先匯入頁碼清單（JSON）", gr.skip()
            return
        for kind in ("preprocess", "vision_retry", "index"):
            if jobs.is_running(project_id, kind):
                yield f"❌ 「{JOB_BUTTON_LABELS[kind][0]}」執行中，請待完成後再重跑", gr.skip()
                return
        try:
            chosen = select_pages(read_page_list(list_file), selection)
            documents.pending_rerun_pages(project_id, chosen)
            vision = vision_settings(project_id, vision_model, vision_scope, reasoning_effort)
        except (ProjectError, OSError, ValueError) as exc:
            yield f"❌ {exc}", gr.skip()
            return
        if vision is None:
            yield "❌ 請先選擇 Vision 模型", gr.skip()
            return

        updates: queue.Queue[tuple[int, int, str]] = queue.Queue()
        result_holder: list[PageListResult] = []
        error_holder: list[BaseException] = []

        def worker_task() -> None:
            try:
                result_holder.append(documents.rerun_vision_pages(
                    project_id, chosen, vision, stop_event=stop_event_of(job),
                    progress_callback=lambda done, total, name: updates.put((done, total, name)),
                    include_completed=bool(include_completed),
                ))
            except BaseException as exc:
                error_holder.append(exc)

        worker = start_worker(job, worker_task)
        yield "⏳ 重跑清單頁面中…每完成一小批就會存檔，可隨時停止", task_progress_markup(0, "重跑清單頁面中", "準備頁面…")
        while worker.is_alive() or not updates.empty():
            try:
                done, total, name = updates.get(timeout=0.25)
                while not updates.empty():
                    done, total, name = updates.get_nowait()
            except queue.Empty:
                continue
            yield gr.skip(), task_progress_markup(
                done / total if total else 0, "重跑清單頁面中", f"{name}｜已處理 {done} / {total} 頁",
            )
        worker.join()
        if error_holder:
            yield (
                f"❌ {error_holder[0]}\n\n{page_list_summary(project_id, list_file, selection)}",
                task_progress_markup(0, "重跑失敗", "已完成的頁面都已存檔"),
            )
            return
        result = result_holder[0]
        completed = sum(map(len, result.completed.values()))
        failed = sum(map(len, result.failed.values()))
        stopped = job is not None and job.stop_requested
        icon = "🛑 已停止" if stopped else ("❌ 已中止" if result.abort_reason else ("⚠️ 已重跑" if failed else "✅ 已重跑"))
        lines = [f"{icon}：{completed} 頁成功、{failed} 頁失敗、{result.skipped} 頁先前已完成而略過、{result.remaining} 頁未執行"]
        if result.abort_reason:
            lines.append(f"中止原因：{result.abort_reason}")
        if failed:
            lines.append(f"失敗頁（保留原文字，再按一次會重送）：{page_labels(result.failed)}")
            lines.extend(
                f"- {Path(name).stem} p.{page}：{reason}" for name, pages in result.failed.items() for page, reason in pages.items()
            )
        if result.replaced_edits:
            lines.append(f"取代了手動修改、需再核對：{page_labels(result.replaced_edits)}")
        if completed:
            lines.append("需重新建立 Graph 才會套用")
        finished = not stopped and not result.abort_reason
        yield "\n\n".join(lines), task_progress_markup(
            1 if finished else 0, "重跑清單頁面完成" if finished else "已停止",
            f"成功 {completed} 頁、失敗 {failed} 頁、未執行 {result.remaining} 頁",
        )

    def vision_settings(project_id: str, model: str | None, scope: str | None, reasoning_effort: str = "none") -> VisionSettings | None:
        if not model or model == VISION_DISABLED:
            return None
        api_key = connections.get_api_key(project_id)
        if not api_key:
            raise ProjectError("使用 Vision 前請先在「專案與連線設定」設定 API Key")
        if model not in connections.available_chat_models():
            raise ProjectError(f"Vision 模型不在可用清單：{model}")
        return VisionSettings(
            model=model,
            scope=scope or DEFAULT_VISION_SCOPE,
            reasoning_effort=reasoning_effort if connections.supports_reasoning(model) else None,
            api_base_url=connections.get_api_base_url(),
            api_key=api_key,
        )

    def run_preprocess(
        project_id: str, option_rows, targets: list[str] | None, vision: VisionSettings | None = None,
        job: Job | None = None,
    ):
        """Run preprocessing in a worker thread, yielding progress markup until it returns the report."""
        updates: queue.Queue[tuple[int, int, str]] = queue.Queue()
        result_holder: list[object] = []
        error_holder: list[BaseException] = []

        def worker_task() -> None:
            try:
                result_holder.append(
                    documents.preprocess(
                        project_id,
                        preprocess_options(project_id, option_rows),
                        filenames=targets or None,
                        progress_callback=lambda done, total, name: updates.put((done, total, name)),
                        vision=vision,
                        stop_event=stop_event_of(job),
                    )
                )
            except BaseException as exc:
                error_holder.append(exc)

        worker = start_worker(job, worker_task)
        yield task_progress_markup(0, "前處理中", "準備開啟 PDF…")
        latest: tuple[int, int, str] | None = None
        while worker.is_alive() or not updates.empty():
            try:
                latest = updates.get(timeout=0.25)
                while not updates.empty():
                    latest = updates.get_nowait()
            except queue.Empty:
                continue
            done, total, name = latest
            yield task_progress_markup(done / total if total else 0, "前處理中", f"{name}｜已處理 {done} / {total} 頁")
        worker.join()
        if error_holder:
            raise error_holder[0]
        return result_holder[0]

    def preprocess_message(report) -> str:
        if report.stopped:
            total = len(report.completed_documents) + len(report.unprocessed_documents)
            message = f"🛑 已停止：完成 {len(report.completed_documents)} / {total} 份 PDF"
            if report.unprocessed_documents:
                message += f"；未處理（維持原本的前處理結果）：{'、'.join(report.unprocessed_documents)}"
            return message
        message = (
            f"✅ 前處理完成（{report.documents} 份 PDF）：成功 {report.successful_pages} 頁、"
            f"無文字 {report.empty_pages} 頁、錯誤 {report.error_pages} 頁"
        )
        if report.edited_pages:
            message += f"；保留 {report.edited_pages} 頁手動修改（可在「逐頁檢查」篩選「已修改」）"
        return f"{message}\n\n{vision_summary(report)}" if report.vision_model else message

    def vision_summary(report) -> str:
        summary = f"Vision（{report.vision_model}）解析 {report.vision_pages} 頁"
        usage = vision_usage_summary(report)
        if report.vision_abort_reason:
            reason = " ".join(report.vision_abort_reason.split())[:160]
            return f"⚠️ {summary}，已中止：{reason}；{report.vision_fallback_pages} 頁改用文字層{usage}"
        if report.vision_fallback_pages:
            return (
                f"⚠️ {summary}；{report.vision_fallback_pages} 頁解析失敗，改用文字層"
                f"（詳見 processed/report.json）{usage}"
            )
        return f"{summary}，其餘頁面使用文字層{usage}"

    def vision_usage_summary(report) -> str:
        if not report.vision_usage_pages:
            return ""
        return (
            f"；用量 input {report.vision_prompt_tokens:,} / output {report.vision_completion_tokens:,} tokens"
            f"（{report.vision_usage_pages} 頁有回報）"
        )

    def preprocess_documents(
        project_id: str | None,
        option_rows: list[list[object]] | None,
        targets: list[str] | None,
        vision_model: str | None = None,
        vision_scope: str | None = None,
        reasoning_effort: str = "none",
        job: Job | None = None,
    ):
        if not project_id:
            yield "❌ 請先到「專案與連線設定」開啟專案", "", *document_view(None)
            return
        if jobs.is_running(project_id, "vision_retry"):
            yield "❌ 重跑 Vision 失敗頁執行中，請待完成或停止後再前處理", "", *document_view(project_id)
            return
        if jobs.is_running(project_id, "vision_pages"):
            yield "❌ 重跑清單頁面執行中，請待完成或停止後再前處理", "", *document_view(project_id)
            return
        try:
            vision = vision_settings(project_id, vision_model, vision_scope, reasoning_effort)
        except ProjectError as exc:
            yield f"❌ {exc}", "", *document_view(project_id)
            return
        steps = run_preprocess(project_id, option_rows, targets, vision, job)
        progress = ""
        try:
            while True:
                progress = next(steps)
                yield "⏳ 前處理執行中…", progress, gr.skip(), gr.skip(), gr.skip(), gr.skip()
        except StopIteration as finished:
            report = finished.value
        except (ProjectError, OSError, TypeError, ValueError) as exc:
            yield f"❌ {exc}", progress, *document_view(project_id)
            return
        if report.stopped:
            total = len(report.completed_documents) + len(report.unprocessed_documents)
            final_progress = task_progress_markup(
                len(report.completed_documents) / total if total else 0, "已停止",
                f"完成 {len(report.completed_documents)} / {total} 份 PDF",
            )
        else:
            final_progress = task_progress_markup(1, "前處理完成", f"共 {report.pages} 頁")
        yield preprocess_message(report), final_progress, *document_view(project_id)

    def remove_documents(project_id: str | None, filenames: list[str] | None, confirmed: bool):
        if not project_id or not filenames:
            return "❌ 請先在「選擇要前處理／建圖的 PDF」選擇要刪除的 PDF", *document_view(project_id), False
        if not confirmed:
            return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip(), False
        removed: list[str] = []
        try:
            for filename in filenames:
                documents.remove_pdf(project_id, filename)
                removed.append(filename)
        except ProjectError as exc:
            prefix = f"已刪除 {'、'.join(removed)}；" if removed else ""
            return f"❌ {prefix}{exc}", *document_view(project_id), False
        return f"✅ 已刪除 {'、'.join(removed)}；請重新建立 Graph", *document_view(project_id), False

    def build_index(
        project_id: str | None,
        chat_model: str | None,
        targets: list[str] | None = None,
        option_rows: list[list[object]] | None = None,
        vision_model: str | None = None,
        vision_scope: str | None = None,
        reasoning_effort: str = "none",
        indexing_reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        job: Job | None = None,
    ):
        if not project_id:
            yield "❌ 請先到「專案與連線設定」開啟專案", "", ""
            return
        if jobs.is_running(project_id, "vision_pages"):
            yield "❌ 重跑清單頁面執行中，請待完成或停止後再建圖", "", ""
            return
        try:
            items = documents.list_documents(project_id)
        except ProjectError as exc:
            yield f"❌ {exc}", "", ""
            return
        # Selected PDFs that were never preprocessed are preprocessed first, then the whole graph is rebuilt.
        pending = [item.filename for item in items if item.filename in set(targets or []) and not item.preprocessed]
        vision = None
        if pending:
            try:
                vision = vision_settings(project_id, vision_model, vision_scope, reasoning_effort)
            except ProjectError as exc:
                yield f"❌ 前處理失敗：{exc}", "", ""
                return
        elif all(not item.preprocessed for item in items):
            yield "❌ 沒有已前處理的 PDF，請先選擇 PDF 並執行前處理", "", ""
            return
        model_label = chat_model or connections.get_chat_model()
        events: queue.Queue[tuple[str, object]] = queue.Queue()
        outcome: dict[str, object] = {"phase": "preprocess" if pending else "index"}
        stop_event = stop_event_of(job)

        # One worker runs preprocessing and indexing, so the job stays registered (and
        # stoppable) for the whole build even if the page is reloaded in between.
        def run_build() -> None:
            try:
                if pending:
                    report = documents.preprocess(
                        project_id,
                        preprocess_options(project_id, option_rows),
                        filenames=pending,
                        progress_callback=lambda done, total, name: events.put(("preprocess", (done, total, name))),
                        vision=vision,
                        stop_event=stop_event,
                    )
                    if report.stopped:
                        outcome["preprocess_report"] = report
                        return
                current = documents.list_documents(project_id)
                excluded = [item.filename for item in current if not item.preprocessed]
                if len(excluded) == len(current):
                    raise ProjectError("沒有已前處理的 PDF，請先選擇 PDF 並執行前處理")
                outcome["excluded"] = excluded
                outcome["phase"] = "index"
                events.put(("index", None))
                outcome["result"] = indexing.build(
                    project_id, log_callback=lambda chunk: events.put(("log", chunk)), chat_model=chat_model,
                    reasoning_effort=indexing_reasoning_effort, stop_event=stop_event,
                )
            except BaseException as exc:
                outcome["error"] = exc

        def index_progress(log: str, status: str = "建圖中") -> str:
            state = parse_indexing_progress(log)
            if not state.total_workflows:
                return task_progress_markup(0, status, "初始化 GraphRAG…")
            current = f"｜目前：{state.current_workflow}" if state.current_workflow else ""
            return task_progress_markup(
                state.fraction,
                status,
                f"已完成 {state.completed_workflows} / {state.total_workflows} 個 workflow{current}",
            )

        def excluded_note() -> str:
            excluded = outcome.get("excluded") or []
            return f"（未前處理、不納入圖譜：{'、'.join(excluded)}）" if excluded else ""

        worker = start_worker(job, run_build)
        log = ""
        progress = ""
        preprocessing = f"⏳ 建圖前先前處理：{'、'.join(pending)}"
        if pending:
            progress = task_progress_markup(0, "前處理中", "準備開啟 PDF…")
            yield preprocessing, "", progress
        else:
            yield f"⏳ GraphRAG 建圖執行中…（模型：{model_label}）", "", index_progress(log)
        # The UI gets the condensed log, and only when an update differs from the last one sent:
        # resending the whole verbose log every 0.25 s froze the browser (SM3E: 1.6 MB).
        last_sent: tuple[str, str, str] | None = None
        while worker.is_alive() or not events.empty():
            try:
                pending_events = [events.get(timeout=0.25)]
            except queue.Empty:
                pending_events = []
            while True:
                try:
                    pending_events.append(events.get_nowait())
                except queue.Empty:
                    break
            update: tuple[str, str, str] | None = None
            for kind, value in pending_events:
                if kind == "preprocess":
                    done, total, name = value
                    progress = task_progress_markup(done / total if total else 0, "前處理中", f"{name}｜已處理 {done} / {total} 頁")
                    update = (preprocessing, "", progress)
                elif kind == "log":
                    log += str(value)
            if outcome["phase"] == "index":
                update = (
                    f"⏳ GraphRAG 建圖執行中…（模型：{model_label}）{excluded_note()}",
                    condense_indexing_log(log), index_progress(log),
                )
            if update is not None and update != last_sent:
                last_sent = update
                yield update
        worker.join()
        if "error" in outcome:
            error = outcome["error"]
            if outcome["phase"] == "preprocess":
                yield f"❌ 前處理失敗：{error}", "", progress
            else:
                yield f"❌ {error}", condense_indexing_log(log), index_progress(log, "建圖失敗")
            return
        if "preprocess_report" in outcome:
            report = outcome["preprocess_report"]
            yield f"{preprocess_message(report)}；未建圖", "", task_progress_markup(0, "已停止", "建圖前的前處理已停止")
            return
        result = outcome["result"]
        if result.status == "STOPPED":
            state = parse_indexing_progress(log)
            yield (
                f"🛑 已停止：完成 {state.completed_workflows} / {state.total_workflows} 個 workflow｜{result.last_message}",
                condense_indexing_log(log),
                index_progress(log, "已停止"),
            )
            return
        icon = "✅" if result.status == "INDEXED" else "❌"
        summary = (
            f"{icon} {result.status}｜建圖模型：{model_label}｜"
            f"耗時 {result.duration_seconds:.1f} 秒｜{result.last_message}{excluded_note()}"
        )
        final_progress = (
            task_progress_markup(1, "建圖完成", "所有 workflow 已完成")
            if result.status == "INDEXED"
            else index_progress(log, "建圖失敗")
        )
        yield summary, condense_indexing_log(log), final_progress

    def preprocess_hiding_review(*args, **kwargs):
        """Hide the page review while preprocessing rewrites the pages it shows."""
        for update in preprocess_documents(*args, **kwargs):
            yield (*update, gr.update(visible=False))

    preprocess_hiding_review.__name__ = preprocess_documents.__name__
    preprocess_hiding_review.__qualname__ = preprocess_documents.__qualname__

    def build_index_showing_log(*args, **kwargs):
        """Show the indexing log only while it has content to stream; collapse the settings section once."""
        section = gr.Accordion(open=False)
        for message, log, progress in build_index(*args, **kwargs):
            yield message, gr.update(value=log, visible=bool(log)), progress, section
            section = gr.skip()

    # 事件以函式名稱識別，沿用 build_index 的名稱
    build_index_showing_log.__name__ = build_index.__name__
    build_index_showing_log.__qualname__ = build_index.__qualname__

    def create_project(
        project_id: str,
        display_name: str,
        vehicle_name: str,
        manual_version: str,
        description: str,
    ):
        try:
            project = store.create(
                project_id=project_id,
                display_name=display_name,
                vehicle_name=vehicle_name,
                manual_version=manual_version,
                description=description,
            )
        except ProjectError as exc:
            selector = gr.Dropdown(choices=project_selector_choices())
            return (
                f"❌ {exc}",
                project_table_rows(store),
                project_id,
                display_name,
                vehicle_name,
                manual_version,
                description,
                selector,
                {},
                gr.Group(visible=True),
                gr.Button(visible=False),
            )
        selector = gr.Dropdown(
            choices=project_selector_choices(),
            value=project.project_id,
        )
        return (
            f"✅ 已建立專案 {project.project_id}",
            project_table_rows(store),
            "",
            "",
            "",
            "",
            "",
            selector,
            asdict(project),
            gr.Group(visible=False),
            gr.Button(visible=True),
        )

    with gr.Blocks(title="汽車維修 GraphRAG 管理後台") as demo:
        gr.Markdown("# 汽車維修 GraphRAG 管理後台")
        active_project_id = gr.State(value=None)
        active_project_banner = gr.Markdown(active_project_label(None))
        running_jobs_notice = gr.Markdown(visible=False)
        running_jobs_timer = gr.Timer(2.0, active=False)
        document_project = active_project_id
        query_project = active_project_id
        batch_project = active_project_id
        review_project = active_project_id
        gold_project = active_project_id
        retrieval_project = active_project_id
        automatic_project = active_project_id
        sampling_project = active_project_id
        with gr.Tab("0 專案與連線設定"):
            with gr.Accordion("專案工作區", open=True, elem_classes=["static-section", "bold-title"]):
                with gr.Group():
                    selected_project = gr.Dropdown(
                        choices=project_selector_choices(),
                        label="選擇專案",
                        info="請選擇一項專案",
                        value=None,
                        allow_custom_value=False,
                    )
                    selected_project_details = gr.JSON(label="專案資料", visible=False, elem_classes="padded-block")
                    project_enabled = gr.Checkbox(
                        label="啟用一般使用者查詢", value=True,
                        info="專案還需完成建圖（索引狀態為 INDEXED）才會出現在前台；專案清單的「啟用」欄顯示前台實際是否可查詢。",
                    )
                    with gr.Row(elem_classes="button-row"):
                        open_project_button = gr.Button("開啟專案", variant="primary", elem_classes="rounded-button")
                        update_project_enabled_button = gr.Button("更新啟用狀態", elem_classes="rounded-button")
                        export_project_button = gr.Button("匯出專案", elem_classes="rounded-button")
                        delete_button = gr.Button("刪除專案", variant="stop", elem_classes="rounded-button")
                    # 由匯出按鈕的確認對話框寫入（是否包含 LLM 快取），不顯示於畫面
                    export_include_cache = gr.Checkbox(visible=False)
                    # 匯出進度條與結果顯示在按鈕正下方；先寫入「準備打包」讓區塊可見，進度條才看得到
                    project_export_status = gr.Markdown(elem_classes="collapse-when-empty")
                    project_export_file = gr.File(label="專案匯出檔", visible=False, interactive=False)
                    # 由刪除按鈕的確認對話框寫入，不顯示於畫面
                    delete_confirmation = gr.Checkbox(visible=False)
                open_project_progress = gr.HTML(visible=False)
                open_project_result = gr.Markdown(elem_classes="collapse-when-empty")
                project_activation_result = gr.Markdown(elem_classes="collapse-when-empty")

            # 開啟專案後才顯示，且只在下拉選單選的就是已開啟專案時顯示
            with gr.Accordion(
                "前台使用者預設查詢設定（依專案）", open=False, visible=False, elem_classes=["bold-title"]
            ) as portal_defaults_section:
                gr.Markdown(
                    "調整目前開啟專案的前台預設值。設定會套用到一般使用者入口選取此專案後的新查詢。"
                    "模型可選擇沿用全域預設；若要讓前台與管理後台共用回答快取，請讓策略、模型、推理深度與回答格式一致。"
                )

                with gr.Group():
                    with gr.Row():
                        portal_default_method = gr.Dropdown(
                            choices=STANDARD_QUERY_METHOD_CHOICES,
                            value="local",
                            label="預設搜尋策略",
                        )
                        portal_default_chat_model = gr.Dropdown(
                            choices=portal_default_model_choices(),
                            value="",
                            label="預設回答模型",
                        )
                        portal_default_reasoning_effort = gr.Dropdown(
                            choices=REASONING_EFFORT_CHOICES,
                            value=DEFAULT_REASONING_EFFORT,
                            label="預設推理深度（僅支援推理深度的模型）",
                        )
                        portal_default_response_type = gr.Dropdown(
                            choices=list(EXPERIMENT_RESPONSE_TYPE_OPTIONS),
                            value=DEFAULT_EXPERIMENT_RESPONSE_TYPE,
                            label="預設回答格式",
                        )
                    semantic_cache_mode = gr.Dropdown(
                            choices=[("關閉", "off"), ("觀察（Shadow）", "shadow"), ("服務（Serving）", "serving")],
                            value="off", label="本專案語意快取模式（預設關閉）",
                            info="Shadow 會呼叫 Embedding API 記錄候選，但仍執行全新查詢；Serving 僅在全域開關及校準門檻有效時回傳相似問題的完整結果。"
                        )
                    with gr.Row(elem_classes="button-row"):
                        save_portal_defaults_button = gr.Button(
                            "儲存前台預設設定", variant="primary", elem_classes="rounded-button"
                        )
                        refresh_semantic_cache_status_button = gr.Button(
                            "重新整理快取狀態", elem_classes="rounded-button"
                        )
                        clear_project_query_cache_button = gr.Button("清除本專案快取", elem_classes="rounded-button")
                portal_defaults_result = gr.Markdown(elem_classes="collapse-when-empty")
                project_query_cache_action_status = gr.Markdown(elem_classes="collapse-when-empty")
                project_query_cache_status = gr.Markdown("查詢快取：尚未選擇專案")
                semantic_cache_status = gr.Markdown("⚠️ 語意快取：尚未選擇專案")

            with gr.Group(visible=False) as new_project_group:
                with gr.Accordion("建立新專案", open=True, elem_classes=["static-section", "bold-title"]):
                    with gr.Group():
                        project_id = gr.Textbox(label="Project ID", placeholder="L33-SM3E")
                        display_name = gr.Textbox(label="顯示名稱", placeholder="L33 / SM3E")
                        with gr.Row():
                            vehicle_name = gr.Textbox(label="車型", placeholder="L33")
                            manual_version = gr.Textbox(label="手冊版本", placeholder="SM3E")
                        description = gr.Textbox(label="說明", lines=3)
                        with gr.Row(elem_classes="button-row"):
                            create_button = gr.Button("建立專案", variant="primary", elem_classes="rounded-button")
            with gr.Group(visible=False) as import_project_group:
                with gr.Accordion("匯入專案", open=True, elem_classes=["static-section", "bold-title"]):
                    with gr.Group():
                        project_import_file = gr.File(
                            label="專案匯出檔（由本系統「匯出專案」產生的 .zip）",
                            file_types=[".zip"],
                            type="filepath",
                        )
                        project_import_new_id = gr.Textbox(
                            label="新的 Project ID（選填）",
                            placeholder="留空則沿用匯出檔中的 Project ID；與既有專案同名時填入新名稱",
                        )
                        project_import_display_name = gr.Textbox(
                            label="新的顯示名稱（選填）",
                            placeholder="留空時：有填新的 Project ID 就以它作為顯示名稱，否則沿用匯出檔中的名稱",
                        )
                        with gr.Row(elem_classes="button-row"):
                            # 檔案上傳完成前停用，避免在上傳途中送出空值
                            import_project_button = gr.Button(
                                "匯入專案", variant="primary", interactive=False, elem_classes="rounded-button"
                            )
            # 建立、匯入與刪除專案的結果
            result = gr.Markdown(elem_classes="collapse-when-empty")

            with gr.Accordion("專案清單", open=True, elem_classes=["static-section", "bold-title"]):
                project_table = gr.Dataframe(
                    headers=PROJECT_COLUMNS,
                    value=refresh_projects,
                    interactive=False,
                    datatype=["str", "str", "number", "str", "bool", "str"],
                    label="Projects",
                )
                with gr.Row(elem_classes="button-row"):
                    refresh_button = gr.Button("重新整理", elem_classes="rounded-button")

            with gr.Accordion(
                "LiteLLM 連線設定（所有專案共用）",
                open=True,
                elem_classes=["static-section", "bold-title"],
            ):
                connection_state = gr.Markdown(value=connection_status)
                gr.Markdown("所有模型都經由 LiteLLM proxy 呼叫，設定方式見 `docs/03_LiteLLM模型設定.md`。")
                with gr.Row():
                    api_base_url = gr.Textbox(
                        label="LiteLLM Base URL",
                        value=connections.get_api_base_url,
                        placeholder=DEFAULT_API_BASE_URL,
                    )
                    api_key = gr.Textbox(
                        label="LiteLLM Key",
                        value=connections.get_api_key() or "",
                        type="password",
                        placeholder="輸入 LiteLLM master key 或 virtual key",
                    )
                connection_models = gr.CheckboxGroup(
                    label="可用模型（LiteLLM config.yaml 的 model_name）",
                    choices=chat_model_choices(),
                    value=lambda: chat_model_choices(),
                    info="按「測試連線」列出 proxy 可用的模型後勾選；各頁的模型選單只列出勾選的模型",
                )
                with gr.Row():
                    chat_model = gr.Dropdown(
                        choices=chat_model_choices(),
                        value=connections.get_chat_model,
                        label="預設 Chat 模型",
                        info="建圖、查詢、生題、回答模型選單的初始值，也是評測與新實驗組的預設模型；「生成候選題」沒有模型選單，固定使用此模型",
                    )
                    embedding_model = gr.Dropdown(
                        choices=list(connections.available_embedding_models()),
                        value=connections.get_embedding_model,
                        label="Embedding 模型",
                        info="須與建立索引時相同；更換後必須重新建圖",
                    )
                connection_reasoning_models = gr.State(None)
                connection_embedding_models = gr.State(None)

                with gr.Row(elem_classes="button-row"):
                    test_connection_button = gr.Button("測試連線", elem_classes="rounded-button")
                    save_connection_button = gr.Button("儲存連線設定", variant="primary", elem_classes="rounded-button")
                connection_result = gr.Markdown()

        with gr.Tab("1 文件與建圖", interactive=False) as documents_tab:
            document_empty_notice = gr.Markdown(
                "⚠️ 目前檔案列表為空，請在「選擇要前處理／建圖的 PDF」選擇「+ 上傳 PDF...」匯入 PDF。"
            )
            document_table = gr.Dataframe(
                headers=DOCUMENT_COLUMNS,
                interactive=False,
                datatype=["str", "number", "number", "str", "str", "str", "number", "number", "str"],
                type="array",
                # 約可顯示五筆，其餘以捲軸檢視
                max_height=260,
                visible=False,
                label="Documents",
            )
            
            indexing_chat_model = gr.Dropdown(
                choices=chat_model_choices(),
                value=connections.get_chat_model,
                label="建圖模型",
                info="只套用於 GraphRAG 建圖；更換模型後按「建立 Graph」即可重新建圖。",
            )
            indexing_reasoning_effort = gr.Dropdown(
                choices=REASONING_EFFORT_CHOICES, value="low",
                label="建圖推理深度", visible=model_supports_reasoning(connections.get_chat_model()),
            )
            indexing_chat_model.change(
                lambda model: gr.update(visible=model_supports_reasoning(model)),
                inputs=indexing_chat_model, outputs=indexing_reasoning_effort,
            )
            target_documents = gr.Dropdown(
                label="選擇要前處理／建圖的 PDF",
                multiselect=True,
                info=(
                    "預設選取尚未前處理或尚未建圖的 PDF。**「開始前處理」**只處理所選 PDF（未選則全部），其他 PDF 保留原結果；"
                    "**「建立 Graph」**會先前處理所選但尚未前處理的 PDF，再以所有已前處理的 PDF 重建整個專案圖譜。"
                    "選「**✓ 全選所有 PDF**」一次選取全部；選「**+ 上傳 PDF...」**可匯入新的 PDF。"
                ),
            )
            with gr.Group(visible=False) as upload_pdf_group:
                with gr.Accordion("上傳 PDF", open=True, elem_classes=["static-section", "bold-title"]):
                    with gr.Group():
                        uploaded_files = gr.File(
                            file_count="multiple",
                            file_types=[".pdf"],
                            type="filepath",
                            label="匯入 PDF",
                            height=120,
                        )
                        with gr.Row(elem_classes=["button-row", "flush-row"]):
                            upload_button = gr.Button("上傳", variant="primary", elem_classes="rounded-button")
                            cancel_upload_button = gr.Button("取消", elem_classes="rounded-button")
            # 建圖完成後逐頁檢查只供對照（唯讀）；按「重新前處理」才恢復前處理與修改功能
            review_locked = gr.State(False)
            reprocess_requested = gr.State(False)
            with gr.Row():
                reprocess_button = gr.Button("重新前處理", variant="primary", visible=False)
                preprocess_button = gr.Button("開始前處理", variant="primary")
                preprocess_stop_button = gr.Button(JOB_BUTTON_LABELS["preprocess"][1], variant="stop", visible=False)
                index_button = gr.Button("建立 Graph", variant="primary")
                index_stop_button = gr.Button(JOB_BUTTON_LABELS["index"][1], variant="stop", visible=False)
                document_refresh_button = gr.Button("重新整理")
                remove_pdf_button = gr.Button("刪除所選 PDF", variant="stop")
            # 由刪除按鈕的確認對話框寫入，不顯示於畫面
            remove_pdf_confirmation = gr.Checkbox(visible=False)
            
            with gr.Accordion(
                "前處理設定與逐頁檢查（所選 PDF）", open=True, visible=False, elem_classes="bold-title"
            ) as processing_options_section:
                with gr.Row():
                    vision_model = gr.Dropdown(
                        choices=vision_model_choices(),
                        value=default_vision_model(),
                        label="Vision 模型",
                        info="以 Vision 模型轉寫頁面影像：表格轉 Markdown、圖片與圖解改寫成文字描述。",
                    )
                    vision_reasoning_effort = gr.Dropdown(
                        choices=VISION_REASONING_EFFORT_CHOICES, value="low", label="推理深度",
                        visible=True,
                        info="僅支援推理深度的模型可設定；預設 low。",
                    )
                    vision_scope = gr.Dropdown(
                        choices=VISION_SCOPE_CHOICES,
                        value=DEFAULT_VISION_SCOPE,
                        label="Vision 解析範圍",
                        info="沒有文字層的頁面（例如掃描頁）一律送 Vision。",
                    )
                    vision_model.change(
                        lambda model: gr.update(visible=model_supports_reasoning(model)),
                        inputs=vision_model, outputs=vision_reasoning_effort,
                    )
                with gr.Accordion("重跑指定頁面（匯入頁碼清單）", open=False) as page_list_section:
                    gr.Markdown(
                        "只重跑清單內的頁面，清單外的內容不變。使用上方的 Vision 模型；每完成一小批就存檔，"
                        "停止後再按一次會從未完成的頁面繼續，失敗的頁面保留原文字。"
                    )
                    with gr.Row():
                        page_list_file = gr.File(
                            file_count="single", file_types=[".json"], type="filepath", label="頁碼清單（JSON）", height=120,
                        )
                        with gr.Column():
                            page_list_selection = gr.Textbox(
                                label="只執行部分頁面（留空＝整份清單）", placeholder="WW 27, 29; ST 12",
                            )
                            page_list_redo = gr.Checkbox(label="已完成的頁面也重跑", value=False)
                    with gr.Row():
                        page_list_button = gr.Button(JOB_BUTTON_LABELS["vision_pages"][0], variant="primary")
                        page_list_stop_button = gr.Button(
                            JOB_BUTTON_LABELS["vision_pages"][1], variant="stop", visible=False,
                        )
                    page_list_progress = gr.HTML(elem_classes="collapse-when-empty")
                    page_list_status = gr.Markdown(elem_classes="collapse-when-empty")
                review_filter = gr.Dropdown(REVIEW_FILTERS, value="全部", label="篩選頁面", scale=0)
                processing_options_table = gr.Dataframe(
                    headers=PROCESSING_COLUMNS,
                    interactive=True,
                    datatype=["str", *["number"] * (len(PROCESSING_COLUMNS) - 1)],
                    type="array",
                    static_columns=[0, 1],
                    label=(
                        "點選列即在下方逐頁檢查該 PDF；頁面索引從 0 開始，結束頁包含在範圍內；"
                        "左右忽略比例可去除頁緣的章節索引籤；設定在執行前處理後才會儲存"
                    ),
                )
                
                with gr.Row(equal_height=True):
                    batch_margin_inputs = [
                        # Textbox, not Number: Gradio's front end turns an empty Number into 0,
                        # so a blank field could not mean "keep this column".
                        gr.Textbox(label=f"批次{label}", placeholder="留空＝不變", min_width=120)
                        for label in PROCESSING_COLUMNS[2:2 + len(PROCESSING_MARGIN_OPTIONS)]
                    ]
                batch_margin_button = gr.Button("套用到表中所有 PDF")
                # The PDF under review: the row last clicked in the options table (first row by default).
                review_document = gr.State(None)
                # 前處理進度顯示在逐頁檢查的位置；前處理期間逐頁檢查隱藏
                preprocess_progress = gr.HTML(elem_classes="collapse-when-empty")
                # The whole page review fits one screen: image and editor take the height left over.
                with gr.Column(elem_id="review-screen") as review_screen:
                    with gr.Group():
                        gr.Markdown(
                        "### 逐頁檢查\n點選上表的列切換 PDF；左側原頁的紅色區域為忽略範圍，右側為送去建圖的文字"
                        )
                        review_info = gr.Markdown(elem_classes="collapse-when-empty")
                
                    with gr.Row(equal_height=True, elem_id="review-pane"):
                        review_image = gr.Image(type="pil", label="PDF 原頁", interactive=False, elem_id="review-image")
                    
                        with gr.Group(elem_classes="review-editor"):
                            review_text = gr.Textbox(
                                label="解析結果（可直接修改，此為送去建圖的文字）", lines=12, interactive=True,
                                elem_id="review-text",
                            )
                            # No minimum: Gradio's front end sends an empty Number as 0, which a minimum of 1 rejects
                            # before any handler runs. The handlers check the page against the PDF's pages.
                            review_page = gr.Number(label="頁碼（從 1 起算，按 Enter 跳頁）", precision=0)
                    with gr.Row():
                        review_previous = gr.Button("◀ 上一頁")
                        review_vision_button = gr.Button("重跑 Vision（本頁）")
                        review_retry_vision_button = gr.Button(JOB_BUTTON_LABELS["vision_retry"][0])
                        review_retry_vision_stop_button = gr.Button(
                            JOB_BUTTON_LABELS["vision_retry"][1], variant="stop", visible=False,
                        )
                        review_text_layer_button = gr.Button("改用文字層")
                        review_revert_button = gr.Button("還原為解析結果")
                        review_save_next_button = gr.Button("儲存並前往下一頁 ▶", variant="primary")
                    review_status = gr.Markdown(elem_classes="collapse-when-empty")

            with gr.Group():
                document_result = gr.Markdown(elem_classes="collapse-when-empty")
                document_progress = gr.HTML(elem_classes="collapse-when-empty")
                # 只在建圖期間顯示；成功或停止後收起，失敗時保留以便查看錯誤
                indexing_log = gr.Textbox(
                    label="建圖日誌",
                    lines=12,
                    interactive=False,
                    autoscroll=True,
                    elem_id="indexing-log",
                    visible=False,
                )

            

        with gr.Tab("2 問答測試", interactive=False) as query_tab:
            with gr.Row(equal_height=True):
                with gr.Column():
                    question = gr.Textbox(label="問題", lines=5)
                    query_chat_model = gr.Dropdown(
                        choices=chat_model_choices(),
                        value=connections.get_chat_model(),
                        label="本次回答模型",
                    )
                    query_reasoning_effort = gr.Dropdown(
                        choices=REASONING_EFFORT_CHOICES, value=DEFAULT_REASONING_EFFORT,
                        label="推理深度", visible=model_supports_reasoning(connections.get_chat_model()),
                        info="僅支援推理深度的模型可設定。",
                    )
                    query_method = gr.Dropdown(
                        choices=QUERY_METHOD_CHOICES,
                        value="auto",
                        label="查詢方法",
                        info="自動：由模型依問題選擇單一 GraphRAG 方法。Agentic Search（實驗）可依證據缺口補搜一次，成本與效果仍在評估。",
                    )
                    query_response_type = gr.Dropdown(
                        choices=list(EXPERIMENT_RESPONSE_TYPE_OPTIONS),
                        value=DEFAULT_EXPERIMENT_RESPONSE_TYPE,
                        label="回答格式",
                    )
                    query_chat_model.input(
                        update_query_method_compatibility,
                        inputs=[query_chat_model, query_method],
                        outputs=[query_chat_model, query_method],
                    )
                    query_chat_model.change(
                        lambda model: gr.update(visible=model_supports_reasoning(model)),
                        inputs=query_chat_model, outputs=query_reasoning_effort,
                    )
                    query_method.input(
                        update_query_method_compatibility,
                        inputs=[query_chat_model, query_method],
                        outputs=[query_chat_model, query_method],
                    )
                    query_bypass_cache = gr.Checkbox(label="略過快取重新生成", value=False)
                    with gr.Row():
                        ask_button = gr.Button("送出問題", variant="primary")
                        clear_question_button = gr.Button("清除")
                with gr.Column():
                    query_answer = gr.Textbox(
                        label="系統回答（可編輯）",
                        lines=10,
                        interactive=True,
                        elem_id="query-answer",
                    )
                    query_summary = gr.Markdown(label="查詢資訊", elem_id="query-summary", elem_classes=["collapse-when-empty"])

            with gr.Accordion("評分本次回答", open=False):
                query_reference_answer = gr.Textbox(
                    label="正確答案", lines=4,
                    placeholder="輸入此題的正確答案，評測模型會依 0–5 級標準比對上方「系統回答」",
                )
                query_answer_sources = gr.Textbox(
                    label="答案來源（選填）",
                    placeholder="文件名稱: 頁碼, 頁碼；多份文件以「；」分隔。填寫後會比對回答引用的來源頁（容許 ±1 頁）並計算來源分數",
                )
                query_judge_model = gr.Dropdown(
                    choices=judge_model_choices(), value=autoqa_judge_model_state()[0], label="評測模型",
                    multiselect=True, max_choices=MAX_JUDGE_MODELS, info=judge_panel_info,
                )
                with gr.Row():
                    query_judge_effort = gr.Dropdown(
                        choices=REASONING_EFFORT_CHOICES, value=DEFAULT_REASONING_EFFORT,
                        label="推理深度", visible=judge_supports_reasoning(autoqa_judge_model_state()[0]),
                        info="僅套用到支援推理深度的評審",
                    )
                    query_evaluation_mode = gr.Dropdown(
                        choices=[("嚴格評分", "strict"), ("寬鬆評分（答案完整包含即正確）", "lenient")],
                        value="strict", label="評分方式",
                        info="寬鬆模式涵蓋正解核心資訊即可，不因答案較詳細而扣錯。",
                    )
                query_judge_model.change(
                    lambda model: gr.update(visible=judge_supports_reasoning(model)),
                    inputs=query_judge_model, outputs=query_judge_effort,
                )
                query_grade_button = gr.Button("評分", variant="primary")
                query_grade_result = gr.Markdown(elem_classes=["collapse-when-empty"])

            with gr.Group(visible=False) as query_evidence_group:
                gr.Markdown("### Evidence 詳情")
                query_evidence_state = gr.State([])
                query_evidence_table = gr.Dataframe(
                    headers=EVIDENCE_COLUMNS,
                    interactive=False,
                    datatype=["str", "str", "str"],
                    max_height=EVIDENCE_TABLE_MAX_HEIGHT,
                    label="檢索到的手冊段落",
                )
                gr.Markdown("點選表格中的段落即可查看全文與原文頁面；標「（引用段落）」的是回答直接引用的段落，其餘為檢索到、供模型參考的資料。")
                query_evidence_selector = gr.State(None)  # 目前選取的 Evidence ID，由點選表格的列設定
                # 證據全文與原文 PDF 頁面左右並排，與前台相同（evidence_pages.py）
                with gr.Row(equal_height=True, elem_classes="evidence-pane"):
                    query_evidence_detail = gr.Markdown(
                        container=True, elem_id="admin-evidence-text", elem_classes="evidence-text",
                    )
                    with gr.Column():
                        query_evidence_page = gr.Image(
                            label="原文 PDF 頁面", type="pil", interactive=False, elem_classes="evidence-page",
                        )
                        with gr.Row(elem_classes=["button-row", "evidence-pager"]):
                            query_evidence_page_prev = gr.Button("◀ 上一頁", visible=False, elem_classes="rounded-button")
                            query_evidence_page_indicator = gr.Markdown(elem_classes="evidence-page-indicator")
                            query_evidence_page_next = gr.Button("下一頁 ▶", visible=False, elem_classes="rounded-button")
                        query_evidence_page_index = gr.State(0)
                query_graph_state = gr.State(None)
                with gr.Column(visible=False) as query_graph_section:
                    gr.Markdown("### 知識圖譜脈絡（實體、關係、社群報告）")
                    query_graph_html = gr.HTML()
                # [停用] 原始 GraphRAG Query Context 已停用（只顯示區塊名稱與筆數，資訊已由知識圖譜脈絡與 Evidence 取代）；恢復時取消註解並補回各回傳值中的 {}
                # query_context = gr.JSON(label="原始 GraphRAG Query Context")

            with gr.Accordion("歷史紀錄", open=False):
                query_history_ids = gr.State([])
                with gr.Row():
                    gr.Markdown(f"最近 {QUERY_HISTORY_LIMIT} 筆手動問答，點選一列可載回問題與回答")
                    query_history_refresh = gr.Button("重新整理", size="sm", scale=0)
                    query_history_clear = gr.Button("清除歷史紀錄", size="sm", scale=0, variant="stop")
                # A js-only event cannot write a gr.State (server-side), so the confirm() result rides a hidden Checkbox.
                query_history_clear_confirmation = gr.Checkbox(visible=False)
                query_history_table = gr.Dataframe(
                    headers=["時間", "問題", "方法", "狀態", "耗時（秒）"],
                    datatype=["str", "str", "str", "str", "number"],
                    column_widths=["18%", "52%", "14%", "8%", "8%"],
                    interactive=False,
                    wrap=True,
                )

        with gr.Tab("3 自動問答測試", interactive=False) as autoqa_tab:
            gr.Markdown(
                "**流程：** ① 匯入或生成題目 → ② 檢索並生成回答 → ③ 評測回答。"
                "回答會先保存但不顯示，評測完成後才顯示回答與判斷；系統會跨 PDF 去重。"
            )
            autoqa_question_set_state = gr.State("")

            with gr.Accordion("① 題目集", open=True, elem_classes=["static-section", "bold-title"]):
                with gr.Row(equal_height=True):
                    autoqa_question_set_selector = gr.Dropdown(
                        label="題目集",
                        info="選取已儲存的題目集（含「4 檢索實驗」匯入的）載入題目與已儲存的回答、評測；"
                        f"選「{AUTOQA_IMPORT_LABEL}」或「{AUTOQA_GENERATE_LABEL}」新增題目集",
                        choices=[],
                        interactive=True,
                        scale=5,
                    )
                    autoqa_delete_question_set_button = gr.Button(
                        "刪除此題目集", variant="stop", scale=1, min_width=140, visible=False,
                    )
                autoqa_delete_question_set_confirmation = gr.Checkbox(visible=False)
                with gr.Column(visible=False) as autoqa_import_section:
                    with gr.Row(equal_height=True, elem_classes=["file-action-row"]):
                        with gr.Group(elem_classes=["file-action-group"]):
                            autoqa_import_file = gr.File(
                                label="匯入題目集（JSON 或 CSV）",
                                file_types=[".json", ".csv"],
                                type="filepath",
                                height=70,
                                elem_classes=["no-dashed-file"],
                            )
                            autoqa_import_button = gr.Button("匯入題目集")

                with gr.Column(visible=False) as autoqa_generate_section:
                    with gr.Row(equal_height=True):
                        autoqa_questions_per_pdf = gr.Number(label="每份 PDF 題數", value=10, minimum=1, maximum=30, precision=0)
                        autoqa_generation_model = gr.Dropdown(
                            choices=chat_model_choices(), value=connections.get_chat_model(), label="生題模型"
                        )
                        autoqa_generation_effort = gr.Dropdown(
                            choices=REASONING_EFFORT_CHOICES, value=DEFAULT_REASONING_EFFORT,
                            label="推理深度", visible=model_supports_reasoning(connections.get_chat_model()),
                        )
                        with gr.Group():
                            autoqa_parallel_generation = gr.Checkbox(label="允許平行生題（不同 PDF 或不同策略）", value=True)
                            autoqa_by_strategy = gr.Checkbox(label="依四種檢索策略出題（關閉時每份只出單頁 Basic 題）", value=True)
                    # 配比只在「依四種檢索策略出題」打勾時顯示
                    with gr.Row(equal_height=True, visible=True) as autoqa_strategy_mix_row:
                        autoqa_basic_share = gr.Number(label="Basic 配比（%）", value=DEFAULT_STRATEGY_MIX["basic"], minimum=0, maximum=100)
                        autoqa_local_share = gr.Number(label="Local 配比（%）", value=DEFAULT_STRATEGY_MIX["local"], minimum=0, maximum=100)
                        autoqa_drift_share = gr.Number(label="DRIFT 配比（%）", value=DEFAULT_STRATEGY_MIX["drift"], minimum=0, maximum=100)
                        autoqa_global_share = gr.Number(label="Global 配比（%）", value=DEFAULT_STRATEGY_MIX["global"], minimum=0, maximum=100)
                    autoqa_by_strategy.change(
                        lambda enabled: gr.update(visible=bool(enabled)),
                        inputs=autoqa_by_strategy,
                        outputs=autoqa_strategy_mix_row,
                    )
                    autoqa_generation_model.change(
                        lambda model: gr.update(visible=model_supports_reasoning(model)),
                        inputs=autoqa_generation_model, outputs=autoqa_generation_effort,
                    )
                    autoqa_generate_button = gr.Button("生成題目", variant="primary")
                    autoqa_generate_stop_button = gr.Button(JOB_BUTTON_LABELS["qa_generate"][1], variant="stop", visible=False)
                    autoqa_generate_progress = gr.HTML(label="題目生成進度", visible=False)

                with gr.Column(visible=False) as autoqa_export_section:
                    with gr.Row(equal_height=True, elem_classes=["file-action-row"]):
                        with gr.Group(elem_classes=["file-action-group"]):
                            autoqa_json_export = gr.File(
                                label="題目集 JSON（按匯出後顯示）",
                                height=70,
                                elem_classes=["no-dashed-file"],
                            )
                            autoqa_csv_export = gr.File(
                                label="題目集 CSV（按匯出後顯示）",
                                height=70,
                                elem_classes=["no-dashed-file"],
                            )
                            autoqa_export_button = gr.Button("匯出目前題目集（JSON／CSV）")
                autoqa_result = gr.Markdown()
                autoqa_questions_table = gr.Dataframe(
                    headers=["題號", "題目", "正確答案", "題目來源（文件: 頁碼, 頁碼）", "答案來源（文件: 頁碼, 頁碼）"],
                    interactive=True,
                    datatype=["str", "str", "str", "str", "str"],
                    column_widths=["8%", "22%", "18%", "26%", "26%"],
                    label="生成題目與來源（可直接編輯）",
                    wrap=True,
                    visible=False,
                )

            with gr.Accordion("② 檢索並生成回答", open=True, elem_classes=["static-section", "bold-title"]):
                autoqa_current_question_set = gr.Markdown(current_question_set_markup(None, ""))
                with gr.Row():
                    autoqa_answer_model = gr.Dropdown(
                        choices=chat_model_choices(), value=connections.get_chat_model(), label="回答模型"
                    )
                    autoqa_answer_effort = gr.Dropdown(
                        choices=REASONING_EFFORT_CHOICES, value=DEFAULT_REASONING_EFFORT,
                        label="推理深度", visible=model_supports_reasoning(connections.get_chat_model()),
                    )
                    autoqa_method = gr.Dropdown(
                        choices=AUTOQA_QUERY_METHOD_CHOICES,
                        value="auto", label="檢索模式",
                    )
                    autoqa_answer_concurrency = gr.Number(label="回答請求並行數", value=3, minimum=1, maximum=32, precision=0)
                    autoqa_response_type = gr.Dropdown(
                        choices=list(EXPERIMENT_RESPONSE_TYPE_OPTIONS),
                        value=DEFAULT_EXPERIMENT_RESPONSE_TYPE,
                        label="回答格式",
                    )
                autoqa_bypass_cache = gr.Checkbox(label="略過查詢快取（強制重跑）", value=False)
                autoqa_answer_button = gr.Button("檢索並生成回答", variant="primary")
                autoqa_answer_stop_button = gr.Button(JOB_BUTTON_LABELS["qa_answer"][1], variant="stop", visible=False)
                autoqa_answer_progress = gr.HTML(label="檢索與回答進度", visible=False)
                autoqa_answer_model.input(
                    update_autoqa_model_method_compatibility,
                    inputs=[autoqa_answer_model, autoqa_method],
                    outputs=[autoqa_answer_model, autoqa_method],
                )
                autoqa_answer_model.change(
                    lambda model: gr.update(visible=model_supports_reasoning(model)),
                    inputs=autoqa_answer_model, outputs=autoqa_answer_effort,
                )
                autoqa_method.input(
                    update_autoqa_model_method_compatibility,
                    inputs=[autoqa_answer_model, autoqa_method],
                    outputs=[autoqa_answer_model, autoqa_method],
                )
                autoqa_generation_status = gr.Markdown("尚未生成回答。完成前不能評測。")

            with gr.Accordion("③ 評測回答", open=True, elem_classes=["static-section", "bold-title"]):
                with gr.Row():
                    autoqa_enable_llm_judge = gr.Checkbox(label="啟用 LLM Judge", value=True)
                    autoqa_enable_classic_metrics = gr.Checkbox(label="啟用 EM／F1 傳統指標", value=False)
                
                autoqa_judge_initial_value, autoqa_judge_initial_status = autoqa_judge_model_state()
                autoqa_judge_model = gr.Dropdown(
                    choices=judge_model_choices(), value=autoqa_judge_initial_value, label="評測模型（評審）",
                    multiselect=True, max_choices=MAX_JUDGE_MODELS, info=judge_panel_info,
                )
                autoqa_judge_selection_status = gr.Markdown(
                    autoqa_judge_initial_status
                )
                
                with gr.Row():
                    autoqa_judge_effort = gr.Dropdown(
                        choices=REASONING_EFFORT_CHOICES, value=DEFAULT_REASONING_EFFORT,
                        label="推理深度", visible=judge_supports_reasoning(connections.get_chat_model()),
                        info="僅套用到所有支援推理深度的評審，不支援的照常評分、不受影響"
                    )
                    autoqa_judge_concurrency = gr.Number(
                        label="每個評審的並行請求數", value=3, minimum=1, maximum=32, precision=0,
                        info="每個評審模型各自同時送出的請求上限，不同模型分開計算（總並行數 = 此值 × 評審數）；調高較快，但容易碰到供應商速率限制（HTTP 429）",
                    )
                autoqa_judge_button = gr.Button("評測回答", variant="primary", interactive=False)
                autoqa_judge_stop_button = gr.Button(JOB_BUTTON_LABELS["qa_evaluate"][1], variant="stop", visible=False)
                autoqa_judge_model.change(
                    lambda models: gr.update(visible=judge_supports_reasoning(models)),
                    inputs=autoqa_judge_model, outputs=autoqa_judge_effort,
                )
                autoqa_judge_model.input(
                    save_autoqa_judge_model_selection,
                    inputs=autoqa_judge_model,
                    outputs=autoqa_judge_selection_status,
                )
                autoqa_enable_llm_judge.change(
                    lambda enabled: (
                        gr.update(interactive=enabled),
                        gr.update(interactive=enabled),
                        gr.update(interactive=enabled),
                    ),
                    inputs=autoqa_enable_llm_judge,
                    outputs=[autoqa_judge_model, autoqa_judge_effort, autoqa_judge_concurrency],
                )
                autoqa_judge_progress = gr.HTML(label="回答評測進度", visible=False)
                autoqa_summary = gr.Markdown()
                autoqa_table = gr.Dataframe(
                    headers=["題號", "來源", "題目", "系統回答", "正確答案", "LLM 分數", "來源分數", "綜合分數", "各評審分數", "實際檢索策略"],
                    interactive=False,
                    datatype=["str", "markdown", "str", "str", "str", "str", "str", "str", "markdown", "str"],
                    column_widths=["5%", "10%", "12%", "16%", "12%", "6%", "6%", "6%", "17%", "10%"],
                    label="模型評測結果概覽",
                    wrap=True,
                    visible=False,
                )
                autoqa_judge_detail_divider = gr.Markdown("---", visible=False)
                autoqa_judge_detail_model = gr.Dropdown(
                    choices=[], value=None, label="查看評審", visible=False, interactive=True,
                )
                autoqa_judge_detail_table = gr.Dataframe(
                    headers=["題號", "來源", "題目", "系統回答", "正確答案", "評審分數", "評分原因", "實際檢索策略"],
                    interactive=False,
                    datatype=["str", "markdown", *["str"] * 6],
                    column_widths=["5%", "10%", "13%", "17%", "13%", "6%", "21%", "15%"],
                    label="各評審評分細節",
                    wrap=True,
                    visible=False,
                )
                autoqa_metrics_divider = gr.Markdown("---", visible=False)
                autoqa_metrics_table = gr.Dataframe(
                    headers=["題號", "來源", "題目", "系統回答", "正確答案", "EM", "F1", "Term Hit", "Term Coverage"],
                    interactive=False,
                    datatype=["str", "markdown", *["str"] * 7],
                    column_widths=["5%", "10%", "17%", "24%", "17%", "5%", "5%", "7%", "10%"],
                    label="傳統指標結果",
                    wrap=True,
                    visible=False,
                )
                with gr.Row(equal_height=True, elem_classes=["file-action-row"]):
                    autoqa_evaluation_export_button = gr.Button("匯出評測結果（JSON／CSV）")
                    autoqa_evaluation_json_export = gr.File(
                        label="評測結果 JSON（按匯出後顯示）",
                        height=70,
                        elem_classes=["no-dashed-file"],
                    )
                    autoqa_evaluation_csv_export = gr.File(
                        label="評測結果 CSV（按匯出後顯示）",
                        height=70,
                        elem_classes=["no-dashed-file"],
                    )
                autoqa_table_refresh = dict(
                    fn=autoqa_result_tables,
                    inputs=[active_project_id, autoqa_question_set_state, autoqa_table, autoqa_judge_detail_model,
                            autoqa_enable_llm_judge, autoqa_enable_classic_metrics],
                    outputs=[autoqa_table, autoqa_judge_detail_divider, autoqa_judge_detail_model, autoqa_judge_detail_table,
                             autoqa_metrics_divider, autoqa_metrics_table],
                    show_progress="hidden",
                )
                autoqa_enable_llm_judge.change(**autoqa_table_refresh)
                autoqa_enable_classic_metrics.change(**autoqa_table_refresh)
                autoqa_judge_detail_model.input(
                    autoqa_judge_detail_view,
                    inputs=[active_project_id, autoqa_question_set_state, autoqa_judge_detail_model],
                    outputs=autoqa_judge_detail_table,
                    show_progress="hidden",
                )

        with gr.Tab("4 檢索實驗", interactive=False) as experiment_tab:
            gr.Markdown(
                "**流程：** ① 匯入題目集 → ② 設定實驗組 → ③ 檢索並生成答案 → ④ 評測答案 → ⑤ 匯出結果。"
                "以同一組實驗設定比較 Microsoft GraphRAG Local、Global、DRIFT、Basic、Agentic Search 與自動策略；"
                "執行與評測會涵蓋所有已匯入資料集，逐題結果會標示資料集。"
                "來源排名只有在 GraphRAG 明確提供可靠排序時才計算；目前 API context 不保證依檢索相關度排序，因此會如實標示不可計算。"
            )
            experiment_question_set_state = gr.State([])

            with gr.Accordion("① 題目集", open=True, elem_classes=["static-section", "bold-title"]):
                experiment_question_set_selector = gr.Dropdown(
                    label="題目集（可多選）",
                    info="從此專案已儲存的題目集（與「3 自動問答測試」共用）選擇要實驗的資料集，再按「使用所選題目集」；"
                    f"選「{AUTOQA_IMPORT_LABEL}」上傳新的 JSON 或 CSV。取消選取只從實驗移除，不會刪除題目集",
                    choices=[],
                    multiselect=True,
                    interactive=True,
                    scale=5,
                )
                experiment_apply_question_sets_button = gr.Button("使用所選題目集", scale=1)
                experiment_has_results_flag = gr.Checkbox(visible=False)
                experiment_question_sets_confirmation = gr.Checkbox(visible=False)
                with gr.Column(visible=False) as experiment_import_section:
                    gr.Markdown(
                        "可一次選多份 JSON 或 CSV，匯入後加入實驗目前的題目集；若任一檔案格式錯誤，整批都不加入。"
                        "題目欄位為 `number`、`question`、`expected_answer`，以及分開記錄的 `question_sources` / `answer_sources`，支援跨頁與跨文件。"
                        "CSV 每列一題，來源寫成 `檔名:頁碼; 檔名:頁碼`（頁碼可寫 `12,13` 或 `12-14`），存檔請選「CSV UTF-8」。"
                        "格式說明見 `docs/05_題目集格式與出題指引.md`，CSV 範本見 `docs/05_題目集範本.csv`。"
                    )
                    with gr.Row(equal_height=True, elem_classes=["file-action-row"]):
                        with gr.Group(elem_classes=["file-action-group"]):
                            experiment_question_file = gr.File(
                                label="選擇要加入實驗的題目集（JSON 或 CSV）",
                                file_types=[".json", ".csv"],
                                type="filepath",
                                file_count="multiple",
                                height=50,
                                elem_classes=["no-dashed-file"],
                            )
                            experiment_import_button = gr.Button("匯入並加入實驗")
                experiment_question_preview = gr.Dataframe(
                    headers=["資料集", "題號", "題目", "正確答案", "題目來源", "答案來源"],
                    interactive=False,
                    datatype=["str", "str", "str", "str", "str", "str"],
                    column_widths=["14%", "7%", "20%", "17%", "21%", "21%"],
                    label="目前匯入資料集與題目",
                    wrap=True,
                    visible=False,
                )

            experiment_group_revision = gr.State(0)
            with gr.Accordion("② 實驗組", open=True, elem_classes=["static-section", "bold-title"]):
                experiment_group_save_status = gr.Markdown(elem_classes="collapse-when-empty")
                @gr.render(inputs=[active_project_id, experiment_group_revision])
                def render_experiment_group_cards(project_id: str | None, revision: int):
                    if not project_id:
                        gr.Markdown("請先開啟專案")
                        return
                    try:
                        groups = retrieval_experiments.load(project_id).get("groups", [])
                    except ProjectError as exc:
                        gr.Markdown(f"❌ {exc}")
                        return
                    if not groups:
                        gr.Markdown("尚未新增實驗組。")
                        return
                    strategy_choices = [
                        ("自動", EXPERIMENT_AUTO_METHOD),
                        ("Agentic Search（實驗）", EXPERIMENT_AGENTIC_METHOD),
                        ("Local", "local"), ("Global", "global"), ("DRIFT", "drift"), ("Basic", "basic"),
                    ]
                    for group in groups:
                        answer_model_value = group.get("answer_model", connections.get_chat_model())
                        method_value = group.get("method", "local")
                        response_type_value = group.get("response_type", DEFAULT_EXPERIMENT_RESPONSE_TYPE)
                        reasoning_effort_value = group.get(
                            "answer_reasoning_effort", DEFAULT_REASONING_EFFORT
                        )
                        strategy_parameter_values = group.get("strategy_parameters", {}).get(
                            method_value, {}
                        )
                        model_choices = list(dict.fromkeys([*chat_model_choices(), answer_model_value]))
                        group_strategy_choices = strategy_choices
                        group_id = group["group_id"]
                        with gr.Group(key=f"experiment-group-{group_id}"):
                            with gr.Row(key=f"experiment-group-title-{group_id}"):
                                gr.Markdown(f"### {group['name']}", key=f"experiment-group-name-{group_id}")
                                remove_button = gr.Button(
                                    "移除此組",
                                    variant="stop",
                                    size="sm",
                                    key=f"experiment-group-remove-{group_id}",
                                )
                            with gr.Row(key=f"experiment-group-settings-{group_id}"):
                                answer_model = gr.Dropdown(
                                    choices=model_choices, value=answer_model_value,
                                    label="回答模型",
                                    interactive=True,
                                    key=f"experiment-answer-model-{group['group_id']}",
                                )
                                strategy = gr.Dropdown(
                                    choices=group_strategy_choices, value=method_value,
                                    label="GraphRAG 檢索策略",
                                    interactive=True,
                                    key=f"experiment-strategy-{group['group_id']}",
                                )
                                response_type = gr.Dropdown(
                                    choices=list(EXPERIMENT_RESPONSE_TYPE_OPTIONS),
                                    value=response_type_value,
                                    label="回答格式",
                                    interactive=True,
                                    key=f"experiment-response-type-{group_id}",
                                )
                                if model_supports_reasoning(answer_model_value):
                                    reasoning_effort = gr.Dropdown(
                                        choices=list(EXPERIMENT_REASONING_EFFORT_OPTIONS),
                                        value=reasoning_effort_value,
                                        label="推理深度",
                                        interactive=True,
                                        key=f"experiment-reasoning-effort-{group_id}",
                                    )
                                else:
                                    reasoning_effort = None
                            if method_value == EXPERIMENT_AUTO_METHOD:
                                gr.Markdown(
                                    "自動：每題先由回答模型選擇 Local／Global／DRIFT／Basic（多一次 LLM 呼叫，"
                                    "判斷失敗時改用 Local），再沿用本組該策略的參數。"
                                    "要調整參數，請暫時切換到該策略修改後再切回「自動」。",
                                    key=f"experiment-auto-note-{group_id}",
                                )
                            elif method_value == EXPERIMENT_AGENTIC_METHOD:
                                gr.Markdown(
                                    "Agentic Search 會依證據缺口選擇 GraphRAG 方法，最多執行 2 次搜尋；"
                                    "摘要將列出搜尋步驟、模型協調呼叫數與延遲。可切換至 Local／Global／DRIFT／Basic 調整各方法參數，再切回 Agentic。"
                                    "Token 用量未由 adapter 回傳，因此成本標示未知。",
                                    key=f"experiment-agentic-note-{group_id}",
                                )
                            else:
                                gr.Markdown("#### 此策略可調參數", key=f"experiment-params-title-{group_id}")
                            visible_specs = [
                                item for item in EXPERIMENT_STRATEGY_PARAMETER_SPECS.get(method_value, ())
                                if not (
                                    method_value == "global"
                                    and item[0].startswith("dynamic_search_")
                                    and not strategy_parameter_values.get("dynamic_community_selection", False)
                                )
                            ]
                            parameter_controls = []
                            for row_index in range(0, len(visible_specs), 3):
                                with gr.Row(key=f"experiment-params-{group_id}-{method_value}-{row_index}"):
                                    for param_name, label, kind, default, minimum, maximum in visible_specs[row_index:row_index + 3]:
                                        value = strategy_parameter_values.get(param_name, default)
                                        key = f"experiment-param-{group_id}-{method_value}-{param_name}"
                                        if kind == "bool":
                                            control = gr.Checkbox(value=bool(value), label=label, interactive=True, key=key)
                                        elif kind == "float":
                                            control = gr.Slider(minimum=minimum, maximum=maximum, value=float(value), step=0.05, label=label, interactive=True, key=key)
                                        else:
                                            control = gr.Number(value=value, precision=0, minimum=minimum, maximum=maximum, label=label, interactive=True, key=key)
                                        parameter_controls.append((control, param_name))
                        answer_model.input(
                            make_save_experiment_answer_model_handler(group_id),
                            inputs=[active_project_id, answer_model, experiment_group_revision],
                            outputs=[experiment_group_save_status, experiment_group_revision],
                            key=f"experiment-answer-model-save-{group_id}",
                        )
                        strategy.input(
                            make_save_experiment_method_handler(group_id),
                            inputs=[active_project_id, strategy, experiment_group_revision],
                            outputs=[experiment_group_save_status, experiment_group_revision],
                            key=f"experiment-strategy-save-{group_id}",
                        )
                        for control, param_name in parameter_controls:
                            control.input(
                                make_save_experiment_strategy_parameter_handler(group_id, method_value, param_name),
                                inputs=[active_project_id, control, experiment_group_revision],
                                outputs=[experiment_group_save_status, experiment_group_revision],
                                key=f"experiment-param-save-{group_id}-{method_value}-{param_name}",
                            )
                        response_type.input(
                            make_save_experiment_response_type_handler(group_id),
                            inputs=[active_project_id, response_type, experiment_group_revision],
                            outputs=[experiment_group_save_status, experiment_group_revision],
                            key=f"experiment-response-type-save-{group_id}",
                        )
                        if reasoning_effort is not None:
                            reasoning_effort.input(
                                make_save_experiment_reasoning_effort_handler(group_id),
                                inputs=[active_project_id, reasoning_effort, experiment_group_revision],
                                outputs=[experiment_group_save_status, experiment_group_revision],
                                key=f"experiment-reasoning-effort-save-{group_id}",
                            )
                        remove_button.click(
                            make_remove_experiment_group_handler(group_id),
                            inputs=[active_project_id, experiment_group_revision],
                            outputs=[experiment_group_save_status, experiment_group_revision],
                            key=f"experiment-group-remove-action-{group_id}",
                        )
                experiment_add_group_button = gr.Button("新增實驗組")

            with gr.Accordion("③ 檢索並生成答案", open=True, elem_classes=["static-section", "bold-title"]):
                experiment_bypass_cache = gr.Checkbox(
                    label="略過查詢快取（強制重跑）", value=True,
                )
                with gr.Row():
                    experiment_max_concurrency = gr.Number(label="測試最大並行請求數", value=5, minimum=1, maximum=32, precision=0)
                with gr.Row():
                    experiment_run_button = gr.Button("檢索並生成答案", variant="primary")
                    experiment_run_stop_button = gr.Button(JOB_BUTTON_LABELS["retrieval_answer"][1], variant="stop", visible=False)
                experiment_generation_status = gr.Markdown("尚未生成答案。完成前不能評測。")
                experiment_progress_bar = gr.HTML(
                    value=experiment_progress_markup(0, 0, "尚未開始"),
                    label="回答生成進度",
                    visible=False,
                )

            with gr.Accordion("④ 評測答案", open=True, elem_classes=["static-section", "bold-title"]):
                with gr.Row():
                    experiment_enable_llm_judge = gr.Checkbox(
                        label="啟用 LLM Judge", value=True,
                    )
                    experiment_enable_classic_metrics = gr.Checkbox(
                        label="啟用 EM／F1 傳統指標", value=False,
                    )

                experiment_judge_model = gr.Dropdown(
                    choices=judge_model_choices(), value=[connections.get_chat_model()],
                    label="全域評測模型（評審，套用至所有實驗組）",
                    multiselect=True, max_choices=MAX_JUDGE_MODELS, info=judge_panel_info,
                )

                with gr.Row():
                    experiment_judge_effort = gr.Dropdown(
                        choices=REASONING_EFFORT_CHOICES, value=DEFAULT_REASONING_EFFORT,
                        label="推理深度", visible=judge_supports_reasoning(connections.get_chat_model()),
                        info="僅套用到所有支援推理深度的評審，不支援的照常評分、不受影響",
                    )
                    experiment_judge_model.change(
                        lambda models: gr.update(visible=judge_supports_reasoning(models)),
                        inputs=experiment_judge_model, outputs=experiment_judge_effort,
                    )
                    experiment_evaluation_mode = gr.Dropdown(
                        choices=[("嚴格評分（目前規則）", "strict"), ("寬鬆評分（答案完整包含即正確）", "lenient")],
                        value="strict",
                        label="答案評分方式",
                        info="寬鬆模式會使用評測模型做語意比對：涵蓋正解核心資訊即可；接受同義改寫與合理補充，不因答案較詳細而扣錯。",
                    )
                experiment_enable_llm_judge.change(
                    lambda enabled: (
                        gr.update(interactive=enabled),
                        gr.update(interactive=enabled),
                        gr.update(interactive=enabled),
                    ),
                    inputs=experiment_enable_llm_judge,
                    outputs=[experiment_judge_model, experiment_judge_effort, experiment_evaluation_mode],
                )
                experiment_evaluate_button = gr.Button("評測答案", variant="primary", interactive=False)
                experiment_evaluate_stop_button = gr.Button(JOB_BUTTON_LABELS["retrieval_evaluate"][1], variant="stop", visible=False)
                experiment_evaluate_progress = gr.HTML(label="答案評測進度", visible=False)
                experiment_status = gr.Markdown()
                gr.Markdown(
                    "人工欄位可留白表示未複核。答案要點覆蓋率以標準答案中的必要事實為分母，填 0–100；"
                    "無根據主張數只計回答中沒有來源支持的事實主張；拒答欄僅對預期無答案題填「正確」或「錯誤」，其餘填「不適用」。"
                )
                experiment_summary_table = gr.Dataframe(
                    headers=list(EXPERIMENT_SUMMARY_HEADERS),
                    interactive=False,
                    datatype=["str"] * len(EXPERIMENT_SUMMARY_HEADERS),
                    label="實驗組摘要",
                    wrap=True,
                    visible=False,
                )
                experiment_dataset_summary_table = gr.Dataframe(
                    headers=list(EXPERIMENT_DATASET_SUMMARY_HEADERS),
                    interactive=False,
                    datatype=["str"] * len(EXPERIMENT_DATASET_SUMMARY_HEADERS),
                    label="實驗組 × 題目集摘要",
                    wrap=True,
                    visible=False,
                )
                experiment_category_table = gr.Dataframe(
                    headers=list(EXPERIMENT_CATEGORY_HEADERS),
                    interactive=False,
                    datatype=["str"] * len(EXPERIMENT_CATEGORY_HEADERS),
                    label="依題型分組（題目集的設計策略與答案範圍）",
                    wrap=True,
                    visible=False,
                )
                experiment_result_table = gr.Dataframe(
                    headers=["實驗組名稱", "資料集", "題號", "來源文件［題型］", "題目", "系統回答", "正確答案", "得分（多評審為平均）", "各評審分數", "實際檢索策略", "Agentic 步驟與停止原因"],
                    interactive=True,
                    datatype=["str"] * 8 + ["markdown"] + ["str"] * 2,
                    column_widths=["6%", "8%", "4%", "8%", "11%", "18%", "13%", "6%", "11%", "8%", "7%"],
                    label="逐題實驗結果（不執行模型評測也可手動編輯得分；得分可填百分比或 0／1／2）",
                    wrap=True,
                    visible=False,
                )
                experiment_judge_detail_divider = gr.Markdown("---", visible=False)
                experiment_judge_detail_model = gr.Dropdown(
                    choices=[], value=None, label="查看評審", visible=False, interactive=True,
                )
                experiment_judge_detail_table = gr.Dataframe(
                    headers=["實驗組名稱", "資料集", "題號", "來源文件［題型］", "題目", "系統回答", "正確答案", "評審分數", "評分原因", "實際檢索策略"],
                    interactive=False,
                    datatype=["str"] * 10,
                    column_widths=["7%", "8%", "4%", "7%", "11%", "17%", "12%", "6%", "18%", "10%"],
                    label="各評審評分細節",
                    wrap=True,
                    visible=False,
                )
                experiment_metrics_divider = gr.Markdown("---", visible=False)
                experiment_metrics_table = gr.Dataframe(
                    headers=["實驗組名稱", "資料集", "題號", "來源文件［題型］", "題目", "系統回答", "正確答案", "EM", "F1", "Term Hit", "Term Coverage"],
                    interactive=False,
                    datatype=["str"] * 11,
                    column_widths=["7%", "8%", "4%", "7%", "13%", "21%", "14%", "5%", "5%", "7%", "9%"],
                    label="傳統指標結果",
                    wrap=True,
                    visible=False,
                )
                experiment_table_refresh = dict(
                    fn=experiment_result_tables,
                    inputs=[active_project_id, experiment_judge_detail_model,
                            experiment_enable_llm_judge, experiment_enable_classic_metrics],
                    outputs=[experiment_category_table, experiment_judge_detail_divider, experiment_judge_detail_model,
                             experiment_judge_detail_table, experiment_metrics_divider, experiment_metrics_table],
                    show_progress="hidden",
                )
                experiment_enable_llm_judge.change(**experiment_table_refresh)
                experiment_enable_classic_metrics.change(**experiment_table_refresh)
                experiment_judge_detail_model.input(
                    experiment_judge_detail_view,
                    inputs=[active_project_id, experiment_judge_detail_model],
                    outputs=experiment_judge_detail_table,
                    show_progress="hidden",
                )

            with gr.Accordion("⑤ 匯出實驗結果", open=True, elem_classes=["static-section", "bold-title"]):
                with gr.Row(equal_height=True):
                    experiment_summary_export_file = gr.File(label="精簡摘要 JSON")
                    experiment_details_export_file = gr.File(label="逐題結果 JSON")
                experiment_export_button = gr.Button("匯出兩種實驗結果 JSON")
                experiment_export_status = gr.Markdown()

        # [停用] 3D 儀表板已停用，相關程式碼保留為註解；要恢復時取消註解即可（dashboard3d.py 模組本身未變動）
        # with gr.Tab("5 3D 儀表板", interactive=False) as dashboard_tab:
        #     dashboard_view = gr.HTML(dashboard_iframe(None, None))
        #     dashboard_loaded_project = gr.State(None)
        #     dashboard_refresh_button = gr.Button("重新載入儀表板", elem_classes=["rounded-button"])
        #     gr.Markdown(
        #         "### 地圖說明\n"
        #         "**地圖上對應的元素**\n"
        #         "* **社群**：白色分區，左上角有標籤，點標籤就能選取。分區在畫面上太小時，標籤會自動隱藏，避免拉遠時疊在一起。\n"
        #         "* **實體**：分區地塊上的小建築。高度代表連結度、占地代表出現次數、顏色代表類型。\n"
        #         "* **未歸入社群的實體**：集中在「邊境」分區。\n"
        #         "* **關係**：屋頂之間的藍色弧線和流動的光點。選取實體時，相關弧線和鄰近地塊會亮起來，上方插一根藍色圖釘。\n"
        #         "* **最近問答**：沿著道路繞行的卡車，貨櫃色帶代表檢索方法。點卡車可以看那筆問答，例如它的耗時。\n"
        #         "  \n"
        #         "**畫面周圍的區塊**\n"
        #         "* **導覽列**：可搜尋實體和社群，按 `/` 可以直接聚焦搜尋框；旁邊顯示專案名稱和建圖耗時。\n"
        #         "* **KPI 卡**：實體、關係、社群、問答四張。\n"
        #         "* **地圖控制**：放大、縮小、左右旋轉 45°、回到全景。\n"
        #         "* **右側詳細卡**：沒選取時顯示總覽，選取後顯示該實體、社群或問答的細節。\n"
        #         "* **右下分頁**：社群清單、類型篩選、問答紀錄。\n"
        #         "* **左下「建圖流程」**：文件頁 → Chunk → 實體 → 關係 → 社群，各階段的數量，旁邊可以翻閱最近問答。\n"
        #     )
        with gr.Tab("自動評測（已整合）", visible=False):
            gr.Markdown(
                "## 答案正確性自動評測\n"
                "僅根據題目、正確答案和系統回答給分並說明理由，不使用 Evidence。"
            )
            with gr.Row():
                automatic_project_refresh = gr.Button("重新整理題目集")
                automatic_question_set = gr.Dropdown(label="題目集")
            with gr.Row():
                automatic_rerun_answers = gr.Checkbox(
                    label="先重新執行系統回答（增加 API 成本）",
                    value=False,
                )
                automatic_only_failures = gr.Checkbox(
                    label="只重跑前次答錯題目",
                    value=False,
                )
            with gr.Row():
                run_automatic_button = gr.Button("執行回答與評測", variant="primary")
                export_automatic_button = gr.Button("匯出評測報告")
            automatic_result = gr.Markdown()
            automatic_summary = gr.Markdown()
            automatic_table = gr.Dataframe(
                headers=AUTOMATIC_EVALUATION_COLUMNS,
                interactive=False,
                datatype=["str", "str", "str"],
                label="逐題自動評測結果",
            )
            automatic_items_state = gr.State([])
            automatic_item_selector = gr.Dropdown(label="查看逐題 Judge 詳情")
            automatic_item_json = gr.JSON(label="自動評測詳情")
            with gr.Row():
                automatic_json_export = gr.File(label="自動評測 JSON")
                automatic_csv_export = gr.File(label="自動評測 CSV")

        with gr.Tab("題目生成（已整合）", visible=False):
            gr.Markdown("## 原文取樣器")
            with gr.Row():
                sampling_project_refresh = gr.Button("重新整理章節")
                sampling_sections = gr.Dropdown(multiselect=True, label="章節（空白代表全部）")
            with gr.Row():
                sampling_page_from = gr.Number(label="起始頁碼", value=1, minimum=1, precision=0)
                sampling_page_to = gr.Number(label="結束頁碼", value=1, minimum=1, precision=0)
                sampling_content_type = gr.Dropdown(
                    choices=[
                        ("全部", "all"),
                        ("診斷", "diagnostic"),
                        ("程序", "procedure"),
                        ("規格", "specification"),
                        ("一般", "general"),
                    ],
                    value="all",
                    label="內容類型",
                )
                sampling_minimum_characters = gr.Number(
                    label="最小字數",
                    value=200,
                    minimum=1,
                    precision=0,
                )
            with gr.Row():
                sampling_count = gr.Number(label="取樣數量", value=10, minimum=1, precision=0)
                sampling_seed = gr.Number(label="Random Seed", value=42, precision=0)
                scan_sources_button = gr.Button("掃描可用原文")
                sample_sources_button = gr.Button("建立取樣批次", variant="primary")
                export_samples_button = gr.Button("匯出取樣")
            sampling_result = gr.Markdown()
            sampling_table = gr.Dataframe(
                headers=SAMPLE_COLUMNS,
                interactive=False,
                datatype=["str", "number", "str", "str", "number", "str"],
                label="候選／取樣原文",
            )
            sampling_values_state = gr.State([])
            sampling_batch_state = gr.State("")
            sampling_preview_selector = gr.Dropdown(label="預覽原文")
            sampling_preview = gr.Markdown()
            with gr.Row():
                sampling_json_export = gr.File(label="取樣 JSON")
                sampling_csv_export = gr.File(label="取樣 CSV")

            gr.Markdown("## AI 題目生成與人工審核")
            gr.Markdown(
                "每個批次只呼叫 API 一次，使用連線設定中的預設 Chat 模型。"
                "問題與參考答案固定使用繁體中文，技術代號可保留英文。"
                "生成結果只會引用上述取樣原文，且匯出前必須人工核准。"
            )
            with gr.Row():
                generation_count = gr.Number(label="生成題數", value=3, minimum=1, precision=0)
                generation_difficulty = gr.Dropdown(
                    choices=[
                        ("簡單（單一來源）", "simple"),
                        ("中等（至少兩筆來源）", "medium"),
                        ("跨章節（至少兩個章節）", "cross_section"),
                    ],
                    value="simple",
                    label="難度",
                )
                generation_source_limit = gr.Number(
                    label="每筆來源字數上限",
                    value=2500,
                    minimum=200,
                    precision=0,
                )
                generate_questions_button = gr.Button("呼叫 API 生成候選題", variant="primary")
            generation_result = gr.Markdown()
            generated_question_table = gr.Dataframe(
                headers=GENERATED_QUESTION_COLUMNS,
                interactive=False,
                datatype=["str", "str", "str", "str", "number"],
                label="生成候選題",
            )
            generated_values_state = gr.State([])
            generation_batch_state = gr.State("")
            generated_question_selector = gr.Dropdown(label="選擇要審核的題目")
            generated_question_editor = gr.Textbox(label="問題", lines=3)
            generated_answer_editor = gr.Textbox(label="參考答案", lines=5)
            with gr.Row():
                generated_status = gr.Dropdown(
                    choices=[
                        ("待審核", "pending_review"),
                        ("核准", "approved"),
                        ("淘汰", "rejected"),
                    ],
                    value="pending_review",
                    label="審核狀態",
                )
                save_generated_question_button = gr.Button("儲存編輯與審核狀態")
                export_generated_questions_button = gr.Button("匯出已核准 question_set")
            generated_evidence = gr.JSON(label="引用來源與 Gold Evidence")
            generated_question_export = gr.File(label="Question Set JSON")

        # [停用] 3D 儀表板分頁（dashboard_tab）已移除
        workspace_lock_outputs = [active_project_banner, documents_tab, query_tab, autoqa_tab, experiment_tab]
        refresh_button.click(
            refresh_project_views,
            inputs=[selected_project, active_project_id],
            outputs=[project_table, selected_project, selected_project_details, active_project_id, active_project_banner],
        ).then(
            workspace_tab_states, inputs=active_project_id, outputs=workspace_lock_outputs,
        ).then(
            experiment_view,
            inputs=active_project_id,
            outputs=[experiment_status, experiment_question_set_state, experiment_question_preview,
                     experiment_summary_table, experiment_dataset_summary_table, experiment_result_table,
                     experiment_max_concurrency, experiment_judge_model,
                     experiment_generation_status, experiment_evaluate_button, experiment_evaluation_mode],
        ).then(refresh_experiment_groups, inputs=experiment_group_revision, outputs=experiment_group_revision).then(
            experiment_progress_views, inputs=active_project_id,
            outputs=[experiment_progress_bar, experiment_evaluate_progress],
        ).then(**experiment_table_refresh).then(
            experiment_metric_flag_values, inputs=active_project_id,
            outputs=[experiment_enable_llm_judge, experiment_enable_classic_metrics],
        )
        # 開啟專案分階段載入各分頁；每個階段完成後推進按鈕下方的進度條
        open_project_stages = [
            ("讀取專案設定", [
                dict(fn=open_project, inputs=selected_project,
                     outputs=[active_project_id, active_project_banner, selected_project_details, api_key,
                              open_project_result, connection_state]),
                dict(fn=workspace_tab_states, inputs=active_project_id, outputs=workspace_lock_outputs),
            ]),
            ("載入文件與建圖", [
                dict(fn=active_project_views, inputs=active_project_id,
                     outputs=[document_table, processing_options_table, target_documents, document_empty_notice,
                              automatic_question_set, sampling_sections]),
            ]),
            ("載入自動問答測試", [
                dict(fn=automatic_qa_saved_view, inputs=active_project_id,
                     outputs=[autoqa_result, autoqa_questions_table, autoqa_question_set_state, autoqa_summary,
                              autoqa_table, autoqa_generation_status, autoqa_judge_button, autoqa_response_type]),
                autoqa_table_refresh,
                dict(fn=automatic_qa_metric_flag_values, inputs=[active_project_id, autoqa_question_set_state],
                     outputs=[autoqa_enable_llm_judge, autoqa_enable_classic_metrics]),
                dict(fn=autoqa_question_set_choices, inputs=[active_project_id, autoqa_question_set_state],
                     outputs=autoqa_question_set_selector),
                dict(fn=lambda: (hidden_progress,) * 3,
                     outputs=[autoqa_generate_progress, autoqa_answer_progress, autoqa_judge_progress]),
            ]),
            ("載入檢索實驗", [
                dict(fn=experiment_view, inputs=active_project_id,
                     outputs=[experiment_status, experiment_question_set_state, experiment_question_preview,
                              experiment_summary_table, experiment_dataset_summary_table, experiment_result_table,
                              experiment_max_concurrency, experiment_judge_model,
                              experiment_generation_status, experiment_evaluate_button, experiment_evaluation_mode]),
                dict(fn=refresh_experiment_groups, inputs=experiment_group_revision, outputs=experiment_group_revision),
                dict(fn=experiment_progress_views, inputs=active_project_id,
                     outputs=[experiment_progress_bar, experiment_evaluate_progress]),
                experiment_table_refresh,
                dict(fn=experiment_metric_flag_values, inputs=active_project_id,
                     outputs=[experiment_enable_llm_judge, experiment_enable_classic_metrics]),
            ]),
        ]
        open_project_event = open_project_button.click(
            lambda: open_project_progress_update(0, len(open_project_stages), open_project_stages[0][0]),
            outputs=open_project_progress,
            show_progress="hidden",
        )
        for stage_index, (_stage, stage_steps) in enumerate(open_project_stages):
            for step in stage_steps:
                open_project_event = open_project_event.then(**step)
            if stage_index + 1 < len(open_project_stages):
                open_project_event = open_project_event.then(
                    lambda done=stage_index + 1: open_project_progress_update(
                        done, len(open_project_stages), open_project_stages[done][0]
                    ),
                    outputs=open_project_progress,
                    show_progress="hidden",
                )
        open_project_event.then(
            open_project_finished,
            inputs=[active_project_id, open_project_result],
            outputs=[open_project_progress, open_project_result],
            show_progress="hidden",
        )
        selected_project.change(
            lambda project_id: (
                project_details_view(selected_project_id(project_id)),
                gr.Checkbox(
                    value=project_enabled_value(selected_project_id(project_id)),
                    visible=project_id not in SPECIAL_PROJECT_OPTIONS,
                ),
                gr.Button(visible=project_id not in SPECIAL_PROJECT_OPTIONS),
                gr.Button(visible=project_id not in SPECIAL_PROJECT_OPTIONS),
                gr.Group(visible=project_id == NEW_PROJECT_OPTION),
                gr.Group(visible=project_id == IMPORT_PROJECT_OPTION),
                gr.Button(visible=project_id not in SPECIAL_PROJECT_OPTIONS),
                gr.Button(visible=project_id not in SPECIAL_PROJECT_OPTIONS),
                gr.File(value=None, visible=False),
                "",
            ),
            inputs=selected_project,
            outputs=[selected_project_details, project_enabled, open_project_button, update_project_enabled_button,
                     new_project_group, import_project_group,
                     delete_button, export_project_button, project_export_file, project_export_status],
        )
        selected_project.change(
            portal_defaults_view,
            inputs=selected_project,
            outputs=[portal_default_method, portal_default_chat_model,
                     portal_default_reasoning_effort, portal_default_response_type],
        )
        selected_project.change(semantic_mode_view, inputs=selected_project, outputs=semantic_cache_mode)
        for portal_section_trigger in (selected_project.change, active_project_id.change):
            portal_section_trigger(
                lambda selected, active: gr.update(
                    visible=bool(active) and selected_project_id(selected) == active
                ),
                inputs=[selected_project, active_project_id],
                outputs=portal_defaults_section,
                show_progress="hidden",
            )
        selected_project.change(semantic_cache_status_view, inputs=selected_project, outputs=semantic_cache_status)
        refresh_semantic_cache_status_button.click(
            semantic_cache_status_view, inputs=selected_project, outputs=semantic_cache_status,
        ).then(
            lambda project_id: project_cache_status(selected_project_id(project_id)),
            inputs=selected_project, outputs=project_query_cache_status, show_progress="hidden",
        )
        save_portal_defaults_button.click(
            save_portal_defaults_and_semantic_mode,
            inputs=[selected_project, portal_default_method, portal_default_chat_model,
                    portal_default_reasoning_effort, portal_default_response_type, semantic_cache_mode],
            outputs=portal_defaults_result,
        ).then(
            semantic_cache_status_view, inputs=selected_project, outputs=semantic_cache_status,
        )
        export_project_button.click(
            None,
            outputs=export_include_cache,
            js=(
                "() => confirm('匯出時是否一併包含 GraphRAG LLM 快取？\\n\\n"
                "已建圖的結果一律會匯出。快取檔案較大，只有在匯入後要重新建圖並沿用既有 LLM 結果時才需要。\\n\\n"
                "按「確定」包含快取；按「取消」不包含快取。')"
            ),
        ).then(
            lambda: ("📦 準備打包…", gr.File(value=None, visible=False)),
            outputs=[project_export_status, project_export_file],
            show_progress="hidden",
        ).then(
            export_selected_project,
            inputs=[selected_project, export_include_cache],
            outputs=[project_export_status, project_export_file],
        )
        project_import_file.change(
            lambda path: gr.Button(interactive=bool(path)),
            inputs=project_import_file,
            outputs=import_project_button,
        )
        import_project_button.click(
            import_project_archive,
            inputs=[project_import_file, project_import_new_id, project_import_display_name, active_project_id],
            outputs=[result, project_table, selected_project, selected_project_details,
                     active_project_id, active_project_banner, project_import_file, project_import_new_id,
                     project_import_display_name],
        )
        update_project_enabled_button.click(
            update_project_enabled,
            inputs=[selected_project, project_enabled],
            outputs=[project_activation_result, project_table, selected_project_details],
        )
        create_button.click(
            create_project,
            inputs=[project_id, display_name, vehicle_name, manual_version, description],
            outputs=[
                result,
                project_table,
                project_id,
                display_name,
                vehicle_name,
                manual_version,
                description,
                selected_project,
                selected_project_details,
                new_project_group,
                delete_button,
            ],
        )
        delete_button.click(
            None,
            inputs=selected_project,
            outputs=delete_confirmation,
            js="(project) => !project || confirm(`確定要永久刪除專案「${project}」及其所有資料嗎？此動作無法復原。`)",
        ).then(
            delete_project,
            inputs=[selected_project, delete_confirmation, active_project_id],
            outputs=[
                result,
                project_table,
                selected_project,
                selected_project_details,
                active_project_id,
                active_project_banner,
                delete_confirmation,
            ],
        ).then(
            workspace_tab_states, inputs=active_project_id, outputs=workspace_lock_outputs,
        ).then(
            active_project_views,
            inputs=active_project_id,
            outputs=[document_table, processing_options_table, target_documents, document_empty_notice,
                     automatic_question_set, sampling_sections],
        ).then(
            automatic_qa_saved_view,
            inputs=active_project_id,
            outputs=[autoqa_result, autoqa_questions_table, autoqa_question_set_state, autoqa_summary,
                     autoqa_table, autoqa_generation_status, autoqa_judge_button, autoqa_response_type],
        ).then(**autoqa_table_refresh).then(
            autoqa_question_set_choices,
            inputs=[active_project_id, autoqa_question_set_state],
            outputs=autoqa_question_set_selector,
        ).then(
            lambda: (hidden_progress,) * 3,
            outputs=[autoqa_generate_progress, autoqa_answer_progress, autoqa_judge_progress],
        ).then(
            experiment_view,
            inputs=active_project_id,
            outputs=[experiment_status, experiment_question_set_state, experiment_question_preview,
                     experiment_summary_table, experiment_dataset_summary_table, experiment_result_table,
                     experiment_max_concurrency, experiment_judge_model,
                     experiment_generation_status, experiment_evaluate_button, experiment_evaluation_mode],
        ).then(refresh_experiment_groups, inputs=experiment_group_revision, outputs=experiment_group_revision).then(**experiment_table_refresh)
        document_view_outputs = [document_table, processing_options_table, target_documents, document_empty_notice]
        review_sync_event = dict(
            fn=review_sync,
            inputs=[document_project, processing_options_table, review_document, review_filter, review_page],
            outputs=[review_document, review_page, review_image, review_text, review_info, review_filter],
        )
        review_mode_event = dict(
            fn=review_mode_view,
            inputs=[document_project, reprocess_requested],
            outputs=[
                review_locked, reprocess_button, preprocess_button,
                review_vision_button, review_retry_vision_button, review_text_layer_button, review_revert_button,
                review_save_next_button, review_text, vision_model, vision_reasoning_effort, vision_scope,
                page_list_section,
            ],
            show_progress="hidden",
        )
        documents_tab.select(
            documents_tab_visibility,
            inputs=[document_project, target_documents],
            outputs=[document_table, document_empty_notice, processing_options_section],
        ).then(**review_sync_event).then(**review_mode_event)
        # Every document_view refresh (open project, upload, delete, preprocess, index) updates the
        # table, so the review mode follows whether all PDFs are in the graph.
        document_table.change(**review_mode_event)
        active_project_id.change(lambda: False, outputs=reprocess_requested, show_progress="hidden").then(
            **review_mode_event
        )
        reprocess_button.click(lambda: True, outputs=reprocess_requested, show_progress="hidden").then(
            **review_mode_event
        )
        review_inputs = [document_project, review_document, review_filter, review_page, processing_options_table]
        review_outputs = [review_page, review_image, review_text, review_info]
        review_page_outputs = [review_image, review_text, review_info]

        def document_view_keeping_options(project_id: str | None):
            # Re-rendering the options table here would drop margins typed but not yet saved, and
            # resetting the PDF selection to the pending PDFs would hide the review being used
            # (after indexing nothing is pending). Page edits never add or remove PDFs.
            table, _rows, _targets, notice = document_view(project_id)
            return table, gr.skip(), gr.skip(), notice

        # .input, not .change: review_sync/review_pick set the filter themselves and already refresh the page.
        review_filter.input(review_refresh, inputs=review_inputs, outputs=review_outputs)
        review_filter_counts = dict(
            fn=lambda project_id, filename, review_filter, rows: review_filter_update(
                project_id, filename, review_filter, rows,
            )[0],
            inputs=[document_project, review_document, review_filter, processing_options_table],
            outputs=review_filter,
            show_progress="hidden",
        )
        review_page.submit(
            review_page_view, inputs=[document_project, review_document, review_page, processing_options_table],
            outputs=review_page_outputs,
        )
        processing_options_table.select(
            review_pick,
            inputs=[document_project, processing_options_table, review_document, review_filter],
            outputs=[review_document, *review_outputs, review_filter],
        )
        processing_options_table.change(**review_sync_event)

        def apply_batch_margins(rows, *margins):
            if all(value is None or not str(value).strip() for value in margins):
                gr.Warning("請至少填一個忽略比例")
                return gr.skip()
            try:
                updated = apply_margins_to_all_rows(rows, list(margins))
            except ProjectError as exc:
                gr.Warning(str(exc))
                return gr.skip()
            gr.Info(f"已將忽略比例套用到 {len(updated)} 份 PDF；執行前處理後才會儲存")
            return updated

        # Updating the table fires processing_options_table.change, which redraws the review's red margins.
        batch_margin_button.click(
            apply_batch_margins,
            inputs=[processing_options_table, *batch_margin_inputs],
            outputs=processing_options_table,
        )
        review_previous.click(review_previous_page, inputs=review_inputs, outputs=[review_page, *review_page_outputs])
        review_save_next_button.click(
            review_save_next,
            inputs=[
                document_project, review_document, review_filter, review_page, review_text, processing_options_table,
                review_locked,
            ],
            outputs=[review_status, *review_outputs],
        ).then(**review_filter_counts).then(document_view_keeping_options, inputs=document_project, outputs=document_view_outputs)
        review_revert_button.click(
            lambda project_id, filename, page: review_save(project_id, filename, page, None, revert=True),
            inputs=[document_project, review_document, review_page],
            outputs=review_status,
        ).then(review_refresh, inputs=review_inputs, outputs=review_outputs).then(**review_filter_counts).then(
            document_view_keeping_options, inputs=document_project, outputs=document_view_outputs
        )
        review_vision_button.click(
            lambda project_id, filename, page, model, scope, effort: review_extract(project_id, filename, page, True, model, scope, effort),
            inputs=[document_project, review_document, review_page, vision_model, vision_scope, vision_reasoning_effort],
            outputs=[review_text, review_status],
        )
        bind_job(
            "vision_retry", review_retry_vision_button, review_retry_vision_stop_button, review_retry_vision,
            inputs=[*review_inputs, vision_model, vision_scope, vision_reasoning_effort],
            outputs=[review_status, preprocess_progress, review_screen, *review_outputs, review_filter],
        ).then(document_view_keeping_options, inputs=document_project, outputs=document_view_outputs)
        for page_list_change in (page_list_file.change, page_list_selection.blur):
            page_list_change(
                page_list_summary, inputs=[document_project, page_list_file, page_list_selection], outputs=page_list_status,
            )
        bind_job(
            "vision_pages", page_list_button, page_list_stop_button, rerun_listed_pages,
            inputs=[
                document_project, page_list_file, page_list_selection, page_list_redo,
                vision_model, vision_scope, vision_reasoning_effort,
            ],
            outputs=[page_list_status, page_list_progress],
        ).then(review_refresh, inputs=review_inputs, outputs=review_outputs).then(**review_filter_counts).then(
            document_view_keeping_options, inputs=document_project, outputs=document_view_outputs
        )
        review_text_layer_button.click(
            lambda project_id, filename, page: review_extract(project_id, filename, page, False),
            inputs=[document_project, review_document, review_page],
            outputs=[review_text, review_status],
        )
        target_documents.change(
            processing_options_view,
            inputs=[document_project, target_documents, processing_options_table],
            outputs=[processing_options_table, processing_options_section],
        )
        target_documents.input(
            toggle_pdf_upload,
            inputs=[document_project, target_documents],
            outputs=[target_documents, upload_pdf_group],
        )
        upload_button.click(
            import_documents,
            inputs=[document_project, uploaded_files],
            outputs=[document_result, *document_view_outputs, upload_pdf_group, uploaded_files],
        )
        cancel_upload_button.click(
            lambda: (gr.Group(visible=False), None),
            outputs=[upload_pdf_group, uploaded_files],
        )
        bind_job(
            "preprocess", preprocess_button, preprocess_stop_button, preprocess_hiding_review,
            inputs=[document_project, processing_options_table, target_documents, vision_model, vision_scope, vision_reasoning_effort],
            outputs=[document_result, preprocess_progress, *document_view_outputs, review_screen],
        ).then(
            lambda: gr.update(visible=True), outputs=review_screen, show_progress="hidden",
        ).then(
            lambda project_id, rows, filename, review_filter, page: review_sync(
                project_id, rows, filename, review_filter, page, force=True,
            ),
            inputs=review_sync_event["inputs"], outputs=review_sync_event["outputs"],
        ).then(processing_section_update, inputs=[document_project, target_documents], outputs=processing_options_section)
        bind_job(
            "index", index_button, index_stop_button, build_index_showing_log,
            inputs=[document_project, indexing_chat_model, target_documents, processing_options_table, vision_model, vision_scope, vision_reasoning_effort, indexing_reasoning_effort],
            outputs=[document_result, indexing_log, document_progress, processing_options_section],
        ).then(
            lambda message: gr.update(visible=str(message or "").startswith("❌")),
            inputs=document_result, outputs=indexing_log, show_progress="hidden",
        ).then(
            # A finished graph returns the review to read-only; a failed one stays editable anyway.
            lambda: False, outputs=reprocess_requested, show_progress="hidden",
        ).then(document_view, inputs=document_project, outputs=document_view_outputs).then(
            processing_section_update, inputs=[document_project, target_documents], outputs=processing_options_section
        ).then(**review_mode_event)
        clear_project_query_cache_button.click(
            lambda project_id: clear_project_query_cache(selected_project_id(project_id)),
            inputs=selected_project,
            outputs=[project_query_cache_action_status, project_query_cache_status],
            show_progress="hidden",
        ).then(
            semantic_cache_status_view, inputs=selected_project, outputs=semantic_cache_status,
        )
        selected_project.change(
            lambda project_id: project_cache_status(selected_project_id(project_id)),
            inputs=selected_project,
            outputs=project_query_cache_status,
            show_progress="hidden",
        )
        document_refresh_button.click(
            document_view,
            inputs=document_project,
            outputs=document_view_outputs,
        )
        remove_pdf_button.click(
            None,
            inputs=target_documents,
            outputs=remove_pdf_confirmation,
            js=(
                "(files) => !files || files.length === 0 || "
                "confirm(`確定要刪除以下 PDF 及其前處理結果嗎？此動作無法復原。\\n\\n${files.join('\\n')}`)"
            ),
        ).then(
            remove_documents,
            inputs=[document_project, target_documents, remove_pdf_confirmation],
            outputs=[document_result, *document_view_outputs, remove_pdf_confirmation],
        )
        experiment_view_outputs = [
            experiment_status, experiment_question_set_state, experiment_question_preview,
            experiment_summary_table, experiment_dataset_summary_table, experiment_result_table,
            experiment_max_concurrency, experiment_judge_model,
            experiment_generation_status, experiment_evaluate_button, experiment_evaluation_mode,
        ]
        # Changing the question sets clears saved results, so the browser asks first when there are any.
        clears_results_js = (
            "(_value, hasResults) => !hasResults || confirm("
            "'{action}會清除目前的檢索實驗結果，確定嗎？')"
        )
        experiment_import_button.click(
            experiment_has_results, inputs=active_project_id, outputs=experiment_has_results_flag,
        ).then(
            None,
            inputs=[experiment_question_file, experiment_has_results_flag],
            outputs=experiment_question_sets_confirmation,
            js=clears_results_js.replace("{action}", "匯入並加入題目集"),
        ).then(
            import_experiment_questions_checked,
            inputs=[active_project_id, experiment_question_file, experiment_question_sets_confirmation],
            outputs=[*experiment_view_outputs, experiment_import_section, experiment_question_file],
        ).then(refresh_experiment_groups, inputs=experiment_group_revision, outputs=experiment_group_revision).then(
            experiment_progress_views, inputs=active_project_id,
            outputs=[experiment_progress_bar, experiment_evaluate_progress],
        ).then(**experiment_table_refresh)
        experiment_apply_question_sets_button.click(
            experiment_has_results, inputs=active_project_id, outputs=experiment_has_results_flag,
        ).then(
            None,
            inputs=[experiment_question_set_selector, experiment_has_results_flag],
            outputs=experiment_question_sets_confirmation,
            js=clears_results_js.replace("{action}", "若題目集有變更，"),
        ).then(
            apply_experiment_question_sets,
            inputs=[active_project_id, experiment_question_set_selector, experiment_question_sets_confirmation],
            outputs=experiment_view_outputs,
        ).then(refresh_experiment_groups, inputs=experiment_group_revision, outputs=experiment_group_revision).then(
            experiment_progress_views, inputs=active_project_id,
            outputs=[experiment_progress_bar, experiment_evaluate_progress],
        ).then(**experiment_table_refresh)
        experiment_question_set_selector.input(
            experiment_selector_input,
            inputs=experiment_question_set_selector,
            outputs=[experiment_question_set_selector, experiment_import_section],
        )
        # The selector follows the applied question sets, and refreshes when the tab opens because
        # question sets may have been imported or deleted on 「3 自動問答測試」.
        experiment_question_set_state.change(
            experiment_question_set_choices,
            inputs=[active_project_id, experiment_question_set_state],
            outputs=experiment_question_set_selector,
            show_progress="hidden",
        )
        experiment_tab.select(
            experiment_question_set_choices,
            inputs=[active_project_id, experiment_question_set_state],
            outputs=experiment_question_set_selector,
            show_progress="hidden",
        )
        experiment_add_group_button.click(
            add_experiment_group,
            inputs=[active_project_id, experiment_group_revision],
            outputs=[experiment_group_save_status, experiment_group_revision],
        )
        experiment_max_concurrency.change(
            save_experiment_globals,
            inputs=[active_project_id, experiment_max_concurrency, experiment_judge_model, experiment_evaluation_mode,
                    experiment_enable_llm_judge, experiment_enable_classic_metrics],
            outputs=experiment_group_save_status,
        )
        experiment_judge_model.change(
            save_experiment_globals,
            inputs=[active_project_id, experiment_max_concurrency, experiment_judge_model, experiment_evaluation_mode,
                    experiment_enable_llm_judge, experiment_enable_classic_metrics],
            outputs=experiment_group_save_status,
        )
        experiment_evaluation_mode.change(
            save_experiment_globals,
            inputs=[active_project_id, experiment_max_concurrency, experiment_judge_model, experiment_evaluation_mode,
                    experiment_enable_llm_judge, experiment_enable_classic_metrics],
            outputs=experiment_group_save_status,
        )
        experiment_enable_llm_judge.change(
            save_experiment_globals,
            inputs=[active_project_id, experiment_max_concurrency, experiment_judge_model, experiment_evaluation_mode,
                    experiment_enable_llm_judge, experiment_enable_classic_metrics],
            outputs=experiment_group_save_status,
        )
        experiment_enable_classic_metrics.change(
            save_experiment_globals,
            inputs=[active_project_id, experiment_max_concurrency, experiment_judge_model, experiment_evaluation_mode,
                    experiment_enable_llm_judge, experiment_enable_classic_metrics],
            outputs=experiment_group_save_status,
        )
        bind_job(
            "retrieval_answer", experiment_run_button, experiment_run_stop_button,
            generate_retrieval_experiment_answers,
            inputs=[active_project_id, experiment_question_set_state, experiment_max_concurrency,
                    experiment_judge_model, experiment_bypass_cache],
            outputs=[experiment_status, experiment_question_set_state, experiment_question_preview,
                     experiment_summary_table, experiment_dataset_summary_table, experiment_result_table,
                     experiment_max_concurrency, experiment_judge_model,
                     experiment_generation_status, experiment_evaluate_button, experiment_evaluation_mode,
                     experiment_progress_bar, experiment_evaluate_progress],
            show_progress="hidden",
        ).then(refresh_experiment_groups, inputs=experiment_group_revision, outputs=experiment_group_revision).then(**experiment_table_refresh)
        bind_job(
            "retrieval_evaluate", experiment_evaluate_button, experiment_evaluate_stop_button,
            evaluate_retrieval_experiment_answers,
            inputs=[active_project_id, experiment_question_set_state, experiment_max_concurrency, experiment_judge_model,
                    experiment_evaluation_mode, experiment_judge_effort,
                    experiment_enable_llm_judge, experiment_enable_classic_metrics],
            outputs=[experiment_status, experiment_question_set_state, experiment_question_preview,
                     experiment_summary_table, experiment_dataset_summary_table, experiment_result_table,
                     experiment_max_concurrency, experiment_judge_model,
                     experiment_generation_status, experiment_evaluate_button, experiment_evaluation_mode,
                     experiment_evaluate_progress],
            show_progress="hidden",
        ).then(**experiment_table_refresh)
        experiment_result_table.change(
            update_retrieval_experiment_judgments,
            inputs=[active_project_id, experiment_result_table],
            outputs=[experiment_status, experiment_summary_table,
                     experiment_dataset_summary_table, experiment_result_table],
        ).then(**experiment_table_refresh)
        experiment_export_button.click(
            export_retrieval_experiment,
            inputs=active_project_id,
            outputs=[experiment_export_status, experiment_summary_export_file, experiment_details_export_file],
        )
        bind_job(
            "qa_generate", autoqa_generate_button, autoqa_generate_stop_button,
            generate_automatic_qa,
            inputs=[
                automatic_project, autoqa_questions_per_pdf, autoqa_parallel_generation,
                autoqa_generation_model, autoqa_generation_effort, autoqa_method,
                autoqa_by_strategy, autoqa_basic_share, autoqa_local_share, autoqa_drift_share, autoqa_global_share,
            ],
            outputs=[
                autoqa_result, autoqa_questions_table, autoqa_question_set_state,
                autoqa_summary, autoqa_table, autoqa_generation_status, autoqa_judge_button,
                autoqa_generate_progress, autoqa_answer_progress, autoqa_judge_progress,
            ],
            show_progress="hidden",
        ).then(**autoqa_table_refresh)
        autoqa_import_button.click(
            import_automatic_question_set,
            inputs=[automatic_project, autoqa_import_file],
            outputs=[
                autoqa_result, autoqa_questions_table, autoqa_question_set_state,
                autoqa_summary, autoqa_table, autoqa_generation_status, autoqa_judge_button,
            ],
        ).then(**autoqa_table_refresh).then(
            lambda: (hidden_progress,) * 3,
            outputs=[autoqa_generate_progress, autoqa_answer_progress, autoqa_judge_progress],
        )
        autoqa_question_set_state.change(
            current_question_set_markup,
            inputs=[automatic_project, autoqa_question_set_state],
            outputs=autoqa_current_question_set,
            show_progress="hidden",
        ).then(
            autoqa_question_set_choices,
            inputs=[automatic_project, autoqa_question_set_state],
            outputs=autoqa_question_set_selector,
            show_progress="hidden",
        )
        autoqa_tab.select(
            autoqa_question_set_choices,
            inputs=[automatic_project, autoqa_question_set_state],
            outputs=autoqa_question_set_selector,
            show_progress="hidden",
        ).then(
            refresh_autoqa_judge_model_selection,
            outputs=[autoqa_judge_model, autoqa_judge_selection_status],
            show_progress="hidden",
        )
        autoqa_section_views = dict(
            fn=autoqa_question_set_section_views,
            inputs=[automatic_project, autoqa_question_set_selector],
            outputs=[autoqa_import_section, autoqa_generate_section, autoqa_export_section,
                     autoqa_delete_question_set_button, autoqa_questions_table],
            show_progress="hidden",
        )
        autoqa_question_set_selector.change(**autoqa_section_views)
        autoqa_question_set_selector.input(
            select_autoqa_question_set,
            inputs=[automatic_project, autoqa_question_set_selector],
            outputs=[autoqa_result, autoqa_questions_table, autoqa_question_set_state, autoqa_summary,
                     autoqa_table, autoqa_generation_status, autoqa_judge_button, autoqa_response_type],
        ).then(**autoqa_table_refresh).then(
            automatic_qa_metric_flag_values,
            inputs=[automatic_project, autoqa_question_set_state],
            outputs=[autoqa_enable_llm_judge, autoqa_enable_classic_metrics],
        ).then(
            lambda: (hidden_progress,) * 3,
            outputs=[autoqa_generate_progress, autoqa_answer_progress, autoqa_judge_progress],
        )
        autoqa_delete_question_set_button.click(
            None,
            inputs=autoqa_question_set_selector,
            outputs=autoqa_delete_question_set_confirmation,
            js=(
                "(id) => !id || confirm("
                "'確定要刪除目前選取的題目集，以及它的回答與所有評測紀錄（含歷次跑次）嗎？此動作無法復原。')"
            ),
        ).then(
            delete_autoqa_question_set,
            inputs=[automatic_project, autoqa_question_set_selector, autoqa_delete_question_set_confirmation],
            outputs=[autoqa_result, autoqa_questions_table, autoqa_question_set_state, autoqa_summary,
                     autoqa_table, autoqa_generation_status, autoqa_judge_button, autoqa_response_type,
                     autoqa_delete_question_set_confirmation],
        ).then(**autoqa_table_refresh).then(
            automatic_qa_metric_flag_values,
            inputs=[automatic_project, autoqa_question_set_state],
            outputs=[autoqa_enable_llm_judge, autoqa_enable_classic_metrics],
        ).then(
            autoqa_question_set_choices,
            inputs=[automatic_project, autoqa_question_set_state],
            outputs=autoqa_question_set_selector,
            show_progress="hidden",
        )
        # .input fires only for the user's own edits; .change also fired whenever a question set was
        # loaded, imported, generated or deleted, writing the shown table back to the file.
        autoqa_questions_table.input(
            autosave_automatic_questions,
            inputs=[automatic_project, autoqa_question_set_state, autoqa_questions_table],
            outputs=autoqa_result,
        )
        bind_job(
            "qa_answer", autoqa_answer_button, autoqa_answer_stop_button,
            generate_automatic_answers,
            inputs=[
                automatic_project, autoqa_question_set_state, autoqa_questions_table,
                autoqa_answer_model, autoqa_answer_effort, autoqa_method, autoqa_answer_concurrency,
                autoqa_response_type, autoqa_bypass_cache,
            ],
            outputs=[autoqa_generation_status, autoqa_summary, autoqa_table, autoqa_judge_button,
                     autoqa_answer_progress, autoqa_judge_progress],
            show_progress="hidden",
        ).then(**autoqa_table_refresh)
        bind_job(
            "qa_evaluate", autoqa_judge_button, autoqa_judge_stop_button,
            evaluate_automatic_answers,
            inputs=[
                automatic_project, autoqa_question_set_state, autoqa_questions_table,
                autoqa_answer_model, autoqa_judge_model, autoqa_judge_effort, autoqa_method, autoqa_judge_concurrency,
                autoqa_response_type, autoqa_enable_llm_judge, autoqa_enable_classic_metrics,
            ],
            outputs=[autoqa_result, autoqa_summary, autoqa_table, autoqa_judge_progress],
            show_progress="hidden",
        ).then(**autoqa_table_refresh)
        autoqa_evaluation_export_button.click(
            export_automatic_evaluation,
            inputs=[automatic_project, autoqa_question_set_state],
            outputs=[autoqa_result, autoqa_evaluation_json_export, autoqa_evaluation_csv_export],
        )
        autoqa_export_button.click(
            export_automatic_question_set,
            inputs=[automatic_project, autoqa_question_set_state, autoqa_questions_table],
            outputs=[autoqa_result, autoqa_json_export, autoqa_csv_export],
        )
        # The result box collapses while empty, hiding Gradio's loading overlay; show a pending
        # message and lock the button so the judges' wait is visible.
        query_grade_button.click(
            lambda models: (
                f"⏳ 評分中…（{max(len(parse_judge_models(models)), 1)} 個評審，視模型可能需要數十秒）",
                gr.update(interactive=False),
            ),
            inputs=query_judge_model,
            outputs=[query_grade_result, query_grade_button],
            show_progress="hidden",
        ).then(
            grade_manual_answer,
            inputs=[
                query_project, question, query_answer, query_reference_answer, query_answer_sources,
                query_judge_model, query_evaluation_mode, query_judge_effort, query_evidence_state,
                query_graph_state,
            ],
            outputs=query_grade_result,
            show_progress="hidden",
        ).then(lambda: gr.update(interactive=True), outputs=query_grade_button, show_progress="hidden")
        # A grade belongs to the answer it judged; drop it whenever the answer is replaced.
        query_history_table.select(lambda: "", outputs=query_grade_result, show_progress="hidden")
        clear_question_button.click(
            lambda: ("", "", ""), outputs=[query_reference_answer, query_answer_sources, query_grade_result],
            show_progress="hidden",
        )
        ask_done = ask_button.click(
            lambda: ("", "", gr.Group(visible=False), ""),
            outputs=[query_answer, query_summary, query_evidence_group, query_grade_result],
            show_progress="hidden",
        ).then(
            ask_question,
            inputs=[query_project, question, query_method, query_chat_model, query_response_type,
                    query_reasoning_effort, query_bypass_cache],
            outputs=[
                query_answer,
                query_summary,
                query_evidence_table,
                query_evidence_selector,
                query_evidence_detail,
                # query_context,  # [停用]
                query_evidence_state,
                query_evidence_group,
                query_graph_state,
            ],
        )
        ask_done.then(
            load_query_history,
            inputs=query_project,
            outputs=[query_history_table, query_history_ids],
            show_progress="hidden",
        )
        # 換專案時只清空表格；切到「2 問答測試」分頁時才讀取歷史（大型專案讀取要數秒）
        active_project_id.change(
            lambda: ([], []), outputs=[query_history_table, query_history_ids], show_progress="hidden",
        )
        for history_trigger in (query_history_refresh.click, query_tab.select):
            history_trigger(
                load_query_history,
                inputs=query_project,
                outputs=[query_history_table, query_history_ids],
                show_progress="hidden",
            )
        query_history_clear.click(
            None,
            outputs=query_history_clear_confirmation,
            js="() => confirm('確定要清除此專案所有手動問答歷史紀錄嗎？此動作無法復原（自動問答紀錄不受影響）。')",
        ).then(
            clear_query_history,
            inputs=[query_project, query_history_clear_confirmation],
            outputs=[query_history_table, query_history_ids],
            show_progress="hidden",
        )
        history_loaded = query_history_table.select(
            select_query_history,
            inputs=[query_project, query_history_ids],
            outputs=[
                question,
                query_method,
                query_response_type,
                query_answer,
                query_summary,
                query_evidence_table,
                query_evidence_selector,
                query_evidence_detail,
                # query_context,  # [停用]
                query_evidence_state,
                query_evidence_group,
                query_graph_state,
            ],
        )
        # 原文頁面：換答案（Evidence 清單改變）、選別的證據或換頁時才渲染
        query_page_outputs = [
            query_evidence_page, query_evidence_page_prev, query_evidence_page_indicator,
            query_evidence_page_next, query_evidence_page_index,
        ]

        def query_evidence_page_view(project_id, evidence_id, values, index=0):
            return evidence_page_view(documents, project_id, evidence_id, values, index)

        query_page_inputs = [query_project, query_evidence_selector, query_evidence_state]

        def select_evidence_row(project_id, values, evt: gr.SelectData):
            """點選表格的任一格：切換證據全文與原文頁面。"""
            evidence_id = evidence_id_from_row(getattr(evt, "row_value", None))
            if not evidence_id:
                return (gr.skip(),) * (2 + len(query_page_outputs))
            return (
                evidence_id, evidence_markdown(evidence_id, values),
                *query_evidence_page_view(project_id, evidence_id, values),
            )

        query_evidence_table.select(
            select_evidence_row,
            inputs=[query_project, query_evidence_state],
            outputs=[query_evidence_selector, query_evidence_detail, *query_page_outputs],
            show_progress="hidden",
        )
        query_evidence_page_prev.click(
            lambda project_id, evidence_id, values, index: query_evidence_page_view(
                project_id, evidence_id, values, index - 1),
            inputs=[*query_page_inputs, query_evidence_page_index], outputs=query_page_outputs,
        )
        query_evidence_page_next.click(
            lambda project_id, evidence_id, values, index: query_evidence_page_view(
                project_id, evidence_id, values, index + 1),
            inputs=[*query_page_inputs, query_evidence_page_index], outputs=query_page_outputs,
        )
        cleared = clear_question_button.click(
            lambda: ("", "", "", [], None, "", [], gr.Group(visible=False), None),  # [停用] query_context 的 {} 已移除
            outputs=[
                question,
                query_answer,
                query_summary,
                query_evidence_table,
                query_evidence_selector,
                query_evidence_detail,
                # query_context,  # [停用]
                query_evidence_state,
                query_evidence_group,
                query_graph_state,
            ],
        )

        # 換答案後更新原文頁面與知識圖譜。明確接在各流程之後：問答以 generator 串流輸出，
        # 用 gr.State 的 .change 不會觸發。
        def after_answer(project_id, evidence_id, values, graph_source):
            visible = graph_section_visible(graph_source)
            return (
                *query_evidence_page_view(project_id, evidence_id, values),
                gr.Column(visible=visible),
                render_query_graph(graph_source, values) if visible else "",
            )

        for answer_event in (ask_done, history_loaded, cleared):
            answer_event.then(
                after_answer,
                inputs=[query_project, query_evidence_selector, query_evidence_state, query_graph_state],
                outputs=[*query_page_outputs, query_graph_section, query_graph_html],
                show_progress="hidden",
            )
        automatic_project_refresh.click(
            lambda project_id: gr.Dropdown(choices=question_set_choices(project_id), value=None),
            inputs=automatic_project,
            outputs=automatic_question_set,
        )
        run_automatic_button.click(
            run_automatic_evaluation,
            inputs=[
                automatic_project,
                automatic_question_set,
                automatic_rerun_answers,
                automatic_only_failures,
            ],
            outputs=[
                automatic_result,
                automatic_summary,
                automatic_table,
                automatic_item_selector,
                automatic_items_state,
            ],
        ).then(
            automatic_evaluation_detail,
            inputs=[automatic_item_selector, automatic_items_state],
            outputs=automatic_item_json,
        )
        automatic_item_selector.input(
            automatic_evaluation_detail,
            inputs=[automatic_item_selector, automatic_items_state],
            outputs=automatic_item_json,
        )
        export_automatic_button.click(
            export_automatic_evaluation,
            inputs=[automatic_project, automatic_question_set],
            outputs=[automatic_result, automatic_json_export, automatic_csv_export],
        )
        sampling_project_refresh.click(
            sampling_section_choices,
            inputs=sampling_project,
            outputs=sampling_sections,
        )
        scan_sources_button.click(
            scan_source_samples,
            inputs=[
                sampling_project,
                sampling_sections,
                sampling_page_from,
                sampling_page_to,
                sampling_content_type,
                sampling_minimum_characters,
            ],
            outputs=[
                sampling_result,
                sampling_table,
                sampling_preview_selector,
                sampling_preview,
                sampling_values_state,
            ],
        )
        sample_sources_button.click(
            create_source_sample_batch,
            inputs=[
                sampling_project,
                sampling_sections,
                sampling_page_from,
                sampling_page_to,
                sampling_content_type,
                sampling_minimum_characters,
                sampling_count,
                sampling_seed,
            ],
            outputs=[
                sampling_result,
                sampling_table,
                sampling_preview_selector,
                sampling_preview,
                sampling_values_state,
                sampling_batch_state,
            ],
        )
        sampling_preview_selector.input(
            source_sample_detail,
            inputs=[sampling_preview_selector, sampling_values_state],
            outputs=sampling_preview,
        )
        export_samples_button.click(
            export_source_samples,
            inputs=[sampling_project, sampling_batch_state],
            outputs=[sampling_result, sampling_json_export, sampling_csv_export],
        )
        generate_questions_button.click(
            generate_questions,
            inputs=[
                sampling_project,
                sampling_batch_state,
                generation_count,
                generation_difficulty,
                generation_source_limit,
            ],
            outputs=[
                generation_result,
                generated_question_table,
                generated_question_selector,
                generated_question_editor,
                generated_answer_editor,
                generated_status,
                generated_evidence,
                generated_values_state,
                generation_batch_state,
            ],
        )
        generated_question_selector.input(
            generated_question_detail,
            inputs=[generated_question_selector, generated_values_state],
            outputs=[
                generated_question_editor,
                generated_answer_editor,
                generated_status,
                generated_evidence,
            ],
        )
        save_generated_question_button.click(
            update_generated_question,
            inputs=[
                sampling_project,
                generation_batch_state,
                generated_question_selector,
                generated_question_editor,
                generated_answer_editor,
                generated_status,
            ],
            outputs=[
                generation_result,
                generated_question_table,
                generated_question_selector,
                generated_values_state,
                generation_batch_state,
            ],
        )
        export_generated_questions_button.click(
            export_generated_question_set,
            inputs=[sampling_project, generation_batch_state],
            outputs=[generation_result, generated_question_export],
        )
        test_connection_button.click(
            test_connection,
            inputs=[api_base_url, api_key],
            outputs=[connection_result, connection_models, chat_model, embedding_model,
                     connection_reasoning_models, connection_embedding_models],
        )
        model_menu_inputs = [
            indexing_chat_model, query_chat_model, autoqa_generation_model, autoqa_answer_model,
            vision_model, autoqa_judge_model, experiment_judge_model,
        ]

        def refresh_model_menus(indexing, query, generation, answer, vision, autoqa_judges, experiment_judges):
            """Every model menu follows the saved list without a server restart."""
            return (
                chat_model_update(indexing), chat_model_update(query), chat_model_update(generation),
                chat_model_update(answer), vision_model_update(vision),
                judge_model_update(autoqa_judges), judge_model_update(experiment_judges),
            )

        save_connection_button.click(
            save_connection,
            inputs=[api_base_url, api_key, chat_model, embedding_model, connection_models,
                    connection_reasoning_models, connection_embedding_models],
            outputs=[connection_result, api_base_url, api_key, chat_model, embedding_model],
        ).then(connection_status, outputs=connection_state).then(
            refresh_model_menus, inputs=model_menu_inputs, outputs=model_menu_inputs,
        ).then(
            workspace_tab_states, inputs=active_project_id, outputs=workspace_lock_outputs,
        )
        def initial_model_menus():
            """Page-load menus: current saved list and defaults, not the values baked in at startup."""
            return (
                chat_model_update(), chat_model_update(), chat_model_update(), chat_model_update(),
                vision_model_update(), judge_model_update(autoqa_judge_model_state()[0]), judge_model_update(),
            )

        def connection_form_views():
            """Connection form as saved now; the build-time choices go stale once settings are saved."""
            models = chat_model_choices()
            embedding_models = list(connections.available_embedding_models())
            return (
                connections.get_api_key() or "",
                gr.update(choices=models, value=models),
                gr.update(choices=models, value=connections.get_chat_model()),
                gr.update(choices=embedding_models, value=connections.get_embedding_model()),
            )

        demo.load(initial_model_menus, outputs=model_menu_inputs, show_progress="hidden")
        demo.load(
            connection_form_views,
            outputs=[api_key, connection_models, chat_model, embedding_model],
            show_progress="hidden",
        )
        demo.load(workspace_tab_states, inputs=active_project_id, outputs=workspace_lock_outputs)
        # Dropdown choices are baked in when the UI is built; re-read projects on every page load
        # so projects deleted (or created) since the server started are reflected after a reload.
        demo.load(
            refresh_project_views,
            inputs=[selected_project, active_project_id],
            outputs=[project_table, selected_project, selected_project_details, active_project_id, active_project_banner],
            show_progress="hidden",
        )
        demo.load(
            refresh_autoqa_judge_model_selection,
            outputs=[autoqa_judge_model, autoqa_judge_selection_status],
            show_progress="hidden",
        )
        active_project_id.change(
            refresh_autoqa_judge_model_selection,
            outputs=[autoqa_judge_model, autoqa_judge_selection_status],
            show_progress="hidden",
        )
        # [停用] 3D 儀表板已停用，相關程式碼保留為註解；要恢復時取消註解即可（dashboard3d.py 模組本身未變動）
        # # 3D 儀表板的 HTML 可達數十 MB，開啟專案時不產生；切到「5 3D 儀表板」分頁才載入，
        # # 同一專案已載入過就不重複產生
        # active_project_id.change(
        #     lambda project_id: (dashboard_iframe(None, None) if not project_id else DASHBOARD_PENDING_HTML, None),
        #     inputs=active_project_id,
        #     outputs=[dashboard_view, dashboard_loaded_project],
        #     show_progress="hidden",
        # )
        # dashboard_tab.select(
        #     lambda project_id, loaded: (gr.update(), loaded) if project_id and project_id == loaded
        #     else (render_dashboard(project_id), project_id),
        #     inputs=[active_project_id, dashboard_loaded_project],
        #     outputs=[dashboard_view, dashboard_loaded_project],
        # )
        running_job_outputs = [
            preprocess_button, preprocess_stop_button,
            index_button, index_stop_button,
            autoqa_generate_button, autoqa_generate_stop_button,
            autoqa_answer_button, autoqa_answer_stop_button,
            autoqa_judge_button, autoqa_judge_stop_button,
            experiment_run_button, experiment_run_stop_button,
            experiment_evaluate_button, experiment_evaluate_stop_button,
            review_retry_vision_button, review_retry_vision_stop_button,
            page_list_button, page_list_stop_button,
            running_jobs_notice, running_jobs_timer,
        ]
        # A reloaded page reopens the project; jobs started before the reload show their stop
        # button, and the timer follows them until they end.
        for trigger in (active_project_id.change, running_jobs_timer.tick):
            trigger(
                running_job_views, inputs=active_project_id, outputs=running_job_outputs,
                concurrency_limit=None, show_progress="hidden",
            )
        demo.load(
            running_job_views, inputs=active_project_id, outputs=running_job_outputs, show_progress="hidden",
        ).then(**autoqa_section_views)
        # The selector may not change when the first question set is still being generated, so the
        # generate section is also re-checked whenever running jobs are re-checked.
        for trigger in (active_project_id.change, running_jobs_timer.tick):
            trigger(**autoqa_section_views, concurrency_limit=None)
        # [停用] 3D 儀表板已停用，相關程式碼保留為註解；要恢復時取消註解即可（dashboard3d.py 模組本身未變動）
        # dashboard_refresh_button.click(
        #     lambda project_id: (render_dashboard(project_id), project_id),
        #     inputs=active_project_id,
        #     outputs=[dashboard_view, dashboard_loaded_project],
        # )
    return demo


def review_matches(review: PageReview, review_filter: str | None) -> bool:
    return {
        "未檢查": not review.reviewed,
        "已修改": review.edited,
        "Vision": review.source == "vision",
        "文字層": review.source == "text",
        "Vision 失敗": review.source == "fallback",
        "空白／錯誤": review.source in {"empty", "error"},
    }.get(review_filter or "全部", True)


def document_row(document: DocumentInfo) -> list[str | int | None]:
    if document.preprocessed:
        preprocessed, indexed = "✅ 已完成", ("✅ 已建圖" if document.indexed else "⏳ 未建圖")
    elif document.status == "ERROR":
        preprocessed, indexed = "❌ 失敗", "—"
    else:
        preprocessed, indexed = "⏳ 未前處理", "—"
    return [
        document.filename,
        document.pages,
        document.size_bytes,
        preprocessed,
        indexed,
        document.status,
        document.empty_pages,
        document.error_pages,
        document.error,
    ]


def main() -> None:
    from .graph_query_worker import start_query_preload

    app = create_app()
    # Built after the UI, so the background imports do not race the UI's own imports.
    start_query_preload()
    app.queue(default_concurrency_limit=1).launch(
        js=f"() => {{ ({INDEXING_LOG_AUTOSCROLL_JS})(); ({GRAPH_EVIDENCE_JUMP_JS})(); }}", css=APP_CSS,
    )


if __name__ == "__main__":
    main()
