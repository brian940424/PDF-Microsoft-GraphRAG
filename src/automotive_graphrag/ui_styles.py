"""CSS shared by the admin console and the end-user portal."""

# 目前主題的按鈕圓角為 0，需明確指定才會顯示為圓角方形
BASE_CSS = """
.rounded-button {
    border-radius: 8px !important;
}
/* 外觀同 Accordion，但固定展開、不可收合 */
.static-section .label-wrap {
    cursor: default !important;
    pointer-events: none;
}
.static-section .label-wrap .icon {
    display: none;
}
/* 按鈕列與周圍元件保持距離 */
.button-row {
    background: var(--block-background-fill) !important;
    padding: var(--spacing-xl) var(--block-padding) !important;
    gap: var(--spacing-xl) !important;
}
/* 沒有訊息時不佔版面，避免上方留白 */
.collapse-when-empty:has(.md:empty),
.collapse-when-empty:has(.html-container > .prose:empty) {
    display: none !important;
}
.bold-title > .label-wrap span,
.bold-title > * > .label-wrap span {
    font-weight: 700 !important;
}
/* 證據全文與原文頁面兩欄等高（前台與後台問答測試共用，evidence_pages.py）：高度由右欄
   （一張直式 A4 頁面＋換頁列）決定，左欄不撐高（contain: size），全文過長時在框內捲動 */
.evidence-pane {
    align-items: stretch !important;
}
/* Gradio 也會把 elem_classes 加到元件內層，只選外框（.block）：contain: size 套到內層會讓全文高度變 0 */
.block.evidence-text {
    contain: size;
    overflow-y: auto;
}
/* 證據原文每行各成一段，段距縮小以免拉得太開 */
.block.evidence-text p {
    margin: 0 0 0.45em;
}
.block.evidence-text .md:empty::before {
    content: "選擇證據後，全文會顯示在這裡。";
    color: var(--body-text-color-subdued);
}
.block.evidence-page {
    aspect-ratio: 210 / 297;
    height: auto !important;
}
.block.evidence-page img {
    width: 100%;
    height: 100%;
    object-fit: contain;
}
.evidence-pager {
    align-items: center;
    flex-wrap: nowrap !important;
}
.evidence-pager > button {
    flex: 0 0 auto !important;
    min-width: 0 !important;
}
.block.evidence-page-indicator {
    flex: 1 1 auto !important;
    text-align: center;
}
"""
