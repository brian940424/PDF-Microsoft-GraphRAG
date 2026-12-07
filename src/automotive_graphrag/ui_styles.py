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
"""
