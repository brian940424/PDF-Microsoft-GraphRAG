# 查詢脈絡圖前端套件（F-82）

由 npm registry 取得的原始發行檔，未修改；皆為 MIT 授權。

| 檔案 | 套件 | 版本 |
| --- | --- | --- |
| `cytoscape.min.js` | cytoscape | 3.35.1 |
| `layout-base.js` | layout-base | 2.0.1 |
| `cose-base.js` | cose-base | 2.2.0 |
| `cytoscape-fcose.js` | cytoscape-fcose | 2.2.0 |

載入順序：cytoscape → layout-base → cose-base → cytoscape-fcose。由 `query_graph.py` 以 Gradio 靜態路徑提供，不依賴 CDN。
