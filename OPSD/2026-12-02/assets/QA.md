# 2026-12-02 渲染与内容检查

- PDF 从本日完整 Markdown 生成，中文字体已嵌入并含 Unicode 映射。PDFium 渲染全部 18 页，检查中文、公式、代码、图表和页边界。
- 按 Markdown 比对 220 段文字、表格单元格和伪代码片段。公式清单与正文全部 122 处数学一致，其中 8 处独立公式。公式渲染见 math-manifest.json。
- 20 个原文图表裁图逐一核验，嵌入 PDF 中的像素与提交文件相符。图号、页码和裁剪信息见 SOURCES.md 和 manifest.json。
- 五篇速读均在 PDF 第一页，顺序跳往第 1, 4, 7, 11, 14 页的对应精读。链接页内目标和标题均已核对。
- Markdown SHA-256 为 69a3e62e5f39a267242b3cfc68b4acf7f5b9cecbd336edc4715a2556b52029e9。
- PDF SHA-256 为 64358be3afb14f00b322223efcf8d6715b1c80d62e73bd2aacd734318f9eb7c6。
