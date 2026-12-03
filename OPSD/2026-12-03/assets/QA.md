# 2026-12-03 渲染与内容检查

- PDF 从本日完整 Markdown 生成，中文字体已嵌入并含 Unicode 映射。PDFium 渲染全部 15 页，检查中文、公式、代码、图表和页边界。
- 按 Markdown 比对 314 段文字、表格单元格和伪代码片段。公式清单与正文全部 213 处数学一致，其中 9 处独立公式。公式渲染见 math-manifest.json。
- 14 个原文图表裁图逐一核验，嵌入 PDF 中的像素与提交文件相符。图号、页码和裁剪信息见 SOURCES.md 和 manifest.json。
- 五篇速读均在 PDF 第一页，顺序跳往第 1, 5, 7, 9, 12 页的对应精读。链接页内目标和标题均已核对。
- Markdown SHA-256 为 65a103e1f0428899d54591ced2c5e927482161ac03b0f8c8357a15a4af401032。
- PDF SHA-256 为 c70e07ac8e5498b1e0d2ca237fd5e59da3ccd52f438dfdde591f8b58ff60bc8e。
