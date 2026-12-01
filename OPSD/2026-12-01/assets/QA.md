# 2026-12-01 渲染与内容检查

- PDF 从本日完整 Markdown 生成，中文字体已嵌入并含 Unicode 映射。PDFium 渲染全部 19 页，检查中文、公式、代码、图表和页边界。
- 按 Markdown 比对 244 段文字、表格单元格和伪代码片段。公式清单与正文全部 136 处数学一致，其中 11 处独立公式。公式渲染见 math-manifest.json。
- 20 个原文图表裁图逐一核验，嵌入 PDF 中的像素与提交文件相符。图号、页码和裁剪信息见 SOURCES.md 和 manifest.json。
- 五篇速读均在 PDF 第一页，顺序跳往第 1, 4, 8, 12, 15 页的对应精读。链接页内目标和标题均已核对。
- Markdown SHA-256 为 c8b6e724c30e741019320787691bc0eafa39f81b7fbc8dcad0917e99da7c537e。
- PDF SHA-256 为 b5d890ba1864686f7e31d4c5c32c577874b637d8343b1e1e77d9c11e8ae459df。
