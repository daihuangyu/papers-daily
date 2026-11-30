# 2026-11-30 渲染与内容检查

- PDF 从本日完整 Markdown 生成，中文字体已嵌入并含 Unicode 映射。PDFium 渲染全部 20 页，检查中文、公式、代码、图表和页边界。
- 按 Markdown 比对 285 段文字、表格单元格和伪代码片段。公式清单与正文全部 177 处数学一致，其中 12 处独立公式。公式渲染见 math-manifest.json。
- 19 个原文图表裁图逐一核验，嵌入 PDF 中的像素与提交文件相符。图号、页码和裁剪信息见 SOURCES.md 和 manifest.json。
- 五篇速读均在 PDF 第一页，顺序跳往第 1, 5, 8, 12, 16 页的对应精读。链接页内目标和标题均已核对。
- Markdown SHA-256 为 749fd3153d75971808d7161b69f9d475bd88a1837957c0db01f972fc516801e0。
- PDF SHA-256 为 b8672dae08b07b999a4fce2d9bd7ec9af60c64635e1199dca0418afa1bdee7a2。
