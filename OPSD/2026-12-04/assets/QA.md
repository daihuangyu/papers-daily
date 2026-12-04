# 2026-12-04 渲染与内容检查

- PDF 从本日完整 Markdown 生成，中文字体已嵌入并含 Unicode 映射。PDFium 渲染全部 17 页，检查中文、公式、代码、图表和页边界。
- 按 Markdown 比对 258 段文字、表格单元格和伪代码片段。公式清单与正文全部 162 处数学一致，其中 7 处独立公式。公式渲染见 math-manifest.json。
- 18 个原文图表裁图逐一核验，嵌入 PDF 中的像素与提交文件相符。图号、页码和裁剪信息见 SOURCES.md 和 manifest.json。
- 五篇速读均在 PDF 第一页，顺序跳往第 1, 4, 7, 10, 13 页的对应精读。链接页内目标和标题均已核对。
- Markdown SHA-256 为 b750b8b1a7a2f3add4cf301c0e77e150cfe69de4b8839320f1fb9ae4533d989c。
- PDF SHA-256 为 cf4320775df510f152ac5307390c942de3286890af98f54580e13fc961bb82bc。
