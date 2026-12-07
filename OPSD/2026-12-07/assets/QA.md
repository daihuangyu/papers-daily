# 2026-12-07 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 14 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 236 段非数学内容。核对全部 147 处数学渲染，其中 10 处独立公式。详细记录见 math-manifest.json。
- 核实 21 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 4, 6, 9, 11 页的对应标题。
- Markdown SHA-256 为 1af6de1fbe60a057d02075e103ce1b8c2349918ccff0a87fd5e0b2180a0e8c2c。
- PDF SHA-256 为 a729a04c5dffc4cbdff6af631c44a370f7f76d1b8e8fa2e060d4f4e77aeee40a。
