# 2026-12-26 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 16 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 284 段非数学内容。核对全部 188 处数学渲染，其中 15 处独立公式。详细记录见 math-manifest.json。
- 核实 16 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 4, 7, 9, 12 页的对应标题。
- Markdown SHA-256 为 0a30ff2edf9015aa50285690d10bf627cf31e1c7c4c082211f723c5ab646159f。
- PDF SHA-256 为 992b2132b2ef4a7b22498a0ba5bdf3689db69861f1b4240673ea95625ef92c88。
