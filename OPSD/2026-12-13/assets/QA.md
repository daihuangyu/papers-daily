# 2026-12-13 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 15 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 241 段非数学内容。核对全部 149 处数学渲染，其中 12 处独立公式。详细记录见 math-manifest.json。
- 核实 17 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 4, 6, 9, 12 页的对应标题。
- Markdown SHA-256 为 4b325a4be8a1180f5fae3bfbfe8e98b1bc35694d4c13dd67b8b2ace97819850e。
- PDF SHA-256 为 ced7b9014b6a07e51f80cb0368b9b0e6b850a810b166d385890fb57b36b8339d。
