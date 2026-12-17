# 2026-12-17 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 15 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 252 段非数学内容。核对全部 150 处数学渲染，其中 12 处独立公式。详细记录见 math-manifest.json。
- 核实 16 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 4, 7, 10, 12 页的对应标题。
- Markdown SHA-256 为 0e032c3844d58cfeb7e15cc19223dccc70e26e814973645f19da1727d42fa1e8。
- PDF SHA-256 为 c26f32b54ff143108d29ba047d428f94440d3cfd8cefa850aafe453527c94a8d。
