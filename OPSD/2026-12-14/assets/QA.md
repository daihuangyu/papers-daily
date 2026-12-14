# 2026-12-14 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 14 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 204 段非数学内容。核对全部 122 处数学渲染，其中 11 处独立公式。详细记录见 math-manifest.json。
- 核实 15 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 4, 6, 9, 11 页的对应标题。
- Markdown SHA-256 为 73915665e5dcc2d3e981f5375642286032d48fa49019213cf8c4167182e6fd9b。
- PDF SHA-256 为 b76cf2157645b63c810dd5903ea7daa4ce77ed56f291af8d77a599ffffc6d80b。
