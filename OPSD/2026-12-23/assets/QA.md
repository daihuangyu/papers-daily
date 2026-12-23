# 2026-12-23 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 16 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 245 段非数学内容。核对全部 150 处数学渲染，其中 12 处独立公式。详细记录见 math-manifest.json。
- 核实 16 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 4, 7, 9, 12 页的对应标题。
- Markdown SHA-256 为 1140d75f9f99470c774a045bb7a243cc2d5e24980b4b8026e606153a908dcc1d。
- PDF SHA-256 为 c0750895c215edecf63aeddaf38f2fc4613ba46c7f9dda83cf0ed850616bdc1e。
