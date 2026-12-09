# 2026-12-09 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 17 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 306 段非数学内容。核对全部 177 处数学渲染，其中 15 处独立公式。详细记录见 math-manifest.json。
- 核实 21 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 4, 8, 11, 14 页的对应标题。
- Markdown SHA-256 为 6b743df9051be94e84a0777b536a9b546df2de138cb1339d5e697fea74d497b5。
- PDF SHA-256 为 05a246b5ca83f5b0f7d17f4bddf70580cfc36ef6448e2d65384b9afb5994e41b。
