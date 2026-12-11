# 2026-12-11 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 16 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 305 段非数学内容。核对全部 180 处数学渲染，其中 13 处独立公式。详细记录见 math-manifest.json。
- 核实 17 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 4, 7, 9, 13 页的对应标题。
- Markdown SHA-256 为 7d15b5dfae2a6a9a391726fd67e9f2a11f0bddf0339e144edd59612c66008577。
- PDF SHA-256 为 44b73faed69bbfd4052a8b38bece3772259a9dff69fd3beacd54cb54c1e0dd06。
