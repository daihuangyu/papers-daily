# 2026-12-25 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 14 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 201 段非数学内容。核对全部 109 处数学渲染，其中 10 处独立公式。详细记录见 math-manifest.json。
- 核实 15 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 4, 6, 9, 11 页的对应标题。
- Markdown SHA-256 为 e87c6e053981a2e7d4ed09256477d476c769feaa6984258f47564e908744a68d。
- PDF SHA-256 为 f9e33b3bc654f8cce6ded2becc4e7a802eebc5b066a023fbe6f14573a915e0f7。
