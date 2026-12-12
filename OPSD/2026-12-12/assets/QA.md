# 2026-12-12 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 15 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 255 段非数学内容。核对全部 162 处数学渲染，其中 14 处独立公式。详细记录见 math-manifest.json。
- 核实 16 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 4, 6, 9, 12 页的对应标题。
- Markdown SHA-256 为 2cbf517b82df7c1e66f360a442030a9138300e4df3a40a9eb4f5bdf9688a9857。
- PDF SHA-256 为 7dc7309799971cda45d3c9025b5b9117535e494939dbb98dcdca496dd71aca81。
