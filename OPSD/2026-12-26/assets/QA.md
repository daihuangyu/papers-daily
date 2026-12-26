# 2026-12-26 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 16 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 284 段非数学内容。核对全部 188 处数学渲染，其中 15 处独立公式。详细记录见 math-manifest.json。
- 核实 16 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 4, 7, 9, 12 页的对应标题。
- Markdown SHA-256 为 df35c1e266929eca6972e50a069ee4512072f3070e6a033045d3f15b7468d583。
- PDF SHA-256 为 3afc22b81cbc887d56a490e07b6e13abd0d2ee86e1d9cef0c1ba125ca19289fd。
