# 2026-12-31 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 14 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 204 段非数学内容。核对全部 115 处数学渲染，其中 8 处独立公式。详细记录见 math-manifest.json。
- 核实 16 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 3, 6, 8, 11 页的对应标题。
- Markdown SHA-256 为 5fa247ce0931785a6d56382e105df12ed6ae50b1b4d1d0d5a24d006cfa5748cc。
- PDF SHA-256 为 92515f8b13b691cb91423104396c4ee27e17d199315237eec309bb6c39b25b18。
