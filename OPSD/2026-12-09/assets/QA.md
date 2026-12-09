# 2026-12-09 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 17 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 306 段非数学内容。核对全部 177 处数学渲染，其中 15 处独立公式。详细记录见 math-manifest.json。
- 核实 21 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 4, 8, 11, 14 页的对应标题。
- Markdown SHA-256 为 6325dd83de61fc26627bdc91ee19080b1c9713bf54c5e6e9ae8b28bdf08a7dde。
- PDF SHA-256 为 63b1009fad782bea0771ae664fc963bf7ec1c081dcef6a3e194b7e6f5b3eb854。
