# 2026-12-16 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 15 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 220 段非数学内容。核对全部 137 处数学渲染，其中 9 处独立公式。详细记录见 math-manifest.json。
- 核实 15 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 4, 7, 10, 12 页的对应标题。
- Markdown SHA-256 为 1943d59c9c5c406ac46651045ce102c84b9f019d90b14bf3cf9fd2201e51d13a。
- PDF SHA-256 为 3122f3d09a04c2295de39d65238bfaa6f8f5666f471844656c7dce377bbd8832。
