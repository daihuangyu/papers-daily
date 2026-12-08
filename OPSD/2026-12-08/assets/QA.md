# 2026-12-08 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 17 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 316 段非数学内容。核对全部 176 处数学渲染，其中 17 处独立公式。详细记录见 math-manifest.json。
- 核实 20 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 4, 8, 10, 13 页的对应标题。
- Markdown SHA-256 为 0415af84a6b0de430cb827bc9cd7f5d1efb1ffc487ee7c2f6692422b60a9faf4。
- PDF SHA-256 为 6280f29d2aaed426d80753beb3b4aa3293bc3b29353d7657ed85e3c7e5a76077。
