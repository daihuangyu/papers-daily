# 2026-12-19 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 13 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 200 段非数学内容。核对全部 102 处数学渲染，其中 8 处独立公式。详细记录见 math-manifest.json。
- 核实 15 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 4, 6, 9, 11 页的对应标题。
- Markdown SHA-256 为 d8fdda8ce3b20d5cfd7055f59b60a5a741a3e668f8df7a1510cbc001217b52ce。
- PDF SHA-256 为 14a647da2cb00b338a4ecc0b94cd1c92a0912ad46bdd4b8b07a87260afc18807。
