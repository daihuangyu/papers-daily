# 2026-12-06 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 14 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 231 段非数学内容。核对全部 137 处数学渲染，其中 9 处独立公式。详细记录见 math-manifest.json。
- 核实 19 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 4, 7, 9, 12 页的对应标题。
- Markdown SHA-256 为 f4871738fcad705fd97bdca183c5c2f846fe1df4a9e3599e35b478ca9ee4dfe2。
- PDF SHA-256 为 b39cc23164c4fa373ee65b1db30ff137c09af2246f95e98c2bd1c919b2e0af69。
