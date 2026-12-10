# 2026-12-10 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 16 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 327 段非数学内容。核对全部 197 处数学渲染，其中 17 处独立公式。详细记录见 math-manifest.json。
- 核实 18 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 4, 6, 9, 12 页的对应标题。
- Markdown SHA-256 为 d25ac98269e5d18f2f30db8810e4e272bfe0ebb00df95d1f2ef32a039d055a1f。
- PDF SHA-256 为 a253bea16d529199288149829deafd1ec2d2fcb91dd70789179376731669e343。
