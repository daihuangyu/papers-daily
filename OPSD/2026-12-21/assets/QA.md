# 2026-12-21 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 17 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 362 段非数学内容。核对全部 251 处数学渲染，其中 14 处独立公式。详细记录见 math-manifest.json。
- 核实 16 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 4, 7, 11, 14 页的对应标题。
- Markdown SHA-256 为 a65a0314058b8488ab9d393f61bf942cb67afd4fd0f5c8ce9d7ca54ed2365420。
- PDF SHA-256 为 a5568f87794c0f3965bf8986259fd6aea8225bda45ebc02172bb71059c201366。
