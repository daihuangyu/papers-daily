# 2027-01-01 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 15 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 231 段非数学内容。核对全部 168 处数学渲染，其中 11 处独立公式。详细记录见 math-manifest.json。
- 核实 14 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 4, 7, 10, 12 页的对应标题。
- Markdown SHA-256 为 dd6dc712f0cac712d2326b2c593bb5e2d826ab320e11af43dbeaf4527b346e52。
- PDF SHA-256 为 f7158906874cf1441223994a54bc24bd4ec681068d4923899122237e2cac99d1。
