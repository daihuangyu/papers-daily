# 2026-12-22 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 16 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 296 段非数学内容。核对全部 193 处数学渲染，其中 12 处独立公式。详细记录见 math-manifest.json。
- 核实 15 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 4, 7, 10, 13 页的对应标题。
- Markdown SHA-256 为 e0d835ae9df318bd7236cafa2e6b62a49eed1f3ae886c129755697b5ff2a7288。
- PDF SHA-256 为 a6a1dfba372579f304e7b86ada89b674d41169bcd99a07d4984bbead12219ead。
