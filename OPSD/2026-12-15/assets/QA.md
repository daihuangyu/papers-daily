# 2026-12-15 渲染与内容检查

- PDF 从本期完整 Markdown 构建。PDFium 已逐页渲染 13 页，检查中文、正文、伪代码、公式、表格、图片和边界。中文字体内嵌并含 Unicode 映射。
- 比对 234 段非数学内容。核对全部 153 处数学渲染，其中 11 处独立公式。详细记录见 math-manifest.json。
- 核实 15 幅原图和原表裁图均嵌入 PDF，逐一比较像素。图号、页码和校验值见 SOURCES.md 与 manifest.json。
- 五个首屏速读链接已检查，依次跳至第 1, 3, 6, 8, 11 页的对应标题。
- Markdown SHA-256 为 ba2636722ca8a6070fe4443788362b855dac0c47f70d20f37759b036d6eceba9。
- PDF SHA-256 为 60fc3751d04dbc671c438780b25f6494d9ce2d353deba7ef257e69ea9c08c4b8。
