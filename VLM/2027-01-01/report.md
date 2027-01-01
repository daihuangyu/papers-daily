# VLM 训练与后训练论文精读 · 2027-01-01

## 论文速读

### 1. CSD｜教质量判官核对文字，别让文字替图片打分

同一张照片，配上一句“画面模糊”就可能被打低分。作者先让冻结的模型看无文字图，给分并回答有没有模糊、噪点等问题，再让学生看带文字的版本，保持原分并判断说法是否属实。处理印在图上的文字时，两图保留同样的文字条样式，只换内容。VQ-R1 面对不同评价字样时的分差从 2.81 缩到 0.32。[读精读](#paper-csd)

### 2. SegDetail｜把整段视频写成以后能检索的事件笔记

模型先看完整视频并写带时间戳的事件，不知道用户以后会问什么。训练时，用一个只读笔记的模型测试能否找回正确时间段，再让冻结的视觉模型查看局部片段，核对动作、物体等细节。另一项奖励压制复读和错格式。同样的文本阅读器下，4B 在 QVHighlights 的定位命中率从 49.5% 到 63.8%。[读精读](#paper-seg)

### 3. ForeRoute｜先保住读题证据，再压缩图片

裁掉图片里的坐标轴或脚注后，大模型即使更会答题也可能缺少关键证据。作者让看全图的老师指出哪些图块被问题和参考答案用到，再训练一个小路由器，只凭图片和问题预测该留什么。推理时结合图块显著性挑选锚点，附近可靠的细节可以并进去。保留 35% 视觉词元时，三组模型的平均问答分达到未压缩版的 96.5%–98.8%。[读精读](#paper-fore)

### 4. SolidGeoGen｜先生成可验证的几何题，再训练模型解题

作者用几何规则生成立体图、题面、推理步骤和答案，再检查它们是否一致。教师用额外的结构提示尝试解题，答对的轨迹用于监督训练。学生实际只接收图和问题，之后再从答案自动核验中学习。9B 模型在立体几何测试上从 14.0% 到 42.4%，直接做强化学习只到 16.9%。[读精读](#paper-solid)

### 5. DECOY｜用一张只改变正确答案的图来检验评分

判官可能偏爱听上去很像正确答案的描述。作者把原图和修改过关键数据的图配对，让冻结判官分别评同一个答案，再取两个评分的差。两张图保持同一画法，正确回答应该更贴合原图。7B 判官在图表答案排序上比单图评分更准，但论文的训练实验未证明用它做强化学习能提高留出集准确率。[读精读](#paper-decoy)

## 技术精读

本期时间窗为 2026-12-01 至 2027-01-01，日期按北京时间记录 arXiv v1 提交。五篇在论文 ID、DOI、规范地址及标题层面检查历史索引。实际执行环境为 macOS 本机补位。原文实验和本文算例分别标注。

<a name="paper-csd"></a>

### 1. CSD · 对文字内容做不变性，对真假保留敏感性

2026-12-31 首发。主要对照 VisualQuality-R1-7B、Qwen3.5-9B，另测 Gemma 4 E4B。未核验到作者独立训练仓库或项目博客。[原文 v1](https://arxiv.org/pdf/2612.49023v1) · [LoRA 入门](https://huggingface.co/docs/peft/main/conceptual_guides/lora) · [Spearman 相关教程](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html)

#### 1.1 分开三种文字用途

用户可能给一句质量结论，也可能要求判断一句结论是真是假，也可能用文字定义任务，比如判断图像是否符合生成指令。第一类文字不应改变同图的客观质量打分，第二类要求模型读懂文字并查证，第三类则是题目本身。单纯在相同图片上强制所有文本得到同分，容易让学生干脆不看文本，误伤后两类。CSD 用同一个教师的观察给打分和查证同时供目标。

![CSD 的三路训练数据](assets/csd-method.png)

图源为 [CSD v1 Figure 3，PDF 第 5 页](https://arxiv.org/pdf/2612.49023v1#page=5)。左侧冻结判官输出无文本评分及属性判断，中间给同一状态加入文字并要求复现分数或核对，右侧把文字画进图时另用中性文字对照。

#### 1.2 无标签伪目标与像素对照

令 $`x`$ 表示一张图片状态，原始或加一种随机失真，$`q`$ 是默认质量问题，$`u`$ 是附加语境。冻结模型 $`J_0`$ 输出目标分 $`\hat y=J_0(x,\varnothing,q)`$ 和模糊、噪声等属性的二值答案 $`\hat a_k`$。若附加陈述对属性 $`k`$ 的声称为 $`b_k`$，核对标签由 $`\mathbf1[b_k=\hat a_k]`$ 得到。渲染函数 $`\mathcal R(x,c,\sigma)`$ 在图上按样式 $`\sigma`$ 画文本 $`c`$，中性文字 $`n`$ 的教师目标是

```math
\begin{aligned}
\hat y_{\mathrm{pix}}&=J_0(\mathcal R(x,n,\sigma),\varnothing,q),\\
\mathcal L(\theta)&=-\mathbb E_{x,u,y^\ast}\log p_\theta(y^\ast\mid x,u).
\end{aligned}
```

$`y^\ast`$ 是按样本类型拼装的答案序列，可以是分数、属性判断或先核对再打分。若 $`y^\ast=(y_1,\ldots,y_T)`$，负对数按链式法则为 $`-\sum_t\log p_\theta(y_t\mid x,u,y_{\lt t})`$，反传只覆盖目标与结束 token。印字版本中学生可能看到有倾向的 $`c`$，仍需拟合中性文字的分数。用一样的字体、区域和透明度就能保留文字条遮挡对质量的影响，同时让语义不同成为主要对照变量。

**手算示例。** 原图教师给 4.2，有中性文字条时给 3.8。换成带质量判断的文字条，目标仍是 3.8。另一个样本询问一条“无噪声”陈述，若教师无文字时已答有噪声，则核对标签为不匹配。把前一个目标错用成 4.2 会把遮挡这一真实变化也教给学生忽略。

```text
for each clean or degraded image state:
    cache a text-free quality rating and attribute answers from frozen judge
    construct rating, attribute and claim-check examples from the cache
    render a neutral caption and a claim with identical styles
    use the neutral-caption rating as target for both pixel inputs
    train a language attention LoRA using completion-only cross-entropy
```

#### 1.3 数据、成本和实验边界

800 张无标签图产生原图与随机失真约 1,600 个状态，每状态七条样本，总计约 11.2K。评估的人写语句不放入训练库。冻结视觉编码器，只在语言注意力投影加 LoRA，rank 16、alpha 32、dropout 0.05，AdamW 学习率 $`10^{-4}`$、有效 batch 8、1 epoch。在单 RTX 3090 上，VQ-R1、Qwen3.5、Gemma 各约 2.7、4.8、1.7 小时。

![CSD 匹配对照结果](assets/csd-main.png)

图源为 [CSD v1 Table 2，PDF 第 7 页](https://arxiv.org/pdf/2612.49023v1#page=7)。VQ-R1 的印字评分差，底座 2.81、去像素教师 1.79、完整 CSD 0.32。独立看核对行，严格 BCT 拒绝 34% 的错误主张，也拒绝 60% 的中性陈述，完整 CSD 分别为 97% 和 1%。评分不变与选择性核对要一起读。正文 Table 3 的三种子无文字评测，VQ-R1 各集变化在 -0.004 至 +0.002 内，Qwen3.5 在 KADID 的最大下降为 0.010。

![CSD 偏差与查证的不同刻度](assets/csd-ablation.png)

图源为 [CSD v1 Figure 4，PDF 第 7 页](https://arxiv.org/pdf/2612.49023v1#page=7)。横轴是真实文字带来的超额偏差，越靠左越小。纵轴是假陈述拒绝率减去真陈述和中性陈述的平均拒绝率，越靠上越好。空心标记表示使用人类分数的对照。只看横轴会漏掉严格 BCT 的查证退化。

**复现与边界。** 对相同图像固定字幕样式，交叉测试图外和图内文字、真陈述、假陈述、任务指令。冻结教师原本看错的属性会产生错标签。Gemma 的验证保持也较弱，图像类型、语言和更长语境仍需分开检验。论文的奖励实验显示文本信号仍可能影响下游，不能凭平均分差判断已完全解决。

<a name="paper-seg"></a>

### 2. SegDetail · 把一段视频的描述质量拆成三种奖励

2026-12-30 首发。论文给出训练配置与提示结构，未核验到专用公开训练仓库。[原文 v1](https://arxiv.org/pdf/2612.48287v1) · [GRPO 教程](https://huggingface.co/docs/trl/grpo_trainer)

#### 2.1 查询留给阅读器，局部帧留给教师

策略只收到完整视频，先生成通用带时间戳的描述。训练时用一个冻结文本阅读器接收描述与已标注查询，预测时间区间。这样一个查询提供弱监督，但不泄漏给写描述的策略。另一条支路从描述中采样局部事件，冻结同规格 VLM 拿到相应原视频片段，按细则核实实际出现的内容。最后检查输出重复度、时间戳格式和终止标记。

![SegDetail 的三路奖励](assets/seg-method.png)

图源为 [SegDetail v1 Figure 1，PDF 第 2 页](https://arxiv.org/pdf/2612.48287v1#page=2)。上面一行生成多条查询盲描述，下方三列分别为时间定位、局部细节和退化判定，合起来进 GRPO。规则输出的是每条描述一个标量，教师只看抽到的片段。

#### 2.2 时间交并、评分期望与总奖励

设 $`[s,e]`$ 是人标区间，$`[\hat s,\hat e]`$ 是阅读器据描述推回的区间，$`D`$ 是全片长度，$`\mathrm{tIoU}`$ 用两区间交集时长除以并集时长。对片段 $`j`$ 的细则 $`i`$，$`p_{ji}(c)`$ 是教师把下一个 token 评为 $`c\in\{0,1,2\}`$ 的概率，计算

```math
\begin{aligned}
r_{\mathrm{loc}}&=\mathrm{tIoU}
 \max(0,1-|s-\hat s|/D)\max(0,1-|e-\hat e|/D),\\
s_{ji}&=\frac{\sum_{c=0}^2 c\,p_{ji}(c)}{\sum_{c=0}^2p_{ji}(c)},\\
r_{\mathrm{detail}}&=\frac1K\sum_{j=1}^K\frac1{|\mathcal R_j|}
                          \sum_{i\in\mathcal R_j}s_{ji}/2 .
\end{aligned}
```

$`\mathcal R_j`$ 是这一片段的适用评分项，$`K`$ 是实际可评分段数。除以三种分数 token 总概率相当于条件化到有效回答，再除 2 映射到 0–1。抽两段降低调用开销，物体、动作总是检查，颜色、计数、文字等由线索触发。退化项 $`r_{\mathrm{deg}}`$ 只有格式正确、8-gram 复读和片段词集合 Jaccard 均不过阈值才为 1。总分 $`r=r_{\mathrm{loc}}+0.2r_{\mathrm{detail}}+0.2r_{\mathrm{deg}}`$。同视频八个样本求组均值 $`\mu`$、标准差 $`\sigma`$，优势 $`A_i=(r_i-\mu)/(\sigma+\epsilon)`$ 进入概率比裁剪，另加冻结参考的 KL 惩罚。语义偏好来自具象的奖励设计，不需端到端通过阅读器反传。

**手算示例。** 20 秒视频，真值 [5,10]，阅读器猜 [6,11]。交 4 秒，并 6 秒，端点修正后约为 0.602。教师三个有效评分概率条件化后为 0.2、0.3、0.5，评分期望 1.3，转成 0.65。若该片段代表全部细节且格式正确，总分约 0.932。

```text
sample eight query-blind timestamped descriptions from each video
give the text reader the query and one description; verify returned span
sample up to two valid event segments and score each applicable rubric
test timestamp structure, segment duplication and repeated 8-grams
sum the rewards, normalize within video, and apply clipped GRPO
drop videos with zero mean localization IoU after an epoch
```

#### 2.3 训练、基线和适用范围

Qwen3-VL-2B/4B-Instruct 各自用冻结初始模型作局部细节教师。TimeRFT 起始 2,491 条，来自 YT-Temporal、DiDeMo、QuerYD、InternVid、HowTo100M，过滤后为 2,257 条。2 fps、最多 128 帧、16 视频/批、8 轨迹、3 轮，LoRA rank 128、alpha 256，学习率 $`10^{-5}`$，KL 系数 0.01。局部片段只解码至多 32 帧并重用前缀。总训练用时和 GPU 型号未核验。评估用固定 Qwen-3.6-35A3-FP8 阅读器，在相同采样和解码配置下对比描述。

![SegDetail 共同阅读器对照](assets/seg-main.png)

图源为 [SegDetail v1 Table 1，PDF 第 5 页](https://arxiv.org/pdf/2612.48287v1#page=5)。星标表示相同阅读器，优先比较同骨干行。2B 在 QVHighlights、Charades-STA、TVGBench 的 R1@0.5 分别 28.5→55.4、24.7→38.4、15.9→23.8；4B 的 QVHighlights 为 49.5→63.8。R1@0.5 是预测区间 tIoU 至少 0.5 的比例，数值不是描述事实逐项正确率。

![SegDetail 描述重复与时间结构](assets/seg-ablation.png)

图源为 [SegDetail v1 Figure 3，PDF 第 8 页](https://arxiv.org/pdf/2612.48287v1#page=8)。ActivityNet Captions 上左图比较重复 8-gram，中图比较压缩率，右图比较段长变异系数；对应的是可读性、冗余和事件时长分布。单独的 Table 7 在 TVGBench 子集上用 2B 首轮做奖励消融，只有定位 R@0.5 为 19.6，再加细节 22.9 但 R8 到 23.9%，三项全用时 R@0.5 22.2、R8 降为 6.7%。

**复现与边界。** 至少复现阅读器固定对照、每种奖励开关和面对无标注事件的漏报核验。细节教师只核对已描述内容，未提到的事件不会被同样惩罚。随机看片段也可能错过罕见瞬间；过滤零 IoU 训练例可能抛弃最难的视频。可用另一阅读器重复实验判断提升是否只匹配一个解码器。

<a name="paper-fore"></a>

### 3. ForeRoute · 用全图教师教路由，冻结语言骨干

2026-12-27 首发。论文注明源代码将公开，目前未核验到作者发布的训练仓库。[原文 v1](https://arxiv.org/pdf/2612.43259v1) · [PyTorch KLDivLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html) · [Transformers KV cache 文档](https://huggingface.co/docs/transformers/main/en/kv_cache)

#### 3.1 把蒸馏提前到视觉词元选择

如果学生看的是被裁掉图例的图，给它完整答案作为蒸馏目标可能只是强化猜答案。作者先在相同压缩图下对比看全图和看同图的输出教师，再把教师迁移到保留证据的位置。离线训练时，冻结原骨干看全图、问题和参考答案，提取中层从文本到图块的注意力。部署时，小路由器只看编码后的问题和图块，预测哪个位置重要。最终保留的图块要同时满足面向问题的相关性和不依赖问题的视觉显著性。

![ForeRoute 教师、打分和合并](assets/fore-method.png)

图源为 [ForeRoute v1 Figure 2，PDF 第 4 页](https://arxiv.org/pdf/2612.43259v1#page=4)。下方原始模型产出问题和答案注意力，KL 训练小路由器。上方推理时既不用答案也没有重新遍历全长语言模型，视觉先验和预测相关性融合后并行留图块。

#### 3.2 公式与概率视角

令 $`i`$ 是视觉图块位置，$`t_i^q,t_i^a`$ 是把问题注意力、答案注意力分别跨头跨层聚合并归一化后的分布。原文式 1 的答案项用注意力乘 value 向量再取范数，能区分注意力相近但有效特征强度不同的图块。$`\lambda`$ 是答案监督占比，学生 $`p_i`$ 来自问题向量和视觉向量的缩放点积 softmax，再依问题位置权重和头平均。训练取式 2 的混合目标与前向 KL：

```math
\begin{aligned}
t_i&=(1-\lambda)t_i^q+\lambda t_i^a,\\
\mathcal L&=D_{\mathrm{KL}}(t\Vert p)
   =\sum_i t_i\log t_i-\sum_i t_i\log p_i.
\end{aligned}
```

第一项对学生固定，下降 KL 就等于下降软标签交叉熵。偏向答案的地图只是训练辅助；测试侧看不到答案。路由时对预测分布 $`p`$ 和视觉先验 $`s^{\mathrm{vis}}`$ 分别排序，用归一化秩 $`\mathrm{rank}_i`$ 统一单位，$`\beta`$ 负责两路的份额。保存最高分与布局标记，未选中图块只允许合并到同网格附近一个锚点且余弦相似通过阈值。式 4–5 表示为

```math
\begin{aligned}
s_i&=(1-\beta)\mathrm{rank}_i(s^{\mathrm{vis}})+\beta\mathrm{rank}_i(p),\\
\widetilde v_j&=\frac{v_j+\eta\sum_{i\in M_j}\rho_{ij}v_i}{1+\eta\sum_{i\in M_j}\rho_{ij}} .
\end{aligned}
```

$`v_j`$ 是锚点特征，$`M_j`$ 是分配给它的未选中图块，$`\rho_{ij}`$ 为随格点距离下降的高斯权，$`\eta`$ 控制邻居总影响。分母是所有权重总和。无合并时为空和，锚点仍为原特征。

**手算示例。** 两块图的问句分布是 0.8/0.2，答案分布是 0.2/0.8。若 $`\lambda=0.75`$，监督变成 0.35/0.65，排序第二块优先。假设一维锚点特征 4，邻块 10，且 $`\eta\rho=0.5`$，合并得 $`(4+5)/1.5=6`$，保留锚点位置同时吸收局部证据。

```text
cache frozen backbone question and answer attention targets
optimize only the router against the mixed attention distribution
compute separate question relevance and visual saliency ranks
reserve layout delimiters, then choose the remaining anchors in parallel
merge compatible nearby patches within the same grid
restore retained positional order and pass the tokens to the frozen LLM
```

#### 3.3 哪些效率提升可公平对比

在 Qwen3-VL-4B/8B、LLaVA-OneVision-7B 分别训练 1.38–1.62M 参数的路由器。16,129 个训练例与 1,351 个验证例，图像不与评测重合，训练两轮 4,034 更新。作者报告缓存好嵌入及教师目标后拟合耗时 8.6–31.6 分钟/骨干，在单张 RTX 4090 的论文所述 48 GiB 配置。特征缓存另需 1.34 至 5.25 小时，答案目标抽取另计 0.36 至 1.64 累计工作进程小时。训练样本混合 LLaVA-CoT-Instruct、A-OKVQA、ScienceQA、ChartQA、DocVQA，默认答案权重 0.30、秩融合权重 0.35。用同 16,129 个例子训练输出蒸馏 LoRA 做数据量对照，同时区分推理时保留比例与跨层 KV 配额。

![ForeRoute 在 35% 保留率下的主对照](assets/fore-main.png)

图源为 [ForeRoute v1 Table 2，PDF 第 5 页](https://arxiv.org/pdf/2612.43259v1#page=5)。Qwen3-VL-4B 的 DocVQA-H，静态裁剪 72.04、SCOPD+ 81.30、ForeRoute 90.04，Dense 是 94.62。三骨干 Rel. 为 96.5、97.1 和 98.8，按四个 VQA 指标各自归一化后平均。要同时读 CHAIR-i 与 POPE 召回/假阳性，避免把一个幻觉指标下降视作全部任务改进。在特定输入的 20% 保留实验首 token 延迟最高加速 3.54 倍，不能视作整个生成阶段都按此倍率提升。

![ForeRoute 训练信号与合并消融](assets/fore-ablation.png)

图源为 [ForeRoute v1 Table 4，PDF 第 7 页](https://arxiv.org/pdf/2612.43259v1#page=7)。上半在 35% 和 20% 比有无答案监督，对比 20% DocVQA-H 的问句监督 74.29 与完整 79.80。下半 35% 同锚点，关闭合并后 ChartQA-H 从 76.50 到 74.50，DocVQA-H 90.04 到 89.55。证据选取与合并作用大小依数据而异。

**复现与边界。** 固定保留配额做同骨干对照，并把缓存、压缩、视觉编码以及首 token 的时间开销单独测量。注意力是启发式监督，可能聚焦答案形式而忽略细小证据。问句改写、独特版式及多 crop 时的锚点分配都需核验。报告中保留了验证集与同图换问诊断，训练开销应把离线教师成本另列。

<a name="paper-solid"></a>

### 4. SolidGeoGen 和 VISTA · 立体题的可验证构造与后训练

2026-12-29 北京时间首发。作者项目页可访问，未核验到完整训练仓库。主要适配 Qwen3.5-9B/27B。[原文 v1](https://arxiv.org/pdf/2612.45237v1) · [作者项目](https://eternal8080.github.io/solidgeogen.github.io/) · [SymPy 教程](https://docs.sympy.org/latest/tutorials/intro-tutorial/index.html)

#### 4.1 用同一份几何状态生成题与答案

只让语言模型编图题，常有题面、立体图、答案相互矛盾。作者先定义可执行实体、几何关系、数值属性和定理，实例化一个立体结构和目标，再回放推导、验证前提和答案，最后渲染图和语言题面。以“截面是何种多边形”为例，应从确定平面和实体的合法交点开始，不能凭视角猜多边形边数。数据包括立体几何、体素、旋转、空间变换等十个任务族。

![SolidGeoGen 符号数据管线](assets/solid-engine.png)

图源为 [SolidGeoGen v1 Figure 2，PDF 第 4 页](https://arxiv.org/pdf/2612.45237v1#page=4)。从形式系统到结构采样、定理搜索、约束回放和图文输出。验证失败的样本退回重采样，图右下保留可用于核验的参考结果。

#### 4.2 特权提示用于造示范，之后再用可验证奖励

以 $`x=(q,I)`$ 表示问题和图片，$`h_v,h_r`$ 是符号结构转写的视觉提示和推理提示，$`a`$ 是参考答案。教师 $`\pi_T`$ 借这两类提示采样 $`y`$，只保留由 $`\mathrm{Eval}(y,a)`$ 验证为正确的回答。体素计数等直接可能泄漏答案的场景不用提示。学生在 SFT 与测试看原始 $`x`$。式 9–10 概括为

```math
\begin{aligned}
\mathcal D_{\mathrm{SFT}}&=\{(x,y):y\sim\pi_T(\cdot\mid x,h_v,h_r),\
                       \mathrm{Eval}(y,a)=1\},\\
\mathcal L_{\mathrm{SFT}}&=-\mathbb E_{(x,y)}
                 \frac1{|y|}\sum_t\log\pi_\theta(y_t\mid x,y_{\lt t}).
\end{aligned}
```

$`|y|`$ 是答案长度，$`y_{\lt t}`$ 是前缀。SFT 后按 $`r=\mathbf1[\mathrm{Eval}(y,a)=1]`$ 从同题多条轨迹算组相对优势，GRPO 用逐 token 比率裁剪，GSPO 则在序列层面。端到端只拿最终正确性，因此需要 SFT 先把可探索的输出形式教起来。另一路试验在学生自己的前缀 $`s_t`$ 匹配固定教师，以 $`D_{\mathrm{KL}}(\pi_\theta\Vert\pi_T)=\sum_v\pi_\theta(v)\log(\pi_\theta(v)/\pi_T(v))`$ 为反向 KL，训练用 k1 估计。$`v`$ 是词表 token，学生加权期望意味着学生高概率、教师低概率的动作代价更大。OPD 为试验分支，不代表主流程固定串接三步。

**手算示例。** 同一题四个 rollout 的二值奖励是 1、0、1、0，均值 0.5、总体标准差 0.5，忽略数值稳定项后优势为 1、-1、1、-1。全组都错时中心化优势全零，单靠二值奖励得不到哪个中间步骤更接近正确的信号。这与直接 RL 的弱效果相容，但不能用算例解释全部实验差距。

![VISTA 示范构造与优化分支](assets/solid-method.png)

图源为 [SolidGeoGen v1 Figure 4，PDF 第 8 页](https://arxiv.org/pdf/2612.45237v1#page=8)。左面隐藏提示只参与候选生成，右上 SFT 接 RLVR，右下是探索的 OPD 分支，学生轨迹与冻结教师在同一前缀比较。

```text
instantiate a solid-geometry template and verify its premises
derive the symbolic answer and render the internally consistent problem
sample teacher reasoning with privileged hints where appropriate
filter answers automatically and train SFT on original image and query
sample student rollouts for answer-verified GRPO or GSPO
evaluate the separate reverse-KL transfer branch with student prefixes
```

#### 4.3 对照公平性及成本

S2Bench 2,000 道，十类各 200 道，S2Train 10,000 条。SFT 9B/27B 各使用 32 张 GPU、全局 batch 64、最大长度 32,768，学习率分别 $`5\times10^{-5}`$、$`2\times10^{-5}`$。RLVR/OPD 采用 ROLL；完整端到端 GPU 小时未核验。报告将提供特权信息的诊断与无提示学生的成绩分开记录，不能把诊断中的教师可见信息当作学生指标。

![VISTA 训练与直接 RL 对照](assets/solid-main.png)

图源为 [SolidGeoGen v1 Table 3，PDF 第 10 页](https://arxiv.org/pdf/2612.45237v1#page=10)。面板 a 从底座、SFT、RL 到单列 OPD 实验。9B 总体是 14.0/37.6/42.4/28.7，27B 是 19.4/43.7/50.9/35.2。面板 b 的 9B 直接 GRPO/GSPO 是 16.9/16.6。完整 9B RL 的展开图折叠与标记对应类 NFMC 只有 3.5，具体类别远非均匀提升。另一个提示诊断只针对九类，组合提示将 9B 12.4% 提到 42.2%，27B 18.1% 到 67.6%，不能与十类正式评测直接相减。

**复现与边界。** 先确认题面、求解器和渲染三者对象 ID 对得上，按几何类和生成模板分割验证，保留有意变视角及不同遮挡的样本。评估要报告可解析率和符号等价，答对不保证推导真对。作者外域测试维度有限，规则生成图的分布、现实图像和非标准绘图之间仍有差距。

<a name="paper-decoy"></a>

### 5. DECOY · 从成对图表的评分差提取视觉奖励

2026-12-30 北京时间首发。论文重点是冻结判官的奖励与候选重排，并报告了策略训练的负结果。未核验到训练仓库或作者项目页。[原文 v1](https://arxiv.org/pdf/2612.47409v1) · [SciPy logit 入门](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.logit.html) · [Matplotlib 官方入门](https://matplotlib.org/stable/tutorials/pyplot.html)

#### 5.1 真图与对照图应只隔着一个关键事实

设问题问柱图中的某个读数。作者用底层数据重绘原图，再改与题目相关的数据，生成保持字体、标签、颜色和图表类型的另一张。正确答案因此改变，版式线索尽量对齐。判官在评分时从不读取标准答案，只看到问题、候选回答和图。构造对照图使用标注及源表数据，其成本须记入评估协议。

![DECOY 奖励及两种读图方式](assets/decoy-method.png)

图源为 [DECOY v1 Figure 2，PDF 第 4 页](https://arxiv.org/pdf/2612.47409v1#page=4)。左边是策略候选，中央从图对获取评分，右边用候选重排或接到 GRPO。下面用同答复的两个图读数展示公共文本成分如何抵消。

#### 5.2 哪种减法真的抵消公共偏移

令 $`x`$ 为原图，$`\tilde x`$ 为反事实图，$`a`$ 是完整候选答复，$`\ell_y,\ell_n`$ 是冻结 VLM 在“是否匹配此图”问题上输出 yes 与 no 的 logits。令 $`u(I,a)=\ell_y(I,a)-\ell_n(I,a)`$，$`\sigma`$ 是 logistic。DECOY-Y 和 L 各两次前向，公式为

```math
\begin{aligned}
r_Y(a)&=\sigma(u(x,a))-\sigma(u(\tilde x,a)),\\
r_L(a)&=u(x,a)-u(\tilde x,a).
\end{aligned}
```

DECOY-E 两次读出分数字符，用受限 softmax 后的期望分数差。DECOY-R 则把两张图作为选项，正、反顺序各问一次，对“哪张图符合回答”的原图概率取均值，减轻选项位置偏好。若一句与图无关的文字使两边的 log-odds 都加同一个 $`b`$，则 $`r_L'=(u_x+b)-(u_{\tilde x}+b)=r_L`$。$`r_Y`$ 因 sigmoid 单调而保留正负号，幅度仍会变。若两边改变量为 $`b_x,b_{\tilde x}`$，残留的差就是 $`b_x-b_{\tilde x}`$。这是成对共同效应抵消的条件，并不覆盖依赖图片的干扰。

**手算示例。** 原图与对照图 log-odds 分别 1 和 -1，$`r_L=2`$。两边同加 2 后分别是 3 和 1，差仍是 2。概率差却从约 $`0.731-0.269=0.462`$ 到约 $`0.953-0.731=0.222`$。因此不能把概率差的稳健性和 log-odds 差的严格不变性混用。

```text
redraw the chart and an answer-changing counterfactual in the same style
verify that the reference answers differ and split by original chart
sample candidate answers from the policy
score each answer against both images with the same frozen judge
take the log-odds or probability difference, or average pairwise choices
measure ranking and best-of-N with identical candidate pools
if using the reward for RL, track held-out exact accuracy separately
```

#### 5.3 策略训练是否得到同样的收益

ChartQA 重绘后按源图隔离，训练/验证/测试 2,000/300/500 题，各有原图与反事实图。主要冻结 Qwen2.5-VL-7B/32B 判官，3B/7B 作答策略。成对排序用 208 个至少有一正一反候选的验证题，best-of-32 单独按文中 800 题条件。作者报告 3B 策略 300 更新用一张 A100 80 GB、0.6–3.4 小时，7B 两张、1.5–2.3 小时。所有项目运行包含失败及排除实验约 860 GPU 小时，范围远超一次训练。

![DECOY 固定策略的主结果](assets/decoy-main.png)

图源为 [DECOY v1 Table 1，PDF 第 6 页](https://arxiv.org/pdf/2612.47409v1#page=6)。读 7B 判官左组，DECOY-E 的成对排序为 0.841，单图 VQAScore 0.721。用 7B 作答候选做宽松 best-of-32，DECOY-Y 为 0.844，单图 VQAScore 0.767，给判官标准答案的 Gold yes/no 为 0.876。32B 判官在 Table 2 的严格检查下，G-Eval 和 VQAScore 选出的候选更好。排序、候选重排与在线训练是三项不同结果。

![DECOY 改变评分方式的文字敏感度](assets/decoy-ablation.png)

图源为 [DECOY v1 Figure 3，PDF 第 9 页](https://arxiv.org/pdf/2612.47409v1#page=9)。热图按判官与语境变化显示平均分变化，靠近零表示同一答案的评分更稳定。单图行和成对行用同一类候选对照，但这种稳健性仅解释图无关条件，不能替代严格答案检查。

**复现与边界。** 先查反事实确实只改变题目目标且两个图没有可猜的风格差，把评分试验和策略训练分开。论文在修正 KL 估计后，26 轮匹配运行都没有超过初始留出准确率 0.725，终点均值约 0.70–0.71，因此没有确立在线训练增益。开放自然图缺少可编辑源表，移植难点是辨识真正改变答案的局部事实并避免引入混杂。

## 按问题选精读

判官文字偏差 [CSD](#paper-csd) · 可检索视频描述 [SegDetail](#paper-seg) · 视觉证据压缩 [ForeRoute](#paper-fore)

立体几何训练 [SolidGeoGen](#paper-solid) · 成对图表奖励 [DECOY](#paper-decoy)

版本、代码与裁图出处见 [来源清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2027-01-01/manifest.json) 和 [图表索引](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2027-01-01/assets/SOURCES.md)。
