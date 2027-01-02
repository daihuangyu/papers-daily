# CCF-A/B 论文精读 · 2027-01-02

## 快速导读

### 1. TeZO：用两次前向计算估计一次更新

显存不足时，很难保存大模型反向传播需要的中间结果。TeZO 用同一批数据在两组略有不同的权重上各算一次损失。它把每步试探的方向拼成少量共享方向，训练时只改这些方向的系数。连动量也可以主要存成系数。 [查看精读](#user-content-paper-tezo)

### 2. SPIDER：少传一些视觉词元，再跳过部分小模块

高分辨率图像产生许多视觉词元，其中常有大片重复背景。SPIDER 先保留能代表全图的词元，再借助视觉编码器中层的细节补上可能被漏掉的区域。剩下的词元进入语言模型后，系统判断哪些状态已经稳定、哪些信息与问题关系较弱，并为它们省掉一部分计算。 [查看精读](#user-content-paper-spider)

### 3. LaverNet：视频画质变坏时，选择性借用上一帧

上一帧能补回当前帧看不清的细节，也可能把上一次的噪声带进来。LaverNet 先给每帧做轻量增强，再预测一个门控，决定哪些旧信息值得留、哪些应让新信息替换。它用不同时间间隔改变视频中的退化，检验模型能否适应。 [查看精读](#user-content-paper-laver)

### 4. SemanticMAC：把文字、表情和语气的证据分开看

同一句话可能听起来在夸人，表情和声调却带有讽刺。SemanticMAC 给三种信号各自保留特征，同时学习能相互印证的共同部分。公开数据通常只标整段情感，作者便用相似样本的标签为这些分支提供较弱的监督，最后合并证据做预测。 [查看精读](#user-content-paper-affect)

### 5. DRE：用专门的小模型辅助对话评分

开放聊天可能有几种都说得通的回答，单看一条参考答案容易误判。DRE 先训练小模型区分合适与貌似接题的回复。把它给出的匹配概率和距离交给大模型，后者按多项标准打分。随后再用小模型的分数修正大模型评分，并与人的评分比较。 [查看精读](#user-content-paper-dre)

## 篇目与核验

| 论文 | CCF／刊物 | arXiv v1 | 引用 |
| --- | --- | --- | ---: |
| [TeZO: Empowering the Low-Rankness on the Temporal Dimension in the Zeroth-Order Optimization for Fine-Tuning LLMs](#user-content-paper-tezo) | A · IEEE TPAMI | 2025-01-31 | 18 |
| [SPIDER: Multi-Layer Semantic Token Pruning and Adaptive Sub-Layer Skipping in Multimodal Large Language Models](#user-content-paper-spider) | A · IEEE TPAMI | 2026-09-28 | 3 |
| [LaverNet: Lightweight All-in-One Video Restoration via Selective Propagation](#user-content-paper-laver) | A · IEEE TPAMI | 2025-12-18 | 3 |
| [End-to-End Semantic-Centric Video-Based Multimodal Affective Computing](#user-content-paper-affect) | A · IEEE TPAMI | 2024-08-14 | 10 |
| [DRE: An effective dual-refined method for integrating small and large language models in open-domain dialogue evaluation](#user-content-paper-dre) | B · Neural Networks | 2025-06-04 | 3 |

本期纳入出版社编入 2027 年 1 月正式卷期的常规研究论文。CCF-A 四篇为 IEEE TPAMI 第 49 卷第 1 期，CCF-B 一篇为 Neural Networks 第 205 卷 C 部分。期刊展示类型不适用，Oral、Poster、Spotlight 均为零。AAAI 与 WSDM 公开页面提供了会议信息，本次未从这些来源逐篇确认主会录用和展示。卷期年份以出版社登记记录为准。首发取公开作者版首版日期，图表按五篇已核对的作者版全文裁取。OpenAlex 引用查询日期为 2027-01-02，北京时间。 [CCF 当期目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [原图和证据](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2027-01-02/assets/SOURCES.md)

<a name="paper-tezo"></a>
<a name="user-content-paper-tezo"></a>

## 1. TeZO: Empowering the Low-Rankness on the Temporal Dimension in the Zeroth-Order Optimization for Fine-Tuning LLMs

### 只测方向两端的损失

**原文事实。** 零阶优化用损失变化代替反向传播。TeZO 观察到在微调中，不同时间的梯度有相近的子空间。它用张量的 CP 分解组织一组扰动，给每个权重矩阵固定成对因子，每轮再采样对应系数。动量版在这些系数上累积一阶矩，Adam 版进一步以因子的元素平方近似第二矩。

```math
\begin{aligned}
Z_t &= \sum_{s=1}^{r}\tau_{ts}u_s v_s^\top,\\
\kappa_t &= \frac{f(W+\rho Z_t;\xi_t)-f(W-\rho Z_t;\xi_t)}{2\rho},\\
G_t&=\kappa_t Z_t,\qquad W_{t+1}=W_t-\eta G_t .
\end{aligned}
```

$`t`$ 为迭代，$`W`$ 为矩阵参数，$`r`$ 为分量数，$`u_s,v_s`$ 为第一和第二个维度的固定因子，$`\tau_{ts}`$ 是高斯系数。$`f`$ 为该批次任务损失，$`\xi_t`$ 为两个前向共用的小批次，$`\rho`$ 为扰动幅度，$`\eta`$ 为更新率。泰勒展开相减时，常数及偶次项抵消，$`\kappa_t`$ 近似梯度在 $`Z_t`$ 方向的内积。再乘 $`Z_t`$ 得到矩阵估计 $`G_t`$。固定一组因子时，更新始终在该子空间。把原文对随机因子平均的理论条件与一次训练中固定因子的误差区分开。

**手算。** 设两个损失为 1.06 和 0.98，扰动幅度 0.02，方向斜率是 2。选一维简化的方向值 0.5，则估计梯度为 1。学习率 0.1 时权重减 0.1。实际随机方向不必处处覆盖，单次估计可能方差很大。

```text
按权重层初始化成对低秩因子并设秩上限
每步用随机种子生成系数，恢复同一个正负扰动
同一小批次各做一次前向，计算差分
恢复原权重。更新系数空间的动量并应用估计梯度
常规任务推理直接使用微调后的权重
```

### 实验与复现

对照有 MeZO、SubZO、LOZO 及动量变体，涵盖含 SST-2、RTE 的 NLP 数据。RoBERTa-large 跑 80K 次，OPT-13B 与 LLaMA-7B 主对照为 15K 次，后两组取两个种子平均。附录的 RTE 单 H100 测量中，OPT-13B 的 TeZO-Adam 26.01 GB，MeZO-Adam 75.27 GB，MeZO 26.43 GB。原文还报告约 1.63 倍的每步速度差。参数记忆不是唯一开销，两个前向的耗时依赖上下文、批量和设备。没有找到全实验账单与统一的 GPU-hours。没有外部奖励。期刊作者表列 Qixin Zhang，arXiv v1 相应位置列 Tiansheng Huang。期刊书目按出版社记录，实验按所列作者版。未找到作者发布的论文专用代码。 [期刊记录](https://doi.org/10.1109/tpami.2026.3734392) · [MeZO 方法背景](https://arxiv.org/abs/2305.17333)

![TeZO 扰动因子与零阶基线](assets/tezo-fig2.png)

图 1 · 作者 PDF arXiv v1，Figure 2，物理第 4 页。把右侧时间轴与左侧单步矩阵对照，因子复用发生在跨时间的扰动上。图中张量是构造示意。

![OPT-13B 的实测显存与每步时长](assets/tezo-fig3.png)

图 2 · 作者 PDF arXiv v1，Figure 3，物理第 8 页。单张 H100、RTE、同一 OPT-13B。左边读峰值显存及构成，右边读每次迭代的耗时分项。部分基线缺少分项，按完整行比较。

<a name="paper-spider"></a>
<a name="user-content-paper-spider"></a>

## 2. SPIDER: Multi-Layer Semantic Token Pruning and Adaptive Sub-Layer Skipping in Multimodal Large Language Models

### 一次删词元，逐层决定少算哪一部分

**原文事实。** SPIDER 将视觉计算分成两道筛选。MSV-Prune 根据最后一层语义聚类并保留代表词元，再用中层和末层相似度补互补词元。ASL-Skip 离线量化每层注意力和前馈模块被跳过时输出分布改变多少。在线用词元的不确定性及与文本的关系累积证据，在前半段作出跳过决定，然后沿后续层执行。基础方案免训练，扩展实验另比较可训练变体。

```math
\begin{aligned}
p_{i\ell}&=\mathrm{softmax}(W_{\mathrm{out}}h_{i\ell}),\\
H(p_{i\ell})&=-\sum_{v\in V}p_{i\ell,v}\log p_{i\ell,v},\\
S_{i\ell}&=\max(0,1-E_{i\ell}-C_{i\ell}).
\end{aligned}
```

$`i`$ 为视觉词元，$`\ell`$ 为解码层，$`h_{i\ell}`$ 是隐藏状态，$`W_{\mathrm{out}}`$ 是语言模型词表输出投影。$`p_{i\ell,v}`$ 是词表 $`V`$ 内第 $`v`$ 项的概率，$`H`$ 为熵。归一化熵是 $`E_{i\ell}`$，归一化图文余弦相似度是 $`C_{i\ell}`$。二者相加作为保留证据，减自 1 后截断到非负得到可跳过分数 $`S_{i\ell}`$。原式还把离线归一化的模块贡献加入跨层累计。离线用输出 KL 量化替换影响，低 KL 对应该模块轻微改变预测分布。

**手算。** 两个视觉词元的归一化熵与相关度分别为 (0.15, 0.25) 和 (0.70, 0.35)，可跳过分数是 0.60 和 0。前者在累积时更可能越阈，最终动作仍要算离线模块项。低熵代表模型有把握，不能保证识别正确。

```text
离线用少量校准样本评估替换注意力或前馈模块的影响
在线从视觉编码器取中层及末层特征
聚类并选代表，按互补性补足词元预算
前半段解码累计可跳分数，越阈后标记要跳过的模块
比较预填充、生成时延与同底座任务分数
```

### 实验与复现

主表使用 LLaVA-1.5-7B 和 LLaVA-NeXT-7B，扩展表有 Qwen2.5-VL-3B 和 Qwen3-VL-8B。按每任务相对同底座的比例求平均，区别于原始正确率。LLaVA-NeXT-7B 约 21% FLOPs 时保留 96.09% 相对分数，VisPruner 在同约 21% 时为 95.49%。另在 LLaVA-1.5-7B 从 576 降到 128 视觉词元，预填充 67.4 至 48.2 ms，解码单步 23.1 至 20.6 ms。子层稀疏有不规则性，FLOPs 与实测耗时要分别读。校准用 150 条抽样数据，正文未找到这组时延可核验的 GPU SKU、显存或费用。基础方法无训练 loss 或奖励。未找到作者发布的独立代码。 [期刊记录](https://doi.org/10.1109/tpami.2026.3734987) · [注意力基础](https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html)

![视觉词元筛选与子层跳过](assets/spider-fig4.png)

图 3 · 作者 PDF arXiv v1，Figure 4，物理第 6 页。左边看视觉特征如何选词元，右边看保留词元在哪些解码位置跳过计算。颜色代表数据流。

![同一底座下计算量和测试分数](assets/spider-table1.png)

图 4 · 作者 PDF arXiv v1，Table I，物理第 7 页。先定位底座，再对照相近 FLOPs 预算。末列是相对分数的平均值，OCR、幻觉和通用问答各有原始指标。

<a name="paper-laver"></a>
<a name="user-content-paper-laver"></a>

## 3. LaverNet: Lightweight All-in-One Video Restoration via Selective Propagation

### 为跨帧记忆设置门控

**原文事实。** 多种退化会在视频里更替，盲目地跨帧传播可能把雨点、噪声或压缩伪影一起传送。当前帧先经过轻量增强模块 LEM，用多层卷积和注意力处理细节。时序模块 SPM 用门控决定进多少新的增强特征以及保留多少历史。把传播结果与当前帧合并后重建输出。

```math
\begin{aligned}
w_i&=\sigma(g(f_i)),\\
\widehat f_i&=(1-w_i)\odot\widehat f_{i-1}+w_i\odot f_i,\\
L&=\mathrm{mean}_j\sqrt{(\widetilde x_j-x_j)^2+\epsilon^2}.
\end{aligned}
```

$`i`$ 是视频帧位置，$`f_i`$ 是当前初步增强的特征，$`g`$ 是卷积块，$`\sigma`$ 把门值压在 0 到 1。$`\widehat f_{i-1}`$ 是上帧传来的状态，$`\odot`$ 为逐点相乘，$`\widehat f_i`$ 为更新后的状态。两权重加成 1，可视为每个位置在新旧信息之间插值。$`j`$ 是像素或通道索引，$`\widetilde x_j`$ 是恢复值，$`x_j`$ 是干净参考，$`\epsilon`$ 控制 Charbonnier 损失在误差接近零处的平滑度。

**手算。** 历史特征 0.8，当前值 0.2，门为 0.25，更新值是 $`0.75\times0.8+0.25\times0.2=0.65`$。门为 0.9 时结果是 0.26。真实门按位置及通道预测，这个例子只展示一次传播。

```text
从干净视频构造退化序列，训练时以干净帧为目标
逐帧卷积增强并预测传播门，保存传播状态
把传播结果与当前特征合成，解码恢复帧
用 Charbonnier 更新所有网络模块
在不同退化切换间隔下测 PSNR、SSIM 与运行开销
```

### 实验与复现

作者用 DAVIS 合成训练，DAVIS-test 和 Set8 做评测。每样本 12 帧、256×256，600K 次、batch 2、Adam，学习率由 2e-4 退火至 1e-7。正文列两张 RTX 3090 训练，也提到 A800 实验设备。标准模型 362.7K 参数，基础去掉 SPM 是 342.1K。DAVIS-test 上该消融为 32.32 到 32.60 dB、SSIM 0.8896 到 0.8967。端到端墙钟、训练峰值显存及 GPU-hours、费用未找到。静态核对了训练和测试入口、退化加载及两个网络文件。发布实现对当前特征先作 value 投影，再用 sigmoid 门更新递推状态。期刊作者表比 arXiv v1 多出 Wangmeng Zuo，图表仍来自作者预印本。真实采集中的复合退化及快速运动需要其他分布上的验证。 [期刊记录](https://doi.org/10.1109/tpami.2026.3750371) · [作者代码](https://github.com/XLearning-SCU/2026-TPAMI-LaverNet)

![视频恢复的门控与增强路径](assets/laver-fig2.png)

图 5 · 作者 PDF arXiv v1，Figure 2，物理第 4 页。上方按时间读帧到状态，下方查看 SPM 门控与 LEM 的密集卷积及注意力。

![多种退化切换频率的主对照](assets/laver-table3.png)

图 6 · 作者 PDF arXiv v1，Table 3，物理第 6 页。先确定 DAVIS-test 或 Set8，再固定切换间隔读取 PSNR 和 SSIM。DAVIS-test 间隔 12 时 LaverNet 32.60 dB 对 WDiffusion 31.79 dB。Set8 间隔 24 时 WDiffusion 30.82 dB 高于 LaverNet 30.56 dB。

<a name="paper-affect"></a>
<a name="user-content-paper-affect"></a>

## 4. End-to-End Semantic-Centric Video-Based Multimodal Affective Computing

### 用近邻给各模态生成较弱监督

**原文事实。** SemanticMAC 用文本预训练编码器与音视频特征，区分模态特有语义和跨模态共享语义。桥接词元和门控注意力完成通路间交互。最终网络用整体标签训练融合预测，同时用按特征找的近邻修正各分支的伪标签。样本内对比约束共享与特有特征，样本间对比根据情感标签组织正负样本。

```math
\begin{aligned}
\Delta_i &= \frac1K \sum_{k\in\mathcal N_i}
       \exp(-\omega D_{ik})(y_k-p_i),\\
p_i^{(e)}&=p_i^{(e-1)}+\frac{\Delta_i}{e}.
\end{aligned}
```

公式针对任一共享或特有分支。$`i`$ 是当前样本，$`\mathcal N_i`$ 为该特征空间的 $`K`$ 个近邻，$`D_{ik}`$ 是两者距离，$`\omega`$ 设置距离惩罚，$`y_k`$ 是邻居的整体人工标签，$`p_i`$ 是当前分支伪标签。指数权重使较远邻居贡献下降。$`e`$ 为轮数，伪标签先用整体标签初始化，过预热后按轮更新。第二行由历史与本轮候选标签以 $`(e-1)/e`$、$`1/e`$ 加权得来。回归预测用平方损失，分类用交叉熵，另外加语义对比项。

**手算。** 一个分支的旧标签 0.2，两邻居标签 0.8 和 −0.2，假设距离因子分别为 1 和 0.5。更新趋势为 $`(0.6-0.2)/2=0.2`$。第 5 轮更新量 0.04，得 0.24。近邻有标注噪声或跨说话人偏差时，该机制仍可能传递错误。

```text
编码文字、声音、画面，按模态保留时序信号
用共享和特有通路做门控交互，融合输出
整体用人工标签，各分支按近邻更新伪标签
联合任务损失与样本内、样本间语义对比损失训练
推理仅从当前样本输出融合预测
```

### 实验与复现

原文覆盖 CMU-MOSI、CMU-MOSEI、CH-SIMS、IEMOCAP 等语料，任务有情感分析、情绪识别、幽默和讽刺检测。同底座对照使用 BERT，另测 XLNet 等。单 A100、CUDA 11.8，AdamW，按数据集 10 至 20 轮、batch 32 至 128。作者报告随机搜索及五次运行均值。表 III 中 CMU-MOSEI 的 SemanticMAC-BERT 相关系数 0.792，MissModal 0.769，分别对应 MAE 0.518 与 0.533。XLNet 行同时变了文本底座。总参数量、峰值显存、墙钟、GPU-hours 与费用未找到。没有强化学习奖励。未找到公开的论文专用训练实现。 [期刊记录](https://doi.org/10.1109/tpami.2026.3752601) · [注意力基础](https://d2l.ai/chapter_attention-mechanisms-and-transformers/index.html)

![SemanticMAC 特征、伪标签和训练约束](assets/affect-fig3.png)

图 7 · 作者 PDF arXiv v1，Figure 3，物理第 5 页。左侧是原始视频三种输入，中间是特征路由，右边读伪标签监督和对比学习。跨模态门控的依据需要与人工标签对照。

![同文本底座的情感分析基线](assets/affect-table3.png)

图 8 · 作者 PDF arXiv v1，Table III，物理第 11 页。分别对 CMU-MOSI 和 CMU-MOSEI 读分类准确率、MAE 和相关系数。纳入共同 BERT 底座的行可更直接比较方法影响。

<a name="paper-dre"></a>
<a name="user-content-paper-dre"></a>

## 5. DRE: An effective dual-refined method for integrating small and large language models in open-domain dialogue evaluation

### 把匹配判断交给小模型，建议信号进入评分

**原文事实。** DRE 把问题拆成两件事。小模型 DistilBERT 用上下文、合适回复及困难负例做对比训练，再以分类概率和嵌入距离给出上下文匹配。大模型收到该信息和评分规则，给自然性、连贯性、参与感及贴合上下文的综合分，同时报告受到提示的影响程度。输出端还有乘法校正。开域回复可以有多种合适说法，方法通过主动构造难负例而非只比参考重合率来训练小模型。

```math
\begin{aligned}
L_{\mathrm{tri}} &= \max(0,d(x,a^+)-d(x,a^-)+m),\\
s_c&=1-s_d+s_p,\qquad c=s_c s_{\mathrm{Inf}},\\
S_{\mathrm{Eq23}}&=s_c S_{\mathrm{LLM}}.
\end{aligned}
```

$`x`$ 为对话上下文，$`a^+,a^-`$ 为正负回复，$`d`$ 是嵌入距离，$`m`$ 是间隔。正例比负例至少近 $`m`$ 时，三元组损失为 0。$`s_d`$ 是归一化距离，$`s_p`$ 是小模型预测的匹配概率，$`s_c`$ 是匹配修正因子。$`s_{\mathrm{Inf}}`$ 是大模型自报影响程度，$`S_{\mathrm{LLM}}`$ 是大模型初始分数。**版本中的公式歧义。** 作者版式 (22) 定义乘影响系数 $`c`$，式 (23) 则打印 $`s_c`$ 乘初始评分。正文和图提到 $`c`$。在缺少公开执行代码时，可确认两处表述及其差别，无法核实表中实验采用哪一行。

**手算。** 若正负距离为 0.4 和 0.5，间隔 0.2，损失为 0.1。另设小模型距 0.3、匹配概率 0.7，初始分 3，自报影响 0.5。式 (23) 给 4.2，按式 (22) 的 $`c`$ 加权则给 2.1。这是用来定位版本歧义的演算。

```text
为对话构造多个正例及表面相关的困难负例
用三元组对比、表示分离和分类目标训练小模型
小模型对候选回复输出距离与概率
把两个信号和评审标准传给大模型，得到初评和影响度
按相应实验设置校正评分，和人工判断计算相关系数
```

### 实验与复现

三套数据为 DailyDialog++、TopicalChat、PersonaChat。困难样本由模型扩增并由母语者修订。作者版报告 DistilBERT 66M、A6000、batch 32、约 3 小时，小模型约 3 GPU-hours 是按单卡推算。评审使用 API 或本地约 70B 的模型。原文报告数据生成约 1,000 美元，部分 API 评审约 100 美元，本地评审显存约 40 GB。训练总步数和峰值显存未找到。三元组损失和分类属于监督信号，DRE 本身没有 RL 奖励。双修正的收益依赖评审底座，LLM 自报影响不是经独立标定的置信度。作者版称数据公开，未找到足以核对两处评分公式的正式实现。 [期刊记录](https://doi.org/10.1016/j.neunet.2026.109574) · [Sentence-Transformers 损失文档](https://www.sbert.net/docs/package_reference/sentence_transformer/losses.html)

![双重修正的训练与评分过程](assets/dre-fig1.png)

图 9 · 作者 PDF arXiv v1，Figure 1，物理第 7 页。上半部分训练小模型，下半部分区分两个评分算法。DRE 的输入辅助和输出修正各有独立箭头。

![对话评分与人工判断的相关性和消融](assets/dre-table4.png)

图 10 · 作者 PDF arXiv v1，Table 4，物理第 19 页。对同一评审模型比较 Non-DRE、In-DRE、Ex-DRE 和 DRE。Claude3 在 PersonaChat 的 Pearson 从 0.629 到 0.730，Spearman 从 0.617 到 0.737。DailyDialog++ 的 SLIDE Gemini Pearson 0.760 高于表中 DRE Gemini 的 0.748。两种相关性均衡量与人工评分的一致性。

## 核验记录

通读了五篇公开作者版，静态阅读了 LaverNet 的论文配套实现。其余四篇的代码缺口已逐篇标注。全文、公式和裁图按所列作者版本核对，数值沿用各自评估口径。 [原图与来源](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2027-01-02/assets/SOURCES.md) · [PDF 检查记录](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2027-01-02/assets/pdf-check.json)
