# OPD 与 OPSD 论文精读｜2026-12-01

## 先读这五篇

**1. MOPA：三种训练反馈打架时怎么办。** 答案验证器知道整题对错，教师能指出单个词该不该出现，教师训练前后的变化又告诉我们它新学了什么。同一个词可能收到方向相反的建议。MOPA 把三方的反馈都换算成方向相同或相反的证据，用一个参数调节到底听多数，还是让强证据有更大影响。这样既能保留整题反馈，也能让教师在这道题的不同位置精细调节。[跳到精读](#paper-mopa)

**2. RAG 中的特权 OPD：知道答案与证据，为什么还可能教不好。** 教师见到标准答案和证据后，更会挑出学生答对的回复，却可能压低这些回复里真正回答问题的词。作者把问题拆成三步：学生有没有说出可用答案，训练能不能抽出这段答案，教师给的词级反馈是否鼓励它。他们分别尝试延长回复、只训练提取出的短答案，以及只保留两位教师都支持的词，发现不同数据集卡在不同地方。[跳到精读](#paper-rag)

**3. τ-OPSD：用行为准则当老师。** 教师不看参考解法，只得到检查不确定步骤、避免无依据断言的指令。若学生把长度预算用完，指令会换成解决眼前最小的卡点。作者对比有无指令时教师对学生回答的态度，再用答案的对错决定是否采纳这种态度。部署时学生只看原题。[跳到精读](#paper-trait)

**4. UAPM：暂时看不懂的新行为，先别写进画像。** 同一次浏览或评分可能表示长期偏好，也可能只适用于当下。系统把有把握的信息、暂待确认的线索和这个用户的更新规则分开储存。训练时先做两位各有专长的管理模型，再让能看后续记录的教师指导学生当下会做的操作。学生部署后仍只从已经发生的行为判断。[跳到精读](#paper-uapm)

**5. Route to Remember：先凭记忆回答，再用原始证据复核。** 模型每次都重读长历史成本较高，只把事实训进权重又容易忘掉旧事或编出没记录的事。作者先把用户新会话改写成几类问题，让看得到历史的教师沿学生自己的回答教它回忆。真正回答时先用权重记忆给候选，再用候选和问题分别找证据，只有支持原候选时才保留，否则据检索结果重答。[跳到精读](#paper-route)

本期检索窗口为北京时间 11 月 1 日至 12 月 1 日 09:15。五篇均为窗口内首次公开的论文。逐篇核对 arXiv 首发记录、全文、公开实现与历史清单；代码状态以本次所见为准。正文注明论文实测、本文推导与未披露项目。

<a name="paper-mopa"></a>
## 1. MOPA｜把反馈方向当成未知量，合并三条证据

**原文** [Reconciling Conflicting Signals in LLM Post-Training](https://arxiv.org/abs/2611.37385)，2026-11-27 首发。[v1 PDF](https://arxiv.org/pdf/2611.37385v1)。论文给出算法与训练设置，未核实作者专用代码。

### 机制与核心公式

同一个学生 token 接到三种监督：整答是否通过验证，教师是否比学生更偏好这个 token，以及教师在自身后训练后是否更偏好它。作者将三者都放在学生采样到的固定前缀上比较。下式中 $`x`$ 是问题，$`y_t`$ 是第 $`t`$ 个学生采样 token，$`h_t=(x,y_{\lt t})`$ 为前缀。$`\pi_\theta,\pi_T,\pi_{T_b}`$ 是学生、专长教师和该教师后训练前的基座。$`R_V`$ 在全回复内相同，另外两种是局部信号。

```math
\begin{aligned}
R_V&\in\{-1,+1\},\\
R_{O,t}&=\log\pi_T(y_t\mid h_t)-\log\pi_\theta(y_t\mid h_t),\\
R_{D,t}&=\log\pi_T(y_t\mid h_t)-\log\pi_{T_b}(y_t\mid h_t).
\end{aligned}
```

A 对应真实 token 优势。以任务最终回报为目标时，可写成 $`A(h,y)=Q(h,y)-V(h)`$，$`Q`$ 是选择该 token 后的期望回报，$`V=\sum_v\pi_\theta(v\mid h)Q(h,v)`$ 是同一前缀的平均决策价值。策略梯度可减去这个基线，因为 $`\sum_v\pi_\theta(v\mid h)\nabla\log\pi_\theta(v\mid h)=\nabla1=0`$。普通 OPD 的采样反向 KL 对固定前缀给出 $`R_O`$ 这项系数，教师适应差值 $`R_D`$ 还刻画相对早期基座的概率变化。

![原文 MOPA Figure 2 三信号融合机制](assets/mopa-fig2.png)

**原文 Figure 2（PDF 第 3 页）。** 从左向右看三条原始信号、逐条转概率、联合推断、写回 token 优势。验证器列沿一条回复给同一个值，两个教师信号可因位置而异。[原图](https://arxiv.org/pdf/2611.37385v1#page=3)

对信号索引 $`j\in\{V,O,D\}`$，可靠性 $`p_j`$ 表示该源给出的方向是对的概率。$`w_j>0`$ 是权重，$`\tau>0`$ 是共同温度。给定幅度和真实方向，论文假设各证据方向条件独立，并取正负均等的先验。贝叶斯后验的赔率于是等于各似然比相乘；取对数变成线性相加。以 $`L`$ 表示对数赔率，$`s_j=\mathrm{sgn}(R_j)`$ 是正负符号，$`\hat A`$ 是方向的后验均值。

```math
\begin{aligned}
p_j &=\frac{\tau+w_j|R_j|}{2\tau+w_j|R_j|},\\
L &=\sum_j s_j\log\frac{p_j}{1-p_j}
   =\sum_j s_j\log(1+w_j|R_j|/\tau),\\
\hat A &=2\,\mathrm{sigmoid}(L)-1=\tanh(L/2),\\
\nabla_\theta L_{\rm MOPA}
 &= -\mathbb E_{x,y}\sum_t\hat A_t\nabla_\theta\log\pi_\theta(y_t\mid h_t).
\end{aligned}
```

零幅度取零证据；训练中优势当作停止梯度的权。这个均值估计的是方向，值域在 −1 至 1。大温度时，用 $`\log(1+z)=z+O(z^2)`$ 和 $`\tanh(z)=z+O(z^3)`$，得 $`2\tau\hat A\to\sum_j w_j R_j`$。小温度下每个非零信号的绝对对数证据都有同阶 $`-\log\tau`$ 项，三路均非零时多数的符号占主导。

**本文算例。** 设三条带权幅度分别是 0.20、0.10、0.50，前两票正、后一票负。温度设 0.25，赔率是 $`1.8\times1.4/3=0.84`$，正方向后验概率约 0.457，融合优势约 −0.087。此时一条强反对票压过两条较弱赞同票。把温度进一步降小，最终会变为正向多数。

![原文 MOPA Figure 3 温度与三信号冲突](assets/mopa-fig3.png)

**原文 Figure 3（PDF 第 4 页）。** 左边三角形表示三信号相对幅度，面板中把正方设为少数。横着比较小温度到线性极限时优势的颜色分界，中央区域的方向会随温度变；这幅是理论函数图。[原图](https://arxiv.org/pdf/2611.37385v1#page=4)

### 实现、数据、奖励与成本

同规模与跨规模用 Qwen3-4B-Math 教 Qwen3-4B 或 1.7B。多教师加 Qwen3-4B-Code，两个教师都从非思考模式的 Qwen3-4B 各做领域 RL。数学数据来自 DeepMath-103K 中难度至少 6 的题，代码用 Eurus-RL-Code 约 25K 条。数学以 boxed 答案、代码以执行测试给 ±1 奖励。每个提示采 1 条，batch 1024，回复限 16,384，32 张 H20、FSDP、AdamW、常数学习率 0.00001，默认温度 0.25、权重 1、1/8、1/32。论文 4B 同规模的 Table 5 为 616.47 秒/步，其中额外基座前向 29.22 秒、优势与多信号整个阶段 9.10 秒。文章把计时中可能新增的环节合计为 39.11 秒/步，约 6.34%。未给全研究合计成本。

```text
按题型路由验证器、固定专长教师与其训练前基座
学生采样一条回答，验证器给整答奖励
同一前缀读出三模型在采样 token 的 log-prob
把三种反馈变成有符号对数证据，相加并转成后验均值
优势停止梯度，更新普通学生策略；推理只用学生
```

### 实验、消融与复现边界

![原文 MOPA Table 1 数学主结果](assets/mopa-table1.png)

**原文 Table 1（PDF 第 5 页）。** 先选 4B 或 1.7B 区块，再读 AIME24/25、AMC23、MinervaMath。汇总列先按各任务教师成绩归一再平均。4B 的准确率汇总 MOPA 104.06、γOPD 102.46、普通 OPD 99.04；1.7B 为 78.62、78.40、72.66。4B 的 AIME24 pass 为 83.33，低于 γOPD 的 86.67，汇总优势没有覆盖每项。数学竞赛数据每题 32 个回复，MinervaMath 4 个。原文 Table 2 的七任务多教师汇总 105.76，γOPD 104.38。[主表](https://arxiv.org/pdf/2611.37385v1#page=5) · [多教师表](https://arxiv.org/pdf/2611.37385v1#page=6)

![原文 MOPA Figure 6 三信号消融](assets/mopa-fig6.png)

**原文 Figure 6（PDF 第 8 页）。** 从左至右读弃用各信号、温度扫描和相对权重扫描。完整法 104.06；去教师学生差值降至 51.75；去适应差值 101.32，去验证器 101.99。最好的配置中，融合方向始终随验证器，教师主要改变词级力度。8 条采样的 JustRL 和 STAPO 是另做的 RLVR 对照，采样预算和普通 OPD 的一条不同。双教师共享模型来源使三信号条件独立只是一项建模假设；缺失训练前基座时第三条不可直接重建，论文也未用广泛种子验证每个小差距。[原图](https://arxiv.org/pdf/2611.37385v1#page=8) · [RLVR 对照](https://arxiv.org/pdf/2611.37385v1#page=15)

<a name="paper-rag"></a>
## 2. 特权 OPD 审计｜在学生答案上检验反馈是否兼容

**原文** [More Informed Teachers, Less Reliable Supervision: An Empirical Analysis of Privileged On-Policy Distillation for Retrieval-Augmented Generation](https://arxiv.org/abs/2611.36826)，2026-11-27 首发。[v1 PDF](https://arxiv.org/pdf/2611.36826v1)。未核实作者专用代码或完整训练日志下载地址。

### 机制、公式与算例

多跳检索问答的学生总看同一个 $`x=(q,D)`$，$`q`$ 为问题，$`D`$ 为召回文章。教师在同一个学生前缀上评分，额外的信息 $`z`$ 可以是标准短答案、证据加短答案、或可见证据加答案。作者问学生的正确短答能否出现在轨迹里（可达性），能否投影成合规目标（投影），以及监督是否正向作用于它（兼容性）。这三个环节把“教师最终会判断”与“学生实际被教到”联系起来。

![原文 RAG OPD Figure 2 分析架构](assets/rag-fig2.png)

**原文 Figure 2（PDF 第 3 页）。** 左侧学生固定问题和召回文本，两个教师看不同额外材料。中间把可达、投影和兼容放在同一链条，右侧三种干预分别改变奖励尺度、被评分序列或候选的词级监督。[原图](https://arxiv.org/pdf/2611.36826v1#page=3)

$`u_t`$ 为被打分序列的第 $`t`$ 个词；$`h_t=(x,u_{\lt t})`$ 是共享前缀。$`w_t`$ 是停止梯度权。标准采样 OPD 中 $`u=\hat y`$ 来自学生，$`w_t`$ 是裁剪到 $`[-c,c]`$ 的差值；SFT 让 $`u=a`$ 为 gold 答案，权恒为 1。

```math
\begin{aligned}
A_t(z)&=\log\pi_T(u_t\mid h_t,z)-\log\pi_S(u_t\mid h_t),\\
L(u,w)&=-\sum_t\mathrm{sg}(w_t)\log\pi_S(u_t\mid h_t).
\end{aligned}
```

在同一固定前缀下，无裁剪时对学生分布的反向 KL 求导，额外的归一化项求和为零，得到以 $`A_t`$ 加权的采样梯度。这里比较的是采样词更新，不应外推到所有全词表 OPD。

文章以答案 SFT 梯度 $`g_a=\nabla L_{\rm SFT}`$ 为参照。令 $`g_o=\nabla L_{\rm OPD}`$，小学习率 $`\eta`$ 的更新是 $`\theta'=\theta-\eta g_o`$。在 $`\theta`$ 处泰勒展开得一阶变化 $`-\eta\langle g_a,g_o\rangle`$，故两者的余弦 GA 为正时局部倾向降低正确答案损失。逐层 token 梯度相干性另用来测同一序列的词级更新是否相消；长度减少本身也可减少相消，论文同时给了等长对照与方向余弦。

附录 C 的 PLS 比较同一教师有和无特权时对该学生词的 log-prob，$`\mathrm{PLS}(z)=T^{-1}\sum_t[\log\pi_T(u_t\mid h_t,z)-\log\pi_T(u_t\mid h_t)]`$。$`\mathrm{Comp}(z)`$ 是答案抽取判定正确与错误这两组的轨迹平均优势之差。层 $`\ell`$ 的相干性为 $`C_\ell=\|\sum_t g_{\ell,t}\|_2/\sum_t\|g_{\ell,t}\|_2`$，$` g_{\ell,t}`$ 是单词训练梯度；三角不等式给出上界 1，反向的梯度相消可令其接近 0。PLS、相干性和方向余弦分别衡量分布移动、梯度相消和任务方向。

ASA-OPD 将学生答案抽取并规范化为 $`u`$，抽取失败时用训练参考答案作候选，仍走双教师打分与门控。令 $`A_t^e,A_t^a`$ 分别是证据加答案和仅答案教师对同一投影词的差值。$`m_t`$ 是支持一致的二值门。

```math
\begin{aligned}
m_t&=\mathbf 1[A_t^e>0,\ A_t^a>0],\\
L_{\rm ASA}&=-\sum_t\mathrm{sg}(m_t A_t^e)\log\pi_S(u_t\mid h_t).
\end{aligned}
```

**本文算例。** 学生短答中的正确词概率为 0.40，仅答案教师给 0.60，证据加答案教师因偏向另一种表述给 0.30。两种差值分别为 $`\log(1.5)\approx0.405`$ 与 $`\log(0.75)\approx-0.288`$。能够挑出这条正确回复的证据教师仍可能在这个词上给负权，ASA 把该位置的更新跳过。若后一教师改给 0.50，就使用约 0.223 的正权。

### 数据、训练与推理

HotpotQA、2WikiMultiHopQA、MuSiQue、QASC 是短答对照。模型 Qwen3-14B，用 LoRA rank 8、alpha 16、学习率 0.000005。默认每块 5K 题池，200 步、4 路数据并行、每卡 batch 1，实际每次跑采 800 实例。默认回答上限 32，训练投影干预另用 128 并把抽取答案限 12 token。外部教师对照用 Qwen3-32B 评分；主对照在同一学生和检索状态上切换额外输入。硬件 NVIDIA A800 80GB 或 RTX 3090 24GB，同一实验块硬件匹配。保存运行记录可恢复的总训练量下界是 1,075.08 GPU 小时，排除评测等。没有通用的每块耗时承诺。评价归一 F1 和 EM，主要训练以教师 log-prob 差为权。

```text
问题和固定检索结果进入学生，取得自由格式回复
按任务抽取并规范答案，失败时以训练参考答案作候选
两种教师在同一答案前缀评分，支持交集内的词才取正权
分别保存全序列、随机等更新率、投影和标准化对照
部署从原检索状态直接生成，使用正式评测解析
```

### 实验、消融与复现

完整开发集三种子，HotpotQA 仅答案教师 F1 69.33（配对差值 2.05±0.33），加证据为 67.28±0.29；MuSiQue 加证据 −2.72 分，2Wiki +0.13 分。答对与教师的选择用 matched traces 单独检验。[原文 Table 1 与摘要](https://arxiv.org/pdf/2611.36826v1#page=3)

![原文 RAG OPD Figure 4 答案选择与更新对照](assets/rag-fig4.png)

**原文 Figure 4（PDF 第 5 页）。** 上两条是 782 条对齐记录中的正确选择率，随机 56.1%、证据教师 60.4%。下两条的分母是教师所选且答对的 472 条，仅 42.4% 的答案位置权和为正、21.8% 的整答权和为正。作者用最终 checkpoint 回放这些记录，无法逐步重建当时每次梯度。[原图](https://arxiv.org/pdf/2611.36826v1#page=5)

![原文 RAG OPD Figure 5 匹配被评分序列](assets/rag-fig5.png)

**原文 Figure 5（PDF 第 6 页）。** 左比较自由回复、抽出答案、共享 gold 答案三套被评分序列与 SFT 相干性的差距，右边按层读差距收缩比例。Gold 共享序列收缩 93.8–99.3%；等长度裁段也能收缩不少，但四数据集方向余弦分别约 0.315、0.046、−0.038、0.088，显著低于共享答案。因而要同时看方向，不能用相干性差距单独证明答案学到。[原图](https://arxiv.org/pdf/2611.36826v1#page=6)

![原文 RAG OPD Table 2 干预实验](assets/rag-table2.png)

**原文 Table 2（PDF 第 7 页）。** 等更新率时，答案门相较随机门，HotpotQA、2Wiki、MuSiQue 的 F1 分别增加 14.21、14.62、7.37，QASC 降 1.65。仅投影在 Qwen 检索的 QASC 从 20.90 到 66.58，在 HotpotQA 从 66.02 降到 53.74。标准化未能消除教师排序，且各面板独立训练，不能跨面板横比。复写应固定检索结果、解析器、种子和更新数，再记录答对 span 与整答的净权分布。没有证据把这些短答结论直接外推到开放长文。[原表](https://arxiv.org/pdf/2611.36826v1#page=7)

<a name="paper-trait"></a>
## 3. τ-OPSD｜教师看到行为准则，学生从实际回答的反馈里学习

**原文** [Behavioral Traits as Privileged Supervision for Self-Distilled Reasoning](https://arxiv.org/abs/2611.35669)，2026-11-26 首发。[v1 PDF](https://arxiv.org/pdf/2611.35669v1)。原文提供训练算法和提示，未核实作者专用训练仓库。

### 机制、公式与推导

以往给自教师实例级参考解法，容易把教师引到某种具体的答案格式。作者改给可复用的行为指令，例如核对不确定推导、纠正无根据断言。有些轨迹用完 token 预算，此时换成“先解决最近的未决问题”，减少返工。指令也可能支持一个错答，因此再用可验证结果给该监督设符号。两位教师其实是同一 EMA 教师在有无指令条件下的两个前向，都逐词读取学生已经写出的前缀。

![原文 τ-OPSD Figure 2 行为准则蒸馏流程](assets/trait-fig2.png)

**原文 Figure 2（PDF 第 4 页）。** 从左到右看普通学生生成、按长度选两类指令、有无指令打分、验证结果决定吸引/弱排斥/跳过。教师上下文无参考答案，验证分支才使用答案。[原图](https://arxiv.org/pdf/2611.35669v1#page=4)

对于批内第 $`i`$ 道题 $`x_i`$，学生采样 $`y_i`$。掩码 $`m_{it}`$ 选有效 token，$`T_i=\sum_t m_{it}`$ 为长度，$`L_{\max}`$ 为预算。$`H_i=\mathbf 1[T_i\ge L_{\max}]`$ 标记预算用尽，路由为局部进展指令 $`z_{\rm local}`$；其余用求真指令 $`z_{\rm truth}`$。教师 $`q_\phi`$ 有指令的分布记为 $`q^z_{it}`$，同前缀无指令为 $`q^0_{it}`$，学生为 $`p_{it}`$。$`R_i`$ 由答案验证给 0/1，达到长度阈值但含可验证正确答案可得 1。论文 Eqs. 4–6 为

```math
\begin{aligned}
s_i&=T_i^{-1}\sum_t m_{it}\log
       \frac{q^z_{it}(y_{it})}{q^0_{it}(y_{it})},\qquad
c_i=(2R_i-1)s_i,\\
w_i&=\begin{cases}
c_i & c_i\ge0,\\
0.1c_i & c_i\lt0,\ H_i=0,\\
0 & c_i\lt0,\ H_i=1,
\end{cases}\\
\hat w_i&=\mathrm{sg}\!\left(\frac{w_i}{B^{-1}\sum_j|w_j|+10^{-8}}\right).
\end{aligned}
```

$`s_i`$ 是概率支持比的平均对数。正数表示指令更支持当前学生答案的这些词。乘 $`2R_i-1`$ 后，正确且被支持或错误且被抑制，都会得到一致的正方向。绝对值归一保持符号，防止正负抵消后放大。$`B`$ 为问题数，$`\mathrm{sg}`$ 停止梯度。

**本文算例。** 三条轨迹的 $`s`$ 为 0.2、0.3、−0.1，答对标签为 1、0、0，均未截断。所得权是 0.2、−0.03、0.1，平均绝对值 0.11，归一后约 1.82、−0.27、0.91。第二条错误但更受指令支持，因此用很弱的反向监督。若它用光长度预算，则其权为 0。第三条错误且指令压低它，接近教师分布反而可帮助摆脱错误用词。

每个位置保留教师前 100 个词，把剩下的概率质量合成第 101 格。学生在同一词表分区形成 $`P_{it}`$，有指令教师为 $`Q_{it}`$。$`M_{it}`$ 是二者混合，$`d_{it}`$ 是 JSD，$`\beta=1/2`$。$`r_{it}`$ 是推理引擎与训练引擎概率差校正的权，忽略差异时为 1。$`\mu=0.99`$ 是 EMA 衰减，$`\theta_{k+1}`$ 是学生更新后参数。

```math
\begin{aligned}
M_{it}&=(1-\beta)P_{it}+\beta Q_{it},\\
d_{it}&=(1-\beta)\mathrm{KL}(P_{it}\Vert M_{it})
              +\beta\mathrm{KL}(Q_{it}\Vert M_{it}),\\
L_\tau&=B^{-1}\sum_i\hat w_i T_i^{-1}\sum_t m_{it}r_{it}d_{it},\\
\phi_{k+1}&=\mu\phi_k+(1-\mu)\theta_{k+1},\qquad \phi_0=\theta_0 .
\end{aligned}
```

将 $`\mathrm{KL}(P\Vert M)=\sum_v P(v)\log[P(v)/M(v)]`$ 展开，与教师项合并得混合分布熵减两边的加权熵。教师脱离梯度，$`M`$ 仍含学生。正权最小化距离，负权在小范围推远教师；逐回复除长度可免长轨迹占全部梯度。正确性只进权重，无额外策略梯度奖励项。

### 数据、训练与可复现性

Qwen3-1.7B、4B、8B，分别用 DeepMath-103K 难度 5–7、6–8、7–10。AMC23、AIME24/25 采用 avg@12，此外对三种 AbstentionBench 子集检查拒答 F1 和可答题准确率。各对照用同题同顺序，200 步、步批 64 题、学习率 0.000001，16,384 回复 token，20 步存一次。作者在数学评测题上挑宏平均最佳 checkpoint，成绩包括选择带来的偏好。1.7B 用 16 张昇腾 910C，4B/8B 用 32 张，约 65 GB/张，FSDP2、BF16、CPU 下卸。该法每题 1 条和 1 次更新，GRPO/OPSD/SDPO 对照每题 8 条、每步 4 次更新，比较的是完整配方。未披露统一墙时或 NPU 小时。复写需固定相同采样顺序、验证器、校正比截断 2.0 及 teacher EMA 更新时机。

```text
每题由当前学生普通上下文采一条回复，验证对错
以有效长度是否用完全预算选择真诚或局部进展指令
EMA 教师有无指令分别在同一前缀评分，算 stance
与正确性组合成签名权，批内按平均绝对权重归一
聚合共享 top-100 及尾格 JSD，更新学生，再更新 EMA
推理时只将原题交给学生
```

### 主实验、消融与局限

![原文 τ-OPSD Table 1 三种规模数学结果](assets/trait-table1.png)

**原文 Table 1（PDF 第 6 页）。** 横读同一骨干的 avg@12 宏平均。1.7B 为 55.92，高于 GRPO 53.70；4B 为 77.44，高于 SDPO 76.90；8B 为 79.59，高于普通 OPSD 78.52。4B 的 AIME24 分项 75.56 低于 SDPO 75.83。原文 Table 2 的 1.7B 拒答宏 F1 从 Base 46.24 升到 54.90，可答准确率 68.69 到 72.49，使用模型裁判，不能据此推断开放域事实性。[主表](https://arxiv.org/pdf/2611.35669v1#page=6) · [拒答表](https://arxiv.org/pdf/2611.35669v1#page=7)

![原文 τ-OPSD Figure 3 指令与超参实验](assets/trait-fig3.png)

**原文 Figure 3（PDF 第 8 页）。** 左面板按规模看训练用指令与只在推理提示中的区别，右各小面板看 JSD 混比、EMA、立场门权与换掉求真提示的敏感性。训练所得及再次提示所得可分别变化。[原图](https://arxiv.org/pdf/2611.35669v1#page=8)

![原文 τ-OPSD Table 3 组件消融](assets/trait-table3.png)

**原文 Table 3（PDF 第 8 页）。** 固定 1.7B 比较，完整 55.92，去立场门 52.29、去求真 54.37、去难样本 54.69。规划、探索准则另有小模型扩展实验。长度只是算力约束下的硬度代理，简单但冗长的回答也会触发；符号来自整答结果，不能定位哪个词真的正确。没有单独验证部署中的风险校准。[原文消融](https://arxiv.org/pdf/2611.35669v1#page=8) · [其他准则](https://arxiv.org/pdf/2611.35669v1#page=10)

<a name="paper-uapm"></a>
## 4. UAPM｜让看过后续反馈的教师教学生何时更新画像

**原文** [Not Yet in the Profile: Uncertainty-Aware Dynamic User Profiling by Learning from Future Interactions](https://arxiv.org/abs/2611.11204)，2026-11-08 首发。[v1 PDF](https://arxiv.org/pdf/2611.11204v1)。原文称发布代码和提示，未核实公开代码的实际入口。正式 DOI 尚无可验证值，清单保存 arXiv DOI。

### 问题与训练机制

画像预算有限，早早确认未经证实的偏好会妨碍后续预测。UAPM 的状态含正式画像 Profile、等待新证据的 Buffer，以及用户特定的更新规范 Rulebook。下游任务模型只读取正式画像。管理模型可新增、编辑、删除，或将证据充分的条目从 Buffer 提升到画像；格式错误、重复、过长或引用不存在的条目不能生效。单轮有两个监督信号：下一轮表现反馈即时效用，看到未来的教师指导更长期的承诺或延后。前者对只改 Buffer/Rulebook 的操作通常没有直接内容反馈。

![原文 UAPM Figure 3 双角色初始化及特权蒸馏](assets/uapm-fig3.png)

**原文 Figure 3（PDF 第 4 页）。** 左边离线构造两套行为目标，强模型在教师那套才看后续；右边固定未来型教师，在学生自己的管理操作前缀上指导。顶端与底端的不同输入解释部署时未来信息为何不必存在。[原图](https://arxiv.org/pdf/2611.11204v1#page=4)

### 逐符号公式、推导与算例

$`t`$ 是当前管理轮，$`C_t`$ 是刚发生的交互块，$`\hat a_t`$ 是下游任务模型此前的预测信息，$`S_t=(P_t,B_t,R_t^{\rm rules})`$ 是三类状态。$`h_t=(S_{t-1},C_t,\hat a_t)`$ 为普通输入。学生采动作列表 $`d_t`$，序列化为 $`z_t`$，$`\mathrm{Apply}`$ 依次应用合法动作。无动作称 keep。第一阶段针对角色 $`\rho\in\{S,T\}`$ 分别训练，$`N_\rho`$ 为目标 token 总数，$`\mathcal T_\rho`$ 为训练对集合。

```math
\begin{aligned}
 d_t&\sim\pi_\theta(\cdot\mid h_t),\qquad
 S_t=\mathrm{Apply}(S_{t-1},d_t),\\
 L_{\rm DS}^{(\rho)}&=-N_\rho^{-1}
 \sum_{(h,z)\in\mathcal T_\rho}\sum_j
 \log\pi_{\theta_\rho}(z_j\mid h,z_{\lt j}).
\end{aligned}
```

构造 DS 数据时，强模型找能让下一轮任务变好的动作；若打平，只收仅影响 Buffer 或 Rulebook 的候选。keep 本身不作目标。强模型为学生出题时只看当前和历史，为教师出题时还看已录制的后续交互。指令要求教师不要把只有未来才知道的事实写进去。下一轮即时效用的原文公式用 $`J(P;C)`$ 表示以画像 $`P`$ 在交互块 $`C`$ 上的任务误差，$`P_t(d_t)`$ 为应用动作后的画像。

```math
\begin{aligned}
r_t(d_t)&=J(P_{t-1};C_{t+1})-J(P_t(d_t);C_{t+1}),\\
R_t&=\begin{cases}-1&\text{invalid list}\\
r_t(d_t)-n_{\rm skip}/n_{\rm act}&\text{otherwise},
\end{cases}\\
A_t&=(R_t-\mu_{\mathcal B})/\sigma_{\mathcal B}.
\end{aligned}
```

$`n_{\rm act}`$ 是提议动作数，$`n_{\rm skip}`$ 是未生效数，keep 的惩罚为零。$`\mu_{\mathcal B},\sigma_{\mathcal B}`$ 是批内奖励均值和标准差。每状态只采一条，所以组基线来自不同状态而非同题多条。Amazon 的 $`J`$ 是 MAE 加 RMSE，标签任务为 0–1 错误，回答任务为 1 减方面评分。**本文算例。** 旧画像误差 0.60，新画像 0.50，两个提议动作有一个跳过，奖励为 $`0.10-0.50=-0.40`$。若批均值 −0.10、标准差 0.20，则优势 −1.5；直接奖励在此更强调执行有效。只延后一个假设而画像不变时 $`r_t=0`$，教师仍能指导具体写法。

令 $`p_{tj}=\pi_\theta(\cdot\mid h_t,z_{t,\lt j})`$，$`q_{tj}=\pi_T(\cdot\mid h_t,z_{t,\lt j},X_{u,>t})`$，其中 $`X_{u,>t}`$ 为该用户已录制的后续。$`I_t`$ 是语法允许多个选择的管理位置，固定标点、结束词、超预算操作不进 KL。$`D=1024`$ 是固定 token 除数，$`\alpha=0.5`$ 调节两损失。$`w_{tj}`$ 是训练和采样引擎对同词概率的比率，上限 3，反向时固定。

```math
\begin{aligned}
L_{\rm KL}&=\frac{1}{|\mathcal B|D}\sum_{t\in\mathcal B}
       \sum_{j\in I_t}\mathrm{KL}(p_{tj}\Vert q_{tj}),\\
L_{\rm task}&=-\frac{1}{|\mathcal B|D}\sum_{t\in\mathcal B}
       A_t\sum_j w_{tj}\log p_{tj}(z_{tj}),\\
L_{\rm POPD}&=\alpha L_{\rm task}+(1-\alpha)L_{\rm KL}.
\end{aligned}
```

反向 KL 展开为 $`\sum_v p(v)[\log p(v)-\log q(v)]`$，学生现在押注的高概率词决定惩罚密度。若某候选更新在同一动作前缀被教师赋近零概率，调低它可减小损失。固定 $`D`$ 使单 token 的系数不会因别的动作变长而被进一步稀释。截到输出上限的整条列表不入两项。

### 数据、成本与实现

Amazon Books 评分、LaMP-2 标签和 LaMP-QA 回答，以用户分组切分双专业化、POPD、下游任务模型和验证/测试。Amazon 两个管理训练拆分各 400 用户，LaMP-2 各 129，LaMP-QA 各 400；初始化用前五次交互。Qwen3.5-4B 是教师、学生和下游骨干，GPT-6.1-sol 低推理档提供 DS 目标。初期 LoRA rank 32、alpha 64、dropout 0.05、batch 16、学习率 0.0001；POPD 用户批 16、学习率 0.00001、最多两 epoch，验证早停。画像预算 128/128/256，Buffer 和 Rulebook 各 1,024。训练设备及时长未明确给出，推理管理器单次输入约 2,702/2,817/3,337 tokens，每轮只调用一次，不含下游预测。[成本原表](https://arxiv.org/pdf/2611.11204v1#page=11)

```text
用有无未来输入的强模型分别起草合法更新，按 keep 对照筛选
用两套目标分别监督初始化普通学生和未来教师
普通学生在同一个在线状态只采一组动作，按规则执行
下一轮错误差减跳过惩罚，批内标准化形成任务优势
固定教师把未来只加在自身前缀，监督学生真实动作的决策词
部署只将正式画像传给下游，管理器随当前记录更新三份状态
```

### 实验、消融与复现

![原文 UAPM Table 2 同画像预算主结果](assets/uapm-table2.png)

**原文 Table 2（PDF 第 6 页）。** 上方对照共享骨干和画像预算，双横线后的 Full History 读取更多内容。UAPM 的 Amazon MAE 0.5801，对最强同预算 TRIPLE 0.5940；LaMP-2 Acc 0.5313，对 LettinGo 0.5063；LaMP-QA 方面分 0.4163，对 RLPF 0.4023。Full History 在 Amazon 和 LaMP-QA 分别更好。关注每项箭头方向，表中短下标是三次采样波动，匕首是配对检验结果。[原表](https://arxiv.org/pdf/2611.11204v1#page=6)

![原文 UAPM Table 3 角色与训练阶段消融](assets/uapm-table3.png)

**原文 Table 3（PDF 第 7 页）。** 将能看未来的诊断行与部署行分开。两路初始化全去除，LaMP-2 Acc 0.4830；仅去普通学生初始化 0.4875；仅去未来教师初始化 0.5172；完整 0.5313。共用一个多任务模型为 0.5148。Table 4 去掉 Buffer 和 Rulebook 后为 0.4818。[原表](https://arxiv.org/pdf/2611.11204v1#page=7)

![原文 UAPM Table 5 散度和教师信息消融](assets/uapm-table5.png)

**原文 Table 5（PDF 第 8 页）。** LaMP-QA 完整反向 KL 为 0.4163，前向 0.3993，JSD 0.3937，仅任务奖励 0.3916，移除未来 0.3846。部署仍需维护用户状态并隔离使用权限。复写时保留按用户隔离、固定下游训练条件及未来指令；作者未公开已训练管理器权重，未来可见性也不是实际部署能够复制的资源。[原表](https://arxiv.org/pdf/2611.11204v1#page=8)

<a name="paper-route"></a>
## 5. Route to Remember｜用在线自蒸馏写入事实，再用证据读出

**原文** [Route to Remember: Adaptive Memory Selection for LLM Agents](https://arxiv.org/abs/2611.05636)，2026-11-03 21:21 UTC，次日北京时间。[v1 PDF](https://arxiv.org/pdf/2611.05636v1)。未核实作者专用代码。论文没有单列架构图，以下用原文公式和伪代码解释流程，并保留原实验图。

### 从会话到权重，再从权重到可核验答案

对每个用户每个完整会话，模型先提取带时间戳的叙述句。文本系统存这些句子；权重系统把同一批句子转成三类训练题：对同一个事实换问法、给错误前提让模型纠正、问一个没有记录的属性让模型拒绝。依次训练该用户持续保留的 LoRA，问题本身进学生，当前和最近能装进预算的记忆点才进冻结教师。这一设计让一个学生长期累积，而教师每次依赖一个有边界的文本窗口。用上次训练学生代替教师的对照在长时间上积累错误，正文使用固定基座。

推理先由权重学生写候选。系统对候选和原问题分别做检索，依据候选检索到的证据把主张判为支持、冲突或缺证。支持则原答保留；其余将双路证据合并，原基座不挂用户适配器、按时间戳重新回答。文本库整理替换过时值，降低同一事实改写产生的冲突。

### 公式、推导与例子

设 $`q`$ 为增强题池中的问题，$`M_t`$ 为第 $`t`$ 会话的近期记忆窗口，$`y=(y_1,\ldots,y_T)`$ 为普通学生生成的一段回答，$`i`$ 为其中位置。冻结教师 $`\pi_0`$ 与学生 $`\pi_\theta`$ 仅输入不同。原式 (1) 按有效回答 token 求和；不引入额外验证器奖励。

```math
\begin{aligned}
p_i(v)&=\pi_\theta(v\mid q,y_{\lt i}),\\
q_i(v)&=\pi_0(v\mid q,M_t,y_{\lt i}),\\
L(\theta)&=\mathbb E_q\mathbb E_{y\sim\pi_\theta(\cdot\mid q)}
             \sum_i \mathrm{KL}(q_i\Vert p_i),\\
\mathrm{KL}(q_i\Vert p_i)&=\sum_v q_i(v)\log\frac{q_i(v)}{p_i(v)} .
\end{aligned}
```

$`v`$ 遍历下一 token 候选。给定学生轨迹并冻结教师，分解可得学生的软交叉熵减教师固定熵。若教授的候选概率是 0.8 和 0.2，学生给 0.5 和 0.5，当前 KL 约 0.193 nat；该位置第一词的未裁剪交叉熵梯度为 $`0.5-0.8=-0.3`$，梯度下降会提高其 logit。监督来自教师在相同前缀对候选分配的质量，学生仍可能在序列之后产生错误。

**本文形式化。** 令 $`D_q=\mathrm{TopK}(q)`$、$`D_y=\mathrm{TopK}(\hat y)`$ 为原题和权重候选分别检索到的句子集合，$`V(\hat y,D_y)`$ 是三分类验证，$`G_0(q,D)`$ 是无适配器的基座生成器。路由可写为

```math
\hat a=\begin{cases}
\hat y, & V(\hat y,D_y)=\text{supported},\\
G_0(q,D_q\cup D_y), & \text{otherwise}.
\end{cases}
```

问法与记录间存在表述差异。比如问一个用户后来倾向哪种封面，权重答出“蓝色”，候选检索找出一条带日期的“后来改成绿色”，验证便拒绝原候选。重答读两路证据及时间戳，最终选择较新信息。若文本库也没有相应记录，重答可以拒绝；这取决于检索与记录准确性。原论文对照中，在检索前用固定拒绝串做置信探针，对“能否回答” AUC 0.918，但对“这次答得对不对”约 0.516，因此不能直接替代对候选的核验。

### 数据、实现与资源

HaluMem-Long 的报告主结果为 8 用户、1,438 条原生问答。基准总体 20 用户，每人 109–136 会话；留存曲线另在老化 20、40、60、80 会话重复原题，不能与初见题混成主均值。LoCoMo 是独立复查。主模型 Qwen3.5-9B，4B 和 27B 补充。每用户 LoRA rank 64、alpha 128，每会话 30 轮，每轮 60 个学生问题，共 1,800 个采样。教师窗口上限 12,000 字符，当前会话保留、完整丢最老会话。Qwen3-Embedding-0.6B 做余弦 top-5 检索，Claude Sonnet 4.6 判正确、幻觉、遗漏。H200 上原论文 Table 2 报整套评测的读阶段 GPU 小时：仅权重 1.0、MemOS 0.9、混合 1.8、全文 23.4。相应读输入为 326K、1.7M、1.3M、1.07B token。构造权重记忆的提取与增强合计输入约 106.7M token，额外蒸馏训练不在上述读阶段 GPU 小时内，训练 GPU 小时未给出。[读写成本表](https://arxiv.org/pdf/2611.05636v1#page=6)

```text
给新会话抽取带时间戳的事实，合并到文本库存
生成改写、错误前提和无答案问题，保持用户适配器连续累积
学生仅看题采答案，冻结的近期记忆教师在相同前缀评分
对回复 token 做前向 KL，更新当前用户的 LoRA
读取时先用 LoRA 给候选；检索原题与候选两个键
核验有证据则保留，否则只用文本证据和基座重新回答
```

### 原实验读图、消融与局限

![原文 Route to Remember Tables 1 和 2 主结果及读写成本](assets/route-tables12.png)

**原文 Tables 1–2（PDF 第 6 页）。** 上表各题类及总体读 Correct%，下表输入和输出 token 为合计，GPU 小时是读阶段。相同增强数据下 SFT 36.9%、OPSD 59.9%，MemOS 47.8%、全文提取记忆 51.9%、原始对话 51.3%。验证后重答的 VtR 66.1%，记忆边界拒答 99.4%，但冲突类从 76.0 降到 66.1。不能把总体改善套到所有类别。[原表](https://arxiv.org/pdf/2611.05636v1#page=6)

![原文 Route to Remember Figures 1 和 2 留存与跨基准](assets/route-figs12.png)

**原文 Figures 1–2（PDF 第 7 页）。** 左图横轴是距离首次可答的会话数，纵轴正确率。全文方法在关键会话滑出窗口时骤降，OPSD 从 59.9 降到 80 会话的 32.4，MemOS 同期为 40.1，VtR 为 48.4。右图是独立 LoCoMo，按方法比较总体，OPSD 46.9、VtR 60.4、提取文本 46.4。[原图](https://arxiv.org/pdf/2611.05636v1#page=7)

![原文 Route to Remember Figure 3 置信度诊断](assets/route-fig3.png)

**原文 Figure 3（PDF 第 9 页）。** 左图正确和错误候选的固定串信心直方图重叠；右图红色为正确性判别、蓝色为可答性，两目标分开读。论文此处支持先看生成答案再核验的动机。[原图](https://arxiv.org/pdf/2611.05636v1#page=9)

![原文 Route to Remember Tables 4 和 5 秩与增强消融](assets/route-tables45.png)

**原文 Tables 4–5（PDF 第 13 页）。** 在混合各老化年龄的 4,428 题上，rank64 整体 39.5、rank128 37.2。移除无答案增强后，记忆边界从 88.4 降到 0.8 或 3.4，且幻觉约 60%。这些数字不与原生 1,438 题横比。八用户和模型裁判的结果外推有限；长时间写成本、适配器访问隔离、记忆删除、真实用户属性冲突都未作生产验证。复写先固定每轮问答池、教师窗口截断和各年龄协议，然后对比模型裁判与人工判分。[原表](https://arxiv.org/pdf/2611.05636v1#page=13)

## 补充阅读

- **入门。** 先看学生侧在线采样与词级监督的示例，以及如何在训练接口里选散度。[Thinking Machines Lab 作者博客](https://thinkingmachines.ai/blog/on-policy-distillation/) · [Hugging Face TRL 蒸馏官方文档](https://huggingface.co/docs/trl/distillation_trainer)
- **基础公式。** 用概率、对数概率、KL 与组相对优势的接口对照本文的符号。[PyTorch KLDivLoss 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html) · [Hugging Face TRL GRPO 文档](https://huggingface.co/docs/trl/grpo_trainer) · [PPO 原论文](https://arxiv.org/abs/1707.06347)
- **继续读原始方法。** 先看固定教师怎样在学生生成的前缀上监督，再读同模型有无参考的做法。[GKD 原论文](https://arxiv.org/abs/2306.13649) · [Self-Distilled Reasoner 作者代码](https://github.com/siyan-zhao/OPSD)
- 本期论文的作者专用训练仓库均未核实到可访问实现，精读列出了原始方法与复写条件。UAPM 可对照所用模型的官方技术说明。[Qwen3.5 官方文章](https://qwen.ai/blog?id=qwen3.5)
