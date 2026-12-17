# CCF-A/B 论文日报 2026-12-17 | 长上下文中的记忆、状态压缩与混合注意力

## 快速导读

**1. Intrinsic Entropy 研究为什么上下文更长，模型的预测反而可能变差。** 作者把误差拆成两部分。一部分来自没看到线索，读得越多越容易补齐；另一部分来自模型学不会怎样处理更多线索。作者用中间表示衡量新增信息，改变训练语料的规模，再用不同位置的问答案例检查这个取舍。[查看精读](#user-content-paper-entropy)

**2. Markov to Laplace 研究 Mamba 能不能从一串新输入里自己摸清转移规律。** 作者每条序列换一套规则，迫使模型从眼前的例子学。短卷积认出刚读到的词元组合，循环状态为每种组合积攒后续出现次数，读出时再给没见过的事件留一点概率。[查看精读](#user-content-paper-markov)

**3. Temporal Superposition 研究一小块循环记忆如何同时存下不同时间到达的信号。** 作者让网络在固定延迟后复述输入，观察同一条信息随时间在记忆里转向哪里。信号稀疏时，网络能把尚未轮到输出的信号放进暂时读不到的半边空间，并在需要时转回来。[查看精读](#user-content-paper-memory)

**4. COMPRESSM 研究能否在训练中把没发挥作用的状态删掉。** 作者先训练一个较宽的状态空间模型，定期测量哪些状态既能被输入改变，也能影响输出，再重新排列并删除最弱的状态。删过头时，带验证集检查的版本会回到上一个检查点。[查看精读](#user-content-paper-compress)

**5. HALO 与 HypeNet 研究怎样把已有的大语言模型改成更适合长文本的混合架构。** 作者先为每层注意力培养一个循环替身，再逐层替换测试，找出哪几层对远距离查找最重要。保留这些层，用循环层替代其余层，最后让整个模型跟着老师练习，并在较长的输入上微调。[查看精读](#user-content-paper-halo)

## 篇目与核验

| 论文 | CCF／展示 | 可核验公开日期 | 引用 |
| --- | --- | --- | ---: |
| [Intrinsic Entropy of Context Length Scaling in LLMs](#user-content-paper-entropy) | A · Oral | 2025-02-03（arXiv v1） | 31 |
| [From Markov to Laplace: How Mamba In-Context Learns Markov Chains](#user-content-paper-markov) | A · Oral | 2025-02-14（arXiv v1） | 16 |
| [Temporal superposition and feature geometry of RNNs under memory demands](#user-content-paper-memory) | A · Oral | 2025-11-11（会议日程） | 4 |
| [The Curious Case of In-Training Compression of State Space Models](#user-content-paper-compress) | A · Poster | 2025-10-03（arXiv v1） | 8 |
| [Hybrid Linear Attention Done Right: Efficient Distillation and Effective Architectures for Extremely Long Contexts](#user-content-paper-halo) | B · Poster | 2026-01-29（arXiv v1） | 22 |

全部为 2026 年正式主会论文，4 篇 CCF-A、1 篇 CCF-B，3 篇 Oral、2 篇 Poster。ICLR 的 Oral 可有配套海报，展示类型按官方 Oral 主记录登记。引用取北京时间 2026-12-17 的 OpenAlex 快照，用于同主题排序参考。实验数据来自正式论文，手算和明示换算由本期给出。代码仅做静态阅读。

[CCF 第七版正式目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR Oral](https://iclr.cc/virtual/2026/events/oral) · [ICLR Poster](https://iclr.cc/virtual/2026/events/poster) · [EMNLP 官方日程](https://2026.emnlp.org/program/)

<a name="paper-entropy"></a>
<a name="user-content-paper-entropy"></a>

## 1. Intrinsic Entropy 从损失拆解上下文长度

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/864d824058f11e1931b2cbef549ead2d-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10006783) · [作者代码](https://github.com/JingzheShi/NLPCtlScalingAndBounds)

### 更多线索带来什么，模型能用上多少

预测下一个词元时，旧文字可能是有用线索，也会让训练要拟合的情形更多。令 $`Y`$ 为目标词元，$`X_\ell`$ 为最近 $`\ell`$ 个词元，$`P_\ell`$ 为真实的条件分布，$`Q_\ell`$ 为模型预测。交叉熵可以按每个给定前缀拆成两项。

```math
\begin{aligned}
\mathbb E[-\log Q_\ell(Y\mid X_\ell)]
&=H(Y\mid X_\ell)
+\mathbb E_{X_\ell} D_{\mathrm{KL}}(P_\ell\|Q_\ell),\\
H(Y\mid X_\ell)-H(Y\mid X_{\ell+1})
&=I(Y;X_{\ell+1}\mid X_\ell)\ge 0.
\end{aligned}
```

第一行在对数内加减 $`\log P_\ell`$。第一项是这个窗口约束下的 Bayes 风险，第二项是容量、数据、训练共同造成的近似误差。第二行的 $`I`$ 是条件互信息，衡量多看到的内容还能降低多少不确定性。论文用模型最后一个位置的隐藏向量分布定义表示空间的内禀熵 $`S`$，假设可用于下一词预测的信息与 $`S`$ 近似线性。实验用高斯核密度估计，也提供基于谱的估计。$`S`$ 取决于表示和估计器，和词表条件熵有不同定义。

论文用 $`C_0+C/\ell^\gamma`$ 拟合 Bayes 风险的代理量，用 $`C_1+A(\ell)/D^{\alpha(\ell)}`$ 概括近似误差，$`D`$ 是训练数据规模，$`\alpha`$ 随内禀维度上升而下降是模型假设。若第一项边际改善逐渐变小、第二项的边际代价占上风，最优长度出现在两者斜率抵消的位置。是否真的有内部最优点仍取决于斜率是否相交。

**手算。** 用本文演示损失 $`1+1/\ell+0.04\ell`$。其导数是 $`-1/\ell^2+0.04`$，在 5 为零。长度 2、5、10 的损失分别 1.58、1.40、1.50。若近似代价系数减半，最优长度约 7.1。示例展示斜率的作用，单位可以理解成某个固定块的长度。

![上下文风险分解与验证曲线](assets/entropy-fig1.png)

图 1-1（原 Fig. 1，物理第 2 页）。左图是两项风险的示意，中图是等数据组内减去最小交叉熵后的 OpenWebText 结果，右图是改变可见跨度后的 RULER CWE 错误率。中图的纵轴不能当作原始验证损失。

```text
过滤 OpenWebText 中够长的文档，先切训练与验证
对同一训练 token 预算扫窗口长度，训练同结构 GPT-2 变体
并行抽取强模型的最后位置表示，估计各窗口的表示熵
在固定模型上截取不同可见窗口，读取问答和信息提取结果
```

### 数据、证据和适用边界

自然语言包含 200M–750M token 的 OpenWebText 子集，验证集 134M。训练模型用 GPT-2 架构，12 头、宽度 768、12 层减至 6 层。AdamW 学习率 0.0006、权重衰减 0.1、预热 1,000 步。相同 token 预算的窗长用同迭代数，附录按每约 0.1M token 一次迭代计。Fig. 1 和 Fig. 15 实验合计约 300 MI-250X GPU-hours（8 卡环境），内禀维度测量另最多约 100 卡时。未给单个运行峰值显存、实际费用或所有实验的独立墙钟。另有在预先指定的任务和控制位上生成的合成数据，便于与可计算的 Bayes 模型比较。训练目标是交叉熵，无外部奖励。

![强模型交叉熵和表示熵](assets/entropy-fig2.png)

图 1-2（原 Fig. 2，物理第 5 页）。Llama-3.1-8B、Qwen3-8B-Base、RecurrentGemma-9B 各在 OpenWebText 子集上估计。前两条拟合相关系数为 −0.9888、−0.9960，第三条的 −0.9967 排除了 3 个短上下文、高损失点。横轴噪声和不同模型斜率不宜忽略。

![按答案距离加权的问答对照](assets/entropy-fig4.png)

图 1-3（原 Fig. 4，物理第 6 页）。改变被问到的文档距离分布后，对照同一任务的左右两面板，前者看准确率峰值，后者看估计表示熵。更偏向近处证据的任务在更短的窗口达到峰值。

作者用强模型交叉熵近似 Bayes 风险，短上下文离群点提醒两者仍有差距。任务的截断方法与真实检索场景也不同。代码中的 nanoGPT 训练与合成验证入口可分别重建，跨模型和数据分布复用最优长度需重新测量。

<a name="paper-markov"></a>
<a name="user-content-paper-markov"></a>

## 2. Markov to Laplace 从历史里学习一套新转移表

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8fef8a350b54e18758ea546bc984ba28-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10007752) · [作者代码](https://github.com/Bond1995/Markov-Mamba)

### 将上下文学习变成可以核算的计数

给定二值序列，每条输入由一张随机转移表产生。$`k`$ 阶 Markov 意味着下一位置只取决于最近 $`k`$ 个符号，但每条序列的转移表在推理前未知。对每个上下文串 $`c`$，相应真实转移行从对称 Dirichlet 先验 $`\mathrm{Dir}(\beta\mathbf 1)`$ 采样。已观察到在 $`c`$ 之后出现 $`j`$ 的次数为 $`n_j`$，计数总和为 $`n`$。乘上样本似然，把先验的概率幂次逐格加上 $`n_j`$，得到后验预测。

```math
p(j\mid c,\mathrm{history})=\frac{n_j+\beta}{n+2\beta}.
```

二元分母的 $`2\beta`$ 来自两种后继，字母表有 $`S`$ 种时是 $`S\beta`$。用交叉熵作损失时，预测等于这个后验预测可令额外 KL 为零。**手算。** 看到同一模式后 3 次为 1、1 次为 0。取 $`\beta=1`$，下一位是 1 的概率为 4/6，是 0 为 2/6。对未出现的上下文，两种后继各为一半。

Mamba 的一层状态包含记忆矩阵 $`H_t`$。$`a_t`$ 是旧状态衰减，$`\widetilde x_t`$ 与 $`b_t`$ 的外积提供写入，$`c_t`$ 决定读哪一列。三者跟局部卷积结果有关。

```math
H_t=a_t H_{t-1}+\widetilde x_t b_t^\top,\qquad y_t=H_t c_t .
```

在构造中，窗口 2 能同时看一个前驱与当前符号，使外积对应一项转移计数。读出向量选中当前上下文关联的计数，再加先验和平滑归一化。Theorem 1 对任意有限字母表的一阶链给出精确构造（$`N=S,d=2S,e=1,w=2`$），使用一范数归一化的 MambaZero。较高阶用训练实验验证。有限精度递归的下界随二元上下文数量指数增长，避免把固定状态误解为无限精确记忆。

![Mamba 后验预测与深度对比](assets/markov-fig1.png)

图 2-1（原 Fig. 1，物理第 2 页）。左图固定一条测试序列，看逐位置预测与 add-β 是否重合；右图看不同 Markov 阶数的 L1 误差，误差带为五次运行标准差。不同架构的深度和卷积配置会影响结果。

![Mamba 架构图](assets/markov-fig2.png)

图 2-2（原 Fig. 2，物理第 4 页）。输入先嵌入，再经 Mamba、MLP 和线性层预测下一符号，短卷积负责为循环写入准备局部信息。

```text
每条输入先随机生成一张转移表，再在线采样序列
逐位置预测下一符号，用所有位置的交叉熵更新
测试时冻结参数，比较同一历史下的 Mamba 和精确平滑
消融移除卷积，或随 Markov 阶数改变卷积窗
```

### 同一合成流程下对比，另看真实语言

Mamba-2 合成主配置一层、一头，长度扫 128／256／512，嵌入维度 2–32，卷积窗 2–6。批量从 16、32、64、128、256 中搜索，AdamW 学习率 0.001，余弦调度，10,000 次迭代，五次重复。附录 F 报单次实验用一张 A100、约 10–60 分钟，相当于本文换算约 0.17–1.00 GPU-hours／次。总扫参卡时、峰值显存和费用未披露。代码按随机阶数、状态或切换任务分目录。

![局部卷积和 Markov 阶数消融](assets/markov-fig3.png)

图 2-3（原 Fig. 3，物理第 6 页）。左侧是在相同随机链任务上比较有卷积、去卷积及简化版对最优损失的差距。右侧比较固定阶数下各卷积窗，读图时按同阶同窗比较。短窗下其他机制有时能弥补一部分，不能把最佳窗解释为对所有结构的必要条件。

真实语料 WikiText-103 中，Mamba-2 约 14.54M 参数，加卷积时困惑度从 30.68 降到 27.55；Transformer 约 14.46M 时从 29.28 到 28.67。受控合成实验能揭示计数机制，真实语料的困惑度变化只能说明卷积在该配置有帮助。

<a name="paper-memory"></a>
<a name="user-content-paper-memory"></a>

## 3. Temporal Superposition 解释循环网络怎样暂存和忘记

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/bfcb583d225b1db8d3ca2331f6785774-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10011280) · [作者代码](https://github.com/kashparty/iclr-rnn-superposition)

### 时间也会挤占表示维度

让网络在 $`k`$ 步后复述输入 $`x_{t-k}`$，同一个时刻要保存多个“不同年龄”的输入。线性递归从 $`h_0=0`$ 展开时，每条输入所占的状态方向可用矩阵幂表示。

```math
h_t=\sum_{s=0}^{t-1} W_h^s W_x x_{t-s},\quad
w_s=W_h^s W_x,\quad
\widehat y_t=\sigma_y(w_y^\top h_t).
```

$`W_h`$ 每过一步转换旧状态，$`W_x`$ 写入新的输入，$`s`$ 是年龄，$`w_y`$ 是读出，$`\sigma_y`$ 可取恒等或 ReLU。在线性标量情形，设 $`a_s=w_y^\top w_s`$、$`b_s=a_s-\mathbf 1[s=k]`$，目标误差是各项 $`b_s x_{t-s}`$ 之和。若不同时刻输入独立同分布，令 $`m`$ 与 $`v`$ 为含零活跃掩码后的均值和方差，平方再取期望给出

```math
\mathbb E[(\widehat y_t-y_t)^2]
=v\sum_s b_s^2+m^2\left(\sum_s b_s\right)^2 .
```

第二项展开有交叉乘积。本期这个直观形式对应论文对目标误差、非目标投影、均值补偿和组合干扰的拆解。ReLU 读出时，负的单个投影被截成 0。若活跃输入概率为 $`p`$ 且足够稀少，两个输入同时活跃的概率是 $`p^2`$，所以压低非目标的正投影有明显收益。同一半空间并不保证多个不同符号或连续特征的组合也安全。

**手算。** 延迟一轮，令读出为 (1,0)，当前未到期信号方向是 (−0.5,1)，到期方向是 (1,0)。只有未到期信号时 ReLU 输出 0；只有到期信号时输出 1；两条都等幅活跃时输出 0.5。这同时展示了为什么稀疏时受益，以及重叠活跃时仍会出现干扰。

![时间表示和两种干扰](assets/memory-fig1.png)

图 3-1（原 Fig. 1，物理第 3 页）。看同一特征在不同年龄占不同方向，以及单条非目标投影和多条叠加怎样误触发读出。空间叠加对应不同输入特征互相影响。

```text
用 Bernoulli 掩码控制活跃时刻，构建延迟复述序列
以平方误差监督到期输入，训练线性、非线性或 ReLU 读出模型
沿时间单独注入一个输入，测它在各年龄的状态方向
扫描稀疏度，记录投影、谱半径、角度和训练损失
```

### 何时会出现几何转变

主图采用二维隐状态，标量输入／输出隔离时间效应；补充实验有 5 或 10 维输入及最高 100 维隐状态的案例。作者用 Xavier 正态初始化和 AdamW 固定学习率 0.005，附录 I.4 中许多实验将数据分 1,000 批并按 EMA 训练损失选模型。图与图的训练总步不同，例如 Fig. 2 显示至约 50,000 次迭代。模型规模以矩阵维度报告；在最小二维、标量输入输出、未绑权重且无偏置配置中仅 8 个权重标量，是本文按结构计数。原文未找到具体卡型、峰值显存、墙钟、总卡时和费用。

![损失拆解和三个延迟的线性几何](assets/memory-fig2.png)

图 3-2（原 Fig. 2，物理第 6 页）。二维线性 RNN 的三步延迟任务。上面将理论拆解与实际训练损失叠加，下面看每个年龄的投影如何先对齐、再散开，及最后螺旋结构。

![稀疏度下的几何变化](assets/memory-fig4.png)

图 3-3（原 Fig. 4，物理第 7 页）。七步延迟、每个稀疏度训练 1,000 个二维 SSM，整理 EMA 损失最低的 50 个。看下图任务相关方向扫过的角度与上图谱半径，稠密约 90°、稀疏约 270° 的配置是作者在该扫描观察到的两类机制。

ReLU 读出鼓励把未到期信号放到读不到的区域。若递归本身也有非线性，可把已经无用的方向送入下一步被截断的区域。此结论来自受控任务及模型族，不宜直接推广到现代 LLM。代码是按图发布的 Notebook。单篇首发时间未核实，归档日期采用 ICLR 公布的公开讨论开始日。

<a name="paper-compress"></a>
<a name="user-content-paper-compress"></a>

## 4. COMPRESSM 在训练中降低状态空间阶数

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/b57ec011a4a1c0c97fdc7ccebb672db4-Abstract-Conference.html) · [ICLR Poster](https://iclr.cc/virtual/2026/poster/10009997) · [LRU 代码](https://github.com/camail-official/compressm) · [Mamba 附录代码](https://github.com/phnazari/compreSSMamba)

### 同时测量能写入和能读出

状态空间层的线性核心将新输入记入 $`h_t=Ah_{t-1}+Bx_t`$，输出 $`y_t=Ch_t+Dx_t`$。如果某个状态几乎写不进去，或者变化无法被输出看到，它的贡献就有限。直接按某个权重大小删状态会受状态坐标变换影响。作者借用控制理论中的平衡截断，找出输入和输出都在乎的方向。

```math
\begin{aligned}
P &= A P A^\ast + BB^\ast,\\
Q &= A^\ast Q A + C^\ast C,\\
\sigma_i&=\sqrt{\lambda_i(P^{1/2}QP^{1/2})},\\
r&=\min\left\{k:\ \sum_{i=1}^{k}\sigma_i
             \ge (1-\tau)\sum_{i=1}^{n}\sigma_i\right\}.
\end{aligned}
```

$`A`$ 是状态转移，$`B`$、$`C`$ 是写入和读出，$`D`$ 是直连，$`\ast`$ 是共轭转置。稳定条件 $`\rho(A)\lt1`$ 使状态的影响随迭代衰减。将第一式反复代入得到 $`P=\sum_{j\ge0}A^jBB^\ast(A^\ast)^j`$，$`Q`$ 同理累加当前状态对未来输出的影响。两者合成的谱给 Hankel 奇异值，按降序排，$`n`$ 是原阶数，$`\tau`$ 是允许丢弃的总权重比例。平衡坐标使两个 Gramian 都对角且取同一组 $`\sigma_i`$；再做行列截断，$`D`$ 不变。经典平衡截断对单个稳定线性系统的输入输出误差上界是 $`2\sum_{i\gt r}\sigma_i`$，多层含非线性的分类表现仍需实测。

**手算。** 若平衡后的两条状态重要性是 1.00 和 0.08，$`\tau=0.1`$ 要保留至少 0.972，留第一条即够。单层上界为 0.16。若阈值 0.01，需保留 1.0692，两条都不能删。这里的数值是本文示例。

![COMPRESSM 平衡截断流程](assets/compress-fig1.png)

图 4-1（原 Fig. 1，物理第 3 页）。逐块取出线性系统后才做 Gramian、平衡和截断。状态阶数降低后，仍用原任务训练整网。

```text
用较宽的 LRU 开始分类训练
在预定检查点求每块 Gramian 与 Hankel 奇异值
找保留能量达标的最小阶数，换到平衡坐标，截断并更新同一模型
若用实用版：保存预截断检查点，短训后验证，退化就回滚
继续用正常分类损失训练，或直接以当前压缩结构推理
```

### 等最终阶数比较，留意无收益的数据集

作者在顺序 MNIST 和 LRA 的 CIFAR-10、ListOps、AAN、IMDB、Pathfinder 等训练 LRU，沿用数据加载器，报告五个种子和前三个运行的均值。CIFAR-10 用六块、隐藏宽 512、初始状态阶数 384、批量 50、180k 步。大多数任务在前 10% 预热四次尝试截断，并要求至少削掉约 5%。IMDB 先等待初始平台期，sMNIST 允许训练全程尝试。代码的训练器有定期谱计算和降阶钩子；压缩后重新构造适配状态形状。

![同阶 LRU 和容差消融](assets/compress-table1.png)

图 4-2（原 Table 1，物理第 8 页）。固定任务和列读状态阶数、动态压缩、从小阶数开始的基线。CIFAR-10 在平均 92.6 阶时为 85.7% 对 81.8%，原始 384 阶基线是 86.5%。AAN、Pathfinder 多数点持平或回落，收益随数据而变。

![CIFAR-10 阶数与训练速度](assets/compress-fig3.png)

图 4-3（原 Fig. 3，物理第 9 页）。灰色是从头固定阶数，彩色是训练中降阶。相对 384 阶未压缩训练，压到约 92 阶的 COMPRESSM 约 1.5×，直接从该阶数训练约 1.6×。两种速度只差少量，精度差约 3.9 个百分点。

附录 D 用单张 RTX 6000 对 LRU 的缩减和训练算子计时，整体尺寸与任务速度仍受实现和 GPU 影响。未找到全实验的逐项训练占卡时长、总卡时、实测峰值显存或费用。附录 E 还测选择性 Mamba，在 IMDB 将初始 128 阶降到约 14，训练约为原 128 阶的 4 倍快，与固定 16 阶的时间接近。LRU 和 Mamba 分别使用 JAX 与 PyTorch，不能把速度差完全归于架构。大语言模型仍缺同口径验证。早期弱的谱分量晚期可能变强，容差和验证集回滚只能减轻这种风险。

<a name="paper-halo"></a>
<a name="user-content-paper-halo"></a>

## 5. HALO 与 HypeNet 把已有 Transformer 改成混合模型

[正式论文](https://aclanthology.org/2026.emnlp-main.1946/) · [EMNLP 官方日程](https://2026.emnlp.org/program/) · [作者训练代码](https://github.com/thunlp/hybrid-linear-attention) · [模型集合](https://huggingface.co/collections/chen-yingfa/hypenet)

### 让一部分层查远处，其余层用固定大小的状态

标准注意力能直接查找很久以前的词元，但 KV 缓存随上下文增长。循环层可以保留固定大小的压缩状态，代价是远处线索可能变弱。HALO 用三段训练和一次挑层，把已训练的 Qwen3 迁移成 HypeNet。先复制各层的 Q、K、V 和输出投影来初始化循环候选。第一段冻结其他权重，以同一层输入让候选输出接近原层。然后每次只换一层，测回忆与常识推理表现，保留损害长期回忆较大、对常识损害相对较小的原注意力层。再整网蒸馏，最后用较长上下文微调。

```math
\begin{aligned}
L_i^{(1)}&=\mathrm{MSE}\bigl(Y_i^{\mathrm{teacher}},R_i(X_{i-1})\bigr),\\
s_i&=\frac{\max_j\mathcal R(M_j)-\mathcal R(M_i)}
          {\max_j\mathcal C(M_j)-\mathcal C(M_i)},\\
L^{(2)}&=D_{\mathrm{KL}}\bigl(p_{\mathrm{teacher}}\|p_{\mathrm{hybrid}}\bigr).
\end{aligned}
```

$`R_i`$ 是第 $`i`$ 层的循环候选，$`Y_i^{\mathrm{teacher}}`$ 和 $`X_{i-1}`$ 是教师层输出和输入。$`M_i`$ 是仅替换第 $`i`$ 层的模型，$`\mathcal R`$、$`\mathcal C`$ 分别是回忆与常识分，$`s_i`$ 是保留原层的排序指标。第二段用教师和混合学生的输出概率算 KL，第三段长文本微调沿用语言建模目标。**手算。** 若两项最好分都是 0.80，换甲层后分别是 0.60、0.78，分数为 0.20/0.02=10；换乙层后是 0.70、0.75，分数为 2。先保留甲层。公开评分脚本对可能为零的分母加 0.0000000001，并把比值上限设为 50。并列最高 CSR 或分数极接近时，应保留这两个实现细节。

HypeNet 对循环层用 RoPE、保留的全注意层用 NoPE。注意力在推理按位置 $`t`$ 放缩 logits，缩放量 $`\log_a(t+a)`$，其中 $`a`$ 以预训练文档损失选；位置长时增强聚焦。循环分支另加 QK 归一、解共享 KV 头和输出门，保留的注意力也加门。Lightning Attention 是主实验循环算子。

![不同混合转换流程](assets/halo-fig2.png)

图 5-1（原 Fig. 2，物理第 4 页）。实线盒要训练，虚线盒无训练。HALO 先做层对齐再选层，两个后续阶段各用 1B token；其他流程的总 token 包含各自论文的预算。

![HypeNet 架构及改动位置](assets/halo-fig3.png)

图 5-2（原 Fig. 3，物理第 5 页）。从左到右对照保留注意力与循环层，标号指出位置编码、QK 归一、KV 头和门的位置，循环分支的状态代替逐词元缓存。

```text
复制各注意层投影来初始化循环候选，逐层拟合教师输出
每次临时替换一层，以常识和回忆指标排序该层
保留得分靠前的注意层，其余用相应的循环候选
整网在短窗口做教师 KL 蒸馏，再用长窗口做语言建模微调
推理在保留的全注意层维护 KV，在循环层维护固定形状状态
```

### 转换开销、检索与速度的边界

学生从 Qwen3-1.7B／4B／8B 转成 2B／5B／9B 级别。FineWeb-edu 的 10B 子集随机抽样，对齐用约 320M token／20k 步，蒸馏用 1B／20k 步，两段窗长 512；长窗微调用 1B／500 步，窗长 16K。以 2B 学生为例，阶段学习率峰值依次 0.001、0.0001、0.00001。A800 表 8 报三段 10.0、43.4、37.7 卡时，共 91.1 卡时；挑层约 234M 推理 token 的卡时栏为 N/A。未披露完整总墙钟、峰值显存和实际费用。单卡 A800 的性能实验使用相同 batch 和不同优化内核，和上述训练计费口径不同。表 6 的 5B／9B 层计数行与总层数及 $`L/4`$ 的文字并不完全一致，复现应核对公开检查点配置。

![HypeNet 的长窗速度与常识表现](assets/halo-fig1.png)

图 5-3（原 Fig. 1，物理第 2 页）。左面板看 128K 的常识表现与显存折中，中间比较表现与吞吐，右侧看输出一词延迟随窗长的变化。512K 条件下论文报告最高 3.0× 解码、3.4× 预填充。1M 处 Qwen3 在指定 GPU 上显存不足。

![HypeNet 长上下文回忆对比](assets/halo-table2.png)

图 5-4（原 Table 2，物理第 7 页）。256K 的 NIAH-Single-2，2B HypeNet 为 86.2，1.7B 教师加 YaRN 为 19.2。Single-3 的 HypeNet 在 128K 只有 44.8，且用不同参数规模的 Jet-Nemotron 和 KL-LS 只能作预算与结果的横向对照。更可控的挑层比较见 Table 4：沿用 HALO 转换时，256K 平均成绩为 74.3，等间隔留注意层为 50.9。附录 Table 9 移除长窗微调后，128K NIAH 从 79.9 到 0.3。短窗表现、长窗搜索和键值保真的指标应分别看。

论文证据集中在 RULER 的合成查找及常识任务，长文理解、多证据推理和其他硬件上的吞吐需要独立检验。代码提供层分析、蒸馏和公开权重路径，复现时应以对应阶段的数据和模型配置为准。

## 背景阅读

- [信息论基础](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf) 介绍熵与条件信息。
- [Mamba 论文](https://arxiv.org/abs/2312.00752) 介绍选择性状态空间模型。
- [Deep Learning Book 循环网络章节](https://www.deeplearningbook.org/contents/rnn.html) 适合查递归展开与梯度。
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) 供对照全注意力。
- [本期原图、录用、代码与引用清单](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-17/assets/SOURCES.md)。
