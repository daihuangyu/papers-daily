# CCF A/B 论文精读 | 2026-11-29

## 快速导读

### 1. Mamba-3：让固定大小的状态容纳更复杂的变化

靠一份固定大小的状态读长序列，可以省下保存所有历史词的开销，但状态只会衰减时，很难追踪奇偶之类不断翻转的量。作者先让状态同时吸收前后两个时刻的输入，再让它可以旋转。最后把一次状态读写分给多路输入和输出，用显卡在等数据时闲着的算力处理更多信息。[查看精读](#paper-mamba)

### 2. ParaRNN：用并行求解替代逐词等待

普通循环网络在训练时也得等前一个位置算完。作者先猜一遍整条序列的状态，计算每个位置的预测与方程差多少，再把复杂方程在当前猜测附近化成容易合并的线性小问题。显卡成对合并这些问题，几轮修正得到所需状态。作者还改造了循环单元，让每个小问题足够省内存。[查看精读](#paper-para)

### 3. 长度泛化界：什么样的短训练能覆盖长测试

模型会做短序列题，长一些之后可能仍失灵，因为长序列带来了从没见过的输入组合。作者挑出几类结构明确的 Transformer，找出它们读长串时真正用到的统计信息。接着构造一条保留这些信息的短串，把短串上的误差传到长串，并用合成任务检验词表、周期和局部依赖改变后的趋势。[查看精读](#paper-bound)

### 4. Cartridges：用多种问法把常用文档装进小缓存

同一批文档反复被问时，维护完整文档缓存很贵。作者先把文档切成模型读得下的片段，让模型围绕不同片段自己提问和回答。再让读到原片段的模型当老师，训练一小组缓存向量复现它对同一对话的预测。上线以后，同一批文档的多种问题可以共用这个小缓存。[查看精读](#paper-cart)

### 5. LongFlow：边生成边挑出影响最小的缓存条目

推理模型写得越长，缓存占用越高。若每一步都回头重新统计哪些历史重要，压缩可能反而拖慢生成。LongFlow 看当前词将多少注意力给了每条历史，再看这条历史提供的信息有多强。它选影响估计最小的一项，把位置留给新词，同时让 GPU 尽量共用注意力计算中的数据。[查看精读](#paper-flow)

## 篇目与核验

| 论文 | 2026 年主会 | CCF | 展示 | arXiv v1 UTC | OpenAlex |
| --- | --- | --- | --- | --- | --- |
| Mamba-3 | ICLR | A | Oral | 2026-03-16 | 169 |
| ParaRNN | ICLR | A | Oral | 2025-10-24 | 27 |
| Quantitative Bounds | ICLR | A | Oral | 2025-10-30 | 12 |
| Cartridges | ICLR | A | Poster | 2025-06-06 | 114 |
| LongFlow | EMNLP | B | Poster | 2026-03-12 | 6 |

实收 5 篇，**4 A + 1 B，3 Oral + 2 Poster**。由 ICLR 与 ACL 主会论文集核验录用，展示由官方会议页及 EMNLP 官方排期分别核验。首发表列可复核的 arXiv v1 日期。LongFlow 较早的 ICLR 投稿版可辨认，但无法核定首次对外公开日，本期只按 EMNLP 正式录用归类。CCF 第七版正式目录物理页 57 和 58 分别列 ICLR A、EMNLP B。OpenAlex 查询日为北京时间 2026-11-29。全文仅阅读论文和可取得的实现，数字均明确区分作者实验与本文推演。[原文、代码与图源](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-11-29/assets/SOURCES.md)

<a name="paper-mamba"></a>

## 1. Mamba-3 | Improved Sequence Modeling using State Space Principles

### 从只看新输入到同时看区间两端

状态空间模型逐词更新历史的压缩状态。设 $`h_t`$ 为位置 $`t`$ 的状态，$`x_t`$ 为输入，$`A_t`$ 为衰减速率，$`B_t`$ 把输入写入状态，$`\Delta_t`$ 是步长，$`\lambda_t\in[0,1]`$ 决定对当前区间右端的权重。按这一步内的常数近似，旧状态自然乘以 $`\alpha_t=\exp(\Delta_t A_t)`$。若用积分因子求出输入项，区间末端贡献直接进入状态，区间起点贡献还会经历整步衰减。以两端作加权求积得到：

```math
\begin{aligned}
h_t&=\alpha_t h_{t-1}+\beta_t B_{t-1}x_{t-1}+\gamma_t B_tx_t,\\
\beta_t&=(1-\lambda_t)\Delta_t\alpha_t,\qquad
\gamma_t=\lambda_t\Delta_t .
\end{aligned}
```

$`\beta_t`$ 和 $`\gamma_t`$ 分别是上一词与当前词的写入系数。取 $`\lambda_t=1`$ 回到只用右端点的更新，取一半是经典梯形形式。在论文讨论的适当光滑性与权重条件下，梯形积分可比单端点更准确；可学习系数主要增加表达自由，不能把固定权重的阶数结论直接套到任意参数。

![Mamba-3 Figure 3](assets/mamba-fig3.png)

图 原文 Figure 3，ICLR 2026 论文集 PDF 物理页 25。左为 Mamba-2，右为 Mamba-3。顺输入投影、旋转与归一化、状态更新、门控和输出阅读。右图中 MIMO 投影可选，短因果卷积已从这个纯 Mamba-3 块去除。

### 旋转状态和多路投影

复数状态可用两维实数表示。设 $`\omega_t`$ 是相位速率，$`j^2=-1`$。传播因子 $`e^{(A_t+j\omega_t)\Delta_t}`$ 的实数形式是长度缩放乘二维旋转 $`R(\omega_t\Delta_t)`$。旋转矩阵可与同一平面的标量衰减交换，把相位累计进 $`B_t`$ 与读出投影 $`C_t`$，实现中用数据依赖的旋转嵌入，避免逐步显式构造大复数矩阵。把符号状态取为 (1,0)，遇到 1 时转 180 度、遇到 0 时保持，可准确记录累积奇偶。只乘正衰减做不到翻转。

MIMO 将每个头的单次外积改成多个外积的和。若状态为 $`N\times P`$，输入和写入投影各多一个秩轴 $`R`$，新项 $`B_t X_t^\top`$ 从 $`B_t\in\mathbb R^{N\times R}`$ 与 $`X_t\in\mathbb R^{P\times R}`$ 得到。状态大小仍是 $`N P`$，每步算术量上升。读出也沿该秩轴扩展。批量解码若受显存带宽限制，额外矩阵计算有机会被同一次状态读写掩盖。长序列预填充及训练不一定如此。

**手算。** 只看一个实数维度，令 $`h_{t-1}=4`$、$`\alpha_t=0.5`$、$`\Delta_t=1`$、$`\lambda_t=0.5`$，旧、新投影输入分别为 2、6。结果为 2 + 0.5 + 3 = 5.5。只用右端点得到 8，差额反映两者如何估计这段输入的累计效果。

```text
project tokens to input, write, read, step size, angle, gate
normalize write and read channels and add learned biases
rotate write and read channels using the cumulative phase
update state using old state and weighted endpoint inputs
read the state, gate outputs and apply the output projection
reuse fixed-size states and previous endpoint at decode time
```

### 效果、用量和复现口径

![Mamba-3 Table 1](assets/mamba-table1.png)

图 原文 Table 1，物理页 8。每个规模组都使用 100B FineWeb-Edu token。1.5B 的八项准确率均值，Transformer 55.4、GDN 55.8、Mamba-2 55.7、Mamba-3 SISO 56.4、MIMO 57.6。FineWeb-Edu 困惑度越低越好。开放书问答上 SISO 32.0，低于 Mamba-2 的 32.6。

![Mamba-3 Table 3](assets/mamba-table3.png)

图 原文 Table 3，物理页 9。左侧 440M 局部消融，完整更新 15.72 PPL，移除偏置后 16.49。右侧是短序列训、长序列测的形式语言任务；替换数据依赖旋转后，Parity 从 100.00 降到 1.56。两半的指标和模型大小不同。

![Mamba-3 Figure 2 and Table 4](assets/mamba-fig2-table4.png)

图 原文 Figure 2 和 Table 4，物理页 10。左图横轴是相对状态大小，纵轴是预训练 PPL。右表按 BF16/FP32、状态维度分列，数字是 batch 128、单张 H100、1.5B 的解码算子单步毫秒。状态大小为速度代理，右表也不是整机端到端延迟。

- **数据与目标。** Llama-3.1 分词器，2K 上下文，180M/440M/880M/1.5B，使用下一词预测损失，未使用 RL 奖励。主实验为 BF16。MIMO 秩为 4，收窄 MLP 配平参数，训练 FLOPs 仍较多。状态追踪另用长度课程、约 10,000 步、batch 256、最终长度 256，不能当作主预训练步数。
- **资源、代码与局限。** 作者还在单张 H100-SXM 80GB 上对比预填充和连续生成，MIMO 的预填充有额外成本。主训练卡数、墙钟、峰值显存、总 GPU-hours 与费用未找到完整披露。固定提交核查了 $`\Delta_t`$、相位、trap 门、SISO/MIMO 分支，以及 CuTe 单步入口。应先比短序列并行与单步状态是否一致，再测吞吐。纯模型长检索仍弱于全注意力，混合模型的归一化配置也会改变长上下文结果。[作者代码](https://github.com/state-spaces/mamba/tree/e9594ce1c732d97440f0332fdc43170a2294dbfa) · [作者解读](https://goombalab.github.io/blog/2026/mamba3-part1/) · [Mamba-2 基础](https://arxiv.org/abs/2405.21060)

<a name="paper-para"></a>

## 2. ParaRNN | Unlocking Parallel Training of Nonlinear RNNs for Large Language Models

### 用 Newton 修正整条序列

令 $`h_0`$ 为已知初始状态，$`h_l`$ 为第 $`l`$ 个隐藏状态，$`x_l`$ 是输入，$`f`$ 是 GRU、LSTM 或另一循环单元。把每步原要求 $`h_l=f(h_{l-1},x_l)`$ 叠成一组方程。猜测给定后，$`r_l=f(h_{l-1},x_l)-h_l`$ 是当前残差，$`J_l`$ 是 $`f`$ 对前态的 Jacobian。对 $`f(h_{l-1}+\delta_{l-1},x_l)`$ 取一阶泰勒项：

```math
\begin{aligned}
\delta_l&=J_l\delta_{l-1}+r_l,\qquad \delta_0=0,\\
(J_b,r_b)\circ(J_a,r_a)&=(J_bJ_a,J_b r_a+r_b),\\
h_l&\leftarrow h_l+\delta_l .
\end{aligned}
```

$`\delta_l`$ 为第 $`l`$ 位修正，复合先执行 $`a`$ 再执行 $`b`$。先后套两次线性式就得到中间那一行。复合满足结合律，因此可以用并行前缀扫描在约 $`\log_2 L`$ 轮内计算所有修正。$`L`$ 是序列长度，不能把并行轮数等同于总工作量。反传已经是线性递推，用沿反方向的 $`J_l^\top`$ 和各位置上游梯度组成一次扫描。

![ParaRNN Algorithm 1](assets/para-alg1.png)

图 原文 Algorithm 1，物理页 4。左边是 Newton 外循环，右边每一轮把跨度翻倍，组合 Jacobian 和残差。它描述循环层并行应用，实际网络还有全连接、因果卷积与门控残差等组件。

**手算。** 取标量非线性 $`f(h,x)=0.1h^2+x`$，$`h_0=0`$，三个输入都为 1，全部先猜 0。第一轮 Jacobian 都是 0，残差均为 1，修正后得到 (1,1,1)。第二轮残差 (0,0.1,0.1)，后两个 Jacobian 为 0.2，修正为 (0,0.1,0.12)。真值 (1,1.1,1.121)，还剩 0.001 误差。密集状态会产生大 Jacobian，作者把 ParaGRU 限制为对角，ParaLSTM 每个通道的一对状态用 2×2 块，存储由 $`O(Ld_h^2)`$ 降到 $`O(Ld_h)`$，同时削弱单层的跨通道混合。

```text
compute input projections for every sequence position
initialize a candidate hidden sequence
repeat for a small fixed number of Newton iterations:
    evaluate cell outputs and structured Jacobians in parallel
    solve the linear residual recurrence by prefix composition
    add the correction to each guessed state
use a reverse scan of transposed Jacobians for gradients
apply the next-token objective and update weights
```

### 速度与模型质量分别看

![ParaRNN Figure 1](assets/para-fig1.png)

图 原文 Figure 1，ICLR 2026 PDF 物理页 1。左侧随序列长度比较单个循环单元的逐步与并行应用，标出两种循环单元的 447 倍和 665 倍。右侧是不同尺度的语言模型 PPL。左侧加速来自 A100 单元前向，不能当成完整预训练加速。

![ParaRNN Table 2](assets/para-table2.png)

图 原文 Table 2，物理页 10。7B 档、同一训练语料和近似大小，Mamba2、ParaLSTM、ParaGRU、DCLM Transformer 的 PPL 分别为 8.62、9.16、9.19、9.55。各列 shot 数如括号所示。ParaGRU 的 0-shot WinoGrande 59.83 低于 Transformer 60.85。

- **训练与成本。** SlimPajama 去掉 Books3，2,048 token，约 400M、1.42B、2.9B、7B。下一词交叉熵加 DCLM z-loss，7B 系数 5e-6。AdamW、余弦衰减、10% 热身。7B 用 32 节点各 8 张 H100，33,000 步、约 138.4B token。Table 4 的 ParaGRU 平均 613 ms/step、峰值 38.2 GiB/sample，ParaLSTM 为 715 ms、39.3 GiB/sample。若全程每步按该均值、256 张卡连续占用，ParaGRU 约 1,439 GPU-hours，属本文估算，不能视为含评估、扫参和排队的实测账单。
- **收敛与表达边界。** 作者的改造单元约三次迭代够用，扩展到新单元需测收敛残差与反传误差。A5 合成任务中对角 ParaGRU/ParaLSTM 仅 40%/38%，全 Jacobian 的普通单元为 100%。主实验按 SlimPajama test PPL 选择学习率与权重衰减，解读轻微排名差异需考虑测试集选参。核查了作者的三种并行调用路径、反向 Jacobian 扫描和 CUDA 归约，未执行模型训练。推理可以回到单步递推。[作者代码](https://github.com/apple-aiml-research/ml-pararnn/tree/513d75dade40843bb27ac4a521969997188b5459) · [作者解读](https://machinelearning.apple.com/research/large-scale-rnns) · [前缀扫描基础](https://www.cs.cmu.edu/~guyb/papers/Ble93.pdf)


<a name="paper-bound"></a>

## 3. Quantitative Bounds for Length Generalization in Transformers

### 把长串压成足以模拟的短串

假设目标映射与学习后的模型分别为 $`f,g`$，输入是 token 串 $`x`$，词表是 $`\Sigma`$。问题是如果所有长度不超过 $`N`$ 的串上二者输出差不超过 $`\varepsilon`$，任意长串的差是否仍受控。作者研究有界的 limit transformer，位置关系受周期 $`\Delta`$、局部窗口 $`\tau`$ 和平移不变性约束。对于单层、有限精度分析，设 $`a_i`$ 是最大值归一前某项分数，$`a_*`$ 是最大分数，$`\gamma`$ 是非零 logit gap 的下界，$`p`$ 是保留的精度位数，$`T`$ 是长串长度：

```math
\exp(\log T\,(a_i-a_*))\le T^{-\gamma}\le 2^{-p}
\quad\text{when }T\ge 2^{p/\gamma}\text{ and }a_i\lt a_* .
```

按论文的有限精度规则，过小的分数舍成零，剩下并列最大值的均匀平均。用 $`z`$ 表示从长串构造的短模拟串，同时保留两个模型的关键 token 与位置类别比例。如果 $`f,g`$ 在这种重采样下各自只偏移 $`O(\varepsilon)`$，三角不等式就把短串监督推广出去：

```math
\|f(x)-g(x)\|
\le \|f(x)-f(z)\|+\|f(z)-g(z)\|+\|g(z)-g(x)\| .
```

第一、三项要求近似重现内部统计，中间项由已知的短串误差界控制。定理 4.1 的 $`N`$ 取上述硬化所需长度与一个多项式长度上界的较大者，后者为 $`L^2\Delta^7|\Sigma|^6\tau^2/\varepsilon^2`$，其中 $`L`$ 是两个模型的参数范数与非线性尺度合成的上界。定理 4.2 控制平均误差，先抽 Dirichlet 词概率，再独立生成词，要求短串之间分布有联系，得到长串 $`O(\sqrt{\varepsilon})`$。无限精度的两层版本需要同时保留局部后缀与到当前位置的词频；论文用带连续区块的抽样证明存在模拟，关键实验性任务为 k-gram。该版本的定理 5.2 还有范数和位置 margin 条件。

**手算。** 假设被一个头选中的 12 个位置是 9 个 A 和 3 个 B，标量值分别为 2 与 -2，均匀读出得到 1。若 3 个 A 和 1 个 B 的短串在两个模型中都能保持相同的最大分数组和位置类型，也得到 1。只保留最后四个恰好全是 B 的词会得到 -2，说明模拟目标是保比例，不是简单截尾。

```text
for each synthetic-task complexity and maximum training length:
    sample fresh short sequences and exact statistic targets
    train the specified one-layer or two-layer transformer
    evaluate separately on progressively longer sequences
    compare the long-length loss plateau across training lengths
inspect the relevant token and position statistics before extrapolating
```

### 实证趋势和理论外推的边界

![Length generalization Figure 1](assets/bound-fig1.png)

图 原文 Figure 1，ICLR 2026 论文集 PDF 物理页 8。SimpleTask 在三符号序列上估计计数比的正弦变换。左图固定任务频率比较多条训练长度曲线，右图改变频率与训练长度。纵轴对数刻度，长串测试 loss 形成不同平台。

![Length generalization Figure 2](assets/bound-fig2.png)

图 原文 Figure 2，物理页 8。ModPTask 用周期位置做平均。左图比较训练上限，右图改变周期，周期大时配置需要更长训练串来达到同量级误差。两图是实测合成任务结果，不能从数轴直接读出定理常数。

![Length generalization Figure 4](assets/bound-fig4.png)

图 原文 Figure 4，物理页 9。研究两层 Transformer 的上下文 k-gram。中图改词表，右图改依赖长度，观察平台如何随训练上限变化。不同颜色是难度或训练长度，具体含义见各小图图例。

- **数据、目标与算力。** SimpleTask 先抽三字符的概率向量，再独立生成；ModPTask 对每个周期位置抽 Bernoulli 概率；k-gram 用随机转移张量并植入一次末尾模式，保证目标统计可取。目标是回归确定的统计量或分布，按测试损失比较，无 RL 奖励。单层宽 16、MLP 宽 256，双层宽 16 或 32，第一层用多个头。Adam 和 µP 初始化，每步新样本 1,024。单层训到训练 loss 低于 1e-5，双层约 32,768 步，曲线用 8 或 14 个种子均值。卡型、卡数、峰值显存、墙钟、GPU-hours 与成本未找到。
- **局限与复现。** 基线是同任务下不同长度、难度的同类模型，以及早期仅给出定性界的理论对照。定理说满足短串精度的模型可外推，不证明优化一定找到这种模型，也不意味着任意实际 Transformer 都会外推。附录给数据生成与训练细节，未找到可核验的独立作者实现。复现时需分别比较同一随机分布下的长串，检查精度舍入方式与 logit 缩放是否符合理论。[作者机构解读](https://www.nec-labs.com/blog/quantitative-bounds-for-length-generalization-in-transformers/) · [注意力基础](https://arxiv.org/abs/1706.03762)

<a name="paper-cart"></a>

## 4. Cartridges | Lightweight and general-purpose long context representations via self-study

### 把文档相关行为蒸馏到缓存

对固定文档堆 $`C`$，普通上下文学习（ICL）把文档整体交给模型，逐层形成键值缓存。Cartridge 把 $`C`$ 压成可训练前缀 $`Z`$。若每层有 $`p`$ 个槽，每个槽键和值的总通道分别为 $`d`$，总可训练元素约为 $`2Lpd`$，这里 $`L`$ 是层数。语言模型权重固定，文档新增或大幅更新时通常需要重新合成数据并训练前缀。

![Cartridges Figure 1](assets/cart-fig1.png)

图 原文 Figure 1，ICLR 2026 PDF 物理页 2。从左到右读文档问答场景、完整前缀 ICL、离线 self-study 和小缓存服务。每次请求仍有自己的 query 和生成缓存，小前缀在多个请求间复用。

先把文档切成 $`\widetilde c`$，用不同种子提示让同一个模型扮演提问者和回答者。两边都能看子文档，提问者多看一个种子提示，回答者不看种子。正文基准多为单轮，构造出的训练对域内覆盖比直接续写整份文档更广。生成对话 $`x`$ 后，学生只读 $`Z`$ 与 $`x_{\le i}`$，老师读 $`\widetilde c`$ 与同一前缀。令 $`p_i`$ 和 $`q_i`$ 分别为教师、学生在同一位置的下一词概率向量，$`v`$ 是词表项。

```math
\begin{aligned}
p_i&=F(\cdot\mid\widetilde c,x_{\le i}),\qquad
q_i=F_Z(\cdot\mid x_{\le i}),\\
L(Z)&=\sum_{(x,\widetilde c)}\sum_i\sum_v
p_i(v)\log \frac{p_i(v)}{q_i(v)}.
\end{aligned}
```

其中 $`F`$ 是底座，$`F_Z`$ 为加载了前缀的同一底座。最小化前向 KL 等价于用教师软标签做交叉熵，因为 $`\sum_v p_i(v)\log p_i(v)`$ 与 $`Z`$ 无关。梯度经固定的语言模型回传到缓存。**手算**：在两词任务中，老师给 (0.75,0.25)，学生给 (0.50,0.50)，KL 约 0.131 nats；把学生调到 (0.70,0.30) 后只约 0.006。一个玩具 1,000 槽文档换成 20 槽，等精度、等模型下文档部分占用缩小 50 倍，模型权重和每条回答缓存还占空间。

```text
sample a document chunk and a generic question-style seed
have two roles using the same model synthesize a dialogue grounded in the chunk
initialize cache keys and values from the first prefix tokens
score the dialogue both with the source chunk and with the learned cache
update only cache parameters by teacher-to-student divergence
at serving time prefix each related query with the trained cache
```

### 离线成本如何换到在线节省

![Cartridges Figure 3](assets/cart-fig3.png)

图 原文 Figure 3，物理页 7。上排横轴是缓存 GB，纵轴是各任务自己的准确率、chrF 或 log PPL。下排横轴是离线训练步数。对比完整 ICL、截断、摘要、Duo Attention。LongHealth 与 QASPER 分别报告相近质量下 13.8 倍、97.0 倍缓存节省，结果受任务和底座影响。

![Cartridges Figure 4](assets/cart-fig4.png)

图 原文 Figure 4，物理页 8。从左到右对比前缀和 LoRA、缓存初始化、训练目标、种子多样性。按各面板图例对比同语料、相同或相近容量。随机初始化在 LongHealth 29.9%，首段 KV 初始化 55.3%。MTOB 用上下文蒸馏由 24.9 提到 33.5 chrF。

- **数据和规模。** 主要 Llama 3.2 3B 或 Llama 3.1 8B，附录有 Qwen3 4B。子文档常 512 至 4,096 token，正文常用五种通用种子，不让种子针对每个文档手调。评估包括多键 Needle、LongHealth、MTOB、QASPER。MTOB 利用分块把 484K 全书放入离线训练，和 128K 限制下的截断全文及 60K 手工精选文本比较，质量匹配不能理解为在线一次注意 484K。
- **成本和局限。** 作者报告匹配 ICL 可能需要比一次 ICL 预填充多 2 至 4 个数量级 FLOPs。吞吐附录用单张 H100 的 SGLang，预装缓存、分别选最大可用 batch，每样本解码 128 token，3 次热身后均值取 5 次。各任务训练步数随规模、检查点变化，图 3 给步数曲线，统一训练卡时、墙钟、峰值训练显存与费用未找到。可拼接多个文档缓存，拼接不能保证和联合训练一样，也会增加总缓存。
- **实现。** 固定提交静态核查了样例数据生成、训练入口、自问自答过程和缓存类。代码用教师 top-k 已存分数近似理论中的全词表蒸馏，公开 arXiv 教程的 k 为 20、batch 32、学习率 0.02 和 1 epoch，属于样例设置。复现可控制首次初始化、种子集、缓存位置索引和基础模型版本，再用域内外的提问分别测。面向频繁更新、少量查询或需要原文引用的场景时，离线回收期与细节丢失决定了价值。[作者代码](https://github.com/HazyResearch/cartridges/tree/ef34ba97a06049c34820506e2c283746284ae5f0) · [作者项目说明](https://hazyresearch.stanford.edu/blog/2025-06-08-cartridges) · [Prefix-Tuning 基础](https://arxiv.org/abs/2101.00190)

<a name="paper-flow"></a>

## 5. LongFlow | Efficient KV Cache Compression for Reasoning Models

### 用当前注意力估计丢掉一项的代价

令 $`q_t`$ 为当前查询，$`k_i,v_i`$ 是缓存中第 $`i`$ 项的键和值，$`d_k`$ 是键宽度，$`a_{ti}`$ 为归一化后的注意力，$`o_t`$ 为输出。删去项 $`i`$ 之后，其他项的权重都要除以 $`1-a_{ti}`$。这给出单头、同查询下的精确表达。LongFlow 计算便宜的 $`a_{ti}\|v_i\|_1`$ 作为抢占指标。

```math
\begin{aligned}
a_{ti}&=\mathrm{softmax}_i(q_t^\top k_i/\sqrt{d_k}),\qquad
o_t=\sum_i a_{ti}v_i,\\
o_t^{(-i)}&=\frac{o_t-a_{ti}v_i}{1-a_{ti}},\qquad
o_t-o_t^{(-i)}=\frac{a_{ti}}{1-a_{ti}}(v_i-o_t),\\
I_{ti}&=a_{ti}\|v_i\|_1 .
\end{aligned}
```

$`\|v_i\|_1`$ 是逐分量绝对值之和，$`I_{ti}`$ 与删除造成的精确输出变化不同。作者先以当前查询代替下一步，再忽略归一化分母变化，得到近似贡献 $`a_{ti}v_i`$。前一个近似依赖相邻查询稳定，后一个在被删项权重小的时候更有理由。整层多头聚合需要对齐归一化。某个首要线索可能尚未被当前查询关注，因此无法从单步分数保证未来任务不退化。

**手算。** 三个标量值 4、-2、1，被当前查询分配 0.6、0.3、0.1，原输出 1.9。三项分数为 2.4、0.6、0.1，选最后一项。删后输出 $`(1.9-0.1)/0.9=2`$，真实改变量大小 0.1。换成三个完全相同的值，删任意项的真实改变量都为零，即使评分非零。

![LongFlow Figure 2](assets/flow-fig2.png)

图 原文 Figure 2，EMNLP 2026 PDF 物理页 5，印刷页 2633。左边是新键值覆写前一步选出的槽；中央是 HBM 与 SRAM 之间按块搬运；右边的归约分别给注意力输出和缓存重要性。图描述论文的融合设计。

```text
prefill the prompt and compress with SnapKV if over budget
allocate fixed-capacity cache slots and track valid entries
for each subsequent decoding step:
    insert new key and value using the available or selected slot
    score active slots from the current query and value magnitudes
    aggregate heads and select a minimum-score valid slot
    return attention output and remember the slot for the next step
```

- **数据与计算。** DeepSeek-R1-Distill-Llama-8B 与 Qwen3 0.6B、1.7B、4B、8B，评估 AIME24/25、AMC、GPQA、GSM8K、MATH-500、Minerva、OlympiadBench。模型冻结，只有推理，没有训练步、损失或奖励。无训练费用可报。论文给了显存随 batch 变化，碎片用 reserved 减 allocated。未找到任务运行总墙钟、GPU-hours 或实际费用。L1/L2 消融称影响小，评估仍需固定长度、生成参数和随机种子。

### 对齐准确率、吞吐和公开实现的口径

![LongFlow Table 1](assets/flow-table1.png)

图 原文 Table 1，物理页 7，印刷页 2635。先选相同底座和 2,400 或 3,200 槽，在同列比完整 KV、H2O、R-KV、VATP 与 LongFlow。Qwen3-8B、3,200 槽的 GSM8K 95.68→96.36，AIME25 46.67→26.67，后者仅 30 题，单题约 3.33 个百分点。全文平均结论不能遮住这个下降。

![LongFlow Figure 3](assets/flow-fig3.png)

图 原文 Figure 3，物理页 8，印刷页 2636。横轴是 batch，三个面板为吞吐、显存、碎片。Qwen3-1.7B，单张 A100 40GB、输入 512、输出 16,000、预算 3,200。LongFlow 每步逐出，其他压缩法每 128 步。11.8 倍是各自可跑批量下相对完整 KV 的峰值吞吐，不能当作同样 batch 或单请求延迟。

- **代码与局限。** 作者固定提交中，模型入口实际导入 `triton_kernel/attention.py` 对应模块，按不同阶段算在线 softmax，再重读 K/V 求每头的归一化贡献，用张量聚合和 argmin 定槽。另一文件的原型路径不等同于入口，也没有在此运行。论文描述一遍融合及无历史元数据，应分别记录源码路径、算子峰值与端到端数字。对新硬件、量化或不同 GQA 实现，不应直接沿用峰值结论。[作者代码](https://github.com/yisunlp/LongFlow/tree/89a68d30ea28857fc8e1b229544a2cc23f52a43e) · [FlashAttention 基础](https://arxiv.org/abs/2205.14135)

[图源与代码核查](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-11-29/assets/SOURCES.md) · [全文 PDF 检查](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-11-29/assets/QA.md)
