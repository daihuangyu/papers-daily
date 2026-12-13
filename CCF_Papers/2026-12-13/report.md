# CCF-A/B 论文日报 2026-12-13 | 扩散模型的状态、反馈与采样

## 快速导读

1. **PGM**｜扩散模型每轮要读一长串空位，最后通常只填其中几个。作者把训练序列分成两组，各自独立读入，让每组只凭另一组来猜。生成时只读已经填好的部分，再对本轮挑中的空位并行出预测。 [查看精读](#user-content-paper-pgm)

2. **Soft-Masked**｜留白可以避免过早选错词，但也会丢掉上一轮不错的猜测。作者挑出每个空位最可能的几个词，合成一条提示。猜测越集中，提示比重越大。训练时先用一次预测造提示，再教模型如何结合提示继续填词。 [查看精读](#user-content-paper-soft)

3. **MDM-Prime-v2**｜如果一个词只能全露或全遮，模型就少了很多可以循序恢复的中间状态。作者先打乱词表编号，再把每个编号写成一串二进制数字。训练时随机遮其中一些位，模型可以沿着残留线索逐步拼回词，再查表还原。 [查看精读](#user-content-paper-mdm)

4. **DiffusionNFT**｜一张图的奖励直到生成完才知道，把它分给每一步去噪既贵又受采样器限制。作者先生成图片并打分，然后重新给成品加噪。训练同时用好与坏的样本，把模型推向更高奖励的方向，再缓慢更新负责出图的旧模型。 [查看精读](#user-content-paper-nft)

5. **HyCa**｜生成图片时，模型内部有些通道变化慢，有些变化快，用同一种近似容易在快变通道出错。作者先试跑一次，按变化形态给通道分组，为各组选误差小的预测规则。正式生成交替做完整计算和预测，把节省的计算用在较稳定的步上。 [查看精读](#user-content-paper-hyca)

## 篇目与核验

本期收录 5 篇 2026 年正式主会论文，4 篇 CCF-A、1 篇 CCF-B，3 篇 Oral、2 篇 Poster。公开日期取可核验的 arXiv v1，引用取北京时间 2026-12-13 的 OpenAlex 快照。正文静态阅读论文和作者实现，未运行训练或生成实验。 [CCF 第七版正式目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR 大会议程](https://iclr.cc/virtual/2026/events/oral) · [EMNLP 大会议程](https://2026.emnlp.org/program/)

| 论文 | CCF／展示 | 可核验公开日期 | 引用 |
| --- | --- | --- | ---: |
| [Partition Generative Modeling: Masked Modeling Without Masks](#user-content-paper-pgm) | A · Oral | 2025-05-24（arXiv v1） | 11 |
| [Soft-Masked Diffusion Language Models](#user-content-paper-soft) | A · Poster | 2025-10-20（arXiv v1） | 38 |
| [MDM-Prime-v2: Binary Encoding and Index Shuffling Enable Scaling of Diffusion Language Models](#user-content-paper-mdm) | B · Poster | 2026-03-17（arXiv v1） | 1 |
| [DiffusionNFT: Online Diffusion Reinforcement with Forward Process](#user-content-paper-nft) | A · Oral | 2025-09-19（arXiv v1） | 360 |
| [Let Features Decide Their Own Solvers: Hybrid Feature Caching for Diffusion Transformers](#user-content-paper-hyca) | A · Oral | 2025-10-05（arXiv v1） | 21 |

<a name="paper-pgm"></a>
<a name="user-content-paper-pgm"></a>

## 1. PGM 将可见内容与待预测位置分开

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d79b8c42f61b51722992705022134ef3-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10006830) · [项目](https://jdeschena.github.io/pgm/) · [代码](https://github.com/jdeschena/pgm)

### 问题与结构

普通掩码生成模型每次把已知词元与一批相同的 MASK 占位符都送进 Transformer，并从所有空位选择部分位置填上。PGM 将昂贵的编码集中在真实内容上，只在选中位置创建解码查询。训练中用真实序列切出互补两组。每组先做组内编码，再交换用于预测的信息。每一组预测另一组，因此一次样本中两边都能形成监督。

![PGM 与传统掩码生成对照](assets/pgm-fig2.png)

图 2，ICLR 正式 PDF 物理第 3 页。左侧普通模型只有掩码位置被监督，右侧训练列展示两组互相预测，最后一列展示推理仅编码已知词元与目标位置。速度还受后续解码层数和每轮位置数影响。

![Partition Transformer 架构](assets/pgm-fig3.png)

图 3，ICLR 正式 PDF 物理第 5 页。从下到上是编码器、GroupSwap、解码器。编码器只在组内自注意。GroupSwap 以独立位置查询读取对组，解码器的后续层再交叉注意到对组编码。查询不能读取自己要猜的真实词。论文采用较简单的数据独立查询版本。

### 目标、手算和流程

设 $`x=(x_1,\ldots,x_L)`$ 是原序列，$`L`$ 是序列长，$`t`$ 为均匀抽到的扰动时刻，$`\alpha_t`$ 为干净词元概率，$`g_i`$ 为第 $`i`$ 个位置的组号，$`x_{g\ne g_i}`$ 为另一组真实 token。将传统的基于吸收态掩码的期望按互补两组同时写出。$`p_\theta`$ 是词元分布，$`\theta`$ 为模型参数。这里按发布的 PartitionMDLM 实现记训练平均。

```math
\begin{aligned}
g_i&\sim\mathrm{Bernoulli}(1-\alpha_t),\qquad
a(t)=\frac{-\alpha'_t}{1-\alpha_t},\\
c_i&=-\log p_\theta(x_i\mid x_{g\ne g_i},i),\\
\mathcal L&=\tfrac12\mathbb E\sum_{i=1}^{L}
\left[\mathbf 1_{g_i=1}a(t)+\mathbf 1_{g_i=0}a(1-t)\right]c_i .
\end{aligned}
```

$`\alpha'_t`$ 是时间导数。日程递减，所以 $`a(t)`$ 非负。$`c_i`$ 是真实词元的交叉熵，指示函数选择对应组。把组 0 当干净时，用 $`t`$ 对组 1 计分。把组 1 当干净时，用互补时间，对组 0 计分。论文式 8 的组号与其前文及代码有互换，代码在训练平均时还乘二分之一。**本文手算**线性日程、$`t=0.25`$ 时两侧权重为 4 和 4/3。各取一例，真实词概率 0.5 和 0.75，平均加权损失约 $`(4\times0.693+1.333\times0.288)/2=1.58`$。若组内泄露真实值，损失虚低，速度比较也失去意义。

```text
train:
    sample a time and assign each target position to one of two groups
    encode both groups separately and route context across the split
    learn both groups' token distributions using complementary losses
generate:
    select this step's target positions from the reveal schedule
    encode clean context only and query the chosen positions
    sample tokens and add them to the context
```

文本可每轮固定揭开若干位置。图像可用 Halton 低差异顺序，避免同时间猜相邻图块。SDTT 蒸馏让学生一步匹配教师多步在各位置揭开时输出的分布。该对齐是分布散度，不涉及外部奖励或重新打分。作者代码的三个分支分别提供分组语言预训练、图像采样和 SDTT。

### 比较与复现

![PGM 原论文文本性能表](assets/pgm-table1.png)

图 表 1，ICLR 正式 PDF 物理第 6 页。批量 32 的 LM1B 与 OWT。OWT 上 203M 的 8／8 PGM 为 5585.57 tok/s、PPL 22.61，170M MDLM 为 1043.22 tok/s、23.07。268M 的 6／6 版 PPL 21.43，吞吐 5518.09。模型大小不同，表中吞吐比不是同参数速度比。LM1B 上用互补掩码扩大批量的 MDLM 能做到 25.72，优于 171M PGM 的 26.80。

LM1B 用 BERT tokenizer 及 128 长度、较短文档补齐。OWT 用 GPT-2 tokenizer 和 1024 长度，文档拼接并用 EOS 分隔，末 10 万文档作验证。文本从头训练 100 万步，全局批量 512、Adam 学习率 3e−4、2500 步预热、EMA 0.9999，分别为 8 卡与 16 卡。微基准使用单 A100-SXM4 80GB。ImageNet 用中心裁剪 256、预训练 VQGAN 分词、50 万步及批量 256。图 1 的 7.5 倍吞吐对应 FID 5.54 对 5.35。64 步版 FID 4.56、剩 3.9 倍，CFG 权重按 FID 扫描。OWT 同层数同宽度的小 PGM 在性能上略落后，训练吞吐也可能下降。论文未给训练总时间、峰值显存、总 GPU-hours 或费用。复现需匹配架构宽度、分组日程、数值精度和评估预算。 [文本预训练分支](https://github.com/jdeschena/pgm/tree/text_pretrain)

<a name="paper-soft"></a>
<a name="user-content-paper-soft"></a>

## 2. Soft-Masked 给空位保留一条软提示

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ac6bd5acdf0c9446389e56e919f62ff0-Abstract-Conference.html) · [ICLR Poster](https://iclr.cc/virtual/2026/poster/10010474) · [代码](https://github.com/IBM/soft-masked-diffusion-language-models)

### 从二元掩码到连续反馈

通常一个位置要么已经确定，要么输入完全相同的 MASK。Soft-Masked 保留标准的揭开或重掩码日程，只给仍遮住的位置补充上一轮的预测。作者为每个位置各自挑前几个候选，根据置信度给候选向量设权重。信息弱时接近原来的 MASK，信息强时则能给下一轮带去更具体的猜想。

![Soft-Masked 去噪反馈](assets/soft-fig2.png)

图 2，ICLR 正式 PDF 物理第 5 页。左侧 Transformer 输出概率，再决定哪些位置已揭开。右侧只为仍遮住的词元保留 top-k 软提示并回传。已经揭开的词仍按普通嵌入进入下一轮。

### 公式与手算

设 $`m`$ 是原 MASK 嵌入，$`e_i`$ 是词元 $`i`$ 的嵌入，$`p_i`$ 为上一步词表分布，$`K`$ 是取出的 top-k 索引集，$`H(p)`$ 为全词表熵，$`\sigma`$ 为 sigmoid。$`\omega_s,\omega_a,\omega_b`$ 控制提示幅度、斜率与中心。$`\pi_i`$ 只在 top-k 内归一，$`\lambda`$ 用全分布熵计算。混合发生在输入嵌入或等价的词表凸组合。

```math
\begin{aligned}
H(p)&=-\sum_i p_i\log p_i,\quad
\pi_i=p_i/\sum_{j\in K}p_j,\quad i\in K,\\
\lambda(p)&=\omega_s\sigma\bigl(\omega_a[-H(p)-\omega_b]\bigr),\\
\widetilde m&=(1-\lambda)m+\lambda\sum_{i\in K}\pi_i e_i .
\end{aligned}
```

两个权重系数相加为 1，因为 top-k 的权重先和为 1。若 $`\omega_a`$ 非负，熵越低，候选组贡献越大。**本文手算**原分布为 0.6、0.3、0.1，取前两项，权重为 2/3、1/3。若 $`\lambda=0.3`$，则输出是 0.7 倍 MASK 加 0.2 倍首选、0.1 倍次选嵌入。给旧候选保留方向并不必马上把它写进文本。

训练用两次前向近似不可解析的反馈边际。先按 $`t`$ 腐蚀干净文本，然后无梯度运行一次获取模拟上一轮的概率。把这些概率变成软掩码输入，再在仍被遮住的词元上回传原 MDLM 的去噪目标，线性日程对应负对数概率按 $`1/t`$ 加权。随机启用反馈，保留没有有效先验时的标准输入。没有外部奖励。

```text
train:
    sample noise time and mask positions
    run a detached preliminary denoising pass
    optionally blend unresolved positions with top-k candidate embeddings
    minimize weighted masked-position NLL on the second pass
infer:
    denoise and reveal or remask according to the existing schedule
    carry forward soft hints at positions that remain unresolved
```

### 实验、成本与限制

![Soft-Masked 原论文无约束生成结果](assets/soft-table1.png)

图 表 1，ICLR 正式 PDF 物理第 7 页。从头训练 OWT，输出 1024 词元，按前向次数预算比。标准揭开、相同前向预算、满 NFE 时，二元 MAUVE 0.034／生成 PPL 50.46，SM 0.596／24.63。ReMDM 在半预算下从 0.292／21.75 到 0.559／11.40。生成 PPL 衡量外部语言模型给样本的概率，需与反映分布接近程度的 MAUVE 一起看。

![Soft-Masked 与 Fast-dLLM 的吞吐对照](assets/soft-fig4.png)

图 4，ICLR 正式 PDF 物理第 9 页。与 Fast-dLLM 的缓存和块式解码结合，比较二元微调 Dream-Coder-7B 与软掩码微调版。横轴词元每秒，纵轴准确率。高吞吐区的软反馈收益明显。不同块长改变实际吞吐，图不能代替严格等 NFE 的表 3。

语言预训练为 12 层、宽度 768、169M 的 MDLM 主干，GPT-2 tokenizer，OWT 末 10 万文档作验证。1M 次更新、全局批量 512，附录列 16 张 A100 80GB。延续预训练在 4 张 A100 80GB 上同 100K 次更新，二元约 64 h、SM 139 h，粗算 256 与 556 GPU-hours。等前向次数近似控算，两次中一次不回传，不能直接当成等墙钟。7B 实验在 Dream 与 Dream-Coder 的注意力投影插 DoRA，秩与缩放 16。数据来自 Tulu 3、SmolTalk 或 Ling-Coder-SFT，抽 30 万训练和 500 验证。33.5K 更新的示例约单 A100 40GB、71 h。实时峰值与费用未披露。表 3 中半预算 Dream-7B 的 MBPP+ 提升 15.1 点，满预算的 Dream-7B 多项出现回落。附录 $`k=1`$ 对代码较合适，$`k=3`$ 总体更稳。复现应固定采样规则、比较同更新与同前向两种训练预算，并检查候选反馈是否加剧早期错误。 [训练与反馈代码](https://github.com/IBM/soft-masked-diffusion-language-models/tree/main/coding/train)

<a name="paper-mdm"></a>
<a name="user-content-paper-mdm"></a>

## 3. MDM-Prime-v2 将部分遮蔽细化到二进制位

[正式论文](https://aclanthology.org/2026.emnlp-main.556/) · [EMNLP 官方议程](https://2026.emnlp.org/program/) · [作者博客](https://chen-hao-chao.github.io/mdm-prime-v2/) · [代码](https://github.com/chen-hao-chao/mdm-prime-v2)

### 一个 token 可以只看见一部分

传统 MDM 只允许一个 token 全遮或全露。部分遮蔽把一个词表编号映成多个子位置，模型可以先看见其中几位。问题在于常用 BPE 编号和频率高度相关，直接把编号分位可能让某些位一直是零。v2 保持每个原词能唯一还原，先用固定置换打散编号，再输出二进制位。这里的二进制表示的是词元身份，与权重或 KV 量化无关。

![MDM-Prime-v2 原论文方法总览](assets/mdm-fig1.png)

图 1，EMNLP 正式 PDF 物理第 1 页。上方颜色深浅表示掩码比例。传统 MDM 整词遮蔽，部分遮蔽保留若干位。下方两行分别讲换编号和提高拆分粒度，它们与后文的独立消融对应。

### 熵分解与手算

设 $`V`$ 为词表大小，$`f_\ell`$ 为把原编号一一映到 $`\ell`$ 个子词元的映射，$`b`$ 为子词元进制。先通过置换 $`\pi`$，再用 $`f_b`$ 按进制展开。$`Y_0`$ 为映射后干净序列、$`Y_t`$ 为部分遮蔽状态，$`\alpha_t`$ 是保留概率，$`h(\alpha_t)`$ 是掩码与非掩码的二元熵。论文命题 3.1 讨论在理想预测器下的加权条件熵下界，命题 3.2 用边缘熵给上界。

```math
\begin{aligned}
f_\ell&=f_b\circ\pi,\qquad b=2,\quad \ell=\lceil\log_2 V\rceil,\\
H(Y_0\mid Y_t)&=H(Y_0,Y_t)-H(Y_t),\\
H(Y_t)&\le L\ell\,[h(\alpha_t)+\alpha_t\log b].
\end{aligned}
```

联合熵可拆为干净熵与前向核条件熵。可逆映射让前者保持，逐子位同概率遮蔽让后者在固定 $`\ell,t`$ 下保持。最大化 $`H(Y_t)`$ 因而降低理想预测损失。单个位置的熵是掩码状态的二元熵加「未掩时」的内容熵。每个内容最多 $`\log b`$，再用联合熵不超过各边缘熵之和，就得到上界。真实模型容量和优化路径有限。位的边缘均匀本身也不足以断定所有位独立。

![MDM-Prime-v2 原论文索引置换](assets/mdm-fig5.png)

图 5，EMNLP 正式 PDF 物理第 5 页。用 8 个 ID、3 位编码演示。左半在置换前后读各位的边缘分布，右半固定部分位后比较候选剩余质量。高熵边缘和条件更确定可以同时出现。

**本文手算**若四个词频为 0.4、0.4、0.1、0.1，原来按 00、01、10、11 分配，首位为 0 的概率为 0.8，首位熵约 0.722 bit。把第二和第三个编码互换，首位为 0 的概率成 0.5，熵升到 1 bit，词频与完整编号仍可逆。如只看见该位，其对原词消除的不确定性更多。训练实际用按时间和揭开事件加权的去噪负对数似然。没有外部奖励或教师。

```text
tokenize documents and form original-token training sequences
apply a fixed reversible permutation and binary lookup to token IDs
sample a diffusion time and partially mask the sub-token vector
predict the missing content using the visible bits and the sequence
update model with weighted denoising negative log-likelihood
decode by denoising sub-token states and inverting the two lookups
```

### 规模曲线和公平比较

![MDM-Prime-v2 原论文算力与规模曲线](assets/mdm-fig7.png)

图 7，EMNLP 正式 PDF 物理第 6 页。上排按模型规模显示损失随 FLOPs 变动，下排同 FLOPs 比不同规模并拟合谷底。横轴为对数。三种模型优化目标不同，绝对损失只宜在同一列内读。14M 到 3.4B、预算 3e18 到 3e20 的拟合中，v2 的最优参数和最优 token 数各约随算力平方根增长。

缩放用 C4、GPT-2 tokenizer、EOS 分隔后打包 2048，词表 50,257。附录给较小规模 8 张 L40 48GB、较大规模 8 张 H100 80GB。1.1B 比较用 SlimPajama、LLaMA tokenizer、2,048 上限，1% 序列随机截取长度。主干非嵌入参数 1.028B，训练 540B token、批量 256、16 张 H100 80GB，AdamW 2e−4 峰值。表 3 的八项零样本平均为 v2 49.42、对齐 SMDM 44.55、TinyLLaMA 44.78。v2 在 ARC-e 47.81，低于 TinyLLaMA 的 50.13。相同骨干与数据预算的对照更有解释力。扩散选项评分用 Monte Carlo 近似，需看表 A4 的步数。C4 的二进制位平均熵从 0.8146 升到 0.9936 bit。仅部分洗牌的 0.9038 居中。另有 7B、1.2T token、192 张 H200 的初步实验，作者称含工程调试约两周，若全量持续占用约 64,512 GPU-hours，仅为资源上界换算。论文公开规模训练配置和可逆查表代码，未在主结果表报告逐跑总墙钟、峰值显存、实测 GPU-hours 或费用。稀有编码、额外遮蔽状态及推理 Monte Carlo 预算都影响实际结果。作者勘误说明预印本优化目标一般不能当 ELBO，需避免以训练损失宣称跨方法的真实似然优势。 [查表与启动配置](https://github.com/chen-hao-chao/mdm-prime-v2/tree/main/lit_gpt) · [作者勘误](https://chen-hao-chao.github.io/dependency-breaks-validity/)


<a name="paper-nft"></a>
<a name="user-content-paper-nft"></a>

## 4. DiffusionNFT 把奖励转换成前向去噪监督

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d8e68ddfe22520b45b8fb8d5cbde5a21-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10009150) · [作者项目](https://research.nvidia.com/labs/cosmos-lab/diffusionnft/) · [代码](https://github.com/NVlabs/DiffusionNFT)

### 从成品奖励回到前向噪声

扩散模型的单轮输出要经过很多去噪步。用反向转移概率算策略梯度，常要选有可计算密度的 SDE 采样器和保留轨迹。DiffusionNFT 保留成品与评分，训练时对成品重新加噪。一个模型提供两条对称的隐式预测支路。高奖励样本主要教正支，低奖励样本主要教反支。正式论文把奖励看成二值最优事件的软概率。

![DiffusionNFT 双支路](assets/nft-fig4.png)

图 4，ICLR 正式 PDF 物理第 5 页。从左到右是旧策略采样、对成品加噪、用相同旧预测和可训练预测构成正负两支。高分和低分分别给两支加权。部署只用最终速度预测器。

### 理论目标与工程实现

设 $`c`$ 为提示，$`x_0`$ 为旧策略生成的图像 latent，$`\epsilon`$ 为高斯噪声，$`t`$ 为训练时刻。线性整流流用 $`x_t=(1-t)x_0+t\epsilon`$，目标速度 $`v=\epsilon-x_0`$。$`r\in[0,1]`$ 是提示分组中心化后裁剪、映射所得的奖励，$`v_o`$ 是冻结的旧策略速度，$`v_\theta`$ 是在训速度，$`\beta`$ 控制支路幅度。省略相同输入参数，理论上有

```math
\begin{aligned}
d &= \beta(v_\theta-v_o),\quad
v_\theta^+=v_o+d,\quad v_\theta^-=v_o-d,\\
\mathcal L&=\mathbb E\!\left[
r\|v_o+d-v\|^2+(1-r)\|v_o-d-v\|^2\right],\\
d^*(x_t,c,t)&=\mathbb E[(2r-1)(v-v_o)\mid x_t,c,t].
\end{aligned}
```

展开平方，$`\|d\|^2`$ 的总系数为 1，两支交叉项的差系数为 $`2r-1`$。固定条件求导并设为零就得到第三行。若旧预测等于旧分布在该条件的平均速度，最优事件后验为 $`a`$，正负组均值速度为 $`v_+,v_-`$，第三行为 $`2a(1-a)(v_+-v_-)`$，对应论文式 6 的方向。这个推导依赖可实现的条件平均和理论目标。**本文手算**若 $`v_o=0,v=2,r=0.75,\beta=0.5`$，单样本损失为 $`0.75(d-2)^2+0.25(d+2)^2`$。最优 $`d=1`$，得 $`v_\theta=2`$。如果 $`r=0.25`$，最优位移为 −1。训练代码用双支还原的干净 latent 回归，除以停止梯度的平均绝对误差，并有参考正则设置。理论解不保证实践每次增加真实人类偏好。

```text
for each online round:
    sample a group of images per prompt with the old policy
    score finished samples and normalize rewards within prompt groups
    for an update: noise a finished image at a sampled time
    form two opposing velocity predictions from old and trainable models
    regress toward the forward-process targets with reward-based weights
    blend trainable weights into the old policy and clear the rollout buffer
```

### 奖励、预算、消融

![DiffusionNFT 多奖励定量表](assets/nft-table1.png)

图 表 1，ICLR 正式 PDF 物理第 7 页。SD3.5-M 多奖励版 1.7K 次附近，GenEval 0.94、OCR 0.91、PickScore 23.80。FlowGRPO 官方单奖励或不同初始化的表行用于参照，带符号的更大模型另用了 1024 分辨率。表内不能将所有数值当成严格等预算。

![DiffusionNFT 单奖励卡时对比](assets/nft-fig6.png)

图 6，ICLR 正式 PDF 物理第 8 页。单奖励、相同 10 步 rollout 设置，横轴 GPU-hours，纵轴相应奖励测试分数。图中依次为 OCR、PickScore 和 HPSv2.1，约 24、8、3 倍是在图中画定目标附近读取，比较的是追到指定分数的成本。

底座为 2.5B 的 SD3.5-M，512×512，训练 LoRA rank 32、缩放 64、学习率 3e−4。每轮 48 组、每组 24 张。多奖励先 Pick-a-Pic，再交替加入 GenEval，最后 OCR，附录分段 800／300／200／200／100 次。主表迭代数为约数。五项训练奖励包括图文一致性和视觉偏好，Aesthetic、ImageReward 和 UnifiedReward 用于额外评估。单奖励控 10 步 rollout，多奖励 40 步，评估为 40 步一阶 ODE。作者示例配置 8 卡，论文图 6 给部分卡时曲线，未在实验设置给出同一多奖励型号、总耗时、峰值显存或费用。去掉负支会出现奖励快速崩塌，旧策略过快跟随也会不稳。二阶 ODE 在图 7 可比一阶方法获得更快收敛。只训练 OCR 会伤及其它指标，提示奖励选型、评分器偏差和分组策略都限制复现。 [训练核心](https://github.com/NVlabs/DiffusionNFT/blob/main/scripts/train_nft_sd3.py)

<a name="paper-hyca"></a>
<a name="user-content-paper-hyca"></a>

## 5. HyCa 允许不同通道使用不同预测器

[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/666dd0d92a64396e753c691db93493d4-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10009222) · [项目](https://darrenzheng303.github.io/HyCa.github.io/) · [会议补充实现](https://proceedings.iclr.cc/paper_files/paper/2026/file/666dd0d92a64396e753c691db93493d4-Supplemental-Conference.zip)

### 用小规模探针选缓存预测规则

DiT 生成图像时，几十步重复计算 Transformer 各层。普通缓存直接沿用上个值，或让所有维度共用同一种外推。HyCa 观察到一些特征随时间很平滑，另一些有明显弯折或反向变化。先让一个提示完整通过少量初始步，测每个通道的一阶到三阶差分等指标，聚类，再让每簇选误差较小的预测器。后续步骤保留原外层 diffusion sampler，在跳算步替换块内昂贵的残差运算。

![HyCa 原论文框架](assets/hyca-fig3.png)

图 3，ICLR 正式 PDF 物理第 4 页。上排从单 token 的时间特征到差分指标、聚类和求解器误差选择。下排对每簇交替计算与跳算，展示 RK、AM、TF 等选择。这里的求解器用于隐特征外推。

### 从导数到簇内误差

设 $`x(\tau)`$ 是概率流给出的 latent 路径，$`F`$ 是一个 DiT 块在其上的残差特征。总导数由输入变化与时间条件共同诱导。$`f_k`$ 为第 $`k`$ 个离散步上一维的所有 token 特征，$`d_1,d_2`$ 分别为一、二阶差分大小，$`\varepsilon`$ 防止除零。$`C`$ 表示某簇的维度索引集，$`s`$ 是 RK、AB、Taylor、BDF、AM 等候选规则，$`\widehat F^{s,d}_{k+1}`$ 是维度 $`d`$ 的外推，$`F^d_{k+1}`$ 是探针真值。

```math
\begin{aligned}
\frac{\mathrm d F(x(\tau))}{\mathrm d\tau}
&=g_\theta(F(x(\tau)),\tau),\\
d_1&=\|f_k-f_{k-1}\|,\quad d_2=\|f_k-2f_{k-1}+f_{k-2}\|,\\
\eta&=d_2/(d_1+\varepsilon),\\
s_C^*&=\arg\min_s\frac{1}{|C|}\sum_{d\in C}
 \|\widehat F^{s,d}_{k+1}-F^d_{k+1}\|^2.
\end{aligned}
```

第一行的 $`g_\theta`$ 是隐含向量场，实际只有过去特征可取。二阶差分把相邻的一阶斜率再相减，所以曲率大时沿旧斜率直推更可能跑偏。每簇独立最小化均方误差，等价于在各簇互不耦合的探针目标中最小化总和。**本文手算**历史 2、3、4，探针下一步为 5，复用预测 4 的平方误差为 1，线性外推 5 为 0。如果另一通道历史 2、4、2，下一步为 2，复用误差为 0，沿上一段直推到 0 的误差为 4。具体采用哪条规则要看实际探针误差和数值稳定性。

```text
probe a few full-compute steps for one prompt
collect a temporal descriptor per hidden dimension and cluster it
select minimum-error feature predictor per cluster on the probe
for each sampling step and DiT block:
    on refresh steps compute and cache the true block residual
    on skipped steps forecast each cluster from its cached residuals
    add the combined residual to the current block input
advance the original diffusion sampler with the resulting output
```

### 性能、消融与可复现性

![HyCa 在 Qwen-Image 的定量比较](assets/hyca-table1.png)

图 表 1，ICLR 正式 PDF 物理第 5 页。Qwen-Image 用 DrawBench 200 条提示、1328×1328。50 步原版 74.91 秒、ImageReward 1.2547。近似同 5 倍 FLOPs 减少设置下，HyCa 的 N=6 为 21.58 秒、1.1939，TaylorSeer 的 N=6 为 24.61 秒、0.9483。更激进的 N=8 用 13.92 秒，FLOPs 比 6.25 倍、实测延迟比 5.38 倍，奖励跌到 1.0811。PSNR、SSIM 对同 seed 原始输出，多样性和语义需另外比较。

![HyCa 单求解器与混合方案消融](assets/hyca-fig7.png)

图 7，ICLR 正式 PDF 物理第 9 页。左两图是 FLUX 与 Qwen-Image 的速度和奖励，右两图是 FLUX 上各单求解器与混合求解器的质量或预测误差。最后一图横轴跳算间隔，间隔加长后单一预测误差增长。不能把同 FLOPs 优势当作所有硬件同延迟优势。

### 复现边界

作者按原模型或官方配置评估 FLUX.1-dev、Qwen-Image、HunyuanVideo、Qwen-Image-Edit 及两种蒸馏模型。图像 DrawBench 200 条，视频 VBench 946 条、480×640、65 帧，编辑 GEdit-Bench 1212 条。探针用一个提示，未引入额外训练数据、参数更新或奖励优化。论文称稀有 LoRA 重聚类的离线开销约 1 秒。原文和补充代码未给各组完整硬件型号、峰值显存、逐配置 GPU-hours 或费用，模型参数量亦未统一列表。论文区分蒸馏的减少采样步与缓存的跳过块计算。补充 ZIP 里的 HyCa.py 提供按维度收集统计和聚类、选阶逻辑，但依赖该 ZIP 未包含的工具函数，项目 Code 按钮指向 GitHub 首页，因而无法把这份附件当作完整可执行的 benchmark。复现要固定分辨率、seed、原始步数、低层效率算子和 refresh 间隔。极端输入初期聚类可变，文章保留前三步全算。 [原论文附录](https://proceedings.iclr.cc/paper_files/paper/2026/file/666dd0d92a64396e753c691db93493d4-Paper-Conference.pdf)

## 基础材料与检查记录

- 入门可先看离散扩散的转移矩阵和吸收态，再看语言模型如何计算掩码去噪目标。 [离散扩散](https://arxiv.org/abs/2107.03006) · [MDLM](https://arxiv.org/abs/2406.07524)
- 理解连续扩散的速度场与训练采样差异，可从流匹配开始。 [Flow Matching](https://arxiv.org/abs/2210.02747)
- 原图和全文核验记录随日报公开。 [原图来源](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-13/assets/SOURCES.md) · [PDF 核验](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-13/assets/QA.md)
