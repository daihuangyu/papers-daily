# CCF-A/B 论文日报 2026-12-10｜重设语言与视觉模型的词元

## 快速导读

**1. StochasTok｜为什么模型会读一个词，却数不对里面的字母？** 常见分词器会把整段拼写收进一个编号。作者先用原分词器切句子，再随机挑一些片段，拆成词表里已有的两个小片段，保持还原后的文字一致。训练时让模型见到多种拆法，测试时用普通分词，检查它能否数对字母、识别词缀或完成多位数加法。[查看精读](#user-content-paper-stoch)

**2. StructPiece｜省词元和保留文字结构能兼得吗？** 某些语言里的一个书写单位由多个字符编码组成，普通切分可能切进它内部。作者先保护这些单位的边界，再从语料里找反复出现的词尾，在词表合并时优先保留它们。再用旧词向量的均值初始化新词表，继续训练，测量多语能力恢复多少。[查看精读](#user-content-paper-graph)

**3. 跨分词器似然｜老师和学生分词不同，怎么教同一个「下一步」？** 老师眼中的一个词块，学生可能拆成两个。作者先把老师能产生同一文本开头的几条路径合并计分，再根据学生的分词规则扣掉会跨过学生边界的路径。若学生词表沿用老师的早期合并规则，可以精确计算；完全不同的词表则用搜索近似，把所得概率交给学生训练。[查看精读](#user-content-paper-cross)

**4. InfoTok｜一段静止画面和一段快速运动的视频，应该用一样多的词元吗？** 作者让编码器先读视频，再用一个分配器估计该保留多少信息，由压缩器把固定长度表示改成相应长度。最后把表示映射成离散编号并重建画面，对照固定配额方法，检查相同画质下能否节省编号。[查看精读](#user-content-paper-info)

**5. NextStep-1｜能否像接着写字一样，逐块生成图片，还保留连续细节？** 作者把文字切成离散词元，把图片压成连续向量，送进同一个按顺序读取的模型。轮到文字就选词，轮到图片就由小预测头从噪声生成下一块，再把生成结果接回上下文。模型还用编辑示例及好坏图对进一步训练。[查看精读](#user-content-paper-next)

## 篇目与核验

五篇均为 2026 年正式主会论文，4 篇 CCF-A、1 篇 CCF-B，3 篇 Oral、2 篇 Poster。引用使用北京时间 2026-12-10 的 OpenAlex 记录。早期 workshop 仅用于核对首发和去重，未计入主会篇数。首发字段采用能核验的日期或公开时间上界，详见清单。算例和伪代码是本文解释，未运行论文实验。[CCF 第七版正式目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR 官方程序](https://iclr.cc/virtual/2026/events/oral) · [EMNLP 官方程序](https://2026.emnlp.org/program/)

| 论文 | CCF／展示 | 可核验公开日期 | 引用 |
| --- | --- | --- | ---: |
| [StochasTok: Improving Fine-Grained Subword Understanding in LLMs](#user-content-paper-stoch) | A · Poster | 2025-04-27（上界） | 15 |
| [Tokenization as Structural Inductive Bias: Grapheme-Constrained Subwords for Multilingual Modeling and Vocabulary Surgery](#user-content-paper-graph) | B · Oral | 2026-10-25（上界） | 0 |
| [Cross-Tokenizer Likelihood Scoring Algorithms for Language Model Distillation](#user-content-paper-cross) | A · Poster | 2025-12-16（arXiv v1） | 7 |
| [InfoTok: Adaptive Discrete Video Tokenizer via Information-Theoretic Compression](#user-content-paper-info) | A · Oral | 2025-12-18（arXiv v1） | 15 |
| [NextStep-1: Toward Autoregressive Image Generation with Continuous Tokens at Scale](#user-content-paper-next) | A · Oral | 2025-08-14（arXiv v1） | 64 |

<a name="paper-stoch"></a>
<a name="user-content-paper-stoch"></a>

## 1. StochasTok: Improving Fine-Grained Subword Understanding in LLMs

ICLR 2026 主会 Poster，CCF-A，arXiv:2506.01687。作者的同题早期研讨会稿和正式扩充版作为同一研究处理。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e00e10efe3ed652b89044687b2f48c71-Abstract-Conference.html) · [官方 Poster](https://iclr.cc/virtual/2026/poster/10008114) · [作者实现](https://github.com/anyasims/stochastok)

### 保住原词表，让单词有多种切法

固定 BPE 在同一句文本上给同样的切分，稀有任务需要的拼写却可能藏在整词编号里。StochasTok 只做数据增强。先用原词表确定一条切分；对每个词元预存所有能拼回其原字节串的两块组合；每次从当前序列随机选一个位置，有候选就等概率挑一对替换。没有候选则跳过。后续还可再拆新出现的小块。原编码器和模型输出编号保持可用，微调或部署可切回确定性分词。

![StochasTok 原文图 2](assets/stoch-fig2.png)

图 2，ICLR 正式 PDF 物理第 3 页。三列从同一确定性切分开始，用不同种子选择要展开的位置与分解。先看下划线选中块，再找下一行变粗的两个块。图示是算法过程，与模型准确率无关。

令 $`x`$ 为原文本，$`\tau_0(x)`$ 是基础切分，初始长 $`n`$。$`p`$ 只是尝试次数比例，$`q_p(z\mid x)`$ 是上述随机过程诱导的分布；$`z_t`$ 与 $`z_{\lt t}`$ 为随机切分的第 $`t`$ 项和其历史。对一种采样切分，自回归链式法则先乘各条件概率，取负对数后转为和。按 $`q_p`$ 平均就是数据增强的训练目标，这个写法解释了同模型如何同时接纳不同切分。

```math
\mathcal L(\theta)=\mathbb E_{x,\ z\sim q_p(\cdot\mid x)}
\left[-\sum_{t=1}^{|z|}\log P_\theta(z_t\mid z_{\lt t})\right].
```

实际仍做常规因果交叉熵与固定上下文打包，无需独立奖励。设尝试 $`K=\lfloor pn\rfloor`$ 次，成功次数 $`S`$ 介于 0 和 $`K`$。每次成功恰增 1 项，所以新长度为 $`n+S`$，不能把 $`p`$ 直接当实际长幅。手算例取 10 块、两次尝试，一次把 example 拆为 exam 和 ple，第二次抽到无可拆的单字母，最终是 11 块。相同字符串可以获得不同条件预测任务。

```text
ids = base_tokenize(text)
repeat floor(expand_ratio * initial_length) times:
    j = sample_current_position(ids)
    if expansions[ids[j]] is nonempty:
        ids[j:j+1] = sample_pair(expansions[ids[j]])
train_causal_lm(pack(ids))
evaluate_with_standard_tokenization()
```

### 实验的有效条件和成本

50M Transformer 用 OpenWebText、GPT-2 BPE、512 上下文、批量 480、30k 预训练步、5k 预热，AdamW 余弦学习率 6e-4 至 6e-5。275M 模型用 FineWeb、1,024 上下文、批量 384、60k 步，权重用 Muon，头、嵌入和偏置用 AdamW。框架静态检查确认 GPT-2 实现用原词表的字节分解表，先处理训练数据、再进入常规训练。论文默认 $`p=0.1`$，对照设置中 0.01–0.2 仍有效。未找到 GPU 型号/卡数、墙钟、峰值、GPU-hours 或账单；多拆会改变等词元预算下见过的原文字节数。

![StochasTok 原文图 8](assets/stoch-fig8.png)

图 8，ICLR 正式 PDF 物理第 6 页。按训练及测试切分读多位数加法的验证准确率，对照字符级、确定性 BPE 及随机切分。数据由千以内整数对合成，答案按倒序格式表示。随机方案的高分包含未见过切分的测试，不能由此推断真实数学推理全面改善。

![StochasTok 原文图 9 和 10](assets/stoch-fig9-10.png)

图 9–10，ICLR 正式 PDF 物理第 7 页。左图是已做确定性预训练的 50M 模型，右图是公开 GPT-2，横轴是后续 LangGame 微调进度，比较随机继续预训练与同数据确定性继续预训练。主文称 50M 继续预训练 2k 步，附录 C.1 写 3k，复现时需锁定检查点；GPT-2 附录给 7k 继续预训练和 2k 下游步。结果由六类四选一拼写任务、CUTE 操作和加法支持，基座通用能力比较仍限于原文小型设置。词内哪些分解可用受旧词表限制，不能直接外推到更大模型或其他书写系统。

<a name="paper-graph"></a>
<a name="user-content-paper-graph"></a>

## 2. Tokenization as Structural Inductive Bias: Grapheme-Constrained Subwords for Multilingual Modeling and Vocabulary Surgery

EMNLP 2026 主会 Oral，CCF-B，官方节目 2706-MAIN，Session 2，F4-5。[ACL 论文集](https://aclanthology.org/2026.emnlp-main.972/) · [官方程序](https://2026.emnlp.org/program/) · [作者代码](https://github.com/submissionemnlp26-beep/structpiece-code) · [作者语料](https://doi.org/10.5281/zenodo.20033927)

### 如何给 BPE 加上书写边界和词尾偏好

Unicode 扩展字素簇是书写时组合在一起的单位，一个基字符及其结合符可能跨多个码位。StructPiece 先用 EGC 形成不可再分的底层单位；然后枚举语料词尾，按不同词型支持数过滤，避免只因一个高频词就判为词缀。$`W`$ 是不同词型集合，候选词尾出现在至少 $`3\log|W|+2`$ 个词型中才能进入集合 $`\mathcal M`$。在合法相邻对 $`a,b`$ 中，以出现频次 $`f(a\oplus b)`$ 为基础，拼接后落入集合加 $`\lambda=2`$，跨书写系统减 $`\gamma`$。指示函数在条件真时取 1，其余取零。

```math
S(a,b)=f(a\oplus b)+\lambda\mathbf1_{\{a\oplus b\in\mathcal M\}}
-\gamma\mathbf1_{\{\mathrm{script}(a)\ne\mathrm{script}(b)\}} .
```

设同脚本的两个候选分别出现 10 和 9 次，只有后者是入选词尾，得分为 10 与 11。最高分改选后者，但词频仍然有影响。如果某字符的结合附标在同一字素簇里，根本不会成为两个候选原子。实验涵盖九种语言、五套文字。印地语和泰米尔语用 IndicCorpV2，其余七种用 OSCAR。

![StructPiece 原文图 1](assets/graph-fig1.png)

图 1，ACL 正式 PDF 物理第 3 页。对应词缀发现、字素预切分和合并评分三阶段。结合原文图 2 的印地语例子可知，约束禁止 EGC 内断开，跨字素的合并则继续由得分决定。

### 词表手术和公平的计量单位

用最长匹配把新片段 $`t_i`$ 拆成旧词表片段列表 $`S_i`$；每个可匹配项用旧向量 $`e_j`$ 的平均初始化。设 $`E_{\rm old}`$ 为旧词嵌入矩阵，$`A`$ 为记录各行拆分权重的稀疏投影，$`Z`$ 仅为约 1.4% 找不到匹配的行提供 Xavier 初值。随后继续因果语言建模。对同一测试文本，$`\ell`$ 是所有词元的负对数似然和，$`n`$ 是词元数，$`c`$ 是字符数。

```math
E_{\rm new}=AE_{\rm old}+Z,\quad
\mathrm{PPL}=\exp(\ell/n),\quad
\mathrm{BPC}=\frac{\ell}{c\ln 2}.
```

若旧向量为 (2,0)、(0,4)，对应的二片段新向量就是 (1,2)。另取 12 字符文本：A 方案 3 词元、总损失 6 nats，B 方案 6 词元、总损失 7.2 nats。B 的 PPL 更低，约 3.32 对 7.39，BPC 却更高，约 0.87 对 0.72。同单位的整句对数损失才支持压缩比较。

```text
suffixes = find_productive_endings(unique_word_types)
merges = score_and_merge_on_egc_atoms(corpus, suffixes)
for target_piece in new_vocab:
    old_pieces = greedy_longest_prefix_decomposition(target_piece)
    init_row = mean(old_embeddings[old_pieces]) or xavier()
continue_causal_pretraining(new_vocab, matched_budget)
report_bpc_perplexity_and_recovery()
```

![StructPiece 原文图 3](assets/graph-fig3.png)

图 3，ACL 正式 PDF 物理第 4 页。沿 128k 旧矩阵、分解、均值池化和 32k 新矩阵阅读，虚线旁路是未匹配新词元。静态代码中可找到最长前缀 trie、训练与缓存结果入口；运行前要分清实际训练与读取已发布结果。

![StructPiece 原文图 4](assets/graph-fig4.png)

图 4，ACL 正式 PDF 物理第 5 页。用虚线找到同语言的三个点。NanoLM 统一 2 层、宽度 256、4 头、4,000 词表，批量 32、窗口 128、500 步共 2,048,000 词元、三种子。相对 SentencePiece BPE/Unigram，StructPiece 往低词元 PPL 和高 BPC 的方向移动。等词元不等原文长度，论文另外做了粒度匹配、组件消融与 50M/100M 词元复核。

![StructPiece 原文表 6](assets/graph-table6.png)

图 表 6，ACL 正式 PDF 物理第 8 页。固定 LLaMA-3.2-1B 基座、把词表从 128k 减至 32k，在 10k 步、2.6B 适配词元时比较。X-CSQA 三语平均从原基座 39.5% 到 StructPiece 35.3%，恢复率 89.4%，BPE 手术为 30.2% 和 76.4%。这些百分数分别是答对和恢复比例。EGC-only 手术恢复 87.4%，说明词缀加分的增量小于保护字素后的主增量。

资源按附录 Table 28，80GB 级高显存节点、BF16 和 DeepSpeed，记录峰值 40,320 MiB、活跃约 388 W。节点具体 GPU 型号/卡数、墙钟、GPU-hours 和费用未核实。47.1B 是较长语料预算，不能替代三种手术公平对照的 2.6B；土耳其等语言的词元数增加还会影响固定字符输入延迟。语料外的 Unicode 边界和长上下文效果要另验。

<a name="paper-cross"></a>
<a name="user-content-paper-cross"></a>

## 3. Cross-Tokenizer Likelihood Scoring Algorithms for Language Model Distillation

ICLR 2026 主会 Poster，CCF-A，arXiv:2512.14954。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/40d50fe20d5e6922dbb52d7da6de03f1-Abstract-Conference.html) · [官方 Poster](https://iclr.cc/virtual/2026/poster/10008081) · [作者代码](https://github.com/truongbuu/cross-tokenizer-scoring)

### 对齐的是事件，而不是编号

词元 ID 只在各自词表中有意义。将老师某一条独立分词的概率直接贴给学生，会漏掉通过更长词元产生同一前缀的路线。论文先把 BPE 写成从字节表逐次合并的序列。学生若取老师前若干条合并规则，老师输出可逐层反向拆分。找所有拆开后覆盖学生所需前缀的最短老师序列，并累加互斥路径的前缀概率。用覆盖结构缓存老师前缀状态，子词表情形可按每词元常数次模型调用生成完整条件分布；常数调用不代表枚举和向量运算零成本。理论采用规范分词假设，即老师不会生成重新编码后不同的非法路径。

![跨分词器打分原文图 2](assets/cross-fig2.png)

图 2，ICLR 正式 PDF 物理第 3 页。左侧纵向是字节字母表和按历史合并加入的词元，右侧给合并与逆拆。应按规则顺序截断，随意删除不构成文中所需的子词表。

若目标词表任意不同，先求老师诱导的字节前缀概率 $`P_0(s)`$，再运用目标 BPE 的边界递归。设目标候选序列为 $`e`$、解码文本为 $`s`$，集合 $`\Omega_e`$ 表示以 $`s`$ 开始但规范编码不以 $`e`$ 开始的延伸事件。按互斥事件分割得出目标前缀概率，并通过前后前缀的比求下一个目标词元 $`t`$ 的概率。

```math
P_V(e)=P_0(s)-P_0(\Omega_e),\qquad
P_V(t\mid e)=\frac{P_V(e\cdot t)}{P_V(e)} .
```

假设以字符串 a 开头的总质量是 0.60，其中 0.20 会被目标分词并进 ab、0.10 并进 ac，规范上以独立词元 a 开头的质量只剩 0.30。若父前缀质量是 0.60、加某候选后 0.18，条件概率则为 0.30。一般情形的精确递归最坏随合并差距指数增长。实作近似用束搜索配合空白或结束符找主要纠偏项，跨空白规则与语言的精度要重新衡量。

### 五项教师概率怎样训练整个词表

全部教师概率可得时做前向 KL。任意异词表只挑集合 $`Q`$（真值、学生 top-1、搜索候选），令 $`q_t,p_t`$ 分别为转换后的教师与学生概率，$`q_*,p_*`$ 为各自剩余质量。把剩余所有编号合成一桶，互斥各项交叉熵即与论文 partial KL 相差教师熵常数。最终以权重 $`\omega`$ 混合该项和真值 SFT。

```math
\mathcal L_{\rm partial}=-\sum_{t\in Q}q_t\log p_t-q_*\log p_*,
\quad q_*=1-\sum_{t\in Q}q_t,\quad p_*=1-\sum_{t\in Q}p_t .
```

```text
for student_prefix in training_examples:
    if shared_ordered_subvocabulary:
        q = sum_native_teacher_cover_paths(student_prefix)
    else:
        Q = target_student_top1_and_beam_candidates()
        q = score_byte_prefixes_and_subtract_boundary_mismatches(Q)
    save_teacher_targets_offline(q)
train_student(forward_kl_or_coarsened_cross_entropy + sft)
```

![跨分词器打分原文图 4 和表 1](assets/cross-fig4-table1.png)

图 4 与表 1，ICLR 正式 PDF 物理第 9 页。散点横轴近似概率、纵轴原概率，Qwen2.5-7B-Instruct 返回到自身的 sanity check 中 RMSE 0.015。表右为另一跨模型训练，Qwen2.5-Math-7B 教 Gemma2-2B，GSM8K 五样本准确率 55.6%，ALM+SFT 53.5%，原学生 52.3%，纯 SFT 47.9%。约 7,500 条离线软标签，批量 64、学习率 5e-6、全参数；一般打分约 0.5 秒一个查询词元，约 6 束、每束均长 10。论文表格没有把此耗时标成所有训练的墙钟。

![跨分词器打分原文表 2](assets/cross-table2.png)

图 表 2，ICLR 正式 PDF 物理第 9 页。Qwen2.5-1.5B 的 BF16 32k 词表约 2.53GB，原表 2.88GB，权重口径省约 12%。约 50k Alpaca 一轮热身，数学组再做 GSM8K 两轮，代码组以 OPC 与 Coder 老师蒸馏，离线 top-20。表 3 的 GSM8K 为四样本评估，32k FKL+SFT 63.0%，原始模型 60.2%，两组实验的样本设定不能混用。代码查到 merge 截断、覆盖 trie、离线目标和训练 loss；端到端显存峰值、总训练步数（GSM8K）、硬件、GPU-hours 与费用未披露。长词、不同预切分及遗漏大量概率的领域仍需对照。


<a name="paper-info"></a>
<a name="user-content-paper-info"></a>

## 4. InfoTok: Adaptive Discrete Video Tokenizer via Information-Theoretic Compression

ICLR 2026 主会 Oral，CCF-A，arXiv:2512.16975。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/432f048a844654ba981953491e6dc80e-Abstract-Conference.html) · [官方 Oral](https://iclr.cc/virtual/2026/oral/10010220) · [作者项目](https://research.nvidia.com/labs/dir/infotok/) · [代码与模型入口](https://github.com/YWolfeee/InfoTok)

### 先分配长度，再选择保留哪些位置

固定长度分词器给高动态和低动态视频同样的容量。InfoTok 把压缩拆成两个决策。第一步由 Cosmos 编解码器先重建视频，估计该片段比同批历史视频难压多少，给每个片段分配词元预算。第二步把像素重建误差聚合回时空块，让压缩器处理整个隐序列并保留较难重建的位置。保留向量用 FSQ 离散化；索引与位置掩码随序列传递，再由解压缩器恢复原网格，最后解码。Flex 在训练时变换整体预算，一个检查点支持多种压缩率。

![InfoTok 原文图 1](assets/info-fig1.png)

图 1，ICLR 正式 PDF 物理第 2 页。上方是长度估计与自适应压缩路径，下方是解压缩与画面恢复。绿色表示沿用的 Cosmos 模块，蓝色是可学习压缩/解压，紫色是预算来源；下排例图说明同一预算可在不同画面上分配不同词元数。

### 从信息量到码长，何处用了近似

若一个离散视频事件概率为 $`p(x)`$，理论自信息是 $`-\log_C p(x)`$ 个 $`C`$ 进制符号。以前缀码表述，长度受 Kraft 不等式约束，平均理想长度由熵给出下界。论文用带对数似然下界的模型做代理，因为真实概率未知。令 $`q_\phi(z\mid x)`$ 为编码近似后验，$`p_\theta(x\mid z)`$ 为解码条件概率，$`p(z)`$ 为先验。把 $`\log p_\theta(x)`$ 写成下界加一个非负后验 KL，得到下界。设 $`a(x)=-\mathrm{ELBO}(x)`$，$`\bar a`$ 为参考平均，$`\beta`$ 为目标平均词元数。

```math
\begin{aligned}
\mathrm{ELBO}(x)
 &= \mathbb E_{z\sim q_\phi}\log p_\theta(x\mid z)
    -D_{\rm KL}(q_\phi(z\mid x)\Vert p(z)),\\
N_x &\approx \mathrm{round}\big(\beta\,a(x)/\bar a\big).
\end{aligned}
```

如果暂且忽略取整与截断，对视频求平均可得 $`\mathbb E[N_x]=\beta`$。作者实作以重建误差代替整套 ELBO，并以 EMA 估计均值，长度至少为满长度的 1/16。整体重建目标是对视频、所选长度及编码随机性平均解码负对数概率，位置选择为离散掩码；不靠强化学习奖励。论文的近最优定理针对简化假设及最小化重建损失，实际有分布偏移、离散量化和视觉感知误差。

设两个同大小视频的误差为 2 和 6，平均 4，目标均值 100，得到 50 和 150，合计仍是 200。码本大小 $`C`$ 越大，每保存一个编号所需位数 $`\log_2 C`$ 越多。论文 C.3 用 33 帧、256 平方的满长 9,216，目标 BPP16 为 0.5625，扣去掩码 0.0625 后平均保留 4,608。不同码本比较应读位率而非只数编号。

```text
h = cosmos_encoder(clip)
err = pixel_error(cosmos_decoder(h), clip)
count = clipped_round(budget * mean(err) / history_mean)
keep = highest_patch_errors(err, count)
ids = quantize(transform(h)[keep])
learn_to_reconstruct(decode(expand(ids, keep)), clip)
```

### 同位率比较、消融与成本

![InfoTok 原文表 1](assets/info-table1.png)

图 表 1，ICLR 正式 PDF 物理第 7 页。TokenBench 与 DAVIS 都按共同的 256×256 裁剪口径。0.81 BPP16 时 TokenBench 上 InfoTok 的 PSNR 30.08、FVD 49，固定 Cosmos 为 30.01、49 但位率 1.00。0.56 时 InfoTok 为 29.27、70，ElasticTok 同位率 27.34、194。SSIM、LPIPS 与 FVD 是不同质量视角；等位率性能可比，和各基线原论文其他裁剪口径不可直接比。

![InfoTok 原文图 4](assets/info-fig4.png)

图 4，ICLR 正式 PDF 物理第 8 页。六个小图以 BPP16 为横轴分别看 PSNR、LPIPS、FVD；越左表示码率越小，质量方向以各纵轴为准。右侧统计额外网络计算次数；论文同样本对比附录给 RTX A5000、33 帧 256×256，Cosmos+InfoTok 1.23 秒、Cosmos+ElasticTok 13.45 秒。搜索上界消融在 0.56 下给 29.39 dB，Flex 29.30 dB；搜索比较不计入训练或 GPU-hours。

附录报总参数 123M，其中 Cosmos 105M、两侧八层压缩/解压模块 18M。33 帧片段、批量 1，AdamW 1e-4 余弦到 1e-5，调度标 100k、训练标 200k；用 4 节点 32 张 H100，约 4 天。按持续占用估算约 3,072 GPU-hours/模型，卡利用率、显存峰值、账单未报。训练随 Cosmos 的多来源和增强，TokenBench 与 DAVIS 是评估集。静态代码核对了运行均值分配、MSE 掩码和顺序掩码选项；复现时应锁定对应检查点与选择开关。评估覆盖重建，后续视频生成或长视频质量尚无相同强度的结论。

<a name="paper-next"></a>
<a name="user-content-paper-next"></a>

## 5. NextStep-1: Toward Autoregressive Image Generation with Continuous Tokens at Scale

ICLR 2026 主会 Oral，CCF-A，arXiv:2508.10711。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/974ff7b5bf08dbf9400b5d599a39c77f-Abstract-Conference.html) · [官方 Oral](https://iclr.cc/virtual/2026/oral/10009845) · [作者代码](https://github.com/stepfun-ai/NextStep-1) · [作者技术博客](https://stepfun-ai.github.io/NextStep-1/nextstep_1_blog/)

### 同一个因果模型，接两种输出头

文本词元是编号，可直接在词表抽样。像素块量化为编号会损失细节，连续输出却无法使用词表 softmax。NextStep-1 把图片经 Flux.1-dev 初始化的 VAE 压到 16 通道隐变量，按通道标准化，训练 tokenizer 时加入随机幅度的高斯扰动，降低采样漂移。以 2×2 space-to-depth 将邻近四格并成一个 64 维块。256² 图经 VAE 下采样后为 32×32，再并块后是 16×16，即 256 块；512² 同样计算为 1,024 块。把尺寸、图首尾标记、文字与连续块组成统一序列，Qwen2.5-14B 因果骨干用一维 RoPE，文字走语言头，图片走 157M、12 层、宽度 1,536 的流匹配头。

![NextStep-1 原文图 1](assets/next-fig1.png)

图 1，ICLR 正式 PDF 物理第 2 页。左边并入多种模态的训练序列，右边将当前位置的隐藏态传给小头，按条件把噪声变成目标块。读取图像时先走 tokenizer；生成时逐块回填，生成完才整体反变换和 VAE 解码。

设 $`h_i`$ 是在第 $`i`$ 项之前所得的条件隐藏态，$`y`$ 为洁净目标块，$`\epsilon`$ 是高斯噪声，$`t`$ 是从噪声端 0 到目标端 1 的时间。静态代码使用 $`t=\sigma(u)`$，$`u\sim\mathcal N(0,1)`$。直线路径对时间求导便知监督速度是 $`y-\epsilon`$。$`v_\theta`$ 是图像头，$`\mathcal L_{\rm CE}`$ 为文本词元交叉熵；原文常规训练权重为 0.01 比 1。

```math
\begin{aligned}
z_t&=(1-t)\epsilon+ty,\qquad \frac{dz_t}{dt}=y-\epsilon,\\
\mathcal L
 &=0.01\,\mathcal L_{\rm CE}
 +\mathbb E\left[\lVert v_\theta(z_t,t,h_i)-(y-\epsilon)\rVert_2^2\right].
\end{aligned}
```

取一个一维算例，目标 3，噪声 1，则半途中 $`z_{0.5}=2`$，真速度 2；预测 1.5 时一维 MSE 为 0.25。采样时没有真目标，从噪声开始用预测速度推进；即使只建模一个小块，仍需要多次小头计算。公开代码里可检查按图像 mask 汇总 MSE、流采样、CFG 条件与块拼接。默认参数和后续 NextStep-1.1 应分开。

```text
train_vae_with_reconstruction_perceptual_and_latent_noise()
train_causal_backbone_with_text_CE_and_patch_velocity_MSE()
for position in image_grid:
    condition = causal_transformer(previous_text_and_patches)
    next_patch = flow_sample(noise(), condition)
    append(next_patch)
decode_image(unpatchify(patches))
```

### 按阶段训练，再用图像偏好细调

VAE 微调 50k 步、批量 512，学习率 1e-5，线性预热 1k。主模型冻结图像 tokenizer，256² 的 200k、动态 256–512² 的 100k、精选样本退火 20k 步，分别约 1.23T、0.61T、40B 词元。SFT 10k 步、约 5B 词元；DPO 300 步。附录数据包括 Step-3 抽样文本、550M 过滤重标注图文对、视频与教程交错、约 1M 高质量编辑对，筛选含清晰度、水印、OCR 和图文一致性。并非所有样本均公开。

偏好阶段对约 20k 多样提示生成 16 张候选，用 ImageReward 排序，从前四随机选赢家、其余十二选输家；Self-CoT 版先让模型生成文字计划再复用排序。论文说明受 Diffusion-DPO 启发，未给完整每样本损失实现细节；本节流匹配 MSE 来自正文和已读代码，不把候选奖励与训练速度回归混同。

![NextStep-1 原文表 2](assets/next-table2.png)

图 表 2，ICLR 正式 PDF 物理第 6 页。GenEval 为 0.63、Self-CoT 0.73，GenAI-Bench Advanced 为 0.67 和 0.74，DPG-Bench 85.28。对照 Janus-Pro-7B 等自回归模型与 Flux.1-dev 等扩散模型，先用标记对齐是否改写或加推理，骨干、训练语料与预算仍不相同。编辑表 3 用另外的 Edit 模型和 1:1，ImgEdit-Bench 3.71，不能当作基础图文生成得分。

![NextStep-1 原文图 3](assets/next-fig3.png)

图 3，ICLR 正式 PDF 物理第 7 页。读每一块采样过程的均值与方差，上行未标准化时高 CFG 产生明显漂移，下行使用标准化后所示范围更稳定。附表 5 只重训 40M、157M、528M 的小头 10k 步，骨干相同，三个头在各指标差异有限且未全面超过基座，结论限于该消融。论文也展示高维潜变量下的块状或全局噪声失败样例。

训练 GPU 机型/卡数、墙钟、峰值、GPU-hours 和费用未披露。附录 A3 的 H100 单样本估算，256、1,024 块总延迟 2.82 和 11.31 秒，是理论计算；串行骨干仍是主要瓶颈。公开训练配置、采样入口和模型权重有助于验证局部模块，但完整语料、训练成本与大图稳定性仍影响端到端复验。

## 基础材料与检查记录

- 初读子词切分，可以从 BPE 原论文和 Unicode 字素边界标准入手。一个解释频率合并，另一个说明字符簇如何定义。[BPE 原论文](https://aclanthology.org/P16-1162/) · [Unicode 字素边界标准](https://www.unicode.org/reports/tr29/)
- 读可变码长与连续图像采样，可以先理解自信息、交叉熵与条件速度场。以上五篇的指标分清字节／字符、词元、位率和生成质量。[信息论教材](https://www.inference.org.uk/mackay/itila/) · [Flow Matching 原论文](https://openreview.net/forum?id=PqvMRDCJT9t)
- 图表均由正式 PDF 裁取，实验图没有重绘。图源、坐标、哈希、版本及全文 PDF 的逐页记录在当日资产目录。[原图来源](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-10/assets/SOURCES.md) · [PDF 核验](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-10/assets/QA.md)
