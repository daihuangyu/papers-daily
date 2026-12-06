# CCF-A/B 论文精读日报 · 2026-12-06

## 快速导读

**1. Revela｜检索器能不能靠读原文练出来？** 专业领域很少有人标注问题和对应文档。作者把相关文本放进同一批，让语言模型边读自己的前文，边借用同批材料续写。检索器调高能帮助续写的材料权重，上线后单独负责检索。[查看精读](#paper-revela)

**2. Q-RAG｜第一份证据怎样帮助找第二份？** 很多长文问题要拼几处事实，只按原问题找一次容易漏掉中间线索。作者先切块并给每块编码，每拿到一块就把它放回当前问题状态，重新估计下一块对最终找齐证据有多大帮助。训练以是否找齐证据为反馈，最后只把选中的短材料交给回答模型。[查看精读](#paper-qrag)

**3. MetaEmbed｜需要几个向量，运行时再定。** 一份视觉文档可能要同时匹配标题、区域和写法。只存一个向量容易漏信息，给每个原始位置都存向量又很贵。作者加入少量可学习的汇总位置，同时训练多个长度的前缀。检索时可只比较前几个向量，预算高时再使用更长前缀找细节。[查看精读](#paper-meta)

**4. DeepRAG｜每个子问题都值得去查资料吗？** 反复查会带进噪声，完全凭记忆则容易答错。作者先让模型分解问题，对每一步都尝试直接回答和查资料，选出答对且查得少的路径供模型模仿。随后用成对偏好或回答结果训练，让模型学会何时查、何时用已有知识、何时结束。[查看精读](#paper-deep)

**5. SmallReason-ColBERT｜小检索模型也能学着抓重点。** 小模型即使分别比对每个词，也容易把真正决定证据的词和普通词看得一样重。作者先用长短不一的问题做预热，再用容易误认的负例磨练基础模型，最后只训练一个很小的加权层。它提高关键字的分量，并让不同问题的打分尺度更容易比较。[查看精读](#paper-small)

## 篇目与核验

| 论文 | 主会与展示 | 首发 | OpenAlex |
| --- | --- | --- | ---: |
| [Revela](#paper-revela) | ICLR 2026 · A · [Oral](https://iclr.cc/virtual/2026/oral/10008351) | 2025-06-19 | 7 |
| [Q-RAG](#paper-qrag) | ICLR 2026 · A · [Oral](https://iclr.cc/virtual/2026/oral/10009945) | 2025-11-10 | 11 |
| [MetaEmbed](#paper-meta) | ICLR 2026 · A · [Oral](https://iclr.cc/virtual/2026/oral/10006563) | 2025-09-22 | 59 |
| [DeepRAG](#paper-deep) | ICLR 2026 · A · [Poster](https://iclr.cc/virtual/2026/poster/10009155) | 2025-02-03 | 119 |
| [SmallReason-ColBERT](#paper-small) | EMNLP 2026 · B · [Poster](https://docs.google.com/spreadsheets/d/1aXGTy_7Xeh-OXIs3iJSbDpUsZ6YhbfA76b17kBZH0Yk/edit?gid=943432490#gid=943432490) | 2026-08-29 | 1 |

2026 年主会录用为筛选口径。以 arXiv v1 记录核对首发，展示类型以正式日程为准，带配套海报的 Oral 只计一次。CCF 采用 2026 年第七版正式目录，物理页 57、58 分别列 ICLR A、EMNLP B。OpenAlex 数字为北京时间 2026-12-06 查询的记录，公开时长和领域不同。本文精读正式论文及附录共 98 页，并静态核对代码，实验结果来自论文。[CCF 官方目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [EMNLP 官方程序](https://2026.emnlp.org/program/)

<a name="paper-revela"></a>
## 1. Revela: Dense Retriever Learning via Language Modeling

**问题与直觉。** 检索器通常需要有人配好问题、正确文档和容易误判的负例。Revela 借语言模型预测下一个词的任务给检索器提供训练信号。读到某段解释一半时，若同批另一段能补出后面的术语，让模型更容易续写，两段就值得在检索空间里靠近。

**从相似度到损失。** 记 $`D_i`$ 为第 $`i`$ 份文档，$`B`$ 为同批文档数，$`E_\theta`$ 为检索器，$`e_i`$ 为归一化向量。缩放相似度后，仅在其他文档中做 softmax 得权重 $`w_{ij}`$。在每层，用当前文档的跨文档流查询张量 $`Q_i^h`$ 对同批外文档的纯文档分支 $`K_j^e,V_j^e`$ 做注意力，形成 $`b_{ij}`$。它与本篇的因果前缀作用 $`s_i`$ 相加。两个分支共享同层的注意力投影参数，文档自身仍屏蔽未来。$`d_h`$ 是每头维度，$`\tau`$ 是文档权重温度。

```math
\begin{aligned}
e_i&=\frac{E_\theta(D_i)}{\|E_\theta(D_i)\|_2},&
w_{ij}&=\frac{\exp(e_i^\top e_j/\tau)}
 {\sum_{k\ne i}\exp(e_i^\top e_k/\tau)},\\
b_{ij}&=\mathrm{softmax}\left(Q_i^h(K_j^e)^\top/\sqrt{d_h}\right)V_j^e,&
h_i&=s_i+\sum_{j\ne i}w_{ij}b_{ij},\\
\mathcal L&=-\sum_{i,t}\log p_{\Phi,\theta}(x_{i,t}\mid x_{i,\lt t},D_{\ne i}).
\end{aligned}
```

$`x_{i,t}`$ 是真实下一个词，$`\Phi`$ 为语言模型参数。损失先通过每层加权和流到 $`w_{ij}`$，再通过 softmax 流到检索向量。若只看某一层，令 $`a_j=e_i^\top e_j/\tau`$，则 $`\partial h_i/\partial a_j=w_{ij}(b_{ij}-\sum_k w_{ik}b_{ik})`$。也就是说，相关文档的贡献需与当前混合背景比较。真实训练仍是多层耦合，不等价于用注意力权重作为监督标签。

**手算（本文示例）。** 三份文档中，一个查询对另外两份的缩放相似度分别为 1 和 0，权重为 0.731 和 0.269。若跨文档注意力在某维输出 2 和 -1，额外上下文在该维约为 1.193。本地输出若是 0.5，合计约 1.693。哪个方向真能降低预测损失，要由语言模型输出层和对应目标词决定。

```text
for related_document_batch in unlabeled_corpus:
    encode and compute non-diagonal retrieval weights
    run causal self stream and weighted cross-document stream
    backpropagate next-token loss into retriever and language model
at serving: encode queries and documents; search by vector similarity
```

**数据、代码与成本。** 339,409 篇 Wikipedia 文档抽成 320,000 批，代码领域取 StackOverflow、教程与库文档共 358,763 批。代码语料句界切块至 120 词，正式训练输入最多 160 token，默认每组 16，3B 可用组大小 8。解码器式编码用 EOS 汇聚和 Query/Passage 前缀，训练采用 LoRA rank 256、bf16、学习率 $`10^{-4}`$、100 warmup、梯度累积 8。原文为 4 张 A100 80 GB、1 epoch，Wiki 约 10,000 步和 44 小时，代码语料约 11,000 步和 48 小时。分别折算为 176、192 A100-hours，属于按持续占卡估算。峰值显存与实际费用未披露。代码里的 trainer 接入 passage 和其前半段查询表示，训练脚本使用作者修改的 Transformers 支持跨文档分支。

![Revela 原流程](assets/revela-fig1.png)

图 1A · 原图 1，ICLR 正式 PDF 物理页 2。左侧同批文本送入检索器，右侧语言模型消费加权跨文档上下文，虚线表示预测损失回传。颜色对应示例文档，示意关系不是相关性标签。

![Revela CoIR](assets/revela-table1.png)

图 1B · 原表 1，ICLR 正式 PDF 物理页 7。CoIR 十项任务平均 nDCG@10，Revela 3B 为 60.1、同规模 REPLUG 53.9、E5-Mistral 7B 57.3、Voyage-2 56.3。比较最后一行，再回看单个任务，Revela 在部分领域低于最佳结果。商业 API 数值来自原基准，监督来源与模型规模各异。

![Revela BRIGHT 与 BEIR](assets/revela-fig3.png)

图 1C · 原图 3，ICLR 正式 PDF 物理页 7。左右为不同基准，纵轴均为 nDCG@10。用实心柱看不同规模 Revela，BRIGHT 左图 Revela 3B 为 20.1、E5-Mistral 17.9。BEIR 右图 Revela 3B 为 45.6，与 E5-PT 持平。图中计算量是报告口径下的对比，不能据此推断端到端部署费用。

**消融与复现。** 原文图 4 将组大小从 4、8 调到 16，比较各自的 CoIR 和 BEIR。组增大通常提高成绩，但显存、组内文本覆盖以及任务难度随之变化。作者附录还比较冻结语言模型与共同训练、不同语言模型和检索器尺度。复现先锁定语料分组种子和两个分支的 mask，验证本篇未来词不可见、同批权重对角线为零。组内若缺可互补证据，自监督信号会变弱。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0343104ddbfc48f35f06aaae88980e48-Abstract-Conference.html) · [作者代码](https://github.com/TRUMANCFY/Revela) · [微软研究项目页](https://www.microsoft.com/en-us/research/publication/revela-dense-retriever-learning-via-language-modeling/) · [Stanford 信息检索教材](https://nlp.stanford.edu/IR-book/)

<a name="paper-qrag"></a>
## 2. Q-RAG: Long Context Multi-Step Retrieval via Value-Based Embedder Training

**问题与直觉。** 一个事件中的时间、人物和地点可能分散在数百万 token 中。第一块证据对原问题看似关系不大，但可以打开后续检索。Q-RAG 学「现在选这块，之后凑全证据的希望多大」，生成器只在检索结束后读少量选中内容。

**状态、动作与公式。** $`s_t`$ 是问题和已经检出的块，按原文位置排序。动作 $`a`$ 是此前未选过的候选块，选中后加入状态再从候选中删除。动作嵌入 $`E_a(a,i)`$ 同时编码块内容和位置 $`i`$，论文采用旋转位置编码。状态编码 $`E_s(s_t)`$ 随证据更新。用内积逼近动作价值 $`Q_\theta`$，训练时按温度 $`\alpha`$ 作 Boltzmann 采样，推理可选最高分或做束搜索。只有终止时找齐金标事实才给 1，平时为 0。$`\gamma`$ 是折扣，$`\theta'`$ 为缓慢更新的目标网络。

```math
\begin{aligned}
Q_\theta(s_t,a)&=\langle E_s(s_t),E_a(a,i)\rangle,&
\pi_\theta(a\mid s_t)&=\mathrm{softmax}_{a\in A_t}(Q_\theta(s_t,a)/\alpha),\\
V_{\theta'}(s)&=\alpha\log\sum_{a\in A(s)}\exp(Q_{\theta'}(s,a)/\alpha),&
\mathcal L_Q&=\mathbb E[(Q_\theta(s_t,a_t)-G_t^\lambda)^2].
\end{aligned}
```

软值是最大化「策略加权 Q 加上熵奖励」的闭式解。将最优性条件写成概率正比于 $`\exp(Q/\alpha)`$，代入就得到 log-sum-exp。$`G_t^\lambda`$ 用几何权重混合不同步长的有折扣回报与目标网络估值，最后一项对应一直走到终点，$`\lambda`$ 越大越依赖更长的实际轨迹。PQN 使用新采样的并行轨迹，省去在回放缓存中反复为大量旧文档块重算嵌入。

固定提交的实现可写成
```math
G_t^\lambda=r_{t+1}+\gamma(1-d_{t+1})
 \left[(1-\lambda)V_{\theta'}(s_{t+1})+\lambda G_{t+1}^\lambda\right].
```
其中 $`d_{t+1}`$ 在真实终止时为 1，滚动批末采用软值做自举。

**手算（本文示例）。** 状态下两块的价值是 0.6 和 0.2，温度 0.2，差除以温度得 2，高值动作概率约 0.881。软值为 $`0.6+0.2\log(1+e^{-2})\simeq0.625`$。若一步后接此状态、本步奖励 0、折扣 0.99，一步目标约 0.619。当前 Q 若为 0.5，平方误差约 0.014。

```text
embed candidate chunks with original positions
for rollout on current retrieval policy:
    score remaining chunks by state-action dot products
    sample next chunk and update the ordered state
    assign terminal support-fact coverage reward
fit Q to multi-step targets; slowly update target encoder
at serving: choose chunks greedily or with beam; answer with frozen LLM
```

**训练与实现。** 公开域训练用 HotPotQA，并测 MuSiQue 分布偏移，RULER 与 BabiLong 有合成任务，前者包括 NIAH。BabiLong 用 64 token 块，HotPotQA 至多 220，MuSiQue 至多 110。长文合成任务用 Contriever，公开域用 multilingual-e5-large 和 gte-multilingual-base。只训练检索嵌入，答题模型为 QwQ-32B（公开域）或 Qwen-4B（长文实验）。作者给出 AdamW 学习率 $`1.5\times10^{-5}`$、warmup 1,000、有效 batch 96，$`\gamma=0.99,\alpha=0.05,\lambda=0.5`$，EMA 0.02。单张 80 GB A100 每模型不超过 12 小时，即至多 12 A100-hours；精确更新数、峰值显存、费用未披露。代码区分训练轨迹、支持事实评估和冻结 LLM 生成；各数据配置需要分别固定。

![Q-RAG 环境](assets/qrag-fig1.png)

图 2A · 原图 1，ICLR 正式 PDF 物理页 3。动作侧先编码块，状态侧每步根据已有证据重编问题。注意箭头从同一池取新块，并把更新后的状态用于下一轮。

![Q-RAG BabiLong](assets/qrag-fig2.png)

图 2B · 原图 2，ICLR 正式 PDF 物理页 6。横轴是长文长度，纵轴答题准确率，左右分别比较多任务均值与需要至少三个事实的 QA3。线的样式区分直接训练与相关数据训练。极长区间只可对照有报告的曲线；10M 是检索环境大小，生成器没有读入 10M token。

![Q-RAG 开放域表现](assets/qrag-table2.png)

图 2C · 原表 2，ICLR 正式 PDF 物理页 8。HotPotQA 的 Q-RAG Fact F1 0.93、Beam 0.97，MuSiQue OOD 为 0.71 对 0.61，平均 Ans F1 为 0.64 对 0.59。两种检索器用同一 QwQ-32B 生成；Beam 另给金标事实数，部分其他基线直接引用已发表结果。

**消融及边界。** BabiLong QA3 比较去熵正则、替换目标递推中的参数以及去慢目标网络。表 3 的 1M 三种子均值分别为完整模型 96.5、无 Soft-Q 93.3、无目标网络 75.9。无目标网络的误差条大，不能仅看均值。HotPotQA 增加检索步数可提高事实覆盖，也可能带入无关块。训练要求金标事实，论文没有把答案打分单独当训练奖；强相关文档大量并列、块分界切开证据、早停阈值不稳时要分开报告。复现冻结生成器和输出上限，对齐候选池与事实标注，再同时汇报事实 EM/F1 和答案 EM/F1。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/372dee09e0c3c17df69d990b4735adac-Abstract-Conference.html) · [作者实现](https://github.com/griver/Q-RAG) · [强化学习基础](http://incompleteideas.net/book/the-book-2nd.html)

<a name="paper-meta"></a>
## 3. MetaEmbed: Scaling Multimodal Retrieval at Test-Time with Flexible Late Interaction

**问题与直觉。** 一张报表可以凭标题找到，也可以凭某个小单元格找到。双编码器只存一个向量时，不同细节容易被压在一起。ColBERT 式晚交互保留多向量，但给所有原始词或图块都存向量，索引会随文档扩张。MetaEmbed 在文本或图文序列后附可训练的汇总位置，从最后一层取这些位置的向量。训练让短前缀就能检索，长前缀补充更加局部的线索。

**目标。** 组 $`g`$ 规定保留 $`r_q^{(g)}`$ 个查询向量和 $`r_c^{(g)}`$ 个候选向量，相邻组长度嵌套。向量 $`u_i`$ 与 $`v_j`$ 分别代表查询和文档的 Meta 位置输出。对每个查询向量，先找与候选最相近的那一个向量，再把这些最大值相加。记 $`S_b^+`$ 为第 $`b`$ 条的正例 MaxSim 分数除以温度 $`\tau`$，$`S_{bv}`$ 为其与第 $`v`$ 条正例的对应交叉分数，$`S_b^-`$ 为该查询的显式难负例分数。每组做一次 InfoNCE，最终联合加权，论文各组权重 $`\omega_g=1`$。

```math
\begin{aligned}
s_g(q,c)&=\sum_{i=1}^{r_q^{(g)}}\max_{1\le j\le r_c^{(g)}} u_i^\top v_j,\\
\mathcal L_g&=-\frac1B\sum_{b=1}^B
 \log\frac{e^{S_b^+}}{e^{S_b^+}+\sum_{v\ne b}e^{S_{bv}}+ e^{S_b^-}},\\
\mathcal L&=\sum_{g=1}^{G}\omega_g\mathcal L_g .
\end{aligned}
```

每个前缀单独计算损失，最前面的向量参与最多组，尾部向量只需在更大的预算中承接细节。保留更多文档向量时，每个既定查询向量的最大值不会下降，但候选相对次序可以改变。只忽略软硬件常数，比较的基本工作量为 $`O(r_qr_cd)`$，$`d`$ 为向量维度，索引负担随 $`r_c`$ 线性增长。

**手算（本文示例）。** 两个查询向量和两个文档向量的点积行分别为 (0.6, 0.7) 和 (0.1, 0.8)。预算 (1,1) 的分数 0.6，(2,2) 为 0.7+0.8=1.5。若另一篇在小预算得 0.65，但在大预算只有 1.2，两者排序便翻转。增加预算会改变打分机会，需要用独立测试集测排名。

```text
append learnable query or candidate meta tokens
encode inputs and extract final-layer vectors at meta positions
for each preset prefix budget:
    compute MaxSim with in-batch candidates and hard negative
    add its contrastive loss to the shared training objective
at serving: truncate stored embeddings to selected prefixes and rank
```

**训练、数据与成本。** 训练仅混用 MMEB-train、ViDoRe-train 和每条一个显式难负例，MMEB 各子集留 1% 验证。基座有 Qwen2.5-VL 3B/7B/32B，另验证 PaliGemma 3B 与 Llama-3.2-Vision 11B；LoRA rank 与缩放均为 32，温度 0.03，预热 500 步。7B 用 32 张 H100 训练 3,500 步、约 30 小时，约 960 H100-hours。正式正文 §4.1 写全局 batch 2,048，附录表 4 的 7B 行写 1,536，两种口径并存。32B 另列 64 张 H100、25 小时，即按占卡估算 1,600 H100-hours。卡容量口径不等于实测峰值，峰值与账单未披露。公开实现包含 late interaction、嵌套对比损失和训练入口。

![MetaEmbed 原模型图](assets/meta-fig1.png)

图 3A · 原图 1，ICLR 正式 PDF 物理页 2。与左上单向量、右上传统晚交互对照，下半部展示 Meta Tokens 和多预算对比训练。候选侧长度可比查询侧长，两侧各取自己的嵌套前缀。

![MetaEmbed 预算曲线](assets/meta-fig3.png)

图 3B · 原图 3，ICLR 正式 PDF 物理页 8。横轴为查询与候选向量预算，纵轴是同一 MMEB 上的 Precision@1。7B 全预算 76.6，32B 78.7。比较同一面板和同一基座；同尺度单向量基线显示的差值并非端到端时延提升。

![MetaEmbed 索引与计分](assets/meta-table3.png)

图 3C · 原表 3，ICLR 正式 PDF 物理页 9。7B 在 A100 上评 100,000 候选、计分批 1,000，使用 bf16 索引。预算 (1,1) 为 0.68 GiB、1.67 ms、71.3%，(16,64) 为 42.72 GiB、6.25 ms、76.6%。时间均值与波动来自十次、只测计分。查询编码、索引构建与线上并发开销另算。

**消融与复现。** 关闭 MMR 后，3B 在 ViDoRe v1 的 (1,1) 相对启用版低 9.0 点，高预算时差距缩小。ViDoRe v2 表 2 中 7B 的平均 nDCG@5 是 61.3，ColQwen2 2B 为 57.5，训练数据和基座各异。复现同步记录向量长度、候选规模、峰值索引显存与候选生成时间，确保检索粒度比较用了同一文档集合。需要证明质量收益来自训练时嵌套时，应控制相同基座与正负对。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/288720e07ddd4c9e2bfdab2d3cdbfd02-Abstract-Conference.html) · [作者代码](https://github.com/facebookresearch/MetaEmbed) · [ColBERT 基础](https://arxiv.org/abs/2004.12832)

<a name="paper-deep"></a>
## 4. DeepRAG: Thinking to Retrieve Step by Step for Large Language Models

**问题与直觉。** 多跳问答可以把总问题拆开逐步作答。每个中间问题都查一次既贵又可能引入无关材料，完全不查则会跳过模型原本不知道的事实。DeepRAG 先构造「答对又少查」的演示，再校准模型在每一步查询还是靠内部知识的决定。

**状态、模仿和两个校准目标。** 状态 $`s_i`$ 含原问题和已解决的子问题、答复及查到的文本。每步先决定是否结束，继续时提出 $`q_i`$ 并在查和不查间分支。搜索用优先队列按累计检索次数取轨迹，预算内找到正确终止时停止，无正确轨迹则丢弃。只要每次查的代价非负且队列按总成本展开，它返回搜索范围内的最低检索代价正确轨迹。模仿阶段对外部文档 token 作 mask，学习自己输出的子问题、路由标记和回答。正文式 1 写成两项概率之和后取对数，附录与代码实现需区分。本文把常规 token 级 mask 监督的直觉写为「仅对模型负责生成的 token 累加负对数概率」，没有用它替代原公式作数值复算。

离线校准把最低成本路径上的决策片段与另一种决策片段配对。记 $`y_w,y_l`$ 为该子问题的偏好和备选标记，$`\pi_\theta,\pi_{\mathrm{ref}}`$ 为训练和参考策略，$`\beta`$ 是对数比缩放。在线版本对最终正确且格式合法的答案，以检索次数 $`n`$ 扣分，上限 $`T`$。错误但格式有效给 $`s_{\mathrm{fmt}}`$，格式错误给 0。以下把式 2 的共同条件简记为 $`c=(s_i,q_i)`$。

```math
\begin{aligned}
u(y)&=\log\frac{\pi_\theta(y\mid c)}{\pi_{\mathrm{ref}}(y\mid c)},\\
\mathcal L_{\mathrm{off}}&=-\log\sigma\bigl(\beta[u(y_w)-u(y_l)]\bigr),\\
R(o,n)&=\begin{cases}
0,&\text{invalid format},\\
s_{\mathrm{fmt}},&\text{valid, incorrect answer},\\
1-\alpha\min(T,n),&\text{valid, correct answer}.
\end{cases}
\end{aligned}
```

$`\sigma`$ 是 sigmoid，$`\alpha`$ 控制每次额外检索扣分。在线 GRPO 在同题轨迹内按组均值和标准差标准化最终奖励，依新旧策略概率比做裁剪优化，外部文本不计入策略梯度。回看训练日志时需要同时看答案分和平均检索次数。

**手算（本文示例）。** 格式正确，取作者的 $`\alpha=0.1,T=5,s_{\mathrm{fmt}}=0.1`$。查 1 次答对得 0.9，查 3 次答对得 0.7，答案错但格式对得 0.1。达到 5 次以后这一惩罚不再增长，需要另外观察实际检索操作数。若离线优、劣标记相对于参考的对数比为 0.4 和 0，$`\beta=1`$ 时偏好损失约 0.513。

```text
for question, gold_answer in training_questions:
    search direct and retrieval branches using retrieval-count priority
    keep cheapest correct completed trajectory within depth budget
imitate retained trajectories, ignoring retrieved text in the loss
calibrate route decisions using preference loss or online GRPO
at inference: ask a subquestion, choose whether to search, then continue or finish
```

**数据、工具、计算。** HotpotQA 与 2WikiMultihopQA 各采 4,000 条用于模仿，各额外采 1,000 条做校准。合成时 Qwen-2.5-72B 负责问题分解和带检索回答，目标基座负责凭内部知识作答。正式基座 Llama-3-8B-Instruct、Qwen-2.5-32B，检索采用 BM25 和 Wikipedia，在线训练使用 VeRL。作者代码快照可核对优先队列构造、离线偏好样本和两阶段训练脚本，完整在线校准流水线未核实。训练卡型、总步数、时长、峰值显存、GPU-hours 与费用在正式论文中未核实。初版 arXiv 题名用 “Retrieval”，主会用 “Retrieve”，为同一工作。实验数字以正式版为准。

![DeepRAG 总流程](assets/deep-fig2.png)

图 4A · 原图 2，ICLR 正式 PDF 物理页 3。左侧两色分支对应凭内部知识与调用检索，右侧将最低成本正确路线上对应的节点用于离线校准，或按终局奖励更新在线策略。图中的工序为训练，推理按一条选中的轨迹走。

![DeepRAG 对比结果](assets/deep-table1.png)

图 4B · 原表 1，ICLR 正式 PDF 物理页 7。按相同基座块读平均列。Llama-3-8B 下 Imi、离线、在线分别为 39.78、41.47、42.36，R1-Searcher++ 40.85。Qwen-2.5-32B 则分别为 32.21、35.72、41.05，对照 37.94。表里星号指是否用同一训练数据的对照，并非每个方法均配平搜索预算。

![DeepRAG 辅助训练消融](assets/deep-figs6-7.png)

图 4C · 原图 6 与 7，ICLR 正式 PDF 物理页 9。用双纵轴分别读分数与检索次数。图 6 比较最低成本演示、最高检索次数演示和随机路径，图 7 比较最优路线上构造偏好与全节点等做法。图 7 句级变体检索次数较少但分数明显降低，少查本身不是成功标准。

**复现边界。** 正确性判定、检索库版本和路径过滤共同决定模仿数据。缺证据时直接回答也可能产生看似合理的错误，轨迹训练的成本需要计入教师和搜索。正文 §5.4 对两个极端策略的一处括注与紧随其后的文字和图 5 方向相反，报告按图与后文的定义解读。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/bdff657cb9351656c025da8e1dc538a4-Abstract-Conference.html) · [作者代码](https://github.com/icip-cas/DeepRAG) · [RAG 基础](https://arxiv.org/abs/2005.11401)

<a name="paper-small"></a>
## 5. SmallReason-ColBERT: An Ultra-Small Late-Interaction Retriever for Reasoning Intensive Retrieval

**问题与直觉。** 一个小检索器要同时识别普通关键词和推断出真正的证据关联。给每个查询词同样权重时，长问题中的背景叙述也会累积分。该方法先让 32M 模型学到较好的词向量，再训练只看查询词的小权重头。权重作用于词到文档的最佳匹配，模型仍能利用不同文档中的局部证据。

**机制、训练损失与推导。** 将 ModernBERT 式小 ColBERT 的输出投影扩至 128 维。对查询第 $`t`$ 个向量 $`Q_t`$ 和文档第 $`j`$ 个向量 $`D_j`$，记 $`m_t(d)=\max_j Q_t^\top D_j`$。文档向量在比较前归一化，PAD 被屏蔽。把单行权重 $`W`$ 和偏置 $`b`$ 作用于 $`Q_t`$ 后用 sigmoid 限到零与一之间。先训练基座的对比损失，再冻结它，仅训练 129 个头参数。门控头的训练使用未归一化和，评测改成除以查询权重总和。

```math
\begin{aligned}
w_t &=\sigma(WQ_t+b),\\
s_u(q,d)&=\sum_t w_t m_t(d),\qquad
s_n(q,d)=s_u(q,d)/\sum_t w_t,\\
\mathcal L_{\mathrm{pair}}
&=-\log\sigma(s_u(q,d^+)-s_u(q,d^-)).
\end{aligned}
```

最后一行将二候选交叉熵改写成 sigmoid，$`d^+,d^-`$ 为同一查询的正负文档。归一化分母为只依赖查询的正数，故对固定查询文档排序严格不变。若改在训练中使用 $`s_n`$，分数差收缩且归一化会产生对权重的额外梯度项；作者实测该改法收敛在约 $`\log 2`$ 并掉 3.59 点。初始化 $`W=0,b=5`$ 令每个有效位置门值同为约 0.993，排序从无门控基线开始。

**手算（本文示例）。** 查询有两个词，假设权重 0.8 和 0.2。文档 A 的最佳匹配是 0.9、0.1，B 是 0.5、0.85。无权时 A 为 1.0、B 为 1.35，B 排前。加权未归一化结果为 0.74 与 0.57，A 排前；权重和为 1 时归一化分数完全相同。若两权重同时乘同一个合法系数，归一化排名仍一样，但训练对数胜负的量级会不同。

```text
widen projection; warm up the base with varied-length reasoning pairs
polish with contrastive learning on mined hard negatives
freeze the base and initialize the one-layer gate uniformly
train the gate using unnormalized weighted MaxSim margins
at retrieval: divide by the query-side total weight and rank
```

**数据、实现与成本。** ReasonIR-VL 约 245K triples 做预热，再合并 ReasonIR-HQ 与 BGE-Reasoner 约 2.7M triples。缓存对比学习用批内负例，后段加入跨编码器挖出的难负例。基座预热 8 张 H100 约 8 小时、1 epoch、每卡 batch 32、累积 4、学习率 $`10^{-5}`$；磨练同样 8 张卡约 16 小时，累积 2、学习率 $`5\times10^{-6}`$。查询/文档最大 256/2,048，bf16 和 FlashAttention 2。头用 AdamW、学习率 $`5\times10^{-4}`$、batch 16、3,000 步，单 H100 约 12 分钟。按占卡换算基座 192、头 0.2 H100-hours，峰值显存、基座两阶段精确梯度更新数和实际费用未披露。代码阅读核对了投影扩宽、预处理、缓存对比、头的两套打分和逐块穷举评测。

![SmallReason-ColBERT 原流程](assets/small-fig1.png)

图 5A · 原图 1，ACL Anthology 正式 PDF 物理页 3（印刷页 10566）。左侧显示查询门值如何进入逐词 MaxSim，右侧三阶段从基座预热、难负例磨练走到冻结式门控微调。

![SmallReason-ColBERT 主结果](assets/small-table1.png)

图 5B · 原表 1，ACL Anthology 正式 PDF 物理页 5（印刷页 10568）。BRIGHT 的 12 子集平均 nDCG@10，原 32M 18.16、训练后无门 19.61、有门 21.41。150M Reason-ModernColBERT 已发表 22.62，同评测协议重跑是 21.97。均值接近仍有子集差异，留意 Pony 采用较短查询上限。

![SmallReason-ColBERT 评分消融](assets/small-table6.png)

图 5C · 原表 6，ACL Anthology 正式 PDF 物理页 8（印刷页 10571）。固定基座，IDF 得 20.06，Top-4 MaxSim 得 21.66，有门主方法 21.41。阈值门控只有十个子集，需和相同子集的主模型 20.16、Top-4 的 20.37 对照。

**局限与复现。** 扩大头到两层未提高主结果，归一化训练的消融也说明单看函数表达能力不够。NanoBEIR 的头版本平均 60.00，低于无头的 60.93。多向量索引及穷举 MaxSim 的成本仍在，参数量小不能直接推出低延迟。训练开源流程需要记录输入数据去重、负样本来源、检索文档集和每个拆分截断长度。本文主会归属取 ACL Anthology 与 EMNLP 官方 1217-MAIN Poster，作者个人列表存在 Findings 写法，正式刊载及程序一致。[正式论文集](https://aclanthology.org/2026.emnlp-main.460/) · [作者代码](https://github.com/DataScienceUIBK/SmallReason-ColBERT) · [ColBERT 基础](https://arxiv.org/abs/2004.12832)

## 关联阅读

想训练检索器，可先读 Revela 与 SmallReason-ColBERT，分别看原始文本自监督和专业难负例。想改变问答流程，可以对照 Q-RAG 的「下一块」和 DeepRAG 的「下一步要不要搜」。当系统的主要限制是多向量索引，MetaEmbed 的预算曲线可以直接帮助设定测量口径。
