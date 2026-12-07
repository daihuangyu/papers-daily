# CCF-A/B 论文日报 2026-12-07｜预训练资源与 MoE 效率

## 快速导读

**1. 固定语料，还能把预训练做好多少？** 优质数据用完后，反复读同一批文本容易过拟合。作者先为大模型重新调好训练轮数、学习率和权重衰减，再让多个模型从不同随机起点独立学习，合并它们的预测。最后用教师模型生成文本，混入原始语料训练更小的学生模型，把一部分收益保留到便于部署的单模型里。[查看精读](#paper-infinite)

**2. 专家模型和稠密模型怎样公平比？** 专家模型每次只调用部分模块，省下的算力常被用来读更多新数据，导致难判断收益来自哪里。作者先分别调好两类模型的结构，再固定总参数和训练算力扫描激活比例，最后规定两者只能看同样多的独特语料，让专家模型靠复读用完算力预算。[查看精读](#paper-equal)

**3. 怎样凑齐来源可追溯的大语料？** 开放文本分散在档案馆、论文库和代码平台，历史扫描件还会产生识别错误。团队记录每份文档的来源和许可，依来源做分段与扫描纠错，处理重复、隐私和有害内容，随后训练两款小模型检验语料能否支持多语种学习。[查看精读](#paper-common)

**4. 专家更多、更小，GPU 怎样跑得快？** 路由会复制词元，专家分到的工作量也常填不满 GPU 的计算块。作者重排前后向，把取数并进计算并降低激活缓存，再让取数与乘法重叠。训练时还微调各专家收到的词元数，让硬件少算空白位置，评测时使用常见路由。[查看精读](#paper-sonic)

**5. 一个专家模型如何适应多档推理预算？** 固定数量训练出的专家早已习惯一起工作，部署时突然减少人手，准确率可能陡降。作者在训练时轮换启用的专家数，并允许不同层独立抽签。推理时沿用同一权重按预算取排名靠前的专家，也能把更多计算拨给前半段的层。[查看精读](#paper-mat)

## 篇目与核验

本期收录 5 篇 2026 年正式主会论文，4 篇 CCF-A、1 篇 CCF-B，3 篇 Oral、2 篇 Poster。ICLR Oral 论文即使还有海报展示也只计一次。首发指可核验的 arXiv v1 日期，采用 UTC。引用是北京时间 2026-12-07 查询的 OpenAlex 快照，选题兼顾主题和公开时长。五篇以正式会议 PDF 为准，裁图和记录位于 assets。精读的手算与机制解释为本文推演，未运行训练或推理实验。[CCF 官方第七版目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR Oral 日程](https://iclr.cc/virtual/2026/events/oral) · [EMNLP 官方日程](https://2026.emnlp.org/program/)

| 论文 | CCF／展示 | 首发 | 引用 |
| --- | --- | --- | ---: |
| [Pre-training under infinite compute](#paper-infinite) | A · Oral | 2025-09-18 | 49 |
| [Mixture-of-Experts Can Surpass Dense LLMs Under Strictly Equal Resource](#paper-equal) | A · Oral | 2025-06-13 | 13 |
| [Common Corpus: The Largest Collection of Ethical Data for LLM Pre-Training](#paper-common) | A · Oral | 2025-06-02 | 49 |
| [SonicMoE: Accelerating MoE with IO and Tile-aware Optimizations](#paper-sonic) | A · Poster | 2025-12-16 | 31 |
| [Training Matryoshka Mixture-of-Experts for Elastic Inference-Time Expert Utilization](#paper-mat) | B · Poster | 2025-09-30 | 11 |

<a name="paper-infinite"></a>

## 1. Pre-training under infinite compute

ICLR 2026 主会 Oral，CCF-A。首发 arXiv:2509.14786。正式论文 §2–7 和附录 B–G 分别给出基准、极限外推、蒸馏和评估。[论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/79682ef54677a2cb3dfb8383b372037f-Abstract-Conference.html) · [官方 Oral](https://iclr.cc/virtual/2026/oral/10008474) · [固定提交代码](https://github.com/marin-community/marin/tree/2374743eafba8e8687b05e0ba6ed1fc96a0880a6/experiments/data_efficiency) · [作者主页](https://www.konwoo.kim/)

### 固定的是哪些资源

把唯一语料词元数记为 $`D`$，重复 $`E`$ 轮只让模型累计读取约 $`ED`$ 个词元。论文问的是，在 $`D`$ 固定且允许增加训练和推理计算时，哪些训练方法能把验证损失进一步压低。作者用 DCLM 的嵌套子池控制数据量，以 200M 档作主要实验，保留同分布固定验证集 1,024 个序列、约 4M 词元。单模型主要规模为 150M、300M、600M 和 1.4B。标准参照也搜索学习率和训练轮数，保留常规 0.1 权重衰减。轮数过多时训练继续拟合，验证性能反而可能变差。

![正式论文图 1，标准、正则和集成比较](assets/infinite-fig1.png)

图 1，ICLR 正式 PDF 物理第 2 页。横轴为总参数量，纵轴为同一 200M 种子词元环境中的 DCLM 验证损失；红色为标准方法，紫色为重调正则，蓝绿色为集成，水平虚线为拟合渐近值。右列的数据效率倍率由数据扩展曲线换算，实心点对应有限规模的实验。

### 训练目标为何没变，验证损失却能变

目标依然是因果语言模型的交叉熵。设 $`T`$ 为一个批次计入目标的词元数，$`x_t`$ 是第 $`t`$ 个目标词元，$`x_{\lt t}`$ 是它之前的上下文，$`p_\theta`$ 是参数 $`\theta`$ 给出的下一个词元分布，$`\log`$ 取自然对数。权重衰减由 AdamW 更新实现，和训练的预测损失分开。以去耦更新式表示，$`\eta_t`$ 是当前学习率，$`\lambda`$ 是衰减系数，$`u_t`$ 是 Adam 按一、二阶矩缩放的梯度方向。

```math
\begin{aligned}
\mathcal L_{\rm LM}(\theta)&=-\frac1T\sum_{t=1}^T\log p_\theta(x_t\mid x_{\lt t}),\\
\theta_{t+1}&=(1-\eta_t\lambda)\theta_t-\eta_t u_t.
\end{aligned}
```

大模型在小语料上容量富余。加大 $`\lambda`$ 提高权重增长的代价，实际需同时调整学习率和轮数。论文先搜索单模型配置，再用多个独立随机种子训练同结构成员。设 $`z_j(v)`$ 为第 $`j`$ 个成员给词元 $`v`$ 的 logit，$`V`$ 为词表，$`K`$ 为模型个数。平均 logit 后再做归一化，相当于将各成员概率的几何平均重新归一化。推导用到每个成员自己的 softmax 分母对 $`v`$ 为常数，归一化时抵消。

```math
\begin{aligned}
p_{\rm ens}(v)
&=\frac{\exp(K^{-1}\sum_{j=1}^K z_j(v))}
 {\sum_{u\in V}\exp(K^{-1}\sum_{j=1}^K z_j(u))}\\
&=\frac{\prod_{j=1}^K p_j(v)^{1/K}}
 {\sum_{u\in V}\prod_{j=1}^K p_j(u)^{1/K}} .
\end{aligned}
```

本文手算：三个候选词，两个成员分别给 (0.8, 0.1, 0.1) 与 (0.2, 0.7, 0.1)。各词几何均值约为 0.400、0.265、0.100，归一化后约 (0.523, 0.346, 0.131)。第一个词若为真值，集成损失约 0.65；两个成员的损失分别约 0.22、1.61。这个例子说明集成可压低几次很糟的预测，仍可能输给某个成员。

### 两个扩展极限与 5.17 倍的含义

作者为固定数据拟合 $`N`$（以十亿为单位的成员参数量）的验证损失。$`A_D`$ 为有限规模的损失系数，$`\alpha_D`$ 是衰减指数，$`L_{\infty,D}`$ 为拟合的残余损失。随后对固定 $`N`$ 的有限 $`K`$ 拟合同类曲线，以各自的 $`K\to\infty`$ 估计作输入，再沿 $`N`$ 拟合一次。单模型 200M 档的指数约 1.02，渐近约 3.43；固定 300M 的一条集成比较曲线约 3.34；联合配方的估计约 3.17。联合各尺寸的成员超参采用单模型调优配置的两倍轮数、半倍衰减这一经验选择。

```math
\widehat L(D,N)=A_DN^{-\alpha_D}+L_{\infty,D},
\qquad \lim_{N\to\infty}\widehat L(D,N)=L_{\infty,D}.
```

![正式论文图 5，两次渐近拟合](assets/infinite-fig5.png)

图 5，ICLR 正式 PDF 物理第 6 页。左边同色点对应相同成员规模的多个集成大小；右边把其拟合渐近值再随成员规模扩展，并标出标准训练和单模型正则的参考。5.17 倍是验证损失对齐时，标准方法所需唯一语料与联合方法语料之比，依赖两条数据扩展拟合。主实验含实际有限模型，极限值是外推。

### 从多教师到单模型与实现

训练公开代码以 Marin 的数据作业切分并词元化 DCLM，选择不同种子启动独立成员。蒸馏脚本读入真实和教师自回归生成的数据流，按批次比例混合，重新初始化同大小学生并训练普通下一词元交叉熵。附录 F 对无提示、温度 1 的采样比较集成 logit 和独立成员，报告从成员各自采样的学生更好。这一步是文本蒸馏。上线部署学生时只推理一个成员大小的模型。

```text
real, validation = tokenize_and_split(data_budget, fixed_holdout)
for size in sizes:
    hp = tune_lr_epochs_decay(real, validation, size)
    for seed in seeds:
        members[size, seed] = pretrain(real, size, hp, seed)
measure_validation(average_logits(members))
synthetic = sample_unconditionally(selected_members, temperature=1)
student = pretrain_from_scratch(mix_batches(real, synthetic))
```

![正式论文图 8，蒸馏和自蒸馏](assets/infinite-fig8.png)

图 8，ICLR 正式 PDF 物理第 8 页。紫点为 300M 级单模型，蓝绿线为 300M 成员集成，粉星为 8 成员教师蒸馏到单模型，绿星为同规模自蒸馏。读纵轴 3.57、3.32、3.36，可用约 (3.57−3.36)/(3.57−3.32)=84% 复算，原文用未四舍五入数报告 83%。附录 F 等处理词元消融下，混真实数据的自蒸馏损失 3.4373，仅用合成数据为 4.0693，教师为 3.7103。

**资源与边界。** 普通训练为 Llama 式自回归、AdamW、梯度范数裁剪 1、前 1% warmup 后余弦降至 0，FP32 参数与 BF16 计算。多数作业运行在 TPU v4-64 或 v4-128；主要蒸馏配方真实数据重复 16 轮，集成蒸馏按 1:9 约处理 33.4B 词元，自蒸馏按 1:3 约处理 13.4B；两者各只生成 10B 合成池，集成配方会复用合成文本。未找到跨扫参、教师生成和评测的统一步数、墙钟时长、峰值显存、总 TPU 小时或费用。不同种子与数据规模会改变拟合，Appendix I.1 报告渐近值跨三种子波动不超过约 0.02；下游只测 PIQA、SciQ、ARC-E 等该规模有辨识力的任务。先复核固定验证集与随机种子的脚本，才适合对照曲线，不宜把外推倍率搬到不同领域或同算力预算。

<a name="paper-equal"></a>

## 2. Mixture-of-Experts Can Surpass Dense LLMs Under Strictly Equal Resource

ICLR 2026 主会 Oral，CCF-A。首发 arXiv:2506.12119，早期题名为问句。正式论文 §3–7 与附录 E 记录参数化、结构选择、数据复用和 SFT。[论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9cc31843e462534ea65c8edfe85741c2-Abstract-Conference.html) · [官方 Oral](https://iclr.cc/virtual/2026/oral/10007429) · [作者模型发布](https://huggingface.co/kamanphoebe/moe_surpass_dense) · [Farseer 固定版本](https://github.com/Farseer-Scaling-Law/Farseer/tree/d2198e30fd1b9765598fcec4ea8e321477eb810d)

### 先把三本账分清

固定总参数 $`N`$ 大致控制存放权重的体量，固定训练 FLOPs $`C`$ 控制理论算术量，固定唯一词元 $`\widehat D`$ 控制原始语料量。$`D`$ 是累计处理词元，可以靠复读达到预算。MoE 每个 token 的注意力和共享模块仍要运行，仅路由专家按需调用。它的归一化激活率 $`r_a=N_a/N`$ 用激活的非词表参数 $`N_a`$ 除总非词表参数，和本文其他章节所用的统计口径须按各篇定义理解。

### 从层结构推到等算力的重复轮数

令 $`D_m`$ 为隐藏宽度，$`L=L_e+L_d`$ 是总层数，$`L_e,L_d`$ 分别为专家层和稠密层数。$`S`$ 是序列长度。稠密 FFN 扩张率 $`\alpha=D_{\rm ff}/D_m`$；$`\mu=(D_{\rm se}+ED_e)/D_m`$ 是专家层总 FFN 宽度比，$`\beta=(D_{\rm se}+KD_e)/D_m`$ 为激活比。$`D_{\rm se}`$ 是共享专家总内部宽度，$`D_e`$ 是单路由专家内部宽度，$`E,K`$ 分别是路由专家总数和激活数。对 MHA 的四组投影计四份 $`D_m^2`$，SwiGLU 两个上投影加一个下投影计三份。将 $`\mu`$ 换成 $`\beta`$ 得到参与当前词元计算的参数。

```math
\begin{aligned}
N&\simeq D_m^2[(4+3\mu)L_e+(4+3\alpha)L_d],\\
N_a&\simeq D_m^2[(4+3\beta)L_e+(4+3\alpha)L_d],\\
M&\simeq 2N_a+4D_mSL,\qquad C\simeq 3MD .
\end{aligned}
```

$`M`$ 为每词元前向 FLOPs。线性层一次乘加计两 FLOPs，第二项近似计注意力两次矩阵运算，反向加前向用约三倍前向量估算。此处遵循原文式 (8) 的乘加口径，忽略小路由器和归一化开销；式 (6) 左侧首项按其右侧等式应为 $`2N_a`$。令 $`M_m,M_d`$ 为 MoE 和 dense 的前向成本，$`R_c=M_m/M_d`$。固定 $`C`$ 后，MoE 必须处理 $`D_d/R_c`$ 个词元，其中 $`D_d`$ 为稠密基线的累计数。固定 $`\widehat D`$ 时，平均扫过语料 $`D/\widehat D`$ 轮。

本文手算：供两组的唯一语料均为 100M 词元。若 $`M_d=10`$、$`M_m=4`$ 以同单位计，dense 看 100M 一次，MoE 同预算须看 250M，即两次全量加半次。若内核占用率和通信不同，两组实际时间仍会不同。

### 公平比较怎样实现

先贪心搜索结构，试验稠密与专家层组合、共享专家、路由权重归一化、每词元 top-K、模型宽深比与专家维度。再对已调模型，在多个规模扫描 $`r_a`$：固定 $`D`$ 获得一组算力点，固定 $`C`$ 比较最佳激活区间。严格复用令 $`\widehat D`$ 与对应 dense 相同，宽松复用只约束训练两轮。训练和验证使用内部不同分布的数据，主要是网页、数学和代码，附录给混合比例。因果交叉熵作训练目标。验证用每字符比特数 $`\mathrm{BPC}=-\sum_t\log_2 p_\theta(x_t\mid x_{\lt t})/n_{\rm chars}`$，其中 $`n_{\rm chars}`$ 是相同文本字符数；若总负对数为 6 bit、共 12 字符，BPC 为 0.5。表 4 报告词表 65,536、Adam、权重衰减 0.1、裁剪 1 和余弦退火，warmup 约总步数 1% 并夹在 200 到 2,000 步之间。

```text
dense, moe_shapes = tune_both_backbones(total_parameters)
for moe in moe_shapes:
    cost = estimated_forward_flops_per_token(moe)
    processed = target_flops / (3 * cost)
    assert unique_pool_size == dense_unique_pool_size
    fit_lm(repeat_until(unique_pool, processed))
    evaluate_bpc_on_same_text()
compare_downstream_after_the_reported_sft_recipe()
```

![正式论文图 1，约 2B 模型固定数据和固定算力比较](assets/equal-fig1.png)

图 1，ICLR 正式 PDF 物理第 6 页。左边看固定训练词元与不同 MoE 激活率导致的曲线，右边固定约 9.1e20 FLOPs，和 2B dense 水平线比较。约 20% 最低，15%–48% 一段胜过同 FLOPs dense，最低点 BPC 低 0.0064，仍高于 1.64e21 FLOPs dense 约 0.0049。此图的最优区间依赖数据量和模型形状。

![正式论文图 2，约 7B 模型比较](assets/equal-fig2.png)

图 2，ICLR 正式 PDF 物理第 7 页。右图把 7B MoE 的固定处理算力点按独特数据、严格复用、宽松两轮分别连线；横轴为非词表参数激活率，纵轴 BPC。约 20% 为优选点，但曲线含不同唯一语料预算。严格式应和唯一语料匹配的 dense 对照核对，图中高预算 dense 不代表严格等算力。

![正式论文表 2，7B SFT 任务](assets/equal-table2.png)

图 表 2，ICLR 正式 PDF 物理第 9 页。左列 dense 预训练 5.45e21 FLOPs，中右 MoE 约 2.86e21，右列严格复用。MMLU 三列 31.26、32.92、24.57，而 MUSR 为 35.98、35.58、48.94，任务间方向不一。按行读分数，按列先核对预训练算力和数据口径。

**实现与复现。** Farseer 的 BaseMoEArchitecture 以激活专家数累加 FFN 参数与计算，基础类分列注意力、FFN 和词表，数据工具读取配比。作者模型页提供发布入口。完整内部语料、逐次训练实现和各实验卡型/卡数、峰值显存、总 GPU-hours、耗时、费用未核实；推理本篇主要给 FLOPs 近似而无相应实测时延。激活低会增加路由通信和小矩阵比例，算术量节省换成时间收益需要另测。§7 的下游增益也与语料复读和任务构成有关。


<a name="paper-common"></a>

## 3. Common Corpus: The Largest Collection of Ethical Data for LLM Pre-Training

ICLR 2026 主会 Oral，CCF-A。论文首发 arXiv:2506.01732，数据集卡将第一版数据发布日期记作 2024 年 11 月。论文数据采用会议版的统计。[论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2b5c5689fae6fa9a4883e73e511d52c8-Abstract-Conference.html) · [官方 Oral](https://iclr.cc/virtual/2026/oral/10011886) · [作者数据集](https://huggingface.co/datasets/PleIAs/common_corpus) · [作者博客](https://huggingface.co/blog/Pclanglais/common-corpus) · [工具入口](https://github.com/Pleias/open_data_toolkit/tree/cf397a502a1e9460750b6149fb373753baa5f26f)

### 公开下载之后，还需要做什么

预训练需要量大、来源多样的文本。这里的问题是如何在放大规模的同时，记录每份文本从哪来、按什么许可开放，并让扫描件、代码和不同语言的文档能进入同一训练流程。正式论文附录 B 的清单约 5.17 亿文档、1,998,647,168,282 个按 PleIAs 分词器计数的词元。六类为政府、文化、科研、代码、网页与语义数据。团队称元数据中为绝大多数内容记录原始 URL 和许可，逐条证据及许可条款仍需要按数据集和使用场景核对。当前数据卡写的是 2,267,302,720,836 个词元，后续扩容统计与论文的实验版本分开。

![正式论文图 1，各类文档语种面积](assets/common-fig1.png)

图 1，ICLR 正式 PDF 物理第 2 页。按颜色认子库，再读子库内语言标注。矩形面积表示收录词元构成，Open Culture 和 Open Government 占大块；这不是模型性能图，也不能从“Other”推断某个特定小语种的规模。

### 从来源登记到训练样本

作者先选有清楚出处的档案、机构和开放库。文化史料常经历原始 OCR，Segmentext 修复断行与段落。OCRoscope 用快速统计信号做初筛，OCRerrcr 以约 400M 的 DeBERTa-v2 式模型判断错误位置，OCRonos 用 Llama 3 8B 架构处理选定的损坏文本。重度损坏时作者承认输出可能变成改写。隐私处理用 Presidio 和定制正则检测电话、电邮、IBAN、IP、URL 等，再用格式相近的虚构值替换。针对历史公网内容用 Celadon 多语种毒性评分；该分类模型约 140M，训练用约 2M 带合成标注样本。去重依赖上游去重和部分 PDF 元数据。不同来源需要不同处理路线，清单的同一字段不能说明经过完全相同的清洗步骤。

```text
for source in curated_public_collections:
    for record in ingest(source):
        keep_provenance_and_license_fields(record)
        if source_contains_scanned_documents:
            segment_text(record)
            estimate_ocr_errors(record)
            correct_selected_text(record)
        apply_source_specific_privacy_and_quality_filters(record)
        deduplicate_where_supported(record)
        emit_text_and_metadata(record)
train_autoregressive_models(selected_mixture)
evaluate_multilingual_tasks_and_quality_distributions()
```

### 公式是怎么服务核验的

本文用词元类型比例和下一词元损失说明两个层次。令 $`n`$ 为文档计量分词后的词元数，$`u`$ 是不同类型数，质量诊断的类型比例 $`\mathrm{TTR}=u/n`$ 对文档长度敏感。若一个文档词序列为 A、B、A、C，比例是 3/4；重复整篇一次变成 3/8，内容词表没有变。也可用分词肥力比较同一语种的同一批句子。设 $`W`$ 是空格切分得到的词数，$`s_i`$ 是词 $`i`$ 包含的子词数。在这种近似计量里，总词元数为各词的子词数之和。学语言模型时目标仍是最大化真下一个词元的条件概率，取负对数后逐词元平均。下式 $`T`$ 为训练目标词元数，$`x_t,x_{\lt t}`$ 分别指目标和其前缀，$`p_\theta`$ 为模型预测。若 4 个词拆成 1、2、1、3 个子词，肥力为 1.75；概率 0.5 对应单词元约 0.693 nats。数据集论文的新增贡献是来源记录与处理工具，没有引入奖励。

```math
\mathrm{fertility}=\frac{\sum_{i=1}^{W}s_i}{W},
\qquad
\mathcal L_{\rm LM}=-\frac1T\sum_{t=1}^{T}\log p_\theta(x_t\mid x_{\lt t}).
```

![正式论文图 4，六项质量统计](assets/common-fig4.png)

图 4，ICLR 正式 PDF 物理第 9 页。30 万抽样文档的六项质量指标按来源堆叠，先认字符重复、类型比例等横轴，再看颜色带的密度。代码语法和政府固定术语会改变分布，不能用统一阈值从图中判定所有低质量文本。论文给构成和质量诊断图，未找到一张把所有处理环节串起来的统一原流程图。

### 模型、训练成本和多语评估

两款 Llama 式模型共享基于代表性样本训练的 65,536 词表。350M 用约 1T 过滤语料，1.2B 用 Common Corpus 加过滤子集三轮；文中给 2,944 与 23,040 H100 小时。以同样的 H100 小时单位，后者约为前者 7.83 倍；该倍率包含模型和训练配方差异。未找到与这些数字可直接换算的统一卡数、墙钟、峰值显存、更新步数和实际账单。推理评测使用 LM Evaluation Harness。数据卡和工具 README 可核对字段与组件入口，完整的会议版端到端脚本没有核实。

![正式论文表 2，两种规模的多语基准](assets/common-table2.png)

图 表 2，ICLR 正式 PDF 物理第 10 页。两组分别为数百 M 与约 1B 的模型，同行同指标比较。MultiBLiMP 中 350M 的 0.774 对 Gemma 3 270M 的 0.762；1.2B 的 0.797 接近 Gemma 3 1B 的 0.799。XStoryCloze 与 XCOPA 上 Gemma 3 的两档均更高。训练量、分词、规模和数据都不同，表 2 不能独立识别去重、OCR、PII 或许可过滤各自对准确率的贡献。

**复现边界。** 子库语言配比不均，OCR 质量检测可能受语种影响，虚构值替换仍受识别召回限制。论文中电话号码识别措辞由基础配置的约 55%–60% 提升至约 85%，不可外推到所有隐私字段。复查时需要锁定数据版次与分词器，并用相同语种及样本数重复质量诊断。组件卡支持有针对性地验证其中几步，不能凭统计指标证明全库许可或匿名化质量。

<a name="paper-sonic"></a>

## 4. SonicMoE: Accelerating MoE with IO and Tile-aware Optimizations

ICLR 2026 主会 Poster，CCF-A。首发 arXiv:2512.14080。正式版增加了 B300 部分。本文以 ICLR 论文 §2–6 和附录 C–G 为准。[论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/6ed5bf446f59e2c6646d23058c86424b-Abstract-Conference.html) · [官方 Poster](https://iclr.cc/virtual/2026/poster/10010074) · [固定版本代码](https://github.com/Dao-AILab/sonic-moe/tree/371fcce5752b750b53e856a3f9ac9ed6d61eeaea) · [作者 Blackwell 技术说明](https://github.com/Dao-AILab/sonic-moe/blob/371fcce5752b750b53e856a3f9ac9ed6d61eeaea/assets/2026-04-22-sonicmoe-blackwell.md)

### 为什么同样的数学算量会跑得更慢

细粒度专家用更多内部宽度小的专家替换少量宽专家。一个词元复制给多个专家，会加重 HBM 读写，稀疏时各专家收到少量词元，拼成 Grouped GEMM 后仍要按硬件 tile 算齐。设 $`T`$ 是批内词元数，$`E`$ 是专家总数，$`K`$ 是一个词元通常选的专家数，$`d`$ 是模型宽度，$`n`$ 是专家内部宽度，$`T_e`$ 是专家 $`e`$ 收到的词元数。算术强度是每字节数据流动能换来多少 FLOPs。在近似均匀路由下，$`T_e=T\rho`$，其中 $`\rho=K/E`$。$`G=d/n`$ 是粒度。原文式 (4) 采用 BF16 与近似的读写计数。

```math
\begin{aligned}
I&\simeq\frac{6T_e nd}{4T_e n+6nd+4T_e d}\\
 &=\frac{3}{(2+2G)/d+3/(T\rho)}.
\end{aligned}
```

分子由 SwiGLU 两个上投影、一个下投影相加；分母计参数与激活读写字节，忽略部分中间量写入。除以 $`2T_e nd`$ 即可化简。在 $`d,T`$ 固定时，专家越细或参与比例越小，分母越大，吞吐越容易受内存限制。该推理使用均匀分派假设。论文的优化是改变实现和训练路由，基础因果 LM 模型没有另加奖励。

### 不存哪些激活，为什么梯度仍能算

列向量记法下，$`a_{te}`$ 是专家激活，$`W_{2,e}`$ 为下投影，$`s_{te}`$ 为路由权重，$`\mathcal E_t`$ 为 token $`t`$ 的已选专家，$`O_t`$ 为输出，$`\bar O_t`$ 为损失对输出的上游梯度。向 $`s_{te}`$ 求导时，先将 $`\bar O_t`$ 经 $`W_{2,e}^{\mathsf T}`$ 投到宽度 $`n`$，复用于激活梯度与门控梯度。内积恒等式让反向不必为求门控梯度读回前向 $`W_{2,e}a_{te}`$。路由得分归一化的梯度随后另行反传。

```math
\begin{aligned}
O_t&=\sum_{e\in\mathcal E_t}s_{te}W_{2,e}a_{te},\\
g_{te}&=W_{2,e}^{\mathsf T}\bar O_t,\qquad
\bar a_{te}=s_{te}g_{te},\\
\frac{\partial\mathcal L}{\partial s_{te}}
&=\bar O_t^{\mathsf T}W_{2,e}a_{te}
 =g_{te}^{\mathsf T}a_{te}.
\end{aligned}
```

本文手算：若专家激活是标量 3，下投影列为 (1, 2)，上游梯度为 (4, 5)，原先须点乘 (3, 6) 得 42。先算投影梯度是 14，乘 3 同样得 42；若门控为 0.25，该专家激活梯度为 3.5。除了这条代数路径，取数时按路由索引直接读原词元，省去长寿命的专家重排缓存。作者还把异步搬运、矩阵乘法和收尾操作排成流水，尽量重叠执行。

![正式论文图 8，八个 kernel 的前反向图](assets/sonic-fig8.png)

图 8，ICLR 正式 PDF 物理第 19 页。上半从左向右读上投影、下投影、输出聚合，下半从输出梯度处追踪五个反向 kernel。黄色框标 kernel，结合原文算法 2、3、5 区分临时写出和为反传缓存。算法减少按 $`TKd`$ 增长的大缓存，仍有前向暂存和路由索引。

### 词元取整改变了什么

先做逐 token 的正向 top-K，统计每专家频次，再对每个专家按路由得分排列 token。原来已分到的 token 总排在候选补位 token 之前。把频次取到最近 tile 倍数，向下时删除原分配最低分的一段，向上时用额外 token 补齐。作者默认上取整只在更近时选择；每专家只动尾部不足一块。举例 tile 为 4、分配数为 3 和 5，普通填充使用 12 个位置实际算 8 个有效输入，利用率约 67%。取整先给第一个专家补一项，再从第二个移除一项，两个 tile 都有效共 8 个位置；可改变 token 参与的专家，不能用输出逐位一致来验证。这一步用于训练，作者公平评估时切回逐 token top-K。

```text
routes = token_choice_topk(router_scores, k)
for expert in experts:
    ranked = sort_prefer_existing_routes(expert, routes, router_scores)
    routes[expert] = ranked[:nearest_tile_count(len(routes[expert]))]
out = grouped_forward_with_fused_gather(tokens, routes)
loss = next_token_cross_entropy(out) + 0.01 * balancing_loss
grouped_backward_with_short_lived_intermediates(loss)
```

![正式论文图 1，粒度扫描](assets/sonic-fig1.png)

图 1，ICLR 正式 PDF 物理第 2 页。在 30B 条件、H100 环境，横轴改变专家粒度且保持纸面总参数与 FLOPs 量级，左图看单层峰值激活、右图看前向吞吐。对比 ScatterMoE、MoMoE 等时，请读相同粒度处的颜色，不按左、右图各自最高点比较。

![正式论文图 6，H100 与 B300 内核数据](assets/sonic-fig6.png)

图 6，ICLR 正式 PDF 物理第 8 页。上为 H100、下为 B300，分别比较前向和反向 TFLOPS。各小图固定模型规模和词元规模，颜色区分内核，横轴是不同的专家配置。部分基线不支持个别细粒度配置。跨设备条形图须先看纵轴尺度，同一时长的优化前后也不可用混合精度不同的指标自行替换。

**资源、代码与边界。** H100 上约 7B、专家内部宽 256 的峰值单层激活比 ScatterMoE 少 45%。摘要给 Hopper 特定比较的 1.86 倍吞吐，§6.2 约 1.4B/7B 的单层吞吐提升约 40%，定义和配置不同。FSDP-2 约 7B 实测 64 张 H100 为 213B 词元/天，ScatterMoE 用 96 张为 225B；每卡每天约 3.33B 对 2.34B，分布式两组拓扑与卡数不同。质量实验用去重 FineWeb-Edu、上下文 4,096、SwiGLU、0.01 均衡损失且无 router Z-loss，0.5B/1.8B 各处理 40B 词元，1.4B 处理 100B；理论更新步数分别约 40k、40k、50k，按表 10 的 1M/1M/2M 批量折算。表 1 里 1.8B 的 TR 对普通路由验证困惑度 13.10 对 13.12，任务平均 53.5 对 52.8，作者对平均每专家至少约两 tile 的条件有更好的稳定证据。未找到这些质量训练逐跑卡数、墙钟、完整显存、总 GPU-hours 和费用。静态代码核对 MoE 入口、归一化路由、前反向内核和取整基准；完整 FSDP 测速和下游训练未执行。文中部分取整收益只测主内核，不含 router，完整系统需另测路由、通信和收敛。

<a name="paper-mat"></a>

## 5. Training Matryoshka Mixture-of-Experts for Elastic Inference-Time Expert Utilization

EMNLP 2026 主会 Poster，CCF-B。首发 arXiv:2509.26520。官方日程条目 4283-MAIN，Session 2 Poster A，Board 17。实验与实现细节见正式论文 §3–4、附录 B–D。[ACL Anthology](https://aclanthology.org/2026.emnlp-main.1449/) · [官方日程](https://2026.emnlp.org/program/)

### 固定专家数的训练给推理留下什么问题

稀疏 MoE 可以让每个词元只经过少数专家。但一个始终用 6 个专家的检查点，缩到 1 个时，路由排名和表示都可能改变，留下的模块无法弥补被切掉的能力。作者希望相同的模型权重支持多档运行。训练从固定 $`k=1`$ 的基础检查点继续，每个全局 batch、微批次或每层重新抽选择的专家数。最稳妥的主配方之一是层级均匀抽样，各层可以不同。部署时按当时预算选每层的 $`k`$，沿用原 top-k 推理接口。

![正式论文图 1，现有模型扫描专家数](assets/mat-fig1.png)

图 1，EMNLP 正式 PDF 物理第 2 页。横轴为活跃专家数，纵轴为 MMLU；三条曲线分别对应 DeepSeek-V2-Lite、Qwen3-30B-A3B-Base 与 RedNote-Dots.LLM1.Base。虚线指默认的 8 路设置。往左读准确率下降，对照同一条线；这张图用现有模型提出问题，M-MoE 训练的结果在表 1。

### 从概率路由到预算抽样

令 $`x`$ 是一层的输入向量，$`W_g`$ 为路由权重矩阵，$`s=\mathrm{softmax}(xW_g)`$ 是专家概率向量。$`\mathcal T_k`$ 是前 $`k`$ 名的集合，$`F_i(x)`$ 是专家 $`i`$ 的输出。截掉其它专家后，以被选概率之和重归一化，使权重仍加起来等于 1。对固定的 $`s`$，预算增加会保留之前入选的专家。实际运行时，前层容量变化会改变后层的 $`x`$，因此必须验证同一词元换预算时排名是否仍相关。

```math
y_k=\sum_{i\in\mathcal T_k}
  \frac{s_i}{\sum_{j\in\mathcal T_k}s_j}\,F_i(x).
```

层 $`\ell`$ 的候选 $`k_\ell`$ 默认在 $`1,\ldots,6`$ 均匀抽样。容量加权用单调分数 $`f(k)=\log k`$ 和温度 $`\tau`$，指数化给 $`\exp(\log k/\tau)=k^{1/\tau}`$。以下 $`j`$ 遍历可选预算。$`\tau`$ 大时接近均匀，减小它增加高容量出现频率。论文也试每 token 选概率累计过阈值的 top-p 路由。

```math
\Pr(k_\ell=k)=\frac{k^{1/\tau}}{\sum_{j=1}^6 j^{1/\tau}} .
```

本文手算：若候选只有 1、2、4，温度 1 得抽到 4 的概率 4/7，均匀时 1/3。若某层有三个概率 0.5、0.3、0.2，预算 2 的混合权重为 0.625、0.375；两个标量专家输出分别为 2、0 时，层输出 1.25，预算 1 为 2。扩大激活预算改变的不只是新增项，保留项的归一化权重也会变化。

### 训练与推理怎么对齐

主实验在 20B 参数、56 层、GQA 和每 MoE 层 96 专家的架构上继续训练。作者报告 $`k=1`$ 时 0.5B 激活参数，$`k=6`$ 时 1.5B。第一阶段以固定 $`k=1`$ 读 1T 词元，所有候选共用这一基座。主比较各继续处理 80B 词元。数据含公开和私有来源，列出 Numotron-CC、去重 DCLM/FineWeb-Edu、代码及合成推理数据。抽样改变每层激活结构，训练仍由下一词元监督；附录报告辅助负载均衡损失，本文未核到足以复制的具体系数。未找到该论文专属训练代码或模型权重发布，正式版附录 C 的排名计算、MODS 和路由伪代码可作实现参照。Megatron-LM 是作者采用的通用系统。[Megatron-LM](https://github.com/NVIDIA/Megatron-LM)

```text
checkpoint = load_single_expert_base()
for batch in continued_pretraining:
    budgets = sample_one_budget_per_layer()
    logits = run_moe(checkpoint, batch, budgets, renormalize=True)
    optimize(next_token_loss(logits) + configured_balance_loss())
for budget_plan in deployment_profiles:
    decode_with_shared_weights(checkpoint, topk=budget_plan)
```

![正式论文表 1，固定与弹性预算比较](assets/mat-table1.png)

图 表 1，EMNLP 正式 PDF 物理第 6 页。从同一基础检查点继续 80B 词元，各行按训练方式和推理 k 列出 7 项任务的得分；带星号是固定模型的原生设置。固定训练 k=6 的 MMLU 由原生 54.32 降到推理 k=1 的 35.52；层级均匀抽样在相同两档为 53.56、51.69。7 项平均在 k=6 是固定模型 57.03、层级均匀 56.72，在 k=1 则应与原生 k=1 的平均 54.23 对比，层级均匀为 54.61。结果说明同一模型可覆盖多档，最宽档仍有可能输给专用基线。

![正式论文图 2，跨预算路由排序相关性](assets/mat-fig2.png)

图 2，EMNLP 正式 PDF 物理第 7 页。上方为固定训练 k=6，下方为逐层 M-MoE。横轴是层，纵轴为同一 token 用预算 1–5 与 6 对照，颜色亮表示在双方入选专家并集上计算的 Spearman 排名相关性高。该指标比较预算变化造成的排序变化，不能直接从颜色读准确率或某层必然更重要。表 2 将相同平均 2.5 的额外专家拨给前半层时，七任务均值比给后半层高 0.37 分，结果限此模型及任务。

**吞吐、成本和外推。** 作者给 A100 40G，基础 1T 词元用约 180,000 GPU-hours，80B 各变体和基线合计约 90,000 GPU-hours。上下文 4,096、全局批 16M、微批 1 个序列，AdamW 权重衰减 0.1，warmup 2,000 步后达到 2.6e-4。若无批次缩放，80B/16M 约 5,000 次更新，是根据预算折算。论文给流水、上下文、专家并行 2、2、8，张量并行 1；未核到每跑卡数、统一墙钟、峰值显存或费用。附录表 3 逐层随机训练 3,230.2 tokens/GPU/s、固定 4 专家 3,211.6；表 4 固定 4 和交替 3/5 为 6.72、6.66 tokens/s。其它批量和环境下的吞吐与延迟需单独测量。训练期浅层分派和继续训练路径可能影响专家排名，80B 从头训练时宽档的优势较弱，附录更长训练的结果与主表分开看。

## 基础材料

- 只想看一次“固定算力如何分语言模型和语料”时，可先读 Chinchilla 的实验设定和 DCLM 的数据构造。[Chinchilla](https://arxiv.org/abs/2203.15556) · [DCLM](https://arxiv.org/abs/2406.11794)
- 语言模型的概率、分词和训练流程见课程第一章，专家网络的出发点见早期稀疏门控模型。[Hugging Face LLM 课程](https://huggingface.co/learn/llm-course/chapter1/1) · [稀疏门控 MoE](https://arxiv.org/abs/1701.06538)
- 从 SonicMoE 的计算块入手，可对照矩阵乘法的算术强度、tile 尺寸和尾部波次。[NVIDIA 矩阵乘法性能指南](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)

本期证据包括逐篇录用与展示、首发与别名、OpenAlex 快照、裁图来源、代码阅读和全仓去重记录。[图源与证据](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-07/assets/SOURCES.md) · [制品检查](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-07/assets/QA.md)
