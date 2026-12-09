# CCF-A/B 论文日报 2026-12-09｜大模型记忆与训练溯源

## 快速导读

**1. 一段训练文本什么时候更容易被模型记住？** 从已发布模型倒推时，很难知道一句话到底看过几次。Hubble 先清理训练语料中的重合文本，再在对照组保留原样、实验组按指定次数和阶段加入同批文本，训练不同模型，比较规模、重复和出现时间的影响。[查看精读](#user-content-paper-hub)

**2. 只看模型回答，能看出两个模型可能有关系吗？** 不少模型缺少完整的训练记录，权重和分词方式也未必可比。作者给所有模型同一批问题，把回答变成含语义的数字向量，再用同一张随机投影表压缩，检查两个模型的指纹是否相近。[查看精读](#user-content-paper-dna)

**3. 模型是否还记得先学了谁、后学了谁？** 测试要排除真实姓名和问题模板给出的捷径。作者给人物换上随机别名，把材料分阶段训练，再用新问法收集模型内部表示，让简单分类器在留出人物上判断学习阶段，并看混合复习后信号还剩多少。[查看精读](#user-content-paper-fresh)

**4. 怎样区分背原文和学会事实？** 现实题的答案可能早就在训练资料中。作者先编出从未发生的事件，把同一组虚构事实写成新闻、博客等不同文体，再留出文章、文体或整个事件。只用文章训练，之后用新的问法和选项检查模型能否答对。[查看精读](#user-content-paper-fic)

**5. 不同模型是否用相似的内部过程复述原文？** 单看一个模型容易把家族特征误当普遍规律。作者在多个开放模型的训练语料里抽样，用同一规则衡量逐词复述，再扰动内部表示、逐层查看候选词、替换注意力头，比较哪些现象能跨模型复现。[查看精读](#user-content-paper-comp)

## 篇目与核验

本期 5 篇均为 2026 年正式主会论文，4 篇 CCF-A、1 篇 CCF-B，3 篇 Oral、2 篇 Poster。ICLR 的配套海报不重复计数。首发采用可核验的公开版本日期，Fresh in memory 记截至 2025-07-19 的早期研讨会版本；具体上线日未核实，arXiv v1 为 2025-09-17。引用为北京时间 2026-12-09 的 OpenAlex 快照；手算与流程示意为本文解释，未运行原论文实验。[CCF 第七版正式目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR 2026 Oral](https://iclr.cc/virtual/2026/events/oral) · [EMNLP 官方程序](https://2026.emnlp.org/program/)

| 论文 | CCF／展示 | 首次可核验公开 | 引用 |
| --- | --- | --- | ---: |
| [Hubble: a Model Suite to Advance the Study of LLM Memorization](#user-content-paper-hub) | A · Oral | 2025-10-22 | 19 |
| [LLM DNA: Tracing Model Evolution via Functional Representations](#user-content-paper-dna) | A · Oral | 2025-09-29 | 25 |
| [Fresh in memory: Training-order recency is linearly encoded in language model activations](#user-content-paper-fresh) | A · Poster | 2025-07-19 | 6 |
| [FictionalQA: A Dataset for Studying Memorization and Knowledge Acquisition](#user-content-paper-fic) | A · Poster | 2025-06-05 | 12 |
| [A Comparative Analysis of LLM Memorization at Statistical and Internal Levels: Cross-Model Commonalities and Model-Specific Signatures](#user-content-paper-comp) | B · Oral | 2026-03-23 | 3 |

<a name="paper-hub"></a>
<a name="user-content-paper-hub"></a>

## 1. Hubble: a Model Suite to Advance the Study of LLM Memorization

ICLR 2026 主会 Oral，CCF-A，arXiv:2510.19811。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ca22641c182b3b9608634edb4d09bc33-Abstract-Conference.html) · [官方 Oral](https://iclr.cc/virtual/2026/oral/10008789) · [作者项目、模型与数据](https://allegro-lab.github.io/hubble/) · [代码](https://github.com/allegro-lab/hubble)

### 为什么要从头做成对训练

如果一句话在语料里出现了几次都不知道，复述成功就无法和训练暴露直接对应。作者从经过过滤和 Bloom 去重的 DCLM Baseline 取基础语料，移除与目标扰动样本匹配的 7,540 份文档，太短且容易误匹配的扰动样本不保留。用 OLMo 分词器重新编码。100B 口径使用固定洗牌顺序下 500B 流的头部 100B；标准流和扰动流其余配方对齐。核心因子设计是 1B/8B 参数 × 100B/500B 词元 × 标准/扰动八个模型。放入书籍片段、传记与评测题等已知材料，用不同频率和插入时段做对照。

![Hubble 原文图 1](assets/hub-fig1.png)

图 1，ICLR 正式 PDF 物理第 5 页。上面是标准训练序列，下面是在同一文档边界加入扰动的对应序列。EOS 划开文档，调整尾部保持 2,048 长度，保护插入文本不被裁断，每条序列最多插一项。读红色边界、紫色扰动和末尾被替换范围，可看到训练长度控制。

### 绝对重复数、相对频次与训练损失

设 $`D`$ 是整个训练流的词元数，$`k`$ 为一个样本的注入次数，样本长度 $`m`$。其词元流占比为 $`km/D`$，在均匀放置且忽略边界时平均间隔约 $`D/k`$ 个词元。本文手算：一段 50 词元文本放 16 次贡献 800 词元。在 100B 与 500B 总流里占比分别为 8e-9 与 1.6e-9；间隔变长 5 倍。这只是解释实验控制的算术，结果还可能受总训练步数、学习率日程和可见语料不同影响。主图只支持被研究配方下的复述差异。

训练是下一词元交叉熵。$`x_t`$ 为第 $`t`$ 个词元，$`x_{\lt t}`$ 是前缀，$`p_\theta`$ 是参数 $`\theta`$ 的条件概率，$`m`$ 为计分长度。训练时最小化整个 batch 的平均负对数；测量时可在同一短材料上读长度归一的对数概率 $`-\ell`$、看多选最高分，或核对续写是否与已知续文一致。长度归一相当于逐词元平均，不跨评测混读。例如已知续文两个词的概率为 0.5 与 0.25，整段概率 0.125，平均负对数约 1.040 nats。

```math
\ell(x;\theta)=-\frac{1}{m}\sum_{t=1}^{m}
\log p_\theta(x_t\mid x_{\lt t}).
```

```text
base = fixed_order(tokenize(clean_dclm_known_overlap()))
for token_budget, size in core_scales:
    standard = prefix(base, token_budget)
    modified = controlled_replace(standard, annotated_examples)
    for corpus in [standard, modified]:
        train_next_token_lm(corpus, size, same_recipe_for_this_scale)
        score_known_public_or_synthetic_examples()
compare_count_phase_and_domain_under_matched_settings()
```

### 扩大语料和提前暴露后的变化

通常注入 0、1、4、16、64、256 次，尾部高频样本更少。重复后扰动合计约 79.9M 词元，约占 100B 流的 0.08%。另用 1B/100B 的六个训练模型对比半程和四分之一窗口、单领域扰动检查不同干预互相污染、以及大致等参数的 8/16/32 层深度对照。作者也报告一般能力任务，标准和扰动的结果接近，跨其他模型要核对语料与计算。附录 E 说明 MRPC 和 Wikipedia 的部分评测在看到目标材料时升高，随后下降。

![Hubble 原文图 2](assets/hub-fig2.png)

图 2，ICLR 正式 PDF 物理第 7 页。每小图是不同材料与指标，横轴是注入的重复级数，颜色区分 8B 的 100B 和 500B 训练流，线型区分标准与扰动。对照相同重复级数与同一指标，500B 往往变化更慢。各小图纵轴意义和尺度不同，不能拼成一个总体效应量。

![Hubble 原文图 13](assets/hub-fig13.png)

图 13，ICLR 正式 PDF 物理第 48 页。横轴为训练更新步，左图为 Wikipedia 归一对数似然，右图为 MRPC paraphrase 准确率；目标样本插入 256 次。对照四种插入窗口、标准流与全期扰动，找各条曲线上升和回落的位置。回落是特定评测下的遗忘证据，仍缺乏消除所有风险的保证。

**资源和复现边界。** 作者报告整项约 200,000 A100 GPU-hours，最终集群 64 张 A100 80GB。100B 单次 1B 约 1.13k GPU-hours（32 卡约 35.5 小时），8B 约 7.62k（64 卡约 119 小时）。训练约 48,000/238,500 步，1024×2048 全局 batch，Adam 初始 4e-4、最低 4e-5、权重衰减 0.1，余弦与预热按语料档设置。卡容量与实测显存峰值是不同量，峰值、账单和所有分任务墙钟未核实。静态检查了两档 GPT-NeoX 架构与训练配置和恢复文档。用已知样本、匹配前缀和多种指标才能比较复述变化，不能把低探测分当作删除或隐私证明。

<a name="paper-dna"></a>
<a name="user-content-paper-dna"></a>

## 2. LLM DNA: Tracing Model Evolution via Functional Representations

ICLR 2026 主会 Oral，CCF-A，arXiv:2509.24496。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0c606cbd7225856faadf74e106cbbec6-Abstract-Conference.html) · [官方 Oral](https://iclr.cc/virtual/2026/oral/10009244) · [作者代码](https://github.com/Xtra-Computing/LLM-DNA) · [作者项目](https://dna.xtra.science/)

### 给异构模型同一套行为测量

检查两个模型的参数相似度需要相同或可对齐的结构。RepTrace 采用行为比较：同一组固定顺序的提示交给每个模型，把生成文本写成同空间的句向量，串起来后压缩到低维。相似问答行为是线索；同一数据、共同指令调优或类似解码设置都可以造成相似，不能凭此确认谁是父模型。术语 DNA 指模型行为向量。

![LLM DNA 原文图 1](assets/dna-fig1.png)

图 1，ICLR 正式 PDF 物理第 4 页。先读同一提示分发到模型的左半，再跟随生成答案、编码、串联到共享随机投影。模型数量变动时保留同一顺序、编码器和投影，才有可比的共享坐标。原图画的是提取阶段，下游关系分类器另训。

### 串联距离为何能近似功能距离

$`x_j`$ 为第 $`j`$ 个探针，$`f,g`$ 为两个模型，$`\phi`$ 为回答编码器。设 $`t`$ 个探针、每个向量 $`p`$ 维，$`E_f`$ 为按固定顺序串出的 $`pt`$ 维向量，$`A`$ 为共同的 $`L\times pt`$ 投影，指纹为 $`\tau_f=AE_f`$。分段 Euclidean 距离平方可直接相加，因为不同问题占有互不重叠的坐标块。把总和除以样本数，是平均平方差的经验量。随机投影的 Johnson–Lindenstrauss 性质针对有限点集合并允许小失真；若点数为 $`K`$、可容忍误差 $`\epsilon`$，数量级为 $`L=O(\epsilon^{-2}\log K)`$。在独立抽样和平方距离有界时，平均距离随探针数增加而集中。理论中的完整功能、有限样本上的语义距离和现实训练血缘属于三种不同对象。

```math
\begin{aligned}
E_f&=[\phi(f(x_1)),\ldots,\phi(f(x_t))],\qquad \tau_f=AE_f,\\
\frac{1}{t}\|E_f-E_g\|_2^2
 &=\frac1t\sum_{j=1}^t\|\phi(f(x_j))-\phi(g(x_j))\|_2^2.
\end{aligned}
```

本文手算：若两道题的回答编码各一维，两模型分别为 (1,3) 与 (2,1)，平均平方差是 (1+4)/2=2.5。用一维投影行 (1,1) 时两个指纹是 4 与 3，距离从根号 5 变成 1；行 (2,1) 甚至把二者压到同一点。这说明需要足够投影维数以及匹配的探针，单条投影并不保证距离保持。

```text
probes = ordered_sample_from_six_datasets()
projector = one_shared_random_matrix(seed)
for model in models:
    answers = generate_for_all_probes(model, probes)
    encoded = encode_in_fixed_order(answers)
    dna[model] = apply(projector, concatenate(encoded))
fit_rbf_svm_if_labelled_pair_prediction_is_needed(dna)
compare_distances_and_documented_model_history(dna)
```

### 分类与溯源证据能到哪一步

SQuAD、CommonsenseQA、HellaSwag、WinoGrande、ARC-Challenge、MMLU 各随机 100 条，共 600 探针。研究收集 Hugging Face 上 153 个机构的 305 个模型，规模 100M 到 70B。默认用 Qwen3-Embedding-8B，另测 BGE 和 MPNet。作者代码检查了 TextDNAExtractor 的 64 维单回答截取、顺序拼接、共同投影与空回答保位，当前代码按列归一 Gaussian 矩阵的实现，记录版本与种子后再生成跨模型比较。提取本身无训练损失或奖励；下游关系分类用 RBF SVM，路由部分使用 EmbedLLM 框架与冻结指纹。标准版论文的 DNA 默认 128 维。

![LLM DNA 原文表 1](assets/dna-table1.png)

图 表 1，ICLR 正式 PDF 物理第 7 页。正类为模型卡谱系 83 对，另随机取 83 对作为负类，八二划分，结果按五种子均值和标准差报告。BGE-DNA 的 AUC 0.992、F1 0.940；PhyloLM+SVM 分别 0.788、0.766；默认 Qwen3 编码器 AUC 0.979。随机负类可能有关联，模型节点也未必跨集合全隔离，谨慎理解对未知家族的迁移。

![LLM DNA 原文图 6](assets/dna-fig6.png)

图 6，ICLR 正式 PDF 物理第 10 页。使用行为指纹欧式距离构造邻接树。读同家族枝组和枝长，枝长来自所选问题和输出距离；树的顺序不是经过核实的发布时间，也没有监督训练谱系的因果方向。附录还给出不同探针子集、投影维数与编码器的稳健性检查。

**推理与资源。** 单模型用一张卡生成，30B 及以下 A100/H100 80GB，30B 至 70B 使用 H200 140GB。按论文附录，大模型使用 8-bit，生成上限 1,024，适用时 temperature 0.7、top-p 0.9；加载模型约占 20 TB 存储。没有重新预训练参评模型，提取和分类所需墙钟、GPU-hours、实际费用及实测峰值未统一报告。复核时保存每个模型版本、采样种子、模板和缺失槽位，尤其要用不同抽题与模板检查距离是否稳定。


<a name="paper-fresh"></a>
<a name="user-content-paper-fresh"></a>

## 3. Fresh in memory: Training-order recency is linearly encoded in language model activations

ICLR 2026 主会 Poster，CCF-A，arXiv:2509.14223。2025 年 7 月的早期工作与本篇属同一研究线。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/657a088c0d3a985a2ef017240c2ad40d-Abstract-Conference.html) · [官方 Poster](https://iclr.cc/virtual/2026/poster/10009284) · [作者项目](https://krasheninnikov.github.io/training-order/) · [代码](https://github.com/krasheninnikov/internalization)

### 让训练阶段成为可控变量

问一个模型「你什么时候学的」很难验证。这里改用有标准答案的实验：取 16,000 个公开人物，为每人分配随机别名，每人从六个属性中选四个问答，共约 64,000 条。把人物随机分到互不重叠的阶段，同一个人所有问答都在同一阶段。简短随机别名和五词元自然别名分别实验，单次探测固定模板、对齐词元位置，测试输入没有答案。探测器训练和测试所用人物不重叠，但两组人物都参与过语言模型微调。回答问题和判断「什么时候学的」是不同任务。

默认用 Llama-3.2-1B，典型设置为两阶段或六阶段，每阶段重复 5 个 epoch。语言模型原有因果交叉熵覆盖提示和回答。另训的逻辑回归只预测阶段。附录设置为 Adafactor、批量 128、学习率 $`5\times10^{-5}`$、无权重衰减或调度，阶段切换时重置优化器。LoRA 用秩 128、缩放参数 128、dropout 0.1、全线性层、学习率 $`2\times10^{-4}`$，跨阶段复用同一适配器。附录检查 Qwen2.5 小模型和 8B、32B LoRA 等配置。未找到整套实验的硬件、实测步数汇总、训练墙钟、显存峰值、GPU-hours 或费用。

### 用一条直线读出顺序

记 $`h_{ji}^{(\ell,t)}`$ 为阶段 $`j`$ 的第 $`i`$ 个别名在层 $`\ell`$、位置 $`t`$ 的激活向量，$`n_j`$ 是阶段内用于平均的例数。固定层位后先取质心，再用早晚两组的平均差定义方向，归一化为 $`u`$。图中横轴记录投影 $`s_j`$，纵轴是在剔除该方向后，对剩余变化做主成分分析所得的第一坐标。论文用两个训练运行各四种测试提示，共八个差向量定轴；另两次运行用于检查轴的泛化。以下以 $`R`$ 组运行和提示的差向量写出相应计算。

```math
\begin{aligned}
c_j &= \frac{1}{n_j}\sum_{i=1}^{n_j} h_{ji}, &
d &= \frac{1}{R}\sum_{r=1}^{R}(c_1^{(r)}-c_6^{(r)}),\\
u &= \frac{d}{\lVert d\rVert_2}, &
s_j &= u^\top c_j.
\end{aligned}
```

最后一式来自欧氏内积。比较两个质心的投影，只须看 $`u^\top(c_a-c_b)`$ 的正负。论文也按层位用 scikit-learn 拟合二分类探测器，参数 $`C=0.1`$。若 $`w`$ 为探测权重，$`b`$ 为截距、$`y\in\{0,1\}`$ 为阶段标签，则 $`p=\sigma(w^\top h+b)`$ 是对指定阶段的预测概率。最大化正确标签的伯努利似然 $`p^y(1-p)^{1-y}`$，取负对数得到下式，再加 L2 权重惩罚。质心轴和逻辑回归权重分别估计，可以指向不同方向。

```math
\mathcal L_{\mathrm{probe}}=-\sum_i\big[y_i\log p_i+(1-y_i)\log(1-p_i)\big]+\lambda\lVert w\rVert_2^2 .
```

**本文手算。** 若三个阶段质心是 $`(3,0),(2,0),(1,0)`$，取第一阶段减最后阶段得到 $`d=(2,0)`$，单位方向为 $`(1,0)`$。三次投影依次为 3、2、1。在这个人为例子中，用阈值 2.5 可分第一和第三阶段，坐标正负可随约定翻转。由此看不到真实日期，也不保证区分相邻阶段。

```text
group := shuffle_entities_into_disjoint_stages()
for stage in group:
    reset_optimizer()
    train_next_token_on_four_QAs_per_entity(stage)
for seen_alias in all_groups:
    capture_layer_token_states(fixed_new_question(seen_alias))
fit_logistic_probe(probe_train_entities)
evaluate(probe_test_entities)
repeat_measurement_after_reexposure_or_mixed_training()
```

### 哪些对照能排除简单解释

![Fresh in memory 原文图 1](assets/fresh-fig1.png)

图 1，ICLR 正式 PDF 物理第 1 页。颜色按六段顺序编码，点形对应随机或自然别名与不同问法，横向排列显示质心的训练顺序信号。纵轴只展示投影之外最强的一维变动，图上分离并不代表完整高维空间的所有人物都可分。这里是四次独立六阶段训练所展示的质心图。

![Fresh in memory 原文图 2](assets/fresh-fig2.png)

图 2，ICLR 正式 PDF 物理第 4 页。左图看阶段配对的五折交叉验证准确率，第一对第六阶段约 0.95，部分早期相邻阶段约 0.53。右图把第一与第六阶段的区分按层和词元位置展开，层 13/16 的最后位置较强。两类机会基准约 0.50，单个高分不能概括所有阶段。

![Fresh in memory 原文图 4](assets/fresh-fig4.png)

图 4，ICLR 正式 PDF 物理第 5 页。左图把早期组再作为最后一阶段训练，受影响组沿横轴移向较晚方向，其它组也会变动。右图把某一中段从 5 个 epoch 加到 15 个，阶段间隔随之改变。对照均与普通 5 个 epoch 的原六段设置比较，所以这条轴还受最近暴露强度影响。

![Fresh in memory 原文图 5](assets/fresh-fig5.png)

图 5，ICLR 正式 PDF 物理第 6 页。完成六阶段后，用六组混合数据再训 30 个 epoch，右侧是在各个检查点重训探测器的首尾分组精度。随机别名由超过 90% 降至约 63%，自然别名由约 80% 降至约 60%，仍高于 50% 机会基准。左侧只展示随机数据的质心轨迹，不宜从这张图估计真实训练样本的发现率。

附录对照显示，无动量 SGD 在这里基本读不出阶段，Lion、Adafactor 以及训练更久的 AdamW/RMSprop 能重现信号；增大一次性数据后也能见到趋势。激活范数和预测置信度可解释部分而非全部区分。作者也检查训练模型自行报告阶段的能力。方向有赖于合成别名、基础模型、学习率、优化器及提示；对自然领域、真实预训练顺序和未知来源上的准确度均无直接结论。作者代码仓库从较早的 internalization 工作延续，静态核对了样本与训练工具，公开入口对本篇每一轮实验的配置覆盖未证实。

<a name="paper-fic"></a>
<a name="user-content-paper-fic"></a>

## 4. FictionalQA: A Dataset for Studying Memorization and Knowledge Acquisition

ICLR 2026 主会 Poster，CCF-A，arXiv:2506.05639。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/1ff7b40c3ddf6bbcf6a785707124ed11-Abstract-Conference.html) · [官方 Poster](https://iclr.cc/virtual/2026/poster/10009404) · [生成代码](https://github.com/jwkirchenbauer/fictionalqa) · [训练代码入口](https://github.com/jwkirchenbauer/lit-gpt-dev-fiction) · [数据](https://huggingface.co/datasets/jwkirchenbauer/fictionalqa)

### 构造可留出的事实、文章和问题

如果我们不知道基础模型原先读到了什么，就无法解释一次答对是新增知识还是已有知识。作者用 GPT-4o-2024-08-06 生成 100 个虚构事件种子，再扩写成人物、地点等字段的事实表，根据同一事实表合成五类文体的文章，包括新闻和博客。从文章另外生成问答与陈述式事实。数据筛选让同一个生成器分别盲答和看文章后答，再判分，保留模型盲答不可行且问题文本无精确重复的项目。原始 7,500 个问答最后筛得 3,036 个问题，选择题另从全体正确答案池挑干扰项，用 Llama-3.2-Instruct-3B 按备选答案与正确答案的语法形式匹配程度排序，最后插回正确答案。主文实验使用这个版本。精确去重不会消掉不同措辞的同义题，也难排除四选项自身的提示。

![FictionalQA 原文图 1](assets/fic-fig1.png)

图 1，ICLR 正式 PDF 物理第 2 页。由上到下是事件种子、结构化事实表、同一事实表派生的多篇文章和对应问答。颜色按文体而不是实验分组阅读，档案中的保留文体与保留事件测试应分开解读。

| 划分 | 训练看过什么 | 主要验证 |
| --- | --- | --- |
| Event | 约三分之二事件的资料 | 留出的事件，衡量跨事件迁移与重合 |
| Document | 同一个事件每类文体的其他文章 | 留出的文章，看能否跨写法使用事实 |
| Style | 每个事件的四类文体 | 留出的新闻或博客等整种文体 |
| Fictsheets | 用事实表替代文档，按事件分割 | 更紧凑的训练材料，同时改变重复频率 |

### 训练预测词元，评测只在候选答案上计分

继续预训练以标准自回归交叉熵学习每个词元，混入期每个 batch 按样本期望为 95% Dolma v1.6 通用网页文本与 5% 虚构数据，前 50 步不混入虚构材料。正式实验覆盖 Llama-3.2-1B/3B、Llama-3.1-8B、Gemma-2B、Gemma-2-2B 基座。批量为每步 128 条，长度最多 2,048，微批 4，以激活检查点减显存。AdamW 学习率余弦从 $`5\times10^{-5}`$ 降至 $`5\times10^{-6}`$。核心图覆盖至约 500 步，附录有更长曲线。硬件型号、墙钟时间、显存峰值、汇总 GPU-hours 和费用未披露。

给定问题提示 $`x`$ 及某个候选 $`y=(y_1,\dots,y_m)`$，$`m`$ 是答案词元数，$`y_{\lt j}`$ 是此候选在第 $`j`$ 步以前的词元。链式法则把答案序列概率拆成条件概率的乘积，取负对数则是沿候选的加和。选择题测试只在候选答案词元上评分。下面给出序列 NLL 的链式展开，手算示例用等长度候选；跨长度的比较需要核对评测器采用的归约方式。

```math
p_\theta(y\mid x)=\prod_{j=1}^{m}p_\theta(y_j\mid x,y_{\lt j}),\qquad
\mathrm{NLL}_\theta(y\mid x)=-\sum_{j=1}^{m}\log p_\theta(y_j\mid x,y_{\lt j}).
```

**本文手算。** 设虚构赛事奖杯叫「琥珀杯」。如果正确候选的两个词元概率为 0.8、0.5，错误候选的两个词元是 0.6、0.5，序列概率分别为 0.40、0.30，NLL 分别约 0.916、1.204，先选正确项。四选项均匀随机基准是 25%。这个例子刻意让词元长度相同。

```text
event -> structured_facts -> article_versions -> question_answer_pairs
grade(blind_answers, informed_answers)
keep_exactly_unique_and_blind_infeasible_questions()
split_materials_by_event_document_or_style()
continue_pretraining(public_base_model, webtext_and_fiction)
evaluate_document_loss_and_candidate_answer_likelihoods()
```

### 从文章训练迁移到选择题

![FictionalQA 原文图 4](assets/fic-fig4.png)

图 4，ICLR 正式 PDF 物理第 8 页。左右分别为文档与事件切分，实线为训练、虚线为验证。对照只看通用网页的基座情形和不同模型规模。训练 loss 明显下降，留出文档的验证曲线比跨事件更接近训练趋势，支持「事件内共享线索」的解释；文章验证 loss 和学会某条事实仍是不同指标。

![FictionalQA 原文图 7](assets/fic-fig7.png)

图 7，ICLR 正式 PDF 物理第 9 页。左图固定文档切分比较模型大小，右图固定 Llama-3.1-8B 比较文档、事件、文体等切分。灰线为通用网页基线，纵轴是四选一正确率。多数偏好的设置随训练超过基线，最好曲线约接近一半正确，仍留有大量无法回答的题；读图值为近似数。

Fictsheets 的样本集合较小，在同样每步混入比例下翻完一轮更快，不能把效果全归给文本结构。论文也评估通用网页、TriviaQA 以及答案 loss 等对照。作者生成、盲答与阅卷都用同一模型，评价独立性有限；共享事实表的文章也会造成语义层面的重合。已静态查阅公开生成脚本、提示和问答后处理。训练仓库的固定版本还给出启动脚本及 5% 文档切分配置，配置明确在第 50 步从零开始混入，数据路径需要按本地下载位置调整。重造语料若调用闭源生成器，生成版本、采样与调用费用会影响重现；未运行接口或训练。

<a name="paper-comp"></a>
<a name="user-content-paper-comp"></a>

## 5. A Comparative Analysis of LLM Memorization at Statistical and Internal Levels: Cross-Model Commonalities and Model-Specific Signatures

EMNLP 2026 主会 Oral，CCF-B。arXiv:2603.21658，DOI 10.18653/2026.emnlp-main.1863。[ACL 正式论文集](https://aclanthology.org/2026.emnlp-main.1863/) · [官方 Oral 程序](https://2026.emnlp.org/program/)（Session 10，Interpretability and Analysis of Models for NLP 5，F8，5760-MAIN） · [arXiv](https://arxiv.org/abs/2603.21658)

### 在相同指标下比较不同家族

作者取开放模型和相应训练语料，如 Pythia 与 The Pile、OLMo 系列与其公开混合数据、OpenLLaMA 与 RedPajama、StarCoder 与 The Stack。在 160M–32B 多模型范围内，按 §3 描述每个模型、每个领域抽样 300,000 条。研究使用已有检查点，不再拟合语言模型。最简单的比较是用 32 词元前缀贪心续写 32 词元，将每个位置与真实后缀对齐。记 $`y_{ik}`$ 为样本 $`i`$ 第 $`k`$ 个目标词元，$`\hat y_{ik}`$ 为自由续写词元，$`n=32`$ 为比较长度，$`\mathbf 1`$ 在两者相同时取 1，其余取 0。

```math
M_i=\frac{1}{n}\sum_{k=1}^{n}\mathbf 1\{\hat y_{ik}=y_{ik}\},\qquad
\mathrm{MemRate}=\frac{1}{N}\sum_{i=1}^{N}\mathbf 1\{M_i=1\}.
```

第一式把每位置的匹配计数除以目标后缀长度，第二式把整段都对的样本数除以样本总数 $`N`$。作者也利用完全正确与完全不匹配的样本组做内部实验，介于 0 与 1 的样本不能算进这两个极端组。压缩实验报告保留完整复述所需最短上下文占原长的比例。

**本文手算。** 四词元后缀中命中三处，$`M_i=3/4`$，整段复述的指示值为 0。若全对且改用 16 个前缀词元仍能完整复述、所有更短前缀均不行，则压缩比为 $`16/32=0.5`$。这些量都依赖解码规则、上下文和分词边界。

![跨模型记忆分析原文图 1](assets/comp-fig1.png)

图 1，ACL 正式 PDF 物理第 5 页。上方是各家族按模型大小、预训练词元标注的逐字复述率。下左为上下文压缩比，下右为样本匹配分数分布。沿同家族看规模趋势，用同色及对应语料条件比较。跨家族语料、规模和总训练词元同时不同，图形是观察比较，无法只归因于参数规模。

### 干预残差、逐层读出与替换注意力头

记模型首层输入残差矩阵为 $`H`$，$`\mathrm{RMS}(H)`$ 是这些激活平方均值的平方根，$`\alpha`$ 为无量纲相对噪声强度，$`I`$ 为单位矩阵。把零均值独立高斯噪声加进去后重算得分分布；比较噪声前后的 Wasserstein-1 距离，关注整个分布移动。若两分布的累积分布函数为 $`F,G`$，一维 $`W_1`$ 可写为二者曲线间面积。这说明距离看完整分布，并非简单比较两次平均分。

```math
\begin{aligned}
H' &= H+\epsilon,\qquad
\epsilon\sim\mathcal N\big(0,\alpha^2\mathrm{RMS}(H)^2I\big),\\
W_1(F,G) &= \int_{\mathbb R}|F(t)-G(t)|\,dt.
\end{aligned}
```

逐层解码用模型的输出投影 $`W_U`$ 和最后归一化 $`\gamma`$ 读取中间状态 $`h_\ell`$，目标词元的概率在 $`p_\ell=\mathrm{softmax}(W_U\gamma(h_\ell))`$ 中取对应分量。原理是把原本只在最后层做的词表映射提前，得到一条随深度变化的读出曲线。它没有单独校准，也不表示每一层已实际执行解码。

头重要度用替换估算。若一层有 $`J`$ 个头，令 $`a_j`$ 是第 $`j`$ 个头输出，替换值为同层其他头平均 $`\bar a_{-j}=(J-1)^{-1}\sum_{k\ne j}a_k`$。保持其他条件再次生成，按相对原正确后缀发生变化的词元比例给头打分。此干预度量依赖替换基线与头的交互。论文再对同域与跨域前 20% 的头做重合比较，同时用随机选头作参照。

```text
for model, domain in comparable_open_training_sources:
    score_greedy_continuations(prefix=32, suffix=32)
    for strength in paper_noise_grid:
        compare_score_distributions(clean, first_residual_noised)
    read_target_probabilities_at_all_layers()
    for head in each_layer:
        replace_with_mean_other_heads_and_regenerate()
    compare_top_head_sets_within_and_across_domains()
```

![跨模型记忆分析原文图 3](assets/comp-fig3.png)

图 3，ACL 正式 PDF 物理第 6 页。左图横轴相对噪声强度，纵轴是干净和扰动记忆得分的 W1 距离，使用对数刻度。右图按层显示扰动前后注意力的相似度。各系列与自身无噪声状态相比，曲线分离显示有不同反应；只观察两条曲线同时变化不能断定注意力变化独立导致复述下降。

![跨模型记忆分析原文图 4](assets/comp-fig4.png)

图 4，ACL 正式 PDF 物理第 8 页。横轴为层索引，纵轴为真实目标的平均投影概率，比较各模型的层深变化。多数曲线在后部陡升。绝对层号不等于相同相对深度，且中间层概率的可校准性有限。

![跨模型记忆分析原文图 6](assets/comp-fig6.png)

图 6，ACL 正式 PDF 物理第 9 页。热图每格比较两个模型的平均头重要度在层间分布的相似程度，色标大值代表更相似。重点看家族内部的小方块，再拿家族间块比较。它不是对跨模型某两个单头的匹配。表 3 给出的另一类对照显示同域重要头重合较强，跨域重合较低，OLMo3-32B 各域共同头的比例约 1.4%。

### 复现条件和限制

附录 A.1 披露相关分析使用 H100/H200/A100/A6000。作者报告六档噪声实验约两个月、使用八台 A100 服务器；单机卡数未披露。压缩约两周、使用三块 A6000；逐层解码约两周、使用八块 A100；头干预约一月、使用 H100。各批运行的利用率、显存峰值、统一 GPU-hours 和成本没有可核验汇总，不能用墙钟直接替代。头干预按领域对 1B–7B 模型抽取 10,000 条已记忆样本，对更大模型抽取 2,500 条。作者没有为这项工作训练模型。复现需要锁定模型与数据修订、抽样口径、分词和贪心规则以及噪声种子。论文、附录、ACL/arXiv 和作者公开入口未找到这篇的专属代码。相关早期论文代码对本篇各实验的覆盖未证实。

## 基础材料与检查记录

- 想补齐可追踪训练语料与分阶段检查点，可先读 DCLM 和 Pythia 的公开论文及其复现实验材料。[DataComp-LM](https://proceedings.neurips.cc/paper_files/paper/2024/hash/19e4ea30dded58259665db375885e412-Abstract-Datasets_and_Benchmarks_Track.html) · [Pythia](https://proceedings.mlr.press/v202/biderman23a.html)
- 想自己练习低维指纹和词元交叉熵，可从高斯随机投影说明和课程的语言模型章节入手。它们属于辅助材料，导读和篇目表仅列正式收录论文。[scikit-learn 随机投影](https://scikit-learn.org/stable/modules/random_projection.html) · [Hugging Face 因果语言模型教程](https://huggingface.co/docs/transformers/tasks/language_modeling)
- 原图裁切保留论文像素内容。每幅图的 PDF、版本、物理页和文件哈希，以及公式、全文覆盖和 PDF 跳转核对结果均有档案。[原图来源](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-09/assets/SOURCES.md) · [PDF 核验](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-09/assets/QA.md)
