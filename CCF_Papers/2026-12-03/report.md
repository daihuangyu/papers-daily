# CCF 论文图文精读 · 2026-12-03

## 快速导读

**1. 小样本评测。** 一份只含几十道题的测验能省很多时间，但两款水平接近的模型容易排反。作者先把完整评测的模型排序作为参照，再在小测验上比较每对模型。按原本的成绩差距把结果分组，就能看出小测验至少能稳定分辨多大的差距。接着在不同题量下对比随机抽题与专门的选题算法。[查看精读](#paper-micro)

**2. 词元关联从哪里来。** 模型很早就会建立词和词的联系，直接追踪全部参数更新很难解释原因。作者先统计哪些词经常相邻、哪些词常出现在相似的位置、哪些词共享前面的语境，再推导训练早期各个矩阵如何组合这三种统计量。最后用小型模型和 Pythia 检查推导吻合在哪些阶段、哪些层和注意力头。[查看精读](#paper-tokens)

**3. 时序稀疏自编码器。** 普通稀疏自编码器常找到一闪而过的词形特征，连续几句话里反复出现的主题则较难辨认。作者把一组特征留给这种较慢变化的信息，通过邻近词与其他样本的对比，鼓励它们沿同一段文本保持一致。其余特征仍可描述局部细节，再用重建误差和语义指标检查这种分工是否有效。[查看精读](#paper-temporal)

**4. 随机种子会改变你看到的特征。** 即使底座、文本、训练流程都一样，两次训练的稀疏自编码器也可能给出不同的特征表。作者只改变初始化，然后把两份特征按读入和写回的方向分别配对，统计两种配对都一致的比例。再改模型大小、字典大小和稀疏方式，看哪些发现能跨种子重现。[查看精读](#paper-seeds)

**5. KronSAE。** 如果每种复合概念都在编码器里有一条独立通路，字典扩大就会很贵。作者先得到两小组候选特征，再在同组内两两组合，只让双方都活跃的组合明显响应。随后挑出少量活跃组合重建原信号，并在同等训练数据量下对照重建、解释质量和计算成本。[查看精读](#paper-kron)

## 篇目与核验

| 论文 | 2026 主会 | CCF | 展示 | 首次公开 | OpenAlex 引用 |
| --- | --- | --- | --- | --- | ---: |
| [小样本评测](#paper-micro) | ICLR | A | Oral | 2025-10-09 | 13 |
| [词元关联](#paper-tokens) | ICLR | A | Oral | 2026-01-27 | 9 |
| [T-SAE](#paper-temporal) | ICLR | A | Oral | 2025-10-30 | 33 |
| [SAE 种子稳定性](#paper-seeds) | ICLR | A | Poster | 2025-01-28 | 137 |
| [KronSAE](#paper-kron) | EMNLP | B | Poster | 2025-05-28 | 1 |

本期收录 5 篇，等级与展示配比均达到目标。首发按 arXiv v1 UTC 日期。引用于北京时间 2026-12-03 查询，KronSAE 的 arXiv 和会议 DOI 对应同一条 OpenAlex 记录。本文手算及伪代码为说明，实验数字来自正式版，代码阅读为静态核对。[CCF 正式目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR Oral](https://iclr.cc/virtual/2026/events/oral) · [ICLR Poster](https://iclr.cc/virtual/2026/events/poster) · [EMNLP 正式日程](https://2026.emnlp.org/program/)

<a name="paper-micro"></a>
## 1. How Reliable is Language Model Micro-Benchmarking?

**问题与直觉。** 两个模型分别答对 74% 和 72%，从完整题库缩到 25 道题，一道题就占 4 个百分点，样本运气足以翻转排名。只看总体排序相关会被许多明显的强弱对比掩盖。作者用最小可检测准确率差 MDAD，询问小评测在同一个具体分差附近有多可靠。

```math
\begin{aligned}
\Delta_D(A,B)&=\mathrm{acc}_D(A)-\mathrm{acc}_D(B),\\
g(I)&=\Pr\{\Delta_{D_m}(A,B)\gt 0\mid \Delta_{D_f}(A,B)\in I\},\\
\mathrm{MDAD}&=\min\{\mathrm{center}(I):g(I)\ge 0.8\}.
\end{aligned}
```

$`A,B`$ 分别是在完整数据 $`D_f`$ 上较强与较弱的目标模型，$`D_m`$ 是选出的题集，$`\Delta_D`$ 用百分点记差值，$`I`$ 是完整分差的分桶，$`g`$ 是桶内排序保留率，$`\mathrm{center}`$ 是桶中心。若小集平局，严格大于的判断不计作保留。将一个桶内每对模型的同向指示值求平均，得到条件概率的经验估计。论文大多用 0.5 个百分点的桶宽，以首个达到 80% 的桶汇报 MDAD。若经验曲线起伏，首个过线不是更大分差必达 80% 的数学保证。

**手算。** 完整差约 2、5、8 点的三个桶各有 10 对。若小评测分别保留 5、8、9 对，三档保留率为 50%、80%、90%，MDAD 是 5 点。另一个小评测若为 7、7、8 对，综合保留率仍约 73%，MDAD 已升至 8 点。它们的总体排序可靠度相近，但分辨相近模型的能力不同。

```text
for trial in repeated_partitions:
    partition_examples_into_selection_and_heldout()
    split_models_into_disjoint_source_and_target_groups()
    chosen = select_items(source_item_predictions, method, n_items)
    for stronger, weaker in ordered_target_pairs:
        gap = full_gap(stronger, weaker)
        bucket = bucket_for(gap)
        record(bucket, micro_gap(stronger, weaker, chosen) > 0)
summarize_agreement_across_trials_and_find_first_bucket()
```

![从模型分差读出 MDAD](assets/micro-fig2.png)

图 原文 Fig. 2，ICLR 正式 PDF 物理第 4 页。MMLU-Pro 用 300 个选题模型，对比均匀随机和 Anchor Points。前三栏横轴为完整分差，曲线首次跨 0.8 线的分差转到右栏。误差棒为 50 次试验的 95% bootstrap 区间。

![不同微评测的题量和可靠度](assets/micro-fig3.png)

图 原文 Fig. 3，ICLR 正式 PDF 物理第 6 页。上排 MMLU-Pro、下排 BBH。每列题量相同，比较六种选题方法，最右栏用 MDAD 汇总，数值越低越好。

**数据、实现与成本。** 用 Open LLM Leaderboard 两代的逐题缓存，MMLU 为 366 个模型，MMLU-Pro、BBH、GPQA 完整记录分别保留 447、409、420 个。底座从 0.5B 到 141B。主设置每次取 300 个选题模型与 50 个目标模型重复 50 次，按子任务把题分成选择和留出两半。多数曲线用选择半集的完整排序参照，另有独立留出检验。不能把二者当同一泛化口径。Anchor Points 由来源模型的逐题置信度的相关性选代表点，并按簇大小加权正确选项的概率。tinyBenchmarks 使用 IRT 题目表示。另外对照置信度分层、多样性选题以及两类随机采样。作者未重新训练这些模型，无训练 loss 或奖励。分析使用 4 张 GTX 1080 Ti 所在节点及 M3 Pro 18 GB Mac，论文报告全部分析 91.05 小时，单次 MDAD 平均 2.40 秒。MMLU-Pro 单试验均匀随机约 3.5 秒，Anchor Points 7.7 秒。这些数字基于现成预测，不含获取全部大模型答题记录的成本，也没有独立报告 GPU-hours、峰值显存和费用。

**结果与边界。** 在这版正式论文的 第 5 节详述中，10 题的 MMLU-Pro 没有方法能稳定区分低于 3.5 点的分差，BBH 对应 6 点。摘要的 BBH 数字为 4 点，此处依 Fig. 3 与正文口径。BBH 的 tinyBenchmarks 用 10、100、1000 题时 MDAD 约为 16、4、1 点。仅比较 32 个 8B 指令模型时，约 51% 的 MMLU-Pro 对比在 5 点以内，25 题时许多排名落在不可靠区间。题量达约 250 时，多处随机抽样已接近复杂方法。代码可从缓存预测重放分桶。用不同模型族或开放式评测时需重新检验，不能把 250 当成固定门槛。[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2e2960f2fe9e981f33f51c78656e3ca2-Abstract-Conference.html) · [Oral](https://iclr.cc/virtual/2026/oral/10008506) · [作者代码](https://github.com/dill-lab/micro-benchmarking-reliability) · [作者主页](https://gyauney.github.io/) · [IRT 背景](https://arxiv.org/abs/2402.14992)

<a name="paper-tokens"></a>
## 2. How Do Transformers Learn to Associate Tokens: Gradient Leading Terms Bring Mechanistic Interpretability

**直觉与问题。** 遇到“池塘”时，语言模型既能学到某个后继词经常紧跟它，也能学到它与“湖”出现在类似句式中。作者用只有注意力的模型追踪小初始化后的早期梯度，把原本相互依赖的参数更新拆成关于训练语料的可计算统计量。理论处理单热词元、因果注意力、定学习率全批梯度下降。实证再检查普通多头模型。

```math
\begin{aligned}
\bar B_{ij}&=p(i,j)-p(i)/|\mathcal V|,
  &\Sigma_{\bar B}&=\bar B^\top\bar B,\\
\bar\Phi_{ij}&=\frac{1}{T}\sum_{k=1}^{T}\frac{1}{k}
        \sum_{m=1}^{k}p(x_{k+1}=i,x_m=j)-\mu_j,\\
H_a&=(Y_a-U_0)\Sigma_{\bar B}\bar\Phi X_a^\top,
  &\bar Q&=\frac{1}{NT}\sum_{a=1}^{N}X_a^\top Q_a X_a.
\end{aligned}
```

$`i,j`$ 为词表 $`\mathcal V`$ 中的 token。$`p(i,j)`$ 是相邻转移的联合频率，$`p(i)`$ 是前词边际频率。$`\bar B`$ 每行扣除均匀预测的基准，$`\Sigma_{\bar B}`$ 比较两列的前词分布，列内积高表示语境进入方式接近。$`T`$ 是输入位置数，$`k`$ 对应一个要预测的后继词，$`m`$ 遍历它的历史，$`\mu_j`$ 让上下文矩阵的列均值为零，避免很常见的词在所有语境中都得到同样加成。$`a`$ 是 $`N`$ 个样本的索引，$`X_a`$ 是输入单热矩阵，$`Y_a`$ 是右移后的目标，$`U_0`$ 每行均匀。$`H_a`$ 用可互换性与语境给输入—输出位置对打分。按可见前缀遮罩、按输出位置居中并归一化，再把输出位置映到它前一位的查询，得到 $`Q_a`$。前后乘 $`X_a`$ 的转置与自身，将位置对的分数加回词表坐标。

```math
\begin{aligned}
W_O(s)&\simeq s\eta\bar B,\\
V^{(\ell)}(s)&\simeq {s\choose 2}\eta^2\bar\Phi^\top\bar B^\top,\\
W^{(\ell)}(s)&\simeq
 \left(3{s\choose 4}+2{s\choose 3}\right)\eta^4\bar Q.
\end{aligned}
```

$`s`$ 为更新步数，$`\eta`$ 为学习率，$`\ell`$ 为层。$`W_O`$ 为输出矩阵，$`V^{(\ell)}`$ 为值矩阵，$`W^{(\ell)}`$ 参数化查询和键的双线性得分。位置参数有与最后一式相同的系数，但以相对位置相关向量代替 $`\bar Q`$。从交叉熵求 logits 梯度得到“预测概率减目标”，零附近初始预测均匀，输出更新直接得到中心化的相邻频率。值路径的梯度需乘已有的输出权重，因此要累计较高阶项。查询—键路径再通过值路径的输出和 softmax 的行内居中变化形成四阶项。误差界依赖 $`s\eta`$ 小、深度和序列长度等条件。忽略系数时，残差的下一词预测由 $`X\bar B`$ 提供，注意力从上下文分配权重后再经 $`\bar\Phi^\top\Sigma_{\bar B}`$ 补充信息。

**手算。** 两个 token A、B 中，样本转移有 A 到 B 三次、A 到 A 一次、B 到 B 四次。A 行联合频率为 1/8、3/8，扣各 1/4 得 −1/8、+1/8。若学习率为 0.04，取首步输出近似，A 行对 B 的 logit 上升约 0.005，对 A 降低约 0.005。这个例子只演示输出矩阵首步。

```text
tokens = tokenize_and_filter(corpus)
B = centered_bigram_counts(tokens)
Phi = centered_prefix_cooccurrence(tokens)
Sigma = B.T @ B
for X, Y in token_sequences(tokens):
    H = (Y - uniform_targets) @ Sigma @ Phi @ X.T
    Q += X.T @ causal_center_and_shift(H) @ X
compare_predicted_directions_to_training_checkpoints(B, Phi, Q)
```

![三类统计量如何进入注意力](assets/tokens-fig2.png)

图 原文 Fig. 2，ICLR 正式 PDF 物理第 5 页。先看左边三类语料统计，再沿箭头看输出、值、注意力与位置参数如何共享它们。图为理论流程，实测对照在后图。

![Pythia 各层与早期预测的对照](assets/tokens-fig6.png)

图 原文 Fig. 6，ICLR 正式 PDF 物理第 9 页。固定 Pythia-1.4B 与 OpenWebText，横轴是检查点、纵轴是层。三个面板是注意力映射、去掉 MLP 的嵌入比较及嵌入映射的协方差余弦。颜色高代表方向一致，不代表预测误差的绝对值。

**数据、结果与复现。** TinyStories 取常见 3,000 个标记，滤掉其余标记所在序列，保留 65,536 条至少 201 token 的样本，截成 201 个以形成 200 个训练位置。三层模型用下一 token 交叉熵、SGD、batch 2048 检查 100 个 epoch，小学习率 0.005 时注意力、值、输出方向最小余弦约为 0.9995、0.9992、0.9985。学习率 0.05 时 30 epoch 都至少 0.9，100 epoch 仍大于 0.7。附录对学习率 0.05 的模型去掉拟合的输出矩阵分量，loss 从 5.349 升到 8.287。只去一层注意力矩阵分量约为 5.350–5.361。Pythia 用 OpenWebText 或 FineWeb 的前 10 万个合格样本分析公开检查点，不能拿其相关性当作上述简化模型定理的直接验证。论文报告 4 张 A100 80 GB，未给峰值实占、总用时、GPU-hours、费用。代码中可见训练、自然词元与 BPE 分词脚本及 Pythia 逐头比较。未披露额外奖励。[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fd4e8712bc4aaa97cc51cf93ffe2366d-Abstract-Conference.html) · [Oral](https://iclr.cc/virtual/2026/oral/10011067) · [作者代码](https://github.com/deeplearning-wisc/attn-dynamics-basis) · [作者主页](https://changdaeoh.github.io/) · [Transformer 基础](https://arxiv.org/abs/1706.03762)

<a name="paper-temporal"></a>
## 3. Temporal Sparse Autoencoders: Leveraging the Sequential Nature of Language for Interpretability

**直觉与问题。** 一个段落可能连续谈论同一个主题，但单复数或标点等语法信号只在局部出现。平坦的稀疏字典不会主动区分这两种时间尺度。T-SAE 把同一个字典分为两组，要求前一组尽量重建输入并在邻近位置有连续性，后一组则与前一组共同重建全部细节。语言模型固定，训练只更新自编码器。

```math
\begin{aligned}
z_t &= \sigma(W_e x_t+b_e)=(z_t^H,z_t^L),\\
\hat x_t^H&=D_H z_t^H+b_d,\qquad
\hat x_t=\hat x_t^H+D_Lz_t^L,\\
L_{\rm rec}&=\|x_t-\hat x_t^H\|_2^2+\|x_t-\hat x_t\|_2^2 .
\end{aligned}
```

$`x_t`$ 是模型第 $`t`$ 个词元的隐藏向量，$`W_e,b_e`$ 是编码器，$`\sigma`$ 使用批次 TopK 稀疏化，$`z_t^H,z_t^L`$ 是高低两组编码，$`D_H,D_L`$ 与 $`b_d`$ 是解码权重和偏置。第一项约束只用高组也能解释大量变化，第二项让低组补上残差。从高组近似移除的一块信号，第二项允许用低组补回，因此两组没有被硬编码成既定标签。

```math
\begin{aligned}
S_{ij}&=\cos(z_{t_i}^{H,(i)},z_{t_j-1}^{H,(j)}),\\
L_{\rm ctr}&=-\frac{1}{N}\sum_{i=1}^N
            \log\frac{\exp S_{ii}}{\sum_j\exp S_{ij}}
            -\frac{1}{N}\sum_{j=1}^N
            \log\frac{\exp S_{jj}}{\sum_i\exp S_{ij}},\\
L&=\sum_i L_{\rm rec}(x_{t_i})+\alpha L_{\rm ctr}.
\end{aligned}
```

$`N`$ 是打乱后的激活对数，$`i,j`$ 为配对行列，$`S`$ 对角是同一段的前后词，非对角作为另一样本的对照。$`\alpha`$ 为时序损失权重，主实验为 1。第一项在前一词中认出对应项，第二项对调方向。这从两次分类交叉熵得到，恒定编码让全部打分相同，只能猜到 $`1/N`$。代码的公开快照用高组的点积作为 logits，没有在该处做余弦归一化，且将两个方向的交叉熵取平均，并加入给沉默特征重建残差的辅助项。这里公式按论文，实际复现须明确采用的分支。

**手算。** 两个序列各取相邻一对，若高组编码分别始终指向两个正交轴，对角余弦为 1、交叉为 0。每次找对前词的 softmax 概率为 $`e/(e+1)\approx0.731`$，论文的双向损失约 0.627。若全部编码都一样，两项合计约 1.386，因此“永远一样”虽然够平滑，却得不到好的对比分数。

```text
pairs = extract_adjacent_activations_without_crossing_sequence_boundaries()
for current, previous in shuffle_pairs(pairs):
    high, low = encode_sparse(current)
    prior_high, _ = encode_sparse(previous)
    reconstructed_high = decode_high(high)
    reconstructed_full = reconstructed_high + decode_low(low)
    loss = nested_reconstruction(current, reconstructed_high, reconstructed_full)
    loss += weight * bidirectional_matching_loss(high, prior_high)
    update_autoencoder(loss + dead_feature_auxiliary_loss())
encode_at_inference_without_a_previous_token()
```

![时序连续性与两组特征的直观效果](assets/temporal-fig1.png)

图 原文 Fig. 1，ICLR 正式 PDF 物理第 2 页。三段主题不同的文本拼接后比较 Matryoshka SAE 和 T-SAE 的激活。沿横轴看跨词持续的条带以及主题切换。该示例用于说明假设，总体重建用 Table 1。

![重建与时序平滑的总体量化](assets/temporal-table1.png)

图 原文 Table 1，ICLR 正式 PDF 物理第 7 页。逐个底座比较 T-SAE、Matryoshka 与 BatchTopK，FVE 越高重建越好，Smoothness 的数值小表示变化较小，高低组各自读。

![语言学探针的分类准确率](assets/temporal-fig3.png)

图 原文 Fig. 3，ICLR 正式 PDF 物理第 6 页。固定 Gemma 2 2B、MMLU，三栏从左到右是语义、语境和词性。横轴是探针可用的特征数，Dense 用全部特征。模型原始激活与 SAE 字典宽度不同。

**数据、硬件与实验。** Pythia-160M 第 8 层、Gemma 2 2B 第 12 层的激活来自 Pile，保留序列内的相邻对后打乱。BatchTopK 设平均活跃数 20，字典 16K，两个分组比例 20:80。模型表示、Matryoshka 和 BatchTopK 是不同对照。探针在 MMLU、Wikipedia、FineFineWeb 上使用语义类别、序列 ID 与 spaCy 词性，按 1、5、10、20 或全部特征拟合。论文未找到主实验的硬件、总时间、GPU-hours、费用及实测峰值显存。公开训练入口默认 200,000 步，实际主表是否逐模型使用这个默认值未披露。

**结果与边界。** Pythia 的 FVE 为 0.94，对照两种字典均 0.95。Gemma 分别是 0.75、0.75、0.76。高、低组的平滑指标在 Pythia 为 0.09、0.17，Gemma 为 0.10、0.15。Pythia 去掉对比、改成简单临近相似惩罚的消融中，FVE 反升 0.01，5 特征语义探针降 0.07、语境探针降 0.10。随机选更早的对比词可提高语境探针，却损失部分词性信息。重建接近与探针任务更容易，分别回答不同问题。跨主题边界或很短的表达中，邻近不必同义。可解释标签和探针分数也不证明模型因果使用某一个 latent。[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e4c2d7ec1f8c6020ee69c3101dcbaadc-Abstract-Conference.html) · [Oral](https://iclr.cc/virtual/2026/oral/10008574) · [作者代码](https://github.com/AI4LIFE-GROUP/temporal-saes) · [BatchTopK 背景](https://arxiv.org/abs/2412.06410)

<a name="paper-seeds"></a>
## 4. Sparse Autoencoders Trained on the Same Data Learn Different Features

**直觉与问题。** 如果用两台稀疏自编码器给同一个模型的激活做“词典”，两份词典理应都能重建输入，但同一个概念是否在两份词典中都有单独词条？作者固定数据顺序、底座和训练规则，只改初始化。重点是比较编码器读入的方向与解码器写回的方向，而非只比较重建损失。

```math
\begin{aligned}
z&=\mathrm{TopK}(Ex+e),\quad \hat x=Dz+d,\quad
 L_{\rm rec}=\mathbb E\|x-\hat x\|_2^2,\\
S_{\rm enc}&=\widetilde E_1\widetilde E_2^\top,\qquad
S_{\rm dec}=\widetilde D_1^\top\widetilde D_2,\\
P_s^\star&=\arg\max_{P\in\mathcal P}\mathrm{tr}(P^\top S_s),
   \qquad s\in\{\rm enc,dec\}.
\end{aligned}
```

$`x`$ 是冻结底座内部激活，$`E,e`$ 是编码矩阵与偏置，$`D,d`$ 是解码矩阵与偏置，$`z`$ 仅保留最大 $`K`$ 个位置，$`\hat x`$ 是重建。下标 1、2 是模型的随机种子，带波浪号表示编码行或解码列先除以自身范数，因此 $`S`$ 的元素是余弦。$`\mathcal P`$ 是置换矩阵集，$`\mathrm{tr}`$ 在目标中将选中的各对匹配分数相加。分别求两个一对一最优匹配，只在配对指向同一个对方 latent 且两个余弦都过 0.7 时判作共享。每行独自求最大值允许多个特征重复借同一个“词条”，作者用它作稳健性对照。

**手算。** 假设两份字典各两项，编码相似度按行是 0.96、0.70 和 0.68、0.95，编码最优配对选对角线。解码相似度是 0.93、0.10 和 0.12、0.64，仍选对角线，但第二对解码只有 0.64。共享率为 1/2。即使第二份字典能重建同一方向，研究定义要求读入和写回分别通过阈值。

```text
for seed in fixed_seed_list:
    sae[seed] = train_topk_sae(frozen_activations_in_same_order, seed)
for left, right in every_seed_pair:
    enc_sim = cosine_between_rows(sae[left].encoder, sae[right].encoder)
    dec_sim = cosine_between_columns(sae[left].decoder, sae[right].decoder)
    enc_match = maximum_weight_assignment(enc_sim)
    dec_match = maximum_weight_assignment(dec_sim)
    shared = agree_and_both_pass(enc_match, dec_match, threshold=0.7)
    report_overlap(shared)
```

![编码器与解码器的双重匹配](assets/seeds-fig1.png)

图 原文 Fig. 1，ICLR 正式 PDF 物理第 4 页。两份 32K 字典都训练于 Pythia-160M 第六个 MLP。两个方向的余弦越接近右上越一致，颜色标出两种匹配是否选中同一对象，线为密度轮廓。

![字典大小、活跃数和训练量的对照](assets/seeds-fig4.png)

图 原文 Fig. 4，ICLR 正式 PDF 物理第 7 页。Pythia-160M 的同位置实验，横向三栏分别改变字典大小、TopK 活跃数和训练量，纵轴为共享率。未单独标注时字典 32K、训练使用 Pile 的前 8B tokens。

**数据、训练与代价。** 主研究在 Pythia-160M 第六个 MLP 训练 32K TopK 字典，Adam，32 条长度 2049 的序列一批，使用 Pile 前 8B tokens。无额外奖励。扩展实验有 GPT-2 + OpenWebText、SmolLM + FineWeb-Edu、Llama 3.1 8B + RedPajama V2。多模型测量遵守文中列出的层和倍率条件，但语料和底座都变了，不能只归因于模型尺寸。解释评估用 Llama 3.1 70B Instruct 为每个特征读 40 个激活例子，检测评分用各 100 个激活与未激活样本。fuzzing 还要求判断标亮词元是否激活。这是解释可预测性分数。原文未找到精确训练迭代数、硬件、总耗时、峰值显存、GPU-hours 和费用披露。论文使用的 Sparsify 库可查训练与编码，正式版未找到发布整套配对和绘图脚本的链接。

**结果与边界。** Pythia 的两份字典约 42% 共享。扩到 9 个种子后，约 35% 的特征在所选参照字典中独有。Llama 3.1 8B 的约 131K 字典只有约 30% 共享。增大字典与提高 TopK 活跃数在主消融中降低重合，更长训练会提高重合。GPT-2 对照中用 L1 的标准与 Gated SAE 比 TopK 重合更高。部分未配对特征仍能获得高解释分数。匹配阈值和一对一限制会影响计数，拆分为多个特征或多个特征合并时可能被计为“未共享”。有限种子的趋势也不能证明无限训练永远找不到对应。[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3c1fe56b043848b211030c202764c6a7-Abstract-Conference.html) · [Poster](https://iclr.cc/virtual/2026/poster/10010650) · [作者使用的训练库](https://github.com/EleutherAI/sparsify) · [SAE 基础](https://arxiv.org/abs/2309.08600)

<a name="paper-kron"></a>
## 5. Kronecker Factorization Improves Efficiency and Interpretability of Sparse Autoencoders

**直觉与问题。** 给每种复合概念单独设一条编码通路，输入维度乘字典大小的计算会很高。KronSAE 先在每个小组算出两套可复用的信号，例如“地理事物”和“列举语气”。两路都活跃时，组合特征才有明显响应。不同组合可以共享同一前置方向，因此字典可以很宽，编码投影却较小。

```math
\begin{aligned}
u^{(a)}&=P^{(a)}x,\qquad v^{(a)}=Q^{(a)}x,\\
z^{(a)}_{ij}&=\sqrt{[u^{(a)}_i]_+[v^{(a)}_j]_+},\qquad F=h m n,\\
f&=\mathrm{TopK}\!\left(\mathrm{concat}_{a=1}^{h}
       \mathrm{vec}(z^{(a)})\right),\qquad \hat x=W_d f+b_d .
\end{aligned}
```

$`x\in\mathbb R^d`$ 是冻结模型的残差向量。$`a`$ 为组的编号，$`h`$ 为组数，$`P^{(a)},Q^{(a)}`$ 分别输出 $`m,n`$ 维，$`i,j`$ 指各自坐标。$`[\,\cdot\,]_+`$ 表示 ReLU。每组选两个列表做外积，按行展平相当于 Kronecker 产品再逐项开方，所得 $`F`$ 是展开后的全部候选数。$`f`$ 只保留全局最大的 $`K`$ 项，$`W_d,b_d`$ 解码回原激活。任一因子非正，其 ReLU 就为零，理想的 mAND 因而实现同时活跃。平方根将幅度调为几何平均。公开代码在根号内加 1e-5 稳定数值，因此非正一侧会留下微小底值，实际看后续稀疏选择。

```math
\begin{aligned}
C_{\rm dense}&\approx dF+Kd,\qquad
C_{\rm kron}\approx dh(m+n)+hmn+Kd,\\
\mathrm{EV}&=1-\frac{\mathrm{Var}(x-\hat x)}{\mathrm{Var}(x)}.
\end{aligned}
```

$`C`$ 采用论文附录的每 token 主导操作项，省略硬件细节和筛选开销。稠密编码要投影到 $`F`$，Kron 先投影到 $`h(m+n)`$ 再算 $`hmn`$ 个组合。都用 $`K`$ 个稀疏方向重建。EV 扣掉残差方差与原方差之比。按代码主损失为重建均方误差加 AuxK，后者鼓励长期不活跃的方向补重建残差，正式实验没有任务奖励。这和某次优化日志的逐 token EV 均值口径可以不同。

**手算。** 令一组前置激活为 $`u=(4,-1),v=(9,1)`$。四个组合按行展开为 6、2、0、0，保留最大的两项即可。举个更大的计算例，$`d=100,h=2,m=n=10,K=4`$，平坦编码约 20,000 个主导乘加项，分组投影 4,000 项再加 200 个组合，解码两者都约 400 项。比值只是按公式估算的运算量，不能直接换成时间。

```text
for hidden in cached_residual_activations:
    groups = project_into_base_and_extension(hidden)
    composed = concatenate(sqrt(relu(u) * relu(v) + eps) for u, v in groups)
    sparse_latents = global_top_k(composed)
    reconstruction = sparse_decode(sparse_latents)
    loss = mse(hidden, reconstruction) + auxk_from_inactive_features()
    update_sae(loss)
```

![按组编码、mAND 组合与全局 TopK](assets/kron-fig2.png)

图 原文 Fig. 2，ACL Anthology 正式 PDF 物理第 2 页。从左到右读分头的 base 与 extension、组内组合、展平并稀疏选择、解码。图中的字母表示模型内部特征，不代表英语语义标签。

![同一 token 预算下的重建](assets/kron-fig3.png)

图 原文 Fig. 3，ACL Anthology 正式 PDF 物理第 5 页。Gemma 2 2B、Qwen2.5 1.5B 的第 12 层，训练 250M tokens。横轴为平均活跃数，按字典宽度分别比较稠密 TopK 与不同分组大小的 KronSAE，以纵轴 EV 判断重建。

![重建与编码 FLOPs 的权衡](assets/kron-fig6.png)

图 原文 Fig. 6，ACL Anthology 正式 PDF 物理第 6 页。以 TopK 为零变化的参照，向左表示编码 FLOPs 降低，纵轴为重建方差解释率变化。读 Pareto 前沿而非所有点的均值，注意此处是编码 FLOPs。

**数据、成本与可比性。** 冻结 Qwen2.5-1.5B-Base 与 Gemma-2-2B，读取 FineWeb-Edu 的残差激活，主实验扫不同层、16K/32K/64K 字典与活跃数 8/16/32/64，预算同为 250M tokens。解释性另固定中间层和 16K 字典并使用 1B token。AdamW 初始学习率 0.0008、最低 0.000001，前 10% 预热，全局 batch 8192、辅助系数 0.03125。代码按整数批计数，250M token 约 30,517 步是根据公开配置计算的值，实跑步数看日志。论文报告包含前期研究共约 330 个 H100 80 GB GPU-days，换算约 7,920 GPU-hours。另报告合成维度的整步耗时趋势，未披露主实验单次总时长、峰值显存或费用。

**结果、消融与局限。** Fig. 6 的部分配置可减少超过 40% 的编码 FLOPs，EV 降幅不到论文所标的 1%。这不等于每一组或端到端都快 40%。同一 token 预算的 Fig. 3 中多数可接近 TopK。较紧的分组限制下重建会下降。作者还把这种编码器放入 Matryoshka、Switch 等变体，分别对照重建、解释探针及 feature absorption。相关的平坦 SAE 特征在 Kron 组内匹配得更集中，但相关性不证明每一组都对应唯一概念或因果功能。公开实现含训练配置、编码和评估，适用范围以中型底座为主。[正式论文](https://aclanthology.org/2026.emnlp-main.2480/) · [Poster 日程](https://2026.emnlp.org/program/) · [作者代码](https://github.com/corl-team/kronsae) · [作者论文页](https://kefirski.me/papers/kronecker-sparse-autoencoders/) · [SAE 基础](https://arxiv.org/abs/2309.08600)

## 检索和去重

本期从 ICLR 2026 正式 Oral、Poster 和 EMNLP 2026 主会日程检索小样本评测、词元关联与稀疏自编码器。按全仓清单去重后，已收录的 Train-before-Test 不再计入。只标 Virtual Pres 的候选没有作为 Poster，KronSAE 按 EMNLP 的正式录用和现场海报归档。

[清单](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-03/manifest.json) · [证据索引](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-03/assets/SOURCES.md)
