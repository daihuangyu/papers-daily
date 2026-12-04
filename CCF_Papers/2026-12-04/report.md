# CCF 论文图文精读 · 2026-12-04

## 快速导读

**1. In-Place TTT。** 固定参数的模型读完长文，主要靠注意力回看之前的内容。作者把原有前馈层的最后一块权重变成短期记忆。每读一块文本，先用之前的记忆处理这块，再把对后面词有预测价值的信息写进去。各块的写入量可以分开算，再合并前面所有块的记录。遇到新文档时恢复到初始状态。[查看精读](#paper-inplace)

**2. Energy-Based Transformer。** 通常模型一次就给出下一个词的概率。这里模型先给当前候选打一个匹配度分数，再按分数指示的方向反复修正候选。训练时从随机候选出发，练习在少量修正后接近真实答案。推理时还可以多试几个起点，最终用同一评分器选出最匹配的一项。[查看精读](#paper-ebt)

**3. 状态空间模型与外部工具。** 固定大小的内部状态很难保留任意长的输入。作者用可读写的外部记忆替它保管内容，再给模型示范什么时候移动指针、读一项或写一个结果。模型只需记住眼下的操作和少量中间量，过程可以重复很多次。作者用长加法、逻辑图和汉诺塔分别检查这种重复能走多远。[查看精读](#paper-infinity)

**4. MesaNet。** 过去的信息可以被压成一个小型线性预测器，读到当前词时再查询它。作者持续更新过去样本的统计量，给久远信息较低权重，再用快速迭代求出预测值。训练时把序列分块，借块间累积的统计量并行处理。推理时可增加迭代次数，在多花计算与降低预测误差之间取舍。[查看精读](#paper-mesa)

**5. RW-TTT。** 多个请求同时生成时，各自修改临时权重，直接合批容易把某人的状态写给另一个人。作者给每个请求状态记录所属请求和版本号，将只读步骤和会写入的步骤分开组批。计算完成后只把新版本交还给所属请求。实验比较这一调度能恢复多少吞吐，以及长文问答成绩能否保持。[查看精读](#paper-rw)

## 篇目与核验

| 论文 | 2026 主会 | CCF | 展示 | arXiv v1 | OpenAlex 引用 |
| --- | --- | --- | --- | --- | ---: |
| [In-Place TTT](#paper-inplace) | ICLR | A | Oral | 2026-04-07 | 28 |
| [Energy-Based Transformer](#paper-ebt) | ICLR | A | Oral | 2025-07-02 | 61 |
| [状态空间模型与外部工具](#paper-infinity) | ICLR | A | Oral | 2025-10-16 | 7 |
| [MesaNet](#paper-mesa) | ICLR | A | Poster | 2025-06-05 | 89 |
| [RW-TTT](#paper-rw) | EMNLP | B | Poster | 2026-05-27 | 0 |

日期列采用可核验的 arXiv v1 UTC 日期。录用和展示以正式程序为准，配套海报与口头报告算同一篇。引用于北京时间 2026-12-04 查询，RW-TTT 两种 DOI 匹配同一 OpenAlex 记录。手算和伪代码为本文说明，论文实验取正式版，代码为静态阅读。[CCF 正式目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR Oral](https://iclr.cc/virtual/2026/events/oral) · [ICLR Poster](https://iclr.cc/virtual/2026/events/poster) · [EMNLP 日程](https://2026.emnlp.org/program/)

<a name="paper-inplace"></a>
## 1. In-Place Test-Time Training

**问题与直觉。** 现成 Transformer 读长文时，通常保留或回看过去的 KV。每个 token 也会经过前馈网络，作者让其最后的降维投影临时储存上下文中对下一词有帮助的关联。注意力保留，读与写分开。推理期间变的是某段文本私有的快速权重，预训练的慢权重提供共同起点。

```math
\begin{aligned}
Z_c &= \mathrm{SiLU}(H_c W_{\rm gate}^\top)
                  \odot (H_c W_{\rm up}^\top),\\
\hat V_c &= \mathrm{Conv1D}(X_c) W_{\rm target},\qquad
O_c=Z_c W_c^\top,\\
L_{\rm fast}&=-\langle O_c,\hat V_c\rangle_F,\qquad
W_{c+1}=W_c+\eta\hat V_c^\top Z_c.
\end{aligned}
```

$`c`$ 为文本块，$`H_c`$ 是输入隐藏状态，$`W_{\rm gate},W_{\rm up}`$ 是门控与上投影，$`\odot`$ 为逐元素相乘。$`Z_c`$ 是中间特征，$`W_c`$ 是处理该块时的降维矩阵，$`O_c`$ 是输出。$`X_c`$ 为用于构造目标的 token 嵌入，继续预训练实验以当前层隐藏状态代替。$`\hat V_c`$ 由局部卷积与可学习投影 $`W_{\rm target}`$ 生成，目标纳入块内后继信息。$`\langle\cdot,\cdot\rangle_F`$ 把矩阵逐项相乘再相加。链式法则给关于 $`W_c`$ 的梯度 $`-\hat V_c^\top Z_c`$。减梯度等于加上外积增量，$`\eta`$ 控制写入强度。由于每块更新不依赖旧 $`W_c`$，全部增量先并行计算，再对当前块之前的增量做前缀和。块内后继用于写入时已经被读取，卷积按块作边界处理，当前块的预测只用旧权重。文档边界重置。

**手算。** 令快速权重为标量 2，第一块的键为 3、值为 5、$`\eta=0.1`$。第一块先读出 6，随后写入 $`0.1\times5\times3=1.5`$。下一块键为 4，读出 $`4\times3.5=14`$。若第一块先写再读会得到 10.5，旧权重读出避免该信息提前影响当前块。原文还用重复键的诱导头说明，若值向量对齐后继 token，重复键到来时外积可以提高正确后继的 logit。结论依赖键对齐、嵌入相关性等假设。

```text
for document in batch:
    fast = trained_initial_down_projection
    for block in document:
        keys = gated_mlp_intermediate(block)
        output = keys @ fast.T
        targets = local_predictive_value(block)
        fast = fast + fast_lr * targets.T @ keys
        send(output)
use_next_token_cross_entropy_to_train_slow_weights_and_target_builder()
```

![先应用快权重，再写入](assets/inplace-fig1.png)

图 原文 Fig. 1，ICLR 正式 PDF 物理第 6 页。观察块的输出箭头领先于写入箭头。值构造从局部表示提取预测信息，后续块才使用这一更新。

![长上下文准确率对照](assets/inplace-table1.png)

图 原文 Table 1，ICLR 正式 PDF 物理第 7 页。优先比较共享 Qwen3-4B-Base 和继续预训练设置的最后两行。横向读长度，256K 为外推，单位为平均正确率百分数。

![预填充吞吐与峰值显存](assets/inplace-fig4.png)

图 原文 Fig. 4，ICLR 正式 PDF 物理第 10 页。比较 4B 模型的滑窗和全注意力各自的 TTT 对照。左两图读 prefill 吞吐，右两图读显存，均在 H800 单请求前缀预填充口径下。

**数据、资源与结果。** 继续训练以 Qwen3-4B-Base 为底座，混合书籍、仓库级代码、合成长检索和问答等。32K 阶段约 20B token，128K 阶段约 15B，且第二阶段用 YaRN。同课程的两条路线在 RULER-64K 为 78.7 对 74.3，128K 为 77.0 对 74.8，256K 外推为 43.9 对 41.7。4K 由 96.6 到 96.1，说明短上下文没有普遍增益。从头对照涵盖 500M、1.5B、4B 等规模，用自建英中、多语、代码、数学及知识文本，训练目标是下一词交叉熵，无任务奖励。500M 的公开 token 预算 20B、每批 2M，按预算约 10,000 步。卡型 H800，Fig. 4 有峰值显存实测，未找到各次训练卡数、总时长、GPU-hours 和费用。1.7B 的消融中块大小 512、1024 较好，后者效率较优。实现中应核对边界重置、训练和生成中的状态更新以及底座条件。项目提供训练与推理实现。[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/ba6f5879d7f382241316f7dda7e6b8ac-Abstract-Conference.html) · [Oral](https://iclr.cc/virtual/2026/oral/10008405) · [作者实现](https://github.com/ByteDance-Seed/In-Place-TTT) · [TTT 基础](https://arxiv.org/abs/2407.04620)

<a name="paper-ebt"></a>
## 2. Energy-Based Transformers are Scalable Learners and Thinkers

**直觉与问题。** 常规解码器一次把隐藏状态变成词表 logits。EBT 给上下文与一个候选 logits 向量共同打分，候选越匹配，能量越低。推理的额外计算可以花在同一个候选上做多轮梯度修正，也可以从多个初值出发后再择优。

```math
\begin{aligned}
z_0&\sim\mathcal N(0,I),\quad
z_{i+1}=z_i-\alpha\nabla_{z_i}E_\theta(x,z_i),\\
L_{\rm outer}(\theta)&=J(z_M,y),\qquad
\frac{\partial z_{i+1}}{\partial z_i}
   =I-\alpha\nabla_{z_i}^2E_\theta(x,z_i),\\
j^\star&=\arg\min_{1\le j\le N}E_\theta(x,z_{M,j}).
\end{aligned}
```

$`x`$ 为上下文，$`z_i`$ 为第 $`i`$ 次迭代的连续候选向量，在文本里是 logits。$`z_0`$ 可从标准正态采样，$`I`$ 为单位矩阵，$`\theta`$ 是能量网络参数，$`\alpha`$ 为候选更新的步长。$`M`$ 是迭代次数，$`y`$ 是已知的训练目标。$`J`$ 在文字上是下一词交叉熵，在图像去噪是重建误差。$`\nabla_{z_i}^2 E_\theta`$ 是对候选的二阶导矩阵。外层损失要回传穿过内层梯度，链式法则需要二阶导作用在向量上，实现不必显式建完整二阶矩阵。推理固定 $`\theta`$，$`N`$ 是独立起点数，用同一能量比较其中第 $`j^\star`$ 个。文本训练以因果遮罩隔离位置，某位置能量可以读到真实前缀与该位置候选，不能读到后面的真实 token。

**手算。** 令一个标量候选的能量为 $`E(z)=(z-3)^2/2`$，起点 0、步长 0.5 时，两步得到 1.5 和 2.25，能量从 4.5 降到 0.28125。另一个起点为 4，经过相同步数为 3.25，能量 0.03125。若两者都参与候选筛选便选后者。这是凸玩具例，训练出的能量曲面可能有局部低点。

```text
for context, target in training_pairs:
    z = initialize_or_replay_candidate()
    for step in sampled_refinement_budget:
        z = z - lr * gradient_of_energy_in_candidate(context, z)
        z = maybe_add_training_noise(z)
    update_energy_model(backpropagate_through_refinement(loss(z, target)))
at_inference_refine_candidates_then_choose_lowest_energy()
```

![同个位置的候选逐步修正](assets/ebt-fig2.png)

图 原文 Fig. 2，ICLR 正式 PDF 物理第 3 页。看每列同一预测位怎样重复打分与修正。模型参数学习发生在训练，右侧的候选下降是不同操作。

![参数、FLOPs 与宽度的标度对照](assets/ebt-fig5.png)

图 原文 Fig. 5，ICLR 正式 PDF 物理第 7 页。EBT 与 Transformer++ 的预测损失随参数、算量和宽度变化。比较拟合斜率和曲线当前高度，不能把斜率解释成实测每步更快。

![推理时修正和多样本选择](assets/ebt-fig7.png)

图 原文 Fig. 7，ICLR 正式 PDF 物理第 9 页。分图比较训练进度、分布变化及不同推理策略。左图横轴为前向次数，右图横轴为训练 token 数。每次按能量梯度修正还需要反传。

**数据与计算。** 主语言实验用 GPT-NeoX tokenizer 处理 RedPajamaV2 的 100B 子集，参数与 FLOPs 曲线实验另用 FineWeb，测试 GSM8K、SQuAD、BigBench Math QA 和 Dyck。参数标度表非嵌入参数约从 6.18M 到 396M，附录架构还列 708M。语言推理标度实验使用 XXS、batch 128 和 100 万训练步，不能与候选优化次数混用。图像任务用 COCO 2014 的 128×128 去噪，与 DiT 对照。全部实验用 A100 或 GH200，最大一次约 1,300 A100 GPU-hours。XXS、batch 32 下，两步 EBT 平均 2.21 iter/s、61.6 GB，对照 17.2 iter/s、21.6 GB。费用与所有训练的总耗时未找到统一披露。

**实验与局限。** 语言 Table 3 在同数据量、同参数且 EBT 花更多 FLOPs 时，GSM8K 困惑度 43.3 对 49.6，SQuAD 53.1 对 52.3，预训练 33.43 对 31.36。这里度量真实答案概率，并未直接给出数学正确率。COCO 分布外噪声的 PSNR 为 23.29 对 19.56。图像前向次数下降与训练耗时是两个成本口径。回放池、加噪和随机步长或步数改善能量面，在论文里有逐项移除对照。代码静态核对了模型、内层候选更新和推理入口。更大规模、相同端到端预算和未见任务仍需验证。[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/e19a65fd53b6f9a88b354da98813465d-Abstract-Conference.html) · [Oral](https://iclr.cc/virtual/2026/oral/10008833) · [作者代码](https://github.com/alexiglad/EBT) · [作者项目](https://energy-based-transformers.github.io/) · [能量模型入门](https://arxiv.org/abs/1903.08689)

<a name="paper-infinity"></a>
## 3. To Infinity and Beyond: Tool-Use Unlocks Length Generalization in State Space Models

**直觉与问题。** 若两个不同输入被模型压成同一内部状态，而之后没有输入差异可读，生成器很难分别给出两个答案。在需要生成很长结果的任务中，可能答案的数量随规模急剧增加。作者以有限状态模型刻画这个瓶颈，再让模型在生成中反复读写外部记忆。

```math
\begin{aligned}
\mathrm{supp}_\alpha(P)
 &=\min_{A:\,P(A)\ge\alpha}|A|,\\
\mathrm{supp}_\alpha(f(D_n))\longrightarrow\infty
 &\ \Rightarrow\;
 \exists n_0\ \forall n\ge n_0:\;
 \mathrm{err}_n(h)\ge 1-\alpha ,\\
m&=\frac{n_0 M\log(M/\delta)}{\epsilon}.
\end{aligned}
```

$`P`$ 是可能答案的分布，$`A`$ 是一组答案，$`\alpha`$ 是想覆盖的概率质量，$`\mathrm{supp}_\alpha`$ 求做到这一点需要的最少答案数。$`D_n`$ 是难度 $`n`$ 的输入分布，$`f(D_n)`$ 为真实解诱导的分布。第二行针对有限状态的 $`h`$，当只用内部思考或在正式输出前只查一次工具。证明按开始生成时的内部状态分组，每组最优猜测只需选该组概率最大的答案。这些答案至多与状态数一样多。当任何这么小的集合覆盖都达不到 $`\alpha`$，准确率也达不到它。允许在输出过程中继续读取外部记忆时，下一步不再只由这个固定状态决定。

第三行是正定理给定合适工具、训练分布与简单学习器时的样本复杂度。$`m`$ 为训练样本数，$`n_0`$ 对应初始难度覆盖范围，$`M`$ 是与实现目标函数的图灵机有关的常数，$`\delta`$ 和 $`\epsilon`$ 控制失败概率和误差。理论构造用可移动指针的外部带模拟读写，内部只记有限控制与刚读到的字符。学习的核心是从示范覆盖局部状态转移。该结论的学习算法依赖字符串匹配，不能直接视作 SGD 在任意自然任务上都会外推。

**手算。** 若输入对应 16 个等概率答案，内部只有 4 个状态，在开始作答后再也不能查询，那么最佳可能正确率至多 4/16。在长加法中，外部指针可以逐列读两项。手算 27 加 15，先读 7 和 5，输出个位 2 记进位 1，移动到下一列再读 2 和 1，得到十位 4。继续处理更多列只需重复同一规则。

```text
for operands in synthetic_training_set:
    trajectory = long_addition_demonstrator(operands, pointer_memory)
    train_next_token_on_agent_actions_and_answer(trajectory)
for turn in decode:
    if action_is_memory_read_or_move:
        supply_observation_from_memory_tool()
    else:
        collect_reasoning_or_final_output()
```

![指针记忆轨迹与长加法对照](assets/infinity-fig2.png)

图 原文 Fig. 2，ICLR 正式 PDF 物理第 3 页。左图区分内部想法、工具操作、观测和最终输出。右图比较 5 位训练的模型在更长位数上的准确率，须看横轴刻度以及每类模型的曲线。

![乘法、逻辑图和汉诺塔结果](assets/infinity-table1.png)

图 原文 Table 1，ICLR 正式 PDF 物理第 7 页。每格给训练规模、评测规模和准确率。各模型的评测上限长度可能不同，应先对齐最后的测试长度再比较。

**数据、训练与成本。** 从均匀抽样的位数和数字生成加法等合成题，用确定算法生成轨迹。teacher forcing 的损失遮掉输入问题和环境观测，训练代理自身产生的 token，无强化学习奖励。合成实验含 Mamba-130M、近规模 Pythia、缩小的 Mistral 及 4 层 LSTM/GRU，主扫参 2,000 步，通常两个种子后报最好。代码修复实验用 The Pile 预训练的 Mamba 与 Pythia 1.4B，专家轨迹做 200 步微调，batch 512。实验使用单节点 8 张 H100，未找到总耗时、峰值显存、GPU-hours 或费用。

**结果与边界。** 在明确指针功能和教师轨迹的加法里，Mamba 与 LSTM 从最多 5 位训练到 1,000 位仍可完全正确。无工具、单次查询等设置中的长度泛化弱得多。表中 Mamba 从 10 位训练到 1,000 位的一位数、两位数乘法均报 100%，逻辑图 98%。汉诺塔的 8→12 为 49%，且 Mamba 和 Pythia 用了 10 个种子挑最好，结果不代表平均种子表现。数据合成、交互协议和任务边界决定适用性。作者提供了正式论文和机构项目介绍，未查到该论文独立实验仓库。其他模型与工具的公开实现是论文所用依赖。[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4a6884ee51a981046ecf5b449f776dff-Abstract-Conference.html) · [Oral](https://iclr.cc/virtual/2026/oral/10007057) · [Apple 作者机构页](https://machinelearning.apple.com/research/to-infinity) · [状态空间模型入门](https://arxiv.org/abs/2312.00752)

<a name="paper-mesa"></a>
## 4. MesaNet: Sequence Modeling by Locally Optimal Test-Time Training

**直觉与问题。** 设模型读到许多键与值的对应关系。直接软最大值注意力会保留以往键值。线性循环层可将这段历史压成统计量，但很多做法对每个新样本只向正确方向走一步。Mesa 层在每个位置求当前累积回归的解，再用当前查询读取这段历史。最优性针对层内的二次目标。完整模型依然由外层语言建模损失训练。

```math
\begin{aligned}
a_{ti}&=\prod_{s=i+1}^{t}\gamma_s,\quad
L_t(W)=\frac{1}{2}\sum_{i=1}^{t}a_{ti}\|v_i-Wk_i\|_2^2
       +\frac{1}{2}\mathrm{tr}(W\Lambda W^\top),\\
H_t&=\gamma_tH_{t-1}+k_tk_t^\top,\qquad
G_t=\gamma_tG_{t-1}+v_tk_t^\top,\\
(H_t+\Lambda)u_t&=q_t,\qquad o_t=G_tu_t .
\end{aligned}
```

$`k_i,v_i`$ 是第 $`i`$ 个 token 的键和值，$`q_t`$ 是第 $`t`$ 个位置的查询。$`\gamma_s`$ 为遗忘门，$`a_{ti}`$ 是历史样本经过各次遗忘后的累计权重，空乘积为 1。$`W`$ 是拟合的临时线性映射，$`\Lambda`$ 为正定正则矩阵，使解唯一。$`H_t`$ 是带权键的相关矩阵，$`G_t`$ 是值和键的交叉矩阵。求导并令零得到 $`W(H_t+\Lambda)=G_t`$，故输出等于 $`G_t(H_t+\Lambda)^{-1}q_t`$。实现用共轭梯度求校正后的查询 $`u_t`$，不用构造完整逆矩阵。主要操作是计算 $`(H_t+\Lambda)p`$，$`p`$ 为当前搜索方向，其历史部分可用分块线性注意力求。训练按块共享前缀统计量再并行求各位置，推理按步保存固定维度的 $`H_t,G_t`$。有限迭代只近似数学解。

**手算。** 令两个标量键分别为 1、2，值为 2、2，遗忘门为 0.5，正则为 1。两步后的 $`H=0.5+4=4.5`$、$`G=1+4=5`$。查询为 3 时，解先得 $`u=3/5.5`$，输出 $`15/5.5\approx2.727`$。如果把较早的样本原样保留，统计量和输出都会改变。

```text
H, G = initialize_fixed_size_state()
for query, key, value, decay in stream:
    H = decay * H + outer(key, key)
    G = decay * G + outer(value, key)
    adjusted = conjugate_gradient(H + regularizer, query, max_iters)
    emit(G @ adjusted)
train_outer_model_with_causal_next_token_cross_entropy()
```

![Mesa 层替代序列混合子层](assets/mesa-fig1.png)

图 原文 Fig. 1，ICLR 正式 PDF 物理第 2 页。图左读替换发生在哪个解码器子层，图右读键、值、查询、累积统计量和局部优化如何产生输出。

![解算步数与长文困惑度](assets/mesa-fig5.png)

图 原文 Fig. 5，ICLR 正式 PDF 物理第 10 页。固定 1B MesaNet 和 50B SlimPajama 训练 token，只改推理时的共轭梯度预算或停止准则。沿位置查看训练上下文以内和外推的困惑度。

![同骨架语言模型的困惑度](assets/mesa-table2.png)

图 原文 Table 2，ICLR 正式 PDF 物理第 7 页。均为 1B、50B 训练 token 的主比较，按同一列看 Mesa、Hawk-Mesa、Gated DeltaNet、滑窗或全注意力。数值越低越好，含更短序列的 LAMBADA 单独读。

**数据、成本与结果。** 主实验以 SlimPajama 训练 400M 或 1B 级模型，主要对照同一 Llama2 风格骨架、50B token、2048 上下文，替换序列混合层。外层是因果交叉熵，无奖励模型。1B 的 Table 2 六项平均困惑度，Mesa 13.79 与标准 Transformer 持平，Hawk-Mesa 13.75，Gated DeltaNet 13.87，各分项有输赢。Table 3 的长文检索分组中滑窗 1024 和全注意力仍有优势。作者报告 TPUv5 多 pod 的 1B 单次平均约 36 小时，400M、15B token 的层探索约 3 到 12 小时，评测约 3 小时。另有 H100 层吞吐测试。未找到可逐项换算的设备小时数、所有训练步数、峰值显存统一口径或费用。

**消融与复现边界。** Fig. 5 的一个残差停止门槛平均约 9 步，结果接近固定 30 步。额外迭代有成本，定长状态也有表示容量限制。公开 FLA 仓库可查看块 CG、朴素精确参照和单步 GPU 推理，论文的 TPU 自定义实现与整套训练配置范围需分开对待。数值精度和停止条件对实际吞吐、长位置外推都有影响。[正式论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/2c3d5a4eff20d24390a445762d61bfbb-Abstract-Conference.html) · [Poster](https://iclr.cc/virtual/2026/poster/10006633) · [论文链接的 GPU 实现](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/mesa_net) · [共轭梯度入门](https://www.cs.cmu.edu/~quake-papers/painless-conjugate-gradient.pdf)

<a name="paper-rw"></a>
## 5. RW-TTT: Batched Serving for Request-Owned Test-Time Training State

**直觉与问题。** 在固定权重的批处理里，各请求共享模型，KV 缓存按请求存放。测试时训练可能还会读写请求自己的快权重。将一批请求的计算合在一起可以省时间，提交状态时却必须仍像各自串行运行。RW-TTT 把这一约束交给运行时，让后端训练规则保持原样。

```math
\begin{aligned}
\kappa_i&=(\rho_i,\tau_i,\sigma_i,\pi_i),\qquad v_i=V(r_i),\\
\mathrm{READ}(r,v)&:\ (y_r,s_r^v)\quad\text{with version }v,\\
\mathrm{WRITE}(r,v)&:\ (y_r,\tilde s_r^{v+1}),\\
\mathrm{Commit}(\mu(b),v+1)&:\quad
   s_{\mu(b)}^{v+1}\leftarrow\tilde s_{\mu(b)}^{v+1}.
\end{aligned}
```

$`r_i`$ 是下一步的所属请求，$`v_i`$ 是该步预期读到的已提交版本，$`V(r_i)`$ 是运行时状态表中的当前版。$`\rho_i,\tau_i,\sigma_i,\pi_i`$ 为读写类型、后端类型、算子形状和设备位置。合法批次键一致且各自通过版本检查。$`s_r^v`$ 是请求的快权重等状态，$`y_r`$ 是解码输出，$`\tilde s_r^{v+1}`$ 是尚未提交的新状态，$`b`$ 是物理批槽编号，$`\mu`$ 把它映回所属请求。读操作可更新请求私有的尾部缓冲，但快权重版本不变。写操作成功后才发布该请求的新版本，同时保持 KV 与尾部元数据的一致性。因为对每个请求保持原有读写顺序，把全局批处理投影回单个请求，所得状态转移与串行参考相同。数值路径变化仍需要逐词 NLL、任务结果和约定检查验证。

**手算。** A 已在第 4 版，B 在第 8 版。它们准备写入且键兼容，可以一起执行。批槽 0 的更新只会提交为 A 的第 5 版，槽 1 只会提交为 B 的第 9 版。如果 C 此时只读，即使处在第 4 版，也进入另一个批次。

```text
for tick in decode_schedule:
    ready = inspect_next_transition_for_each_request()
    for group in groups_with_matching_effect_shape_backend_and_placement(ready):
        assert_every_owner_has_expected_version(group)
        output, candidate_state = execute_with_owner_private_views(group)
        return_outputs_using_owner_map(output)
        if group.is_write:
            commit_successful_updates_using_owner_map(candidate_state)
        update_owner_local_tail_and_kv_metadata()
```

![状态视图、分组和按所属请求提交](assets/rw-fig2.png)

图 原文 Fig. 2，ACL Anthology 正式 PDF 物理第 5 页。按列读请求元数据、只读与写入分组、执行及提交，底部共享的是固定底座。该图描述调度，与快权重如何求梯度是两件事。

![单卡吞吐和状态内存](assets/rw-table4.png)

图 原文 Table 4，ACL Anthology 正式 PDF 物理第 6 页。固定 4K prompt、512 解码 token 和 8 路，正表先比一致负载下的串行、三副本、阶段分组和完整版，再看突发与全部更新的压力行。

![长提示下并发与显存上限](assets/rw-fig3.png)

图 原文 Fig. 3，ACL Anthology 正式 PDF 物理第 7 页。固定 16K 提示，左图按实际占用内存比较，右图按并发数比较。标出 OOM 的点不能当成吞吐为零的实跑结果。

**数据、部署与对照。** 底座为适配过的 Qwen3-4B In-Place-TTT 检查点。串行与批服务用相同权重与 TTT 更新规则。单卡 BF16 cached decode、块长 128，4K 输入后的 512 解码 token。吞吐包括分组、等待、状态移动等，但测量从 prompt 状态准备好开始。排除的预填充成本另有单请求测量。该工作改变服务调度，无新训练集、训练步数、奖励或 loss。RULER 32K/64K 验证使用 13 项任务，每项 100 题。论文另外在单个八卡 H800 节点做了数据并行对照。头部单卡结果未单列设备型号，未披露 GPU-hours 和费用。未核实提供论文这个调度实现的代码仓库。

**结果与局限。** 一致负载下为 274.61 token/s、峰值 33.53 GiB，串行 29.51，约 32.50 GiB 的三独立副本为 79.78。只做阶段分组已经达到 226.24。全部步骤更新的压力路径仍为 174.66 token/s。在 16K 提示实验，七路 168.66 token/s、65.58 GiB，第八路 OOM。八卡数据并行从单 rank 269.55 增至 1982.69 token/s。32K 长文得分 76.41 对 76.30，64K 都是 67.72。另测了 LoRA 形状的状态兼容性与有限次状态约定检查，多节点与张量并行仍未验证。对照的是带快权重的串行与副本服务，这不意味着普通静态模型也有 9.31 倍提升。[正式论文](https://aclanthology.org/2026.emnlp-main.232/) · [Poster 日程](https://2026.emnlp.org/program/) · [底座 TTT 代码](https://github.com/ByteDance-Seed/In-Place-TTT) · [连续批处理背景](https://www.usenix.org/conference/osdi22/presentation/yu)

## 检索和去重

本期核对 ICLR 正式 Oral、Poster 和 EMNLP 主会日程，从测试时训练、长序列、计算分配及状态调度候选中选择。已收录的 Mamba-3、ParaRNN 与相关长度泛化研究排除。三篇口头报告的配套海报按同一论文查重。RW-TTT 与 In-Place TTT 的关系是服务方法与所用模型，正式论文标题、作者、问题与方法各自独立。

[清单](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-04/manifest.json) · [证据索引](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-04/assets/SOURCES.md)
