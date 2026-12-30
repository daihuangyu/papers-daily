# CCF-A/B 论文精读 · 2026-12-30

## 快速导读

**1. Learning Unmasking Policies** 研究扩散语言模型每一轮该填哪些空。填得太多容易错，填得太少又失去并行优势。作者冻结原模型，让一个小网络观察各位置的置信度、空位和进度，决定这一步填哪些位置。它用答对且省步数的轨迹获得奖励，训练完成后可以换不同的速度设置，还能试着迁移到其他底座。 [查看精读](#user-content-paper-policy)

**2. The Flexibility Trap** 发现按置信度挑字虽然灵活，却可能跳过一道题里最有分歧的关键选择。作者比较不同生成顺序在多次尝试中能找到多少正确解，然后在强化学习期间强制从左向右填字，用验证器给完整答案打分。部署时恢复并行填字，让训练时暴露的分岔和推理时的吞吐各自受益。 [查看精读](#user-content-paper-trap)

**3. WeDLM** 处理扩散模型同时预测多个位置却常要重算上下文的问题。它把已知词临时搬到前面，同时保留原句的位置信息，让普通因果注意力也能给多个空位打分。解码时优先填把握较大且靠左的空，把左端已连成一段的词写入缓存，再补入新空位，持续向前生成。 [查看精读](#user-content-paper-we)

**4. Esoteric Language Models** 试图同时获得扩散生成的并行性和逐词生成的质量。作者先按预定顺序分批填整段里的空，再逐个补完留下的空位。模型训练时同时练习这两种动作，并按生成顺序组织注意力。推理时已填内容可以缓存，也能通过改变两阶段的比例调整速度与质量。 [查看精读](#user-content-paper-eso)

**5. Causal Shortcut Learning** 让扩散模型优先学会填对解题中最能帮助后续判断的词。作者每次揭示一个标准答案里的候选词，测量它让其余空位减少了多少犹豫，选择最有帮助的那个，再重算下一轮。选出的词分布在解题过程的不同位置。微调时把它们同时遮住并要求模型恢复，其余词照常随机遮盖。 [查看精读](#user-content-paper-csl)

## 篇目与核验

| 论文 | CCF／展示 | 可核验公开日期 | 引用 |
| --- | --- | --- | ---: |
| [Learning Unmasking Policies for Diffusion Language Models](#user-content-paper-policy) | A · Oral | 2025-12-09（arXiv v1） | 61 |
| [The Flexibility Trap: Rethinking the Value of Arbitrary Order in Diffusion Language Models](#user-content-paper-trap) | A · Oral | 2026-01-21（arXiv v1） | 69 |
| [WeDLM: Reconciling Diffusion Language Models with Standard Causal Attention for Fast Inference](#user-content-paper-we) | A · Oral | 2025-12-28（arXiv v1） | 60 |
| [Esoteric Language Models: A Family of Any-Order Diffusion LLMs](#user-content-paper-eso) | A · Poster | 2025-06-02（arXiv v1） | 54 |
| [Towards Efficient Reasoning: Learning Causal Shortcuts for Diffusion Language Models](#user-content-paper-csl) | B · Poster | 2026-09-23（arXiv v1） | 1 |

共收录 4 篇 CCF-A、1 篇 CCF-B，含 3 篇 Oral、2 篇 Poster。引次为 2026-12-30 OpenAlex 快照。

见 [图源、官方排期和代码证据](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-30/assets/SOURCES.md)。

已阅读正式论文与附录，静态检查五套作者实现。实验结果来自论文，手算为本文推演。

<a name="paper-policy"></a>
<a name="user-content-paper-policy"></a>
## 1. Learning Unmasking Policies for Diffusion Language Models

ICML 2026 主会 · CCF-A · Oral。见 [PMLR 正式论文](https://proceedings.mlr.press/v306/jazbec26a.html)、[口头报告](https://icml.cc/virtual/2026/oral/71028)、[Apple 研究页](https://machinelearning.apple.com/updates/apple-at-icml-2026)和 [作者代码](https://github.com/apple-aiml-research/ml-rl-dllm)。

**问题与机制。** 一个掩码扩散模型会给所有空位预测词表分布，解码器还得决定用哪些预测。固定每步填几个字或超过阈值就填，无法表示哪些位置一起填容易冲突。这里把反复解掩码看成 MDP，冻结的扩散模型充当环境。策略从各位置的预测置信度、掩码状态与时间步读出信息，以单层 Transformer 为每个空位输出独立的填空概率。实验以 Bernoulli 为主，并考察动态 Plackett–Luce 与专家引导。采样全为零时补填一个最可能的位置，避免推理停滞。

![Policy 正式论文 Figure 2](assets/policy-fig2.png)

图 1-1。ICML PMLR 正式论文 Figure 2，PDF 物理第 4 页。顺序为冻结语言模型、置信度、一层解掩码策略、二元动作与部分填好的输出。实例仅说明动作如何改变序列。

**原文概率与奖励。** $`M_t`$ 是第 $`t`$ 步仍可填的位置，$`u_{t,k}\in\{0,1\}`$ 表示选中第 $`k`$ 位，$`s_{t,k}`$ 是策略 logit 经过 sigmoid 后的概率。对各自由位置独立抽样得到动作概率。$`n`$ 是完成用的前向次数，$`T`$ 是预算，$`r`$ 是答案正确性奖励，$`\alpha`$ 控制效率偏好。下式按论文的终止时刻体现，代码以步数从 1 开始计数，在步数比例中加 1 作下标约定。

```math
\pi_\phi(u_t)=\prod_{k\in M_t}s_{t,k}^{u_{t,k}}(1-s_{t,k})^{1-u_{t,k}},\qquad
R=r(1-n/T)^\alpha .
```

独立动作取对数后成为各项对数之和，便于用新旧策略比率构造裁剪目标。终局奖励回传到各个决策步。文中用同题组内减均值而不除标准差，固定组内基础词抽样的随机性，使奖励差主要来自填空顺序。**手算。** 两个空的选择概率是 0.8 和 0.3，只填第一个的原始概率是 0.8×0.7=0.56。若 $`T=10`$、$`\alpha=2`$，正确且用两次前向得 0.64，正确但用六次得 0.16，同题优势分别为 +0.24、−0.24。答错时乘法奖励为零。

```text
freeze the diffusion model
for each prompt: repeat rollouts while sharing token-sampling noise
    score empty slots with the small policy
    sample a subset, fill the selected tokens and advance state
    compute correctness times the speed reward
update only the policy using group-centered advantages and clipped ratios
```

**数据与算力。** 以 LLaDA-8B-Instruct、Dream-7B-Instruct 为底座，策略约 30 万参数、宽 128、2 个注意力头。主设定把 GSM8K 与 MATH 训练集混成约 15,000 题，训练一轮，组大小 8，有效批量 16，余弦学习率起点 0.00003、预热 100 步。原文使用 A100，主实验完整墙钟、训练峰值显存、总 GPU 小时和价格未找到。`train/trainer.py` 计算每步掩码动作的 log 概率，`train/reward_func.py` 区分乘法与加法；两者都可从作者代码核对。

![Policy 正式论文 Figure 4](assets/policy-fig4.png)

图 1-2。ICML PMLR 正式论文 Figure 4，PDF 物理第 5 页。LLaDA、256 token，横轴是 NFE，越少越快，纵轴为实测准确率。GSM8K 和 MATH-500 各有两幅图，块长分别为 32 和 256，颜色区分随机、高置信、Fast-dLLM 和学习策略；读点时同任务同预算优先。

**结果与局限。** 半自回归的中高 NFE 档总体接近 Fast-dLLM，完全扩散条件下相对优势更明显。附录的特定 GSM8K 低步数配置里，快速策略约 38%，Fast-dLLM 约 18%，但这个速度奖励最强的配置训练不稳。移到 Dream 后，多数策略仍接近用 Dream 训练的相应策略，最快一档的迁移则明显退化。Figure 12 在 A100 对照墙钟和 NFE，趋势相近，吞吐仍会受长短、并发和底座影响。 [基础阅读：离散扩散](https://arxiv.org/abs/2107.03006)

<a name="paper-trap"></a>
<a name="user-content-paper-trap"></a>
## 2. The Flexibility Trap: Rethinking the Value of Arbitrary Order in Diffusion Language Models

ICML 2026 主会 · CCF-A · Oral。见 [PMLR 正式论文](https://proceedings.mlr.press/v306/ni26e.html)、[口头报告](https://icml.cc/virtual/2026/oral/71086)、[项目页](https://nzl-thu.github.io/the-flexibility-trap/)、[作者代码](https://github.com/LeapLabTHU/JustGRPO)和 [ICML 获奖公告](https://blog.icml.cc/2026/07/05/announcing-the-icml-2026-awards/)。

**问题与机制。** 多次生成时，决定解法的高不确定性 token 会影响能探索到的答案。按当前置信度解掩码时，模型可以先填低不确定性的下游词。这会反过来缩小关键位置的候选范围。在 GSM8K、MATH-500、HumanEval、MBPP 上，论文比较左到右、按置信度任意顺序、随机顺序和不同块长，观察 Pass@k、解覆盖和熵变化。JustGRPO 将训练中的采样限制为左到右，部署时保持原有双向扩散结构，可以配合训练外的并行 EB sampler。

![Flexibility Trap 正式论文 Figure 1](assets/trap-fig1.png)

图 2-1。ICML PMLR 正式论文 Figure 1，PDF 物理第 1 页。红节点表示关键不确定位置。上图先决策再走分支，下图先填更有把握的下游位置，随后回填红节点。该图是机制示意，实证趋势见 Figure 3 至 7。

**原文公式与推导。** $`q`$ 是题目，$`o_{\lt k}`$ 是已填的回答前缀，$`\tilde x_k`$ 是除此之外仍遮盖的完整输入状态，$`f_{\theta,k}`$ 为第 $`k`$ 个位置的原始分数。左到右这条路径唯一，因此序列概率是按固定次序的条件概率乘积，逐词对数可用于 GRPO。$`\rho_{i,k}`$ 是新旧模型在同题同前缀给该词的概率比，奖励通过组标准化优势进入裁剪目标。

```math
\pi_\theta^{\rm AR}(\cdot\mid o_{\lt k},q)
=\mathrm{softmax}\bigl(f_{\theta,k}(\tilde x_k,q)\bigr),\qquad
\log\pi_\theta^{\rm AR}(o\mid q)=\sum_k\log\pi_\theta^{\rm AR}(o_k\mid o_{\lt k},q).
```

**手算。** 两词的条件概率为 0.5 和 0.8，给定次序的序列概率是 0.4，负对数约 0.916。若第一词的新旧概率是 0.6 和 0.5，则比率为 1.2。无序采样的结果可能由多种路径产生，0.4 无法代表所有这些路径的总概率。数学用答案正确的二元奖励，代码任务用格式分加可验证测试通过率。

```text
sample several left-to-right responses from the masked model
evaluate each response and compute group-normalized advantage
recreate observed prefix and masked suffix for sampled tokens
update with GRPO on exact probabilities of that prescribed order
deploy with entropy-bounded parallel sampling when desired
```

**数据、算力与代码。** LLaDA-8B-Instruct 全参数更新，数学用各任务训练部分，代码从 AceCoder-87K 中筛约 21K 有单测的样本，未做额外任务 SFT。16 张 H100、批量 64、每题 16 条、训练 125 步、最大生成 256，AdamW 学习率 0.000005，KL 系数 0。Figure 9 给出 GSM8K 墙钟曲线，测量设备为 16 张 H100。各任务总耗时、训练峰值显存及费用未见细目。`grpo.py` 显式重建每个位置的掩码后缀。公开单批实现使用 stop-gradient 构造比率，与原文多策略更新的抽象公式应区分，附录设每批只更新一次。

![Flexibility Trap 正式论文 Table 1](assets/trap-table1.png)

图 2-2。ICML PMLR 正式论文 Table 1，PDF 物理第 8 页。在同列看 128、256 或 512 的长度设置。多数基线数字来自各自论文，解码一步填几个字、LoRA 或全参训练等不同；统一条件须另看同页 Table 2。

**结果与边界。** 同一 256 长度、每步一个词、全参配置下 JustGRPO 在 GSM8K / MATH-500 为 89.1% / 45.1%，高于复现的 SPG 86.9% / 41.8%。HumanEval 的系统表中，带额外模块的 LLaDOU 在 256 长度为 59.1%，JustGRPO 为 49.4%。训练熵最高四分之一位置的 Fast 版本减轻了逐位置计算负担，但多样性结果和并行推理速度都依赖采样器、数据与解码长度。 [基础阅读：GRPO](https://arxiv.org/abs/2402.03300)

<a name="paper-we"></a>
<a name="user-content-paper-we"></a>
## 3. WeDLM: Reconciling Diffusion Language Models with Standard Causal Attention for Fast Inference

ICML 2026 主会 · CCF-A · Oral。见 [PMLR 正式论文](https://proceedings.mlr.press/v306/liu26av.html)、[口头报告](https://icml.cc/virtual/2026/oral/71142)和 [作者工程与权重](https://github.com/Tencent/WeDLM)。

**问题与机制。** 并行预测数量和真正提交的连续前缀长度是不同的。若开头仍有空缺，后方已知的词也不能全部固化。WeDLM 在待处理窗口内把已填位置放在掩码之前，保留原有逻辑位置供 RoPE 使用。物理上的因果顺序保证新掩码可看已知词，同时缓存中的旧前缀无须重算。每步将左端连续已填位置写进缓存，按置信度与距离再填一些空，尾部补新空位。训练使用干净记忆流加分块掩码预测流，后者只访问本块之前的干净记忆和本块的因果条件。

![WeDLM 正式论文 Figure 3](assets/we-fig3.png)

图 3-1。ICML PMLR 正式论文 Figure 3，PDF 物理第 6 页。上行整块未完成前等待。下行 A、B 可先提交，追加新空位后继续工作。例示三个前向提交六个词只说明流程。

**原文公式与手算。** $`p_i(v)`$ 是第 $`i`$ 个掩码位置对词 $`v`$ 的概率，$`H_i`$ 衡量不确定性，$`d_i`$ 是相对最左未填位置的距离，$`\lambda`$ 控制先填左边的程度。低于阈值 $`\tau`$ 才采用该位最高概率词。

```math
H_i=-\sum_v p_i(v)\log p_i(v),\qquad
\tilde H_i=H_i+\lambda d_i .
```

例如两处熵为 0.30、0.20，距离为 0、2，当 $`\lambda=0.10`$ 时调整为 0.30、0.40，阈值 0.35 下只填第一处。训练中 $`k`$ 是预测块，$`M_k`$ 是该块遮盖位置集，$`\gamma_k`$ 是抽取的掩码比例。$`\mathcal C_{k,j}`$ 是干净记忆流的前块与本块重排的物理前缀，防止读取后续答案。掩码比例小意味着抽中某词的概率低，用其倒数补偿监督频度。另在相同序列上加下一词预测损失保留自回归能力。

```math
\mathcal L_{\rm diff}=-\mathbb E\sum_k\frac{1}{\gamma_k}\sum_{j\in M_k}
        \log p_\theta(x_j\mid \mathcal C_{k,j}) .
```

```text
repeat until EOS:
    reorder filled slots before masks; preserve logical positions
    run a causal forward pass using the committed prefix
    commit the consecutive filled slots at the left edge
    fill confident masks under the distance-adjusted entropy rule
    append new empty slots to restore the window
```

**数据、算力与代码。** Qwen2.5-7B／Qwen3-8B 初始化，块长 32，继续预训练 100B token，学习率从 0.000003 衰减到 0.0000003，再用约 10K 内部指令对做 SFT。附录报告 8B 继续预训练 256 GPU、约五天、30,720 GPU 小时。精确卡型、训练步数、峰值显存绝对值和费用未找到。论文称每卡内存约为匹配因果 AR 步的 1.5 倍，这和部署缓存开销另计。官方 `wedlm_decoder.py` 与 `model_runner.py` 可对照窗口、前缀提交和服务配置。内部指令数据未完整披露。

![WeDLM 正式论文 Figure 1](assets/we-fig1.png)

图 3-2。ICML PMLR 正式论文 Figure 1，PDF 物理第 1 页。左图横轴为推理速度、纵轴为 GSM8K 准确率，比较 WeDLM、优化 AR 和扩散基线，右图为多个能力指标。正文 Table 1 的逐步质量协议与附录 Table 3 至 4 的仅解码吞吐使用不同设置。

**结果与局限。** Table 1 同基准平均为 77.53 对 Qwen3-8B 的 75.12，MATH 单项却是 64.80 对 69.60。引言另写 77.36，日报表述沿用主表 77.53。附录解码专测在批量 8 平均为 3.2 倍，低熵数学子集的 6.1 倍与 QA 子集的 1.4 倍差别很大。模型去除双流训练平均掉 7.9 点，去除辅助 AR 目标掉 2.6 点。评估高并发完整服务时还应计入预填充和队列时间。 [基础阅读：vLLM 与 PagedAttention](https://arxiv.org/abs/2309.06180)

<a name="paper-eso"></a>
<a name="user-content-paper-eso"></a>
## 4. Esoteric Language Models: A Family of Any-Order Diffusion LLMs

ICML 2026 主会 · CCF-A · Poster。见 [PMLR 正式论文](https://proceedings.mlr.press/v306/sahoo26b.html)、[会议海报](https://icml.cc/virtual/2026/poster/66382)、[项目与视频教程](https://s-sahoo.com/Eso-LMs/)及 [作者代码](https://github.com/s-sahoo/Eso-LMs)。

**问题与机制。** 双向掩码扩散可并行生成，重用旧 KV 却困难。块扩散通常只缓存已完成的前块。Eso-LMs 先按扩散时钟跨整段填入一部分词，再按原文顺序补剩余空位。训练把已知词放在掩码前，用按生成顺序的因果注意力，保留各自原始位置。推理先建立统一的填空时间表，已完成位置只读取更早完成的内容，缓存对这种顺序的条件分布有效。和 WeDLM 相比，这篇强调任意已生成位置依顺序缓存及混合目标，WeDLM 则服务于连续提交的输出前缀。

![Eso-LMs 正式论文 Figure 2](assets/eso-fig2.png)

图 4-1。ICML PMLR 正式论文 Figure 2，PDF 物理第 4 页。按橙色扩散步骤、绿色顺序步骤读。同轮的新掩码读已完成词，随后新填词进入缓存。图中位置编号可用于追踪物理执行与原始词序的区别。

**原文公式与推导。** $`x`$ 为完整文本，$`z_0`$ 为扩散结束的部分掩码序列。先按 $`p_\theta^{\rm MDM}`$ 生成 $`z_0`$，再由 $`p_\theta^{\rm AR}`$ 补齐，观测句子的似然需对可能的中间状态边缘化。$`\alpha_t=\alpha_0(1-t)`$ 为第 $`t`$ 步已知词概率。由干净词不会复掩码，向更干净的 $`s`$ 时刻前进时，增加的干净质量是 $`\alpha_s-\alpha_t`$，在原本为掩码的质量 $`1-\alpha_t`$ 上归一化。

```math
p_\theta(x)=\sum_{z_0}p_\theta^{\rm MDM}(z_0)p_\theta^{\rm AR}(x\mid z_0),\qquad
p(\text{unmask between }t\text{ and }s)=\frac{\alpha_s-\alpha_t}{1-\alpha_t}.
```

**手算。** 取 $`\alpha_0=0.5`$、$`t=0.6`$、$`s=0.4`$，已知质量分别为 0.2 和 0.3。一个空位填好的概率是 0.125。若还有八个空，此步期望填一个。损失用负对数似然变分界的两个分项，同一模型在顺序分支给剩余空位算交叉熵，在扩散分支给已遮盖位算带时间权重的交叉熵。$`\alpha_0=0`$ 与 $`\alpha_0=1`$ 分别退化到纯顺序和纯扩散。按顺序条件的似然可精确评估，混合多顺序的边缘概率仍涉及求和，论文附录还用重要性估计研究这个差距。

```text
train on text batches split between AR and masked diffusion objectives
precompute diffusion unmask groups and the residual left-to-right order
for each group: query its masks using cached completed tokens
    sample outputs; encode newly completed tokens for later cache reuse
return tokens in original sentence order
```

**数据、算力与复现。** LM1B 长 128、100 万步，OpenWebText 长 1,024、25 万步。模型 12 层、宽 768、12 头，论文未在架构段给出带词嵌入的统一总参数量，不能把后来大规模扩散模型的参数套入。AdamW、批量 512、预热 2,500 步、学习率 0.0003；混合配置一般一半批量给顺序分支。OpenWebText 单配置用 8 张 H200，纯扩散约 27 小时、混合约 37 小时，即约 216 或 296 H200 小时。全研究预训练及消融约 9,000 H200 小时，实际费用及训练峰值显存未见披露。`algo.py` 含混合损失、全序似然和采样入口。

![Eso-LMs 正式论文 Figure 4](assets/eso-fig4.png)

图 4-2。ICML PMLR 正式论文 Figure 4，PDF 物理第 8 页。横轴为每 512 样本批量的平均采样秒数，使用对数刻度，纵轴 MAUVE 越高越好。OpenWebText，比较 MDLM、BD3-LM、AR 和多个训练比例，固定 nucleus 参数并跨采样步数取前沿。

**结果与局限。** 相近时间内该混合方法在图 4 获得更好的速度质量取舍。附录长上下文单样本试验在 8,192 token、约同等最大 NFE 且关闭 nucleus 时，比无缓存 MDLM 约快 65 倍，比块扩散约快 3.2 至 3.8 倍。那组数字并非相同质量下对部署自回归系统的速度倍数。论文侧重无条件文本生成，长链推理等下游任务还需实测。 [基础阅读：掩码扩散语言模型](https://arxiv.org/abs/2406.07524)

<a name="paper-csl"></a>
<a name="user-content-paper-csl"></a>
## 5. Towards Efficient Reasoning: Learning Causal Shortcuts for Diffusion Language Models

EMNLP 2026 主会 · CCF-B · Poster。10 月 27 日 Hall H，Session 10 Poster Session F，168 号展板。见 [ACL Anthology](https://aclanthology.org/2026.emnlp-main.292/)、[官方排期](https://2026.emnlp.org/program/)及 [作者代码](https://github.com/ZJUDianJin/Causal-Shortcuts-Learning)。

**问题与机制。** 随机掩码监督平均覆盖一段解题文本，关键数字和操作符得到的学习机会未必更多。CSL 在已有标准答案中找可以降低其他位置不确定性的 token。对每个候选先试着透露真实词，再重新预测其他空位，计算熵降低的平均值。每轮只正式揭示一个，然后重算剩余候选，从而让选出的词跨过多个步骤。微调时将这些位置全部掩码，其他位置按扩散日程随机掩码。附录还训练一个打分器，在更大的数据集上近似候选排序。

![CSL 正式论文 Figure 3](assets/csl-fig3.png)

图 5-1。ACL Anthology 正式论文 Figure 3，PDF 物理第 5 页。左为只计算一次熵变化，一起选多个高分词，往往集中在同一区。右为每选一个词就重算，逐步覆盖后续位置。曲线标记对应分数变化与选中位置。

**原文公式与手算。** $`x_t`$ 是带掩码的当前状态，$`M_t`$ 是空位集合，$`x_i^0`$ 是第 $`i`$ 个位置的真实词。$`H_j(x_t)`$ 表示模型对位置 $`j`$ 的预测熵。公开真实词后再预测，同一位置的熵差可以是负的。论文把平均降熵作为 CMI 启发式，单次给定真实词的差不等于对该词所有可能值求期望的严格条件互信息，因此更适合作模型内的排序分数。

```math
s(i)=\frac{1}{|M_t|-1}\sum_{j\in M_t\setminus\{i\}}
       [H_j(x_t)-H_j(x_t\text{ with }x_i^0\text{ revealed})] .
```

例如两个其他空位的熵从 0.8、0.6 变成 0.3、0.4，此候选平均贡献 0.35。若另一个候选对它自己的比较集合贡献 0.2，先揭示前者，再重算剩余候选。训练用交叉熵。$`S`$ 是确定掩码的快捷位置，$`p_0`$ 是提示词，$`\mathbf1`$ 表示位置在当前扩散状态仍为掩码，$`t`$ 为掩码强度。权重 $`1/t`$ 随随机掩码概率下降而增加，论文也将同一权重用于确定掩码项。

```math
\mathcal L_{\rm CSL}=-\mathbb E\!\left[\frac1t
\sum_i \mathbf1[i\in S\ \mathrm{or}\ x_i^t=\mathrm{MASK}]
          \log p_\theta(x_i^0\mid p_0,x_t)\right].
```

```text
for each labeled solution: start from a fully masked answer
    score candidate positions by entropy changes under ground-truth reveal
    reveal the highest-scoring remaining token; recompute and repeat
fine-tune on forced shortcut masks plus randomly masked remaining tokens
evaluate the trained model with standard block decoding
```

**数据与算力。** 正文写 Math-CoT 和 OPC-SFT-Stage2，附录 A 将数学数据标作 Math-NoCoT-20k。按作者发布的训练入口和配置核对数据版本后再复现。主干 LLaDA-8B-Instruct 与 LLaDA-1.5 系列，原文两处分别写 LLaDA-1.5B 与 LLaDA-1.5，并在 Table 2 重复写了首组表头。报告保留原表，用正文区分两组。4 张 A100 40GB，LoRA 秩 8，学习率 0.0002，训练 4／8 轮，数学上下文 2,048、代码 1,024，统一 32 token 解码块。具体总步数、墙钟、峰值显存、GPU 小时及费用未见详细报告。`train/generate.py` 计算降熵贡献，`train/train_score_model.py` 拟合排序，`train/train.py` 执行快捷位掩码。

![CSL 正式论文 Table 2](assets/csl-table2.png)

图 5-2。ACL Anthology 正式论文 Table 2，PDF 物理第 7 页。在同一底座与长度下比 CSL、普通 SFT、DiBT、GIFT 等；Avg 为九列均值。表头第二组仍印 LLaDA-8B-Instruct，正文将其描述为 LLaDA-1.5。

**结果与局限。** 第一组从 SFT 的 54.41% 到 56.35%，原表差值栏报 +1.92 个百分点，直接用表中显示的两个均值相减为 +1.94。MATH-256 从 32.20% 到 36.40%。消融中，遮 20% 的逐步选择达到 36.40%，单步贪心为 32.80%，随机选择为 32.20%。预处理依赖模型与标准答案。减熵可能把不可靠的先验变得更自信，因而要用真实正确率验证收益。 [基础阅读：熵与互信息](https://www.inference.org.uk/mackay/itila/)
