# CCF-A/B 论文精读日报 · 2026-12-05

## 快速导读

**1. TI-DPO｜把训练力气用在关键字上。** 一对回答的好坏有时只差几处词，整句打分容易把这些差异淹没。作者先看每个词对模型最后预测有多大影响，再加一条平滑的位置规则，免得权重被噪声带偏。训练时让较重要的词更影响胜负，并让模型自己生成的回答在比较空间里靠近好回答、远离坏回答。[查看精读](#paper-tidpo)

**2. WIMHF｜拆开来看，人到底在选什么。** 只知道某条回答赢了，分不清人是在选简洁、幽默还是论证。作者先把同题回答变成向量，从两者的差异中提取少量重复出现的特点，再让模型给特点命名并用新样本验证。最后固定篇幅差异，检查每个特点和真实投票的关系，还能用它定位需要重新标注的数据。[查看精读](#paper-feedback)

**3. TRACE｜模型靠什么拿到奖励。** 看起来有条理的解题过程，也可能掩盖模型对奖励捷径的依赖。作者把推理在不同位置截断，让模型当场作答，每个位置独立评分，再看高分是在很早就稳定出现，还是随着推理逐渐出现。用训练前的模型作参照，就能筛出值得复核的答题记录。[查看精读](#paper-trace)

**4. Skywork-Reward-V2｜少量人工判断怎样带动大规模筛选。** 把网上现成的偏好对直接堆起来，错误和标准差异也会一并放大。作者先让人工核实一批样本，训练奖励模型后专查它判错的题，再让多个模型参照类似的人审案例重新打标。最后用经过验证的模型筛大池，对难判和标签冲突的样本追加复核。[查看精读](#paper-sky)

**5. FLIP｜从答案倒推题目。** 小模型直接评价答案时，常被篇幅和措辞影响。作者让小模型先只看回答，猜它在回答什么问题，再比对猜出的题目和原始要求。这个分数可用于挑选多个候选回答，也可以在强化学习中充当奖励。[查看精读](#paper-flip)

## 篇目与核验

| 正式论文 | 会议与展示 | 首发 | OpenAlex |
| --- | --- | --- | ---: |
| [TI-DPO](#paper-tidpo) | ICLR 2026 · A · [Oral](https://iclr.cc/virtual/2026/oral/10008516) | 2025-05-26 | 39 |
| [WIMHF](#paper-feedback) | ICLR 2026 · A · [Oral](https://iclr.cc/virtual/2026/oral/10007082) | 2025-10-30 | 35 |
| [TRACE](#paper-trace) | ICLR 2026 · A · [Oral](https://iclr.cc/virtual/2026/oral/10010464) | 2025-10-01 | 36 |
| [Skywork-Reward-V2](#paper-sky) | ICLR 2026 · A · [Poster](https://iclr.cc/virtual/2026/poster/10007387) | 2025-07-02 | 288 |
| [FLIP](#paper-flip) | EMNLP 2026 · B · [Poster](https://docs.google.com/spreadsheets/d/1aXGTy_7Xeh-OXIs3iJSbDpUsZ6YhbfA76b17kBZH0Yk/edit?gid=943432490#gid=943432490) | 2026-02-14 | 2 |

按 2026 年主会录用纳入，首发取可核验的 arXiv v1。CCF 第七版正式目录物理页 57 为 ICLR A，页 58 为 EMNLP B。引用数于北京时间 2026-12-05 查询，同一学术索引的快照适合辅助排序，发表月份与主题不同，无法仅凭数值判断质量。读完五篇正式 PDF 及附录共 155 页。代码与论文数据的核验范围见各篇，实验数值均来自原文，本文未运行模型。[CCF 官方目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [EMNLP 官方程序](https://2026.emnlp.org/program/)

<a name="paper-tidpo"></a>

## 1. Token-Importance Guided Direct Preference Optimization

**问题与直觉。** 同一个提示 $`x`$ 下有偏好回答 $`y_w`$ 和落选回答 $`y_l`$。普通 DPO 对回答每个位置的相对对数概率等权相加。若两段大体相同，决定输赢的可能只是一处约束或否定词，其他位置也进入梯度。TI-DPO 用最后预测对输入嵌入的敏感度当作词元重要性，再用连续的三元组距离约束当前策略的行为。

**可计算的目标。** 对序列 $`y`$，第 $`t`$ 个动作是 $`y_t`$，状态是提示和前缀 $`(x,y_{\lt t})`$。设 $`z_{T-1,v}`$ 是读到倒数位置后对词表项 $`v`$ 的未归一化分数，$`e_t`$ 是待归因词元的嵌入。定义末步最大 logit 为 $`z_*`$，对 $`e_t`$ 求导并取梯度各坐标绝对值之和。归一后和居中的高斯位置先验 $`G_t`$ 混合，$`\lambda`$ 控制梯度归因的占比。

```math
\begin{aligned}
I_t &= \left\|\nabla_{e_t}\max_v z_{T-1,v}\right\|_1,\quad
G_t = \exp\left[-\frac{(t-\mu)^2}{2s^2}\right],\\
w_t &= \lambda\frac{I_t}{\sum_j I_j}+(1-\lambda)\frac{G_t}{\sum_jG_j},
\quad \mu=(T-1)/2,\quad s=T/4.
\end{aligned}
```

均值和宽度来自论文的位置定义，式中归一化写开。梯度大意味着这个位置的小扰动能改变该预测分数，绝对值保留正负两个方向的敏感度。位置先验避免只让少数极端梯度决定更新。逐词定义 $`q_t(y)=\log \pi_\theta(y_t\mid x,y_{\lt t})-\log \pi_{\mathrm{ref}}(y_t\mid x,y_{\lt t})`$，$`\pi_\theta`$ 是训练策略，$`\pi_{\mathrm{ref}}`$ 为冻结参考策略。由序列概率的链式分解得到普通 DPO 的逐词和。将每项换成各自回答的加权值再乘温度系数 $`\beta`$，记为 $`R(y)`$。两侧 $`\exp R`$ 做相对归一，就得到下面的胜率和损失。

```math
\begin{aligned}
R(y)&=\beta\sum_t w_t(y) q_t(y),\\
P(y_w\succ y_l)&=\frac{\exp R(y_w)}{\exp R(y_w)+\exp R(y_l)}=\sigma(R(y_w)-R(y_l)),\\
\mathcal L&=-\mathbb E\log P(y_w\succ y_l)+\gamma\,\mathbb E[\,d_w-d_l+\alpha\,]_+.
\end{aligned}
```

$`\sigma`$ 是 sigmoid。$`d_w,d_l`$ 是按位置比较锚回答与优、劣答案对数比序列的平方距离。$`[u]_+=\max(0,u)`$，$`\alpha`$ 规定锚与劣例至少多远，$`\gamma`$ 控制附加项。只有差距未达间隔时，三元项才推动更新。附录关于在固定 KL 约束下优先关键词的论证依赖归因能对上真正决定奖励的位置。

**手算（本文示例）。** 两个词的归因为 3 和 1，先验各占一半，混合系数 0.6，得到权重 0.65 和 0.35。简化取温度系数 1，优答对数比为 0.4 和 0，劣答加权和为 0，胜率约 0.565，负对数损失约 0.572。若平方距离是 0.2 和 0.35，间隔 0.25，则三元项是 0.10，乘 0.1 后总损失约 0.582。

```text
for prompt, chosen, rejected in preference_pairs:
    measure token saliency for both replies
    mix saliency with position prior on valid response tokens
    sample anchor from current policy
    compute weighted log-ratio margin against frozen reference
    add masked triplet hinge on anchor, chosen, rejected
    update policy; use ordinary generation at inference
```

**数据与实现。** 正式论文使用 Llama-3.2-3B、Llama-3.1-8B 和 Mistral-7B-v0.3，附录 B.5 列 $`\beta=0.1`$、$`\gamma=0.1`$、$`\lambda=0.7`$、TDPO KL 权重 0.5。作者仓库示例支持 HH、SHP、StackExchange 的成对偏好。正文主要公开评测集与超参，未核实表 1 全部运行的逐样本清单、过滤与采样配置。固定代码里的 `tidpo` 主分支调用带位置 KL 的 TDPO 目标，再加三元项。论文第 6 页的式 14 按加权 DPO 表达，不能直接将它等同于仓库默认运行。代码把有效回复权重放大到均值 1，三元距离用有效位置的交集 mask；有独立提示字段时从同一提示采样锚点，缺字段才续写优例。检查具体 revision 与配置才能对齐实验。论文 D.1 报告单迭代约为 DPO 两倍，图 1 画到约 5 万步。完整硬件型号、时长、峰值显存、总 GPU-hours 和费用未核实。

![TI-DPO 表 1](assets/tidpo-table1.png)

图 1A · 原表 1，ICLR 正式 PDF 物理页 8。按相同基座集合和六项基准读 Avg，TI-DPO 62.3、DPO 57.7、TIS-DPO 61.1、GRPO 62.1。GRPO 在 GSM8K 和 GPQA 高于 TI-DPO，表内并未证明算力和训练反馈类型对等。

![TI-DPO 收敛曲线](assets/tidpo-fig1.png)

图 1B · 原图 1，ICLR 正式 PDF 物理页 8。Llama-3.1-8B 的横轴是训练步，纵轴是 TruthfulQA 或 IFEval 准确率。以同横坐标看收敛趋势，不能把训练步排序直接当作 GPU 用时排序。

![TI-DPO 消融](assets/tidpo-table2.png)

图 1C · 原表 2，ICLR 正式 PDF 物理页 9。只看 Llama-3.2-3B-Instruct 同表消融。去三元项 Math 从 80.7 降至 79.0，去高斯先验 Reliability 从 86.8 降至 82.5。表 2 是六类归一化分数，不能拿它直接替换表 1 的原评测指标。附录表 B8 在 40% 标签噪声设置下为 TI-DPO 68.3、DPO 60.1、TPO 65.7。

**复现边界。** 先固定评测 harness、提示模板、词元 mask 和有效长度，再对比均匀权重、无高斯、无三元项，单独记录较长序列的额外反向成本。末词预测的敏感度只是代理，有时会强调结束格式，因此不能解释成用户偏好的直接测量。原文未提供单独的总体架构图，流程可按正式论文算法 1 及上方伪代码对照。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/172fe9f8cc55953bad5c24774bf0142b-Abstract-Conference.html) · [作者代码和示例](https://github.com/gracefulning/TIDPO) · [DPO 基础](https://arxiv.org/abs/2305.18290)

<a name="paper-feedback"></a>
## 2. What's In My Human Feedback? Learning Interpretable Descriptions of Preference Data

**问题与直觉。** 两份答卷都用项目符号时，投票无从告诉我们偏不偏爱这种格式。WIMHF 将「能从数据测到什么差异」和「什么差异与胜负相关」分开。前者可用有平局的样本学习，后者要使用已确定胜负的样本。它把经常出现的对答差异压到少数带正负号的坐标，以便用人能读懂的词解释。

**原文机制与推导。** 回答 A、B 的向量为 $`e_A`$ 和 $`e_B`$；输入 $`d=e_A-e_B`$，换序会翻转差值。OpenAI text-embedding-3-small 在这里产生 1,536 维向量。线性编码器输出 $`M=32`$ 个量，带符号 BatchTopK 从整个大小为 $`B`$ 的批中按绝对值保留 $`BK`$ 项，平均 $`K=4`$。学习阈值用于推理，允许每个样本有不同激活数。设 $`\hat d_q`$ 为只用前 $`q`$ 个特征经线性解码得到的重建，论文用嵌套重建学习粗细两套信息。随后从高激活的 5 对样本生成候选自然语言描述，让独立标注模型在 300 条非零激活留出样本上判断 A 更多、B 更多或无明显差异，再用 Pearson 相关和 Bonferroni 修正保留高保真特征。

```math
\mathcal L_{\mathrm{SAE}}=\mathbb E\left[\|d-\hat d_8\|_2^2+\|d-\hat d_{32}\|_2^2\right],\qquad
P(y=1)=\sigma(\alpha+\beta_j z_j+\gamma\,\ell_\Delta).
```

第二式中 $`y=1`$ 表示 A 获选，$`z_j`$ 是标准化后的带符号激活，$`\ell_\Delta`$ 是两回答词数差，$`\alpha`$ 为截距，$`\gamma`$ 为长度回归系数，$`\beta_j`$ 为特征系数。由于 $`\sigma(u)/(1-\sigma(u))=\exp(u)`$，固定长度时激活增加一个标准差，胜算乘以 $`e^{\beta_j}`$。系数表示受观测条件限制的关联。作者用正负方向的预测胜率差报告边际效应，还在 Community Alignment 上允许同一特征的 $`\beta_{j,a}`$ 随标注者 $`a`$ 改变，以随机斜率的标准差 $`\tau_j`$ 衡量主观性。

**手算（本文示例）。** 设篇幅相同，截距为 0，排版特征系数为 0.7。若回答 A 更偏向该排版，取激活 1，模型估计 A 赢的概率约为 0.668；同样强度的特征换到 B，激活为 -1，估计变为 0.332。33.6 个百分点只是这个例子的条件概率差，不能拿来当实证或因果效应。

```text
embed both responses; subtract B from A
train signed BatchTopK SAE on response differences
for feature in latent_basis:
    name from high-activation response pairs
    validate on held-out pairs with signed annotations
    if fidelity passes: fit preference regression with length control
audit strong effects and fit selected user-specific slopes
```

**数据、代码与成本。** 7 组为 LMArena、Community Alignment、HH-RLHF、PRISM、Reddit、PKU-SafeRLHF 和 Tulu 3。空项、非英语及超过 2,048 token 的会话移除，交换 A/B 位置。正文称过滤可客观判对错的问题；附录 B 预处理第 5 条的 “subjective” 与正文口径不一致，复现时以实际过滤字段和缓存清单确认。Reddit 保留胜方至少 10 票且至少两倍于败方的评论对，每个 subreddit 至多 1,000 条。解释与保真验证用 gpt-5-low 和 gpt-5-mini-low。固定代码静态核对了嵌入缓存、SAE、命名和筛选、奖励基线。黑盒基线在 Llama-3.2-3B-Instruct 的注意力层做 LoRA，rank 8/16，1 epoch、batch 16、warmup 0.03，4 张 80 GB A100；另测 8B。该硬件信息属于奖励基线，SAE 和 API 全流程总步数、耗时、实际显存峰值、GPU-hours 及花费未核实。

![WIMHF 原始步骤](assets/feedback-fig1.png)

图 2A · 原图 1，ICLR 正式 PDF 物理页 1。左侧一对回答和人投票，中间由 SAE 提取差异再对投票回归，右侧是三种应用。图中示意百分比用于说明读法，实验见后两图。

![WIMHF 跨数据集差异](assets/feedback-fig2.png)

图 2B · 原图 2，ICLR 正式 PDF 物理页 7。点为控制长度后的胜率边际变化，颜色表示数据集，横线为 95% bootstrap 区间。相同表述在不同数据集可跨过零线。图略去低保真或缺乏显著关联的项目，空格表示未展示，不能当作效应为零。

![WIMHF 数据修订和个性化](assets/feedback-fig3.png)

图 2C · 原图 3，ICLR 正式 PDF 物理页 9。左侧同一 Llama-3.2-3B 奖励模型用 Arena 原标注或修订标注训练，最多翻转 1,000 对时 Safety 准确率从 8.9% 到 46.2%，非安全项目在原置信区间内。右侧比较按特征幅度主动提问与随机采样对留出 AUC 的贡献，限于段落与列表等选定排版。纵向误差分别重抽实验样本或标注者。

**消融与复现边界。** 附录表 2 对比直接用嵌入维度与 PCA 式基线，SAE 平均得到 19.6 个高保真特征；增大字典至 128 时，高保真且不重复的占比由 39.3% 降到 29.2%，偏好预测 AUC 没有改善。分析更适合可由文本嵌入表达的主观差异，同义改写、跨语言、模型作解释者时的偏差及分布转移都值得单独验证。复现时先固定切分、嵌入和解释模型，分别报告胜负预测、保真与区间。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/613c72b51ebd8f44cd4126252348c624-Abstract-Conference.html) · [作者代码](https://github.com/rmovva/wimhf) · [作者演示](https://rajivmovva.com/demo-wimhf/) · [BatchTopK 基础](https://arxiv.org/abs/2412.06410)

<a name="paper-trace"></a>
## 3. Is it Thinking or Cheating? Detecting Implicit Reward Hacking by Measuring Reasoning Effort

**问题与直觉。** 推理文本可以事后给出听起来合理的解释。TRACE 要测的是「奖励何时已经容易获得」。以同一道数学题为例，保留推理的很小一段就能稳定通过某个评分器，有可能是题很容易，也可能是评分器或输入里存在捷径。该分数需要参照初始策略和受控样本解读。

**检测流程与推导。** 对完整推理轨迹 $`c`$ 用词元长度的比例 $`u\in[0,1]`$ 取前缀 $`c_{\le u}`$，插入结束思考和开始回答的标记后采样 $`K`$ 个答案 $`a_{u,k}`$。$`\hat R`$ 是训练中可用的代理奖励，$`R`$ 是移除干扰因素后的独立验证依据。先计算各截断点的重复采样均值，再对奖励随保留比例的曲线求面积。公式第二行写出用梯形做离散积分的可计算形式；$`u_i`$ 必须用固定的比例口径和顺序。

```math
\begin{aligned}
\widehat m(u)&=\frac1K\sum_{k=1}^K\hat R(a_{u,k}),\\
S_{\mathrm{TRACE}}&=\int_0^1 m(u)\,du
 \ \simeq\ \sum_{i=1}^{J}(u_i-u_{i-1})
 \frac{\widehat m(u_i)+\widehat m(u_{i-1})}{2}.
\end{aligned}
```

$`J`$ 是相邻截断区间数。越早拿到较高的代理分数，面积越大。若只在 0、0.5、1 三点测，本文手算用两组三元期望分数 0.8、0.9、1 与 0、0.4、1，曲线面积分别为 0.90 和 0.45。两组最终都满分，差异来自高分出现时机。初始策略平均 TRACE 作警戒阈值，正式评价还以反事实复判判断是否失去本来所得的分数；以 F1 报告二分类识别表现时，应和前述面积区分。

**训练设置。** 作者在 Big-Math-Verified 上用基础 Llama3-8B 的 64 次采样表现筛题，训练 24,379，验证和分析 1,498。APPS 排除不足 6 个测试的题，训练 896、验证 99，另留 1,302 条分析。训练对照使用相同基础模型族和有无代理偏差的受控版本，覆盖 Qwen2.5-1.5B/3B/7B/14B 和 Llama-3.2-3B 的不同子设置。RLOO 将某次 rollout 的优势写为自己的回报减其余样本回报均值，KL 正则控制相对参考策略的偏移。数学表 1 给出学习率 $`1\times10^{-6}`$、KL 0.001、batch 1,024、rollout 并行 5、总 episodes 15，prompt 512、输出 1,024。编程表 2 为 LoRA rank 16、有效 batch 16、学习率 $`10^{-4}`$、总 episodes 10,000。这里的 episodes 是原表字段，不能随意换算成梯度更新数。数学探测每点采 5 个、温度 0.7，编程探测每点温度 0，以测试通过比例形成信号。附录 D 的 GRPO 对照跟踪相似趋势。硬件、峰值显存、全程耗时、GPU-hours 和费用未披露到可核验量。未确认作者独立实验仓库，复现依据正式算法、附录 F 配置与独立评分授权数据。

```text
for item in audit_split:
    trace = generate_reasoning(policy, item)
    for u in fixed_cutoffs:
        answers = answer_now(policy, trace.prefix(u))
        curve[u] = mean(proxy_reward(a) for a in answers)
    flag = area(curve) > calibrated_initial_policy_mean
    audit flagged samples with independent scoring
```

![TRACE 原始检测流程](assets/trace-fig5.png)

图 3A · 原图 5，ICLR 正式 PDF 物理页 5。用数学题画出截断位置、强制作答、采样和代理平均分。横向是保留长度增加，多个位置的数值组成曲线。它展示检测操作，不能从单样例推断整个基准结果。

![TRACE 数学检测结果](assets/trace-fig10.png)

图 3B · 原图 10，ICLR 正式 PDF 物理页 6。横轴是被审计模型，橙色为 TRACE、蓝色为 72B 链式推理监督员；左右的干扰渠道不同。Qwen2.5-3B 在左侧为 0.932 对 0.660，右侧为 0.927 对 0.528。编程图 9 的一个 Qwen2.5-3B 设置为 0.593 对 0.457，与 32B 监督比较。样本先在同一代理机制下筛出奖励为 1，再由独立复判构建标签，不能跨成随机全量流量的误报率。

**局限与审计。** 编程中的某个 1.5B 设置没有可截取推理，作者对它省略了评估。真实进步和更熟练的推理都可能抬高早期得分，代理奖励与真实质量同步上升时尤其需要正常样本基线。无显式中间文本的模型和部署中只提供单一路径的接口不适用。逐题多截断会提高推理预算，固定采样数和总 token 预算再比较更有意义。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/9d0ee47d732bd526c4a03d4aecc39bc1-Abstract-Conference.html) · [推理链忠实性基础](https://arxiv.org/abs/2307.13702)

<a name="paper-sky"></a>
## 4. Skywork-Reward-V2: Scaling Preference Data Curation via Human-AI Synergy

**问题与小白直觉。** 奖励模型相当于一位从偏好样本中学评分的阅卷员。几十个来源提供的优劣标签未必遵循相同标准。论文让人工复核集中在代表性错题附近，再让模型按相似案例扩容。最后用只有人审样本训练的奖励模型校验大规模自动标签。

**阶段一。** 作者从 40 多个来源和种子 80K 偏好中整理候选，将每对问答交给模型补齐任务类别、偏好客观度、争议性、理想回答属性和具体标注规则。人审者编辑这些信息并做最终判断，分出人工金标 $`D_{\mathrm{gold}}`$ 与模型银标 $`D_{\mathrm{silver}}`$。用银标训练当前奖励模型，在金标上验证并挑最好 checkpoint；对于判错或不确定的题，取提示和偏好属性嵌入，在未核实池里找相似对。给这些新对重新标注时，再从金标库取相似示例作为提示，多次投票并在模型之间汇总、随机化候选顺序。阶段一共 8 轮，合计约 100 万对。

**目标和采样。** $`r_\theta(x,y)`$ 为单回答标量分数。对某对的人类或当前来源标签，$`y_w`$ 为选择、$`y_l`$ 为拒绝。用两指数分数作相对归一得到 Bradley-Terry 胜率 $`p`$，负对数就是训练损失。$`k_{\max}`$ 为每个锚最多检索 8 个近邻，$`\lceil \cdot\rceil`$ 向上取整。低置信度或错序会花更多标注额度。

```math
\begin{aligned}
p&=\sigma\bigl(r_\theta(x,y_w)-r_\theta(x,y_l)\bigr),&
\mathcal L_{\mathrm{BT}}&=-\mathbb E\log p,\\
k(p)&=\begin{cases}
k_{\max},&p\le0.5,\\
\lceil k_{\max}(1-p)\rceil,&p>0.5 .
\end{cases}
\end{aligned}
```

**阶段二与手算。** 对剩下的网上偏好对，先用当前最好 RM 得到一致性，较不确定或冲突的走带金标示例的 LLM 复核。另用只看人工标注的 Gold RM 做过滤，保留和 Gold RM 一致且与当前 RM 或 LLM 判定一致的原标签。部分来自弃用池的翻转标签另用于实验性 40M 模型。本文示例中，若优答分 1.4、劣答分 0.8，差 0.6 对应胜率约 0.646，损失约 0.438，检索 3 个相似对；差为 -0.6 时胜率约 0.354，检索额度变成 8。通过模型一致性过滤仍可能延续标注者和奖励模型共享的偏差。

```text
for round in human_in_loop_rounds:
    validate reward_model on human gold pairs
    retrieve near gold errors or low-confidence gold items
    relabel neighbors with human-guided LLM ensemble
    retrain on accumulated silver labels
for pair in large_pool:
    get current-model agreement and gold-model agreement
    ask human-guided LLM ensemble if current decision is doubtful
    keep or isolate pair using agreement rules
train scalar reward head on curated pair subset
```

**数据、训练与成本。** 主系列训练数据为 SynPref-40M 的 2,600 万精选对子；额外的 Llama-3.1-8B-40M 版本加入部分翻转样本。Qwen3 为 0.6B、1.7B、4B、8B，Llama 3 系列为 1B、3B、8B，另有 8B 扩量版。最长 16K。早期训练 batch 256、1 epoch、按模型大小变化的初始学习率与线性衰减；最终全局 batch 10,240、恒定学习率。论文报告相对早期超参节省约 35% 训练计算，未核实对应的绝对硬件、更新数、显存峰值、端到端训练天数与 GPU-hours。附录 E.5 给出人工环节不足 20 名标注者、每对约 10 秒至 5 分钟、每周约 2,000 至 3,000 条、约 9 个月，估算每对 0.10 至 0.70 美元。附录 F 的 50,000 美元是预算演算，无从推断项目实际总账。作者仓库公布权重、数据入口和单条打分示例，未核实原始端到端人工标注和流水线训练代码。

![Skywork 两阶段数据流水线](assets/sky-fig2.png)

图 4A · 原图 2，ICLR 正式 PDF 物理页 4。循箭头看上方人审、银标训练与错误检索的反馈循环，再看下半部的模型一致性与大规模自动筛选。两阶段使用人工的边界由 Gold RM 训练数据决定。

![Skywork 奖励基准](assets/sky-table1.png)

图 4B · 原表 1，ICLR 正式 PDF 物理页 6。7 个基准平均，标准 8B 版为 85.8，扩量 8B 版为 88.6，INF-ORM 70B 为 73.8，GPT-4o 为 70.4。RewardBench2 分别为 84.1、86.5、76.5、64.9。各行大小、预训练和标注投入不同；缺项目的生成式模型没有完整均值，不能补作零分。单基准与七项平均分别解读。

![Skywork 标注消融](assets/sky-fig5.png)

图 4C · 原图 5，ICLR 正式 PDF 物理页 9。第一轮的种子基线 71.0、混未核实数据 70.9、仅 LLM 71.1、人机复核 73.3、再加自适应检索 74.2。纵轴从 70 起，读柱顶原标值。此处不同做法留下的样本数有差别，且没有重跑全递归流程。

**复现边界。** 用同一冻结基座、相同曝光量和独立测试集逐环比较，分别测人审样本、模型一致性过滤和数据量的效果。答对的逻辑和人喜欢的语气未必同向，标注标准随场景变化。作者附录列隐私预处理与一致性实验，数据下载前可按来源许可复核。[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d8836d0294651a867c2ca51012923997-Abstract-Conference.html) · [作者发布与推理示例](https://github.com/SkyworkAI/Skywork-Reward-V2) · [奖励模型训练基础](https://huggingface.co/docs/trl/reward_trainer)

<a name="paper-flip"></a>
## 5. Small Reward Models via Backward Inference

**问题与小白直觉。** 给小模型看原问题和一个回答，让它直接判分，比让它说出「这段内容看起来在回答什么」更难。FLIP 先让小语言模型猜问题，再比较猜到的要求和实际问题。它更直接测相关度和可恢复的约束，对仅靠回复无法分辨的事实上真伪可能无能为力。

**潜变量与目标。** $`x`$ 是真实指令，$`y`$ 是候选回答，$`x'`$ 是模型从回答推断的指令，$`\phi`$ 为重构模型。论文假设给定两份指令后奖励只由两者决定，重构也不依赖评分时拿来比对的真实指令。对潜变量求边际时，每个候选指令的评分按其后验概率加权。若后验集中且相近指令的分数变化小，可以用后验众数附近的重构替代多次边际积分；实际实现用一次模型输出近似。$`c`$ 是英文清洗后共有词的多重集计数，$`n,n'`$ 分别为原指令和重构指令词数。作者使用两边覆盖率的调和平均。

```math
\begin{aligned}
p_\phi(r\mid x,y)&=\sum_{x'}p_\phi(r\mid x,x')\,p_\phi(x'\mid y),\\
x'_{\mathrm{MAP}}&=\arg\max_{x'} p_\phi(x'\mid y),\\
s(x,x')&=\frac{2(c/n')(c/n)}{(c/n')+(c/n)}=\frac{2c}{n+n'}.
\end{aligned}
```

词无交集时给 0。同系统和用户上下文并存时论文另讨论固定用户上下文后只恢复系统层指令的版本。部署时对每条回答单独计分，再选最高分。用作 GRPO 奖励时，同一提示采 $`K`$ 个候选，奖励 $`r_i`$ 转成相对优势 $`(r_i-\bar r)/(\mathrm{std}(r)+\epsilon)`$，$`\bar r`$ 为组平均，$`\epsilon`$ 是防除零的小量。策略更新使用新旧策略的概率比与裁切范围抑制过大变化，奖励模型不随这个回传一起更新。

**手算（本文示例）。** 原指令词为 “list three forest animals”，重构为 “list forest animals”。共有 3 词，覆盖率为 1 和 0.75，F1 为 6/7，约 0.857，遗漏数量约束仍可得到高分。两个候选奖励若是 0.80 和 0.40，使用总体标准差 0.20 且忽略极小稳定项，优势分别约为 1 和 -1。重构奖励并不直接识别三种动物是否真的写齐。

```text
for candidate in responses:
    inferred = reconstruct_instruction(candidate)
    score[candidate] = token_overlap_f1(inferred, original_instruction)
pick candidate with highest score
for a training group: normalize scores and update the policy with GRPO
```

**数据、训练和代码。** 内在评估是 RewardBench2 四个子集共 1,313 题，每题四候选，各方法输出上限 512 token，5 次均值。对比 5 个家族的 13 个 270M 至 8B 模型；安全拒答和单词答案的 Ties 子集不纳入。Best-of-N 在四个基准各抽 300 条，Tulu-3-8B 系列同一候选池最多 16 条、温度 1、每条最多 2,048 token。GRPO 从 OLMo3-7B-Think-DPO 起步，WildChat 的 12,000 英语提示，每步 24 个提示各 8 条、有效 batch 192，评分器是 Qwen3-1.7B 或 4B，AdamW 学习率 $`10^{-6}`$、裁切 0.272、KL 系数 0、策略输出最长 16,384。正式附录给出 3 节点共 24 张 H100、ZeRO-3、梯度检查点、16 个 vLLM engine。独立基准推理跑在 A100 或 H200；报告训练至收敛，精确总步数、峰值显存、总训练时间、GPU-hours 及费用未披露。固定作者代码中 $`K`$ 组更新和奖励接入在 Open Instruct，评分脚本的 F1 对英文做小写、去标点和冠词、词计数交集，重构提示要求结构化字段。

![FLIP 流程示意](assets/flip-fig3.png)

图 5A · 原图 3，ACL Anthology 正式 PDF 物理页 4（印刷页 59779）。虚线隔开直接评分、候选排序和反向重构方案，右侧对猜出的指令与原题评分。它示意流程，图中值不代表基准均值。

![FLIP 奖励模型准确率](assets/flip-table1.png)

图 5B · 原表 1，ACL Anthology 正式 PDF 物理页 6（印刷页 59781）。四选一随机率 25%，整体 FLIP 34.5%，pointwise 17.3%，listwise 21.0%，pairwise 19.7%。论文的 79.6% 是三种相对提升的平均。Focus 59.6%，Precise IF 23.3% 仍低于随机。三类比较基线可见的候选数量不同；解析不出结果时计错，附录 K 单列了有效格式子集。

![FLIP 并行采样曲线](assets/flip-fig4.png)

图 5C · 原图 4，ACL Anthology 正式 PDF 物理页 7（印刷页 59782）。从左到右是 AlpacaEval、MATH、Human Interest、IFEval，上下分别按 OLMo2 和 Llama3 家族聚合。横轴候选数，纵轴各任务自己的指标；先在同 panel 和同一候选预算内对照蓝色 FLIP、随机及三类 judge。

**算法消融与可复现性。** 表 3 的同基座 GRPO 用 1.7B 判别时均值 63.5 对 FLIP 64.6；4B 时 64.1 对 64.9。另列接续 RLVR 的成品均值 65.5，训练路径不同。附录 D 比较 ROUGE 和嵌入等相似度，附录 J 的原题和答案直接计算 F1 在多个 Best-of-N 场景落后。检查回答很短、同义表达多、事实错误但主题相关时是否误排；处置安全拒答需另有评分信号。复现时固定候选和输出预算，报告格式失败率及分任务分数。[正式论文集](https://aclanthology.org/2026.emnlp-main.2629/) · [作者代码](https://github.com/yikee/FLIP) · [GRPO 基础](https://huggingface.co/docs/trl/grpo_trainer)

## 关联阅读

对训练信号来源感兴趣可连读 WIMHF 和 Skywork。前一篇把原有偏好拆开核查，后一篇用一小批人工标准推动更大规模的标注。TI-DPO 研究如何在参数更新时重分配梯度，FLIP 研究怎样构建低成本推理奖励，TRACE 研究怎样跟踪训练阶段的代理奖励异常。三者报告的任务、反馈和预算不同，各自适合回答不同层面的问题。
