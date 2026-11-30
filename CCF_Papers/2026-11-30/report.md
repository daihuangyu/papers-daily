# CCF 论文图文精读 · 2026-11-30

## 快速导读

**1. Train-before-Test**　两个都测问答的榜单，常常连谁排在谁前面都看法不同。作者让每个模型先用同一份任务训练集练习，再用验证集挑出表现最好的版本，最后去做没见过的测试题。然后把各任务的名次放在一起，看这种公平练习后的排名是否更一致。[查看精读](#paper-harmony)

**2. Multiplayer Nash Preference Optimization**　同一个回答，换对手、换评委，胜负都可能变。作者先采样候选并判定胜负，再把多个旧模型对这组回答的偏好作为参照，训练新模型做出更合适的选择。另一种版本让不同对手搭配不同评委，保留反馈的多样性。[查看精读](#paper-mnpo)

**3. P-GenRM**　同一个人可以喜欢简短的事实回答，也喜欢详尽的音乐推荐，固定标签解释不了这种变化。评委先从过往选择读出这个场景里的偏好，据此写评分细则并给候选打分。历史少或有噪声时，它并行生成几套个人细则，再参考同类用户的打分。[查看精读](#paper-pgen)

**4. RM-R1**　给两个回答判优劣时，直接打分容易被措辞或格式带偏。作者先用老师写出的判断过程训练评委。随后要求它对聊天题先列评分标准，对数学和代码题先自己解题，再逐项比较，并用能核对的胜负训练它。[查看精读](#paper-rmr)

**5. CE-PO**　只奖励答对，模型可能学会猜答案，或用很长的解释迎合奖励。作者检查题目、解释、答案之间的连接，打乱文本来估计哪些影响只是长度或格式带来的，再把剩下的信号与正确性合成训练奖励。[查看精读](#paper-cepo)

## 篇目与核验

| 论文 | 2026 主会 | CCF | 展示 | 首次公开 | OpenAlex 引用 |
| --- | --- | --- | --- | --- | ---: |
| [Train-before-Test](#paper-harmony) | ICLR | A | Oral | 2025-07-07 | 12 |
| [MNPO](#paper-mnpo) | ICLR | A | Oral | 2025-09-27 | 8 |
| [P-GenRM](#paper-pgen) | ICLR | A | Oral | 2026-02-12 | 8 |
| [RM-R1](#paper-rmr) | ICLR | A | Poster | 2025-05-05 | 232 |
| [CE-PO](#paper-cepo) | EMNLP | B | Poster | 2025-09-27 | 4 |

CCF 等级按 2026 年正式目录第 57、58 物理页核验。ICLR 录用依据论文集，展示形式依据官方活动清单。EMNLP 录用依据 ACL Anthology 主会论文集，展示查官方日程 786-MAIN、F 场、169 号板。OpenAlex 是北京时间 11 月 30 日查询快照。CE-PO 会议 DOI 独立记录为 0，表内为同工作预印本记录 4，两者保留各自值。[CCF 官方目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml) · [ICLR Oral](https://iclr.cc/virtual/2026/events/oral) · [ICLR Poster](https://iclr.cc/virtual/2026/events/poster) · [EMNLP 日程](https://2026.emnlp.org/program/) · [核验清单](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-11-30/manifest.json)

正文和图注逐篇注明使用的完整 PDF 版本。原图是原 PDF 裁切。数值例子为本文推演。实现信息来自作者公开代码的静态核对，实验指标为论文报告值。

<a name="paper-harmony"></a>
## 1. Train-before-Test Harmonizes Language Model Rankings

**小白直觉与问题。** 两位学生分别熟悉填空和选择题，直接上场时会被题型拉开，练过同样的公开样题后，比较的是同一条件下的适应能力。在 LLM 中，原始榜单还叠加指令模板、预训练覆盖和答题格式。论文用 train-before-test 比较在给定数据量、优化器和调参预算下可达到的成绩，并保留直接评测作为部署能力基线。

**协议与数据。** 对同一任务用统一 train/validation/test。无验证集时随机划出训练集的 20%；训练、验证、测试上限分别为 50,000、1,000、10,000。24 个任务跨语言理解、常识、问答、理科、数学、医学。多数为选项似然，NQ-Open 和 GSM8K 采用生成，避免把全部测试都改成选择题。61 个 base / instruct 检查点来自 Llama、Qwen、Gemma、GPT-2、Pythia、Yi，约 70M 到 14B。每个模型任务组合单独训练，以验证分选 checkpoint，最后仅在该组合的测试集评估。主要报告准确率；论文还检查采用不同 tie 处理后的排名稳健性。

```math
\begin{aligned}
\mathcal L(\phi)&=-\sum_{(x,y)\in D_{\rm train}}\sum_{t=1}^{|y|}
 \log p_{\theta,\phi}(y_t\mid x,y_{\lt t}),\\
\phi^\star&=\arg\max_{\phi\in\mathcal C} A_{\rm val}(\phi),\\
\tau_a&=\frac{C-D}{\binom{M}{2}}\quad\text{(no ties)}.
\end{aligned}
```

第一式是本文对任务 SFT 的记号化表达。$`\theta`$ 是原权重，$`\phi`$ 是 LoRA 参数，$`x`$ 是题目，$`y_t`$ 是参考答案第 $`t`$ 个 token，$`y_{\lt t}`$ 是先前答案 token。序列概率依链式法则分解，取对数变和，取负才可最小化。$`\mathcal C`$ 为不同学习率与训练进度的候选，$`A_{\rm val}`$ 是验证集任务分数。对两份榜单，$`M`$ 为模型数，$`C`$ 和 $`D`$ 分别数两榜单中同序与逆序的模型对。无并列时每对记正一或负一，平均即上式；遇并列要采用报告明确的 tie 规则，论文附录另报 tau-b。

**手算。** 把 A、B、C 排成 A>B>C 和 B>A>C 时，AB 逆序，其余两对同序，得到 $`(2-1)/3=1/3`$。若两次训练后排序都为 A>B>C，则为 1。排名相关提高，可能伴随所有模型的绝对分都下降，因它只关心相对顺序。

```text
for benchmark in benchmarks:
    train, valid, test = fixed_split(benchmark)
    for model in checkpoints:
        direct = evaluate(model, test)
        variants = train_lora(model, train, epoch=5, lr_grid)
        tuned = select_on_validation(variants, valid)
        record(direct, evaluate(tuned, test))
compare_rankings_across_tasks()
```

**训练与下游推理。** 五个 epoch，AdamW、weight decay 0.01，学习率在 1e-5、2e-5、5e-5 内搜，LoRA rank 8、alpha 32、dropout 0.1；论文说明异乎预期的无增益小模型会保留微调前结果。作者提到 Quadro RTX 6000、V100-SXM2 32 GB、A100-SXM4 80 GB，未找到端到端训练时间、峰值显存、总 GPU-hours 或账单。测试按 lm-eval-harness 的模板和任务规则执行。公开代码的 main.py 调用 data_utils.py 和 eval_utils.py，分别处理任务数据与评测。

![两项问答任务排名](assets/harmony-fig1.png)

图 原文 Fig. 1，arXiv v2 物理第 3 页。NQ-Open 对 ARC-Challenge，线交叉越多越不一致。作者先在置信区间允许范围内对齐名次；图中的交叉数不能直接与不按该规则算的 tau 混用。

![24 项平均排名相关](assets/harmony-fig2.png)

图 原文 Fig. 2，arXiv v2 物理第 7 页。逐任务比较与其余任务的平均 Kendall tau，蓝色是直接评估，橙色是先训练再测试。全任务对平均 0.52 到 0.76，276 对中 274 对提高。

**机制证据与局限。** 第 11 页 PCA 的第一成分解释方差从 70% 到 86%，Qwen 家族从 74% 到 93%。PCA 对中心化得分矩阵做 SVD，$`\sigma_1^2/\sum_j\sigma_j^2`$ 衡量最大方向解释的方差份额，$`\sigma_j`$ 是第 $`j`$ 个奇异值。作者另用 Wiki、StackExchange、arXiv 文本的 bits per byte 比较不同分词器下的预测能力；比较前核对扣除了哪组异常 Gemma 结果，评测信号仍不是训练数据暴露的直接测量。含训练数据、预算与任务筛选的协议才定义这里的“潜力”。论文排除了部分生成型或微调异常任务，因此无法用这批数据断定所有任务都共享单一能力，也不代表闭源 API 可按相同方法比较。

[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/79a97ba70ee6aff126f3090b10ad6702-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10009781) · [完整 PDF v2](https://arxiv.org/pdf/2507.05195v2) · [作者代码](https://github.com/socialfoundations/lm-harmony) · [作者排行榜](https://huggingface.co/spaces/lm-harmony/leaderboard) · [Kendall tau 基础](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kendalltau.html)

<a name="paper-mnpo"></a>
## 2. Multiplayer Nash Preference Optimization

**小白直觉与问题。** 甲写得细、乙写得准、丙写得简洁，比较的上下文与评委改变后，甲胜乙、乙胜丙、丙胜甲可以同时出现。一维奖励只产生全序或并列。Nash 学习把比较建模为对手相关的收益；任意一方单独换策略都没有增益时达到均衡。这是建模目标，大模型实验并不直接认证均衡。

**从多人偏好到可训练目标。** 论文先写同 Oracle 的 $`n`$ 方游戏。$`x`$ 是题目，$`y_i\sim\pi_i`$ 是玩家回答，$`P_i=P(y_i\succ\{y_j\}_{j\ne i}\mid x)`$ 是单个回答被选过其他回答的概率。值函数取期望胜率再减 $`\tau\,D_{\rm KL}(\pi_i\Vert\pi_{\rm ref})`$，$`\tau`$ 控制离初始参考的距离。固定对手，任何改签另一策略带来的最大收益是 duality gap。论文理论采用平均对手胜率的可解形式与特定对称条件。实际 TD 分支让旧 checkpoint 做时间维上的对手，HT 分支融合不同评估器的偏好比较。

```math
\begin{aligned}
\pi_{t+1,i}(y\mid x)
 &\propto \left(\prod_{j\ne i}\pi_{t,j}(y\mid x)\right)^{1/(n-1)}
 \exp\!\left(\frac{\eta}{n-1}\sum_{j\ne i}P(y\succ\pi_{t,j}\mid x)\right),\\
g_\pi(y_w,y_l)&=\log \frac{\pi(y_w\mid x)}{\pi(y_l\mid x)},\\
h_t(\pi,y_w,y_l)&=g_\pi(y_w,y_l)-\sum_j\lambda_j g_{\pi_{t-j}}(y_w,y_l),\\
\mathcal L_{\rm TD}&=\mathbb E[D(h_t,\eta\delta^\star)].
\end{aligned}
```

$`\eta`$ 是理论镜像更新中的幅度，$`y_w,y_l`$ 是标为优胜与落败的答案，$`\pi_{t-j}`$ 是对手检查点，$`\lambda_j`$ 是历史权重，$`D`$ 是距离，$`\delta^\star`$ 是目标分差。第一式是旧策略概率的几何平均，乘以胜率的指数；取同一道题的胜负答案对数比，未知归一化常数抵消。对手训练参照随迭代移动，当前分差与历史加权分差之差用于拟合偏好差。论文 Eq. 15 的同分布抽样推导采用特定常量靶与平方损失；Eq. 17 再允许不同目标与距离。二者不能随意互换，尤其不能把常量等价推广给离线、专挑最难样本的数据。

**手算。** 若两个历史策略给胜负的赔率是 2 和 8，权重各一半，平均对数赔率为 $`\log 4`$。现策略赔率 6，则 $`h_t=\log(6/4)\approx0.405`$。假设靶为 0.5、用平方距离，损失约 $`0.009`$。直接平均赔率得 5，会产生另一个目标。

```text
seed = Gemma2_UltraFeedback_ArmoRM
for round in 1..3:
    pairs = seed.pairs if round == 1 else sample(current, fresh_prompts)
    judges = single_reward_model or multiple_oracles
    labels = compare_and_label(pairs, judges)
    cache = precompute_history_log_probs(labels, checkpoints)
    current = update_policy(labels, cache, target_gap, history_weights)
    checkpoints.append(current)
```

![对手与评委构造](assets/mnpo-fig1.png)

图 原文 Fig. 1，arXiv v4 物理第 2 页。上方按单对手流向读，下方左为同偏好多方参照，右为异质评委。箭头是训练或评分信息，模型本身的推理接口没有改写。

![对齐与指令跟随结果](assets/mnpo-table2.png)

图 原文 Table 2，arXiv v4 物理第 9 页。同一 9B 起点和 GPT-5-mini 评委下看 AlpacaEval 2.0 长度控制胜率、Arena-Hard 胜率和 MT-Bench 分数；三列单位不同。

**数据、实现及对照。** 约 60K 训练和 2K 测试样本，第一轮保留 Gemma2-UltraFeedback-ArmoRM 的 prompt 及标注回答，后两轮用 prompt 重新采样。主起点 Gemma-2-9B-it；ArmoRM、Skywork-Reward-V2、Athene-RM 都为约 8B。正文附录报告 H100 96GB 八张、总体 batch 128、峰值学习率 5e-7、0.1 warmup、三轮，AdamW 无权重衰减。未找到总历时、峰值显存或训练与评委 API 费用。公开训练器先归一化历史权重，再按 ratio 混合初始参考与历史对数赔率，最后拟合 1/(2 eta) 的平方间隔。该文件的 beta 另用于记录分离梯度的奖励指标。复现以该轮 YAML 为准。上线生成仍从训练后策略采样，训练评委和历史策略主要用于造样与更新。

同一设置下 TD-MNPO 的 57.27 / 52.26 / 7.03 对 INPO 的 56.09 / 48.03 / 6.95。Athene 分支的 AlpacaEval 59.64 最高，ArmoRM 异质分支的 MT-Bench 7.52 最高；选同一指标比较。附录 Table 5 的一至四玩家为 53.32、54.34、57.27、57.42，三到四的边际改善小。不能拿这一套 GPT-5-mini 裁判结果直接与旧 GPT-4 判分排行榜拼接。Oracle 的错误和偏好重叠仍是瓶颈；HT 不具有同质常和分析的收敛结论。

[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/63796148c99205adb0fcac069cc714d4-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10006670) · [完整 PDF v4](https://arxiv.org/pdf/2509.23102v4) · [作者代码](https://github.com/smiles724/MNPO) · [DPO 基础](https://huggingface.co/docs/trl/dpo_trainer)


<a name="paper-pgen"></a>
## 3. P-GenRM: Personalized Generative Reward Model with Test-time User-based Scaling

**小白直觉与问题。** 评价食谱时，有人先看时长，有人看口味，遇到另一种任务时同一人也会换标准。作者训练的是一个评委，输入新问题、两份回答、用户曾经选过的答案和可选的明确要求，输出这次适用的画像、标准和分数。画像是任务条件化的文本，不等于固定人口标签。

**训练和数据构造。** Persona-guided Scoring Induction 用 o3 从显式要求与隐式历史诱导画像和 rubric，对两份候选逐项打分，以拒绝采样过滤示范作 SFT。强化阶段让模型仅从有限历史推断偏好，外部评委用显式或合成要求打过程覆盖分，同时由偏好标签核对最后的选择。课程学习提高难例的比重，用训练中较难答对的样本打磨评分。不同尺度以 Llama-3.1-8B、70B 为底座，70B 用 LoRA；作者报告 8B/70B 实验用 8/32 GPU。正文比较 Chatbot Arena-Personalized、PRISM-Personalized，另在 LaMP-QA 上看迁移。查 Appendix A/B/C 可定位数据与提示词细节。全阶段总步数、训练峰值显存、总 GPU-hours 和老师调用总费用未找到。

```math
\begin{aligned}
R_t &=\alpha\,\mathrm{PR}_t+\beta\,\mathbf 1[s_{c,t}\gt s_{r,t}]
         -0.1\,\mathbf 1[\text{invalid format}],\\
z_t&=a_j+\lambda_q W_q q_t+\lambda_s W_s v_H,\\
\mathcal L_{\rm proto}
 &=-\log\sigma\!\left(z_t^\top(y^+_t-y^-_t)\right)
  +\lambda_{\rm cent}\|a_j-\mu_j\|_2^2
  +\lambda_{\rm tr}\|a_j-p_j\|_2^2.
\end{aligned}
```

$`\mathrm{PR}_t`$ 是评委给的过程覆盖率，$`s_{c,t},s_{r,t}`$ 是真人选择与舍弃回答的得分，$`\alpha,\beta`$ 默认 0.5、1；格式失败另扣 0.1。GRPO 在同一题的多次输出中用相对奖励推动高分输出。原型用 Qwen3-Embedding-0.6B 编码、初始化聚类。$`a_j`$ 是更新中的原型，$`q_t`$ 是新题嵌入，$`v_H`$ 是经题目和原型注意力加权后的历史向量，$`W_q,W_s`$ 变换空间，$`\lambda_q,\lambda_s`$ 控制两项贡献。$`y_t^+,y_t^-`$ 是优劣回答嵌入，$`\sigma`$ 是 sigmoid。用同一 $`z_t`$ 分别点乘两回答并作差可得偏好 logit，取负 log sigmoid 变二元排序损失。$`\mu_j`$ 和 $`p_j`$ 为原始簇中心与前一原型，两个正则约束偏离与步长，并在更新后重分配用户。

```math
s_i=\frac1m\sum_{a=1}^m s_{i,a}^{\rm user}
    +\frac1n\sum_{b=1}^n s_{i,b}^{\rm neighbor}.
```

第 $`i`$ 个回答，$`m`$ 个当前用户评分、$`n`$ 个近邻评分，先在各组均值再相加。缺一组时只用有值的一组。手算若 A、B 的个人均分分别 6、5，近邻均分 3、3.5，合成 9、8.5，A 仍胜；若近邻对 B 给 4.5 则 B 反超。训练奖励示例，过程覆盖 0.8、优选正确且格式合规，得到 $`0.5(0.8)+1=1.4`$。这是解释权重的算例，不能当作论文实测。

```text
train_on_filtered_scoring_chains()
optimize_judge_with_grpo(process_reward, preference_win, format)
emphasize_hard_pairs()
prototype_bank = fit_and_refine_clusters(preference_embeddings)
for query in heldout:
    own_scores = sample_rubrics_and_scores(query, user_history, m)
    neighbors = select_neighbors(query_user, prototype_bank, n)
    peer_scores = score_with_neighbor_histories(query, neighbors)
    rank(mean(own_scores) + mean(peer_scores))
```

![P-GenRM 推理工作流](assets/pgen-fig1.png)

图 原文 Fig. 1，arXiv v1 物理第 3 页。上方是离线聚类，下方是用户偏好推断，从右侧读个人和邻居如何并入最终分数。流程图无实验基线。

![P-GenRM 主对照](assets/pgen-table1.png)

图 原文 Table 1，arXiv v1 物理第 9 页。两组列各分 8B、70B，以平均准确率及五次运行标准误比较。先在同一数据集和模型规模内比，再看预算更高的测试时扩展行。

**结果、成本和边界。** 8B 在两个数据集分别为 72.68、65.32%；Ind-16 加 Pro-8 达 75.92、68.06%，算术平均增加 2.99 个百分点。个体采样 32 次为 75.59、67.65%；只用 8 个近邻反而较差，且近邻越多并非越好。去除课程学习降到 71.07、63.82%，再去过程奖励或结果奖励更低。8 张 A100 上 vLLM 测完整 Arena 测试集，14:16 到 23:05；若八张卡全程保留，约 1.90 到 3.08 GPU-hours，仅为按表推算的推理占用。闭源 o3 使用 API 并发 40，耗时不可视为同硬件吞吐。作者代码有 prompt、历史解析、原型近邻和推理聚合入口。已核对的公开模块未覆盖三阶段联合训练。近邻有可能压低少数用户的独特偏好，尤其在冷启动且无法匹配场景时。文中的实验是 arXiv 版，正式论文集作者名单有调整，录用元数据依正式版。

[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/73bda9a20f6f9f6074ce822e76f126bb-Abstract-Conference.html) · [ICLR Oral](https://iclr.cc/virtual/2026/oral/10008050) · [完整 PDF v1](https://arxiv.org/pdf/2602.12116v1) · [作者项目与代码](https://github.com/Tongyi-ConvAI/Qwen-Character/tree/e7291e938986e79ab183163d919535cce1b32fcb/Character-GenRM) · [GRPO 基础](https://huggingface.co/docs/trl/grpo_trainer)

<a name="paper-rmr"></a>
## 4. RM-R1: Reward Modeling as Reasoning

**小白直觉与问题。** 数学老师先解题再批卷，聊天评价则先看适合场景的标准。若让同一个评委直接报告 A 胜或 B 胜，其判断容易受表面格式干扰。RM-R1 把评委自身作为生成模型训练，文字判断链可查看，最后输出一份偏好标签。它在这里训练评委，之后可把评委接到另一个待对齐的策略。

**训练链条。** 用已带偏好标签的问题和双回答，让 o3、Claude-3.7-Sonnet 等专家写结构化理由，收集后与胜负拼接作监督数据。RL 阶段以 Chat / Reasoning 分类分流，Chat 先列每题 rubric，数学和代码先独立解题，再引用候选中的证据比较。从可解析标签核对最终胜负。论文尝试过额外格式奖励，未见显著差别。这种设计不直接验证解释中每一条陈述。

```math
\begin{aligned}
p_\theta(j\mid v)&=\prod_{t=1}^{T}p_\theta(j_t\mid v,j_{\lt t}),\\
\mathcal L_{\rm distill}&=-\sum_{(v,j^\star)}
       \sum_{t=1}^{|j^\star|}\log p_\theta(j^\star_t\mid v,j^\star_{\lt t}),\\
J(\theta)&=\mathbb E_{j\sim p_\theta}[R(v,j)]
       -\beta D_{\rm KL}(p_\theta\Vert p_{\rm ref}),\\
\widehat A_k&=\frac{R_k-\overline R}{s_R+\varepsilon}.
\end{aligned}
```

$`v=(x,y_a,y_b)`$ 由题目和两候选组成，$`j_t`$ 是判断文本第 $`t`$ 个 token，$`j^\star`$ 是老师理由加胜负。序列概率相乘取 log，再求负和，得到蒸馏交叉熵。$`R(v,j)`$ 在解析出的预测标签等于 $`l`$ 时取 1，其余取 -1；只用判对奖励。参考 $`p_{\rm ref}`$ 为 RL 前模型，$`\beta`$ 为 KL 系数。最后一式是组相对优势的通用写法，$`R_k`$ 为第 $`k`$ 个采样奖励，$`\overline R,s_R`$ 是组均值和标准差，$`\varepsilon`$ 防零；策略更新用 ratio clipping 限制单次改动。可核对奖励提高胜负判对概率，解释的忠实性还需分别检验。

**手算。** 对一题考虑三条格式正确的判断，胜负判对两次、判错一次。用论文奖励 [1,1,-1] 与总体标准差，均值 1/3，标准差约 0.943，中心标准化后约 [0.707,0.707,-1.414]。这说明在组内高分链获得正优势；奖励量纲与格式逻辑以代码和论文为准。

```text
distilled = fit_instruct_model(expert_judgment_traces)
for question, answer_A, answer_B, truth in preference_data:
    judgments = rollout(distilled, chain_of_rubrics_prompt, count=7)
    rewards = validate_format_and_check_winner(judgments, truth)
    grpo_update(judgments, rewards, reference_checkpoint)
winner = parse_final_judgment(generate(question, answer_A, answer_B))
```

![RM-R1 蒸馏和强化训练](assets/rmr-fig2.png)

图 原文 Fig. 2，arXiv v4 物理第 3 页。从上方 scalar RM、GenRM 对照入手，再看中间如何从指令或推理底座经蒸馏和 RL 合流。此图是训练和推理流程。

![RM-R1 三套奖励模型评测](assets/rmr-table1.png)

图 原文 Table 1，arXiv v4 物理第 6 页。按 RewardBench、RM-Bench、RMB 分列阅读；最后一列为三套均值。作者为部分闭源基线采用报告值，不能据此比较单位推理成本。

**数据与实现。** Appendix F/G 列出数据来源和训练规模，指令版本蒸馏约 8.7K，RLVR 约 64K；DeepSeek-Distilled 版本用全 RLVR 数据。OpenRLHF 蒸馏 batch 128、micro-batch 1、一个 epoch，7B/14B/32B 的学习率分别为 5e-6、3e-6、2e-6。VERL GRPO batch 1024、mini-batch 128、每题七条 rollout，采样温度和 top-p 为 1，KL 0.001、clip 0.2，最大输入 4096、输出 8192，vLLM TP4、显存利用配置 0.4，FSDP 训练。7B/14B/32B 分别用一、二、四节点，每节点八张 H100。0.4 是引擎配置，未找到峰值实测、总 RL 步数、训练时间、GPU-hours 或费用。代码公开了数据与运行入口，复现需固定版本、评测脚本和候选顺序。

**结果、消融与限制。** RM-R1 Distilled 32B 的三项为 90.9、83.9、69.8，报告均值 81.5；INF-ORM 70B 均值 78.8、RewardBench 95.1，优势主要来自不同评测项。Qwen-Instruct 32B 的消融从 85.8 到冷启动 RL 89.5，再加 rubrics 90.1、加分类 90.8、完整 91.4。Fig. 5 的 warm start 曲线更稳定，作者也观察到模型可把大段判断写短；评估时应同时记录长度、无效输出和性能。胜负标签可能带有人类或原有评委偏好，生成长解释也增加推理成本。正式摘要的最高增益概述与此处单表差值是不同口径。

[正式论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8e3b8de251afd887fb4589c1e3a3c793-Abstract-Conference.html) · [ICLR Poster](https://iclr.cc/virtual/2026/poster/10011817) · [完整 PDF v4](https://arxiv.org/pdf/2505.02387v4) · [作者代码](https://github.com/RM-R1-UIUC/RM-R1) · [作者项目](https://rm-r1-uiuc.github.io/rmr1-site/) · [GRPO 基础](https://huggingface.co/docs/trl/grpo_trainer)


<a name="paper-cepo"></a>
## 5. Right Answers for the Right Reasons: Coherence-Enhanced Policy Optimization for Large Language Models

**小白直觉与问题。** 解题模型可以猜出结果，再补一段漂亮的解释。CE-PO 要让题目、解题过程和答案在模型内部有更强的联系。它测的是固定生成轨迹附近的梯度敏感度，容易被句子长度、标点和词频放大，因此还要构造打乱词序的对照，把这样的成分从梯度里扣掉。

**机制、公式和推导。** 用特殊标记从一次 rollout 切出题目 $`Z`$、解释 $`X`$、答案 $`Y`$。对目标段 $`B`$ 把其 token 条件对数概率加成标量 $`s_B`$。对源段 $`A`$ 的嵌入矩阵 $`E(A)`$ 求导，得到 $`J_{AB}`$。链式法则求和给出各目标 token 对同一源段的梯度和；一阶 Taylor 展开下，$`s_B`$ 的微小变化约等于 $`\langle J_{AB},\Delta E(A)\rangle_F`$，F 表示按所有元素相乘再求和。

```math
\begin{aligned}
s_B&=\sum_{t\in B}\log p_\theta(b_t\mid \mathrm{prefix}(t)),\\
J_{AB}&=\frac{\partial s_B}{\partial E(A)},\qquad
\widehat J_{AB}=(I-U_{AB}U_{AB}^{\top})J_{AB},\\
S_{AB}&=\frac{\sigma_1(\widehat J_{AB})^2}{\|\widehat J_{AB}\|_F^2},\\
R_p&=\left(w_0 r_{\rm acc}^p+w_1 S_{ZX}^p
         +w_2 S_{XY}^p+w_3 S_{ZY}^p\right)^{1/p}.
\end{aligned}
```

$`b_t`$ 是目标段第 $`t`$ 个 token；$`\mathrm{prefix}(t)`$ 由它之前的题目、解释或已生成 token 组成。对 $`Z\to Y`$，论文先用 $`J_{ZX}`$ 与 $`J_{XY}`$ 方向构造经解释成分的代理，从总影响中做 Frobenius 投影扣除。随后每条边做四次打乱，保留源段长度和 token 频数；必要时也打乱中间段。$`U_{AB}`$ 是平均反事实梯度的若干主左奇异向量，乘 $`U_{AB}U_{AB}^{\top}`$ 投影到这些方向，减掉投影得到残差。$`\sigma_1`$ 为最大奇异值，$`\|\cdot\|_F^2`$ 等于所有奇异值平方之和，所以集中程度 $`S_{AB}`$ 落在零和一之间（零矩阵须单独定义）。它衡量集中程度而非语义大小。附录描述了 vJP、单方向投影和混合精度的实现近似。$`r_{\rm acc}`$ 是基础正确性分数，四个 $`w_i`$ 为非负且和一的权重。$`p=1`$ 即加权平均；正分数时取 $`p\to0`$ 得加权几何平均，在存在零分、负指数时要处理数值边界。默认 $`p=0.2`$ 与 $`w=(0.7,0.1,0.1,0.1)`$。将标量用作 PPO 或 GRPO 的 rollout 奖励，再执行常规的优势和截断比例更新。

**手算。** 假设 2×2 的真实梯度是 diag(3,4)，对照发现第一行方向总出现，去掉该方向后只剩 diag(0,4)。规范化集中度由 $`16/25=0.64`$ 变为 $`16/16=1`$，尽管绝对能量减少。若 $`r_{\rm acc}=0.8`$、三条边为 1、0.4、0.5，改用 $`p=1`$ 时合成分为 $`0.7(0.8)+0.1(1+0.4+0.5)=0.75`$。两步是不同算子，该变化本身只描述谱集中程度。

```text
for prompt in train_data:
    trajectories = rollout(policy, prompt, group_size=6)
    for trace in trajectories:
        Z, X, Y = split(trace)
        J = differentiate_target_log_probability(Z, X, Y)
        J = subtract_via_rationale_template(J)
        nuisance = estimate_from_four_shuffles(trace)
        scores = spectral_ratio(project_off(J, nuisance))
        trace.reward = power_mean(correctness(Y), scores)
    update_policy_with_ppo_or_grpo(trajectories)
```

![CE-PO 奖励融合流程](assets/cepo-fig1.png)

图 原文 Fig. 1，ACL Anthology 正式版物理第 4 页（印刷 6732）。依次看生成、计算三条边、滤除方向、归一化和融合，正确性信号从下侧并入。流程图无对照实验。

![CE-PO 长度偏差对照](assets/cepo-fig2.png)

图 原文 Fig. 2，ACL Anthology 正式版物理第 4 页（印刷 6732）。Qwen3-4B-Thinking，限制 2048 token，横轴为训练步，左右分别为最短和均值长度。原始梯度奖励 Non-CF-GRPO 更接近长度上限；该图不直接测准确率。

![CE-PO 主结果](assets/cepo-table1.png)

图 原文 Table 1，ACL Anthology 正式版物理第 7 页（印刷 6735）。五底座各自比较四测试准确率和 AFR，四次生成给均值和标准差。逐底座从 Vanilla、Naive PPO/GRPO 读到 CE 版本，勿跨底座乘除百分数。

**数据、成本和复现。** 训练和验证用 BBEHCausal、CaseHOLD、MATHHARD、IfQA 转成问答；同域测试 BBEHMATH、CLadder、LegalBench、LogiQA，另有 TruthfulQA、CodeMMLU、SuperGPQA 各抽 200 道的 OOD 对照。底座 Llama3-8B、Llama3.2-3B、Phi-3.5-mini、Qwen3-4B、Qwen3-1.7B，使用 Instruct 或 Thinking 版本。附录报告四张 A100 或 H100、组大小 6、KL 0.001、训练 batch 32、学习率 2e-6、十 epoch、温度 0.6，输入 512、输出 2048，每 10 步验证、100 步存一次。Llama-3-8B 的 A100 80 GB 四卡同机对照从 7.8 到 8.8 小时、总峰值显存从 144.6 到 155.2 GB。若四卡均整程保留，分别约 31.2、35.2 GPU-hours，增量 4.0。总训练步数和实际费用未找到。代码提供训练脚本和奖励服务，推理沿用原底座的生成流程，无需逐次计算训练奖励。

**实验与边界。** 官方摘要报告平均准确率提升 5.49，单条件最高 9.58。主表内 Qwen3-1.7B 的 CE-GRPO 四任务均值 45.56，Vanilla 35.98，差 9.58 个百分点；Llama3-8B 的 CE-GRPO 对 Naive GRPO 为 49.61 对 43.83。Table 3 中去掉解释到答案通路时，该轮 Llama3-8B 的 CLadder 从 47.27 降到 23.63；这里 47.27 是消融表的完整设置值。AFR 衡量正答在移除解释后翻转的频率，删除解释也改变提示分布，高翻转率不直接证明每一步因果有效。论文另测注入错误和提前作答作为补充。局部敏感度会漏掉饱和或多跳交互；重排保留表面统计却也破坏语法；70B 规模的外推未验证。作者代码仓库仍使用旧题相关命名。清单保留同工作早期题名供去重。

[ACL Anthology 主会论文](https://aclanthology.org/2026.emnlp-main.293/) · [正式全文 PDF](https://aclanthology.org/2026.emnlp-main.293.pdf) · [EMNLP 官方日程](https://2026.emnlp.org/program/) · [作者代码](https://github.com/XiangqiWang77/causalrl) · [作者主页](https://xiangqiwang77.github.io/) · [PPO 基础](https://spinningup.openai.com/en/latest/algorithms/ppo.html)
