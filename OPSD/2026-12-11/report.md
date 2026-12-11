# OPD 与 OPSD 论文精读 · 2026-12-11

## 先读这五篇

**1. 对话很长，代理怎样记住用户的变化？** OPSDM 把写记忆拆成每段对话都要做的决定。让学生先写更新草稿，再请训练助手对照旧记忆找重复和过期信息，预想以后会问到什么，最后据此审阅草稿。老师拿着审阅意见为学生走过的每一步打分。训练时还让当前学生重走此前对话，避免拿旧版本写的记忆教新版本。[跳到 OPSDM](#user-content-paper-memory)

**2. 怎样让提示跟得上正在进步的代理？** EvoHint 让提示生成器先看代理自己的尝试，再参考过去有效的提示写几条新建议。代理带着建议重新做同一道题，用结果比较建议的好坏，更新生成器，并把有用建议放进库。自蒸馏时，用有提示的旧代理给没有提示的原答卷打分，让独立答题的学生也能学到这些反馈。[跳到 EvoHint](#user-content-paper-hint)

**3. 学生自己答题时，怎样安排更值得练的过程？** RollCraft 在采样阶段有意增加学生认定可行、老师却不看好的选择，制造练习纠错的机会；还可插入重读题目的提示，或请学生少写重复推理。老师照常评估学生实际走过的步骤，测试撤掉提示，看学生有没有形成相应习惯。[跳到 RollCraft](#user-content-paper-roll)

**4. 学一门新技能时，怎样少丢已有的指令遵从能力？** TRSD 发现，给老师加参考答案后，它往往只比学生强一点，但有少数训练例会让老师突然给出非常不同的意见。作者给每条训练回答估计这种偏离的强弱，再调节老师和学生原有判断的混合程度：偏离陡的样本少向老师走一点，温和的样本保留更多老师意见。[跳到 TRSD](#user-content-paper-trsd)

**5. 语音模型的语速或情绪只有一小段出了问题，怎样教它定位？** TAPD 让语音学生先完整说一遍，再让声音老师听逐段变长的前缀，只把新加出的那段计入反馈。老师和学生的音频编码可以不同，因为双方通过可播放的声音对齐。反馈先按历史分数调节并滤去微小波动，再用在学生最拿不准的音频位置。[跳到 TAPD](#user-content-paper-tapd)

## 本期检索口径

窗口为北京时间 2026-11-11 至 2026-12-11 09:15。检索候选的首发和更新记录，按去版本 arXiv ID、DOI、规范 URL 与归一标题核对全仓历史。五篇均读 arXiv v1。各篇列的是首次公开日期；PDF 封面的提交日期可以更早。代码核对为静态阅读，未重跑训练。公式中的教学数值和额外推演单独标注。[arXiv 公告规则](https://info.arxiv.org/help/availability.html#announcement-schedule)

<a name="paper-memory"></a>
<a name="user-content-paper-memory"></a>

## 1. OPSDM: On-policy self-distillation for personalized agent memory via dual-perspective supervision

首发 2026-12-10，arXiv:2612.14993 v1。[书目](https://arxiv.org/abs/2612.14993) · [原文及补充材料](https://arxiv.org/pdf/2612.14993v1)

### 任务与机制

**原文。** 历史对话切成片段，写入器每次决定新增记录还是更新已有记录，之后固定的问答模型从最终记忆里检索。只在会话结束以问答对错奖励整条路径，很难知道是哪个片段漏写或写错。OPSDM 先在当前学生生成的草稿与记忆状态上建立局部监督。历史一致性模块根据旧记录指出应新增、更新或无操作，并给出目标 ID 和理由。未来效用模块把训练问题关联到证据片段；缺问题的片段由同一构造器依据训练示例合成可能的问答。核验器把两个视角汇总成针对当前草稿的最小修订建议。冻结教师看得到这些特权信息，学生只看到片段与已检索记忆。

![OPSDM 原论文图 2](assets/memory-fig2.png)

**图 2，PDF 第 5 页。** 先跟左边的在线重放和记忆检索，再看右边的一致性、效用、核验，最后看两个策略在同一条草稿上计算 KL。下方推理时顺序写入，撤去训练时的教师和信息构造器。对照 GRPO 用末端问答结果给整条写入轨迹奖励。

### 状态、蒸馏式与手算

记第 $`j`$ 个对话片段为 $`c_j`$，上一片段处理完的记忆为 $`M^{(j-1)}`$，由它检索出的子集为 $`M_{\rm ret}^{(j-1)}`$。学生输入 $`x_j=(c_j,M_{\rm ret}^{(j-1)})`$，草稿词序列 $`\hat o_j\sim p_S(\cdot\mid x_j)`$。写入状态转移算子 $`T`$ 执行操作。训练重放此前各片段，状态从空集开始，用当前学生参数 $`\theta`$、逐词贪心生成，不追踪梯度：

```math
\begin{aligned}
M^{(j-1)}&=\mathrm{Replay}(\pi_\theta,c_1,\ldots,c_{j-1}),\\
M^{(j)}&=T(M^{(j-1)},\hat o_j),\\
h_j^{\rm ver}
 &=H_{\rm ver}\bigl(\hat o_j,H_{\rm fwd}(c_j,M_{\rm ret}^{(j-1)}),
                H_{\rm bwd}(c_j,M_{\rm ret}^{(j-1)},Q_e^{\rm train})\bigr).
\end{aligned}
```

$`Q_e^{\rm train}`$ 是本训练会话的问题集，$`H_{\rm fwd},H_{\rm bwd},H_{\rm ver}`$ 分别执行历史核对、未来效用和草稿核验。核验输出诊断和修订说明，原文式 10 的教师上下文由核验输出与草稿引用构成。设 $`q_n,p_n`$ 分别为冻结教师、当前学生在草稿位置 $`n`$ 同前缀上的下一词分布。词表 $`\mathcal V`$、结束符掩码 $`I_n`$、损失上限 $`\tau`$ 给出式 3、11 的单片段形式，外层再对会话和草稿采样取期望：

```math
\begin{aligned}
D_n&=\sum_{v\in\mathcal V}q_n(v)\log\frac{q_n(v)}{p_n(v)},\\
L_j&=\frac{\sum_n I_n\min(D_n,\tau)}{\sum_n I_n},
\qquad I_n=\mathbf1_{\{\hat o_{j,n}\ne{\rm EOS}\}} .
\end{aligned}
```

这是**前向 KL**。固定 $`q_n`$ 求导，教师熵是常数，梯度来自 $`-\sum_vq_n(v)\log p_n(v)`$；用学生 softmax logits 表示，每词梯度是学生概率减教师概率。硬裁剪使超过上限的位置梯度为零，等于压掉结构词的极端尖峰；全空有效掩码应跳过。原文 OPSDM 不用末端问答奖励反传，那是 GRPO 对照的学习信号。

**本文算例。** 用户原先偏好周末上课，这段说以后改周三。重放应取出写有周末偏好的旧记录，历史核验给出「更新原 ID」，效用分析要求保存新时段。若某位置老师对 UPDATE/CREATE 概率为 .8/.2，学生为 .4/.6，前向 KL 约 .335，UPDATE 对应 logit 梯度为 −.4；一步下降提高更新概率。某结构词 KL 为 7 时，默认上限 5 会将本词梯度切为零。阈值与更新类型是两层不同的决策。

### 训练、成本与结果

```text
for dialogue_chunk j:
    bank = replay_latest_student_on_preceding_chunks(j)
    x = (chunk_j, retrieve(bank))
    draft = sample(student, x)
    diagnosis = audit(draft, consistency(x), train_only_future_utility(x))
    teacher_probs = score(frozen_initial_writer, x, diagnosis, draft)
    student_update(clipped_forward_KL(teacher_probs, draft, exclude_EOS=True))
    publish new weights to replay worker
at test: write each chunk once, retrieve from final bank, answer with fixed QA model
```

**原文。** PersonaMem 32K/128K 和 PERMA 干净/含噪、单域/多域组合按用户 persona 切训练与测试；每片段 2,048 token，补充材料记软溢出 512。写入器/教师 Qwen3-4B，构造器 Qwen3-14B，答题 Qwen2.5-7B-Instruct，检索 BGE-M3。训练温度 .7、batch 8、余弦 LR 1e-6、1 轮，截断 KL 为 5；检索至多 10 项、余弦门槛 .3。补充表 S5 披露 4 张训练 GPU 加 1 张重放 GPU，rollout TP 4，未披露卡型和总 GPU 时。重放只对当前片段做梯度计算；重复重建导致长会话增加生成开销。**本文推演。** 若依次训练所有段而完全不复用历史，前缀处理总数为 $`K(K-1)/2`$，其中 $`K`$ 是段数；实际吞吐量取决于任务采样、重放并行和缓存。

![OPSDM 原论文表 1](assets/memory-table1.png)

**表 1，PDF 第 9 页。** 先看六种设置平均准确率，再看查询检索 token，注意两列衡量的是质量和上下文开销。OPSDM 为 47.17% / 545.8，MemAgent 42.96% / 988.8，SimpleMem 42.82% / 566.9，标准 RAG 40.96% / 6734.5。可比的记忆方法共用写入器底模、嵌入器和问答模型；各记忆结构仍不同。

![OPSDM 原论文图 4](assets/memory-fig4.png)

**图 4，PDF 第 10 页。** 左边分别画 32K/128K 在同一起点之后训练的变化，空心点为随后 PERMA 适配后的分数；GRPO 和 OPSDM 的最后实心点分别在 98 和 91 步。右边固定学生框架，更换 4B/14B/外部 API 构造器，对比特权信息质量。表 2 用同一结构和答题器对比，OPSDM 47.17%，末端 GRPO 43.23%，离线 SFT 43.98%。表 3 的 128K 去未来效用降至 43.33%，去在线重放降至 44.00%，完整是 48.67%；单项移除在个别列反有提升。

**局限与复现。** 写得更少可减少检索 token，不能据此推断整体服务费或训练时间下降。合成未来问题可能将记忆偏向当前任务分布。评估是多选题，长期自然对话中的纠错、更正传播和遗忘请求仍待测。未核实作者公开代码或博客；附录 S1、S5–S10 提供训练流程和提示模板，可先用用户级分割和重复更新单测复建。[Qwen3-4B 官方模型卡](https://huggingface.co/Qwen/Qwen3-4B) · [BGE-M3 官方模型卡](https://huggingface.co/BAAI/bge-m3)

<a name="paper-hint"></a>
<a name="user-content-paper-hint"></a>

## 2. EvoHint: Evolving Agent Harnesses through a Learnable Hint Generator

首发 2026-12-10，arXiv:2612.15347 v1。[书目](https://arxiv.org/abs/2612.15347) · [原文及算法](https://arxiv.org/pdf/2612.15347v1)

### 哪三种角色在工作

**原文。** 代理自己生成原始尝试。独立提示生成器读取这次尝试、任务和过往有效提示，写出多条反思建议。代理带着每条建议重新尝试，结果用来学习生成器和筛选入库。代理的自蒸馏教师是采样时代理的冻结副本；它获得提示，重评分的是最初不带提示的词。这里得分器、提示生成器、条件化自教师承担三种职责。部署可独立答题，或从训练冻结库检索最相似的一条提示，无需额外调用生成器。

![EvoHint 原论文图 1](assets/hint-fig1.png)

**图 1，PDF 第 2 页。** 看上半部分代理如何用原轨迹和有提示轨迹训练，再看下半部分生成器如何用同题重试得分学习并更新提示库。只做 GRPO 的对照使用任务奖励，RLSD/SDAR 还可用解释原答卷的内生教师。

### 奖励、损失与推导

任务为 $`x\sim\mathcal D`$，代理 $`\pi_\theta`$ 的无提示尝试为 $`\tau'`$，库检索为 $`M(x)`$。提示 $`z\sim G_\phi(\cdot\mid x,\tau',M(x))`$，代理带提示做新尝试 $`\tau`$，环境或验证器输出奖励 $`R(\tau)`$。式 2 的生成器目标是最大化这些抽样条件下的期望回报：

```math
\begin{aligned}
Q(\phi)&=\mathbb E_{x,\tau',z}\mathbb E_{\tau\sim\pi_\theta(\cdot\mid x,z)}[R(\tau)],\\
\hat r_g&=\frac1K\sum_{j=1}^K R(\tau_{g,j}),\qquad
A_g^G=\frac{\hat r_g-\bar r_x}{\max(\sigma_x,10^{-6})}.
\end{aligned}
```

$`g`$ 索引同一尝试下的候选提示，$`K`$ 是每条提示的重试数，$`\hat r_g`$ 是平均回报，$`\bar r_x,\sigma_x`$ 是同题候选分数均值和样本标准差。固定代理与检索库时，利用 $`\nabla_\phi G_\phi=G_\phi\nabla_\phi\log G_\phi`$，生成器可以用评分乘提示的对数概率梯度。实际将组内优势广播至提示全部词，进入式 6 的裁剪策略梯度：

```math
\begin{aligned}
r_{it}&=\frac{q_\psi(u_{it}\mid d_{it})}{q_{\psi_{\rm old}}(u_{it}\mid d_{it})},\\
L_{\rm PG}&=-\mathrm{Agg}_{it}\min\{r_{it}A_{it},
 \mathrm{clip}(r_{it},1-\epsilon_-,1+\epsilon_+)A_{it}\}.
\end{aligned}
```

$`q_\psi`$ 是正在更新的某一策略，$`u_{it}`$ 为第 $`i`$ 条的第 $`t`$ 个采样词，$`d_{it}`$ 是它采样时的上下文；$`\epsilon_\pm`$ 为裁剪边界，$`\mathrm{Agg}`$ 按有效响应 token 聚合。实现对负优势还有双裁剪下界。若复用带提示重试，提示在分子和旧策略分母中都保留，避免把不同条件概率直接相比。

**原文式 7–9。** $`\ell^S`$ 为当前学生对原词的 log 概率，$`\ell^{\rm old}`$ 为采样快照正常模式的 log 概率，$`\ell^T`$ 为同快照带提示的 log 概率。SDAR 加辅助项 $`\mathrm{Agg}[\mathrm{sg}(\sigma(\beta(\ell^T-\ell^S)))(\ell^T-\ell^S)]`$，$`\sigma`$ 是 sigmoid，作者取 $`\beta=5`$、辅助系数 .01，$`\mathrm{sg}`$ 停梯度。固定门控和老师后，辅助梯度是负的、按门控加权的学生 log 概率梯度。RLSD 则以老师和旧策略之差重加权：

```math
\begin{aligned}
\delta_{it}&=\ell^T_{it}-\ell^{\rm old}_{it},\\
w_{it}&=\mathrm{clip}(e^{\mathrm{sign}(A_i)\delta_{it}},1-\epsilon_w,1+\epsilon_w),\\
\lambda_s&=\lambda_0\max(0,1-s/W),\\
\tilde A_{it}&=A_i[(1-\lambda_s)+\lambda_sw_{it}].
\end{aligned}
```

$`A_i`$ 为代理奖励优势，$`s`$ 为训练步，$`\lambda_0=.5,W=100,\epsilon_w=.2`$。式 6 的活跃梯度仍由当前策略概率比产生；教师权重改变信用幅度，因乘数至少 $`1-\lambda_s\epsilon_w`$，信号符号保持。与直接对老师概率差最小化不同，生成器奖励和代理奖励来源于真实新尝试的任务结果。

**本文算例。** 三条提示各重试两次，成功次数 2、1、0，得到 1、.5、0，样本标准差 .5，对应生成器优势 +1、0、−1。若在代理的正优势轨迹上某词的教师/旧学生概率比 1.5，裁剪到 1.2，首步混合系数 .5，于是信用放大 1.10 倍。

### 实现、成本与实测

```text
old = snapshot(agent)
for each task:
    bank_hints = retrieve_top3(memory, task)
    P = sample_attempts(old, task, no_hint)
    score_P_with_teacher(old, generator(task, P, bank_hints))
    candidates = make_reflective_hints(generator, task, a_shared_attempt, bank_hints)
    R = retry_same_task_with_hints(agent_frozen_for_generator_update, candidates)
    update_generator(group_advantages(outcomes(R)))
    update_memory(outcome_validated_hints(R))
    update_agent_with_P_and_optionally_reused_R_under_original_contexts()
```

**原文。** 伪代码写的是复用日程；关闭带提示重试复用时，先更新代理，再固定它评估生成器。库取至多 3 条，容量 300，去重余弦阈值 .85。条目价值 $`n_{\rm helped}/(n_{\rm retrieved}+\epsilon)`$，计数分别为被有效提示强化次数与被检索次数，新条目有保护期。Search-QA 用 NQ、HotpotQA 训练，测七套；WebShop 1,000 训练、500 留出；数学用 DAPOMath 训练，测六套。代理为 Qwen3-1.7B/8B 或 Qwen2.5-3B/7B-Instruct，代理与提示生成器同规模同初始化、参数独立更新。原文未给 GPU 时和完整逐任务加速配置。**本文推演。** 单任务若有 $`H`$ 条候选，每条重试 $`K`$ 次，额外至少有 $`HK`$ 个环境交互轨迹；复用只省重复收集，并不会让这些交互免费。

![EvoHint 原论文表 2](assets/hint-table2.png)

**表 2，PDF 第 6 页。** 以模型块内复现 RLSD 作对照，Qwen3-1.7B 的 Search-QA 均值由 40.6% 到 43.7%，WebShop 准确率 57.0% 到 62.6%；7B 上 SDAR 的 WebShop 准确率 82.1% 高于 EvoHint 80.7%。横线以上是引用的既有基线，以下为三个 run 的均值和标准差。表 3 的数学 1.7B 为 43.2% 到 46.3%，8B 为 59.8% 到 61.6%。

![EvoHint 原论文图 2](assets/hint-fig2.png)

**图 2，PDF 第 9 页。** 同一 WebShop、Qwen3-1.7B，用成对柱子看 SDAR 或 RLSD 加提示。左边是任务评分，右边是成功率。此图是单 run 消融，表 2 才是多次结果。表 4 去库使 Search-QA 43.6% 降至 40.7%；表 5 冻结库推理使 WebShop 63.2% 到 66.8%，却让 Search-QA 43.6% 到 41.3%。

**边界与复现。** 反思的收益依赖可核对的结果和环境成本；任务相似度不等于建议适用。未核实作者公开训练代码或博客。复现先按算法 1–5 固定旧策略与提示上下文，再逐项检查无提示/带提示掩码、顺序和同题奖励分组。[TRL 的 GRPO 文档](https://huggingface.co/docs/trl/grpo_trainer) · [OPD 基础教程](https://thinkingmachines.ai/blog/on-policy-distillation/)

<a name="paper-roll"></a>
<a name="user-content-paper-roll"></a>

## 3. Teaching through Trajectories: Shaping Student Reasoning with On-Policy Distillation

首发 2026-12-08，arXiv:2612.10449 v1。[书目](https://arxiv.org/abs/2612.10449) · [原文及附录](https://arxiv.org/pdf/2612.10449v1)

### 先决定让学生走哪条训练路径

**原文。** RollCraft 把采样器接在现成蒸馏损失之前。普通学生轨迹可能很少暴露某类错误，也很少练到将来想要的行为。DGS 调高师生有分歧的学生候选，让学生生成更多值得修正的前缀。Recall 先生成预演，在靠近中点的可用句边界插入复查提示，再从那里继续生成：文字题回看题目条件，含图任务回看图中条件。Concise 则在问题提示里要求保留关键等式、删掉重复解释，以概率启用。测试使用普通输入观察这些训练行为能否保留。文本 OPD 合用 DGS 和 Context Recall，自蒸馏主要用 DGS。

![RollCraft 原论文图 3](assets/roll-fig3.png)

**图 3，PDF 第 5 页。** 左侧为题目，中间为可更换的采样模块，右侧为宿主蒸馏。比较时宿主保留其教师、目标和附加项，换的主要是学生训练前缀。DGS 需要老师参与采样；其他模块可依提示构造。

### 公式与玩具推导

令 $`h_t=(x,y_{\lt t})`$ 为题目和学生已生成的前缀，$`p_\theta(v\mid h_t)`$、$`p_T(v\mid h_t)`$ 分别为学生、老师对候选词 $`v`$ 的概率，$`z_\theta(v)`$ 是学生 logit。式 5–6：

```math
\begin{aligned}
g(v,h_t)&=\mathbf1_{\{p_\theta(v\mid h_t)\ge\alpha\}}
 \max\!\left(0,\log\frac{p_\theta(v\mid h_t)}{p_T(v\mid h_t)}\right),\\
q_{\rm DGS}(v\mid h_t)&=\mathrm{softmax}_v[z_\theta(v)+\beta g(v,h_t)] .
\end{aligned}
```

$`\alpha`$ 是「学生原先已相当相信」的门槛，$`\beta`$ 控制分歧增益。softmax 展开后，等价于先把 $`p_\theta(v\mid h_t)`$ 乘 $`e^{\beta g(v,h_t)}`$ 再归一。采样器以这套概率生成，但更新时使用宿主原蒸馏分布。若宿主是反向 KL，单步 $`\ell_t=\sum_v p_\theta(v\mid h_t)\log[p_\theta(v\mid h_t)/p_T(v\mid h_t)]`$，固定前缀的理论最优是匹配老师；前向 KL 则由老师概率加权其方向。设 $`a_i`$ 是第 $`i`$ 题选择的采样器，$`B`$ 为题包，$`\tau_i=\mathrm{Sampler}_{a_i}(x_i;p_\theta,p_T)`$，式 10 为 $`L_a(B)=L_{\rm host}(B;(\tau_i)_{i=1}^{|B|})`$。没有独立终局 RL 奖励；宿主若有额外项则原样使用。

Recall 的式 7 把训练轨迹接成 $`\tau_{\lt k}\oplus c_{\rm recall}\oplus\tau_{\rm cont}`$。$`k`$ 是预演轨迹句界、$`c_{\rm recall}`$ 是插入的提示、$`\tau_{\rm cont}`$ 是从拼接后的前缀采出的续写，$`\oplus`$ 表拼接。Concise 的式 8 在采样前将 $`x`$ 与简洁提示拼接，批内通过采样器选择概率控制覆盖范围。测试两条路径都用原问题。

**本文算例。** 学生对「乘/除/停」给 .6/.3/.1，老师给 .2/.7/.1。取 $`\alpha=.1,\beta=.2`$，只有「乘」有正分歧，乘权因子为 $`3^{.2}\simeq1.246`$，重新归一后采到它约 .651。原因是增加可纠错的场景；老师仍可在该位置推动学生少选它。若老师本身错，把分歧当错误就未必成立。

式 3–4 解释行为为何可能在撤掉提示后保留。定义行为 $`X`$（如回看题干），提示为 $`C`$。设无提示基础概率 $`w_{\rm base}`$，有提示学生概率 $`b_\theta=w_{\rm base}+w_C`$，有提示老师概率 $`b_T`$。把所有续写按是否出现行为分成两类，聚合后的 Bernoulli KL 不超过完整续写 KL（对两类分别用对数和不等式）。目标对共享基线的导数：

```math
\frac{\partial D_{\rm KL}(\mathrm{Bern}(b_\theta)\Vert\mathrm{Bern}(b_T))}
     {\partial w_{\rm base}}
= \log\frac{b_\theta(1-b_T)}{b_T(1-b_\theta)} .
```

这由对 $`b_\theta\log(b_\theta/b_T)+(1-b_\theta)\log[(1-b_\theta)/(1-b_T)]`$ 求导得出。$`w_C`$ 为提示额外贡献，概率设在开区间内。若老师更偏爱该行为，上式为负，例如 .4 对 .6 时约 −.811，下降一步会增大共享基线。这是简化模型，真实网络的提示参数与无提示行为未必共享同一线性分量。

### 数据、实现与公平比较

```text
choose DGS, recall, concise, or ordinary sampler for this example
roll out with the current student and chosen sampler
if recall: keep a pilot prefix at a sentence boundary, add cue, continue
score student-generated positions with the host teacher on matched prefixes
exclude injected fixed tokens from supervision
update student using original host objective
evaluate on ordinary questions without privileged answer or training cue
```

**原文。** 主 OPD 学生/老师为 Qwen3-VL-2B-Instruct/8B-Instruct，扩展老师 32B；OPSD 用冻结的初始 2B 学生加参考答案。文本训练为处理过的 DAPO，评测去训练重合后 Common5 有 1,249 题。另用 Geometry3K 研究 Recall。训练一轮，有效 batch 16，训练上限 2,048 token；文本 LR 5e-6，另两种设置为 2e-5 和 2e-6。文本 DGS $`\alpha=.1,\beta=.2`$，另一设置为 .5/.05。教师相同的配对中才比较采样变化。教师若参与逐词 DGS，会在生成侧新增串行打分；Recall 也需预演与重新续写。原文未披露训练卡、墙钟或 GPU 时。默认文本逐题 8 次、每次 4,096 词元，未给完整答复可追加至多 64，别与无救援设置直接比。

![RollCraft 原论文表 2](assets/roll-table2.png)

**表 2，PDF 第 6 页。** 看同一宿主相邻两行的 Common5 平均。普通前向 KL 39.42% 到 40.48%，GKD 的反向 KL 40.06% 到 40.82%，均为三种子。表 4 的文字自蒸馏只加入 DGS，前向 KL 37.99% 到 38.55%，反向 37.77% 到 38.69%。

![RollCraft 原论文图 2](assets/roll-fig2.png)

**图 2，PDF 第 3 页。** 三栏分别是纠错、回看、简洁。DGS 的自检词比率从 68.5% 到 71.4%，行为测量同时结合人工可读案例和词表匹配；不能用「说了要检查」直接替代实际纠错。简洁变体把三套评测平均长度从 1,384 降至 1,159。另一消融表 S2 对反向 KL 宿主分开加 DGS、Recall、两者，平均 41.20、42.36、42.18、42.77；三种子的离散程度各异。

**局限与复现。** DGS 用教师分歧作错误代理，老师不可靠或候选极多时会偏采坏前缀。2B 的收益不能外推到任意模型；测试采样与答案救援会影响绝对分数。未核实专用公开代码或作者博客；附录给了插入、阈值、截断、提示模板。可先验证零增益复现普通采样、注入 token 掩码、同轨迹概率对齐。[GKD 原论文与流程](https://proceedings.mlr.press/v235/agarwal24a.html) · [TRL 蒸馏文档](https://huggingface.co/docs/trl/distillation_trainer)

<a name="paper-trsd"></a>
<a name="user-content-paper-trsd"></a>

## 4. Trust-region Constraint Improves Continual Learning of Self-distillation Fine-tuning

首发 2026-12-08，arXiv:2612.08430 v1。[书目](https://arxiv.org/abs/2612.08430) · [原文及补充材料](https://arxiv.org/pdf/2612.08430v1)

### 问题与证据

**原文。** 自蒸馏 SDFT 的老师拿到专家示范，学生在自己生成的回复上和它对齐。平均上老师与学生更接近，但少数样本的改动很大。作者先计算教师分布与学生分布的差异，再只弱化高差异样本作为受控干预，然后设计逐样本调整教师。论文没有独立网络架构图，其原始表 1 展示三种教师分布的构造。

![TRSD 原论文图 1](assets/trsd-fig1.png)

**图 1，PDF 第 4 页。** 横轴是样本的目标散度，纵轴看尾部出现频率，分别比较三个任务中 SFT 的一热目标与 SDFT 教师。SDFT 的典型差异更小，但右尾仍存在。原文图 2 只削弱高散度样本，比较任务正确率和 IFEval，发现可减少一部分保持损失。干预为靶分布校准提供证据，具体任务与选用的保持度量限定结论。

**原文式 3 的局部依据。** 令 $`\Delta\theta`$ 为底模的小步参数变更，旧/新任务前缀上的 Fisher 分别为 $`F_{\rm old},F_{\rm new}`$。对旧域函数漂移做二阶展开是 $`\Delta\theta^\top F_{\rm old}\Delta\theta/2`$，新域拟合所需漂移的近似对应 $`F_{\rm new}`$。若更新在新任务 Fisher 的有效范围内，两者之比不超过广义 Rayleigh 商的最大值 $`\kappa`$，故原文得到 $`\Phi_{\rm old}\le\kappa\varepsilon+O(\varepsilon^{3/2})`$；$`\varepsilon`$ 是新域目标与初始化的散度。这个界解释约束靶分布的动机，依赖小更新与拟合条件；多阶段 IFEval 的变化仍由实验测量。

### 从约束推到三个教师

令 $`p`$ 是同一学生前缀下的当前学生分布，$`q_0`$ 是加示范教师分布，$`q`$ 为新目标，$`C`$ 是允许偏离当前学生的预算，$`v`$ 为词元。定义凸函数 $`f`$ 满足 $`f(1)=0`$。原文式 4、8–10 的统一形式：

```math
\begin{aligned}
D_f(a\Vert b)&=\sum_v b(v)f(a(v)/b(v)),\\
q^\star&=\arg\min_q D_f(q\Vert q_0)
   \quad\mathrm{s.t.}\quad D_f(q\Vert p)\le C.
\end{aligned}
```

$`a,b`$ 是词分布，假定所需概率有支撑。加拉格朗日乘子 $`\lambda\ge0`$ 后，将目标除以 $`1+\lambda`$，得到以 $`\beta=1/(1+\lambda)`$ 权衡的两个散度。对各 $`q(v)`$ 求导，与归一化乘子 $`\eta`$ 联立：

```math
\beta f'(q(v)/q_0(v))+(1-\beta)f'(q(v)/p(v))+\eta=0.
```

**推导。** 取 $`f(u)=u\log u`$，导数是 $`1+\log u`$，整理后得 $`q\propto p^{1-\beta}q_0^\beta`$；取 $`f(u)=-\log u`$，导数 $`-1/u`$ 给出普通概率混合；平方 Hellinger 用 $`f(u)=(\sqrt u-1)^2/2`$，导数为 $`(1-1/\sqrt u)/2`$，整理得到平方根概率先混合再平方。三者合写：

```math
\begin{aligned}
q_{\rm F}(v)&=\frac{p(v)^{1-\beta}q_0(v)^\beta}{Z_{\rm F}},\\
q_{\rm R}(v)&=(1-\beta)p(v)+\beta q_0(v),\\
q_{\rm H}(v)&=\frac{[(1-\beta)\sqrt{p(v)}+\beta\sqrt{q_0(v)}]^2}{Z_{\rm H}} .
\end{aligned}
```

$`Z_{\rm F},Z_{\rm H}`$ 归一化，$`\beta=1`$ 时为原教师，$`\beta=0`$ 时为学生。理论在可行区间取最大 $`\beta`$；令局部曲率 $`s_f=\left.\partial^2_\beta D_f(q_{f,\beta}\Vert p)\right|_{\beta=0}`$，零阶和一阶均为零，二阶近似为 $`\beta^2s_f/2`$，于是 $`\beta\simeq\min(1,\sqrt{2C/s_f})`$。前向 KL 的曲率是 $`\log[q_0(v)/p(v)]`$ 在学生分布下的方差：令 $`A(\beta)=\log\sum_v p(v)e^{\beta\log(q_0(v)/p(v))}`$，则散度为 $`\beta A'(\beta)-A(\beta)`$，二阶导在 0 是 $`A''(0)`$，也就是方差。反向 KL 局部为 Pearson 卡方，平方 Hellinger 为 $`1-(\sum_v\sqrt{p(v)q_0(v)})^2`$；实现的反向曲率用了有界的相对 Pearson 替代量。

![TRSD 原论文表 1](assets/trsd-table1.png)

**表 1，PDF 第 7 页。** 从左到右看散度、构造出的分布和决定每条样本步长的曲率，三行使用同一「向老师移动」原则。SDFT 的对应基线固定使用原教师。

**实际校准与损失。** 先把每个回答各 token 曲率平均为 $`s_{f,i}`$，再做同批均值 $`\bar s_f`$；预算 $`C_B=\rho\bar s_f/2`$，因此 $`\beta_i=\mathrm{clip}(\sqrt{\rho\bar s_f/s_{f,i}},\beta_{\min},\beta_{\max})`$，实现加入数值稳定处理。$`\rho`$ 是相对预算尺度，裁剪使算法偏向批内相对校准，对每条真实散度不构成严格上界。学生最小化沿自身轨迹的平均 $`D_f(\mathrm{sg}(q_{f,\beta_i})\Vert p_\theta)`$，新目标停止求导，EMA 教师在优化步后更新。没有独立任务奖励。

**本文算例。** 学生 .8/.2，老师 .2/.8，$`\beta=.25`$。反向几何给 .65/.35，前向几何归一得约 .667/.333，平方 Hellinger 得约 .662/.338。若批均曲率 4、$`\rho=.25`$，曲率 4 的样本得 .5，曲率 16 的样本得 .25；两者都在示例裁剪范围内。

### 实现、数据、成本和实测

```text
rollouts = sample_current_student(prompts)
teacher_probs = score(EMA_teacher, prompts_with_demonstrations, rollouts)
student_probs = score(student, prompts, rollouts)
curvature = mean_over_completion_tokens(local_curvature(student_probs, teacher_probs))
beta = clip(sqrt(peer_scaled_budget / stabilized_curvature))
target = detached_geodesic_mix(student_probs, teacher_probs, beta)
update_student(mean_selected_divergence(target, student_probs))
update_EMA_teacher()
```

**原文。** 模型 Qwen2.5-7B-Instruct 和 InternLM2.5-7B-Chat，工具使用 ToolAlpaca、科学问答用 SciKnowEval 化学 L3，医疗适配用 HuatuoGPT-o1 stage 1、核验题另留。样本保留原 prompt，老师另外有示范。对照 SFT、DFT、三种相配散度的 SDFT；适配分别从同一底模起步或顺序学习三任务。表 18 用 AdamW、BF16、LR 5e-5、SDFT/TRSD 2 或 3 轮、batch 搜索 16/32/64、输入及输出上限各 1,024、EMA 更新率 .01。构造修正教师复用两侧 logits，无额外教师/学生模型前向，词表运算和缓存仍有成本。没有实测总 GPU 时或显存对照。

![TRSD 原论文表 2](assets/trsd-table2.png)

**表 2，PDF 第 8 页。** 分模型、散度和领域成对看任务准确率与原能力 IFEval。Qwen2.5 的前向 KL 医疗准确率 40.20 到 40.90，IFEval 48.56 到 60.91。只看最优会夸大收益：中位数医疗准确率 39.00，比同几何 SDFT 低。InternLM 反向 KL 医疗准确率 30.20 到 28.90，IFEval 47.29 到 51.14。

![TRSD 原论文图 3](assets/trsd-fig3.png)

**图 3，PDF 第 8 页。** 横轴三次适配后，纵向是已引入技能及 IFEval，各格是 TRSD 与对应 SDFT 的百分点差；颜色在 ±14 截断。表 3 的匹配固定系数比较检验逐样本校准，控制平均混合强度，避免把整体缩小老师信号误当成逐样本算法收益。

**边界与复现。** 曲率很大时二阶近似精度、批次构成和裁剪都会影响实际距离。IFEval 主要测指令遵从，不能代表全部原能力；顺序和数据不同可能改结论。已检查作者仓库的可运行入口、公开数据与 distil_trainer_new.py；实现用学生占比作为插值参数，对应论文教师占比的补数，并以 logsumexp 归一几何混合。复现先检查两端极限及目标 detach，再复刻同数据、同散度 SDFT 的对照。[作者代码](https://github.com/RicharMd/TRSD/tree/5657e6cea23b069b3119540bd631a9a1b8069fda) · [SDFT 作者讲解](https://self-distillation.github.io/SDFT.html) · [SDFT 官方训练器文档](https://huggingface.co/docs/trl/sdft_trainer)

<a name="paper-tapd"></a>
<a name="user-content-paper-tapd"></a>

## 5. TAPD: TTS-Guided Acoustic Policy Distillation for Paralinguistic Generation in Speech Language Models

首发 2026-11-30，arXiv:2611.36091 v1。[书目](https://arxiv.org/abs/2611.36091) · [原文及补充材料](https://arxiv.org/pdf/2611.36091v1)

### 如何给师生不同音频词表做局部反馈

**原文。** 离线合成语音做 SFT 可以教风格，但学生实际上说话时暴露的语速漂移和情感不符，仍没有直接反馈。TAPD 让学生实际说一遍，将生成的音频 token 切块并逐步累积解码，老师用自身 codec 重编码累积波形，按同一整段转写文本、参考说话声音、目标风格，算新尾部的老师 NLL。全局分数校准产生正/负信用，学生只在熵最大的若干有效音频位置应用该信用。整体仍有合成目标上的 SFT 打底。

![TAPD 原论文图 2](assets/tapd-fig2.png)

**图 2，PDF 第 3 页。** 左侧离线缓存风格要求，中间显示两套离散音频表示用波形衔接，右侧是 EMA、熵与损失。对照 Sentence-Level 给同一回答所有位置一个整句信号；TTS-GRPO 用每题三条回答给组内相对回报。

### 从波形到训练损失

令 $`x`$ 为用户提示、$`z`$ 为预处理风格指令、$`r^p`$ 为参考人员语音、$`\hat u`$ 为学生整段生成文本。学生生成有效音频 token 后分为块 $`C_i`$，除尾部合并外每块 $`K`$ 个位置。令 $`a_{\le i}`$ 为截至块 $`i`$ 的累积学生音频，$`D`$ 为学生解码、$`E_T`$ 为老师重新编码、$`\tilde a^{(i)}`$ 为编码得到的词序列、$`M_i`$ 为其长度。式 1–3：

```math
\begin{aligned}
\hat r_{\le i}&=D(a_{\le i}),\qquad
\tilde a^{(i)}=E_T(\hat r_{\le i}),\\
A_i&=\{M_{i-1}+1,\ldots,M_i\},\quad M_0=0,\\
s_i&=-\frac{1}{|A_i|}
 \sum_{u\in A_i}\log p_T(\tilde a^{(i)}_u\mid
                 \tilde a^{(i)}_{\lt u},r^p,z,\hat u).
\end{aligned}
```

$`u`$ 是老师音频位置，$`p_T`$ 是冻结老师的条件预测分布。整段老师强制打分仍使用前缀做条件，只积累新词的对数损失，平均后给每块一个标量。若前后重新编码后的早期词完全稳定，以累计 NLL 和相减再除新增长度也会得到该尾部均值；实际跨 codec 边界可能抖动，原文以当前累积前缀的尾部求分并检查重编码稳定性，不能直接用不对齐的旧累计和相减。

取此前全局滑动均值 $`\mu_t`$、标准差 $`\sigma_t`$，$`\epsilon`$ 是数值稳定量，$`c`$ 是裁剪上限，$`d`$ 是死区。式 4–5：

```math
b_i=\mathrm{clip}\!\left(\frac{\mu_t-s_i}{\sigma_t+\epsilon},-c,c\right),
\qquad
w_i=b_i\mathbf1_{\{|b_i|\ge d\}} .
```

低 NLL 才给正权重。若旧均值和方差为 $`\mu,v`$，当前批为 $`\mu_B,v_B`$，衰减率为 $`\beta`$，附录式 A13–A14 给出 $`\mu'=\beta\mu+(1-\beta)\mu_B`$、$`v'=\beta v+(1-\beta)v_B+\beta(1-\beta)(\mu_B-\mu)^2`$。这是混合分布总方差公式，末项补上两组均值差；再对方差设下限，下一步取平方根。当前分数只用更新前统计量。若每条语音都独立做标准化，即使整条表现都差也会被迫产生部分相对好块，跨回答的差别被抹去。

令 $`\bar p_\theta`$ 为学生分布在音频词表 $`\mathcal V_{\rm audio}`$ 上重归一的结果，令 $`S`$ 取单条回答有效音频位置熵 $`H_t=-\sum_v\bar p_\theta(v)\log\bar p_\theta(v)`$ 的前 $`\rho`$ 比例。$`P_i`$ 为块 $`i`$ 在原轨迹的词位置集合，$`I`$ 为含被选词的块集合，含权重为零的块。式 7–8：

```math
\begin{aligned}
\ell_i^{\rm sel}&=-\frac{\sum_{t\in P_i\cap S}\log\pi_\theta(y_t\mid y_{\lt t},x)}
                              {|P_i\cap S|},\\
L&=\frac{\sum_{i\in I}\mathrm{sg}(w_i)\ell_i^{\rm sel}}{|I|}
   +\lambda_{\rm SFT}L_{\rm SFT}.
\end{aligned}
```

$`y_t`$ 是实际采样的学生词，学生 log 概率用于反传；$`\mathrm{sg}`$ 固定信用，采样和选位也固定。$`L_{\rm SFT}`$ 是合成目标的监督损失，$`\lambda_{\rm SFT}`$ 为其权重。无有效块时第一项设 0。由采样词负 log 概率求导可知，正权重提高概率，负权重降低概率。这里是带符号的声学反馈，学生无需模仿老师词表概率。

**本文算例。** 老师旧均值 2、标准差 .5，三块 NLL 为 1.4、2.1、2.7。稳健裁剪上限 1、死区 .5 时，块信用依次 +1、0、−1。如果三个块各有一个入选音频词，学生 NLL 分别 .4、.7、1.0，蒸馏平均项为 −.2；这是带符号更新目标，整体可为负。很确定的未选词在此项无直接梯度。二项词表下 .5/.5 的熵约 .693，大于 .95/.05 的 .199。

### 训练与开销

```text
cache style instructions with the frozen text parser
for prompt with synthetic SFT target:
    response = sample_complete_student_response(prompt)
    previous_teacher_length = 0
    for audio chunk boundary:
        waveform = student_decode(cumulative_audio_tokens)
        teacher_nlls = teacher_force(waveform, same_transcript_voice_style)
        score = mean(teacher_nlls[previous_teacher_length:])
        previous_teacher_length = len(teacher_nlls)
    weights = calibrate_from_pre_update_EMA(scores)
    update_student(weighted_NLL_at_high_entropy_audio_positions + SFT)
    update_EMA_with_valid_chunk_scores()
at test: sample the trained student with the original speech pipeline
```

**原文。** 学生 Step-Audio-2-mini 约 7B，教师 CosyVoice2/3 各约 .5B；离线用 Qwen3-32B 抽风格。UltraVoice 从情感、速度、音量、组合各采 2,500 条训练，共 10,000，评测用全量测试分区。补充配置排除首块的声学损失以减少极短前缀失真。音频编码器和 adapter 冻结，其余训练；BF16 ZeRO-2、AdamW、LR 5e-6、1 轮、有效 batch 64。主结果块长 12、选半数音频位置、EMA .95、上限 1、死区 .5；每条平均 18 块，独立重编码重新评分。H.3 的相配例子用 8 张 A800 80GB，整句反馈约 4 小时、TAPD 8 小时、三轨迹 TTS-GRPO 10 小时。**本文换算。** 同时占用这些卡时约为 32、64、80 GPU 小时，包含文中列出的 rollout、评分和更新阶段，离线造数时间另计。

![TAPD 原论文表 1](assets/tapd-table1.png)

**表 1，PDF 第 6 页。** 按老师分块，TTS Teacher 行是参考声学生成。学生之间比四分区等重的 IFR 和自动 MOS：CosyVoice3 下 TAPD 68.90% 对匹配合成 SFT 63.37%，CosyVoice2 下 68.75% 对 63.69%。两者分别高 5.53、5.06 点。Gemini-2.5-Flash 判断风格是否符合指令，抽取 100 条的人评与自动判断平均一致 87.5%；分数不衡量内容的正确性。

![TAPD 原论文图 3](assets/tapd-fig3.png)

**图 3，PDF 第 6 页。** 对照正确发音和人为替换一个词后，两条曲线的差距在对应局部放大。横轴是老师侧词位置，纵轴 NLL，示例说明局部信号优于整段平均的可能性。受控局部扰动的成对分辨率超过 95%，整句风格条件的分辨率约 60–70%，测试设置不同。

![TAPD 原论文图 4](assets/tapd-fig4.png)

**图 4，PDF 第 7 页。** 两条曲线共用纵轴，蓝线对应上方块长横轴，红线对应下方熵选择比例横轴。以模型的平均 IFR 读走势。表 2 同一 CosyVoice3 下，随机选择为 62.21%，低于基于熵的 68.90%；逐句标准化 65.33%，去死区 66.62%。默认块长和选位比例应分别解释，不能由图推出其他编解码器的最佳值。

**局限与复现。** 教师 NLL 同时受内容、风格、参考音色与边界影响，局部相关性不保证任意自然场景都准确。TAPD 的累积前缀重复打分有开销；补充材料的整句一次打分对齐变体只做效率探索，不能当主结果。附录 K 说明专用代码将在论文录用后公开。官方底模与教师可用作复现实验，附录给了 NLL 边界检查、合成配置和评价提示；未核实作者单独项目页或博客。[Step-Audio2 官方实现](https://github.com/stepfun-ai/Step-Audio2) · [CosyVoice 官方实现与示例](https://github.com/FunAudioLLM/CosyVoice)

## 入门资料

- 先读原理图，理解学生在线采样、教师沿同一前缀打分，再核对前向和反向 KL 在目标中的方向。[作者 OPD 博客](https://thinkingmachines.ai/blog/on-policy-distillation/) · [TRL 官方蒸馏训练器](https://huggingface.co/docs/trl/distillation_trainer)
- 想了解 EvoHint 与 TAPD 的奖励对照，可先看组内标准化优势、概率比和裁剪怎样组合。[TRL 的 GRPO 文档](https://huggingface.co/docs/trl/grpo_trainer) · [GKD 原始论文](https://proceedings.mlr.press/v235/agarwal24a.html)
- 架构及实验素材均裁自相应版本原 PDF，图表页码与裁剪来源进入本期清单。[图表来源和页码](https://github.com/daihuangyu/papers-daily/blob/main/OPSD/2026-12-11/assets/SOURCES.md)
