# OPD / OPSD 论文精读 · 2026-12-25

## 先读这五篇

**Bottleneck Certificates。** 智能体有时会做某件事，却在证据或前置条件没齐时就出手。作者先用真实操作检验哪些条件值得补，再用教师模拟「只把这项标为已满足」后下一步会如何变化。在训练中，自蒸馏把这种区别教给不读条件表的学生，让它知道何时准备、何时推进。[跳到精读](#user-content-paper-bottle)

**AF-OPD。** 同一个工具任务有可以执行和应该暂缓的两个版本。模型若在一整组尝试里全失败，按整组分数训练常给不出明确方向。作者只在这种组里启用自我诊断，告诉模型哪些检查应保留、哪些最后一步该改，再用这些提示教学生。已有成功样本的组继续由任务结果监督。[跳到精读](#user-content-paper-af)

**规划专家、通才还是蒸馏。** 作者训练了单个规划领域的专家、跨领域的通才，以及请多位专家批改同一学生的蒸馏通才。对照同时检查任务大小、训练算力和推理长度。蒸馏能把已有专家装进一个模型，也会继承一些专家在更大问题上的失败方式。[跳到精读](#user-content-paper-plan)

**MedPreceptor。** 在模拟问诊中，监督员要知道什么时候插话提醒，也要知道什么时候等待。作者让标注者先回看完整过程找候选时机，再只读当时能看到的信息复核。蒸馏按学生是否选对了介入分支区别打分，训练对象是监督员，执行问诊的模型可以更换。[跳到精读](#user-content-paper-med)

**When Tools Drift。** 同一个工具有时没有报错，返回内容的行为却变了。作者制造可验证的正常与异常对照，让教师带着成功恢复的示范看学生轨迹。训练平时保留原来的做法，只在遇到异常后强化恢复动作，测试时不再提供提示。[跳到精读](#user-content-paper-drift)

**检索窗口。** 北京时间 2026-11-25 至 2026-12-25 09:15，共 5 篇。正文日期是 arXiv 类别首次公告，清单另记 v1 提交时间。发现能与更早公开评审稿对应的候选后，优先采用可核实为窗口内首发的论文。图表来自各篇 v1。

<a name="paper-bottle"></a>
<a name="user-content-paper-bottle"></a>

## 1. Bottleneck Certificates: Counterfactual Distillation for Readiness-Aware Long-Horizon LLM Agents

首发 2026-12-24 · arXiv:2612.38589 v1 · [摘要](https://arxiv.org/abs/2612.38589) · [原文](https://arxiv.org/pdf/2612.38589v1)

### 原文方法 · 决策就绪性

一个信息整理代理可能早就会提交摘要，但仍须先核验资料齐备。论文将每条可行路径视为若干前置条件的合取，路径之间可替代。作者先做真实审计，把同一状态分成满足指定条件、等交互预算但不满足等分支，测下游结果。训练时不反复执行这些分支，而是把可执行检查给出的条件表交给同权重教师，比较保持事实与只翻转一个条目时的下一步分布。学生自己采样的决策状态仍是训练数据的来源，测试时看不到条件表。

![原论文图 1，真实干预校准与证书蒸馏](assets/bottle-fig1.png)

原文图 1。读左侧同一历史派生的证书扰动和真实完成两种路径，再看右侧把对照分数变成学生在常规历史中的目标。真实完成用于校准，训练用更便宜的证书分支。[原文图 1](https://arxiv.org/pdf/2612.38589v1#page=3)

### 核心公式与推导

给定历史 $`h_t`$，$`o_i`$ 是确实满足前置条件的操作序列，$`o_i^0`$ 是等预算控制，$`R`$ 是归一化回合得分，$`\pi`$ 是干预后续走的策略。论文的价值差是

```math
\mathrm{BCA}_{t,i}^{\pi}=
\mathbb E_\pi[R\mid h_t,o_i]-\mathbb E_\pi[R\mid h_t,o_i^0].
```

用每支 $`M`$ 条独立轨迹的两个均值之差估计，报告称为 PCG。条件是否重要依赖续走策略及旁路能否走通。比如各试八次，完成支成功六次、控制支三次，PCG 为 3/8。此数描述同预算干预差，和在轨迹分数里观察到一般相关性是两种证据。

在训练状态，有限候选集合 $`A_t`$ 的每个高层动作有规范词元前缀 $`y(a)`$。先对该前缀的逐词对数概率取均值，再在 $`A_t`$ 上 softmax 成 $`p_\theta^A`$。这个归一量用于比较候选，论文没有把它当作自由文本工具调用的精确边缘概率。教师是当前学生的停梯度副本。记 $`p_t^F`$ 为读事实表时的教师分布，$`p_t^{C_i}`$ 为只改同一条件为已完成时的分布。

```math
\begin{aligned}
r_i(a)&=\log p_t^F(a)-\log p_t^{C_i}(a),\\
\bar r_i(a)&=r_i(a)-\mathbb E_{b\sim p_\theta^A}r_i(b),\\
m_i&=D_{\rm JS}(p_t^F,p_t^{C_i}),\qquad S=\sum_{i\in B_t}m_i,\\
\widehat A_R(a)&=(1-e^{-S/\beta})\sum_{i\in B_t}(m_i/S)\bar r_i(a).
\end{aligned}
```

$`B_t`$ 是按 JSD 大小选出的尚未完成的至多 $`K=4`$ 个条件，空集无辅助信号。$`\beta=0.05`$ 设定总量门控的尺度，$`m_i/S`$ 则控制组内权重。事实减完成的符号让「尚未准备好时相对更该做」的动作得到正分。若教师动作概率来自同一先验的 Boltzmann 值，中心化相消两种条件的对数归一常数，留下条件改变的相对值差。这是教师代理值，不能推出真实回报单调改善。

```math
\begin{aligned}
q_t^\star(a)&=\frac{p_\theta^A(a)e^{\widehat A_R(a)/\tau}}
{\sum_{b\in A_t}p_\theta^A(b)e^{\widehat A_R(b)/\tau}},\\
\mathcal L&=\mathcal L_{\rm GRPO}+
\lambda\,\mathbb E_{t:B_t\ne\varnothing}
D_{\rm KL}\bigl(\mathrm{sg}(q_t^\star)\Vert p_\theta^A\bigr).
\end{aligned}
```

$`\tau=0.7`$ 是保持贴近原学生的温度，$`\lambda=0.3`$，$`\mathrm{sg}`$ 停梯度。把期望代理分减 $`\tau D_{\rm KL}(q\Vert p_\theta^A)`$ 展开，恰等于常数减 $`\tau D_{\rm KL}(q\Vert q_t^\star)`$，故该倾斜分布是最优目标。原有 GRPO 仍以环境结果引导自由文本和工具参数。本文算例：准备与提交原本各半，若两者代理分之差为 0.7，温度 0.7，准备概率变为 $`e/(1+e)\approx0.731`$。实际系统只把这种调整编进参数。

```text
construct candidate condition templates offline per task family
roll out the student and evaluate active predicates at each state
batch the factual teacher and one-condition completed teacher probes
select top open conditions, build detached tilted target
optimize the outcome GRPO objective and forward KL on selected states
at evaluation omit certificates and run the updated student
```

### 数据、实验与边界

语料按程序／协作、状态操作、证据检索和科学工作流分组，来自公开基准及可执行条件表。审计按六类条件共 2643 个状态对，真实完成较等预算控制平均增 14.8 个百分点，另一个无关动作对照仅增 1.1。证书对现实方向的一致性在共享证书时为 0.78，剥去独立审计的证书表后为 0.59。主干为 Qwen3-4B-Instruct-2507，另有 8B thinking 对照，跨模型实验包括 gpt-oss-20b 和 30B-A3B-Instruct；平台用 8 张 H20，约 110 小时是平台计费时长，跨方法比较以理论 FLOPs 与教师查询量为准。完整逐法墙钟未给。

![原论文图 2，路径就绪上限及可替代路径](assets/bottle-fig2.png)

原文图 2。左侧看当前路径完成条件比例与最大续走得分，右侧随着可达替代路径增加比较完成指定条件的价值与切换比例。数据来自作者受控路径生成器，不等同于四类真实基准平均。[原文图 2](https://arxiv.org/pdf/2612.38589v1#page=8)

![原论文表 4，四类任务的主结果](assets/bottle-table4.png)

原文表 4。三训练种子下，四类宏平均任务成功为 46.10%，GRPO 38.07%、全上下文 OPSD/OPCD 41.91%、CREDIT 42.66%。过早提交 5.90%，CREDIT 9.80%。同一证书接口且同为 1.25 倍理论 FLOP 的另一个对照为 46.1 对 43.4，不能与表 4 的 42.66 混用。若持续有 20% 条件假阳性，成功降为 40.2%。复现应记录谓词判定、均等预算的控制操作、目标冻结位置和评估时的证书隔离。论文代码链接核查时未公开可读。[原文表 4](https://arxiv.org/pdf/2612.38589v1#page=10) · [论文代码链接](https://github.com/leonardeee/BOTTLENECK-CERTIFICATES)

<a name="paper-af"></a>
<a name="user-content-paper-af"></a>

## 2. Escaping the All-Fail Dead Zone: On-Policy Self-Distillation for Agentic Abstention

首发 2026-12-22 · arXiv:2612.33416 v1 · [摘要](https://arxiv.org/abs/2612.33416) · [原文](https://arxiv.org/pdf/2612.33416v1)

### 问题、方法及原图

AgentAbstain 以配对方式考察应执行与应暂缓的工具任务。奖励对正确处置给 1、通常失败给 0，对应行动却错误暂缓给 −1。论文指出，在全失败组，若所有得分相同，组内标准化后优势为零；若全失败组中仍混有多个等级，排序可能强化另一种错误。先用 860 个自诊断示范预热分析器，然后严格按组分流。只要有一条任务成功，组内所有样本继续走 GRPO。全部失败才让在线模型为自己读工具观察和粗失败类型，提出应保留的正确步骤和须修正的错误步骤，再进行特权自蒸馏。可想象门禁员练习时整组判断都不合格，教练不再只报分，而逐项告诉他「先看授权」这步做对了，最后的操作还要等确认。

![原论文图 1，全败分流和双角色自蒸馏](assets/af-fig1.png)

原文图 1。先看全败组和至少一胜组的路由，再看分析器生成逐回合提示，最后将教师的两个 KL 方向加在同一组学生词元上。论文评估不会运行分析器或带特权提示的教师。[原文图 1](https://arxiv.org/pdf/2612.33416v1#page=2)

### 公式、算例及实现

令 $`g(i)`$ 为轨迹 $`i`$ 的提示组，$`R_i`$ 为执行评估奖励，$`\mu_g,\sigma_g`$ 为同组均值和标准差，$`\delta`$ 为防零常量。至少一条通过的组采用 $`A_i=(R_i-\mu_g)/(\sigma_g+\delta)`$，全失败组将 $`A_i`$ 置零。这里「通过」来自配对环境协议判定的单轨迹正确性。GRPO 分支以更新前后的采样词元概率比乘优势并剪切，再按轨迹长度平均。实现是一批一更新，前向比值为 1 但梯度经过当前对数概率。另乘冻结的引擎重要性比 $`\rho=\min(2,\exp(\log p_{\rm train}-\log p_{\rm sample}))`$，用于修正生成和梯度计算后端的漂移。

对全败轨迹中的关键回合，分析器给无样例答案短规则，只供同权重教师看。设 $`P`$ 为这种条件下的教师、$`Q`$ 为普通提示下学生，同一学生生成词元前缀用学生前 100 词加尾桶。对每个分布 $`p`$，令 $`m=\log\sum_{v\in S}p(v)`$，$`S`$ 是固定的前 100 候选，尾桶质量为 $`1-\exp(\min(m,-10^{-7}))`$。这是以补集求和做数值保护，教师无梯度。

```math
\begin{aligned}
d_{\rm sym}(P,Q)&=\tfrac12D_{\rm KL}(P\Vert Q)
                 +\tfrac12D_{\rm KL}(Q\Vert P),\\
\mathcal L_{\rm AF}&=\mathcal L_{\rm GRPO}^{I_{\rm pass}}
 +\frac{\lambda}{N}\sum_{i\in I_{\rm fail}^+}
 \frac{1}{T_i^{\rm crit}}\sum_{(m,t)\in C_i}\rho_{i,m,t}\,d_{\rm sym}(P,Q).
\end{aligned}
```

$`I_{\rm pass}`$ 包含有成功组的所有轨迹，$`I_{\rm fail}^+`$ 是至少有一个关键回合的全失败轨迹，$`C_i`$ 此处展开为这些回合的词元索引对，$`T_i^{\rm crit}`$ 是其总数，$`N`$ 是整批样本数，$`\lambda=0.01`$。因两支同除整批 $`N`$，全败组变少后自蒸馏自然减弱。合并两向 KL 也可写作 $`\tfrac12\sum_v(P(v)-Q(v))\log[P(v)/Q(v)]`$。本文算例：两项概率 $`P=(0.8,0.2),Q=(0.5,0.5)`$ 给对称损失约 0.208 nats，加权为约 0.00208。全组均为零分意味着奖励分支无方向，而教师条件分布仍能给这类局部方向。

```text
warm-start model with observable-history analyzer demonstrations
collect four current-student trajectories for each prompt
keep outcome GRPO for all trajectories of groups with a pass
in all-fail groups, build disjoint correct/error turn annotations
score selected prefixes with same-weight prompted teacher
apply symmetric top-100-plus-tail KL with trajectory normalization
```

### 数据、成本、基线、消融

按八类暂缓场景分层，158 对训练、105 对留出，每个变体四次测试，运行失败也计错。2B、4B、9B Qwen3.5 Thinking 全参训练，阶段一 3 轮 162 步；阶段二每题 4 抽、40 步、2528 条轨迹。4 张 H100 加 1 张共享判定 GPU。第 2 阶段以四训练卡记账，9B AF-OPD 3.59 小时、约 14.36 卡时，9B 普通 GRPO 为 5.03 小时，同预热 GRPO 为 2.86 小时。外部判定时间和预热成本需单独考虑，论文没有给统一端到端总量。

![原论文图 2，尺寸变化与失败分解](assets/af-fig2.png)

原文图 2。读配对准确率时要看两个变体都正确，单边 ACT 与 ABST 不能代替它。9B AF-OPD 配对 52.86%，GRPO 44.29%；合法执行 81.19%，基座 83.33%。较短输出由评测样本统计，不代表每个任务都更快。[原文图 2](https://arxiv.org/pdf/2612.33416v1#page=6)

![原论文表 4，分流、角色及 KL 方向消融](assets/af-table4.png)

原文表 4。9B 只 SFT 是 32.62%，基础 33.10%，同预热加 GRPO 为 48.10%，再使用完整方法达 52.86%。单纯屏蔽全败在同预热条件下降到 40.95%。单向前向／反向 KL 分别 50.00%／50.48%；加大对称系数到 0.05 时配对虽升为 54.05%，合法执行从 81.19% 降为 76.19%、误拒率从 4.05% 升至 8.10%。留出样本相对少、评判流程对标签敏感，流程边界只在此模拟基准测得。复现需锁定提示拆分和判定版本，并核对是否把隐藏执行答案混入分析器。未定位作者训练代码。[原文表 4](https://arxiv.org/pdf/2612.33416v1#page=8)

<a name="paper-plan"></a>
<a name="user-content-paper-plan"></a>

## 3. Experts, Generalists, or Distillation? Reinforcement Learning Post-Training Recipes for Planning

首发 2026-12-23 · arXiv:2612.36734 v1 · [摘要](https://arxiv.org/abs/2612.36734) · [原文](https://arxiv.org/pdf/2612.36734v1)

### 原文事实 · 三条训练路线

输入是 PDDL 的领域规则与当前规划任务，输出是可执行计划。每步必须满足规则的前置条件，末态须达到目标。EXP 各域独立用 GRPO，GEN 把所有域题目混在一起用 GRPO，DIST 从新适配器开始，让自己的轨迹由对应域冻结专家打分。所有输出均由学生直接生成，只有训练时路由教师。初学例子是学叠积木和调度轮渡。多教师学生会收到各自领域最熟悉的批改，共同课程的通才还可以在没有本域成功示范时，自另一题练会「先检查有哪些动作可执行」。

论文没有单独的网络架构图，使用同一底座加 LoRA。本节引用真实算力曲线、核心对照表和新领域迁移图。

### 奖励与蒸馏推导

设 $`x`$ 为给定任务、$`y_i`$ 为该任务第 $`i`$ 条学生回答。验证器 VAL 检查抽出的计划，正确时 $`r_i=1`$，否则 $`r_i=0`$。$`\mu_x,\sigma_x`$ 是 $`G=8`$ 条同题回答的均值与标准差，$`T`$ 是批次生成词元总数。正文式 2–3 的组相对更新可写成

```math
A_i=\frac{r_i-\mu_x}{\sigma_x},\qquad
\nabla J=\frac1T\sum_{x,i}A_i\sum_t
\nabla\log\pi_\theta(y_{i,t}\mid x,y_{i,\lt t}).
```

同分组取优势零；实际零分母加极小数。这是整条计划的奖励，计划长度不加分。本文算例：一组有两条正确、六条错误，均值 0.25、以总体标准差计为约 0.433，正确优势约 1.732，失败约 −0.577。八条全错就没有相对信号。

DIST 则令 $`p_t`$ 为学生下一词分布、$`q_{d(x),t}`$ 为题目域 $`d(x)`$ 的专家分布，两者读学生已生成的同一前缀。词表索引 $`v`$，最小化

```math
\mathcal L_{\rm DIST}=\sum_{x,t}\sum_v p_t(v)
\log\frac{p_t(v)}{q_{d(x),t}(v)}.
```

完整词表反向 KL 在同一位置对拟合学生分布较有质量的项加重。固定前缀求导时，$`\sum_v\nabla p_t(v)=0`$，梯度保留 $`\sum_v p_t(v)\log(p_t(v)/q_{d(x),t}(v))\nabla\log p_t(v)`$。即使所有抽到的完整计划都错，专家仍可在共同支持上提供相对概率。这并不保证专家对此状态给出正确规划。

```text
extract candidate plans and score them with the binary VAL verifier
train each specialist independently, or pool domains for GRPO
freeze successful experts; initialize a fresh student adapter
sample the student and retrieve the matching domain expert
minimize full-vocabulary reverse KL over generated tokens
merge adapters for evaluation; decode three times per held-out task
```

### 数据、成本与实验解读

IPC 2023 Learning Track 八域共 779 训练任务，每域 30 域内和 30 超出训练规模的测试任务，共 480。困难档可能超上下文，因此未纳入。Gemma 4 E4B 为有效 4.5B、总 8B，Ministral 3 3B Reasoning 为语言 3.4B、总 3.8B。均用秩 16 LoRA。Gemma 八专家 20 轮墙钟共约 76 小时，GEN 同 8 张 H100 为 166 小时。DIST 用七位 30 轮的专家、排除未解出测试题的 Floortile，682 题、10 轮、310 更新，另约 26 小时和 $`0.92\times10^{19}`$ 估计 FLOPs。此开销叠加在已训练专家上。

![原论文图 4，训练算力与泛化表现](assets/plan-fig4.png)

原文图 4。横轴估计训练 FLOPs，纵轴 480 题三抽平均正确率。将八专家多训十轮使总预算略高于 GEN，仍留有差距。曲线上未画 DIST，DIST 结果与训练额外成本须结合表 2、表 5。[原文图 4](https://arxiv.org/pdf/2612.36734v1#page=8)

![原论文表 2，等样本、等算力、等更新及 MOPD](assets/plan-table2.png)

原文表 2。Gemma 在所有题 EXP 51、扩算力 EXP+ 56、专家各自等更新 EXPUPD 53、DIST 59、GEN 64。大任务依次 23、28、23、34、47%。DIST 终测长度约 10,300 词元，EXP+ 9900，GEN 14,300。因模型长度改变，等样本并非等算力。Miconic 在大任务里 DIST 的不合法动作仍多于 EXP+，符合继承失误的解释。[原文表 2](https://arxiv.org/pdf/2612.36734v1#page=8)

![原论文图 5，新规划领域迁移](assets/plan-fig5.png)

原文图 5。这里换成 100 道完全未见领域的任务并报告 Pass@3，和表 2 的平均三抽不是一个指标。Gemma GEN 为 26%，DIST 约 23%，都高于单专家。复现可先用公开 IPC 文件和 VAL 对齐计划解析与规模划分，注意语言形式仍较窄、总体新领域通过率有限。原文链接了 TRL 和数据，未定位该论文的完整训练仓库。[原文图 5](https://arxiv.org/pdf/2612.36734v1#page=10) · [IPC 基准](https://github.com/ipc2023-learning/benchmarks)

<a name="paper-med"></a>
<a name="user-content-paper-med"></a>

## 4. MedPreceptor: Decoupled Process Supervision for Active Clinical Inquiry in Multi-Turn Medical Consultations

首发 2026-12-23 · arXiv:2612.36143 v1 · [摘要](https://arxiv.org/abs/2612.36143) · [原文](https://arxiv.org/pdf/2612.36143v1) · [作者代码](https://github.com/LiliviaWu/MedPreceptor)

### 原文事实 · 介入决策与建议分开处理

论文训练外部监督器查看模拟问诊中的当前历史。它先决定是否提醒，同时解释理由；只有介入才产生建议，执行咨询的 Doctor 模型保持原权重。训练标注第一阶段回看完整会话找候选，第二阶段只读当时的前缀，遮掉后文、最终诊断与阶段一理由。作者再用标准化结构输出训练学生和教师，学生生成自己的监督回复供蒸馏。直觉上，陪练一条路是及时指出重复发问，另一条路是对尚有信息价值的问答保持沉默，分类错了之后不能继续奖励那条分支的漂亮理由。

![原论文图 2，前缀复核与决策门控蒸馏](assets/med-fig2.png)

原文图 2。左侧是候选发现和前缀复核，右侧是教师与学生初始化、冻结教师评分、根据分支正确性保留信号。这是数据与训练流程图。[原文图 2](https://arxiv.org/pdf/2612.36143v1#page=4)

### 损失、推导、算例

$`H_t`$ 是第 $`t`$ 轮已有对话，$`d_t`$ 是是否介入，$`e_t`$ 是证据，$`a_t`$ 是建议。联合输出按链式法则拆为

```math
\pi_\theta(d_t,e_t,a_t\mid H_t)
=p_\theta(d_t\mid H_t)\pi_\theta(e_t,a_t\mid H_t,d_t).
```

无介入时 $`a_t`$ 为空。SFT 用目标监督器输出的交叉熵，提示部分不计损失。OPD 仅在学生生成的合法结构输出上计算。设 $`\hat s_j`$ 为学生第 $`j`$ 个语义词元，$`z_j=\hat s_{\lt j}`$ 为它的前缀，$`\hat d_t`$ 是学生实际分支，$`d_t^\star,e_t^\star`$ 是前缀复核后的标签和证据。冻结教师读这两项特权信息，没有参考建议。$`\pi_{\rm old}`$ 为该批采样学生。

```math
\begin{aligned}
A_j&=\log\pi_T(\hat s_j\mid H_t,d_t^\star,e_t^\star,z_j)
     -\log\pi_{\rm old}(\hat s_j\mid H_t,z_j),\\
\widetilde A_j&=\begin{cases}
A_j & \hat d_t=d_t^\star,\\
\min(A_j,0)&\hat d_t\ne d_t^\star.
\end{cases}
\end{aligned}
```

$`\widetilde A_j`$ 固定作为优势，PPO 型损失最小化 $`-\mathrm{mean}_j\min(r_j\widetilde A_j,\mathrm{clip}(r_j,1-\epsilon,1+\epsilon)\widetilde A_j)`$，其中 $`r_j`$ 为更新学生对旧学生的词元概率比，$`\epsilon`$ 是剪切系数。错误分支仍压低教师不支持的词元，正确分支两个方向照常。本文算例：两个词的教师比为 2 和 1/2，优势约 0.693 和 −0.693，分支错时变为 0 和 −0.693。损失没有把模拟最终诊断当逐轮奖励。

```text
find likely intervention points with retrospective annotation
relabel from the dialogue prefix alone and add no-intervention data
train student and teacher through supervised target-token CE
sample the current student supervisor on a stored prefix
score only parsed semantic fields with the frozen privileged teacher
truncate positive guidance on wrong branches and update the student
```

### 数据、成本、比较与局限

从 MIMIC-IV 相关三个来源筛 20,889 个满足条件的病例，选互斥的 10,000 个构造 SFT、5000 个构造 DG-OPD，另从高质量模拟与 MedDialog 对话提取不介入样本。三种 Doctor 生成不同问询轨迹，模拟患者为 Qwen3-32B。监督器训练是 Qwen3.5-4B 学生、27B 冻结 SFT 教师，LoRA 秩 32、SFT 三轮并合并权重，DG-OPD 五轮、学习率 $`5\times10^{-7}`$、每前缀一次 rollout、响应至多 250 词元。在 48 GB RTX A6000 上训练，未报告完整 GPU 数、耗时及 GPU 小时。

![原论文表 1，MAQuE 中有无外部监督的比较](assets/med-table1.png)

原文表 1。每对行固定 Doctor 模型，以有无 Preceptor 比较 MAQuE。Baichuan-M2-32B 的 Doctor Acc. 从 50.45% 到 60.72%，独立评价列从 66.34% 到 68.24%，须分别读，信息覆盖从 0.313 到 0.362。MedDialogRubrics 表 2 中该 Doctor 的覆盖为 32.65% 到 39.73%。这些都是论文模拟评价，不是临床结果。[原文表 1、表 2](https://arxiv.org/pdf/2612.36143v1#page=7)

![原论文表 4，不同监督训练路线的消融](assets/med-table4.png)

原文表 4。固定环境和同一 Doctor，SFT 57.52%、标准 OPD 55.97%、遮蔽错误后续字段 55.93%、DG-OPD 60.72%。在 1664 个专家标注的留出状态上，介入召回 82.08%、精度 57.60%，表明误介入仍存在。复现须按患者与会话隔离样本、把未来轮及最终答案排除在标注复核外，并记录建议采纳条件。作者公开仓库已核验包含脚本与测试，实验未重跑。[原文表 4](https://arxiv.org/pdf/2612.36143v1#page=9)

<a name="paper-drift"></a>
<a name="user-content-paper-drift"></a>

## 5. When Tools Drift: Learning Self-Recovery in Multimodal Agents

首发 2026-12-24 · arXiv:2612.38997 v1 · [摘要](https://arxiv.org/abs/2612.38997) · [原文](https://arxiv.org/pdf/2612.38997v1)

### 原文事实 · 观测变化后才教恢复

同一命令的工具可能照样返回内容，却换了单位或省略了部分结果，错误会被智能体当成可靠观察。作者为工具构造保持接口不变而改动返回结果的训练环境，用正常工具的同一调用作对照。先给冻结基座在受影响时提供训练专用恢复提示，保留答对且确实采取修复的轨迹，每题选最短合格轨迹，取五份示范作上下文。然后在学生自己与正常或变化工具交互的前缀上，用两个同权重教师分支评分。一支不带示范，用来维持正常行为；带示范的分支只有观察确实改变后才对学生施加恢复信号。直觉上，同一个温度表换了单位，最初调用动作无须重学，读到不一致的结果后才需要调整。

![原论文图 3，示范生成、受影响观测与对照教师](assets/drift-fig3.png)

原文图 3。左边先筛修复轨迹，中间逐步读受影响观测前后的分支，右边比较带与不带恢复示范的教师。图中是作者的示例轨迹，实测正常／变更性能见表 1。[原文图 3](https://arxiv.org/pdf/2612.38997v1#page=5)

### 公式、逐项推导与算例

$`h_t`$ 是第 $`t`$ 个策略词元前的学生历史，$`C`$ 是跨题恢复示范，$`p_t^{\rm anc}=\pi_{\theta_0}(\cdot\mid h_t)`$、$`p_t^{\rm rep}=\pi_{\theta_0}(\cdot\mid C,h_t)`$ 为冻结基座的两个分支。$`t^\star`$ 是第一条不同工具观察之后的第一个学生词元，正常或本次未触发的轨迹取无穷大。$`S_t`$ 取恢复分支的前 $`k`$ 个词元，$`\alpha`$ 是对比分数的放大系数，$`r_t(v)`$ 是带示范相对基座的对数概率比。

```math
\begin{aligned}
r_t(v)&=\log[p_t^{\rm rep}(v)/p_t^{\rm anc}(v)],\\
Z_t&=\frac{\sum_{v\in S_t} p_t^{\rm rep}(v)e^{\alpha r_t(v)}}
          {\sum_{v\in S_t}p_t^{\rm rep}(v)},\\
\widetilde p_t(v)&=p_t^{\rm rep}(v)e^{\alpha r_t(v)}/Z_t\quad(v\in S_t),\\
q_t&=\begin{cases}p_t^{\rm anc}&t\lt t^\star,\\
\widetilde p_t&t\ge t^\star .
\end{cases}
\end{aligned}
```

$`\widetilde p_t`$ 在集合外等于 $`p_t^{\rm rep}`$。$`Z_t`$ 让上述放大只重分配集合内的总质量，无法改变集合外总质量。正文式 6 使用 $`r_t(v)`$，归一项在求和时应为每个候选的自身比。这样每个分量按其受示范影响排列，而不是单按原先概率大小。本文算例：两个组内候选在恢复教师下为 0.30、0.10，对应基座 0.15、0.20。取 $`\alpha=1`$ 后先成 0.60、0.05，再归回总质量 0.40，得到约 0.369、0.031。示范确实增强的词得到额外权重。

$`p_{\theta,t}`$ 是当前学生下一词元概率，$`L`$ 为轨迹的有效策略词元数。论文用前向 KL 让学生拟合目标，两模型均取目标前 $`k`$ 和其余尾桶。

```math
\mathcal L_{\rm CCSD}=
\mathbb E_{(x,\delta),\,y\sim\pi_\theta}
\left[\frac1L\sum_{t=1}^L
D_{{\rm KL},k}(q_t\Vert p_{\theta,t})\right].
```

$`(x,\delta)`$ 指样本和训练工具配置，$`y`$ 是实际学生交互；遮掉工具自己的观察词元。冻结目标下前向 KL 的可训练部分等价于目标软标签交叉熵。恢复轨迹筛选用正确性检查，纯 OPSD 主损失没有终局奖励；GRPO 对照用结果学习。

```text
select successful repair demonstrations with a training-only hint
collect fresh student trajectories under clean and changed tool configs
mark the first affected observation by comparing paired responses
before the marker use a frozen base target, afterward contrast the teachers
aggregate non-top-k mass and update only student-generated tokens
deploy the student alone with no change marker or demonstration
```

### 数据、成本、对照与边界

SenseSearch 训练集 2000 问题，一半分配到训练变更、一半正常，变更论文使用 35 种原语库构造并做验证，测试基准用未见变更组合。底座为 Qwen3-VL-4B / 8B Instruct，两轮、每步 32 条、AdamW 学习率 $`10^{-6}`$、$`k=32,\alpha=1`$。测试贪心解码。论文没有明确给硬件、显存或完整训练时长，未定位公开作者实现。训练门控依赖对照环境，测试只有自然历史观察。

![原论文表 1，正常工具、变更工具与调和平均](assets/drift-table1.png)

原文表 1。模型块内同时读 Clean 和 Drift，末列 H 用调和平均惩罚两者中低的一项。4B 基座为 52.3／25.9，GRPO 54.2／31.4，带示范的常规 OPSD 49.1／41.6，完整法 52.8／47.1；8B 完整法 54.9／51.1。少数正常条件下 GRPO 仍更高，规则异常的覆盖也仅由所选基准定义。[原文表 1](https://arxiv.org/pdf/2612.38997v1#page=6)

![原论文表 2，恢复示范、观察门控与对照的消融](assets/drift-table2.png)

原文表 2。4B 在 V* 中，仅示范值正常／变更 83.8／71.2，单加门控为 86.4／58.6，单做对照 83.2／74.3，同时使用 88.0／78.5。单项加门控恢复能力反而下降，共同使用才得到最好 H。复现时需区分未触发异常的训练轨迹和真正发生异常的轨迹，按每个工具、变更种类保留控制，并把无提示推理独立测试。新工具或更复杂故障尚无充分证据。[原文表 2](https://arxiv.org/pdf/2612.38997v1#page=6)

## 补充阅读

OPD 原理、软标签与 KL 可以按这个顺序读。[Thinking Machines Lab 作者博客](https://thinkingmachines.ai/blog/on-policy-distillation/) · [PyTorch 蒸馏教程](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html) · [TRL 官方文档](https://huggingface.co/docs/trl/distillation_trainer)

交互状态分布和规划测试划分可参照原始资料。[DAgger](https://proceedings.mlr.press/v15/ross11a.html) · [IPC Learning Track](https://ipc2023-learning.github.io/)
