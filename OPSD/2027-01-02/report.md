# OPD 与 OPSD 论文精读 · 2027-01-02

## 先读这五篇

**截断后的自蒸馏。** 常规蒸馏会鼓励学生多用老师偏好的词。论文发现，把过大的逐词损失封顶后，训练反而会压低这些词，并把概率分给其他候选。作者把这种压低作用和学习老师偏好拆开比较，再改变它们发生的位置，判断到底是哪一部分带来了早期收益。[跳到精读](#user-content-1-turning-disagreement-into-supervision-clipped-token-suppression-in-on-policy-self-distillation)

**推理来不及收尾。** 给短预算小模型找一位爱长篇推理的老师，可能让学生还没写答案就用完篇幅。作者把失败拆成「没结束推理」和「结束了仍答错」，再逐项测试换损失、延长训练、压缩老师和只蒸馏答案。最后用学生自己的答案反馈训练它及时收尾，判断能恢复多少表现。[跳到精读](#user-content-2-overthinking-contagion-collapse-finite-budget-thinking-mode-distillation-failure-and-zero-teacher-rl-recovery)

**把手册教进模型。** 健身课程生成器每次读长手册仍会违反规则。团队先用问答和偏好数据打底，再让学生用长短两种提示自己写。老师读手册和通过质检的参考稿，再给这些学生草稿逐词打分。通用任务中，师生阅读同一提示，让训练尽量维持其他能力。[跳到精读](#user-content-3-keepaceai-15-better-workout-design-by-internalizing-domain-expertise)

**转人工之前先问清楚。** 客服代理可能没问出关键信息，就写库或转人工。作者回到做出这个决定之前，从同一个对话前缀另走一条路，只提示先问客户或查记录。完整对话结束后，训练用两条路的成绩差奖励更好的分支，并用有无提示时的逐词分差纠正原来那一步。[跳到精读](#user-content-4-prevent-preventing-premature-handoff-in-service-agents)

**模拟对话的失败点评。** 总分只能告诉模型一场对话做得怎样。作者让模拟用户在结束后给点评，只对低分且点评可用的对话，让同一个模型读点评后重看自己最后的回复。对照实验发现，较小模型可能被这种反馈拖累，最大模型主要体现为更早达到较好的分数。[跳到精读](#user-content-5-learning-from-its-own-critique-dynamic-rich-feedback-alignment-in-multi-turn-dialog)

北京时间检索窗口为 2026-12-02 至 2027-01-02 09:15，入选 5 篇。图表裁自论文原 PDF，页码从首页计。数值算例均为本文演示。

<a name="user-content-1-turning-disagreement-into-supervision-clipped-token-suppression-in-on-policy-self-distillation"></a>

## 1. Turning Disagreement Into Supervision: Clipped-Token Suppression in On-Policy Self-Distillation

arXiv 首次公告 2027-01-01。未查到作者发布的训练代码。[提交记录](https://arxiv.org/abs/2612.50068) · [原文 v1](https://arxiv.org/pdf/2612.50068v1)

**问题与方法。** 自蒸馏即便不给老师参考答案也可能提高表现。作者固定学生采样机制、独立改变教师附加文本和损失，比较分歧有多大、哪些词被裁剪、被裁后如何更新。原文图 1（PDF 第 2 页）左边是老师和学生读同一段学生前缀的路径，右边按裁剪集合是否包含学生的首选词，展示首选词怎样下降或上升。

![原论文图 1，局部分歧如何进入裁剪损失](assets/clip-fig1.png)

**公式与推导。** $`x`$ 是题目，$`C`$ 是仅教师可见的文本，$`y_{\lt t}`$ 是学生采样的已生成前缀。记学生概率 $`p=\mathrm{softmax}(z)`$，教师概率 $`q`$ 固定。$`v`$ 枚举词表，$`d(v)=q(v)\log[q(v)/p(v)]`$ 是该词对前向 KL 的贡献，可以为负。普通 FKL 为 $`\sum_v d(v)`$，裁剪损失为 $`\sum_v\min(d(v),\tau)`$，默认 $`\tau=0.05`$。设 $`A=\{v:d(v)>\tau\}`$，$`B`$ 为其余词，$`q(B)=\sum_{v\in B}q(v)`$。

```math
-\frac{\partial\ell_{\rm clip}}{\partial z_v}
=\mathbf1_{v\in B}q(v)-q(B)p(v).
```

在集合固定的局部，封顶项梯度为零。对其余项用 $`\partial\log p(u)/\partial z_v=\mathbf1_{u=v}-p(v)`$，即可得到上式。被裁词仍出现在归一化分母中，故其 logit 下降，总下降量为 $`\kappa=p(A)q(B)`$。定义 $`p_A,p_B,q_B`$ 为在相应集合上归一化、集合外取零的概率。写 $`p=p(A)p_A+p(B)p_B`$，代入并整理得到两路负梯度。

```math
\begin{aligned}
g_{\rm sup}&=\kappa(p_B-p_A),&
\ell_{\rm sup}&=-q(B)\log p(B),\\
g_{\rm pref}&=q(B)(q_B-p_B),&
\ell_{\rm pref}&=q(B)D_{\rm KL}(q_B\|p_B).
\end{aligned}
```

第一路把质量从裁剪集迁出，第二路只改变未裁剪集内部相对偏好。加入并减去 $`q(B)p_B`$，两路相加还原上式。每个被裁词都满足 $`q(v)>p(v)`$，故 $`q(B)\le p(B)`$，$`\|g_{\rm sup}\|_1=2p(A)q(B)\le2p(A)p(B)\le1-\sum_v p(v)^2\le H(p)`$。中间两项来自两次独立采样落在不同集合的概率最多等于抽到不同词的概率，最后用 $`1-u\le-\log u`$ 逐词平均得到。学生越确定，抑制上限越低。

**本文算例。** 三词学生 $`p=(0.60,0.25,0.15)`$，教师 $`q=(0.75,0.15,0.10)`$。第一词的损失贡献约 0.167，所以只裁第一词。原始 FKL 的第一词负梯度为 +0.15，裁剪后为 −0.15。两条其它词合计上升 0.15。直接看「第一项被置为常数」会漏掉归一化分母的这次更新。

```text
当前学生为 16 道题各生成一条新回答
冻结教师加额外上下文，师生同前缀打全词表分
按词计算 KL 贡献与裁剪标志，对有效响应位置求平均
诊断时只在触发处切换屏蔽、抑制、偏好匹配或完整裁剪
评测时直接使用学生，无参考提示
```

**训练、成本与复现。** 主实验 Qwen3-4B-Instruct-2507，BF16 基座、FP32 rank 32 LoRA，alpha 64，学习率 $`5\times10^{-6}`$，采样上限 8192。迁移实验用 OLMo-3-7B-Think。程序生成的 Reasoning Gym 任务包括最短路、真假话和 Countdown，另测 AIME24、AIME25、HMMT25。最短路通过图上合法性和广搜最短距离验分，训练目标无环境奖励。每个程序化任务评测 256 题，采样五次，数学采样 16 次。训练成本涉及全词表的两次评分，文中未给 GPU 小时。

![原论文表 2，最短路中切换抑制与偏好匹配](assets/clip-table2.png)

表 2（PDF 第 5 页）同一中性教师提示下读 “mask” 到 “suppression” 的变化，恢复抑制使正确率增加 8.44 个百分点，完整裁剪 78.36%，屏蔽 69.69%，FKL 68.44%。继续训练时结果可逆转，附录在最短路报告后期裁剪准确率回落。从同样高熵的区域挪走抑制位置也损害结果，说明熵值只界定上限。表 4（第 7 页）横向区分参考解答和中性提示，且程序化任务取第 20 步、数学取第 40 步。用两个种子、固定题序复现时，应记录触发频率、训练步数、按题成对区间与响应长度。

![原论文表 4，跨任务与模型的裁剪组件消融](assets/clip-table4.png)

<a name="user-content-2-overthinking-contagion-collapse-finite-budget-thinking-mode-distillation-failure-and-zero-teacher-rl-recovery"></a>

## 2. Overthinking Contagion Collapse: Finite-Budget Thinking-Mode Distillation Failure and Zero-Teacher RL Recovery

arXiv 首次公告 2027-01-01。已查到作者库的训练源码、测试和审计结果。[原文 v1](https://arxiv.org/pdf/2612.49677v1) · [作者代码与结果](https://github.com/Chosen-David/overthinking-contagion-collapse)

**问题与机制。** 短推理预算下，若评分规则要求在预算内结束思考，学会老师的长反思会让小学生经常来不及答题。作者审计反向 KL、前向 KL、JSD、仅保留已收尾轨迹、提高教师停止词概率、压缩教师和仅蒸馏答案等对照，然后用长短感知奖励训练学生。原文图 1（PDF 第 2 页）左侧的实色条与浅色条分别对应 MATH-500 正确率和未闭合率，右侧对照贪心和官方采样。论文是实验审计，原文用结果图展示对照。

![原论文图 1，有限预算下的蒸馏失败及强化学习对照](assets/occ-fig1.png)

**公式与推导。** 在学生前缀上，标准 Exact-RKL 为 $`\sum_v p_S(v)\log[p_S(v)/p_T(v)]`$，$`p_S,p_T`$ 为师生下一词概率。训练主张需要区分选择了怎样的前缀和同一前缀会不会收尾。令 $`T`$ 是第一次有效结束思考的步，$`B`$ 是总预算，$`h_\pi(t\mid x)=\Pr_\pi(T=t\mid T\ge t,x)`$ 是在题目 $`x`$ 上尚未结束时本步结束的概率。

```math
S_\pi(B\mid x)=\prod_{t=1}^{B}[1-h_\pi(t\mid x)],\qquad
\mathrm{Acc}_\pi(B)=[1-S_\pi(B)]\,\mathrm{CAcc}_\pi(B).
```

每步未结束的条件概率相乘得到生存率 $`S_\pi`$，后式对题目汇总，$`\mathrm{CAcc}`$ 是规定预算内闭合时答对的条件概率。对前缀取平均得到 $`h_\pi(t\mid x)`$。两策略比较时，先让新旧模型对同一个旧策略前缀集合计算平均收尾概率，差值是给定前缀的行为变化。然后把新模型从旧前缀分布换到自己的前缀分布，第二个差值是访问状态变化。两项相加得到总差，固定前缀的观察结果不能独自归因整条轨迹。

```math
\phi(L)=\mathrm{clip}\!\left(\frac{L_{\max}-L}{L_{\max}-L_{\min}},0,1\right),
\qquad
r(y)=\begin{cases}
 1+\alpha\phi(L), & c=1,\ v=1,\\
 0, & c=1,\ v=0,\\
 -\gamma, & c=0 .
\end{cases}
```

$`L`$ 是推理长度，$`L_{\min},L_{\max}`$ 是奖励区间，$`c`$ 表示闭合，$`v`$ 表示验证是否正确。默认 $`\alpha=0.55,\gamma=0.40`$。SelfSup 用同组已闭合答案的众数代替外部验证，至少重复两次才作为目标。将同组奖励按均值和标准差标准化后裁剪到 ±2，得到 $`A_i`$。全组均未闭合时用原文描述的负优势回退。实际按每条响应 token 数归一化，用 $`-A_i\log\pi_\theta+\beta(\exp(\Delta)-\Delta-1)`$ 优化，$`\pi_\theta`$ 是学生，$`\Delta`$ 是固定初始模型与学生的 log 概率差并裁剪，$`\beta=0.03`$。原文指出温度与 nucleus 采样使这个实现带近似偏差。

**本文算例。** 若 100 题中有 45 题按时闭合且其中 33 题正确，条件正确率约 73.3%，整体只有 33%。另一模型闭合 20 题、其中 13 题正确时，虽然闭合后仍有 65% 准确率，严格成绩只有 13%。比较两个指标能判断主要损失出在何处。

```text
学生采样，按预算标注闭合、答案和推理长度
审计组用各档教师在学生前缀上计算蒸馏损失
恢复组按正确性或组内众数与长度计算奖励
评测同一检查点的 1k、2k、4k 预算及官方采样
```

**实验与边界。** 训练池为 GSM8K 与 MATH 的 14,659 题，评测六个基准。主要师生对是 Qwen3 4B → 0.6B 和 8B → 1.7B。论文主对照每臂 BF16 单加速器 1 小时，有两小时 OPD 等例外。表 2（第 6 页）相同 2048 token、贪心条件下，0.6B 基线 33.4%，Exact-RKL 13.0%，未闭合率从 55.0% 到 79.6%。JSD 为 15.4%，只用非思考版教师在答案区监督为 36.8%，后者同时改变了老师模式和监督区域。SelfSup-Budget-GRPO 三种子平均 49.0%，有验证器的 Budget-GRPO 为 49.2%。图 2（第 5 页）先看左图同预算未收尾的比例，再读右图横轴 token 成本与纵轴正确率。闭合率受严格解析规则影响，且部分 OPD 配置仅跑一颗种子，延长到多轮训练或更高上下文能否复现仍不确定。代码公开，报告未独立复跑。

![原论文图 2，收尾生存率及准确率与长度的关系](assets/occ-fig2.png)

![原论文表 2，模型规模、预算和基线对照](assets/occ-table2.png)

<a name="user-content-3-keepaceai-15-better-workout-design-by-internalizing-domain-expertise"></a>

## 3. Keepace.ai 1.5: Better Workout Design by Internalizing Domain Expertise

arXiv 首次公告 2026-12-30。此处读首次公开的 v1，关注模型训练和实验设计。未查到完整训练实现、权重及内部质检数据的公开发布。[原文 v1](https://arxiv.org/pdf/2612.46160v1)

**问题与机制。** 团队希望让 27B 生成器学会稳定的课程设计规则，同时遵守每次请求的个性化条件。先补指令遵循能力，再训练领域任务，并通过手册问答的 DPO+ 打底。最终 OPSD 有三类训练行。手册问答行让老师多看规则和标准答复，生产行让老师多看完整指南和质检通过稿，锚点行给师生相同上下文。图 4（PDF 第 13 页）从上到下看多出的材料、冻结 Stage 4a 教师、使用学生草稿前缀的更新。图中三栏对应这三类行。

![原论文图 4，问答、生产和锚点三路 OPSD](assets/keep-fig4.png)

**公式与推导。** $`x,x^+`$ 是学生和教师提示，$`\theta_0`$ 是冻结的 Stage 4a 参数，$`\theta`$ 含学生 LoRA。学生采样 $`y\sim\pi_\theta(\cdot\mid x)`$，$`P_t=\pi_{\theta_0}(\cdot\mid x^+,y_{\lt t})`$ 与 $`Q_t=\pi_\theta(\cdot\mid x,y_{\lt t})`$ 同时预测同一学生位置。$`M_t=(P_t+Q_t)/2`$ 是两分布均值，原文式 (3) 的对称 Jensen–Shannon 损失为

```math
\mathcal L_{\rm OPSD}=\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}
  \left[\frac{1}{|y|}\sum_{t=1}^{|y|}
  \frac{D_{\rm KL}(P_t\|M_t)+D_{\rm KL}(Q_t\|M_t)}{2}\right].
```

$`|y|`$ 是学生回答的 token 数。把教、学分布代入混合分布后展开两个 KL，可写成 $`H(M_t)-[H(P_t)+H(Q_t)]/2`$，即混合的不确定性减去原两分布不确定性的平均。两路相同则为零。对采样过程停止梯度，只更新学生概率。质检在生产参考稿形成时使用，OPSD 步依赖分布差，早先的 GRPO 则是独立阶段。

**本文算例。** 若在一个写作选择上老师分配 $`P=(0.8,0.2)`$，学生 $`Q=(0.4,0.6)`$，混合为 $`(0.6,0.4)`$，两项 KL 约 0.092 和 0.081，损失约 0.086 nats。换到训练前师生同提示的锚点，两项都是零，只有后续行为漂移才产生监督。

```text
从 Stage 4a 冻结教师，学生挂可训练 LoRA
构建问答、生产和普通任务三路提示对
当前学生先从自己的提示生成，教师依据特权提示逐词重评分
用 JSD 更新，合并 LoRA，生产只调用学生
```

**数据、成本和实验。** 使用 Qwen3.8-27B。阶段 4b 包括 1431 条手册问答、970 条生产调用、1160 条能力锚点，来自 380 条去重生产请求中的 330 份过检课程。生产行约三分之二给学生短提示。rank 64、alpha 128，298 步、2 轮、batch 24，温度 0.7，响应最多 2048 token。附录说明整套训练用 8 张 A100，未披露 4b 的独立 GPU 小时。160 条 Course-Gen-Hard 请求上，Stage 4a 全提示/短提示的首稿过检为 63.1%/33.1%，最终为 76.5%/74.2%，旧发布全提示是 63.6%。图 5（第 17 页）同一行比较长短提示的横轴过检率，右侧是差值。消融表 7 固定 4a 和问答、锚点后，仅全提示训练是 78.1%/46.3%，仅短提示是 51.3%/75.6%，混合保留两种使用方式。63 条测试请求共享训练字段组合，原文另报 97 条未重合子集。内部质检、私有请求和参考生成会限制独立复现，手册问答准确率较低也表明逐词蒸馏的收益主要体现在写作行为。

![原论文图 5，训练阶段与提示依赖程度](assets/keep-fig5.png)

<a name="user-content-4-prevent-preventing-premature-handoff-in-service-agents"></a>

## 4. PREVENT: Preventing Premature Handoff in Service Agents

arXiv 首次公告 2026-12-30，论文列为 WSDM 2027 短文。作者所列代码库在本次访问中返回 404，无法确认公开内容。[原文 v1](https://arxiv.org/pdf/2612.45922v1) · [论文 DOI](https://doi.org/10.1145/3862322.3877545) · [原文所列代码](https://github.com/ldilab/prevent)

**问题与机制。** 用户可能只说最初的方案。知道政策和备选方案的是代理，但它需要询问或查记录才能判断该转人工还是自己处理。PREVENT-Hint 从首次未获必要信息即试图做不可逆操作的回合分叉。它用一条提醒让学生尝试先收集信息，并继续与同一个环境交互。成果更好的分支提供结果差；同一提示还帮助教师衡量原失败动作里的词。图 1（PDF 第 2 页）左上展示原始基准用户主动交代信息，左下红、绿两条是新版基准中早转和先问的结果，右上比较换基准后的通过率。图中的 84% 到 22% 是该图的比较口径，表 1 的平均多次通过率另行计算。

![原论文图 1，早转人工与询问分支构成](assets/prevent-fig1.png)

**公式与推导。** $`C_t`$ 是第 $`t`$ 轮上下文，$`\tau`$ 是完整对话。最终状态检查和行为记录检查分别由 $`\mathbf1_{\rm state},\mathbf1_{\rm record}`$ 表示。奖励为 $`R(\tau)=(\mathbf1_{\rm state}+\mathbf1_{\rm record})/2`$，标准 GRPO 优势 $`A=(R-\mu)/\sigma`$ 用同一任务多条轨迹的均值 $`\mu`$ 和标准差 $`\sigma`$ 归一。找到过早操作前的回合 $`t^*`$，追加提示 $`h`$，采样新回复并过滤仍立即操作的分支。后续把提示移除，生成分支 $`\tau^h`$。两个额外信号为

```math
\begin{aligned}
A^h &= R(\tau^h)-R(\tau),\\
\Delta_k &=\log p(y_k\mid C_{t^*},h,y_{\lt k})
           -\log p(y_k\mid C_{t^*},h_0,y_{\lt k}),\\
A'_k &= A + \mathbf1_{A^h>0}\,\alpha\,\mathrm{clip}(\Delta_k,-c,c).
\end{aligned}
```

$`h_0`$ 是占位消息，$`y_k`$ 是原轨迹该回合的第 $`k`$ 个词，$`p`$ 为同策略重打分。用占位消息控制增加消息本身的影响。$`\alpha`$ 决定幅度，$`c`$ 是裁剪范围。$`A^h`$ 分配到分支该回合起的 token，分支的训练前向使用普通上下文。两条轨迹共享此前状态，因此回报差反映这次改走分支后的净结果，仍包含后来采样及模拟用户的波动。有效分支的门控使「老师只是得到了一句话」不足以触发额外监督。

**本文算例。** 原对话只过状态检查得 0.5，分支两个检查都过得 1，于是分支优势 0.5。若原转人工动作中某词在有提示时概率为 0.2、占位时为 0.5，差值 $`\log(0.2/0.5)\approx-0.916`$。取演示参数 $`c=0.5,\alpha=0.2`$，原优势减少 0.10。若分支只有 0.5 分，该词附加优势为 0。

```text
每题采样多条普通对话，记录必需信息的取得时间
失败时回退到早行动回合，添加先问或先读的提示
筛掉仍即刻行动的分支，运行其余分支直到终止
用回报差更新分支，对原失败词加经门控提示差
部署时直接使用学生策略，无回放分叉
```

**数据、成本与结果。** 改写 τ²-bench 为航空、零售、电信共 301 题，186 训练、115 评测，原始种子任务隔离。主要学生为 Qwen3.5-9B 非思考版，另测 4B，Qwen3.8-27B-FP8 模拟用户。verl 训练 20 步，每步 32 题各 6 条，评估每题八次、三种子。表 1（第 4 页）的 pass^k 是同题 k 次全部成功，报告 k=1、2、3 平均；PREVENT-Hint 41.8，GRPO 27.2，PSP 29.1，Tree-GRPO 26.9，过早操作率 17.3%。改用随机分叉为 37.4，换占位提示为 33.6。表 2 报 58M token 对 GRPO 50M，时长 9.3 对 7.3 小时，硬件与完整成本未确认。回放复现要依赖同一环境状态，按固定句匹配必要信息的指标也会受到模拟用户措辞影响。

![原论文表 1，主要结果与决策回合、提示消融](assets/prevent-table1.png)

<a name="user-content-5-learning-from-its-own-critique-dynamic-rich-feedback-alignment-in-multi-turn-dialog"></a>

## 5. Learning From Its Own Critique: Dynamic Rich-Feedback Alignment in Multi-Turn Dialog

arXiv 首次公告 2026-12-30。原文标注 NeurIPS 2026 BiAlign Workshop，会议工作坊时段也在本期窗口内。12 月 30 日是可核验的 arXiv 公告日期。未查到作者公开的本实验训练仓库。[原文 v1](https://arxiv.org/pdf/2612.45732v1) · [NeurIPS 官方会期](https://neurips.cc/Conferences/2026/Dates)

**问题与机制。** 当代理的每句回复都会改变下一轮用户状态时，一次终局分数很难说明问题出在何处。团队在英语版 RLVER 模拟环境中，用冻结用户模型维护隐藏状态、产生下一句，并给文字点评。每条对话由角色描述和开场白初始化，最多八轮。失败且点评可用时，同一策略附加点评后为学生已生成的末轮可见回复打分。图 1（PDF 第 1 页）从上方的策略—模拟器循环往下看，成功直接走 GRPO，失败走 GRPO 加自蒸馏。评估只让代理看对话历史。

![原论文图 1，模拟对话与失败路由](assets/dialog-fig1.png)

**公式与推导。** $`e_T`$ 是模拟对话结束的隐藏状态，初始 $`e_0=30`$，范围 0–100。奖励为 $`R_i=\max(e_T/100,0)`$，$`i`$ 是一条对话。$`A_i=(R_i-\bar R)/s_R`$ 为同组四条采样的相对优势，$`\bar R,s_R`$ 为其均值和标准差。$`\rho_{i,t}=\pi_\theta(y_{i,t}\mid x_i,y_{i,\lt t})/\pi_{\rm old}(y_{i,t}\mid x_i,y_{i,\lt t})`$ 是新旧策略对相同采样 token 的概率比。在 GRPO 负损失里取 $`\min(\rho A_i,\mathrm{clip}(\rho,0.8,1.2)A_i)`$ 后按 token 平均，裁剪限制新旧策略差得太大时的收益。

```math
\begin{aligned}
p_{it}&=\pi_\theta(\cdot\mid x_i,y_{i,\lt t}),\\
q_{it}&=\mathrm{sg}\!\left[\pi_\theta(\cdot\mid x_i\oplus f_i,y_{i,\lt t})\right],\\
\mathcal L_{\rm hybrid}&=0.5\mathcal L_{\rm GRPO}
   +\frac{0.5}{|\mathcal M|}\sum_{(i,t)\in\mathcal M}D_{\rm JS}(p_{it}\|q_{it}).
\end{aligned}
```

$`\pi_\theta`$ 是当前策略，$`x_i`$ 是普通对话上下文，$`f_i`$ 为模拟器点评，$`\oplus`$ 是附加，$`\mathrm{sg}`$ 停止教师梯度。$`\mathcal M`$ 仅含 $`R_i\lt0.75`$、英文点评有效、且属于最后回复可见文本的 token 位置。教师按前 20 个候选裁出共同词表，师生在各自保留质量上归一化。JSD 是两者到混合分布的平均 KL，普通成功轨迹继续由 GRPO 提供标签。没有参考模型 KL 或熵奖励。掩码把同组奖励和逐词监督覆盖到不同粒度，不能把点评误读为密集真实人类奖励。

**本文算例。** 一条轨迹终局状态 40，则 $`R_i=0.40`$，有有效点评便进入蒸馏。假设某位置限制在两种表述，师生对下一词概率分别为 $`(0.75,0.25)`$ 和 $`(0.50,0.50)`$，其 JSD 约 0.034 nats。把两者比例移向相同预测会减小损失。另一条状态 80 的轨迹即使也有点评，仍只进入组相对奖励支路。

```text
按角色和开场词初始化英语模拟用户
每题采四条对话，记录终局分数和有效点评
失败回合仅取最后回复的可见词，带点评同模型重评分
用共享 top-20 的 JSD 与 GRPO 更新
用相同模拟器和隔离角色测所有训练检查点
```

**数据、成本和结果。** 英译数据 500 个训练角色，每个 16 个开场，共 8000 行，验证用 100 个隔离角色。模拟器与评分模型固定为 Qwen3.8-27B-FP8。训练 Qwen3-8B、14B、30B-A3B、32B，共 8 组各 100 步，32 提示乘 4 轨迹，单种子 42。未披露每组 GPU 小时。图 2（第 4 页）读纵轴 SDPO 相比 GRPO 的平均差，从 8B 到 32B 四数依次 −2.4、+0.5、+1.7、+1.8 个百分点，误差是相邻检查点相关校正后的标准误。32B 达到 0.70 的步数是 50 对 75，但最终 0.714 对 0.718。去掉点评支路就是主要对照，还对 415 条旧模型失败做同提示与加点评的配对筛查。8B 的最终差不能当成通用规模阈值。训练与评测依赖同一模拟器，无真实用户验证，复现需锁定角色、种子、回复清洗规则和判分模板。

![原论文图 2，各模型量级的相对收益及组内不确定性](assets/dialog-fig2.png)

## 检索与延伸阅读

按 arXiv 分类公告、提交/修订记录、去版本 ID、DOI、规范地址、题名和所有历史清单核对。PREACT 和 FS-OPSD 在窗口前已有会议评审公开记录，未用后来的 arXiv 首发补入。昨日已收录的候选论文即使仍在窗口内也跳过。按作者发布可见范围查验代码。本期未独立重跑论文训练。

- 初学回顾软目标和交叉熵。[PyTorch 官方知识蒸馏教程](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html)
- 理解怎样在学生自己的轨迹上采样与训练。[Thinking Machines 作者技术博客](https://thinkingmachines.ai/blog/on-policy-distillation/) · [TRL 蒸馏训练器文档](https://huggingface.co/docs/trl/distillation_trainer)
- 查看分组优势、比值裁剪和采样配置。[TRL 官方 GRPO 文档](https://huggingface.co/docs/trl/grpo_trainer)
