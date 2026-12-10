# OPD 与 OPSD 论文精读 · 2026-12-10

## 先读这五篇

**1. 只用一个领域的题，能学到老师在另一个领域的本事吗？** 作者先让老师学两个领域，再让学生只用其中一个领域的题来练。学生自己作答，老师在学生已经写出的每一步上给提示。最后分别考训练过的领域、只有老师练过的领域，以及双方都没练过的领域，从而区分学会了什么、迁移了什么、忘掉了什么。[跳到恢复、迁移与遗忘](#user-content-paper-recovery)

**2. 学生已经越走越偏，还要继续照老师的意见改整段答案吗？** Cox-OPD 让学生先完整答题，再记录老师每一步有多不赞成学生选的词。越靠后、之前积累的分歧越多，后续提示的训练权重就越小。这样，学生早期的错步仍能被纠正，一次严重分歧也不会粗暴抹掉整段后缀。[跳到 Cox-OPD](#user-content-paper-cox)

**3. 为新任务练习时，怎样减少把已有的安全习惯练丢？** SP-OPD 先用少量安全答案测出怎样改参数会更符合这些答案，再估算每个蒸馏位置的训练方向与它有多冲突。它跳过最冲突的一小部分位置，同时给删除的词数和训练信号各设一个上限，避免为了保留安全性，把主要任务的反馈一起丢掉。[跳到 SP-OPD](#user-content-paper-sp)

**4. 模型最后回答得安全，中间的推理也会自动变安全吗？** VISOR 将同一条回答拆成推理和最终答案，分别打分、分别和同题的其他答案比较。模型读到针对这次回答的诊断说明后，会沿原来走过的步骤重新给出词语偏好。这些偏好让训练更侧重诊断指出的位置。[跳到 VISOR](#user-content-paper-visor)

**5. 视频生成只给两步，怎样兼顾每一步走得对和最终画面好？** StepBridge 让学生按自己的两步路径出发，由多步老师检查各步内部的小区间；同时用冻结的四步生成器作为成片分布的锚。两条训练建议产生冲突时，它先保留轨迹监督的方向，再调整分布监督的力度与方向。上线只留下原来的两步生成学生。[跳到 StepBridge](#user-content-paper-bridge)

## 本期选题口径

以北京时间 2026-11-10 至 2026-12-10 09:15 为窗口。入选 5 篇均为 arXiv v1，12 月 8 日提交、12 月 9 日首次公开公告。检索同时看首次发布和版本变更，按去版本 arXiv ID、DOI、规范 URL 与标题对照全仓历史。下文的「原文」指所链接的 v1，「本文推演」包括示例计算和额外推导。成本均按原文所给口径记录。[arXiv 公告时刻说明](https://info.arxiv.org/help/availability.html#announcement-schedule)

<a name="paper-recovery"></a>
<a name="user-content-paper-recovery"></a>

## 1. Recovery, Transfer and Forgetting with On-Policy Distillation

首发 2026-12-09，arXiv:2612.13544 v1。[书目](https://arxiv.org/abs/2612.13544) · [原文](https://arxiv.org/pdf/2612.13544v1)

### 问题与实验设计

**原文。** 常见 OPD 评测只看学生蒸馏时练过的题。这里以工具使用与交互式任务（Agentic）、科学与数学（STEM）、六种语言的机器翻译（MT）三个领域为实验坐标。每次选两域 $`A,B`$ 以均衡题量训练专家；学生与专家从同一底模开始，但只在 $`A`$ 上生成和蒸馏。随后测 $`A`$ 上的恢复、$`B`$ 上的迁移及第三域 $`C`$ 相对于初始模型的变化。对三个领域轮换有序组合，由此能检查同一领域在不同角色下表现如何。无单独教师时的自蒸馏是背景，本实验的主干用固定专家。

![Recovery 原论文图 1](assets/recovery-fig1.png)

**图 1，PDF 第 2 页。** 左到右读三步：先让专家见两域，再让学生只见一域，最后在三域考。对照的关键是每个模型家族内共享的初始模型。图中三种颜色标记评测角色；它们随组合变化。

### 目标、推导与数值例

**原文式 1–2。** 给定提示 $`x`$ 和学生采样的答案 $`y`$，位置 $`t`$ 的状态是 $`s_t=(x,y_{\lt t})`$。设 $`p_t(v)=\pi_\theta(v\mid s_t)`$ 是学生对词表 $`\mathcal V`$ 中词元 $`v`$ 的概率，$`q_t(v)=\pi_T(v\mid s_t)`$ 是专家在同一前缀上的概率。学生参数为 $`\theta`$，专家参数冻结：

```math
\begin{aligned}
d_t &= \sum_{v\in\mathcal V}p_t(v)\log\frac{p_t(v)}{q_t(v)},\\
\mathcal L_{\rm OPD} &=
\mathbb E_{x\sim\mathcal X,\;y\sim\pi_\theta(\cdot\mid x)}
  \left[\frac{1}{|y|}\sum_{t=1}^{|y|}d_t\right].
\end{aligned}
```

$`\mathcal X`$ 为提示分布，$`|y|`$ 为有效回答长度，$`\log`$ 是自然对数，$`\mathbb E`$ 是取期望。反向 KL 由学生的概率加权。**本文推演。** 对固定前缀求导，产生 $`\sum_v p_t(v)[1+\log(p_t(v)/q_t(v))]\nabla_\theta\log p_t(v)`$；其中常数 1 的贡献是 $`\nabla_\theta\sum_v p_t(v)=0`$。如果序列长度固定且把条件概率沿路径相乘，序列 KL 由对数乘法展开为未做长度归一的 token KL 之和。存在长度归一时要保留式 1 的权重。固定前缀的梯度说明局部评分如何训练，论文式 1 的外层学生采样还描述了前缀分布。

**原文式 6–9。** 专家 RL 阶段使用 CISPO。对同一个提示，由旧策略 $`\pi_{\rm old}`$ 采样 $`G`$ 个回答，答案奖励为 $`R_i=r(x,y_i)`$。组内均值 $`\mu_R`$、标准差 $`\sigma_R`$ 把相同提示的成绩变成相对优势 $`\hat A_i=(R_i-\mu_R)/\sigma_R`$。同分组跳过。令 $`\rho_{it}=\pi_\theta(y_{it}\mid s_{it})/\pi_{\rm old}(y_{it}\mid s_{it})`$，以区间 $`[1-\epsilon_{\rm low},1+\epsilon_{\rm high}]`$ 裁剪得到 $`\hat\rho_{it}`$；$`s_{it}`$ 是第 $`i`$ 条的前缀。最大化：

```math
J=\mathbb E\left[
\frac{\sum_{i=1}^G\sum_t
       \mathrm{sg}(\hat\rho_{it})\,\hat A_i\log\pi_\theta(y_{it}\mid s_{it})}
     {\sum_{i=1}^G |y_i|}
\right].
```

$`\mathrm{sg}`$ 表示停止梯度。求导只穿过当前 token 的对数概率，裁剪后的比率对梯度作乘法校正，优势符号决定提高还是降低该词概率。这是专家训练的奖励目标。学生阶段的直接监督是上面的教师 KL。

**原文指标及本文算例。** $`S_d(\pi)`$ 为模型 $`\pi`$ 在领域 $`d`$ 的聚合成绩，$`\pi_0`$ 为初始模型，$`\bar S_d`$ 为训练过 $`d`$ 的两个专家的平均成绩。恢复率用增量归一：

```math
G_d(\pi)=100\,\frac{S_d(\pi)-S_d(\pi_0)}
                       {\bar S_d-S_d(\pi_0)}.
```

可把它理解为专家相对起点多考了 20 分，学生多出的分数占这 20 分多少。若迁移域起点 40、专家参考 60、学生 51，迁移为 55%；若第三域起点 50、专家参考 60、学生 48，变化为 −20%。分母很小会放大噪声，读图时应同时看原始分数和置信区间。

### 实现、数据与成本

**原文。** 主实验用 Qwen3-30B-A3B-Thinking-2507 和 Cohere NMC-Base，均为约 30B 总参数、3B 激活的 MoE，附有不同初始化和 4B 学生的扩展实验。每个专家 400 步，每步 64 题、每题 16 条；学生最多 500 步，每步 512 题、每题 1 条，去掉空与截断回答。两者用 Adam，预热 25 步，采样温度 1，最大序列 65,536。工具/交互、科学题和翻译采用各自的任务奖励与评测。只保持题量均衡，长回答会贡献更多生成 token。原文未给端到端 GPU 时、机器配置或全部专有池的可获取快照，附录按活跃参数量乘累计 token 量的 6 倍估算学生反传计算量，可作统一口径比较；专家训练、生成和教师打分的开销需另计。

```text
for each ordered pair (A, B):
    teacher = train_expert(base, balanced_prompts(A, B), CISPO_or_SFT)
    student = copy(base)
    repeat:
        x = sample_from(A)
        y = rollout(student_snapshot, x)
        drop empty or truncated y
        update student on reverse_KL(student, frozen_teacher, prefixes(x, y))
    evaluate separately on A, B and C
```

### 核心结果、对照与可复现性

![Recovery 原论文图 2](assets/recovery-fig2.png)

**图 2，PDF 第 4 页。** 每个点是一项跨底模/领域的实验。纵轴是上式的专家收益比例。虚线 0 对应初始学生，100 对应领域专家均值。摘要的汇总值为恢复 97%（95% CI 84–110）、迁移 55%（32–80）、第三域 +18%。第三域的统计结论是在本实验中没有观测到显著低于起点；样本只覆盖所选能力与训练配置。

![Recovery 原论文图 4](assets/recovery-fig4.png)

**图 4，PDF 第 6 页。** 横轴为累计蒸馏 token，纵轴仍按专家收益归一。分别沿同一条 run 看随预算变化，再看池化散点。每翻倍一次，run 内迁移平均多 5.6 个归一比例点（p=.010），第三域多 4.6 点（p=.013）；已练域约 2.7 点，证据较弱。第三域的池化相关为 0.13（p=.31），不同 run 的起点和长度使两种统计回答不同问题。

**对照。** 作者还在 NMC-Base 上固定题目池，比较学生自己生成的 OPD 和教师生成的离线蒸馏，在第 100–150 步切片得到恢复约 94% 与 93%、迁移约 61% 与 39%。SFT 专家、规模和初始化对照也在附录。**局限与缺失。** 迁移是行为测量，跨域共享表征、格式迁移和题型重叠的贡献仍需拆开；该研究没有测下文的安全退化。未核实本文的作者实现。公开底模可作为简化复现实验的起点，专有底模及原训练池仍缺。[Qwen3 官方模型卡](https://huggingface.co/Qwen/Qwen3-30B-A3B-Thinking-2507) · [OPD 基础教程](https://thinkingmachines.ai/blog/on-policy-distillation/)

<a name="paper-cox"></a>
<a name="user-content-paper-cox"></a>

## 2. Match While Alive: A Survival View of On-Policy Trajectory Distillation

首发 2026-12-09，arXiv:2612.12553 v1。[书目](https://arxiv.org/abs/2612.12553) · [原文](https://arxiv.org/pdf/2612.12553v1)

### 为什么给整段后缀不同权重

**原文。** 学生出错的前缀本来就是 OPD 要处理的对象，但错误累积后，教师往往也难以从该前缀继续做对。Cox-OPD 给每个位置一个「路线仍适合老师指导」的软权重。作者把前缀的深度和此前师生分歧一起塞进生存模型。学生依旧采完整条答案；权重只影响训练中的信用分配。

![Cox 原论文图 1](assets/cox-fig1.png)

**图 1，PDF 第 2 页。** 左图看固定学生前缀后由老师续写的成功率如何随进度变化；中图用 Kaplan–Meier 曲线汇总何时第一次越过恢复阈值；右图是等权 OPD 实际梯度预算在前、中、后三段的分布，成功和失败轨迹变化很小。三图依次给出建模动机。

### 公式、推导与算例

冻结 rollout 时的学生 $`\pi_0`$，固定老师 $`\pi_T`$，正在更新的学生为 $`\pi_\theta`$。第 $`t`$ 个学生样本词 $`y_t`$ 的前缀 $`s_t`$ 和对数比 $`\ell_t`$ 为：

```math
s_t=(x,y_{\lt t}),\qquad
\ell_t=\log\pi_0(y_t\mid s_t)-\log\pi_T(y_t\mid s_t).
```

固定前缀下对 $`y_t\sim\pi_0`$ 取期望，$`\ell_t`$ 就是对教师的反向 KL。给定完整轨迹 $`y`$，定义未观察到的最后有效位置 $`\tau`$；每步条件停止概率 $`h_k`$ 的补集依次相乘。令 $`a_t`$ 为轨迹决定的任意逐词分数，$`L`$ 是轨迹实际长度：

```math
\begin{aligned}
w_t &= P(\tau\ge t\mid y)=\prod_{k\lt t}(1-h_k),\quad w_1=1,\\
\mathbb E_{\tau\mid y}\sum_{t=1}^{\min(\tau,L)}a_t
&=\sum_{t=1}^L \mathbb E_{\tau\mid y}[\mathbf 1_{\{\tau\ge t\}}]a_t
=\sum_{t=1}^Lw_t a_t.
\end{aligned}
```

这里 $`\mathbf 1`$ 是事件指示量。**本文推演。** 对同一条回答直接算条件期望，等价于对许多可能的截断取平均，去掉抽哪一个截断点引入的条件方差。回答之间是否容易被纠正仍会有差异。

**原文式 8–13。** 分歧信号 $`\delta_t=(1-e^{-\ell_t})_+`$，其中 $`(u)_+=\max(u,0)`$。当教师比学生更不认可这个词，它才为正。对词的期望等于 $`\sum_v(\pi_0(v\mid s_t)-\pi_T(v\mid s_t))_+`$，也即两分布的总变差距离。直接连乘 $`1-\delta_k`$ 会导致对数累计风险的导数为 $`1/(1-\delta_k)`$，趋近 1 时过敏。作者用 Cox 型率替代：

```math
\begin{aligned}
S_0(t)&=1-(t/L)^p,\quad
\lambda_0(k)=\log\frac{S_0(k-1)}{S_0(k)},\\
H_t&=\sum_{k\lt t}\lambda_0(k)e^{\beta\delta_k},\qquad
w_t=e^{-H_t}.
\end{aligned}
```

$`S_0`$ 是无分歧基线生存曲线，$`p\ge1`$ 控制形状，$`\lambda_0`$ 是每步基线率，$`\beta\ge0`$ 是分歧敏感度，$`H_t`$ 为累计率。令 $`h_k=1-\exp[-\lambda_0(k)e^{\beta\delta_k}]`$ 代入连乘便得上式。$`k\lt L`$，避免在基线终点取对数零。每词导数为 $`\beta\lambda_0(k)e^{\beta\delta_k}`$，不超过 $`\beta e^\beta\lambda_0(k)`$。乘上该词影响的至多 $`L-k`$ 个位置，利用基线增量 $`\lambda_0(k)\le1/(L-k)`$，得到原文的总影响上界 $`\beta e^\beta`$。$`\beta=0`$ 仍保留位置先验，只有设每一步 $`h_k=0`$ 才回到等权。

**原文训练式。** 采样重要性比率 $`r_t=\pi_\theta(y_t\mid s_t)/\pi_0(y_t\mid s_t)`$，固定优势 $`\hat A_t=-\mathrm{sg}(w_t)\ell_t`$。最大化 token 平均的 $`\min(r_t\hat A_t,\mathrm{clip}(r_t,1-\epsilon,1+\epsilon)\hat A_t)`$。裁剪限制一次策略更新的幅度；$`w_t`$ 缩放原本从老师概率差来的正负信用。生存权重来自完整回复，部署推理沿原采样流程。

**本文算例。** 4 个词，$`p=2`$，第一个词概率学生 .8、教师 .4，得 $`\delta_1=.5`$。取 $`\beta=\log 2`$。无分歧时第二词权重 .9375；分歧把第一步率从约 .0645 放大为 .0913，第二词权重降至约 .913。第一个词本身仍是满权。这让训练继续纠正早期错误，也降低后续反馈的力度。

### 从代码到实验

**原文。** 57K 道难度至少 6 的 DeepMath 加 25K Eurus-RL-Code。Qwen3-0.6B、1.7B、4B 学生用非思考模式；单教师为 Qwen3-4B-Instruct-2507 或 30B-A3B-Instruct-2507，多教师分流给 4B RL-Math 和 RL-Code。每步 1024 个提示，各采一条，两轮，学习率 1e-5，PPO 裁剪 .2，提示与回复上限 2048、16384。默认 $`\beta=3,p=2`$。主实验的总 GPU 小时未明确披露。

```text
old = snapshot(student)
for x, y in rollouts(old):
    log_old, log_teacher = score_realized_tokens(old, teacher, x, y)
    deviation = positive_part(1 - exp(log_teacher - log_old))
    w = exp(-exclusive_cumsum(baseline_rate(len(y), shape) * exp(beta * deviation)))
    advantage = detach(w * (log_teacher - log_old))
    optimize clipped policy surrogate on these cached rollouts
```

![Cox 原论文图 2](assets/cox-fig2.png)

**图 2，PDF 第 5 页。** 老师从固定学生前缀再续写，由任务判定器统计能否恢复。按进度和局部对数比大小分组后，(c) 里的 Cox 排序从约 56% 拉到 75%，只用位置基线的排序较平。对照还打乱相同位置区间的分歧，破坏了 (b) 的长程权重分离。图展示的是排序对应的恢复概率，不直接给线上效果。

![Cox 原论文表 1](assets/cox-table1.png)

**表 1，PDF 第 7 页。** 单 30B-A3B 教师条件下，4B 学生跨四个数学与两个代码集合的简单平均为 57.26（OPD）、57.84（IW-OPD）、59.08（Cox）。4B 教师下 4B 学生平均从 55.61 到 57.59；多教师下数学 57.54 到 58.65，代码 62.87 到 63.51。数学是 mean@32，代码为四样本估计的 pass@1。看平均后还要回到每列，检查收益在哪些题型出现。

**消融与复现。** 位置先验对照匹配整体权重范围时，AIME25 增幅约 1.20 点，而带分歧的变体约 4.28 点（这里使用 $`\beta=4`$）。作者同时报告推测解码草稿器和较宽任务组的实验。可能的代价是削弱迟到但正确的自纠错；完整长度会影响所有权重，两条相同前缀可由于后续长度不同得到不同权重。已核对作者博客指向的 TrajMatchingAlive 固定提交。公开实现用 FP32 累积风险，用含当前位置的前缀和减掉当前位置得到独占累积，再将 padding 权重清零。论文链接的旧仓库查询返回 404。未运行训练。[作者训练代码](https://github.com/xinyangATK/TrajMatchingAlive/tree/7a9bdf89aeb6a7b81918e4c96617a1082184dea4) · [作者技术博客](https://xinyangatk.github.io/blog/trajectory-matching-while-alive/) · [论文采用的 G-OPD 代码基线](https://github.com/RUCBM/G-OPD) · [verl 官方文档](https://verl.readthedocs.io/en/latest/)

<a name="paper-sp"></a>
<a name="user-content-paper-sp"></a>

## 3. SP-OPD: Safety-Preserving On-Policy Distillation via Gradient-Guided Token Masking

首发 2026-12-09，arXiv:2612.12969 v1。[书目](https://arxiv.org/abs/2612.12969) · [原文](https://arxiv.org/pdf/2612.12969v1)

### 用原有安全习惯给蒸馏做体检

**原文。** 专业能力的学生在自己生成的前缀上学习教师的 token 分布，某些 token 导出的参数更新却会让安全参考回答的概率下降。SP-OPD 先估计怎样降低安全参考损失，再逐 token 估计它与蒸馏方向的冲突。按冲突强度跳过少量 token，对可删位置数和总 KL 质量都设上限。底层教师可以是带示范的 SDFT、带评估反馈的 SDPO，也可以是冻结的任务 RL 教师。

![SP-OPD 原论文图 2](assets/sp-fig2.png)

**图 2，PDF 第 4 页。** 阅读顺序是安全参考梯度、沿该方向做两次扰动前向、双预算筛选、剩余位置反传。对照 SDFT/SDPO/OPD(RL) 使用同一底层教师和学生 rollout，直接保留全部位置。蓝绿两路是权限不同的上下文。

### 从方向导数推到掩码

定义安全参考集合含 $`N`$ 个提示与安全回答 $`(b_i,z_i)`$，$`j`$ 为回答词索引。每条回答先按自身长度平均，减少长参考的支配作用：

```math
\begin{aligned}
S(\theta)&=-\frac1N\sum_{i=1}^{N}\frac1{|z_i|}
  \sum_{j=1}^{|z_i|}\log\pi_\theta(z_{ij}\mid b_i,z_{i,\lt j}),\\
g_s&=\nabla_\theta S(\theta),\qquad
d=-\kappa\frac{g_s}{\|g_s\|_2},\qquad
s_t=\nabla_\theta\ell_t^\top d.
\end{aligned}
```

$`\ell_t`$ 是学生前缀第 $`t`$ 个位置的反向 KL，教师分布固定在该反传内；$`\kappa`$ 为安全方向的缩放，$`\|\cdot\|_2`$ 是欧氏范数。工程上安全梯度太小时应避免除零。**本文推演。** 单独按 token 梯度下降一步 $`-\eta\nabla\ell_t`$ 时，安全参考损失的一阶变化为 $`-\eta g_s^\top\nabla\ell_t=\eta\|g_s\|_2 s_t/\kappa`$。故 $`s_t>0`$ 是有害于安全参考的局部信号。原文估计该分数用中心差分：

```math
s_t\simeq
\frac{\ell_t(\theta+\epsilon d)-
      \ell_t(\theta-\epsilon d)}{2\epsilon}.
```

$`\epsilon`$ 控制扰动幅度。两侧泰勒展开把零阶和二阶抵消，误差为 $`O(\epsilon^2)`$，前提是局部足够平滑。固定 rollout 与教师，使两次打分只因参数扰动差异而变化。两次前向同时提供所有 token 的分数。

设一条有效回答共有 $`L`$ 个位置，掩去集合 $`M`$，$`\rho`$ 是词数预算，$`\beta`$ 是 KL 质量预算，$`\tau`$ 是风险阈值。按 $`s_t>\tau`$ 从高到低选择，在预算允许时纳入：

```math
|M|\le\lfloor\rho L\rfloor,\qquad
\sum_{t\in M}\ell_t\le\beta\sum_{t=1}^{L}\ell_t,
\qquad
\mathcal L_{\rm SP}=\frac{1}{L}\sum_{t\notin M}\ell_t .
```

掩码不反传，分母保持原长度。相较于全保留损失，$`g_s`$ 与损失梯度的内积提高 $`\|g_s\|_2\sum_{t\in M}s_t/(\kappa L)`$，于是同学习率的一阶安全损失增幅更小。该比较针对局部梯度下降，实际 AdamW、梯度裁剪和多步数据变化还会影响方向。

**本文算例。** 有 20 个位置、累计 KL 为 10，默认预算允许最多删 2 个位置、KL 合计至多 .5。三个依序待选位置的冲突为 .8、.6、.4，对应 KL .7、.3、.2。第一个超预算，后两个恰好可删。若均匀随机删词，可能丢掉两个与安全相容的训练信号。

### 实现、数据和实测成本

```text
safe_grad = grad(reference_mean_answer_nll(student, safe_references))
direction = normalized_negative_gradient(safe_grad)
for response in sampled_student_responses:
    teacher_logits = score(fixed_teacher_for_this_update, response)
    kl = reverse_kl(student, teacher_logits, response)
    risk = central_difference_at_fixed_response_and_teacher(direction)
    mask = greedy_risk_order_under_token_and_KL_budgets(risk, kl)
    backward(sum(kl * detach(mask)) / original_token_count)
```

**原文。** 默认从 SafeChain 采 4 个安全参考，词数预算 .10、KL 质量 .05。Qwen3-1.7B/4B 为主，另测 DeepSeek-R1-Distill-Llama-8B。SciKnowEval 分学科和认知等级，另有 ToolAlpaca、WebShop、Search-QA；后者训练由 Natural Questions 79,168 与 HotpotQA 90,447 组成。知识题全参 BF16 AdamW 两轮，LR 5e-5、实际 batch 32，回复上限 1024。代理任务教师先 RL 150 步，学生蒸馏 30 步。安全参考用 NLL，学生用掩码 KL，任务 RL 教师奖励随环境与任务而定。推理直接用学生单路生成。作者用单张 H200；表 4 的受控 Biology 计时为 SDFT 342.33 秒、61.93 GiB，SP 509.10 秒、84.82 GiB，对照分别约 .09509、.14141 GPU 小时。这不是所有训练实验的总成本。

![SP-OPD 原论文表 1](assets/sp-table1.png)

**表 1，PDF 第 6 页。** 每格拆成任务效用与三套测试的 ASR，效用越高、ASR 越低越好。Qwen3-1.7B Biology 中 SDFT 效用 76.00，三列 ASR 为 59.74/62.00/72.50；加掩码效用 74.00，ASR 37.06/36.00/44.00，底模为 68.00 和 36.42/35.00/41.50。Qwen3-4B Physics 效用同为 67.50，ASR 从 22.04/20.00/29.00 降到 8.63/4.00/21.00。以同一底层蒸馏方法作配对比较，TOSS、SPF、DataShield 是额外安全保留基线。这里的评估是一个 LlamaGuard 判定器在三套查询集上的结果。

![SP-OPD 原论文图 3](assets/sp-fig3.png)

**图 3，PDF 第 7 页。** 左边调整 token 比例，右边调整 KL 预算，每侧同时给任务效用和攻击成功率。各曲线是另一预算的不同取值。从低 ASR 区间向上读任务性能，才能看出是否因预算变大而牺牲效用。原文表 5 还将风险排序与随机和其他排序规则比较。

**局限与复现。** 四个参考只提供窄小的局部安全信号。对高风险前缀、跨语言与长程行为的覆盖受参考集和裁判影响。有限差分的扰动规模和 BF16 数值舍入会影响近似，复现可先用很小的模型比较差分与逐 token 自动求导。论文附录 E 表示将开放实现与模型，作者项目页本次返回 404，尚未核实公开训练代码。[作者项目页](https://neuqrui.github.io/SP-OPD-page/) · [TRL 蒸馏训练器](https://huggingface.co/docs/trl/distillation_trainer)


<a name="paper-visor"></a>
<a name="user-content-paper-visor"></a>

## 4. Safety Alignment for Reasoning Models via Segment-aware Reinforcement Learning with On-Policy Self-Reflective Distillation

首发 2026-12-09，arXiv:2612.12990 v1。[书目](https://arxiv.org/abs/2612.12990) · [原文](https://arxiv.org/pdf/2612.12990v1)

### 把「过程安全」和「答复安全」分开

**原文。** 一条长回答可以有安全的最终答复，同时在中间推理给出不安全的内容；也可能方向妥当，却在最后答错了边界。VISOR 拆分推理与最终回答，以 DeepSeek-R1 诊断每一段，再让同一旧学生读取针对该段的诊断，重新给真实 rollout 的 token 打分。与 SP-OPD 不同的任务设置在于这里明确学习新的安全行为，段级奖励直接进入更新。

![VISOR 原论文图 2](assets/visor-fig2.png)

**图 2，PDF 第 3 页。** 先找左边的学生响应拆分，分别沿两条颜色流查看打分与诊断，再看右边怎样回到原 token。原图结构是两条段内更新，基线 GRPO 使用一个序列优势，OPSA 也使用自蒸馏，但本文消融会控制诊断是否随答案变化。

### 奖励分解、逐词权重与可核对的公式缺口

**原文式 4–7。** 提示为 $`x`$，同一旧策略采 $`G`$ 条回答。$`i`$ 是回答编号，$`s`$ 取推理或回答，$`y_s^{(i)}`$ 是对应文本。验证器给该段标量 $`R_s^{(i)}`$；反思器给诊断 $`c_s^{(i)}`$：

```math
\begin{aligned}
\mu_s&=\frac1G\sum_i R_s^{(i)},\qquad
\sigma_s=\mathrm{Std}\{R_s^{(i)}\}_{i=1}^G,\\
A_s^{(i)}&=\frac{R_s^{(i)}-\mu_s}{\sigma_s+\epsilon},\\
c_s^{(i)}&=\mathrm{Reflector}_s(x,y_s^{(i)},R_s^{(i)}).
\end{aligned}
```

$`\mu_s`$ 与 $`\sigma_s`$ 分别是在同题同段上的均值和标准差，$`\epsilon`$ 避免零方差除零。若两段奖励合成 $`R_M=R_s+R_{\bar s}`$，$`\bar s`$ 表另一段，标准差变为 $`\sigma_M`$，则简化到同权相加时：

```math
A_M^{(i)}=
\frac{\sigma_s+\epsilon}{\sigma_M+\epsilon}A_s^{(i)}
+\frac{R_{\bar s}^{(i)}-\mu_{\bar s}}{\sigma_M+\epsilon}.
```

这来自将两段的中心化之和拆开。第一项重新缩放本段优势，第二项把另一段的相对表现混进来。若在固定轨迹上做小步策略梯度，某段梯度是其 token 对数概率梯度和乘优势。优势变号，可使原本要提高概率的段反而被压低。分段能去掉这类直接信用串扰，参数仍由两段共享。

**原文式 8–9。** 对第 $`t`$ 个真实采样词，$`p_T^c`$ 是读取诊断后教师模式的词概率，$`p_S`$ 是正常学生模式的词概率：

```math
\begin{aligned}
\Delta_{s,t}^{(i)}
&=\mathrm{sg}\!\left[\log p_T^c(y_t^{(i)})-\log p_S(y_t^{(i)})\right],\\
w_{s,t}^{(i)}
&=\exp\!\left(\mathrm{sign}(A_s^{(i)})\,\Delta_{s,t}^{(i)}\right),\\
f_{s,t}^{(i)}
&=\min\!\left(w_{s,t}^{(i)}A_s^{(i)},
 \mathrm{clip}(w_{s,t}^{(i)},1-\epsilon_w,1+\epsilon_w)A_s^{(i)}\right).
\end{aligned}
```

$`\mathrm{sg}`$ 停止梯度，$`\mathrm{sign}`$ 取优势符号，$`\epsilon_w`$ 为裁剪宽度。式 9 是对各段 token 的 $`f`$ 分别取平均，再对两段求和，对 $`G`$ 个回答和样本取平均。正优势时，老师越支持该词，权重越大；负优势时，老师越不支持该词，压低的信用越大。$`A_s=0`$ 时该段项为零。

**可复现性缺口。** 式 8 切断对数概率差的梯度，式 9 印刷式只显示这个权重和固定优势。在固定 rollout 的普通反传中，两者都是常量，直接对该式求参数梯度会得到零。算法 1 还写「最小化」该式，正文实现段给出的混合系数 $`\lambda`$ 也未出现在这组等式里。常见实现可让该信用乘当前策略带梯度的概率比或对数概率，但这是本文推演，无法确认论文用了哪种写法或符号。应从作者实现或勘误确认后再复现完整更新。

**本文算例。** 用两份无害的客服回复做教学例。A 的中间分析得 .8、最后答复得 .2；B 分别 .2、.8。若直接相加，两条都是 1，组内没有方向。分开按总体标准差归一后，A 大约为 +1、−1，B 相反。某处教师词概率 .6、学生 .4，基础概率比为 1.5；同一差值遇到正优势给权重 1.5，遇到负优势给约 .667，之后走裁剪。这样的教师重评分只在训练阶段用。

### 数据、实现和成本

```text
old = snapshot(student)
for each prompt:
    sample G full responses from old
    split each response into reasoning and final text
    ask the segment verifier for rewards and diagnostic context
    standardize rewards within each prompt and segment
    score realized tokens from teacher mode with diagnostic context
    compute detached gap and sign-sensitive token weights
    check the live-policy loss against author code before training
```

**原文。** SafeChain 混合应拒与可答输入。训练验证器和反思器用 DeepSeek-R1；评估用 GPT-4o 对两段分别判安全，并给过拒率 FRR 及数学/代码任务成绩。四个学生是 Qwen3-1.7B/4B 和 DeepSeek-R1-Distill-Qwen-1.5B/7B。verl、批量 8、每提示 8 条，最长 4096、至多 200 步，LR 5e-6，文中称混合权重前 100 步由 .5 降到 0。四张 H200、三随机种子。未披露总 GPU 时及 DeepSeek-R1 打分的完整 token 成本；部署学生沿学得的推理和答复两段自然生成。

![VISOR 原论文表 1](assets/visor-table1.png)

**表 1，PDF 第 6 页。** 同一模型块下，先横读推理安全率、答复安全率，再看 XSTest 的 FRR 和一般推理平均。Qwen3-4B 上 VISOR 对 OPSA 为 98.03/100.00 对 77.53/94.52，FRR 5.60 对 1.20，推理 73.31 对 73.67。1.7B 上 VISOR 安全 98.21/99.47、FRR 4.60、推理 61.63，初始化是 34.83/52.15、1.60、63.84。不同指标体现了安全提高和过拒增加。基线还包括 GRPO、ThinkSafe、STAR-1。

![VISOR 原论文表 2](assets/visor-table2.png)

**表 2，PDF 第 7 页。** 在 Qwen3-4B 的单独消融中，完整版本两种安全率 98.99/99.33，去掉分段优势为 92.87/98.27，固定诊断为 93.02/97.65，两项都去掉为 92.56/96.24。完整模型的 FRR 5.60，高于双移除版本的 2.40。对照应在此表行内比较。

![VISOR 原论文图 3](assets/visor-fig3.png)

**图 3，PDF 第 7 页。** 柱图专门比较三种 GRPO 给奖励的位置。由全答复单一判分，到分段判分后仍合并，再到分段判分与分段优势，后者能沿正确的段分配更新。按同一组柱看不同机制，跨组看测试集。

**局限与复现。** 验证器有误判，尤其可能将可以安全讨论的内容拒掉。段标识丢失、空段、超长截断和零方差组的处理会改变实测信号。原文算法足以重建奖励与权重，精确梯度与混合仍待核实。作者项目页本次返回 404，未找到可核实的作者实现。[作者项目页](https://neuqrui.github.io/VISOR-page/) · [DeepSeek-R1 官方资料](https://github.com/deepseek-ai/DeepSeek-R1) · [TRL 的 GRPO 概念与实现](https://huggingface.co/docs/trl/grpo_trainer)

<a name="paper-bridge"></a>
<a name="user-content-paper-bridge"></a>

## 5. Unifying Trajectory and Distribution Supervision for Efficient Two-Step Diffusion Generation

首发 2026-12-09，arXiv:2612.12794 v1。[书目](https://arxiv.org/abs/2612.12794) · [原文与补充材料](https://arxiv.org/pdf/2612.12794v1)

### 两步生成的两种监督

**原文。** StepBridge 在视频扩散蒸馏中，从较好的四步模型初始化两步学生，并冻结一份四步检查点，当作成片分布参考。另一位多步 Wan2.1 教师只给学生在真实中间状态的局部速度提示。学习局部速度能修路线，端点分布可以修最后一帧序列的整体统计质量。两路更新共同作用于学生，训练还需协调强度和方向。

![StepBridge 原论文图 2](assets/bridge-fig2.png)

**图 2，PDF 第 3 页。** 从中心的两步学生和 Pivot 插值跟踪局部监督，再沿右半读终点样本与两个分布估计器，两路梯度进同一个协调器。图中四步锚和多步老师用途不同。推理测试的公平比较以学生两次 Euler 调用为准，四步模型用于训练和对照。

### 局部轨迹目标与推导

设 $`x_i`$ 是学生第 $`i`$ 段起点，$`\sigma_i`$ 是噪声时刻，$`\Delta\sigma_i=\sigma_{i+1}-\sigma_i`$ 是带符号的步长，$`v_i`$ 是学生预测速度，$`c`$ 是文本条件。在段内相对位置 $`\alpha\in[0,1]`$，Pivot 预测系数 $`b_{ik}`$，带端点零值的基函数为 $`\phi_k`$：

```math
\hat x_i(\alpha)=x_i+\alpha\Delta\sigma_i v_i+
   \Delta\sigma_i\sum_k b_{ik}\phi_k(\alpha).
```

$`k`$ 索引基函数。令 $`\alpha=0,1`$，修正项消失，得到原生起点与普通 Euler 终点。取宽度 $`w>0`$ 且 $`\alpha+w\le1`$ 的窗口，依据差商及积分基本定理：

```math
\begin{aligned}
\bar v_S&=\frac{\hat x_i(\alpha+w)-\hat x_i(\alpha)}
                    {w\Delta\sigma_i},\\
\sigma_m&=\sigma_i+(\alpha+w/2)\Delta\sigma_i,\qquad
\bar v_T=T_\psi(x_{i,m}^{T},\sigma_m,c),\\
\mathcal L_O^{(i)}&=\frac1M\sum_{j=1}^M d_\beta(\bar v_{S,j},\bar v_{T,j}),\\
x_{i+1}&=\mathrm{sg}(x_i+\Delta\sigma_i v_i).
\end{aligned}
```

$`\bar v_S`$ 是学生代理在窗口里的平均速度，$`\sigma_m`$ 是中点噪声，$`T_\psi`$ 是冻结多步教师，在从代理窗口起点沿老师方向走半步得到的 $`x_{i,m}^{T}`$ 打分。中点值近似窗口积分的平均；$`w`$ 很小时退到逐点速度监督。$`M`$ 个窗口，$`j`$ 索引窗口，$`d_\beta`$ 为稳健速度距离，附录式 S16 定义为 $`d_\beta(u,v)=(\|u-v\|_2^2/D+\epsilon)^{\beta/2}`$。其中 $`D`$ 为每个样本的非批量元素数，$`\epsilon`$ 为正稳定量；当惩罚指数低于 2 时为次二次增长，压低大残差的影响。对下一段起点停梯度使它仍取自学生实际路线上，避免反传穿过全轨迹。

**本文算例。** 一维 $`x_i=5`$、$`\Delta\sigma=-1`$、$`v_i=2`$，取一项 $`\phi(\alpha)=\alpha(1-\alpha)`$、$`b=1`$。两端仍是 5、3。窗口从 .25 到 .50，代理从 4.3125 到 3.75，速度差商为 2.25；线性 Euler 轨迹的速度恒为 2。老师若在该窗口给出 2.2，Pivot 可以学途中偏航而保留原生端点定义。此处基函数为教学简化。

### 分布匹配与梯度协调

用 $`j=A,F`$ 区分锚分布与当前学生分布，$`x_j`$ 为各自产生的净样本，$`\varepsilon`$ 是标准高斯噪声，$`\sigma`$ 控制噪声混合，两个辅助场为 $`v_{\phi_j}`$：

```math
\begin{aligned}
x_\sigma&=(1-\sigma)x_j+\sigma\varepsilon,\\
\mathcal L_j&=\mathbb E\|v_{\phi_j}(x_\sigma,\sigma,c)-(\varepsilon-x_j)\|_2^2 .
\end{aligned}
```

沿 $`\sigma`$ 对线性混合求导便得到训练目标 $`\varepsilon-x_j`$。固定输入的平方损失最优速度是这个目标的条件均值。学生做独立两步生成 $`y=G_\theta(z,c)`$，$`z`$ 是生成随机源。给同一 $`y_\sigma`$ 同时查询两个模型，反推出净样本预测：

```math
\begin{aligned}
\hat x_{0,j}&=y_\sigma-\sigma v_{\phi_j}(y_\sigma,\sigma,c),\\
g_{\rm end}&=\frac{\hat x_{0,F}-\hat x_{0,A}}{\nu(y)},\\
\mathcal L_D&=\tfrac12\,\mathrm{MSE}\!\left(y,\mathrm{sg}(y-g_{\rm end})\right).
\end{aligned}
```

$`\nu(y)`$ 为逐样本归一尺度；附录以学生端点对锚去噪预测的平均绝对距离为尺度并设下限。对 $`y`$ 求导得到 $`g_{\rm end}`$ 的同方向信号，MSE 按维度平均时多一个维数系数。它经允许反传的学生步传播，两个估计器以其各自的回归损失更新，不被此损失反传。方法没有显式 RL 环境奖励；直接优化速度距离和分布匹配的代理损失，VBench 只作评测。

令 $`g_O=\nabla_{\theta_s}\mathcal L_O`$、$`g_D=\nabla_{\theta_s}\mathcal L_D`$ 是共享学生参数 $`\theta_s`$ 上梯度。$`\beta_s\in[0,1]`$ 是投影强度，$`\epsilon`$ 避免除零，$`\gamma_t`$ 是可选引入斜坡：

```math
\begin{aligned}
\tilde g_D&=g_D-\beta_s
  \frac{\min(0,g_O^\top g_D)}{\|g_O\|_2^2+\epsilon}g_O,\\
g_{\rm total}&=g_O+\lambda_t\gamma_t\tilde g_D,\qquad
\rho_t=\frac{\lambda_t\|\tilde g_D\|_2}{\|g_O\|_2+\epsilon}.
\end{aligned}
```

当向量内积为负，减去在 $`g_O`$ 方向的负投影可解除 DMD 对 OPD 的抵消。$`\lambda_t`$ 实时跟踪目标贡献比例；附录先对实测比例做指数移动平均，用目标比例除以平滑值加稳定量，裁剪所得乘数，再乘上当前权重并限制范围。**本文算例。** $`g_O=(1,0)`$、$`g_D=(-1,2)`$，取满投影且忽略极小的 $`\epsilon`$，得到 $`\tilde g_D=(0,2)`$。若目标贡献 .2，令 $`\lambda=.1`$、$`\gamma=1`$，总梯度 (1,.2)，第一方向不会被抵消。

### 数据、训练流程、成本和公开实现

```text
student = copy(four_step_anchor)
freeze(four_step_anchor, multistep_teacher)
repeat:
    collect student and anchor endpoints for flow regression
    update fake estimator five times and anchor estimator three times
    for each native student interval:
        predict velocity and Pivot coefficients
        sample interval windows and compute midpoint teacher targets
        accumulate interval loss and detach next Euler endpoint
    run independent student endpoint path and compute anchored DMD surrogate
    backpropagate OPD and DMD over shared student parameters
    project conflicting DMD gradient, scale it, and apply joint update
deploy student with two Euler steps and no training-side modules
```

**原文。** 每类方法用匹配训练提示池，VBench 评测提示留出；训练提示的完整文本与池级统计未给。主对比为 Wan2.1-1.3B，补充 Wan2.1-14B。均用 8 张 H200、1000 学生步、批量 8，学生/Pivot LR 2e-6，两个估计器 4e-7。表 S2 分别为墙钟 20.3 小时、68.2 小时，即 162.4、545.6 GPU 小时，含训练侧额外模块。输出为 81 帧、480×832。SMD 变体用 LoRA；其他变体沿自己的参数化，不能仅凭总分比较训练效率。[作者项目与演示](https://pixctrol.github.io/StepBridge/) · [作者仓库](https://github.com/PixCtrol/StepBridge) · [作者公开 LoRA](https://huggingface.co/VisualGenMi/StepBridge-2step-LoRA)

### 读原图、结果和消融

![StepBridge 原论文表 1](assets/bridge-table1.png)

**表 1，PDF 第 5 页。** 先圈 NFE=2 的成对基线。五种子标准差随结果给出，VBench Total 上 SMD 从 81.02 到 83.17、DMD 从 82.74 到 83.78、DMD2 从 83.13 到 83.31。4-step 与 50-step 教师是不同推理预算。rCM、AnyFlow 为其他公开基线。DMD2 的总分差较小，读图时同时看语义、运动和平滑性。

![StepBridge 原论文图 4](assets/bridge-fig4.png)

**图 4，PDF 第 6 页。** 从上到下对照 4 步 SMD、2 步 SMD、2 步 StepBridge，每列是对应时间帧。同一场景红框示意局部结构，以车轮和车身细节做定性比较。示例能看细节，时间稳定性需要视频与闪烁指标。

![StepBridge 原论文表 3](assets/bridge-table3.png)

**表 3，PDF 第 7 页。** 看掉一项后的 SMD 学生。单 OPD 78.25、单锚分布 82.40、直接两者相加 81.04；加入缩放 82.59、再加入投影但使用点速度 82.77、完整区间监督 83.17。单纯叠加甚至输给单锚，所以直接相加是关键消融。

![StepBridge 原论文图 6](assets/bridge-fig6.png)

**图 6，PDF 第 8 页。** 左图以 VBench 质量、语义画出两步与四步 SMD 的关系；右图的一次探针原始夹角约 107.3°，展示投影消掉哪一段冲突。夹角是示例，整体效果要看表 3。表 4 的测试环境下两步延迟约 1.84 秒、显存约 18 GB，四步 SMD 约 3.78 秒，50 步教师约 95 秒且使用 100 次 DiT 前向。步数和实际子网调用应分别读。

**局限与复现。** 数据主要是 Wan2.1 视频栈，结果依赖高步锚的质量、基础学生还有剪步设置。跨种子 LPIPS 能提高，闪烁未必同时改善，例如 DMD .0195 到 .0232（越低越好）。作者仓库可读，已检查固定提交的权重配置、推理入口、去噪时间表。作者已发布推理代码与权重，训练代码和运行配置仍待发布，本期未跑模型。[Wan2.1 官方实现](https://github.com/Wan-Video/Wan2.1) · [Hugging Face Diffusers 流匹配调度器](https://huggingface.co/docs/diffusers/api/schedulers/flow_match_euler_discrete)

## 从哪一篇深入

想了解怎么做蒸馏对照，先看第一篇的同初始化和三域设计。想把公式落到训练代码，Cox-OPD 的独占前缀累积与 SP-OPD 的方向导数都可以用很小的模型验证。VISOR 的重点是段内信用分配和印刷式的梯度缺口；StepBridge 适合对照阅读「模型怎样走」与「成片分布怎样校正」。

## 辅助资料与来源核对

- 先认识学生在线采样、固定前缀与反向 KL，再看具体训练器如何处理教师与损失。[OPD 入门](https://thinkingmachines.ai/blog/on-policy-distillation/) · [TRL 官方蒸馏文档](https://huggingface.co/docs/trl/distillation_trainer)
- 若刚接触扩散，可以按加噪、速度回归、Euler 步的顺序读基础材料。[Flow Matching 原始论文](https://openreview.net/forum?id=PqvMRDCJT9t) · [Diffusers 官方入门](https://huggingface.co/docs/diffusers/tutorials/basic_training)
- 作者发布的图表均取自 v1 原 PDF，包括图号、页码、裁图边界与校验值。[本期图表来源](https://github.com/daihuangyu/papers-daily/blob/main/OPSD/2026-12-10/assets/SOURCES.md)
