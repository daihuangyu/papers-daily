# OPD 与 OPSD 精读 · 2026-12-26

## 先读这五篇

**1. EpiC。** 给老师附上完整解答，老师可能直接照着答案走，学生便学不到检查和纠错。作者让同一个冻结模型分别带着「先验证」和「直接作答」的上下文，看学生写到同一个地方时各自想接什么，再把两种反应的差异放大。两个上下文都只用于训练。 [跳到精读](#user-content-1-what-drives-on-policy-self-distillation-from-privileged-information-to-epistemic-contrast)

**2. NormProxy。** 每个词都让老师打分，真正左右训练方向的却常是少数关键位置。作者先逐词测量哪些位置真正推动了模型，再用老师和学生有多不同、学生有多不确定这两个现成信号来筛词。最后验证筛出的词能否接近整段训练的效果。 [跳到精读](#user-content-2-why-do-so-few-tokens-suffice-for-on-policy-distillation-a-gradient-based-analysis)

**3. 多教师软提示。** 只调输入前一小段连续向量，能否让两位老师少打架？作者令「调软提示」和「调模型权重」看到完全相同的学生回答，然后分别量两位老师的建议会把模型往哪里推。解析反例说明，同样小的提示可以缓和冲突，也可以放大冲突。论文没有实跑语言模型。 [跳到精读](#user-content-3-do-soft-prompts-reduce-capability-interference-in-multi-teacher-on-policy-distillation)

**4. BLUEPEN。** 多轮助手既要问到有用信息，也要知道何时停止。训练时，能看到隐藏用户资料的点评者回看整段对话，指出每个问题漏掉了什么。学生逐词学习怎样提问，另外用整段任务得分学习问到何时为止。 [跳到精读](#user-content-4-learning-how-to-ask-closing-the-user-information-gap-through-multi-turn-interactions)

**5. PAL。** 模型一边自己产出答案教自己，一边可能逐渐忘掉怎样推理。作者先找出与既有能力关系较弱的网络行，再从这些行中挑对当前题目活跃的来训练。已经写入且应当保留的行会被锁定，让下一批训练换地方写。 [跳到精读](#user-content-5-profile-adapt-lock-row-sparse-fine-tuning-for-continual-and-test-time-adaptation)

检索窗口为北京时间 2026-11-26 00:00 至 2026-12-26 09:15。入选五篇，均核对 arXiv v1 PDF 与官方分类公告。下文日期采用首次公告日期，提交时刻和原文版本见清单。候选使用去版本 arXiv ID、DOI、规范 URL 与标题比对全仓清单和历史日报。博客、文档与教程列在文末。文中「推演」与例题采用教学数值，论文数据附近标明原图表和条件。

<a name="user-content-1-what-drives-on-policy-self-distillation-from-privileged-information-to-epistemic-contrast"></a>

## 1. What Drives On-Policy Self-Distillation? From Privileged Information to Epistemic Contrast

首发公告 2026-12-25。作者 Zhezheng Hao 等。 [arXiv](https://arxiv.org/abs/2612.40749) · [原文 v1，第 3–6 节与附录 A、C、D](https://arxiv.org/pdf/2612.40749v1) · [作者代码](https://github.com/lauvlalala/EpiC)

### 问题与机制

**原文。** 常规 OPSD 让同一模型在训练时作为老师多看标准解，再给自己生成的前缀逐词评分。作者先做诊断，把模型回复里用于复查、质疑和转向的标记按每千 token 计数，定义反思密度。以普通非思考上下文为参照，改变老师上下文形成反思密度的差值。对照包含有无完整答案、不同答案截断、无关等长文本和两种原生推理模板。给老师完整解有时反而压低反思性监督。这个量是人工词表代理，图里的相关性不能独立证明标记词使准确率上升。

EpiC 把同一个基础模型冻结成两个教师视角。一侧用审慎思考上下文，一侧用直接作答上下文。两边看同一道题、同一学生回答前缀。作者根据模型是否支持原生思考模板选择两种原生模板，或仅在缺的一侧补一个固定开头。训练中的学生继续用自己部署时的模式生成。每个位置先用对数概率差找出两视角的分歧，再用审慎视角的概率作底座，防止生僻词因分母太小独占监督。附录 C 的 Algorithm 1 是原文训练流程，下面以图 2 呈现其诊断，图 3 呈现关键机制的消融。

### 公式、推导与算例

固定题目 $`x`$ 和某位置 $`t`$ 之前的学生 token $`y_{\lt t}`$。$`v`$ 是词表 $`\mathcal V`$ 中的候选，$`q_+`$ 与 $`q_-`$ 是冻结模型在反思和直接上下文下的分布。$`s(v)`$ 是对数对比，$`\alpha`$ 是放大倍数，$`p`$ 是正在求的目标分布。

```math
s(v)=\log q_+(v)-\log q_-(v),\qquad
F(p)=\alpha\sum_v p(v)s(v)-D_{\mathrm{KL}}(p\|q_+).
```

展开 KL 为 $`\sum_v p(v)\log(p(v)/q_+(v))`$，用乘子约束概率和为 1。逐坐标令导数为零得到 $`\log p(v)=\log q_+(v)+\alpha s(v)+\text{constant}`$。指数化并归一化，$`Z_\alpha`$ 为所有未归一化权重之和。

```math
q_\alpha^*(v)=\frac{q_+(v)\exp(\alpha s(v))}{Z_\alpha}
=\frac{q_+(v)^{1+\alpha}q_-(v)^{-\alpha}}{Z_\alpha}.
```

原文式 9 的加权两项 KL 写成 $`w_+ D_{\mathrm{KL}}(p\|q_+)-w_-D_{\mathrm{KL}}(p\|q_-)`$。沿概率单纯形的曲率来自熵项，海森矩阵为 $`(w_+-w_-)\,\mathrm{diag}(1/p(v))`$。因此 $`w_+>w_-`$ 时严格凸且有唯一内点，$`\alpha=w_-/(w_+-w_-)`$。两系数相等时只剩线性项，推到边界或出现平坦解。反向大小关系时变为凹函数。由 $`\partial_\alpha\log Z_\alpha=\mathbb E_{q_\alpha^*}[s]`$ 求二阶导得到 $`\partial_\alpha\mathbb E[s]=\mathrm{Var}(s)`$。又因 $`D_{\mathrm{KL}}(q_\alpha^*\|q_+)=\alpha\mathbb E[s]-\log Z_\alpha`$，其导数为 $`\alpha\mathrm{Var}(s)`$。继续放大时，每增加一单位对比要付更多偏离底座的代价。

实作只对反思分布的相对概率过阈值 $`\tau`$ 的头部词应用对比，将对数比截幅至 $`[-M,M]`$。尾部保留底座权重，再统一归一。$`q_\alpha`$ 指这个保护后的目标。实际训练是老师到学生的逐位置正向 KL，学生分布记 $`p_\theta`$，采样和教师目标均停止梯度。无单独答案奖励或验证器奖励。

```math
\mathcal L(\theta)=
\mathbb E_{x\sim \mathcal D,\; y\sim p_\theta(\cdot|x)}
\sum_{t=1}^{|y|}
 D_{\mathrm{KL}}\!\left(q_\alpha(\cdot|x,y_{\lt t})\|p_\theta(\cdot|x,y_{\lt t})\right).
```

**推演。** 两个候选「验算、继续」，反思老师概率为 $`(0.60,0.40)`$，直接老师为 $`(0.30,0.70)`$。若 $`\alpha=1`$ 且两词进头部，原始权重为 $`(1.20,0.2286)`$，归一后「验算」约 84%。两老师给某词概率相同，则该词对比权重为 1，变化仅来自共同归一化。冻结能消除教师权重漂移。原文式 11 比较在线迭代目标。该步把上一轮分布和负参考的对数差作为偏好，用对正参考的 KL（权重 $`\beta`$）和对上一轮的 KL（权重 $`1/\eta`$）压回。展开熵项后，下一轮对数几率中旧几率的系数为 $`\gamma=(1+\eta)/(1+\beta\eta)`$。它至少为 1 时，一般迭代会退化；$`\beta>1`$ 时才收敛到对应的 $`\alpha=1/(\beta-1)`$。这些性质在固定前缀下成立，语言模型跨前缀的泛化仍需观察。

### 流程、图表与复现

```text
每步取数学题，学生按训练模式在线生成，收集题目与每个已生成前缀
两次无梯度教师前向，各用一个对照上下文为相同前缀打分
裁剪头部的对数概率差，冻结归一化的目标
学生按正向 KL 更新 LoRA，继续使用最新学生采样
部署只运行学生一次，沿用训练时的推理模式
```

![EpiC 原论文 Figure 2](assets/epic-fig2.png)

**原图 Figure 2，v1 PDF 第 5 页。** 横轴是相对非思考参照的反思标记密度差，纵轴是三套竞赛题的 avg@12，分别比较 Qwen3-1.7B、4B 和 8B 的上下文对照。看完整解、截断解和无关文本落在什么位置，再看未训练非思考与原生思考参考线。原文拟合 $`R^2`$ 约为 0.995、0.992、0.971。它主要反映同组上下文诊断，未估计对任意模型和任务的因果作用。 [原图](https://arxiv.org/pdf/2612.40749v1#page=5)

![EpiC 原论文 Table 3](assets/epic-table3.png)

**原表 Table 3，v1 PDF 第 10 页。** 先在同一模型、同一推理模式与同一评测列内比较 Base、普通 OPSD 与 EpiC。Qwen3-4B 严格非思考组，五项竞赛平均从 OPSD 的 26.8 到 EpiC 的 65.3，域外三项平均从 50.3 到 62.8。正文 Table 2 是另一基线协议，比较 SFT、GRPO、Purified OPSD、DAPD、u-OPSD 与 STONE 等，部分数值来自既有论文或公开检查点，评测采样数有差别。竞赛 avg@12 是每题 12 次生成正确率的均值。 [原表](https://arxiv.org/pdf/2612.40749v1#page=10)

![EpiC 原论文 Figure 3](assets/epic-fig3.png)

**原图 Figure 3，v1 PDF 第 11 页。** 左图以零对比的单一教师为参照，横轴是对比强度。右图在 Qwen3-4B-Instruct-2507 拆开两侧，两侧合用比基础参照多 9.5 个百分点，单独直接侧与反思侧分别多 3.5、6.3 个百分点。超参数的平缓区和额外收益只在报告设置内成立。 [原图](https://arxiv.org/pdf/2612.40749v1#page=11)

训练用 OpenThoughts-Math-30K 的题面。六个底座覆盖 Qwen3-1.7B、4B、8B、SmolLM3-3B、Qwen3-4B-Instruct-2507 和 Olmo-3-7B-Instruct，14 个模式配置。附录 C 给出 8 张 H200、BF16、LoRA 秩 64、300 步、有效批 32、每题 rollout 参数 20、最长 1,024 token，默认 $`\alpha=2`$、$`\tau=0.01`$、$`M=3`$。作者仓库可见训练入口、测量脚本和测试。未复跑。原文未给出全套 GPU 小时和训练总费用。题面主要是数学，固定开头、模式分布和词表标记可能限制迁移，域外三项评测只能提供有限覆盖。

<a name="user-content-2-why-do-so-few-tokens-suffice-for-on-policy-distillation-a-gradient-based-analysis"></a>

## 2. Why Do So Few Tokens Suffice for On-Policy Distillation? A Gradient-Based Analysis

首发公告 2026-12-25。作者 Yifan He 等。 [arXiv](https://arxiv.org/abs/2612.40441) · [原文 v1，第 3–6 节与附录 A–D](https://arxiv.org/pdf/2612.40441v1)

### 问题与机制

**原文。** 作者关注采样动作版 OPD。学生每写一个词，教师只需对这个被采样的词给概率。为什么只监督极少位置也可能有效？论文分开看单个 token 的梯度有多大，以及它与全回复方向是否相同。先用逐 token 反向传播标定真实参数梯度，再提出 NormProxy，只让少数最可能贡献梯度的位置进入训练损失。这个方法仍先跑完整回复和教师评分，监督位置少所能节省的墙钟时间取决于工程实现。

### 公式、推导与算例

$`s_t`$ 表示题面和学生已经生成的前缀，$`y_t`$ 是采样到的下一个词，$`p_T(t),p_S(t)`$ 是教师、采样学生给这个词的概率。$`A_t`$ 为冻结的对数概率差，$`N`$ 为有效 token 数，$`\ell_t`$ 是单项损失，$`\theta`$ 可训练，$`G`$ 是完整梯度。

```math
A_t=\mathrm{stopgrad}(\log p_T(t)-\log p_S(t)),\qquad
\ell_t=-\frac{A_t}{N}\log p_{S,\theta}(y_t|s_t),\qquad
g_t=\nabla_\theta\ell_t,\quad G=\sum_{t=1}^N g_t.
```

$`A_t>0`$ 时梯度下降提高被采样词的概率，负号时压低。训练没有额外终局奖励。对 $`G\ne0`$，集合 $`S`$ 的贡献定义如下。$`c_t`$ 保留符号，用内积测方向，$`\|G\|^2`$ 把全部 token 的贡献归一到 1。

```math
c_t=\frac{g_t^\top G}{\|G\|^2},\qquad C(S)=\sum_{t\in S}c_t.
```

分子求和就是 $`G^\top G`$，故总贡献为 1。假设某回复三个梯度为 $`(3,0),(0,1),(-1,0)`$，总梯度 $`(2,1)`$，各贡献依次 $`1.2,0.2,-0.4`$。第一个 token 单独贡献可超过 100%，被删去的一个梯度产生了反向抵消。

不能批量生成一条回复就为每个 token 做一次反向。令 $`z_t`$ 为温度缩放后 logits，$`J_t=\partial z_t/\partial\theta`$，$`e_{y_t}`$ 为采样词的 one-hot 向量。微分 $`\log\mathrm{softmax}(z_t)_{y_t}`$ 得 $`e_{y_t}-p_S(\cdot|s_t)`$。被采样维度的绝对值为 $`1-p_S(t)`$，其余维度绝对值之和也是 $`1-p_S(t)`$，所以

```math
g_t=J_t^\top\nabla_{z_t}\ell_t,\qquad
\|\nabla_{z_t}\ell_t\|_1=\frac{2}{N}|A_t|(1-p_S(t)),\qquad
q_t=|A_t|(1-p_S(t)).
```

$`q_t`$ 删掉不改变组内排序的常数。它精确复现 logits 的 L1 排序，参数梯度还要乘 $`J_t^\top`$，其排序是经验近似。学生采样词概率 0.8、教师 0.4 时分数约 0.139。另一词学生 0.2、教师 0.4，对数差绝对值相同但分数约 0.555，后者更值得保留。截断以后仍用带符号的 $`A_t`$ 更新，不能把代理分数直接换进损失。

### 流程、图表与复现

```text
学生每题生成一个回复，保存 token 与采样对数概率
教师在同一前缀评分，停止梯度计算 A
按 |A| × (1 − 学生概率) 选整批前 K 个有效位置
只在保留位置计算带符号的损失，每项仍用整批有效位置总数归一化
AdamW 更新学生，推理照常生成，无教师或筛词
```

![NormProxy 原论文 Figure 1](assets/norm-fig1.png)

**原图 Figure 1，v1 PDF 第 1 页。** 初始化时每任务 500 条回复，先在回复内按真梯度范数排序，横向分最高 5%、接下来的 5% 和余下 90%。堆叠的两部分表示正向与反向贡献；读条上的净值，最高 5% 平均超过九成净投影。完整回复梯度是方向基准。三域分别为数学、代码和工具选择。 [原图](https://arxiv.org/pdf/2612.40441v1#page=1)

![NormProxy 原论文 Figure 3](assets/norm-fig3.png)

**原图 Figure 3，v1 PDF 第 4 页。** 横轴为每 1,000 个有效 token 的保留预算。左图比较选词与真实范数前列的重合，右图比较相对完整梯度的净投影。预算 5% 时，NormProxy 的重合为 84.1–96.1%，均匀抽样期望为 5%。同时保留 87.4–99.4% 的净投影，和真范数法差距不超过 1.3 个百分点。这里按 1,000 个 token 聚合，Figure 1 则按整条回复。 [原图](https://arxiv.org/pdf/2612.40441v1#page=4)

![NormProxy 原论文 Table 1](assets/norm-table1.png)

**原表 Table 1，v1 PDF 第 5 页。** 在同预算和同一任务的 Macro Final 列比较 Random、TIP、TA-OPD、IER、DIAL-OPD 和 NormProxy。0.1% 预算的 NormProxy 分别为 51.14、68.33、75.26，完整 OPD 为 51.90、68.49、76.15。Avg 是训练过程中评估点的平均值，含稳定性信息。原文 Table 2 拆开概率差与学生残差，组合跨任务较稳。Figure 5 用完整 OPD 的 AdamW 更新作方向，把稀疏更新拆成平行和正交分量。平行分量重放保留大部分收益，正交分量单独几乎不起作用或伤害表现。这是给指定优化器和实验设置的证据。 [原表](https://arxiv.org/pdf/2612.40441v1#page=5)

数学学生 Qwen3-1.7B、教师 Qwen3-4B-Instruct-2507，Math33333 只取题目；代码学生 Qwen3-4B、教师为作者引述的非思考代码 RL 第 1,200 步检查点，用 Eurus-RL-Code 的 G-OPD 发布版 25,276 prompts；工具选择学生 Qwen2.5-Coder-1.5B-Instruct、教师 Hammer2.1-1.5B，用 xLAM-function-calling-60k。四张 H20 141 GB，全量训练学生，批大小 64，三域各 150、150、300 步。原文提供采样和优化设置，未找到作者专用仓库，未披露完整训练成本或端到端加速率。代理可跨这三个教师–学生组合迁移，更大的模型、异词表与不同优化器仍需验证。

<a name="user-content-3-do-soft-prompts-reduce-capability-interference-in-multi-teacher-on-policy-distillation"></a>

## 3. Do Soft Prompts Reduce Capability Interference in Multi-Teacher On-Policy Distillation?

首发公告 2026-12-25。作者 Rui Su。 [arXiv](https://arxiv.org/abs/2612.40580) · [原文 v1，第 2–6 节与附录 A–C](https://arxiv.org/pdf/2612.40580v1)

### 控制变量与损失

**原文。** 多教师 OPD 用好几个专家打分，多任务会有冲突。作者让两个实验臂从同一个函数出发：P 臂冻结模型，只学同一组软提示向量。W 臂固定完全相同的初始提示并训练权重，以控制长度、注意力位置和初始预测。所有冻结教师都在同一个学生生成的文本前缀上评分，同词表、温度 1。只有第一步能让两臂既完全匹配内容又各自 on-policy。多步共享样本会使至少一方变成回放，各自在线收样又无法保持前缀相同。这个区分决定能回答哪一种比较问题。

设 $`h`$ 是当前学生产生的前缀，$`w_h`$ 是固定归一权重，$`p_u`$ 是可训练块 $`u`$ 控制的学生概率，$`q_i`$ 是第 $`i`$ 位老师的概率，$`k`$ 为教师数。每条回复的各位置平分其轨迹权重，生成的结束 token 也可包含。无验证器奖励。

```math
L_i(u)=\sum_h w_hD_{\mathrm{KL}}(p_u(\cdot|h)\|q_i(\cdot|h)),
\qquad L(u)=\frac1k\sum_{i=1}^{k}L_i(u).
```

反向 KL 在固定前缀、固定权重下对学生求导。$`z_h`$、$`\ell_{i,h}`$ 分别是学生与教师 logits，$`F_h=\mathrm{diag}(p_h)-p_hp_h^\top`$ 为软最大值的雅可比。对 $`p_h`$ 的 KL 导数为 $`\log p_h-\log q_{i,h}+\mathbf1`$。乘上 $`F_h`$ 时常数项和两个对数归一项都消失，所以 $`b_{i,h}=w_h F_h(z_h-\ell_{i,h})`$。$`b_i`$ 堆叠所有前缀的这个梯度。

### 局部冲突与聚合盲点

$`H\in\{P,W\}`$ 表示提示或权重臂，$`J_H`$ 是其参数变化到共同 logits 的雅可比，$`M_H`$ 为对各老师都相同的半正定预条件器，SGD 取单位阵。$`K_H`$ 把参数几何换到同一个输出坐标。若只对老师 $`i`$ 做学习率 $`\eta`$ 的一步，老师 $`j`$ 的损失变化由泰勒一阶项决定。

```math
K_H=J_H M_HJ_H^\top,\qquad
A^H_{ij}=b_i^\top K_H b_j,\qquad
\Delta L_j=-\eta A^H_{ij}+O(\eta^2).
```

$`A^H_{ij}>0`$ 意味着另一位老师的损失也下降。两位老师梯度的均值为 $`c=(b_1+b_2)/2`$，半差为 $`d=(b_1-b_2)/2`$，能量是 $`C_H=c^\top K_Hc`$ 和 $`D_H=d^\top K_Hd`$。展开交叉项，由 $`K_H`$ 对称得到 $`A^H_{12}=C_H-D_H`$。论文把冲突归一成 $`\chi_H=(D_H-C_H)/(D_H+C_H)`$，分母为正时，提示臂冲突较小等价于 $`D_P C_W\lt D_W C_P`$。例如同时把两种能量缩小一半不会改变冲突比例。论文进一步证明，若在每前缀零和梯度子空间上的两个核不是正比例，就存在可实现的老师对产生相反符号。要点是 $`F_h`$ 在零和子空间可逆，所以合适的全支撑教师 logits 可实现指定梯度。不同核对方向的相对增益不同，选两种方向并调半差尺度便能翻转符号。

对一对教师，原文用 $`q_{\pm,h}^\lambda=\mathrm{softmax}(a_h\pm\lambda r_h)`$。$`a_h`$ 是共同中心，$`r_h`$ 是分歧方向，$`\lambda`$ 控制分歧大小。平均两个 KL 时，正负教师 logits 中的 $`\lambda r_h`$ 抵消，剩下与学生无关的归一常数。因此在固定随机数、前缀采样和优化器只依赖汇总梯度等条件下，改变 $`\lambda`$ 不改变任一臂内部的整条训练路径，单老师交互却变成 $`C_H-\lambda^2D_H`$，阈值是 $`\sqrt{C_H/D_H}`$。对有限汇总更新，令 $`p'_h-p_h`$ 为本步分布变化，$`B_r=\sum_h w_h(p'_h-p_h)^\top r_h`$，则两教师中较差的损失变化为 $`\Delta L_0+\lambda |B_r|`$。这是旧、新分布的 KL 差消去教师归一常数后所得。单老师彼此冲突仍可能在汇总一步时两者都获益。

**原文解析算例。** 两个二分类前缀，各半权重，学生初始概率都是一半。固定权重臂可以独立推两个 log-odds，软提示的一个标量同时按 $`(1,\rho)`$ 改这两个坐标。原文举共同梯度为 $`(1,0)/4`$、半差为 $`(0,1)/4`$ 的情形。于是 $`C_P=1/16`$，$`D_P=\rho^2/16`$。取 $`\lambda=1`$，$`\rho=2`$ 时冲突为 0.60，$`\rho=0.5`$ 时为 −0.60，两提示都只有一个可训练参数。原文三上下文反例进一步固定新技能增益，权重臂忘掉一半原正确项目，提示臂可忘掉全部或保住全部。这里用的是构造的二值解码，不能直接估计真实遗忘频率。

### 流程、图表与复现

```text
同一个初始模型和连续提示生成学生样本，缓存前缀及权重
每位老师缓存全词表分数，匹配两个训练臂的监督
在单步诊断分支，分别试教师单步和汇总步，再丢弃分支
常规更新用平均教师 KL。提示臂只更新提示并重新采样
部署保留一个共用软提示，冻结原主干，无教师和路由器
```

![软提示论文原 Figure 1](assets/prompt-fig1.png)

**原图 Figure 1，v1 PDF 第 2 页。** 自上而下读，先让多位老师吃相同文本前缀，各比对学生概率，再求平均 KL。底部标出冻结主干与唯一可学习的共用提示。权重对照保留相同的初始提示，图上展示的是提示臂。 [原图](https://arxiv.org/pdf/2612.40580v1#page=2)

![软提示论文原 Figure 2](assets/prompt-fig2.png)

**原图 Figure 2，v1 PDF 第 6 页。** 原文没有训练实验图，此图为精确解析曲线。横轴教师反差，纵轴冲突指数；虚线是双权重控制，实线比较同为单标量的两种提示响应。零线以上表示单教师一步使另一位教师的局部损失变高，零线以下相反。表内阈值与上面的推导一致。 [原图](https://arxiv.org/pdf/2612.40580v1#page=6)

![软提示论文原 Table 2](assets/prompt-table2.png)

**原表 Table 2，v1 PDF 第 9 页。** 对照其他软提示蒸馏改变的位置。读列「How teachers affect the student」和「What the comparison asks」，可见本文控制的是可训练块以及起始监督。表中没有准确率。原文附录 C 的实验方案包含匹配学习率搜索和保留率检验，作者明示均未实跑。因此没有论文训练的模型规模、数据构造实测、消融准确率、GPU 小时或检查点。未找到作者仓库，可依正文复算两、三上下文。固定前缀理论不能替代自由生成、分词异构和 AdamW 历史下的保留率实验。 [原表](https://arxiv.org/pdf/2612.40580v1#page=9)


<a name="user-content-4-learning-how-to-ask-closing-the-user-information-gap-through-multi-turn-interactions"></a>

## 4. Learning How to Ask: Closing the User Information Gap through Multi-Turn Interactions

首发公告 2026-12-14。作者 Brihi Joshi 等。 [arXiv](https://arxiv.org/abs/2612.17625) · [原文 v1，第 2–6 节与附录 A、E](https://arxiv.org/pdf/2612.17625v1) · [作者项目页](https://brihijoshi.github.io/bluepen/) · [作者代码](https://github.com/brihijoshi/bluepen)

### 问题与机制

**原文。** 对话助手可能反复问近义问题、把好几个问题挤成一句，或者在关键偏好还未知时停止。只用最终推荐结果的奖励，训练时很难知道哪句话值得改。BLUEPEN 让模型在一次更新之前兼任学生、点评者与教师。冻结的模拟用户持有隐藏资料。点评者读完整轨迹、隐藏资料和某一句模型问题，给这句点评。教师只把对应点评加入该时点的历史，仍然给学生已经写下的同一句话逐 token 打分，不重写问题。训练停止行为则依赖整段奖励。对话时没有真正用户的完整资料或点评者，学生可独立决定提问与结束。

### 公式、推导与算例

用户 $`u`$ 的第 $`g`$ 条对话记为 $`\tau_u^g`$，第 $`t`$ 问之前的历史为 $`h_{u,t}^g`$，已采样问句为 $`r_{u,t}^g`$。$`x`$ 是任务说明，$`c_{u,t}^g`$ 是该问点评，$`k`$ 是 token 位置。固定本轮更新前的教师目标：

```math
p^S=\pi_\theta(\cdot|x,h_{u,t}^g,r_{u,t,\lt k}^g),\qquad
p^T=\pi_\theta(\cdot|x,h_{u,t}^g,c_{u,t}^g,r_{u,t,\lt k}^g).
```

教师用 $`K=64`$ 个最高概率 token 定义头部集合。师生都在同一个集合上取各自概率，并把剩余总质量各合成一项，得到 $`\tilde p^S,\tilde p^T`$。这保留总量而省掉存完整词表，丢失了尾内的相对顺序。令 $`m=(\tilde p^S+\tilde p^T)/2`$，局部损失为 $`\ell_{u,t,k}^g`$。

```math
\ell_{u,t,k}^{g}
=\tfrac12 D_{\mathrm{KL}}(\tilde p^S\|m)
+\tfrac12 D_{\mathrm{KL}}(\mathrm{stopgrad}(\tilde p^T)\|m),\qquad
\mathcal L_{\rm crit}=\mathbb E_{u,g,t,k}\,[\ell_{u,t,k}^{g}].
```

式中 $`m`$ 的教师部分也冻结。JSD 的两项是两方分别到中心的 KL。展开 KL 得混合熵减两者熵的算术均值，因此对调两分布不改损失值，训练仍只对学生求梯度。平均按 token、问句、对话、用户四层各先归一，有效问句等权，长对话不会仅因 token 多而增加权重。停止序列以及用户回复不属于点评损失。

令 $`R_u^g`$ 为整段实际训练分数，$`\bar R_u`$ 和 $`\sigma_u`$ 是同一用户 $`G`$ 条对话的均值和标准差，$`\epsilon`$ 防止除零。

```math
A_u^g=\frac{R_u^g-\bar R_u}{\sigma_u+\epsilon},\qquad
\mathcal L=\mathcal L_{\rm GRPO} + \lambda\mathcal L_{\rm crit},\quad\lambda=0.1.
```

GRPO 将组内标准化优势分给该对话所有助手生成 token，包含停止序列。附录 A 的策略项用同批在线采样，参考模型 KL 系数 $`10^{-3}`$，熵奖励系数 $`10^{-4}`$。超过第 12 轮每多一问扣 0.02，最多扣 0.16，到第 20 轮额外扣 0.20；把停止标记与其他文字混发则整条奖励置零。给同一用户算相对优势会消掉该组成绩的整体平移，也压平了任务分的正比例缩放影响，近似程度受 $`\epsilon`$ 影响。

**推演。** 聊书时，问「喜欢快节奏还是慢节奏」可能比再问一次「喜欢什么题材」有用。若得到点评后，教师在「节奏、题材、其余」分配 $`(0.6,0.1,0.3)`$，学生为 $`(0.2,0.5,0.3)`$，混合中心为 $`(0.4,0.3,0.3)`$，JSD 约 0.125 nats；两方尾桶恰好一样，分歧都在头部。两条对话分数 0.8、0.4 时，若用总体标准差是 0.2，组优势约 +1 与 −1。点评训练句子的内容，正优势所及还包括最终停止动作。

### 流程、图表与复现

```text
抽取用户，同一用户在固定模拟条件下生成 8 条独立对话
冻结评估器从对话给任务分，加长度和协议惩罚
用本轮学生参数带隐藏资料和整段轨迹，逐问生成点评
在原始问句位置配对教师、学生分布，保留教师前 64 和尾桶
计算问句 JSD 与带停止序列的 GRPO，一次合并更新
推理保留提问或停止策略，不运行点评者
```

![BLUEPEN 原论文 Figure 2](assets/blue-fig2.png)

**原图 Figure 2，v1 PDF 第 3 页。** 四步从左到右。先采样对话，再从隐藏资料生成逐问点评，第三列给相同问句 token 打分，最后与整段奖励汇合。原图里的两条训练通路解释了 GRPO 对照去掉哪一路。 [原图](https://arxiv.org/pdf/2612.17625v1#page=3)

![BLUEPEN 原论文 Table 1](assets/blue-table1.png)

**原表 Table 1，v1 PDF 第 9 页。** 五次评估的均值和标准差，Turns 是问答对数。ExercisePred、MediQ（此处仅为数据集）的分数是给正确项的概率乘 100，BookRec 是 Hit@1 百分比。BLUEPEN 三列为 74.66、59.35、29.38，最强基线对应 GRPO 的 70.45、51.93 和 DPO 的 27.74。ExercisePred 平均轮数从 GRPO 的 9.23 到 9.57，MediQ 从 4.11 到 4.06，BookRec 对 DPO 从 4.52 到 4.49。准确率和轮数需一起读。作者另给 Prompted、Prompted Self-Refine、SFT 与离线 SDPO。Oracle 是给评估器完整档案的上界参考。 [原表](https://arxiv.org/pdf/2612.17625v1#page=9)

![BLUEPEN 原论文 Figure 3](assets/blue-fig3.png)

**原图 Figure 3，v1 PDF 第 10 页。** 横轴以模型自愿停下处为零点，左边提前截断，右边强制多问；纵轴是相对于停止时的奖励变化。先比较蓝线在左端与右端的走势，再看 GRPO 和零样本对照。BookRec 此图的指标使用 MRR，应区别于 Table 1 的 Hit@1。它衡量评估器还能得到多少信息，不能测真实用户耐心。 [原图](https://arxiv.org/pdf/2612.17625v1#page=10)

![BLUEPEN 原论文 Table 2](assets/blue-table2.png)

**原表 Table 2，v1 PDF 第 13 页。** 比较只开任务奖励、把用户档案直接给教师、逐问点评无档案、整段点评，以及完整方法。ExercisePred 的「档案直接输入」由 9.23 轮升至 12.93 轮，分数只到 70.71；完整方法 9.57 轮得 74.66。逐问把信息转成指导，比直接把答案线索交给教师更有效。 [原表](https://arxiv.org/pdf/2612.17625v1#page=13)

每域 800 训练、200 留出。ExercisePred 合成 20 项档案，五项二值变量决定八类之一，下游用树上路径概率归一后给正确类的分数。MediQ 用病例叙述隐藏信息，对选项概率归一。BookRec 取评论与书籍元数据构造历史，按时间隔开保留书籍，每个候选集一个已知喜欢项、九个匹配干扰项；训练得分是目标倒数名次的平均。训练 Qwen2.5-7B-Instruct，冻结 Qwen3.8-27B 作模拟和评分，更新 100 次，每次 8 用户各 8 段；每问最多 128 token、单次 rollout 预算 4096，点评 160 token 上限。代码仓库含 bluepen 包、项目配置和测试。未复跑，未发现完整 GPU 时间和账单。模拟器的措辞与披露偏差可能影响结论，原文人类试验规模小。

<a name="user-content-5-profile-adapt-lock-row-sparse-fine-tuning-for-continual-and-test-time-adaptation"></a>

## 5. Profile, Adapt, Lock: Row-Sparse Fine-Tuning for Continual and Test-Time Adaptation

首发公告 2026-12-21。作者 Sin Wai Choo 等。 [arXiv](https://arxiv.org/abs/2612.30389) · [原文 v1，第 2–4 节与附录 A–C](https://arxiv.org/pdf/2612.30389v1)

### 问题与机制

**原文。** 当前模型以长思考产生答案，再用这些答案教自己简答。只要某次更新伤害长思考，后续生成的监督也会变差。PAL 在 FFN 里选少数高层行原地修改。每一行是一组事先存在的权重，包含门控投影的一行、上投影的一行、下投影的一列。先用能力探针为每行建立背景活动档案，再挑当前数据活跃但背景活动和历史写入较少的行。已锁行仍参与前向，只从可写集合移除。此文在线实验最终使用硬答案交叉熵，属于闭环自蒸馏，不带逐词教师 KL。

### 公式、推导与算例

$`x`$ 是该 FFN 的输入向量，三个矩阵为 $`W_g,W_u,W_d`$，$`\sigma`$ 是门控激活，$`\odot`$ 是逐项相乘，$`j`$ 是一组中间坐标。

```math
h(x)=\sigma(W_gx)\odot(W_ux),\qquad z(x)=W_d h(x).
```

在固定输入处改变少数行 $`S`$，新旧输出差。写出 $`(W_d+\Delta W_d)(h+\Delta h)-W_dh`$，加减 $`(W_d+\Delta W_d)h`$ 后分出两路。

```math
\Delta z=\sum_{j\in S}\Delta w_{d,j}h_j
+\sum_{j\in S}(w_{d,j}+\Delta w_{d,j})\,\Delta h_j.
```

$`w_{d,j}`$ 是下投影第 $`j`$ 列。第一项可由旧激活约束。$`T_c`$ 是第 $`c`$ 项能力探针，$`\mu_c`$ 是该能力层内平均绝对活动，$`C`$ 为探针桶数，$`f_j^{(c)}=\mathbb E_{x\sim T_c}|h_j(x)|/\mu_c`$。$`p`$ 阶包络定义如下。对第一项用三角不等式，把每行的列改动范数乘活动；再利用 $`\max_c f_j^{(c)}\le C^{1/p} f_j^{bg}`$，得到最坏探针响应变化的界。第二项涉及门控、上投影和前层改动，旧活动无法直接界定全部遗忘。

```math
f_j^{bg}=\left(\frac{1}{C}\sum_{c=1}^{C}(f_j^{(c)})^p\right)^{1/p},\quad p=4,\qquad
\mathrm{Spec}_j=\frac{f_j^{cur}}{\tau_0+f_j^{bg}+\kappa_{\rm cl}\bar e_j}\quad(j\notin R).
```

$`f_j^{cur}`$ 是训练目标 token 的活动，$`R`$ 是锁定集合，锁定行分数置负无穷。$`\tau_0`$ 稳定分母，$`\kappa_{\rm cl}`$ 调历史写入惩罚，$`\bar e_j`$ 为指数型历史痕迹。每步行写入能量为 $`e_{\ell,j}=\|g_{\ell,j}\|_F^2/s_\ell`$，$`g_{\ell,j}`$ 是第 $`\ell`$ 层该组三个向量的梯度，$`s_\ell`$ 是层尺度。能量累加用来决定提交或锁定，近期平滑能量用来决定当下该避开哪些行。

在线目标来自最新模型每题生成八次长解，达六票才保留裸答案 $`y`$。$`\mathcal D_b`$ 是这一批通过的题和答案，学生以简答模式拟合，$`y_t`$ 是答案 token，$`t`$ 只遍历答案区。多数共识是筛选，不是正确性验证，也不会作为额外策略奖励。

```math
\mathcal L_{\rm ans}=-\frac1{|\mathcal D_b|}\sum_{(x,y)\in\mathcal D_b}
\frac1{|y|}\sum_{t=1}^{|y|}
\log p_\theta(y_t|x,y_{\lt t}).
```

**推演。** 两个探针桶里，一行背景活动为 $`(2,0)`$，另一行两项都是 1.1。算术平均会给第一行 1.0、第二行 1.1。四次方包络变成约 1.68 和 1.10。若两行当前活动都是 2、历史痕迹为 0 且 $`\tau_0=0.1`$，分数约为 1.12 和 1.67，先选第二行。若某题有六个长解都答 12，但正确答案是 10，PAL 仍会把 12 当训练标签，错而一致的问题要靠外部评估识别。

### 流程、图表与复现

```text
离线在 U-PROBE 做一次无梯度校准，缓存各层各行的背景包络
每批未标注 GSM8K 题由当前模型采样八条长解，六票达标才取裸答案
前向记录当前活动，反向计算答案损失，只对上层 FFN 候选写入
先探索一个更新步，按累积能量选核心，回滚非核心行
主实验用三步精修核心，提交并锁定它，释放对应稀疏 Adam 状态
下一批用新模型继续造标签，推理直接使用已原地更新的权重
```

已知边界用两阶段提交。主实验每批先探索、选取覆盖候选能量 60% 且至多 256 个的核心，再精修三步。无显式边界的通用变体按连续未被选次数和累积能量判定锁定，超预算按衰减后的优先级回收。稀疏 Adam 为选中行延迟分配 FP32 状态，权重写回 BF16；反向仍会经过相关激活。

![PAL 原论文 Figure 2](assets/pal-fig2.png)

**原图 Figure 2，v1 PDF 第 3 页。** 左侧从背景能力探针建表，右侧两分支分别展示有边界的两阶段提交和无边界的空闲锁定。读绿色块为可写核心、底部回箭头为锁定后排除与释放状态。本文关注图上的 Online self-distillation 支路。 [原图](https://arxiv.org/pdf/2612.30389v1#page=3)

![PAL 原论文 Table 4](assets/pal-table4.png)

**原表 Table 4，v1 PDF 第 6 页。** 原文三条互斥流各 256 个 GSM8K 训练题，不给训练标签。CoT 列检验 16 个留出题能否形成正确共识；Direct 是回访流中题目时 32-token 的简答分数；Usable 是流中达到六票的比例。Qwen3-8B 的 Frozen CoT 为 89.6，Dense Upper-FFN 2.1，EWC 和 LoRA 为 0.0，PAL 89.6，同时 Direct 只有 2.2，与初始 2.1 接近。这里保住造标签的能力未必就学会简答。Qwen3.5-9B 的 CoT 从 Frozen 45.8 到 PAL 37.5，其他三种更新到 0.0；PAL 的简答为 29.3。还比较 Qwen3.5-4B、27B 和 DeepSeek-R1-Distill-Llama-8B。 [原表](https://arxiv.org/pdf/2612.30389v1#page=6)

![PAL 原论文 Table 5](assets/pal-table5.png)

**原表 Table 5，v1 PDF 第 8 页。** 单张 96 GiB PPU 加速卡，固定 MATH 批，热身后四个更新、跑三次。4B 的 PAL 为 12.08 GiB、2,462 tokens/s，Dense Upper-FFN 为 18.34 GiB、2,471 tokens/s，rank-16 LoRA 为 10.06 GiB、2,276 tokens/s。27B 的 PAL 为 75.22 GiB，LoRA 54.86 GiB。这里主要测更新侧，一整轮在线训练还要生成长轨迹。原文 Table 9 中，4B 在线实验的正确共识率无校准、均值、四次方包络、取最大值依次为 25.0%、25.0%、27.1%、31.2%。最大值规则保护范围更大；四次方默认值给选择留出更广的低活动行。Table 6 在适配任务补报随机行与纯梯度行，两组实验范围不同。 [原表](https://arxiv.org/pdf/2612.30389v1#page=8)

探针十桶各 256 个样本，共 2,560；文本部分含长上下文、代码、推理和一般语言等能力。原文有适配配置、训练硬件与详细协议，未找到作者专用训练代码或完整端到端成本。长期锁定的优先级近似未来效用，固定次序和留出规模也限制外推。没有重训复现。

## 基础资料

- **在学生的状态上教。** DAgger 是模仿学习里让专家给学习者到达的状态打标签的经典参考。语言模型 OPD 将状态换成学生已经写出的前缀。 [DAgger 原文](https://proceedings.mlr.press/v15/ross11a.html) · [Thinking Machines Lab 作者技术博客](https://thinkingmachines.ai/blog/on-policy-distillation/)
- **区分训练信号。** 正向 KL 关注老师给概率的区域，反向 KL 从学生高概率区域度量与老师差距，JSD 用共同中心比较。软标签和温度可先用一个小分类模型练习。 [PyTorch 蒸馏基础教程](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html) · [TRL 官方蒸馏文档](https://huggingface.co/docs/trl/distillation_trainer)
- **复查多轮训练的上下文。** BLUEPEN 作者项目页给出三类对话数据与点评流程，可与正文的问句级点评和对话级奖励对照。 [作者项目页](https://brihijoshi.github.io/bluepen/)
