# OPD 与 OPSD 论文精读 · 2027-01-01

北京时间检索窗口为 2026-12-01 至 2027-01-01 09:15，本期入选 5 篇。入选论文的首次公开公告均在窗口内。图表来自各论文 v1，页码从 PDF 首页计。本文的算例仅用于解释机制。

## 先读这五篇

**SM-OPD。** 蒸馏时，学生可能把老师爱用的连接词和排版也当成解题技巧。研究者先找出学生答对的题，把原答案只改写成老师的文风，再比较老师阅读这两份答案时的内部状态。训练时沿相反方向轻推老师，让它用更接近学生的方式给反馈。再让老师分别站在「前面答对」和「前面答错」两种立场打分，对拿不准的地方少施加压力。[跳到精读](#user-content-1-sm-opd-style-matched-on-policy-distillation-by-steering-the-teacher)

**RICA。** 一个代理做完几十步才收到最终成绩，仅凭这个成绩很难知道是哪一步走偏了。RICA 让模型在看过和没看过技能提示时给同一动作打分，再用近期任务的实际结果检验这些分差是否可信。它结合前后步骤估计每一步的影响，再看把某个词换成「本步平均证据」会改变多少，最后把原有奖惩在步骤和词之间重新分配。[跳到精读](#user-content-2-rica-retrospectively-informed-credit-attribution-for-agentic-reinforcement-learning)

**LinkEdit。** 给模型改一条事实后，它可能答对单独那一问，却仍用旧事实做多步推理。LinkEdit 先向原模型询问它掌握的相关事实，把新事实和这些事实连成路径。训练时老师看得到路径，学生先自己作答。当学生的前文已经被旧事实带偏，方法会从语义、字面命中和概率倾向三个角度减弱这段前文之后的监督。[跳到精读](#user-content-3-linkedit-linking-edited-facts-with-internal-beliefs-for-knowledge-editing)

**CoCo-Alpha。** 工具代理最终知道整轮尝试好坏，却很难从一个总分学到中途什么做法值得保留。研究先教一个模型读回合记录、提炼可复用经验，再让同一个模型一边做任务，一边回看自己的表现。模型拿着复盘笔记给原有动作重新打分，训练更重视受到笔记支持的动作片段，整轮表现仍由环境评分。[跳到精读](#user-content-4-coco-alpha-continual-co-evolving-long-horizon-agentic-on-policy-self-distillation-for-alpha-mining)

**SASR。** 两个模型可以给出同一个首选答案，却给其他选项截然不同的分数，后者也足以被用来蒸馏。SASR 优先检查老师和学生分歧大的位置，分别调整原来鼓励和纠正学生的反馈。每次调整都保留老师原来的首选，并控制整批打分分布改动的幅度。[跳到精读](#user-content-5-same-answer-different-lesson-defending-on-policy-distillation-via-signal-decoupling)

<a name="user-content-1-sm-opd-style-matched-on-policy-distillation-by-steering-the-teacher"></a>

## 1. SM-OPD: Style-Matched On-Policy Distillation by Steering the Teacher

2026-12-31 首次公告。[arXiv 摘要及版本历史](https://arxiv.org/abs/2612.47903) · [原文 v1](https://arxiv.org/pdf/2612.47903v1)。未查到作者公开的整套实现。

**问题与机制（原文）。** 数学题的两个正确解答可能只在 “So” 与 “Therefore”、列表格式和分段上有差异。标准反向 KL 会同时让学生靠近老师的解题内容和表述习惯。作者把解答映射成能忽略指定风格差异的内容，然后构造一个理想教师。实现上，用 1,500 道 DAPO 题采样学生解答，保留 798 条正确解答，按老师习惯改写同一份解答，比对冻结老师读原版与改写版时的激活。图 1 上半部分读一次性方向估计，下半部分读每次更新。学生轨迹、冻结老师打分、蒸馏更新依次发生，箭头上的加法作用于老师。

![SM-OPD 原论文图 1，离线估计方向及在线蒸馏](assets/sm-fig1.png)

**公式与推导。** 令 $`y`$ 为完整答复，$`c=C(y)`$ 为去掉指定风格差异后的内容，$`p_\theta`$ 为学生分布，$`q`$ 为原始教师，$`p_{\theta,C},q_C`$ 为各自内容边缘分布。将联合概率按「内容 × 同内容下的表述」因式分解，并在同一个内容组内求和，得原文式 (3)。

```math
\begin{aligned}
D_{\mathrm{KL}}(p_\theta\|q)
&=\sum_y p_\theta(y)\log\frac{p_{\theta,C}(C(y))p_\theta(y\mid C(y))}{q_C(C(y))q(y\mid C(y))}\\
&=D_{\mathrm{KL}}(p_{\theta,C}\|q_C)
+\mathbb E_{c\sim p_{\theta,C}}D_{\mathrm{KL}}\!\left(p_\theta(\cdot\mid c)\|q(\cdot\mid c)\right).
\end{aligned}
```

令 $`p_0`$ 为初始学生，理想教师取 $`q^*(y)=q_C(C(y))p_0(y\mid C(y))`$。固定 $`C(y)`$，两者的条件风格在 $`\log(q^*/p_0)`$ 中抵消。分解是恒等式，实际神经网络的扰动能否近似实现它，取决于改写保内容及激活干预效果。

```math
d=\frac1M\sum_{j=1}^{M}\left[\bar h_{L}(y_j)-\bar h_{L}(y'_j)\right],
\qquad r=\frac{\alpha\|d\|}{\|\bar h_T\|}.
```

$`j`$ 枚举配对样本，$`M`$ 是对数，$`y'_j`$ 是教师风格版，$`\bar h_L`$ 是第 $`L`$ 层响应 token 的平均隐藏状态，$`\bar h_T`$ 是教师风格解答的平均状态，$`\alpha`$ 缩放向量。把 $`\alpha d`$ 加到该层，实际操作覆盖该层的所有输入 token。采样 token 的基本优势是 $`A_t=\log q_{\alpha d}(y_t\mid y_{\lt t})-\log p_\theta(y_t\mid y_{\lt t})`$，$`t`$ 表示答案位置，问题上下文省略。以 $`-A_t`$ 乘学生 log 概率做固定优势的梯度代理，可看出老师更赞同的 token 会被推高。默认 Cal-OPD 使用三个带同一激活干预的老师视图，根据正负验证提示的分歧设逐 token 死区，带内优势归零，带外保留超过边界的幅度。没有环境奖励，验证提示用于校准蒸馏信号。设三视图对数概率为 $`l_0,l_+,l_-`$，学生为 $`l_S`$，阈值缩放为 $`\lambda=5`$，由普通视图向下与向上的最大偏移定义两边阈值：

```math
\begin{aligned}
\tau_+&=\lambda\max(0,l_0-l_+,l_0-l_-),\quad \tau_-=\lambda\max(0,l_+-l_0,l_--l_0),\\
A_{\mathrm{cal}}&=[l_0-\tau_+-l_S]_+-[l_S-l_0-\tau_-]_+ .
\end{aligned}
```

$`[u]_+=\max(u,0)`$。低于下界时只有第一项，其差值为正，高于上界时只有第二项，变成负更新。

**本文算例。** 某解题思路在学生和老师中的质量分别为 0.30 和 0.60。同一思路下，学生以 80% 概率采用简短写法，老师为 20%。简短版原始对数比是 $`\log[(0.60\times0.20)/(0.30\times0.80)]=-0.693`$，理想教师下则为 $`\log(0.60/0.30)=0.693`$。相同思路会从被压低改为被鼓励。

```text
固定教师，成对读取学生正确原答及内容一致的教师风格改写
平均第 8 层激活差，在开发样本上选择缩放量
每批由当前学生出答案，用三个已干预的老师视图重评分
用校准后的 token 优势更新学生，评测只部署学生
```

**训练、成本与证据（原文）。** 思考型配置使用去重后的 DAPO-Math 14,050 题，每步 256 条、最长 16,384 token，Qwen3-4B-Thinking-2507 → 1.7B，以及 30B-A3B-Thinking-2507 → 4B。8 张 H20 跑 50 步分别耗时 8.16 与 12.53 小时，对应 Cal-OPD 为 8.04 与 10.73 小时。还需预先采样用于构造方向的 1,500 条并拟合缩放量。基础模型另测 4B/8B → 0.6B，用 6,996 道 MATH 题，从单独开发集选择强度。

![SM-OPD 原论文表 1，思考型学生六项数学评估](assets/sm-table1.png)

原文表 1 两个分块分别对应两个师生对。先看 Avg. 六项平均正确率，再看右侧每万字符的连接词频次。每题采样 16 次，温度 0.6、top-p 0.95，训练值取三个种子的平均。Cal-OPD → SM-OPD 为 48.56 → 51.26、61.94 → 65.32，第二个设置仍低于初始学生 67.36。最值得读的是同一训练配方下是否减轻了风格同化。

![SM-OPD 原论文表 3，激活方向和强度消融](assets/sm-table3.png)

表 3 在 4B → 1.7B 设置比较同层随机方向、跨整条推理轨迹的改写方向、提示词与遮蔽基线。只拿同向量范数的随机方向得 49.78，整条推理改写方向得 47.34，完整法得 51.26。可复现性取决于改写规则、层号、强度和评分配方。论文的小规模正确率核对支持「教师能力大体保留」，风格定义及跨语种、跨任务泛化仍待验证。

<a name="user-content-2-rica-retrospectively-informed-credit-attribution-for-agentic-reinforcement-learning"></a>

## 2. RICA: Retrospectively Informed Credit Attribution for Agentic Reinforcement Learning

2026-12-29 首次公告。[原文 v1](https://arxiv.org/pdf/2612.42666v1) · [作者代码](https://github.com/fantasyjjay/RICA-OPSD)。已核对公开仓库内容。

**问题与机制（原文）。** 多轮工具使用中，GRPO 通常把一条轨迹相对同组的成绩广播给所有回复 token。RICA 让同一个旧策略分别在普通交互上下文、附加静态 SkillBank 技能的上下文里对同一批动作重打分，并用近期真实结果校准这两路证据。图 2 上方是历史轨迹和 RetroBank，下方从左到右是当前轨迹、回合归因和回合内部归因。右下角乘法进入策略优化。

![RICA 原论文图 2，双层归因流程](assets/rica-fig2.png)

**公式与推导。** $`D_t`$ 是第 $`t`$ 回合的决策 token 集合，$`N_t=|D_t|`$。$`\ell^T_{ti},\ell^S_{ti}`$ 分别是同一旧策略有、无技能条件下对第 $`i`$ 个已发生 token 的对数概率。用绝对差和两路水平值构造 $`f_{ti}=(|\ell^T_{ti}-\ell^S_{ti}|,\ell^T_{ti},\ell^S_{ti})`$，以 $`x_t=N_t^{-1}\sum_i f_{ti}`$ 池化，再用历史窗口均值和尺度标准化为 $`\tilde x_t`$。令 $`e_t=\mathrm{clip}(\beta^\top\tilde x_t,-b,b)`$，$`\beta`$ 是拟合的权重，$`b`$ 裁剪证据。用二值隐状态 $`z_t`$ 表示是否走在成功路径上。

```math
\psi_t(z)=\exp[(2z-1)e_t/2],\qquad
P_k(z,z')=(1-\kappa)\mathbf1_{z=z'}+\kappa\,\pi^{z'}(1-\pi)^{1-z'}.
```

$`\psi_t`$ 是回合观测势，$`P_k`$ 是由历史成功率 $`\pi`$ 定出的转移核，$`\kappa`$ 是切换到重新采样机制的概率。式中 $`z,z'`$ 指前后回合隐状态。两状态观测势相除得 $`e^{e_t}`$。训练校准器用最终结果与前向预测的二元交叉熵加 $`L_2`$ 正则，拟合用旧批次，滞后批次的 Brier 分数检验相对基准成功率的增益。Brier 分数是预测成功概率与最终二值结果之间的平方误差均值，关门时退回原 GRPO。对当前轨迹加真实结局作为软边界，结合整个序列作前后向平滑，得 $`p_t=\Pr(z_t=1\mid x_{1:T},y_\tau)`$ 与回合信用 $`C_t=p_t-p_{t-1}`$，$`y_\tau`$ 是轨迹结果。

```math
x_t^{(-i)}=x_t+\frac{x_t-f_{ti}}{N_t},\qquad
I_{t,i}=C_t-C_t^{(-i)}.
```

这里用回合均值替代 $`f_{ti}`$ 后仍除以 $`N_t`$，所以出现上式。只改变当前回合的势函数，邻接状态对后验乘上 $`\psi_t^{(-i)}(z_t)/\psi_t(z_t)`$ 后重归一化就能精确求出新信用。策略更新用 $`\widehat A_{ti}=A^0_{ti}m_tw_{ti}`$。$`A^0`$ 是基础 GRPO 优势，$`m_t=1+\alpha d_t`$，$`d_t`$ 来自 $`C_t\mathrm{sgn}(\bar A^0_t)`$ 的标准化、双曲正切和按回合优势质量 $`B_t=\sum_i|A^0_{ti}|`$ 加权去均值，$`\alpha`$ 确保裁剪边界。回合中以 $`J_{ti}=I_{ti}-N_t^{-1}\sum_j I_{tj}`$ 为中心化影响，$`w_{ti}=1+\eta\mathrm{sgn}(A^0_t)J_{ti}/\max(\max_j|J_{tj}|,s_0)`$。$`\eta`$ 控制 token 调节幅度，$`s_0`$ 是稳定性下限。去均值保总优势预算，正乘数保符号。代入 PPO 裁剪代理即可，归因权重停止梯度。

**本文算例。** 前后信心 0.40 和 0.65，回合信用 0.25。中和一个词后两项变为 0.40、0.55，该词影响为 0.10。若回合只有两个可调整 token，影响分别 0.10、0.02，且基础优势均为 1，取 $`\eta=0.2`$ 且下限不主导，则乘数为 1.2、0.8，合计仍为 2。此处数字用于算术说明，论文没有逐词因果干预。

```text
冻结旧策略，用环境采样同组交互并记录奖励、动作片段
用普通/技能上下文重评分，只在历史批次拟合并外样本检验
平滑当前轨迹，按回合与词重分配分组优势
更新策略，把本批特征与结果写入校准历史
```

**实验与复现（原文）。** 训练用 4B、8B Qwen3，8 张 A100、150 次更新、每题 8 条。数据来自 ALFWorld 家务成功、WebShop 完成度与严格成功指标、SearchQA 最多四轮的检索问答。推理使用普通提示，端到端训练时长未披露。表 1 在三种子均值与样本标准差条件下，ALFWorld 分别比 GRPO 多 12.5、11.5 个百分点，8B 到 79.7%，WebShop 8B 的 88.2 是部分得分，该行严格准确率是 74.2。分组基线含纯 OPSD、GRPO+OPSD、RLSD、SDAR 与 AgentOPSD。SearchQA 8B 宏均值为 48.7，纯 GRPO 为 48.9。短轨迹带来的收益较弱。

![RICA 原论文表 1，三种子、两模型尺寸及多任务结果](assets/rica-table1.png)

![RICA 原论文表 3，4B 下的归因消融](assets/rica-table3.png)

表 3 的同一模型配置里，打乱历史结果使 ALFWorld 从 76.6 降至 70.1，WebShop 严格准确率从 71.1 到 65.6。部署复现需固定 SkillBank、环境版本、验证划分和 CPU 侧校准窗口。静态技能和相关性隐状态只提供归因近似。表 1 的窄差值也应结合种子方差阅读。

<a name="user-content-3-linkedit-linking-edited-facts-with-internal-beliefs-for-knowledge-editing"></a>

## 3. LinkEdit: Linking Edited Facts with Internal Beliefs for Knowledge Editing

2026-12-08 首次公告。[原文 v1](https://arxiv.org/pdf/2612.09853v1) · [作者代码](https://github.com/WeiWu2025/LinkEdit)。本节聚焦文本推理中的 OPSD。

**问题与机制（原文）。** 给模型改一条事实会同时牵涉未编辑的关系。先把新事实当图的边，从相关实体出发多提示挖掘原模型内部信念，对候选关系用独立问题验证，剔除旧事实，再选至少包含一条新事实、覆盖不同跳数的路径构建「问句、参考路径」训练对。先过滤老师示范做 SFT，再由学生回答。冻结教师多看一份正确参考路径，对相同学生前缀逐 token 给分。图 2 左边看新旧事实如何进入图，右上看路径如何变成问题，右下看三重权重如何进入自蒸馏目标。

![LinkEdit 原论文图 2，图构建、路径任务和 OPSD](assets/link-fig2.png)

**公式与推导。** $`x`$ 是问题，$`y_{\lt t}`$ 是当前学生已生成前缀，$`c^+`$ 是更新后的参考路径，$`\theta,\theta_0`$ 分别为学生和冻结教师参数。$`p_{S,t}=p_\theta(\cdot\mid x,y_{\lt t})`$，$`p_{N,t}=p_{\theta_0}(\cdot\mid x,c^+,y_{\lt t})`$。原文的逐步前向 KL 为 $`\ell_t=\sum_v p_{N,t}(v)\log[p_{N,t}(v)/p_{S,t}(v)]`$，$`v`$ 是词表 token。把教师熵常数去掉就是软目标交叉熵，经权重归一化后求轨迹期望。

```math
w_t=m^{\mathrm{text}}_t w^{\mathrm{prob}}_t w_t^{\mathrm{sem}},
\qquad
\mathcal L_{\mathrm{HG}}=
\mathbb E_{y\sim p_\theta(\cdot\mid x)}
\frac{\sum_{t=1}^{T}w_t\ell_t}{\sum_{t=1}^{T}w_t+\epsilon}.
```

$`T`$ 是响应长，$`\epsilon`$ 防空权重除零。字面 $`m^{\mathrm{text}}_t=\mathbf1_{t\lt t_c}`$，$`t_c`$ 是检测到旧事实后裁断的位置。另做旧路径 $`c^-`$，得旧参照分布 $`p_{O,t}`$。原文以 $`\widehat s_t=I(p_{S,t},p_{N,t},p_{O,t};y_t)\in[0,1]`$ 合并学生分布及实际采样 token 更靠近旧参照的证据，令 $`w^{\mathrm{prob}}_t=1-\alpha\widehat s_{t-1}`$，$`\alpha`$ 控制衰减，位置 1 为 1。滞后一步是因为下一步才看见这个 token。

```math
\begin{aligned}
E_a(q_t)&=\phi(a,q_t)-\omega(a),\\
\Delta_{t,i}&=\mathbf1_{E_{g_i}(q_t)\lt 0}\,
  \frac{[E_{n_i}(q_t)]_+}{[E_{n_i}(q_t)]_++\beta}\,
  \mathbf1_{d(q_t,n_i)>\tau},\\
w_t^{\mathrm{sem}}&=\exp[-\gamma\max_i\Delta_{t,i}].
\end{aligned}
```

$`q_t`$ 是前缀的双曲嵌入，$`g_i,n_i`$ 是第 $`i`$ 次编辑的主题锥与新事实锥顶。$`\phi`$ 是偏离锥轴的角度，$`\omega`$ 是锥半开角，$`[u]_+=\max(u,0)`$。只有在主题锥内、新事实锥外且双曲距离 $`d`$ 超过阈值 $`\tau`$，才衰减。$`\beta>0`$ 控制角度饱和，$`\gamma>0`$ 控制最大冲突的作用。图 3 先找绿锥边界，再找红色冲突区。字面截断与两个软分数都停止梯度，无额外 RL 奖励。

![LinkEdit 原论文图 3，字面、双曲语义和概率三种权重](assets/link-fig3.png)

**本文算例。** 若前缀仍讨论相关主题，但在新事实锥外，正角差 0.3，$`\beta=0.3,\gamma=1`$ 且通过距离阈值，则语义权重约 0.607。另取 $`\widehat s_{t-1}=0.6,\alpha=0.5`$、字面 mask 为 1，合成约 0.425。另一个无冲突位置权重为 1 时，这一点只占两点加权损失约 30%。

```text
生成并验证信念边，构建包含编辑边的参考路径
过滤教师示范并监督微调；冻结教师
学生采样，计算教师对新路径、旧路径的预测
构造三种无梯度权重，反传归一化前向 KL
推理时学生直接答题
```

**实验与复现（原文）。** MQuAKE-CF-v2 比较 7B Qwen2.5-Instruct 与 8B LLaMA-3.1-Instruct，在 2 至 4 跳自由生成上由 DeepSeek-V4.1-Flash 评判。表 1 先区分教师示范数据是否扩充，再横向读 H-Acc（单跳）与 M-Acc（整条多跳）。无扩充时，LLaMA 从 CODE 的 64.3 到 79.3，Qwen 从 72.7 到 79.3。Qwen 两跳移除语义信号后，M-Acc 从 88.0 降至 82.5，改用欧氏语义为 83.3。移除概率分量为 86.5。图结构是模型已知信念的抽样，事实验证并非外部真值。复现实验还要固定评判模型、信念生成模板和数据扩充预算。补充材料的无增强文本设置中，两阶段只训练 rank 12、alpha 24 的 LoRA。每个编辑独立初始化，HG-OPSD 在 Qwen、LLaMA 分别 20、30 次更新。建图每个实例最多 700 次发现和验证调用。未核到 GPU 小时或端到端训练成本。

![LinkEdit 原论文表 1，文本多跳编辑结果](assets/link-table1.png)

<a name="user-content-4-coco-alpha-continual-co-evolving-long-horizon-agentic-on-policy-self-distillation-for-alpha-mining"></a>

## 4. CoCo-Alpha: Continual Co-Evolving Long-Horizon Agentic On-Policy Self-Distillation for Alpha Mining

2026-12-16 首次公告。[原文 v1](https://arxiv.org/pdf/2612.23219v1)。论文称将公开实现、训练配置、数据和检查点，目前未核到可下载的完整发布。原文没有架构图，方法见第 3 节，以下两张均为原实验表。

**问题与机制（原文）。** 一个代理迭代提出表达式、调用评估工具、读反馈再修改。长轨迹只靠总体历史模拟评分，很难指出哪一次修改有价值。先在基础模型采集的完整日志上，由外部研究者总结成功经验或失败原因，按格式过滤，做复盘能力的 SFT。强化学习阶段，每次更新开始以同一冻结快照完成两项工作：执行任务和写本批复盘。训练时用当前参数，分别在普通与附加复盘的上下文给原动作打分，附加上下文只用作老师条件。

**公式与推导。** $`c_t=(o_0,a_0,\ldots,o_t)`$ 是第 $`t`$ 轮上下文，$`o_t`$ 是工具观测，$`a_t`$ 是推理与工具动作，$`\tau`$ 是一条完成轨迹。复盘监督学习最小化 $`-\mathbb E\sum_\ell\log\pi_\theta(s_{\tau,\ell}\mid x_\tau,s_{\tau,\lt \ell})`$。$`x_\tau`$ 是完整日志，$`s_{\tau,\ell}`$ 是复盘文本第 $`\ell`$ 个 token。强化学习中 $`f`$ 表示任务，$`n`$ 表示组内轨迹，以下省略两索引。$`\tilde c_t=F_C(c_t,s_\tau)`$ 为固定模板插入复盘。令 $`T_\ell=\log\pi_\theta(a_{t,\ell}\mid\tilde c_t,a_{t,\lt \ell})`$，$`S_\ell=\log\pi_\theta(a_{t,\ell}\mid c_t,a_{t,\lt \ell})`$。

```math
g_\ell=\sigma\big(\beta_{\mathrm{o}}\mathrm{sg}(T_\ell-S_\ell)\big),\qquad
\mathcal L_{\mathrm{opsd}}=\mathbb E[m_\ell g_\ell(\mathrm{sg}(T_\ell)-S_\ell)].
```

$`\sigma`$ 是 sigmoid，$`\beta_{\mathrm{o}}`$ 控制门的灵敏度，$`m_\ell`$ 为布尔掩码，仅保留模型输出位置，$`\mathrm{sg}`$ 表示停止梯度。对固定批次求导得到 $`-\mathbb E[m_\ell g_\ell\nabla_\theta S_\ell]`$。这里的学生采样损失是一种按复盘信心加权的似然训练。即便老师分数低，辅助支路一般仍轻微鼓励已采样词，方向不同的奖惩主要由 GRPO 提供。

```math
\begin{aligned}
 A_{f,n}&=\frac{R(\tau_{f,n})-\mu_f}{\sigma_f+\epsilon},\quad r_\ell=\exp(S_\ell-S^{\mathrm{old}}_\ell),\\
 \mathcal L_{\mathrm{grpo}}&=-\mathbb E[m_\ell\min(r_\ell A_{f,n},\mathrm{clip}(r_\ell,1-\epsilon_c,1+\epsilon_c)A_{f,n})]
     +\beta_{\mathrm{KL}}\mathbb E[m_\ell D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{old}})],\\
 \mathcal L&=\mathcal L_{\mathrm{grpo}}+\lambda_{\mathrm{opsd}}\mathcal L_{\mathrm{opsd}} .
\end{aligned}
```

$`R`$ 是任务回报，$`\mu_f,\sigma_f`$ 是同一任务多轨迹回报的均值与总体标准差，$`\epsilon`$ 防零，$`S^{\mathrm{old}}_\ell`$ 是采样快照的普通上下文 log 概率，$`\epsilon_c`$ 是更新比值的裁剪宽度。KL 在普通上下文的词表上计算，$`\beta_{\mathrm{KL}}`$ 控制偏离旧策略的成本，$`\lambda_{\mathrm{opsd}}`$ 控制复盘支路。原文式 (25) 的奖励为 $`R=VC(R_{\mathrm{expl}}+R_{\mathrm{cons}}+R_{\mathrm{perf}})-\eta n_{\mathrm{fail}}`$。有效性 $`V=0.7^{n_{\mathrm{syn}}}0.85^{n_{\mathrm{deg}}}`$ 按语法错、退化次数衰减，覆盖度 $`C=\min(1,n_{\mathrm{valid}}/K)`$，$`K=3`$。三项正分是按表现加权的差异程度、与原结构适度一致和历史模拟表现，$`\eta`$ 是每次可控失败的额外成本。引擎或连接故障排除在可控失败外。

**本文算例。** 同组两条轨迹评分 0.2、0.6，忽略防零项后优势为 −1、+1。第二条轨迹中两个动作词的复盘 log 概率差是 +0.8 和 −0.8。若 $`\beta_{\mathrm{o}}=2`$，门权重分别 0.832 和 0.168。相比平均强化两个词，复盘支路对第一词的梯度约为第二词 5 倍，环境的 +1 优势仍广播给两词。

```text
从完整日志提炼技能，过滤后对复盘答案做 SFT
每次迭代冻结当前模型，采样同组轨迹并计算环境总分
由同一快照对整条轨迹写复盘，保存原动作
当前参数双上下文重评分，联合 OPSD 与 GRPO 更新
刷新快照，部署时直接使用普通交互上下文
```

**数据、成本和实验（原文）。** 以 Qwen3-4B-Thinking 初始化。AlphaOPD-3.5k 包含用于技能 SFT 的 ALPHASFT400 和 ALPHA400 演化任务，后者按 300/50/50 分种子，主实验用另一个种子集合 ALPHA158。比较冻结 4B、Kimi-K3、DeepSeek-V4-Pro 单代理及 AlphaAgent、QuantaAlpha、AlphaPROBE 多代理。表 1 在 CSI500 训练时段 2023-01 至 2024-01、未见种子条件下比较各配置。表 2 换到 2024-02 至 2025-12，用同样组合规则看能否跨时间泛化。IR 是历史模拟超额回报的波动调整量，IC 是信号与后续回报的线性相关，MDD 读离 0 的大小。

![CoCo-Alpha 原论文表 1，训练所用时间段的未见种子结果](assets/coco-table1.png)

![CoCo-Alpha 原论文表 2，跨时间窗口历史模拟结果](assets/coco-table2.png)

表 2 的 v8p2 IR 为 3.657，未训练同骨干是 −2.537，v8p1 仍为 −0.550。不同训练版本的结果反映整套训练与奖励配置的差异，无法单独识别 OPSD 的增益。不同代理的搜索预算也可能不同。报告主表未给跨种子误差条、完整 GPU 时长或纯 GRPO 同配方对照，无法把历史模拟指标外推为实盘结果。

<a name="user-content-5-same-answer-different-lesson-defending-on-policy-distillation-via-signal-decoupling"></a>

## 5. Same Answer, Different Lesson: Defending On-Policy Distillation via Signal Decoupling

2026-12-16 首次公告。[原文 v1](https://arxiv.org/pdf/2612.23878v1)。未核到公开实现。精读聚焦论文的防御接口、效用约束与实验效应。

**问题与机制（原文）。** 教师服务的首选 token 一样时，蒸馏得到的训练信号仍可能不同。SASR 优先对少数分歧强的位置调整反馈，把“学生过于相信某词”和“老师更相信某词”的幅度分开处理，并投影回保留教师决策的概率分布。原文图 2 从学生生成的前缀开始读。左右分支分别处理正向与负向分差信号，整套接口在原有 OPD 学习目标之前运行。

![SASR 原论文图 2，分歧选择、分支调整和保真](assets/sasr-fig2.png)

**公式与推导。** $`c_t`$ 是学生前缀，$`y_t`$ 是已采样 token，$`P_T,P_S`$ 是教师与学生分布，$`\Delta_t=\log P_T(y_t\mid c_t)-\log P_S(y_t\mid c_t)`$。固定上下文时求学生反向 KL 对参数 $`\theta`$ 的梯度，使用 $`\nabla P_S=P_S\nabla\log P_S`$，以及 $`\sum_v\nabla P_S(v)=0`$，得采样近似 $`-\mathbb E\sum_t\Delta_t\nabla_\theta\log P_S(y_t\mid c_t)`$。二词表时令 $`s=\sigma(z)`$ 为学生首选词概率，$`z`$ 为对数几率，$`p`$ 为老师同词概率。

```math
\frac{\partial}{\partial z}D_{\mathrm{KL}}(\mathrm{Bern}(s)\|\mathrm{Bern}(p))
=s(1-s)\log\frac{s(1-p)}{p(1-s)} .
```

将两项 $`s\log(s/p)`$ 与 $`(1-s)\log((1-s)/(1-p))`$ 分别求导，再乘 $`ds/dz=s(1-s)`$ 即得。梯度的方向取决于 $`p`$ 相对 $`s`$ 的位置。防御方按 $`|\Delta_t|`$ 排序选择比例 $`\rho`$，选择标志 $`m_t`$。目标 log 分数变化 $`\delta_t=-\lambda m_tw_t\Delta_t`$，$`w_t`$ 按分差正负取 $`w_+,w_-`$，$`\lambda`$ 是整体强度。投影前的新值为 $`p_t e^{\delta_t}`$，投影后 $`\tilde p_t`$ 保留教师原本的最大概率词。除该词以外全部概率按 $`(1-\tilde p_t)/(1-p_t)`$ 等比调整。

```math
D_{\mathrm{KL}}(\widetilde P_T\|P_T)=
\tilde p_t\log(\tilde p_t/p_t)+(1-\tilde p_t)\log[(1-\tilde p_t)/(1-p_t)].
```

其它 token 的概率比一样，合并求和就得到这个两项 KL。原文要求查询点平均 KL 不超过预算 $`b`$，保留逐点 top-1。$`G_{\rm def}=U_a(R_T)-U_a(\tilde R_T)`$ 两项分别是同一蒸馏设置 $`a`$ 下使用原始和防御接口的学生评估能力。论文在这个约束下以 $`\max_{\tilde R_T}\inf_a G_{\rm def}`$ 表达防御目标。实验覆盖有限设置，未求得全局最优。

**本文算例。** $`s=0.70`$，两个老师 $`p=0.60,0.80`$ 均以同一词为首选。对应梯度约 +0.093、−0.113，梯度下降分别降低、提高学生该词概率。把 0.8 调到 0.75，仍保首选，此处 KL 约 0.0074 nats，说明小幅分布变化也能明显减小差值。

```text
在已发生的学生上下文计算教师分布与差距
按分歧选择位置并调用对应符号的防御调节
投影到保持原教师决策的可行区间，归一化
校验平均 KL 预算，返回受约束的教师分布
```

**训练、成本与证据（原文）。** 使用难度筛选至 6 的 DeepMath-103K。强到弱是 Qwen2.5-3B-Instruct → 0.5B；等容量是 Qwen3-4B-Non-Thinking 数学强化版 → 4B 基础学生。各 40 次更新，批大小 256/1024，响应上限 4096/16384，学习率同为 $`10^{-6}`$。蒸馏优化分别沿用 OPD、ExOPD、FiRe-OPD，奖励在消融里用于监测采样质量。GPU 小时和服务端额外延迟未披露。

![SASR 原论文表 1，强弱模型配对下的 Math Avg@8](assets/sasr-table1.png)

![SASR 原论文图 3，保护方法对不同 OPD 算法的影响](assets/sasr-fig3.png)

表 1 右列是七任务每题采八次后求平均正确率，温度与 top-p 均为 1。保护目标是表中学生得到的能力下降，需对同一种算法比相邻行。OPD 从 7.93 降到 6.22，ExOPD 从 8.15 到 5.38。图 3 的纵轴读相对 vanilla 的下降百分点，红、蓝对照 SASR 与 CMI。表 4 在同一消融评估中，随机选 token 为 60.35%，全方法 58.20%，说明选择位置影响效果。保持逐点首选只能约束贪心行为，包括随机采样在内的总体服务效用需另验。结果来自窄模型和数学任务，复现需报告固定的 KL 预算、假定服务器能拿到的学生分数、投影平局规则及随机种子。

## 检索与基础资料

窗口内的首次发布与实质性修订分别查验。参考 arXiv 分类公告、版本历史、原 PDF 和 OPD/OPSD 术语检索。命中其他方向、标题重复、窗口外公开或仅以 OPD 为背景的候选均排除。以无版本 arXiv ID、DOI、规范 URL 和题名对照全仓清单。代码核对限于公开可见性和项目范围，未训练或复跑五篇的实验。

- 用学生自己生成的前缀理解 on-policy，可读 [Thinking Machines 的 OPD 作者技术博客](https://thinkingmachines.ai/blog/on-policy-distillation/) 和 [DAgger 基础论文](https://proceedings.mlr.press/v15/ross11a.html)。
- 对照开源 API 与基础算例，可读 [Hugging Face TRL 的蒸馏训练器文档](https://huggingface.co/docs/trl/distillation_trainer) 和 [PyTorch 官方知识蒸馏教程](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html)。
- 回顾不训练 critic 的分组优势，可读 [Hugging Face TRL 的 GRPO 文档](https://huggingface.co/docs/trl/grpo_trainer)。
