# CCF-A/B 论文精读 · 2026-12-31

## 快速导读

### 1. 用 SGD 做推理强化学习

训练模型解数学题或写代码时，通常用 AdamW。它会记住每个参数过去的梯度和梯度平方，这些状态很占显存。作者想知道，如果答案能自动判对错，能否换成只看当前梯度的 SGD，而模型依然能学会解题。

作者用两种优化器训练同类模型，尽量固定题目、采样和奖励，再比较数学、代码与其他可验证任务上的表现。他们还查看训练前后哪些权重发生了足够大的变化，并对比监督微调与强化学习的梯度。部分实验里，普通 SGD 既能追上 AdamW，也能省显存。 [查看精读](#user-content-paper-adam)

### 2. 降低 SFT 对少数难拟合词元的惩罚

同一道题常有多种正确讲法。常规监督微调遇到模型很难预测的参考词元时，会强力把模型拉向那个答案的原写法。难点在于，有些难预测的词只体现作者的写作习惯，有些却真的是求解的关键。

作者先试着屏蔽一部分低概率词元，再把硬筛选改成平滑的训练损失。每个参考词仍参与计算，模型本来认为几乎不可能出现的词会得到较小的更新。作者用相同的模型、数据和评测比较两种损失，并测试降低学习率或多训一轮能否复现收益。 [查看精读](#user-content-paper-bll)

### 3. 给教师解题过程逐步打分

要挑一份适合小模型学习的教师答案，只看整段答案的语言概率容易被顺滑的解释骗过去。一段冗长的铺垫能稀释某个关键推理跳步，老师的讲述风格也会系统性影响排名。

作者把正确答案先切成若干步。让学生模型在保留题目和最近几步的情况下给当前步骤打分，再给每一步相同的权重。这个分数既可以帮助选教师，也可以从多位教师的候选答案里为每道题挑一份解法。 [查看精读](#user-content-paper-local)

### 4. 从解答开头筛出困难且多样的训练样本

解题轨迹很长时，逐字读完整个候选训练集很贵。作者想利用开头的信息筛题，同时防止训练数据变成一堆同类型的难题。

作者先轻微扰动模型，利用开头约一百个词元的损失把各来源中的简单题筛掉，并给剩余来源分配名额。对入围解法，他们沿微调方向制作几个扰动检查点，比较开头约一千个词元的损失变化，再从不同组中挑样本训练模型。 [查看精读](#user-content-paper-early)

### 5. 在每一步生成时让系统提示参与选词

系统提示可能同时要求语气、格式和内容边界。回答越长，模型越容易只满足其中一部分。作者希望冻结原模型，在它每次选择下一个词元时施加指导。

先用成对的好坏回答训练一个轻量打分头，让它直接查看系统提示。生成时，原模型列出少量候选词元。每个候选再看两条线索，一是打分头判断它多符合系统提示，二是原模型在有系统提示和用中性提示时，对它的偏好变化有多大。把两条线索和原始分数合起来，选出下一词元。 [查看精读](#user-content-paper-syrup)

## 篇目与核验

| 论文 | CCF／展示 | 可核验公开日期 | 引用 |
| --- | --- | --- | ---: |
| [Do We Need Adam? Surprisingly Strong and Sparse Reinforcement Learning with SGD in LLMs](#user-content-paper-adam) | A · Oral | 2026-02-07（arXiv v1） | 11 |
| [Don’t Force the Fit: Bounded Log-Likelihood Loss for Enhanced Reasoning in Large Language Models](#user-content-paper-bll) | A · Oral | 2026-05-05（会议页面） | 1 |
| [The Signal is in the Steps: Local Scoring for Reasoning Data Selection](#user-content-paper-local) | A · Oral | 2025-10-05（arXiv v1） | 17 |
| [Reasoning Quality Emerges Early: Data Curation for Reasoning Models](#user-content-paper-early) | A · Poster | 2026-06-25（arXiv v1） | 3 |
| [SyRuP: Enhancing System-Prompt Following via Reward-Guided Prediction in LLM Decoding](#user-content-paper-syrup) | B · Poster | 2026-07-27（arXiv v1） | 0 |

本期收录 5 篇 2026 年主会论文，4 篇 CCF-A、1 篇 CCF-B，3 篇 Oral、2 篇 Poster。A 类为 ICML，B 类为 EMNLP。ICML Oral 如有配套 Poster，展示统计采用主节目分类。首发以能核实的独立日期为准。BLL 只找到正式会议页面的日期元数据，全文何时公开未能精确确认。TEMP 的 ICML 页面日期为 5 月 5 日，6 月 25 日是可核实的全文预印本日期。引用是北京时间 2026-12-31 的 OpenAlex 快照，按出版物或预印本的对应记录取值，未合并不同索引中的计数。图表源文件、裁切坐标、版本及校验值见 [原图与核验记录](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-31/assets/SOURCES.md)。[CCF 2026 官方目录](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-31/870181.shtml)

<a name="paper-adam"></a>
<a name="user-content-paper-adam"></a>

## 1. Do We Need Adam? Surprisingly Strong and Sparse Reinforcement Learning with SGD in LLMs

### 从奖励到参数更新

**原文事实。** 可验证奖励强化学习（RLVR）先让模型对同一道题采样多份回答，再用答题判定、代码单测或环境规则提供反馈。作者在 GRPO 和 PPO 框架下改变优化器，研究这个场景是否需要 AdamW 的逐参数适应性步幅，以及参数更新在什么尺度上表现出稀疏性。SGD 直接沿批量梯度更新。AdamW 还保存梯度的一阶矩和平方的二阶矩，按坐标归一化，并单独做权重衰减。

```math
\begin{aligned}
\theta_{t+1}^{\text{SGD}} &= \theta_t-\eta_{\text{SGD}}g_t,\\
\theta_{t+1}^{\text{AdamW}}
 &= (1-\eta_{\text{A}}\lambda)\theta_t
 -\eta_{\text{A}}\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon},\\
\mathrm{Sparse}_{\tau}
 &= 1-\frac{1}{n}\sum_{i=1}^{n}
 \mathbf{1}\{|\theta_i^{(1)}-\theta_i^{(0)}|>\tau\}.
\end{aligned}
```

$`t`$ 是优化步，$`g_t`$ 是以策略损失反传得到的梯度，$`\eta_{\text{SGD}},\eta_{\text{A}}`$ 是各自的名义学习率。$`\widehat m_t,\widehat v_t`$ 是经偏差修正的一阶矩及二阶矩，$`\epsilon`$ 防止除零，$`\lambda`$ 是衰减系数。训练前后参数分别记为 $`\theta^{(0)},\theta^{(1)}`$，$`n`$ 是总参数量，$`\mathbf{1}`$ 在条件成立时为 1，原文的数值变化阈值 $`\tau`$ 为 $`10^{-5}`$。AdamW 的归一化相当于给动量乘以各坐标不同的有效步幅，不能直接比较两个名义学习率。同一批次的 GRPO 以同题组内奖励的中心化和尺度归一化形成优势信号，再用裁剪的策略比和 KL 项作损失。PPO 则用独立价值网络和广义优势估计。

**手算。** 设 SGD 的两维梯度为 $`(10^{-3},10^{-6})`$，学习率为 $`0.1`$，参数改变量绝对值是 $`(10^{-4},10^{-7})`$。用原文阈值只会把第一维计为发生更新，稀疏率为 50%。两维的实际更新均非零。这个定义衡量训练前后的阈值稀疏性，对推理本身的矩阵计算量没有直接承诺。

```text
按同一配置抽取题目，生成同题候选组并打分
GRPO 使用组内相对优势，PPO 用价值网络估计优势
反传策略损失，切换优化器，分别校准学习率
比较同模型、同长度预算下的准确率和显存
训练后用同一个变化阈值计数，统计参数变化
```

### 实验、资源与复现

数学训练用 NuminaMath-CoT，代码靠可执行测试，RLVE 靠环境判定。主模型包括 Qwen3-1.7B、Qwen3-8B、Llama-3.1-8B。附录 A 报告 verl、4 张 96 GB GH200、通常 batch 256、两轮、输入上限 1,024；GRPO 数学典型为 3,072 输出词元及每题 4 采样，代码上限 4,096，RLVE 为 8,192。PPO 用 1,024 输出词元和 8 次采样。常用 SGD 学习率 0.1，AdamW 为百万分之一；Qwen3-1.7B 的 PPO 用 SGD 0.01。延长的 RLVE 实验为 500 步，附录另有约 250 步的学习率消融。原文给出 1.7B 策略更新峰值显存减少 15.7 GB，其中两个 FP32 动量缓冲的理论差值为 13.6 GB。总时长、GPU-hours 和费用未找到。

![SGD 和 AdamW 的验证与训练奖励曲线](assets/adam-fig1.png)

图 1 · 论文 Figure 1，PDF 物理第 3 页。左两格为数学、右两格为代码，每组分别显示训练与验证奖励。对比同一小图中的两种优化器；数学与代码的奖励口径不同。

![两类模型在不同长度下的优化器对照](assets/adam-table2.png)

图 2 · 论文 Table 2，PDF 物理第 5 页。按模型和响应长度读相同条件下的 GRPO 行。Qwen3-8B、3K 时六测平均 SGD 55.8、AdamW 55.6，8K 时 70.0 对 69.5；Qwen3-1.7B、8K 时 SGD 56.8 低于 AdamW 的 58.2。动量和 RMSProp 的收益也会随模型和长度变化。

**边界。** 摘要的“低于 0.02%”不是表 4 各行统一上限。Qwen3-8B 数学行约 0.01% 参数越阈，Qwen3-1.7B 有约 0.06%，扩展 RLVE 有约 0.16%。小二阶矩和阈值稀疏性的关系仍依赖精度、优化超参和训练长度。代码链接当前只有一个空 README，缺少论文特定训练及评测实现。本文未跑实验。 [正式论文](https://proceedings.mlr.press/v306/mukherjee26c.html) · [ICML Oral](https://icml.cc/virtual/2026/oral/71027) · [作者仓库](https://github.com/SagnikMukherjee/sgd_adam_rlvr) · [PPO 教程](https://spinningup.openai.com/en/latest/algorithms/ppo.html)

<a name="paper-bll"></a>
<a name="user-content-paper-bll"></a>

## 2. Don’t Force the Fit: Bounded Log-Likelihood Loss for Enhanced Reasoning in Large Language Models

### 将低概率词元的影响限制在有限范围

**原文事实。** 常规 SFT 用正确词元的负对数概率做损失。模型把正确词元的概率估得很小时，交叉熵会非常大。原文先对 NuminaMath-CoT 低概率词元做过滤对照，然后从截断高阶项和重新分配目标词与其余词的权重两个方向得到 BLL。用一个平滑损失替代训练时的逐词元交叉熵，推理依然使用模型原有解码方式。

```math
\begin{aligned}
p &= \pi_\theta(y_t\mid x,y_{\lt t}),\\
\mathcal{L}_{\text{CE}}(p)&=-\log p,\qquad
\mathcal{L}_{\text{BLL}}(p)=\log(2-p),\\
\frac{\partial\mathcal{L}_{\text{BLL}}}{\partial z_j}
  &= \frac{p}{2-p}(p_j-\mathbf{1}\{j=y_t\}).
\end{aligned}
```

$`x`$ 是题目，$`y_{\lt t}`$ 是参考答案前缀，$`y_t`$ 是当前参考词元，$`\pi_\theta`$ 是参数 $`\theta`$ 的模型，$`p`$ 是参考词元概率。$`z_j`$ 和 $`p_j`$ 是词表内第 $`j`$ 项的 logit 和 softmax 概率。**本文推导。** 在 $`p=1`$ 附近，对 $`u=1-p`$ 展开，交叉熵是 $`-\log(1-u)=u+u^2/2+\cdots`$，BLL 是 $`\log(1+u)=u-u^2/2+\cdots`$。两者一阶相同，BLL 的上界是 $`\log 2`$。又因为 $`\partial p/\partial z_j=p(\mathbf{1}\{j=y_t\}-p_j)`$，可见 BLL 的梯度是 CE 梯度乘以 $`p/(2-p)`$，低概率时平滑趋零。

**手算。** 参考词元概率为 0.01，CE 约 4.605，BLL 约 0.688，梯度倍率约 0.0050。若概率为 0.8，CE 约 0.223，BLL 约 0.182，梯度倍率约 0.667。后一词元的绝对梯度仍取决于自身和其他候选的概率。

```text
从数学示范随机取样，按题目与参考答案构造批次
因果模型读参考前缀；按监督掩码取目标词元 logit
计算 log_softmax 并取出参考词元的概率
逐监督位置计算 log(2 - p)，平均并反向更新
评估同设置下的准确率，另测学习率、梯度裁剪和轮数
```

### 实验、资源与复现

主实验从 NuminaMath-CoT 随机采 100,000 条，以 AdamW、全参数、一轮、学习率 1e-5、全局 batch 256、训练序列上限 2,048 训练 Qwen2.5-Math-1.5B/7B、Qwen3-Base 1.7B/4B/8B、Llama-3 1B/8B。7B 使用两张 80 GB A100，bfloat16、ZeRO-3 和 CPU 卸载；推理温度 1.0、输出上限 8,192。小数据消融的 batch 改为 32，跨子集解释时须考虑步数。训练段落未给实际峰值显存、完整步数、时间、GPU-hours 或费用。代码、通用任务各用 OSS-Instruct 与 Alpaca-GPT4 独立训练，不与主数学数据混算。

![低概率词元筛选实验](assets/bll-fig2.png)

图 3 · 论文 Figure 2，PDF 物理第 4 页。Qwen2.5-Math-1.5B 与原 SFT 比，折线表示屏蔽 5%、10%、15% 低概率词元。分左右比较困难任务和一般任务，左右刻度范围不同。这个图检验硬筛选作为动机；正式 BLL 用连续权重。

![不同模型的数学测试主要结果](assets/bll-table1.png)

图 4 · 论文 Table 1，PDF 物理第 7 页。每个模型内部比较 Base、GEM、NEFT、SFT 和 BLL。最右总体平均中，Qwen2.5-Math-1.5B 的 SFT 28.36、BLL 41.56；不要与表 2 的五项平均 31.72 和 46.41 直接相减。表 2 在自身口径下还显示降低学习率得到 23.43，训练两轮为 33.93，普通的全局梯度缩放解释不了该对照中的差距。

**边界。** 低概率只描述当前模型的判断，不能判定标签对不对。学新知识、少见数学符号或关键跳步时，软筛选也可能削弱真正所需的监督。作者用 LLaMA-Factory；未找到独立论文代码或更早带精确日期的预印本。本文未复现。 [正式论文](https://proceedings.mlr.press/v306/zhao26bz.html) · [ICML Oral](https://icml.cc/virtual/2026/oral/71059) · [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory) · [Softmax 与交叉熵教程](https://d2l.ai/chapter_linear-classification/softmax-regression.html)

<a name="paper-local"></a>
<a name="user-content-paper-local"></a>

## 3. The Signal is in the Steps: Local Scoring for Reasoning Data Selection

### 从全文打分改成逐步打分

**原文事实。** 多教师蒸馏先让不同教师给同题生成解答，随后用小模型（学生）衡量哪些示范最容易学。全文平均对数概率 GALP 让大量语气词参与排名。前缀很长时，流畅的自我衔接也会掩盖关键跳步。LALP 给每个步骤分别打分，保留题目、邻近步骤及当前步的内部前缀。平均时每步等权。

```math
\begin{aligned}
a_i &= \frac{1}{|s_i|}\sum_{t=1}^{|s_i|}
  \log p_\theta(s_{i,t}\mid x,s_{\max(1,i-k):i-1},s_{i,\lt t}),\\
\text{LALP}(y\mid x)&=\frac{1}{m}\sum_{i=1}^{m}a_i .
\end{aligned}
```

$`x`$ 是题目，$`y`$ 是候选答案，$`m`$ 是步骤数，$`s_i`$ 是第 $`i`$ 步，$`|s_i|`$ 为其词元数，$`t`$ 是步内位置，$`s_{i,\lt t}`$ 是该步当前词元之前的词元，$`k`$ 是可见的前置步骤数。学生模型 $`p_\theta`$ 随这些条件给当前词元 $`s_{i,t}`$ 打分。用条件概率的链式法则对该步取对数后相加，再除长度，得到 $`a_i`$。全文等词元权重时，长步骤占比大；分步平均把每步权重固定为 $`1/m`$。论文的短窗口消融是可用前缀步骤的 5%–25%，长窗口回到接近 GALP 的教师排序。

**手算。** 设已有两个步骤，其局部平均对数概率分别为 −0.2 和 −2.0，步长分别为 9 和 1。LALP 是 −1.10；在暂时固定各步概率的简化对照里，按词元加权仅为 −0.38。实际 GALP 还用完整历史重算概率，这个演算单独说明权重效应。

```text
对每题采样多位教师的答案，保留终答通过验证的轨迹
用分隔规则切出步骤；对局部窗口逐步取学生词元概率
教师筛选：用一批共有题聚合排名；答案筛选：同题择优
用挑好的完整解答做常规 SFT，再在固定解码预算下评估
```

### 实验、资源与复现

作者在 MATH 和 LIMO 上考察教师选择，在 LIMO 的 817 条题目上比较每题选一条的混合教师设置：DeepSeek-R1、QwQ-32B 和 Qwen3-32B。学生包括 Qwen2.5-7B、Qwen2.5-32B-Instruct、Llama-3.1-8B。选择评分是离线预处理，最终训练仍用常规监督负对数似然，无 RL 奖励。附录给出 4 张 A100、bfloat16、每卡 batch 1 或 2、累积 8、学习率 5e-6 或 1e-5、10 或 15 轮，以及 32,768 推理词元上限、贪心与多采样的不同评测设置。文章未给每种设置的实际总步数、峰值显存、墙钟或 GPU-hours/费用。每份轨迹逐步前向次数上升，可批处理，不能把调用次数直接换算为训练成本。

![窗口大小改变教师排序](assets/local-fig3.png)

图 5 · 论文 Figure 3，PDF 物理第 5 页。横轴是局部上下文窗口比例，纵轴是平均对数概率。追踪三条教师曲线的相对位置，短窗与下游最好教师的排序更一致；纵轴数值本身不是准确率。

![混合教师池的逐题选择结果](assets/local-table3.png)

图 6 · 论文 Table 3，PDF 物理第 6 页。固定学生及 817 道题，比较随机选、GALP 最高、LALP 最低和 LALP 最高。32B 下 LALP 0.726 对 GALP 0.632，提升 9.4 个百分点，单一最佳教师是同文表 2 的 0.719。关键对照是同题候选池和同学生下的结果。

**边界。** 短窗会丢掉远程依赖。如果前面引用了错误结论，后面推导仍可能局部自洽。终答校验是候选池前置条件，局部概率也不等于形式证明。论文附录给出匿名代码链接，查询返回 HTTP 401，无法核对实现；可通过附录与公开 LIMO 评测了解流程。本文未训练。 [正式论文](https://proceedings.mlr.press/v306/just26a.html) · [ICML Oral](https://icml.cc/virtual/2026/oral/71145) · [早期标题与首版](https://arxiv.org/abs/2510.03988v1) · [作者给出的匿名实现](https://anonymous.4open.science/r/lalp-5272/) · [LIMO 评测代码](https://github.com/GAIR-NLP/LIMO/tree/main/eval)

<a name="paper-early"></a>
<a name="user-content-paper-early"></a>

## 4. Reasoning Quality Emerges Early: Data Curation for Reasoning Models

### 用短前缀和权重扰动节省离线筛选

**原文事实。** TEMP 挑的是给 SFT 用的轨迹。轨迹开头通常先处理题意，之后才开始求解。先用开头约 100 个词元挑难题，再用求解初期约 1,000 个词元构造多维损失指纹。随机权重扰动强调题目难度；沿已有微调方向的扰动区分不同轨迹。训练阶段使用选中的完整样本，模型仍能看到完整推理。

```math
\begin{aligned}
d_s^{\text{in}} &= \mathbb{E}_{i\in V_s^d} L_i^{\text{pr}}(\theta_{\text{rnd}}),\\
d_s^{\text{br}} &= \mathbb{E}_{i\in V_s^d}
 [L_i^{\text{pr}}(\theta_{\text{rnd}})-L_i^{\text{pr}}(\theta_0)],\\
N_s &= N\frac{\exp(\sqrt{d_s^{\text{in}}d_s^{\text{br}}})}
 {\sum_{j=1}^m\exp(\sqrt{d_j^{\text{in}}d_j^{\text{br}}})},\\
\theta_j &= \theta_{j-1}+\lambda(1+\xi_j)\odot(\theta_f-\theta_0).
\end{aligned}
```

$`s`$ 为数据源，$`V_s^d`$ 是该源按前缀随机扰动损失聚成两组后保留的困难组，$`i`$ 为样本，$`L_i^{\text{pr}}`$ 为题意理解段的平均负对数概率。$`\theta_0`$ 是起点，$`\theta_{\text{rnd}}`$ 是高斯随机扰动点，$`\theta_f`$ 是同域已有的微调点。$`d_s^{\text{in}}`$ 平均扰动损失，$`d_s^{\text{br}}`$ 平均损失增量。将两项取几何平均再做 softmax，得到预算 $`N`$ 中来源 $`s`$ 的份额 $`N_s`$，$`m`$ 为来源数。$`\lambda`$ 是定向步长，$`\xi_j`$ 是第 $`j`$ 步标准高斯噪声向量，$`\odot`$ 是逐元素乘。用每个定向检查点上的推理段损失组成向量做聚类，优先抽取各簇中从首到尾检查点损失涨幅较大的样本。局部损失平滑时，可用沿方向的有限差分估计方向梯度；论文的上界还要求控制曲率、梯度范数及训练偏离起点的距离。

**手算。** 某来源的保留难题在随机扰动后平均损失 4，未扰动为 3，几何平均为 2。另一来源的两个困难度都为 1，几何平均为 1。两源预算 100 时，前者得约 73 条，后者约 27 条；若前者只剩 60 条，余量重分配。某候选定向轨迹两端的损失为 1.3 和 2.0，则脆弱度是 0.7，在同簇优先于涨 0.2 的样本。

```text
准备基础检查点、已有微调检查点及按来源划分的数据
扰动起点，用开头 100 个词元打分，按源滤掉较容易组
给剩余各源分配预算，在定向检查点上测前 1,000 个推理词元
按损失向量分组，抽取各簇中对扰动较敏感的轨迹
以选中的完整轨迹为目标进行常规 SFT
```

### 实验、资源与复现

M23k 含 23,493 医学选择题，OpenThoughts-Math 含 56,370 数学题；原文称均先校验终答。主对照选 1,000 条，以 Qwen2.5-7B-Instruct 或 Llama-3.1-8B-Instruct 评测。论文报告 Qwen2.5-7B 的 SFT batch 16、5 轮、AdamW 1e-5、5% warmup，M23k 与 OpenThoughts-Math 最大训练长度分别 8K、32K，测试温度 0.7。M23k 10 套测试平均中，TEMP 的顺序消融从 57.69% 依次移除簇内脆弱筛选、代表性、来源预算和难度过滤，降为 56.52%、55.28%、55.02%、54.09%。阈值和路径有共同作用，逐项累积消融只支持该移除顺序。附录与代码提供具体配置与发布的检查点。未找到可核实的全流程硬件卡数、峰值显存、墙钟、GPU-hours 或费用。

![TEMP 选样架构与两段早停](assets/early-fig1.png)

图 7 · 论文 Figure 1，PDF 物理第 2 页。从左往右区分多数据源、开头 100 词元过滤和推理段聚类。灰流是筛选时停止继续处理的样本。

![同一选样预算下需处理的词元](assets/early-fig10.png)

图 8 · 论文 Figure 10，PDF 物理第 8 页。固定选 1,000 条，M23k 需要处理 12.1M 对 37.3M 词元，OpenThoughts-Math 是 30.3M 对 352.9M。柱高按数据集内部比较；单位是筛选需处理的词元，生成候选轨迹、准备检查点和训练各自还有开销。

**边界。** 难度高不代表样本必然准确，方向性打分亦依赖 $`\theta_f`$ 的质量。图 11 显示用明显欠训的方向端点会损害效果。作者实现中读了选择入口、按源选样、参数文件和评测评分。本文未训练或复算论文指标。 [正式论文](https://proceedings.mlr.press/v306/jin26o.html) · [ICML Poster](https://icml.cc/virtual/2026/poster/66359) · [作者项目](https://bigml-cs-ucla.github.io/TEMP-project-page/) · [作者代码](https://github.com/BigML-CS-UCLA/TEMP-ICML) · [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory)

<a name="paper-syrup"></a>
<a name="user-content-paper-syrup"></a>

## 5. SyRuP: Enhancing System-Prompt Following via Reward-Guided Prediction in LLM Decoding

### 让候选下一词元都接受系统提示检查

**原文事实。** 冻结主模型，把系统提示的隐藏态单独作为键值记忆。另一路把用户请求和已生成前缀的隐藏态接起来，查询系统提示。交叉注意力输出与原上下文拼接，通过小型 MLP，取末位置向量，用冻结的词表输出矩阵投影得到候选奖励。成对训练使用同一用户请求下符合给定系统提示的回答和遵循另一系统提示的回答。推理在原模型 top-k 上加奖励，还比较有系统提示和中性提示两路 logits。

```math
\begin{aligned}
A_t&=\mathrm{softmax}(Q_t K_s^\top/\sqrt d)V_s,\quad
r_t(v)=z_t^\top e_v,\\
R(s,x,y)&=\frac{1}{T}\sum_{t=1}^T r_t(y_t),\qquad
\mathcal L_{\text{RM}}=-\mathbb E\log \sigma\bigl(\beta(R^+-R^-)\bigr),\\
\widehat y_t &= \arg\max_{v\in C_t}
 \left[\ell_t(v)+\lambda_r r_t(v)+\lambda_c(\ell_t(v)-\ell_t^{\text{neu}}(v))\right].
\end{aligned}
```

$`Q_t`$ 从用户和生成前缀投影，$`K_s,V_s`$ 从系统提示 $`s`$ 投影。$`d`$ 是隐藏维度，按 $`\sqrt d`$ 缩放点积可使 softmax 的输入避免随维度任意增长。$`A_t`$ 是按键权重对值向量的加权和。$`z_t`$ 是融合后的末位置向量，$`e_v`$ 是词元 $`v`$ 的冻结输出向量，乘积 $`r_t(v)`$ 是奖励分数。$`x,y,T,y_t`$ 分别是用户请求、回答、回答长度和当前参考词元。$`R^+,R^-`$ 是好、坏回答的平均奖励。把得分差经温度参数 $`\beta`$ 和 sigmoid $`\sigma`$ 映射为偏好概率，最大化它等价于最小化上式。推理中，$`C_t`$ 是原模型最高分的候选集合，$`\ell_t,\ell_t^{\text{neu}}`$ 是原提示和中性提示的分数，$`\lambda_r,\lambda_c`$ 分别控制奖励与对照差分。$`\widehat y_t`$ 是最终选出的词元。

**手算。** 若候选 A 和 B 的底座 logits 是 4.0、3.9，奖励是 0、2，两路差分为 −0.1、0.1，那么用默认权重 0.05 和 2.0 后，总分 A 为 3.8，B 为 4.2，选 B。若优质与劣质回答的平均奖励分别是 0.8 和 0.2，$`\beta=1`$ 时模型给前者约 64.6% 的偏好概率，单对损失约 0.437。

```text
训练：冻结底座；同一指令下构造 chosen 和 rejected
对目标回复的词元取奖励并平均；用成对差值更新奖励头
解码：缓存系统提示的隐藏态和两路上下文状态
从原提示一路取 top-k；算奖励与中性提示对照分数
按合成分数贪心选下一词元，追加到两条流并更新缓存
```

### 实验、资源与复现

Multifaceted-Collection-DPO 约 65K 偏好对，固定 Qwen2.5-1.5B-Instruct、Llama-3.2-3B-Instruct、Llama-3.1-8B-Instruct，模型各训自己的奖励头。AdamW 1e-4、weight decay 0.01、线性调度与 10% warmup、训练两轮。主设置 top-10，总生成长度 1,024，除 BoN 等采样基线外用确定性贪心；参数在 Multifaceted-Bench 开发集选择，应用于 IFEval/IHEval 时无任务专训。IFEval 严格提示准确率上，Qwen2.5 为 41.19，略过 GenARM 的 41.00；Llama-3.1 上 71.24，略低于 71.43。表 4 测到默认底座 24.4 ms/token、2.9 GB，SyRuP 53.0 ms/token、3.1 GB，显存相近但增加约 2.18 倍时延；只用奖励头是 25.5 ms/token。训练总步数、训练硬件/显存、全过程 GPU-hours、费用未核实，时延不能直接外推到其他批大小与硬件。

![SyRuP 奖励头训练与解码](assets/syrup-fig2.png)

图 9 · 论文 Figure 2，PDF 物理第 2 页。上排读训练配对及注意力数据流；下排从冻结模型的候选到附加奖励、对照差分、重排序，区分绿色和橙色信号。

![系统提示遵循的主结果](assets/syrup-table1.png)

图 10 · 论文 Table 1，PDF 物理第 6 页。Multifaceted-Bench 五子集，按同一底座的 1–5 分评审得分比较，Qwen2.5-1.5B 从 Base 3.25、GenARM 3.74 到 SyRuP 3.95。其余两底座同样列出对照；这张表的评分口径和 IFEval 的严格通过率不同。

**边界。** top-k 外候选不会被选中，局部分数也无法保证完整回答满足跨段约束。公开实现的训练与解码都用底座输入嵌入为词元计算奖励，论文描述的是冻结输出投影。权重未绑定时两者可能得到不同的奖励分数。解码代码用双流缓存，另设默认重复惩罚 1.03。本文只做静态阅读。 [正式论文](https://aclanthology.org/2026.emnlp-main.1537/) · [EMNLP 展示日程](https://2026.emnlp.org/program/) · [作者代码](https://github.com/ssseoyneee/EMNLP26_SyRuP) · [注意力计算教程](https://d2l.ai/chapter_attention-mechanisms-and-transformers/attention-scoring-functions.html)

## 继续阅读

想先分清数据和损失的作用，可从 LALP 和 BLL 分别看「挑哪条解法」和「如何利用同一条解法」。想估算计算开销，可对照 TEMP 的离线筛选词元数、SGD 的训练显存与 SyRuP 的每词元解码耗时，三者对应不同阶段。 [GRPO 背景](https://arxiv.org/abs/2402.03300) · [公式与 PDF 核验记录](https://github.com/daihuangyu/papers-daily/blob/main/CCF_Papers/2026-12-31/assets/pdf-check.json)
