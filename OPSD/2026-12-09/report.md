# OPD 与 OPSD 论文精读 · 2026 年 12 月 9 日

## 先读这五篇

**1. Not All Teachers Are Reachable｜老师越强，学生越能学会吗？** 作者让同一个小模型分别模仿自己的强化学习版本和两位更大的老师。比完考试成绩，还逐步检查学生能不能复现老师对候选词的判断。接着，作者把强化学习前后的意见混合，测试小模型能否吸收这段变化。数学和代码各有老师时，则比较「按题选老师」和「每道题都混两位老师」各学到了什么。[跳到教师可达性精读](#user-content-paper-reach)

**2. ECOS｜学生开始只会给短答案时，训练之前能看出来吗？** 给学生看正确答案的老师通常更有把握。把老师和学生的差别进一步放大，有时会让学生很快只敢尝试一种说法，甚至提前结束。ECOS 在更新前估算这次学习会让整条回答丢掉多少探索空间，把普通老师带来的变化作为参照。合格的目标原样使用，收缩过猛的目标才重新分配候选词的权重。[跳到 ECOS 精读](#user-content-paper-ecos)

**3. CD-OPD｜一道题错了十步，值得老师逐步纠正吗？** 后面几行可能全是第一处错误的连锁反应。作者抽一些做错的题，让老师每次只替换一步，再让学生把改前、改后两条路线各走几遍，比较最终对错。系统用这些对照训练一个轻量预测器，给其他错题挑出最值得学的一步。正式蒸馏仍对着学生原来写下的线索，避免训练和学生真正遇到的状态脱节。[跳到 CD-OPD 精读](#user-content-paper-cd)

**4. HOPD｜两个生成模型内部的图像表示都不一样，老师怎么给建议？** 学生先用自己的步骤生成图片或视频，再把成品解码、调整尺寸、交给老师的编码器，双方才能在同一个表示空间比较。为了让反馈传回早期步骤而不保存整条计算链，作者只挑几步，重新估算它们合起来会把样本推到哪里。同一份成品反馈分给这些步骤，学生保留原来生成时的步数和节奏。[跳到 HOPD 精读](#user-content-paper-hopd)

**5. R-OPSD｜评分越来越高，图片为什么反而长出格纹？** 奖励模型有时会给某些纹理过高评分，学生把瑕疵当成了应学的方向。作者让冻结的初始模型用同一份噪声分别重建修改前后的图像，只留下它能稳定重现的差别，再把这个差别交给学生。增强版另外滤掉格纹常见的高频，并让同题生成的图片保留一定差异。评估时再用没参加训练的打分器看收益是否真实。[跳到 R-OPSD 精读](#user-content-paper-ropsd)

## 本期范围

北京时间 2026 年 11 月 9 日至 12 月 9 日 09:15。五篇均为 arXiv v1，v1 提交在 12 月 5 日至 7 日 UTC，官方首次索引记录均为 12 月 8 日。按去版本 arXiv 编号、DOI、规范地址和标题对照全仓清单与来源索引。两篇扩散论文的核心是生成器在自身采样状态上的蒸馏或自蒸馏。

本文用**原文**标注作者给出的设定或测量，**本文推演**标注解释与算例，**未核实**标注公开材料中没有确认的字段。图表均来自原论文，不重画实验结果。[本期图表来源](https://github.com/daihuangyu/papers-daily/blob/main/OPSD/2026-12-09/assets/SOURCES.md)

<a name="paper-reach"></a>
<a name="user-content-paper-reach"></a>

## 1. Not All Teachers Are Reachable: A Statistical Manifold View of On-Policy Distillation

[原文](https://arxiv.org/abs/2612.11322) · [PDF v1](https://arxiv.org/pdf/2612.11322v1) · [作者代码](https://github.com/Jmh0527/Not-All-Teachers-Are-Reachable)

### 问题与方法

**原文。** 「教师可达」指存在一套学生参数，能在每一种历史下产生教师的分布。将参数变化时可能得到的所有策略看成统计流形。起点和强化学习后模型的架构一致时，后者的参数给出了一个可达见证。跨规模教师只能实证测在指定训练预算内能接近多少。作者分别考察更大的同家族教师、强化学习前后分布的几何插值或小幅外推、数学与代码专家的路由。

![教师可达性原论文图 1](assets/reach-fig1.png)

**图 1，PDF 第 2 页。** 从左到右是同流水线教师、较大教师、几何混合教师和路由教师。示意流形上的箭头表示从同一学生起点改变分布，右上或右外的点表示理想教师或分布混合。图中的距离和形状是概念示意，拟合测量看后面的曲线。

### 目标、梯度与例子

**原文及本文推演。** 令 $`\theta`$ 为学生参数，$`x`$ 为题目，$`y_t`$ 为学生在前缀 $`s_t=(x,y_{\lt t})`$ 采样的 token。自回归序列概率是所有条件概率的乘积，因此序列反向 KL 的对数比拆成逐 token 之和。把后续轨迹的分布暂时视为固定，单位置就可用一次采样来估计局部更新。

```math
\begin{aligned}
D_{\mathrm{KL}}(\pi_\theta(\cdot\mid x)\Vert\pi_T(\cdot\mid x))
&=\mathbb E_{y\sim\pi_\theta}\sum_t\log\frac{\pi_\theta(y_t\mid s_t)}{\pi_T(y_t\mid s_t)},\\
A_t&=\log\pi_T(y_t\mid s_t)-\log\pi_\theta(y_t\mid s_t).
\end{aligned}
```

固定状态，概率归一化使 $`\mathbb E_{\pi_\theta}[\nabla_\theta\log\pi_\theta]=0`$，所以升高停梯度优势 $`A_t`$ 对应的概率，是局部反向 KL 的下降方向。实践更新采样 token，和对整个序列目标做包含未来前缀影响的完整求导有差别。OPD 阶段不额外调用答题奖励，数学与代码可验证反馈用于老师的前置 RL。若用 $`\mathcal M=\{\pi_\theta:\theta\in\Theta\}`$ 表示架构限制，存在最小值时最佳学生是 $`\pi_T^{\mathrm{proj}}\in\arg\min_{\pi\in\mathcal M}D_{\mathrm{KL}}(\pi\Vert\pi_T)`$。投影口径取决于损失及访问的前缀。

**原文。** $`p_0,p_1`$ 为同前缀下训练前、训练后的分布。$`\lambda`$ 决定教师偏向训练后模型的程度，$`Z_\lambda`$ 对词表索引 $`v`$ 和 $`u`$ 做归一化。$`\lambda`$ 大于一时外推，仍需正概率支持。

```math
q_\lambda(v)=\frac{p_0(v)^{1-\lambda}p_1(v)^\lambda}{Z_\lambda},
\qquad Z_\lambda=\sum_u p_0(u)^{1-\lambda}p_1(u)^\lambda.
```

**本文推演。** 取对数得到相同前缀上仿射混合的 log 概率减 $`\log Z_\lambda`$。逐 token 的 score-function 梯度期望不受这个与 action 无关的常数影响；用一条有限样本或被截断的采样器时，忽略常数仍可能改变更新方差或权重。局部近似依赖弦短、曲率受控。若学生流形在该坐标中有弯曲，即使两端都可达，中间点也只保证在额外条件下接近。按领域路由时用 $`q(v\mid x)=p_{d(x)}(v)`$，其中 $`d(x)`$ 是题目领域；无路由比较 $`q\propto(p_{\mathrm{math}}p_{\mathrm{code}})^{1/2}`$ 和直接在概率域平均。两者目标不同。

**本文算例。** 只考虑 A/B，训练前 .2/.8，训练后 .5/.5，半权混合的未归一化分数为 $`\sqrt{.1},\sqrt{.4}`$，A 是 1/3，算术平均则为 .35。扩展到词表，作者报告 top-16 重合 $`|S_{16}(p)\cap S_{16}(q)|/16`$ 和全词表反向 KL。即使候选集合相同，分数也能差很多，例如两个候选的 .9/.1 与 .5/.5 的反向 KL 约 .368 nats。

### 数据、实现与算力

**原文。** 数学用 DAPO-Math-17k 的 17,398 题。代码从 CodeContests、TACO、APPS、Codeforces 构造 17,398 题，含可执行测试。Qwen3-1.7B 学生比较 1.7B、4B、8B 数学 RL 教师；几何目标在三个尺寸各做五个权重 .8–1.2。双领域统一用 4B。单教师 OPD 一遍 362 步、全局批 48，双域一遍 181 步、批 192，两者学习率 1e-6。双域教师为各自 RL 的第 543 步。训练采样温度 1.0、top-k 20，答案长度上限 10,240。任务测试数学 avg@16、代码 avg@4，温度 .7、top-p .95，和分布探针的采样口径分开。**未披露。** 论文没有给各实验总 GPU 小时；仓库提供训练与评估入口，本文只核查代码。

```text
prepare pre-RL student and same-pipeline math/code teachers
for each comparison, keep initialization and prompt pool fixed
roll out the student; score sampled tokens on the same prefixes
use one teacher, a geometric target, or a prompt-domain route
update with the detached teacher-minus-student log score
measure top-16 overlap and full KL separately from task accuracy
```

### 结果、消融和复现边界

![教师可达性原论文图 2 与表 1](assets/reach-single.png)

**图 2、表 1，PDF 第 4 页。** 上半横轴训练步，下半的 KL 是对数轴。1.7B 同流水线教师组最终重合 .9816、KL .0016；4B、8B 教师组重合约 .75、KL 分别 .2907、.1665。数学平均，三位老师是 29.96、49.71、57.17%，蒸馏学生是 29.81、30.41、33.47%。较大老师的组内拟合更差，但学生答题分仍可稍高，两类指标回答不同问题。

![教师可达性原论文图 4](assets/reach-mix.png)

**图 4，PDF 第 6 页。** 五列分别对应混合权重 .8 到 1.2；每列三条线是不同容量的学生。上排重合、下排 KL，说明局部插值与小幅外推在这些检查点都接近可达。幅度更大的外推不在此对照内。

![教师可达性原论文图 5](assets/reach-route.png)

**图 5，PDF 第 8 页。** 左右是数学与代码，学生固定 4B，对比路由 MOPD、路由外推 ExOPD、GeoMix 和 ProbMix。路由的跨域平均重合/KL .9759/.0036，几何混合 .9173/.0346，概率混合 .8910/.0686。基准表同时显示代码平均 GeoMix 62.18% 高于 MOPD 61.37%。路由改善的是接近对应原始教师的程度，答题分要单独核对。

**局限。** 持续较大的 KL 是这个训练方案下的证据，无法证明任何参数都达不到。各学生评估前缀由自己的采样产生，拟合和访问分布同时变化。要复核容量解释，可在相同保存前缀比较各模型、重复种子，并为较大教师增加预算。原文的局部几何论证也不意味着跨领域所有前缀都能共享同一学生参数达到精确匹配。

<a name="paper-ecos"></a>
<a name="user-content-paper-ecos"></a>

## 2. ECOS: Exploration-Calibrated On-Policy Self-Distillation

[原文](https://arxiv.org/abs/2612.09310) · [PDF v1](https://arxiv.org/pdf/2612.09310v1)

### 问题与机制

**原文。** ExOPSD 把同架构教师与学生的 log 概率差放大。作者在易不稳定的 Qwen3-1.7B 物理题上看到，有些训练很快同时缩短回答并降低 token 熵。ECOS 在更新前计算预测信号，询问一个候选目标比普通老师多压低多少探索。合格的原样保留，过度收缩的通过最小 KL 修正。文章区别了此时还剩多少熵和接受某目标会改变多少熵。

![ECOS 原论文图 2](assets/ecos-fig2.png)

**图 2，PDF 第 4 页。** 左是学生先采样、老师在共同前缀上读核验答案；中间根据 log 概率差拟定目标；右侧以整条回答的熵变化预测决定是否修正。对照 ExOPSD 只做前两段，普通 OPSD 则直接采用教师分布。

### 公式、推导及数值例子

**原文。** 记 $`x`$ 为题、$`a`$ 为已核验答案、$`p_t=p_\theta(\cdot\mid x,y_{\lt t})`$ 为采样学生，$`p_t^T`$ 为额外读 $`a`$ 的 EMA 老师。在受监督位置集合 $`M(y)`$ 上，外推强度 $`\omega`$ 和停梯度目标 $`q_t`$ 决定前向 KL。

```math
q_t^{\mathrm{ext}}=\mathrm{softmax}\bigl(\log p_t^T+\omega(\log p_t^T-\log p_t)\bigr),
\qquad
\mathcal L_{\mathrm{FKL}}=\frac{1}{|M(y)|}\sum_{t\in M(y)}D_{\mathrm{KL}}(q_t\Vert p_t).
```

**本文推演。** 保持 $`q_t`$ 不变，展开 KL 的参数相关部分是 $`-\sum_v q_t(v)z_t(v)+\log\sum_v e^{z_t(v)}`$，$`z_t`$ 是学生 logits、$`v`$ 是 token。求导为 $`p_t-q_t`$，所以短小的直接 logit 更新是 $`\Delta z_t=\alpha(q_t-p_t)`$。若回答长短也会变，令 $`H_t=-\sum_v p_t(v)\log p_t(v)`$，整条自回归回答的链式熵是 $`H_C=\mathbb E_{y\sim p_\theta}\sum_{t=1}^{T(y)}H_t`$，$`T(y)`$ 计有效生成位置和实际返回的 EOS。预测的一阶熵变化是 $`\alpha\widehat\Phi(q)`$。

```math
\begin{aligned}
\widehat g_t&=-p_t\odot(\log p_t+H_t)+(G_{t+1}-c_t)(e_{y_t}-p_t),\\
G_{t+1}&=\sum_{k>t}H_k,\qquad
\widehat\Phi(q)=\sum_{t\in M(y)}\langle \widehat g_t,q_t-p_t\rangle.
\end{aligned}
```

第一项用 softmax 求当前分布的熵导数，$`\odot`$ 表示逐元素乘法。第二项按采样 token $`y_t`$ 的得分导数 $`e_{y_t}-p_t`$ 给之后熵的改变做归因，$`e`$ 是 one-hot。$`c_t`$ 为同 microbatch 其他有该位置的轨迹的平均未来熵，缺样本置零，停梯度。固定且与该动作无关的基线在采样期望中抵消。未来项会区分「当下很确定但后面还有分支」和「马上终止」。截断轨迹将该信号限制在观测范围。

**原文。** 教师参照是 $`B_T=(1+\omega)\min(\widehat\Phi(p^T),0)`$。如果外推不低于参照就使用它；否则在满足 $`\widehat\Phi(q)\ge B_T`$ 的分布里最小化 $`\sum_tD_{\mathrm{KL}}(q_t\Vert q_t^{\mathrm{ext}})`$。加上拉格朗日项 $`-\mu(\widehat\Phi(q)-B_T)`$ 和各行归一化乘子，按 $`q_t(v)`$ 求导，整理得

```math
q_t^\star(v)=
\frac{q_t^{\mathrm{ext}}(v)\exp(\mu\widehat g_t(v))}
{\sum_u q_t^{\mathrm{ext}}(u)\exp(\mu\widehat g_t(u))},
\qquad \mu\ge0.
```

**本文推演。** 同一条轨迹共用 $`\mu`$。倾斜后对 $`\mu`$ 求导，$`\mathrm d\widehat\Phi/\mathrm d\mu=\sum_t\mathrm{Var}_{q_t^\star}(\widehat g_t)`$，所以可用倍增找区间、二分找最小可行值。普通老师总满足参照，因为参照是其非正部分放大；若 $`\omega=0`$，外推即普通老师，必直通。算例只用一位置，设学生 .5/.5，估计向量为 (−1,1)，老师 .65/.35，外推系数 .5。老师预测 −.30，预算 −.45，等价于 A 概率最多 .725。外推按老师赔率的 1.5 次方，A 为 .717，能直通；若另有一个更激进的候选将 A 提到 .80，预测 −.60，修正到 .725 即可，乘子约 $`\tfrac12\log[(.8/.2)/(.725/.275)]\approx.209`$。这里的概率与成本都是教学设定。

### 数据、流程与代价

**原文。** 科学题为 SciKnowEval 的生物、化学、材料、物理；工具任务来自 ToolAlpaca，验证名称、参数键值、调用顺序。答案进教师上下文，学生只见题。Qwen3-1.7B、4B、8B；每任务三种子主对照，另用 42–46 五种子检验两个代表任务。匹配五种子实验一题一轨迹，温度 1、top-p 1，最多 1,024 token，蒸馏掩掉头三个生成位置，每卡 microbatch 1，累积 4 步，教师 EMA 更新比例 .01。FP32 汇总熵、预期变化和二分，校准无额外模型前后向或 rollout，仍有词表统计和跨卡基线开销，不能直接换算为零额外时间。**未核实。** 论文称另附完整配置，公开原文未列全部数据规模、硬件、训练轮数和用时；未取得可验证的代码包。

```text
roll out one student answer and score it with the answer-aware EMA teacher
construct the extrapolated distribution and the valid-token mask
measure local entropy and sum future entropy backward along each answer
estimate candidate and teacher flux with a leave-one-out baseline
leave feasible targets intact; otherwise bracket and bisect one multiplier
minimize forward KL to the detached target, then update the EMA teacher
infer directly with the student
```

### 实验、消融、局限

![ECOS 原论文图 1](assets/ecos-fig1.png)

**图 1，PDF 第 1 页。** Qwen3-1.7B 物理题训练，左为平均完成长度，右为平均 token 熵；横轴优化步。比较普通 OPSD、未校准 ExOPSD 和 ECOS，同一方法的多条线对应不同运行。图是失稳诊断，报警评估另取十个发生坍缩的运行；整条回答信号平均提前 3.3 步检出 10/10，当前 token 效应 2.4 步检出 9/10。

![ECOS 原论文表 1](assets/ecos-table1.png)

**表 1，PDF 第 5 页。** 同样的初始化、数据和预算。ECOS 在 1.7B/4B/8B 的五任务平均为 62.5/69.1/70.3，ExOPSD 60.2/67.5/67.1，普通 OPSD 57.0/65.8/69.2。材料 4B 的 ECOS 比 ExOPSD 低 .3 点，不是每项都提高。

![ECOS 原论文表 2 与表 3](assets/ecos-ablation.png)

**表 2、表 3，PDF 第 6 页。** 五种子物理 1.7B 的平均和标准差由 ExOPSD 的 40.5 ± 13.3 变为 52.2 ± 4.7；化学 4B 两者均值接近。物理 1.7B 的独立三种子消融中，移除未来前缀项从 54.6 到 29.2，固定零预算为 44.6，去基线为 45.4。替换成回退老师或线性混合也较弱。注意两个表的种子数量与平均口径不同。

**局限。** 保证对象是估计的一阶 logit 响应。实际模型的参数共享、裁剪、Adam、回答截断会改变更新效果。熵下降也可以来自学得更准，阈值依赖教师质量。复现实验应同时记录截断率、实际 EOS 位置、校准触发率及留一基线缺失率。

<a name="paper-cd"></a>
<a name="user-content-paper-cd"></a>

## 3. Causally De-duplicated On-Policy Distillation

[原文](https://arxiv.org/abs/2612.08461) · [PDF v1](https://arxiv.org/pdf/2612.08461v1)

### 问题、反事实与训练

**原文。** 长推理的第一处偏差可能制造许多后续高 KL，满轨迹蒸馏会把这些状态都计为监督。CD-OPD 想从错答中挑出换掉以后最能改善结果的一步。每轮冻结学生快照，校准缓冲区用老师局部修复、配对重采样与终点验证估计每步效果；训练缓冲区用线性预测器选一步，只在学生原前缀做标准反向 KL。

![CD-OPD 原论文图 3](assets/cd-fig3.png)

**图 3，PDF 第 4 页。** 上半支路是给校准失败轨迹的逐步反事实分配标签，用共享随机数做配对。下半支路沿原来的学生轨迹算特征、按正分挑一步，teacher logits 由原前缀计算。两支路来自同一轮学生快照，修复分支不进蒸馏损失。Full OPD 基线给所有有效 token 相同权重。

### 公式、推导与直觉

**原文。** 第 $`r`$ 轮、轨迹 $`y`$ 有 $`L`$ 个 token，按换行拆成 $`m`$ 步，步骤 $`u_j`$ 的位置集合是 $`I_j`$。学生前缀 $`s_t=(x,y_{\lt t})`$ 下，令 $`d_t=D_{\mathrm{KL}}(\pi_\theta(\cdot\mid s_t)\Vert\pi_{\mathrm{tea}}(\cdot\mid s_t))`$。局部步骤先对自己的 token 平均，完整损失用步骤长度加权，拆分方式不会改变其每 token 均匀平均。

```math
\ell_j=\frac{1}{|I_j|}\sum_{t\in I_j}d_t,\qquad
\mathcal L_{\mathrm{full}}=\sum_{j=1}^{m}\frac{|I_j|}{L}\ell_j=\frac1L\sum_{t=1}^{L}d_t.
```

固定同一快照，在保留 $`u_j`$ 和改成教师贪心步 $`\tilde u_j`$ 后分别续写。令 $`\tau^{\mathrm{rep}}_{rjk},\tau^{\mathrm{orig}}_{rjk}`$ 是第 $`k`$ 对完整分支，终点验证器 $`R(x,\tau)`$ 为 0/1。每对共享按位置索引的 Gumbel 噪声，不同对独立，通常 $`M=2`$，修复上限 128 token、续写上限 256。被估量是所定义干预下的期望差。

```math
\widehat c^{\mathrm{MC}}_{rj}=\frac1M\sum_{k=1}^M
\left[R(x,\tau^{\mathrm{rep}}_{rjk})-R(x,\tau^{\mathrm{orig}}_{rjk})\right].
```

**本文推演。** 成功率差的估计只要求两侧边际的采样规则正确。共享随机数可以通过正协方差降低差值方差：$`\mathrm{Var}(R_1-R_0)=\mathrm{Var}(R_1)+\mathrm{Var}(R_0)-2\mathrm{Cov}(R_1,R_0)`$，效果取决于耦合。若两次原分支是 0、1，修复后是 1、1，估计效果 .5。另一节即使损失大，改完仍同样错则估计为零，应优先前者。两对的估计较粗，效应还取决于续写预算及替代步骤的质量。

**原文。** 用最后一层在步骤最后 token 的状态 $`h_{rj}`$，归一化并拼接偏置 1 得 $`\phi_{rj}=[h_{rj}/(\|h_{rj}\|_2+10^{-12});1]`$。校准矩阵 $`\Phi_r`$ 每行一条特征，右边是效果向量。用 FP64 SVD，奇异值相对阈值 $`10^{-6}`$。

```math
w_r=\Phi_r^\dagger\widehat c_r^{\mathrm{MC}},\qquad
j^\star=\arg\max_j \phi_{rj}^{\top}w_r,\qquad
\mathcal L_{\mathrm{CD}}=\mathbf 1_{R=0}\mathbf 1_{\phi_{rj^\star}^{\top}w_r>0}\ell_{j^\star}.
```

$`\dagger`$ 是伪逆，把有支撑奇异方向的标签投影后除以对应奇异值，而零空间系数置零，给出最小范数最小二乘解。最早的并列赢家优先。成功、最大预测非正均跳过。快照、特征、选择器停梯度，终点回报用于挑位置，学生实际训练损失仍是该步的 KL。

### 数据、代码和资源

**原文。** 主学生 Qwen3-1.7B-Base，教师 Qwen3-8B，另测 Qwen3-4B 与 DeepSeek-R1-Distill-Qwen-1.5B。数学从 OpenThoughts3-Math 选 31,744 条可核验英文题，1,024 开发，30,720 分四个不重叠的训练块；代码 TACO 25,433 条留 1,000 开发，其余分四轮。核查规范题面、13-gram MinHash（Jaccard 阈值 .8）、向量召回与人工复核。每轮 256 失败样本校准，训练缓冲区单次打乱遍历；主比较相同 LoRA 设定，rank 64、缩放 128。1.7B 和 DeepSeek 实验单 A100 40GB，4B 双卡，使用 BF16。原文表 10 的 1.7B 墙钟 Full OPD / TRD / CD-OPD 为 82.4 / 106.7 / 61.5 小时，峰值分别 37.9 / 39.0 / 39.3 GB。比较已计入校准、续写、SVD、推理及训练。**未核实。** 论文未提供能确认的独立可运行作者仓库，论文附录和伪代码可作复现起点。

```text
for each of four rounds:
    freeze the rollout student and construct separate calibration and train buffers
    for each failed calibration trajectory and each step:
        generate one teacher step and paired original/repaired continuations
        use binary verifier differences as the fit target
    fit the minimum-norm linear predictor
    for each failed train trace, score all original steps
    apply reverse KL on the original tokens of the earliest positive maximum
    discard buffers and predictor before using the next student snapshot
test the student alone with the same answer verifier
```

### 主实验、消融与复现限制

![CD-OPD 原论文表 1](assets/cd-table1.png)

**表 1，PDF 第 6 页。** 八个数学基准按 Avg@16 等权平均。CD-OPD 34.4%、Full OPD 27.7%、TRD 32.6%、最大局部 KL 29.8%、随机步骤 25.4%。前三个是三种子，其他方法多为单种子；冻结老师 53.8% 是参照。Avg@16 为每题采样平均正确率，和 16 次中至少成功一次的 Pass@16 不同。

![CD-OPD 原论文表 2](assets/cd-table2.png)

**表 2，PDF 第 6 页。** 按同一骨干的 Full OPD 归一化，主设置教师处理 token 0.49、训练 FLOPs 0.73；代码 pass@1 52.9→58.2、pass@16 75.1→79.4。校准开销已计入这些比例。Qwen3-4B 和 DeepSeek-1.5B 也有独立对照，勿跨骨干比较归一化数值。

![CD-OPD 原论文图 5](assets/cd-fig5.png)

**图 5，PDF 第 7 页。** 单条示例比较步骤的 KL 与局部替换后验证成功率变化。第 2 步移除 27.1% 后续 KL、成功率加 36.6 点；18 步之后的最大 KL 位置效应 −6.6 点。跨样本中，实测根步骤移除 41.6% 后续散度，对比最大 KL 的 21.5%；预测器的 top-1 根一致率 56.8%。附录还比较多根监督，主设置的单根选择优于 top-2 和所有预测正分步的平均主指标，后两者花更多教师 token。

**局限。** 论文识别的是「给定老师替代步、学生续写策略和二值验证器」下的效果，不能直接等同于普遍真实根因。多处独立错误、修复彼此依赖、续写过短或验证器噪声都可能让单根选择失败。复现应单独报告配对噪声、分步规则、选中比例及反事实标签和训练样本隔离。

<a name="paper-hopd"></a>
<a name="user-content-paper-hopd"></a>

## 4. Hands-on Policy Distillation for Diffusion

[原文](https://arxiv.org/abs/2612.10977) · [PDF v1](https://arxiv.org/pdf/2612.10977v1) · [作者项目](https://sressers.github.io/HOPD/)

### 问题与结构

**原文。** 两个扩散模型的潜变量空间、尺寸和采样日程可以不同。比较同一时间的速度或中间噪声没有自然对齐。HOPD 让学生按原日程完成生成，在老师表示空间衡量生成分布差异，再用 Additive Jump Backpropagation（AJB）把反馈传回少量选中步。独立的 fake 评分器估计当前学生分布；它用学生实际生成的样本训练。学生用同一回放挑出的状态近似重建终点，接收教师与 fake 的差异。

![HOPD 原论文图 2](assets/hopd-fig2.png)

**图 2，PDF 第 4 页。** 左侧是无需保存全图的学生生成，固定桥将学生表示转成教师表示。上路真实终点停梯度训练 fake，下面近似终点送往教师及 fake，先把反馈穿过桥，再回放被挑中的学生步骤。基准 Full-DMD 会对整条生成轨迹求导，步蒸馏常直接对齐局部转移。

### 分布监督、梯度与回放

**原文。** 学生用初始噪声 $`\eta`$ 和编码 $`c_S`$ 生成干净潜变量 $`y_0`$，桥 $`B=E_T\circ R\circ D_S`$ 依次学生解码、可微尺寸调整、教师编码，$`x_0=B(y_0)`$。老师空间的评估时间 $`t`$ 与学生轨迹时间 $`\tau`$ 分开。向 $`x_0`$ 加独立高斯噪声 $`\epsilon`$，得到 $`x_t=(1-t)x_0+t\epsilon`$。原理目标是腐化后学生分布 $`q^B_{\theta,t}`$ 对教师 $`p_{T,t}`$ 的条件反向 KL：

```math
\mathcal L_{\mathrm{DM}}=
\mathbb E_{c,\eta,t,\epsilon}\log\frac{q^B_{\theta,t}(x_t\mid c)}{p_{T,t}(x_t\mid c)}.
```

冻结教师主干，只训练 fake 分支的 LoRA $`\phi`$。$`\bar x_0=\mathrm{sg}(B(y_0))`$ 不向学生传梯度，$`d_T`$ 是潜变量元素数，fake 用独立时间 $`t_f`$ 和噪声 $`\epsilon_f`$ 拟合线性混合路径的速度。

```math
\mathcal L_{\mathrm{fake}}(\phi)=
\mathbb E\frac{\|v_\phi(x_{t_f},c_T,t_f)-(\epsilon_f-\bar x_0)\|_2^2}{d_T}.
```

**本文推演。** $`\mathrm d x_t/\mathrm dt=\epsilon-x_0`$，平方误差最优预测是条件均值。也因此可将速度变换成干净端估计 $`\hat x_i=x_t-tv_i(x_t,c_T,t)`$。在同一个加噪输入分别查教师和 fake，配对可减少共同输入变化带来的差异。令 $`\delta`$ 为正下限、$`M`$ 为查询数，论文使用归一化的 fake 减教师方向：

```math
g_m=\frac{\hat x_{\phi,m}-\hat x_{T,m}}
{\max(d_T^{-1}\|x_0-\hat x_{T,m}\|_1,\delta)},\qquad
\mathcal L_{\mathrm{sur}}=\frac{1}{2M d_T}\sum_m
\|x_0-\mathrm{sg}(x_0-g_m)\|_2^2.
```

求导时右侧标签停止梯度，每项差值在当前点恰好为 $`g_m`$，梯度就是平均方向除 $`d_T`$。这是可实现的分数匹配代理；数值上的归一化和附录里的投影改造 PDMD 都会影响更新方向。PDMD 对教师反馈做可选投影，和 AJB 的重构、局部梯度分开控制。主图 6 的比较使用相同投影配置。蒸馏主实验没有把图像偏好评估分作为直接奖励，单独的 RL 扩展才接终点打分器。

![HOPD 原论文图 3](assets/hopd-fig3.png)

**图 3，PDF 第 6 页。** 灰色轨迹先完整运行，蓝黑位移来自选中状态，末端先加总再取损失。红色反馈共享，绕过未重算步骤。与仅拿一步干净预测做训练的 DMD 近似相比，这里有多个间距加权的局部贡献。

**原文。** 用 $`N`$ 步 Euler 生成，单步为 $`y_{\tau_{n+1}}=y_{\tau_n}-(\tau_n-\tau_{n+1})v_\theta(y_{\tau_n},c_S,\tau_n)`$。均匀选无放回的 $`K`$ 个有序索引，缓存状态 $`\bar y_j`$，选中时间 $`\sigma_j`$，置 $`\sigma_{K+1}=0`$，间距 $`\Delta_j=\sigma_j-\sigma_{j+1}`$。先重建 $`\tilde y_0`$，桥接并得到共享反馈 $`g_y`$。

```math
\tilde y_0=\bar y_1-\sum_{j=1}^K\Delta_jv_\theta(\bar y_j,c_S,\sigma_j),
\qquad
\nabla_\theta\mathcal L_{\mathrm{sur}}
=-\sum_{j=1}^K\Delta_j(\partial_\theta v_\theta(\bar y_j,c_S,\sigma_j))^\top g_y.
```

**本文推演。** 每段用段首速度代替真实速度积分；速度沿同一 rollout 的变化有 Lipschitz 上界 $`L`$ 时，段误差和间隔平方同阶。对随机间隔求期望，论文上界 $`L(Nh_{\max})^2/(K+1)`$，其中 $`h_{\max}`$ 是最大 Euler 步长。对于光滑桥和经高斯腐化的理想分数，第二个界约束固定缓存下重构分数与完整输出分数造成的梯度差。设桥的 Lipschitz 常数为 $`L_B`$、轨迹内速度 Lipschitz 界的均方根为 $`\bar L`$，$`\beta`$ 是局部余项梯度的光滑常数，$`\kappa=(1-t_{\min})^2/t_{\min}^2`$ 则反映最小教师查分噪声。原文给 $`\|g_{\mathrm{rec}}-g_{\mathrm{full}}\|\le\sqrt{\beta\kappa} L_B\bar L (Nh_{\max})^2/(K+1)`$。即使 $`K=N`$ 恢复数值终点，仍省略跨步状态导数。算例令首状态 5，选中时间 .8、.3，速度 2 和 1，则终点约 $`5-.5(2)-.3(1)=3.7`$；若反馈 $`g_y=.4`$，两速度各获 −.20 和 −.12 的梯度。

### 配置、公开状态与结果

**原文。** 视频用 OpenVid 提示，global batch 16，Wan2.1-1.3B 分别向 LTX-2.5-22B、Wan2.1-14B 学习，800 学生更新。跨空间图像为 FLUX.1-dev→SD3.5-Medium，1,200 更新。在视频、跨空间图像、同空间或预训练续跑，$`(N,K,M)`$ 分别为 (25,5,5)、(20,8,8)、(25,6,6)；每次学生更新前做 3、3、2 或 3 次 fake 更新。学生图像和视频 LoRA rank 32；预训练续跑用全参 1.023B DiT、4B FLUX.2-klein 教师。GPIC 首 120k 步用真实图配字幕做 flow matching，续跑对照复用同一初始权重，HOPD 只需 GPIC 字幕作为条件。评测固定噪声种子，VBench 944 提示、DrawBench 200、HPDv2 400、GenEval 553、OCR 1,018。**未核实。** 项目页指向 GitHub，但公开 API 和 Git 均未读到该仓库，未确认可执行作者实现。下文成本是论文实测的 GPU 小时。主文和训练设置表未列统一的 GPU 型号及完整的跨空间训练提示池规模。

```text
for each student update:
    run fresh student rollouts and train each teacher-space fake on full endpoints
    build the additive reconstruction from the latest detached states
    query teacher and fake at M matched corrupted states and average feedback
    backpropagate once through the codec bridge to obtain endpoint feedback
    replay K student calls one by one, scaling feedback by the selected intervals
    accumulate local gradients and update student once
generate using the student sampler without teacher or fake
```

![HOPD 原论文表 1](assets/hopd-table1.png)

**表 1，PDF 第 8 页。** 视频 25 个 Euler 步、评估 256×448，老师还有高分辨率参考。相对 Wan1.3B 的 CFG 3.5 起点，两位老师蒸馏后的学生分别改善 12/14、13/14 个可比指标，输出用 EMA、CFG 1。风格或动态程度存在下降；TF 与 CL 使用不同有效子集，不能简单汇总。

![HOPD 原论文图 5](assets/hopd-fig5.png)

**图 5，PDF 第 10 页。** 左三幅的横轴是共享 120k flow matching checkpoint 之后的新增学生更新，最右改用新增 GPU 小时，含 fake 预热。相同评估 CFG 3 下，起点 GenEval 29.69%；HOPD 100 步后 66.55%（9.85 GPU 小时），FM 额外 20k 步后 37.73%（93.22 GPU 小时）。成本比较不包含老师预训练和共享的 120k 步。同潜空间多教师，HOPD 的 GenEval/OCR exact match 为 95.57%/71.12%，81.54 GPU 小时；Full-DMD 为 92.31%/31.93%，101.12 GPU 小时。

![HOPD 原论文图 6](assets/hopd-fig6.png)

**图 6，PDF 第 11 页。** 跨空间 FLUX.1-dev→SD3.5-M 下比较 AJB、Sparse 与 LeapAlign，横轴学生更新，纵轴不同偏好分。1,800 步三者分别 66.73、68.31、67.64 GPU 小时，AJB 优势发生在相近总开销。单跳的 HPS 从第 300 步 .3030 降到第 1,800 步 .1912；20/4/2 的 HOPD 则由 .3028 到 .3148。

**局限。** 桥的编码和调尺寸可能舍弃信息，fake 的拟合不足会把误差信号传给学生；理论界依赖理想分数、固定缓存和光滑性。视频分数受 CFG、帧率与模型筛选影响。复现时应锁定采样器、codec、每轮 fake 次数、基准生成配置和完整 GPU 计时。

<a name="paper-ropsd"></a>
<a name="user-content-paper-ropsd"></a>

## 5. R-OPSD: Realizable On-Policy Self-Distillation for Diffusion Models

[原文](https://arxiv.org/abs/2612.09044) · [PDF v1](https://arxiv.org/pdf/2612.09044v1) · [作者项目](https://r-opsd.github.io/) · [基线 DiffusionOPSD 作者代码](https://github.com/worldbench/DiffusionOPSD)

### 问题、几何与直觉

**原文。** DiffusionOPSD 在学生自己的生成状态构造沿图像奖励增减的两侧目标。局部奖励梯度选择的方向可能偏向底模很少生成的格纹或细小异常，导致训练奖励升高而留出评估退化。R-OPSD 让同一冻结底模，用共享噪声重建目标及原始锚点，再取重建的位移。R-OPSD+ 在此基础上减弱重复格纹的频段，并对低多样性的同题样本加入有界排斥项。

![R-OPSD 原论文图 2](assets/ropsd-fig2.png)

**图 2，PDF 第 2 页。** 左：有限潜空间欧氏步仍能远离底模常见输出。中：给锚点和移动后目标加同一噪声再成对去噪，取二者差。右：用校正方向恢复原长度，仍沿奖励改善的局部方向。图中的曲面是机制示意，实证在图 5 和图 6。

### 从奖励步到成对重建

**原文。** 对提示 $`c`$，由行为模型在查询噪声 $`\sigma_q`$ 的潜变量 $`z_q`$ 得干净锚点 $`y_0=z_q-\sigma_qv_{\mathrm{old}}(z_q,c,\sigma_q)`$。用解码器 $`D`$ 定义潜域奖励 $`\tilde R(y,c)=R(D(y),c)`$。基线沿单位梯度 $`\hat g(y)`$ 分别上行、下行，做 $`M_{\mathrm{tgt}}=2`$ 步，每步长 $`h=\rho\|y_0\|_2/M_{\mathrm{tgt}}`$，每步投影回半径 $`b=\rho\|y_0\|_2`$ 的球。两侧终点由锚点起步并停梯度，位移为 $`d_\pm=\bar y_\pm-y_0`$。

```math
y_\pm^{(m+1)}=y_0+\Pi_b\!\left(y_\pm^{(m)}\pm h\hat g(y_\pm^{(m)})-y_0\right).
```

**本文推演。** 一阶欧氏预算下，最大化 $`g^\top u`$ 且 $`\|u\|_2\le b`$ 的解沿 $`g`$，由 Cauchy–Schwarz 等号得到。若以底模在给噪声状态的后验 $`p(x\mid z)`$ 为参考，局部平均值移动 $`u`$ 的最小 KL 成本在支持子空间内近似 $`\frac12u^\top\Sigma_z^+u`$，其中 $`\Sigma_z=\mathrm{Cov}(x\mid z)`$、$`+`$ 代表伪逆。指数族的 log 归一化对倾斜量的二阶导是协方差，Legendre 对偶在均值附近取 Hessian 的逆得到该成本。后验不支持的位移没有有限代价。奖励倾斜 $`\pi_\eta\propto p\,e^{\eta\tilde R}`$ 下，对归一化后期望求导得 $`\mathrm d\mathbb E_{\pi_\eta}[x]/\mathrm d\eta=\mathrm{Cov}_{\pi_\eta}(x,\tilde R)`$，奖励局部线性时一阶位移是 $`\eta\Sigma_z g`$。小方差方向自然被压低。

**原文。** 不显式求大协方差。以相同噪声 $`\epsilon_j`$ 构造 $`z_j(y)=(1-\sigma_p)y+\sigma_p\epsilon_j`$，然后给冻结底模的去噪预测 $`\Phi_j`$。每对去噪后相减，最后把总位移缩放回原长度。

```math
\begin{aligned}
\Phi_j(y)&=z_j(y)-\sigma_pv_{\mathrm{base}}(z_j(y),c,\sigma_p),\\
Jd&=\frac1n\sum_{j=1}^n[\Phi_j(y_0+d)-\Phi_j(y_0)],\\
\bar y_\pm^{R}&=y_0+\|d_\pm\|_2\frac{Jd_\pm}{\|Jd_\pm\|_2}\quad(Jd_\pm\ne0).
\end{aligned}
```

对精确高斯噪声去噪器，把观测写成 $`y+\tau\epsilon`$，$`\tau=\sigma_p/(1-\sigma_p)`$。后验均值对观测的 Jacobian 是后验协方差除以 $`\tau^2`$，对成对观测之间的线段积分即得到作者的平均协方差算子。若先验为 $`\mathcal N(\mu,\Sigma)`$，总体增益为 $`J=\Sigma(\Sigma+\tau^2I)^{-1}`$，正特征值 $`\lambda_i`$ 的方向保留比例 $`\lambda_i/(\lambda_i+\tau^2)`$。**本文算例。** 当 $`\Sigma=\mathrm{diag}(4,.25)`$、$`\tau=1`$、$`d=(1,1)`$，第一次重建位移成 (.8,.2)；恢复长度后约 (1.372,.343)，长度仍为 $`\sqrt2`$，但减少低方差方向的相对占比。冻结模型与成对重建分别固定参照和抵消锚点本身的重建偏移。

### 学生损失、工程与资源

**原文。** 新学生干净预测为 $`y_\theta`$。两侧仿射分支 $`y_\theta^+=y_0+\beta(y_\theta-y_0)`$、$`y_\theta^-=y_0-\beta(y_\theta-y_0)`$ 分别回归正负目标，负支的反射把更新推离低奖励方向。$`\gamma_\pm`$ 是停梯度的归一因子，$`\omega`$ 随同提示组内相对奖励上升。R-OPSD 修改停止梯度的目标，保留原损失结构。

```math
\mathcal L=\omega\,\frac{\mathrm{mean}[(y_\theta^+-\bar y_+^R)^2]}{\gamma_+}
 +(1-\omega)\,\frac{\mathrm{mean}[(y_\theta^--\bar y_-^R)^2]}{\gamma_-}.
```

增强版在构造上行方向时，用 DINOv2 同题特征距离的梯度，删除与奖励方向相反的分量，在距离低于底模平均时才生效（最大系数 .5）；之后在重建目标位移滤掉 $`\max(|f_x|,|f_y|)\ge7/16`$ 的频段，再恢复长度。$`f_x,f_y`$ 是每个潜域像素的频率。

**原文。** SD3.5-Medium 和 Z-Image-Turbo 在 Pick-a-Pic 提示上用 rank 32 / alpha 64 LoRA，8 张 A100 80 GB，48 个提示/更新；前者 512 像素、10 步 DPM2、每题 24 图，后者 1024 像素、9 步 Euler、每题 12 图。两者 $`\rho=.10,n=2`$，$`\sigma_p`$ 为 .27/.29；单奖励 100 更新，Open3 300。奖励包括 PickScore、HPSv2.1、CLIPScore、Aesthetic、ImageReward；Open3 为 PickScore/26、CLIPScore、HPSv2.1 之和。DrawBench 用 200 提示每题五图，同噪声配对，另有 PartiPrompts 与人工偏好实验。PickScore 中基线、R-OPSD、增强版每步 137、159、186 秒，含采样和训练。公开模型规格分别约 2.5B 与 6B（去噪骨干）。[Stability AI 模型发布说明](https://stability.ai/news-updates/introducing-stable-diffusion-3-5/)**未核实。** 找到作者项目、附录及基础 DiffusionOPSD 代码，未找到 R-OPSD 独立训练仓库与完整运行产物。

```text
roll out images using the EMA behavior model; cache one query anchor per image
form the baseline two-sided reward targets for each prompt group
with the frozen base, denoise anchor and targets at identical sampled noises
use mean paired displacement and restore its norm
for R-OPSD+, use diversity-aware ascent and remove the patch-lattice frequency band
fit student positive and reflected heads to detached targets; update EMA
at test time, sample the tuned model directly
```

### 核心图表、消融和边界

![R-OPSD 原论文图 5](assets/ropsd-fig5.png)

**图 5，PDF 第 6 页。** SD3.5-M、32 锚点乘五奖励。左轴为重建保留长度比例，同题真实样本方向约 .93，奖励步 .49–.55；中图比剔除前后跨奖励评分，右图比较最高一档频率能量。被剔除分量的高频能量约 21–23%，保留方向约 11–14%。训练奖励对两方向可以同样有利，留出指标才回答泛化质量。

![R-OPSD 原论文图 6](assets/ropsd-fig6.png)

**图 6，PDF 第 7 页。** 在 SD3.5-M PickScore 上对照 DiffusionOPSD、DiffusionNFT、ReFL。左图按八卡墙钟，右三幅对齐训练奖励增量（底模标准差为单位），看留出 DeQA、投机率、格纹。投机指同题同噪声下，相比底模训练奖励升且留出分降。作者比较有基线训练曲线的十个设定，R-OPSD 与增强版分别在八个和七个降低投机率。

![R-OPSD 原论文表 2](assets/ropsd-ablation.png)

**表 2，PDF 第 9 页。** 固定 SD3.5-M PickScore 和 100 步，图中的局部消融使用最终 checkpoint，和对齐训练奖励的图 6 是两种口径。基线 / 重建 / 重建加限频与多样性，投机率为 50.4 / 30.4 / 23.5%，格纹 4.93 / 4.29 / 1.69。重建后只加限频的投机率反升到 31.7，说明格纹与综合投机指标并非同一量。

**局限。** 留出评估器也只是质量代理，底模本身若产生异常频段，重建仍可能保留它。冻结底模会限制真正新、但原分布中少见的能力。对照报告应同时记录同奖励与同步数结果，并检查频谱与真实用户偏好。不同奖励和分辨率下不可直接移用频率、步幅和噪声。

## 辅助资料

- **语言模型在线蒸馏**。从学生采样与逐词教师反馈开始，再看 KL 方向与损失实现。[Thinking Machines Lab OPD 作者博客](https://thinkingmachines.ai/blog/on-policy-distillation/) · [Hugging Face TRL Distillation Trainer](https://huggingface.co/docs/trl/distillation_trainer)
- **信息几何、数学与代码训练**。对照 softmax 的几何分析及可验证 RL 的训练样本构造。[The Information Geometry of Softmax](https://arxiv.org/abs/2602.15293) · [DAPO 作者论文](https://arxiv.org/abs/2503.14476) · [TACO 作者论文](https://arxiv.org/abs/2312.14852)
- **扩散与流匹配**。从连续速度场、Euler 调度和常用两侧奖励目标衔接到本文。[Flow Matching 入门论文](https://arxiv.org/abs/2210.02747) · [Diffusers 调度文档](https://huggingface.co/docs/diffusers/api/schedulers/flow_match_euler_discrete) · [DiffusionOPSD 作者项目](https://diffusionopsd.github.io/)
- **模型与原作者项目**。核对生成器结构、推荐采样设置与实证样例。[SD3.5-Medium 官方模型卡](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium) · [Z-Image 官方模型卡](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) · [HOPD 作者项目](https://sressers.github.io/HOPD/) · [R-OPSD 作者项目](https://r-opsd.github.io/)
