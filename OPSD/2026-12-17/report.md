# OPD 与 OPSD 论文精读 · 2026-12-17

## 先读这五篇

**Cockatiel Singer。** 音乐生成器常在长歌里重复同一段或忘记收尾。作者先尝试让模型照着能看参考歌曲的自己补写音频码，却发现同一段音乐可以有多种相似的听觉实现，硬逼模型选同样的码会干扰续写。随后改为先听整首歌、给收尾和卡循环设门槛，再根据歌曲好坏，让表现好的采样保留原先关注歌词和前文的方式，表现差的采样则尝试改变这种关注。 [跳到 Cockatiel Singer](#user-content-paper-song)

**SAFER。** 给每个字都分配同样的自蒸馏力度，容易把预算浪费在模型已经会做的地方。作者先看一道题的多次作答，把更多权重留给很少有人答对的题和答得差的那份答案；再看教师是否既很确定又同意学生写下的字。两者都成立才减少该位置的权重，最后把省下来的份额分给其他位置。 [跳到 SAFER](#user-content-paper-safer)

**CA-VAL。** 答案对了不代表中间每一步都对。作者问模型自己给出的逐步评分能不能分清贡献大小，做法是在同一个推理岔路上反复续写，比较走某一步和先不指定下一步时的答对率，再请独立标注判断这一步在数学上是否成立。这样就能把「对这位解题者有帮助」和「这一步写得对」拆开看。 [跳到 CA-VAL](#user-content-paper-caval)

**Nanbeige4.3-3B。** 小型智能体通常在长任务的少数关键回合掉链子。作者从历史对话挑出工具使用失败、恢复和收尾等回合，再挑出大教师明显做得更好的场景。小模型在这些场景自己先回答，大模型逐字纠偏，裁判还会把同一批里更多训练力度给表现较弱的回答。 [跳到 Nanbeige](#user-content-paper-nan)

**SENS。** 反复练同一套数学题很快就遇到瓶颈。作者用一次小规模训练培养出第一位教师，让生成器专门出师生意见分歧大、学生又有机会学到的题，利用固定程序算出答案。学生先模仿教师，再换一批新题，挑出教师依然领先的部分做有标准答案的练习，得到下一轮教师。 [跳到 SENS](#user-content-paper-sens)

## 检索范围

北京时间 2026-11-17 00:00 至 2026-12-17 09:15。入选 5 篇。对照 arXiv 提交与修订流、论文首版记录、相关分类公告、全仓历史清单与 sources.json。首发日期使用 arXiv 公告日，清单同时保存 v1 提交时间。这五篇均为首版。CA-VAL 的核心问题是 OPSD 等模型自产信号的有效性，本文将它作为方法审计纳入。Cockatiel Singer 通过对照失败的 OPSD 给出替代方案。 [arXiv 公告时间](https://info.arxiv.org/help/availability.html#announcement-schedule)

<a name="paper-song"></a>
<a name="user-content-paper-song"></a>

## 1. Cockatiel Singer: A Unified Song Foundation Model with Attention-Anchored Post-Training

首发 2026-12-16。开发者提供了音频示例页。论文称推理代码和权重公开，核对到的原文和项目页未提供可验证的代码或权重入口，训练实现亦未核实。 [原文与版本](https://arxiv.org/abs/2612.24481) · [v1 PDF](https://arxiv.org/pdf/2612.24481v1) · [作者示例](https://tonyyouyou.github.io/cockatiel-singer-demo/)

### 原文 · 为什么逐码自蒸馏会把歌教坏

模型把人声和伴奏混合音频编码成每秒 25 个离散码。每个 40 毫秒片段对应一个码，词表容量 32,768。Qwen3-4B Instruct 初始化的生成器读歌词与风格请求，逐码续写。波形解码器将码嵌入加上声学残差，用重叠的 40 秒窗口做整流流解码，产生 48 kHz 立体声。歌词识别和重建辅助头用于训练分词器，推理只需要请求和生成的码。

![Cockatiel Singer 原文 Figure 1](assets/song-fig1.png)

图 1（原文第 2 页）沿左、中、右看分词器、语言模型和解码器。中间使用两条共享历史的条件和无条件分支做引导。右侧残差将语义码补成声学信息，最后输出波形。下图三种训练信号研究沿用这一架构。

开发实验的教师额外看到参考信息，师生在同一条学生前缀上给出下一个码的分布，利用 Jensen–Shannon 散度拟合。开发 SFT 续写会长时间同码或停止失败。OPSD 把八条小样本的相邻重复中位数由 18.2% 压至 0.13%，但正常结束从 7/8 减至 1/8，全部 500 条请求中有 74% 未正常结束。对参考曲的探针也发现，参考强制下的歌词注意份额约从 12.23% 降到 4.45%，每首歌平均 token NLL 从 3.294 升到 6.579 nats。音频微扰与解码种子实验中，码对齐可以很差而音频嵌入依然相似。作者据此提出，一段音乐有多种可接受的码实现，音频码监督容易混入仅对某次实现成立的细节。

![Cockatiel Singer 原文 Figure 2](assets/song-fig2.png)

图 2（原文第 3 页）从左到右比较有参考信息的 OPSD、整曲奖励和注意力锚。同一学生前缀在左侧经过教师与学生两条分支，中间整曲解码后才打分，右侧约束落在歌词、请求与以往音乐的位置分布。三栏是设计对比，定量结论来自同初始化的后训练对照。

原文式 (3) 的 OPSD 目标同样沿学生采样，但散度的概率坐标是下一码。

```math
\begin{aligned}
p_S^t&=\pi_\theta(\cdot\mid x,\hat y_{\lt t}),\quad
p_T^t=\pi_T(\cdot\mid x,z_{\rm ref},\hat y_{\lt t}),\\
L_{\rm OPSD}&=\mathbb E_{\hat y\sim\pi_\theta}\!
 \left[\frac{1}{|\hat y|}\sum_{t=1}^{|\hat y|}
 \mathrm{JS}(p_S^t,\mathrm{sg}[p_T^t])\right].
\end{aligned}
```

$`\hat y`$ 是学生采样的音频码，$`z_{\rm ref}`$ 是仅教师可见的参考，$`\mathrm{sg}`$ 令目标不接收梯度。每个位置沿同一样本前缀比较，码服从音乐码词表。原文按参考时长限制训练采样，采用 100 步、批量 64、学习率十万分之一、温度 0.9；自由续写时取消参考长度限制。损失只从 0.689 降到 0.654 nats，仍接近两个分布支撑集不重叠时 $`\log 2`$ 的 JS 上界。

### 原文公式与推导 · 从整曲奖励到有方向的注意力锚

```math
\begin{aligned}
L_{\mathrm{BT}}&=-\log\sigma(s_\phi(a^+)-s_\phi(a^-)),\\
\kappa&=\ell(y)/\ell^*(x),\\
d(\kappa)&=\exp\!\left[-\left(\max(0,|\log\kappa|-\log1.25)\right)^2\right],\\
R(x,y)&=g_{\mathrm{val}}(y)g_{\mathrm{eos}}(y)
 g_{\mathrm{loop}}(y)\,r_\phi(D(y))\,d(\kappa).
\end{aligned}
```

$`a^+,a^-`$ 是偏好和较差的音频，$`s_\phi`$ 是 Qwen2-Audio-7B 标量评分器，$`\sigma(z)=1/(1+e^{-z})`$ 把分差变成胜率。偏好对按伯努利似然最大化，取负对数便得到首式。$`x`$ 是请求，$`y`$ 是生成码序列，$`D`$ 是冻结波形解码器，$`r_\phi`$ 是用于策略训练的冻结评分器，$`\ell,\ell^*`$ 是输出与配对参考时长。$`g_{\mathrm{val}},g_{\mathrm{eos}},g_{\mathrm{loop}}`$ 分别要求至少两码、在预算内采到 EOS、没有至少 500 个连续相同音乐码。$`d`$ 在 80% 到 125% 的目标时长内等于一。把时长比例取对数，互为倒数的快慢偏差得到相同惩罚。

```math
\begin{aligned}
A_i&=(R_i-\bar R)/(\sigma_R+\epsilon),\\
\rho_{it}&=\pi_\theta(y_{it}\mid x,y_{i,\lt t})/
 \pi_{\theta_{\mathrm{old}}}(y_{it}\mid x,y_{i,\lt t}),\\
\bar\rho_{it}&=\mathrm{clip}(\rho_{it},1-c,1+c),\\
L_{\mathrm{PG}}&=-\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|y_i|}
 \sum_{t=1}^{|y_i|}\min(\rho_{it}A_i,\bar\rho_{it}A_i).
\end{aligned}
```

$`G`$ 是一组采样数，$`i,t`$ 分别索引歌曲和位置。$`\bar R,\sigma_R,\epsilon`$ 是组均值、标准差和稳定项，零方差组置零。$`\pi_{\theta_{\mathrm{old}}}`$ 为本批采样快照，$`\pi_\theta`$ 为当前策略，$`c=0.2`$。比例从旧策略的数据估计新策略代理目标，裁剪对过大的单步改变限幅。先按每首长度取平均，避免长歌仅因码多而得到更多总权重。EOS 也计入梯度。

```math
\begin{aligned}
\bar\alpha_{tj}&=\frac{1}{H}\sum_{h=1}^{H}\alpha^{(h)}_{tj},\\
p^t_\theta(j)&=\bar\alpha_{tj}\Big/\sum_{k\lt t}\bar\alpha_{tk},\quad j\lt t,\\
q^{it}&=p^{it}_{\theta_{\mathrm{old}}},\quad m=(p+q)/2,\\
\mathrm{JS}(p,q)&=\tfrac12\mathrm{KL}(p\Vert m)
 +\tfrac12\mathrm{KL}(q\Vert m),\\
L_{\mathrm{attn}}&=\frac{1}{G}\sum_i\frac{A_i}{|y_i|}
  \sum_t\mathrm{JS}(p^{it}_\theta,q^{it}),\\
L&=L_{\mathrm{PG}}+\lambda L_{\mathrm{attn}},\quad \lambda=0.5 .
\end{aligned}
```

$`\alpha^{(h)}_{tj}`$ 是末层第 $`h`$ 头对位置 $`j`$ 的注意力概率，$`H`$ 是头数。移去自位置后，$`p`$ 在严格过去上再归一化。冻结的 $`q`$ 沿同一条采样轨迹，$`m`$ 是混合分布。$`\mathrm{KL}(p\Vert q)=\sum_jp_j\log(p_j/q_j)`$，这里的 $`j`$ 是上下文位置。最小化时 $`A_i>0`$ 的歌曲拉近注意力，$`A_i\lt 0`$ 的歌曲推远。首次更新前两策略相同，锚的梯度为零，第二个优化 epoch 才开始发挥作用。

```math
\begin{aligned}
\partial_{p_j}\mathrm{JS}(p,q)&=\tfrac12\log\frac{2p_j}{p_j+q_j},\\
p=q+\delta,\ \sum_j\delta_j&=0,\\
\mathrm{JS}(q+\delta,q)&=\tfrac18\sum_j\delta_j^2/q_j
 +O(\|\delta\|^3).
\end{aligned}
```

$`\delta_j`$ 是第 $`j`$ 项偏移，要求 $`q_j>0`$。将两个 KL 展开后，混合项的导数与 $`+1/2`$ 抵消，留下对数比。把对数比在 $`\delta=0`$ 附近展开为 $`\delta_j/(4q_j)`$ 加高阶项，再积分就得到二次型。对同样的偏移，小注意份额对应更大局部代价。负优势翻转该局部项，锚本身没有强制稳定界限。

**本文算例。** 两首歌奖励 0.8 和 0.2，忽略稳定项，优势约为 +1 与 −1。把原先「歌词、前文」注意份额从 0.7、0.3 改成 0.6、0.4，JS 约 0.0055 nats。相同改动在好歌增加约 0.0028 的单歌锚损失，在差歌减少约 0.0028，尚未乘组平均与 token 平均。时长超过参考两倍时，若三个门都通过，时长权约 0.802。

### 实现、成本和实验

```text
for request in sampled_requests:
    freeze a rollout snapshot and sample eight songs
    cache old token log probabilities and final-layer queries/keys
    gate completed songs, decode survivors, score and normalize reward
for each of two optimization epochs:
    recompute ratios and aligned strict-past attention in query chunks
    update the policy with clipped sequence reward and signed JS anchor
at inference: sample codes with CFG, then decode the complete stream
```

原文分词器使用 720 万首歌语料，后训练候选池 14,600 条请求。120 次更新的两项受控实验各用 480 条请求、3,840 条采样、8 个加速器，生成温度 0.9，训练采样只跑条件分支。完整末层注意矩阵的计算复杂度仍随长度平方增长，原文使用 CPU 缓存旋转编码后的 Q/K、查询分块与检查点减小峰值内存。解码奖励阶段用 50 次积分。推理使用分类器自由引导混合条件与无条件 logits，再解码。未核实端到端训练 GPU 型号、GPU 小时、偏好对来源与完整训练语料的可下载性。

![Cockatiel Singer 原文 Table IV](assets/song-table4.png)

表 IV（原文第 11 页）为 500 条留出请求，英语 452 条、中文 48 条，每个系统每条请求保留一首。SFT、匹配 GRPO 与 AAPO 的 SongEval 是 3.908、4.154、4.474，SongBench 是 5.992、6.363、6.681，Audiobox 是 7.331、7.436、7.642。右侧未完成数的列标是百分比，依次为 3.6%、0%、0%。外部对照包括 HeartMuLa、ACE-Step、MiniMax-Music3、LeVo 2 和 YuE2，使用各自推荐设置。三种分数有独立刻度，只在列内比较。自动评估器之间存在偏好差异，论文未用听众盲评验证这些主结果。

![Cockatiel Singer 原文 Figure 4](assets/song-fig4.png)

图 4（原文第 11 页）用同一批 500 首参考曲做强制前缀评估。左图横轴是歌曲时间、纵轴是相对 SFT 的注意力熵变化，中图比较每首歌的偏移分布，右图拆成初始位置、歌词、风格和历史音乐等区域。GRPO 和 AAPO 只改变锚这一项；相对 SFT，AAPO 的上下文与参考 NLL 漂移更小。注意力份额是相关诊断，缺少干预性消融来证明某个区域的注意变化造成质量提升。匹配 GRPO 未使用初始策略 token KL，因此对照只支持同奖励与同训练设置下锚的附加价值。

<a name="paper-safer"></a>
<a name="user-content-paper-safer"></a>

## 2. SAFER: Saturation-Aware Supervision Allocation for Feedback-Conditioned Self-Distillation

首发 2026-12-16。原文和定向检索未定位到作者专用训练仓库。评测与超参可从附录复核。 [原文与版本](https://arxiv.org/abs/2612.23791) · [v1 PDF](https://arxiv.org/pdf/2612.23791v1)

### 原文 · 已经会的地方消耗了多少监督

反馈条件自蒸馏让学生先作答，再由能看评测反馈或同组成功答案的自教师给每个位置一个完整分布。学生还由最终结果进行组相对强化学习。SAFER 的问题是，统一 token 权重会随着训练逐渐把大部分监督分给高置信度、教师仅复述学生已输出内容的位置。Qwen3-1.7B Materials 的诊断中，教师熵至少 0.01 的位置份额从 20% 降至 1.4%，组内全对的题从 17% 增至 56%。冻结前缀、替换未来八个 token 的诊断中，低熵但教师反对学生的区域带来约 +6.1 个百分点的完成改进，低熵且同意学生的区域约 +0.1。于是只对两者同时成立的情形减权。

![SAFER 原文 Figure 3](assets/safer-fig3.png)

图 3（原文第 5 页）按一次更新从左到右读。基线的采样、可监督 token 掩码、教师分布和 KL 都复用。第三栏把响应权重广播到每个位置，再乘 token 权重。蓝色给低于均匀权重的位置，红色得到更多，掩码外的位置仍为空。最右方仍同时更新强化学习与密集监督。

### 原文公式、训练目标与推导

```math
\begin{aligned}
M_i&=\sum_t m_{it},\quad M=\sum_i M_i,\quad
a_i=\frac{\sum_t m_{it}A_{it}}{M_i},\\
\nu_j&=1-p_j,\quad r_i=\sigma(-a_i/T_a),\\
g_i&=w_{\min}+(1-w_{\min})\nu_j r_i,\\
h_{it}&=-\sum_v\pi_T(v\mid c_{it}^{T})\log\pi_T(v\mid c_{it}^{T}),\\
\alpha_{it}&=\pi_T(y_{it}\mid c_{it}^{T}),\\
c_{it}&=\sigma((\tau_H-h_{it})/s_H),\quad u_{it}=1-\lambda c_{it}\alpha_{it}.
\end{aligned}
```

$`i`$ 是响应，$`j`$ 是其题目组，$`t`$ 是位置，$`v`$ 是词表 token。$`m_{it}`$ 是基线反馈有效掩码，$`A_{it}`$ 是基线强化学习优势，$`a_i`$ 是覆盖部分的平均优势，空响应的密集分支不贡献。$`p_j`$ 为同题组正确率，$`\nu_j`$ 为剩余失败比例。温度 $`T_a`$ 控制落后响应的补偿幅度，$`w_{\min}`$ 保护已会题的最低份额。$`c_{it}^{T}`$ 是题、学生历史与反馈拼成的教师上下文。对教师熵 $`h_{it}`$ 用阈值 $`\tau_H`$、过渡宽度 $`s_H`$ 产生确定度 $`c_{it}`$。$`\alpha_{it}`$ 量化对已输出 token 的支持，$`\lambda`$ 限制衰减深度。全错组优势都为零，仍保留 $`g_i=0.6`$；全对组降到 0.2。超参 $`T_a,w_{\min},\tau_H,s_H,\lambda`$ 依次是 1、0.2、0.05、0.01、0.75。

```math
\begin{aligned}
D_{it}&=\mathrm{KL}(\pi_\theta(\cdot\mid x_j,y_{i,\lt t})
                   \Vert\pi_T(\cdot\mid c^T_{it})),\\
q_{it}&=g_i u_{it},\quad \bar q=M^{-1}\sum_{it}m_{it}q_{it},\\
w_{it}&=m_{it}q_{it}/\bar q,\quad L_{\mathrm{SAFER}}=M^{-1}\sum_{it}w_{it}D_{it},\\
L&=L_{\mathrm{RL}}+\beta L_{\mathrm{SAFER}},\quad
\sum_{it}w_{it}=M .
\end{aligned}
```

$`D_{it}`$ 用教师 top-64 加尾部桶近似逆 KL，$`L_{\mathrm{RL}}`$ 是基线裁剪策略梯度，二元终局和组优势继续提供奖励，$`\beta=1`$。中间的 $`q,\bar q,w`$ 是原始权重、掩码均值和归一化权重。直接把定义代入求和，分子为 $`M\bar q`$，故总量守恒。权重停止梯度，位置的 KL 系数不同，梯度范数仍可能变化。空支持的 dense loss 为零。

**本文算例。** 两个有效位置属于同一响应，$`g=0.6`$，教师确定度均接近 1。教师对第一个学生 token 的概率为 0.95，对第二个为 0.05。衰减为 0.2875 与 0.9625，乘响应因子后是 0.1725 与 0.5775。除均值 0.375 得 0.46 与 1.54，第二个位置的纠错加权，权重之和仍是二。低熵教师强烈反对学生时，单看熵反而会把这里错误减权。

### 实现、实验与可复现性

```text
sample 8 replies for each question and verify final answers
reuse SDPO feedback, its teacher distributions and support mask
compute group pass rates and sibling advantages
compute masked response weights times teacher certainty/support factors
normalize over the full valid-token scope, detach weights
update once with the unchanged RL term and weighted reverse KL
at inference: sample the policy without its feedback teacher
```

论文使用 SciKnowEval 化学、物理、生物、材料四个领域的大学层级推理任务。题目模板、验证器和划分跨方法固定，评估每题 16 条响应。Qwen3 Base 1.7B、4B、8B，64 题每步，每题 8 条，AdamW 学习率百万分之一，1 节点 8 张 H100 80 GB，每设定三种种子。报告 +0.7% 步时开销。1.7B 三档为 1、2.5、5 小时，4B 和 8B 为 1、5、10 小时。单条最晚预算折算分别为 40、80、80 H100 卡时，另有诊断与搜索，全文未报整个项目合计。

![SAFER 原文 Table 2](assets/safer-table2.png)

表 2（原文第 6 页）按模型块与学科读，每格是时间预算内最佳的五次评估滑动均值，右侧 Science Avg. 每域等权。晚预算 SAFER 对 SDPO 为 72.2 对 66.6、74.1 对 71.5、75.1 对 73.3。4B、8B 对 GRPO 的平均领先为 5.0、2.6 个百分点，但部分学科由 GRPO 领先。三种模型各自的时间对齐结果不能用来测等步数提升。

![SAFER 原文 Figure 4](assets/safer-fig4.png)

图 4（原文第 6 页）比较 Qwen3-4B 在化学、生物、材料的训练曲线，横轴是匹配的真实训练小时，点为表 2 的档位。生物和材料的 SDPO 一度爬高后下滑，SAFER 波动较小。诊断协议另见表 3，1.7B 单用响应因子 +1.5、单用 token 因子 +1.8、联合 +2.8 点；同系数跨位置随机打乱只保留约 0.3 点的收益。权重保和的比较支持位置重要性，换数据领域与不同反馈质量仍需验证。附录给了独立 8B 测试对照与模型配置；训练仓库缺失使复现需要自行接入同反馈构造。

<a name="paper-caval"></a>
<a name="user-content-paper-caval"></a>

## 3. CA-VAL: Can Language Models Themselves Provide Reliable Step-Level Credit Assignment Signals?

首发 2026-12-16。论文附录称会公开清单、划分和验证脚本，本次未找到可下载的官方基准或仓库。 [原文与版本](https://arxiv.org/abs/2612.23691) · [v1 PDF](https://arxiv.org/pdf/2612.23691v1)

### 原文 · 一个好步骤的两种含义

冻结 OLMo-3-7B-Instruct 或 Qwen3-8B 非思考策略。一个状态是题目与原样对齐的推理前缀，候选动作是完整下一步。用两轮互不重叠的续写采样估计选某步对终局正确的贡献，再让看不到采样表现的独立标注模型判断本地新错与继承错误。数据为 173 道可验证的中英文数学题（90 英、83 中）、1,330 个状态、2,946 个候选步骤。每状态留下 2–4 个语义不同的完整步骤，拒绝只改文字、变量名、交换顺序的候选。

![CA-VAL 原文 Figure 1](assets/caval-fig1.png)

图 1（原文第 3 页）左边是漏掉负根却在后续改正的示例，在只给终局奖励的基线下，中间错误也沿用终局信号。右边把模型评分和两个独立判据对照。图中的强制动作是预先加入完整一步，然后让同一个冻结模型继续解题。

### 原文公式、推导与数值算例

```math
\begin{aligned}
R(\tau)&=\mathbf{1}[\tau\text{ ends correctly}],\\
V(s)&=\mathbb{E}_{\tau\sim\pi_\theta(\cdot\mid s)}R(\tau),\\
Q(s,a)&=\mathbb{E}_{\tau\sim\pi_\theta(\cdot\mid s\oplus a)}R(\tau),\\
A(s,a)&=Q(s,a)-V(s),\\
\widehat A_r(s,a)&=\frac{1}{M}\sum_{m=1}^M
 (R(\tau^{Q}_{rm})-R(\tau^{V}_{rm})).
\end{aligned}
```

$`s=(x,\text{prefix})`$ 是题目与前缀，$`a`$ 是候选一步，$`s\oplus a`$ 是拼接后的状态。$`\tau`$ 为完成轨迹，$`\pi_\theta`$ 是固定解题策略，$`Q,V`$ 是伪干预与自由续写的成功率。因为中间奖励为零、折扣为一，条件期望直接化为最终正确概率。$`r`$ 是独立重复 A 或 B，$`m`$ 是样本编号，$`M=512`$ 是每状态／动作每轮续写数。指标函数的均值无偏估计该成功率，差值也无偏。双轮只在两个方向区间均排除零且同号时标共识方向，保留模棱两可的步骤做连续量评估。预算都为 8,192 token，强制一步占用预算。

```math
\begin{aligned}
\ell_j(z)&=\log\pi_\theta(a_j\mid s,a_{\lt j},z),\\
\mathrm{CPO}_{z}(s,a)&=|a|^{-1}\sum_j[\ell_j(z)-\ell_j(\varnothing)],\\
\mathrm{RLCSD}(s,a)&=|a|^{-1}\sum_j
 \left[\ell_j(\tau^+)-\log\!\left(K^{-1}\sum_k e^{\ell_j(\tau^-_k)}\right)\right],\\
B(s)&=\log\pi_\theta(y^*\mid s)-\log\sum_{c\in C(s)}\pi_\theta(c\mid s),\\
\mathrm{DCSD\text{-}Margin}(s,a)&=B(s\oplus a)-B(s).
\end{aligned}
```

$`j`$ 是步骤 token 位置，$`|a|`$ 是步长，$`z`$ 是额外条件。$`y^*`$ 为正确答案，$`\tau^+,\tau^-_k`$ 为独立正、负参考解轨迹，$`K`$ 为负例数。CPO 用 $`z=y^*`$，CPO-Traj 用完整正例。RLCSD 先平均各负参考下这个 token 的概率再取对数，$`K=1`$ 即 RLCSD-K1；这相当于对正参考与混合负参考求逐码对数似然比。$`C(s)`$ 是共享的竞争答案集合，DCSD-Gold 只取正确答案在拼接前后的对数变化。DCSD-Margin 减去竞争答案的 log-sum-exp，因而比较相对信念的前后变化。Ord-LogP 和 Ans-LogP 分别直接平均普通和答案条件的 $`\ell_j`$；Entropy 取分布熵的负步均值。RSI 平均 $`1+\ell_j(\varnothing)/H_j`$，$`H_j`$ 为该状态下词表分布熵，用本位置的典型意外度给实际 token 的意外度定标。

定量比较时，同状态去均值 $`x'_{sa}=x_{sa}-\bar x_s`$ 后算 Pearson，真值侧减均值也会消去共享的 $`\widehat V_s`$。严格成对比较只用分数和真值都不打平的对。方向评估的平衡准确率 $`\mathrm{BA}=(R_++R_-)/2`$ 平均正例和负例召回。语义比较在同状态从一对正误候选中挑较高者，平局计半分。缺失参考或竞争答案时按共同有效支持对比。

**本文算例。** 同一个前缀自由续写 100 次，42 次正确；先写一条错误但好补救的步骤后续写 100 次，55 次正确，则贡献为 +0.13，语义标签仍可为错误。某 token 在普通条件概率 0.2、正确答案条件概率 0.3，其 CPO 单项为 $`\log(1.5)\approx0.405`$，仅表示给答案提高了该 token 似然。该比值没有直接转化成续写成功概率的机制。

### 审计流程、算力与实验

```text
build exact shared prefixes and filter distinct candidate steps
for each frozen solver, state and candidate:
    sample two independent free and forced continuation sets
    grade only the final answer and estimate the two advantage replicates
    annotate local and inherited errors independently of the rollouts
score the ten proxies, restrict comparisons to valid common support
report sibling ranking, calibrated direction and semantic ranking
```

本论文只评估，无模型更新、训练 loss 或部署时的新推理阶段。终局二元奖励用 qwen3.8-flash 判定，附录 500 条的抽查一致率 98.2%。语义用 GPT-6.1 sol 和 Gemini 4 hydrogen 共识，未达共识样本从对应语义排序中移除。每模型双轮计 4,378,624 条最长 8,192 token 的续写，使用八个单张 GPU 推理副本，未报告总卡时和判分调用成本。

![CA-VAL 原文 Figure 2](assets/caval-fig2.png)

图 2（原文第 6 页）给全部 2,946 个候选分类。主扇区是正确或修复，另有新错、继承错、两者都有和未达共识。读图时区分图中对共识样本的百分比与括号里的候选数。此图说明标注分布，最终与各评分的比较用共用支持子集。

![CA-VAL 原文 Table 3](assets/caval-table3.png)

表 3（原文第 7 页）是 OLMo 主比较，10 个信号共用 94 题、619 状态、1,367 候选，方向子集 360 候选。DCSD-Margin 的中心化相关最高 +0.246，CPO-Traj 的严格成对准确率最高 57.1%，RLCSD 的 BA 最高 54.5%，区间仍跨 50%。终局奖励基线 BA 为 48.6%。表 4 的语义排序则由 Ans-LogP 以 65.8% 领先，轨迹对比在新错上的表现强于继承错。双轮估计的 $`Q-V`$ Pearson 在 OLMo 为 0.958、Qwen 为 0.986，精确符号一致率分别只有约 63% 与 75%，说明许多小差异仍难定符号。跨模型时按同一候选重新采样，信号排序变化。这里没有做逐步奖励训练，审计相关性无法替代端到端训练证据。

<a name="paper-nan"></a>
<a name="user-content-paper-nan"></a>

## 4. Nanbeige4.3-3B: Effective On-Policy Distillation for Strong Compact Agents

首发 2026-12-15。官方模型仓库有权重与配置，Venus 是作者公开的智能体后训练框架，包含通用 OPD 模块。未查到与论文完整配方直接对应的配置、裁判或筛选后训练集。 [原文与版本](https://arxiv.org/abs/2612.22025) · [v1 PDF](https://arxiv.org/pdf/2612.22025v1) · [官方模型](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) · [Venus](https://github.com/Nanbeige/venus)

### 原文 · 让 3B 模型在长任务最容易掉链子的回合练习

3B 指 Looped Transformer 的非嵌入参数。训练在中期训练、SFT、OPD 和 RL 各阶段推进。OPD 的冻结教师是同系列 33B。作者从 SFT 语料和多个小模型检查点的历史记录选回合，在所选回复前切开，保留系统、用户、先前行动和工具响应，丢掉旧回复。保留历史思考并让模型思考、移去历史思考且生成时跳过、移去历史思考但这回合重新思考，三种格式一起训练。另加工具失败当轮和恢复轮，重复回复后的恢复轮，以及计划、总结、结束等影响后续很大的回合。预计算裁判给教师、学生各自打分，保留教师至少 0.8、学生至多 0.2 的历史，按领域重平衡并缓存教师回复。学生训练时每个历史只新采样一个助手回合，不在 OPD 中执行它刚发出的工具调用。

![Nanbeige 原文 Figure 2](assets/nan-fig2.png)

图 2（原文第 3 页）左边显示轨迹来源、切片与三种思考格式，中间以失败与关键回合扩充候选，并按能力差筛选；右边师生在同条学生采样上输出 token 分数，缓存教师答案通过裁判提供回复级调权。缓存答案和对学生前缀评分的教师前向传播在图中走两条不同的路径。

### 原文公式与推导 · 两种信号如何相乘

```math
\begin{aligned}
s_{it}&=(x_i,y_{i,\lt t}),\\
d_{it}&=\log\pi_T(y_{it}\mid s_{it})-\log\pi_{\mathrm{old}}(y_{it}\mid s_{it}),\\
A_{it}&=\mathrm{clip}(d_{it},-10,10),\\
\rho_{it}(\theta)&=\pi_\theta(y_{it}\mid s_{it})/\pi_{\mathrm{old}}(y_{it}\mid s_{it}),\\
u_i&=J(x_i,y_i,y^T_i),\\
w_i&=1-\frac{u_i-\min_{j\in B}u_j}{\max_{j\in B}u_j-\min_{j\in B}u_j+\epsilon},\\
L_{\mathrm{RW\text{-}OPD}}&=-\frac{1}{|B|}\sum_{i\in B}\frac{w_i}{T_i}
 \sum_{t=1}^{T_i}\rho_{it}(\theta)A_{it}.
\end{aligned}
```

$`x_i`$ 是历史，$`y_i`$ 是学生新答，$`s_{it}`$ 是两者形成的下一个 token 条件。$`\pi_T,\pi_{\mathrm{old}},\pi_\theta`$ 分别是冻结教师、采样快照、训练学生。$`d_{it}`$ 是采样 token 的对数比；对旧策略的全词表分布求期望得到负逆 KL，即 $`-\mathrm{KL}(\pi_{\mathrm{old}}\Vert\pi_T)`$。其逐项正负提示教师希望增减该 token 的概率。将稀有 token 的比值信号限制在 ±10。$`J`$ 用缓存的 $`y_i^T`$ 对当轮回复比较打分，$`u_i\in[0,1]`$ 越高越好。批 $`B`$ 内用最大、最小和正稳定项 $`\epsilon`$ 反转归一化，所以较差回复权重大。$`T_i`$ 只计新回复 token。把 $`\nabla_\theta\rho=\rho\nabla_\theta\log\pi_\theta`$ 代入，得每个更新方向同时乘概率比、逐码优势和回答权。教师概率、旧学生概率和裁判权均冻结，同一批只进行一次优化步。裁剪作用于 $`d`$，IS 比例本身不裁剪。论文未在该阶段叠加额外 PPO 剪切、熵奖励或参考 KL。

**本文算例。** 一批裁判打 0.2、0.5、0.8 分，忽略稳定项时权重约 1、0.5、0。较弱回复中，教师给某词 0.4，采样学生给 0.1，新学生给到 0.12，该词优势为 $`\log4\approx1.386`$，重要性比 1.2，未平均前的目标贡献约 −1.664。同 token 若出现在中等回复则约 −0.832。若一批裁判都给相同分，则各权重均为 1，这是该定义直接推出的边界行为。

### 训练与推理、基线与证据

```text
slice recorded trajectories before selected assistant turns
augment failure, recovery and critical turns and mix thinking templates
score candidate histories, filter by teacher-student ability gap
balance domains and cache the teacher reference for each retained prefix
sample one fresh student reply and score its emitted tokens with teacher
pairwise judge, invert batch scores, detach weights, accumulate gradients
update once; after OPD continue with RL; deploy the resulting student
```

训练采样温度 1、top-p 1。评估用思考与非思考两种模式及多种工具框架，报告内默认推理温度 0.6，智能体任务默认 1.0。表 4 的最强起始检查点，GDPval 24.36 → 51.92 → 71.37，BrowseComp 40.58 → 45.66 → 48.83，前两格差反映 OPD 阶段的提升，最后一格纳入 RL。41 项最终评估包括 LFM3-1.7B、MiniCPM5-2B、Spark-X2.6-4B 及 9B 至 15B 的外部对照；其训练配方不同，消融证据来自匹配设置。

![Nanbeige 原文 Table 6](assets/nan-table6.png)

表 6（原文第 10 页）固定 v1、训练步数、批量和评估协议，括号相对完整 OPD。删能力感知采样，BrowseComp 降 2.61 点、Terminal-Bench 2.1 降 4.38 点；删调权，GDPval 由 38.43 变 35.25，六个任务均退步。删部分数据配方有个别任务小幅改善，不能把单一数据设计视为普遍增益。

![Nanbeige 原文 Figure 3](assets/nan-fig3.png)

图 3（原文第 11 页）左图的两根纵轴分别是训练期采样优势总和与逆 KL，右图把六个基准端到端平均分拆成任务成功率及成功时平均质量。前百步整体提升时 KL 从约 0.30 降至 0.24，后段仍有波动。曲线为同条训练，不等于对小 KL 的因果干预。

原文提供 3B 非嵌入与 33B 教师规模、阶段和部分评估设置，未找到完整语料计数、GPU 与总训练时长、裁判权重或在线环境成本。权重和配置可用于推理复核。Venus 可复用在线教师等通用组件，仍需重建论文的逐回合筛选与逐条裁判。单回合 OPD 的成功也依赖已有历史覆盖，后续 RL 承担继续加强长任务策略的作用。

<a name="paper-sens"></a>
<a name="user-content-paper-sens"></a>

## 5. SENS: Self-Evolving LLM via OPD for Needs-Driven Synthesis

首发 2026-12-15。未在原文、arXiv 或定向检索中定位作者实现。附录提供解释器语法、生成指令、资源设置与训练参数。 [原文与版本](https://arxiv.org/abs/2612.20551) · [v1 PDF](https://arxiv.org/pdf/2612.20551v1)

### 原文 · 用刚训练出的教师差距驱动选题

由 Qwen3-4B 非思考模型冷启动，在 1,024 道 DAPO 数学题上先做验证奖励训练，得到第一位教师。每轮开始从教师复制一个出题器，与当前师生并存。出题器产生有限整数 JSON 规格，固定解释器检查语法、约束定义域、解集非空，枚举出准确答案，再转成自然语言。可用一到三个整数变量、最大 20,000 个候选组合、至多六条算术约束和计数／求和／极值提问。师生只看到题目。Pool A 用师生对下一 token 的分歧挑 OPD 题。完成 OPD 后，另用分离的 Pool B 测新学生和旧教师答对率，挑出仍有余地的题做可验证 RL，学生副本成为下一位教师。教师与学生架构相同。

![SENS 原文 Figure 1](assets/sens-fig1.png)

图 1（原文第 2 页）从左上开始看，先基于冻结镜像筛题并蒸馏，随后左下用更新学生重新计算差距，再到右下用可验证奖励训练学生副本。两组题池是不同样本。图内两个终点分别是下一轮学生和下一轮教师，两者用途不同。

### 原文公式与推导 · 从词表分歧到两次选题

```math
\begin{aligned}
h_t&=(q,y_{\lt t}),\quad U_t=A_t\cup B_t,\\
\bar p^{U_t}_M(v)&=p_M^t(v)\Big/\sum_{u\in U_t}p_M^t(u),\quad v\in U_t,\\
\delta_t&=\mathrm{KL}(\bar p^{U_t}_T\Vert\bar p^{U_t}_S),\\
\omega_t&=\sum_{v\in A_t}p_T^t(v),\quad s_t=\min(1,\delta_t/(\delta_{\rm ref}+\epsilon))\omega_t,\\
A(q;S,T)&=\frac{1-\lambda\min(L/L_{\max},1)}{L^\alpha}
  \sum_{t\in\mathcal I(y)}s_t.
\end{aligned}
```

$`q`$ 是题，$`y`$ 来自学生，$`h_t`$ 为当前前缀。$`A_t,B_t`$ 是学生、教师 top-$`K`$，$`U_t`$ 为并集，$`K=16`$，$`M`$ 在分布下标里指任一模型。$`p_M^t`$ 是全量分布，$`\bar p_M^{U_t}`$ 条件于并集，$`v,u`$ 为词表项。$`\delta_t`$ 用教师为参照的前向 KL，$`\omega_t`$ 则取教师在学生 top-$`K`$ 上的真实总质量。如果教师偏向学生几乎不会写的词，$`\delta_t`$ 虽可能很大，$`\omega_t`$ 会抑制该位置。$`\delta_{\rm ref}`$ 为 200 道校准题上的 95 分位标度，$`\epsilon`$ 避免零除。$`\mathcal I(y)`$ 为计分位置，$`L=|\mathcal I(y)|`$，$`L_{\max}`$ 为长度基准，指数 $`\alpha=0.5`$ 温和归一，$`\lambda=0.3`$ 衰减长轨迹，原文设置仍允许长度影响累加评分。

```math
\begin{aligned}
a_t(v)&=\bar p^{A_t}_{\mathrm{old}}(v)
 [\log T_k(v\mid h_t)-\log \pi_{\mathrm{old}}(v\mid h_t)],\\
\hat p_M(q)&=m^{-1}\sum_{i=1}^m V(q,y_i^M),\\
w_k(q)&=A(q;S_{k+1},T_k)\,[\hat p_{T_k}(q)-\hat p_{S_{k+1}}(q)]_+,\\
r_i^{\rm RL}&=V(q,y_i).
\end{aligned}
```

$`a_t(v)`$ 是作者给出的 OPD top-$`K`$ 带权反馈，$`\bar p^{A_t}_{\mathrm{old}}`$ 是行为策略在学生集合里的归一化权，方括号中仍是全分布对数比。求和可以看作学生集合内对该对数比的期望。$`k`$ 为轮次，$`T_k,S_{k+1}`$ 为旧教师与完成本轮蒸馏的学生。$`V`$ 为确定性答案验证器，$`m=8`$ 为每题每模型样本，正部 $`[z]_+=\max(0,z)`$ 砍去教师未领先的题。合成器用 GRPO 最大化题分 $`A`$ 减去批内文字相似惩罚，非法题奖励为零。教师刷新用二元结果 GRPO、组内归一化奖励与参考 KL。附录给出合成器的参考 KL 0.005、熵系数 0.01，求解 RL 为 0.001 和 0，OPD 两者为零。论文第 3 节 没有把每步 OPD 最终代理目标、全量掩码和裁剪选择全部展开；上式照录可核对的反馈项。

**本文算例。** 某前缀分歧 0.30 nats，标度 0.50，学生支持里的教师质量 0.80，位置分为 0.48。同层另一位置已超过分歧标度，却只有 0.10 教师质量在学生 top-$`K`$ 内，位置分最多 0.10。假设新题重算后的题分 1.6，旧教师 8 次对 6 次、新学生对 2 次，RL 排序分为 $`1.6(6/8-2/8)=0.8`$。两者都对 6 次时它为零，说明第二次筛选专门寻找尚未蒸馏掉的差距。

### 九轮实施、算力和对照

```text
S1 = base_solver
T1 = verified_GRPO(copy(S1), 1024_seed_questions)
for round k in 1..9:
    G = clone(Tk); train G on interpretable, valid, diverse tasks
    A = generate_deduplicated_pool(G); select 256 by supported divergence
    Snext = on_policy_distill(Sk, Tk, selected_A)
    B = generate_fresh_disjoint_pool(G)
    rank B using Snext prefixes and positive empirical teacher accuracy gaps
    Tnext = verified_GRPO(copy(Snext), best_256_from_B)
    Sk, Tk = Snext, Tnext
at evaluation: run the solver alone under the specified sampling budget
```

冷启动 64 步，九轮每轮 20 出题、32 OPD、32 求解 RL 步，共 820 步的推算不等同 GPU 小时。8 张 A100 80 GB 全参训练，学习率百万分之一。两池各 2,048 个经验证并去重候选，总计 36,864 个，OPD、RL 各选 2,304 道。附录提供每阶段批量、温度和参考 KL 系数。没有给总墙钟时长和筛选采样的 GPU 折算。

![SENS 原文 Table 2](assets/sens-table2.png)

表 2（原文第 4 页）比较同架构基模型、冷启动教师和第九轮后的最终教师。六个数学基准采用 31,744 生成 token 上限，竞赛题 avg@16、MATH500 avg@4，宏平均 40.99%、43.77%、68.05%。由同一 lineage 零样本迁移到六项代码基准的均值 28.68%、28.90%、31.22%，上下文 16,384，指标为 pass@1，不能和数学数值直接相加。附录的探针显示 OPD 缩小单轮师生分歧，RL 产生偏离单一教师方向的新分布。第九轮 Pool B 的条件分数分析说明胜率筛选可在低 KL 区域找到终局仍落后的题，属于诊断而非九轮全管线的等预算独立消融。

![SENS 原文 Figure 3](assets/sens-fig3.png)

图 3（原文第 7 页）横轴是可用的采样数，纵轴是 90 道 AIME24–26 的准确率。实线 pass@k 看至少一条命中，虚线 vote@k 看多数答案；三色对应 S1、T1、T10。最终教师较冷启动教师的 pass@16 提升 21.11 个百分点，vote@16 提升 33.89 个百分点，原文分解额外正确样本中 65.8% 来自已覆盖题变稳定、34.2% 来自新覆盖。向高轮次继续增长的主要来源可能随预算改变，如 T8 到 T10 平均正确率升而至少一次命中的覆盖率小幅降。语法只有有限整数，模型族只有 4B 一种；冷启动依赖外部题。解释器、去重和校准细节足以搭近似实现，精确复刻还需要原始出题样本、种子和训练代码。

## 基础资料

- 想区分 on-policy 与固定数据蒸馏，可先看学生自采样为何会改变模型遇到的前缀。 [Thinking Machines Lab 作者团队文章](https://thinkingmachines.ai/blog/on-policy-distillation/) · [GKD 基础论文与教学入口](https://proceedings.mlr.press/v235/agarwal24a.html)
- 想在代码里找到教师 logits、在线采样与损失入口，可对照训练器接口。 [Hugging Face TRL 蒸馏文档](https://huggingface.co/docs/trl/distillation_trainer) · [TRL GRPO 文档](https://huggingface.co/docs/trl/grpo_trainer)
- 想读逆 KL、裁剪策略比与组内基线，先理解同一模型在同一前缀下的条件概率，再看有限样本的分布近似。 [PPO 原文](https://arxiv.org/abs/1707.06347) · [DAPO 官方项目](https://dapo-sia.github.io/)
- 音乐稿可结合作者项目试听，智能体稿可从模型卡核对输入模板与部署格式。 [Cockatiel Singer 示例](https://tonyyouyou.github.io/cockatiel-singer-demo/) · [Nanbeige 官方模型卡](https://huggingface.co/Nanbeige/Nanbeige4.3-3B)
