# OPD 与 OPSD 论文精读｜2026-12-06

## 先读这五篇

**1. Branch and Consolidate。** 几个模型各自练成专长之后，直接平均参数经常会丢掉最有价值的改进。作者先用参数平均给学生一个更接近各老师的起点，再让学生自己作答，让对应老师专纠学生仍不会的题。每类老师在损失里有同等份额，避免答案写得长的一类抢走训练预算。另留一份合并初版，专门守住学生原本就会的内容。

合并练完之后，只把仍明显落后的专家重新揉入学生。重新合并也可能伤到别的能力，所以作者再测一遍哪些专家有必要回来，短训时优先修受影响的能力。[读精读](#paper-branch)

**2. IT-RFT。** 小老师自己答得最好时，它教给大模型的东西未必最值钱。作者让小老师训练前后的两个版本同时看大模型已经写出的内容，只把小老师新学到的偏好加到大模型下一步。两位老师都几乎不会写的词，即使相对涨幅很大，也不能靠这个涨幅被抬上来。

这让研究者能先看真实答题表现，再决定用哪个老师。选好后，通过同一套方法写出候选答案，只用通过验证且格式正常的答案训练大模型。部署时大模型独立回答。[读精读](#paper-itrft)

**3. MobileLLM-R2。** 小模型在普通监督微调后看起来能用，轮到老师评它自己写的内容时，数学和工具任务反而可能退步。作者先统一工具调用怎样写、怎样结束、哪些字要学习，再让最终蒸馏所用的老师重写一部分训练答案，让学生先熟悉它的解题习惯。

工具任务里，小模型走错一步会收到错误的工具结果。作者让老师从学生实际到过的中间状态接手，把任务做完，再让学生学习这段处理过程。最后单独做逐词在线蒸馏。[读精读](#paper-mobile)

**4. Post-Training Agents for Long-Document Reasoning。** 对着几百页专业文档，模型常会漏掉分散在几处的线索。作者先把正文、图、表和地图整理成可训练的文本，再让学生对长文档自己作答。同一模型当老师时额外看到针对早期回答写好的批改意见，并沿学生已经写出的答案逐词给信号。训练前为较长的教师提示预留空间，避免半截答案被误当成完整示范。

随后用逐条验收标准做两轮强化学习，奖对的要点、扣严重疏漏。比较几个阶段，就能看到只做自蒸馏和继续做强化学习，各自对答题、工具回合和零分任务有什么影响。[读精读](#paper-long)

**5. SN-OPD。** 同一句话高兴地说和哭着说，合适的回答可能完全不同，文本老师却只能看见一模一样的转录。作者先教语音学生把听见的情绪和语气线索写成一条便签，再让文本老师也读同一条便签，随学生答到哪里教到哪里。第二阶段冻结声音到模型之间的连接部分，集中训练如何利用这些线索。上线后学生自己听、自己记、自己答。[读精读](#paper-note)

检索窗为北京时间 2026-11-06 至 2026-12-06 09:15。以 arXiv 首次公告和可核验的实质版本为准，逐篇对照全仓清单。五篇均在窗内，原文为 v1。模型单独开放的时间与论文公告日分别记录。

<a name="paper-branch"></a>
## 1. Branch and Consolidate｜先合并老师，再由老师分工纠错

**原文与代码。** [Branch and Consolidate: A Unified Recipe for Multi-Teacher On-Policy Distillation](https://arxiv.org/abs/2611.32515)，11 月 24 日 12:42 UTC 提交。按 arXiv 公告时刻表，首发为 11 月 25 日，与当日存档记录相符。开放对照使用 IM-MOPD 的公开模型、数据和基准。未定位本篇专用训练仓，算法和实现细节见原文附录 A–D。[v1 PDF](https://arxiv.org/pdf/2611.32515v1) · [公告存档](https://mlsanity.com/paper/2611.32515/)

### 合并、分流与回放

**原文事实。** 任务是把同架构、同词表、由共同起点分出的多位专家装回一个同尺寸学生。三步分别是独立专训、合并后在线蒸馏、针对落后领域的再合并及短训。合并只是初始化。学生每批用更新前快照生成，教师对这些前缀打分。专家样本池用固定的初始学生做参照，有可验证答案时筛只由专家做对的题，开放任务取评分差最大的题。学生做对的题另成自教师池。训练前四分之一先记录失败，然后回放题目并重新生成，做对后移出错误池。

![原文 Branch and Consolidate Figure 1](assets/branch-fig1.png)

**原文 Figure 1（第 2 页）。** 从左读三个阶段。中间分出专家题和自教师题，梯度来自各老师在学生轨迹上的词概率。右侧的柱示意修复落后能力；量化结果看实验表。[原图](https://arxiv.org/pdf/2611.32515v1#page=2)

### 概率桶、路线均权与修复条件

```math
\begin{aligned}
\theta_0&=\frac{\theta_s+\sum_{k=1}^{K}\phi_k}{K+1}, &
o_{x,t}&=\frac{|\mathrm{Top}_b(p_{x,t})\cap\mathrm{Top}_b(q_{x,t})|}{b}, \\
\widehat\ell_{x,t}&=\sum_{v\in S}p(v)\log\frac{p(v)}{q(v)}
 +\bar p\log\frac{\bar p}{\bar q}, &
\mathcal L&=\frac{1}{|R|}\sum_{k\in R}\frac{1}{|B_k|}\sum_{x\in B_k}
 \frac{1}{|T_x|}\sum_{t\in T_x}\widehat\ell_{x,t}.
\end{aligned}
```

$`\theta_s`$ 是共同学生权重，$`\phi_k`$ 是专家 $`k`$ 权重，$`K`$ 是专家数，$`\theta_0`$ 是逐参数均值。$`x,t,v`$ 是题、生成位置、词符，$`p_{x,t},q_{x,t}`$ 是该前缀的学生和路由教师分布。$`\mathrm{Top}_b`$ 取前 $`b=32`$ 个词，$`o_{x,t}`$ 是集合交叠率。$`S=\mathrm{Top}_b(q)`$，$`\bar p=1-\sum_{v\in S}p(v)`$，$`\bar q`$ 同理。$`R`$ 为路由集合，$`B_k`$ 为对应题集合，$`T_x`$ 为学生生成的位置，排除工具观察。每一题先按生成位置平均，每一位老师再按题平均，最后各路等权。有一条路由使用冻结的 $`\theta_0`$。数据筛选和回放用判分，优化直接反传反向 KL，未把教师分数当策略梯度奖励。

**本文推演。** 把尾部每个词写成总质量乘以归一化尾内分布，则全词表反向 KL 等于上述桶 KL 加 $`\bar p D_{\mathrm{KL}}(p_{\mathrm{tail}}\Vert q_{\mathrm{tail}})`$。因此桶保留「尾部共占多少」，忽略「尾内如何分」。玩具算例中保留词 A、B，学生概率为 0.5、0.3，老师为 0.6、0.2，两边剩余都是 0.2。桶损失约为 $`0.5\log(0.5/0.6)+0.3\log(0.3/0.2)=0.0305`$ nats。若两路分别各一题且序列长度为 10、90，按词平均权重是 10% 和 90%，论文的等路权重为 50% 和 50%。

```math
\begin{aligned}
g_k(\theta_1)&=\frac{a_k(\theta_1)-a_k(\theta_s)}{a_k(\phi_k)-a_k(\theta_s)}, &
G&=\{k:g_k(\theta_1)\lt\rho\}, \\
\theta_1'&=\frac{\theta_1+\sum_{k\in G}\phi_k}{1+|G|}, &
U&=G\cup\{k\notin G:\bar o_k(\theta_1')\lt\tau\}.
\end{aligned}
```

$`a_k`$ 是验证分，$`\theta_1`$ 为合并蒸馏后学生，$`g_k`$ 表示相对初始点追回了多少专家增益。由可追回的增益定义分母，专家分必须与初始分有可解释的正差距；很小的差会放大比率波动。$`\rho=0.5`$ 找落后专家，$`G`$ 决定再合并权重 $`\theta_1'`$。$`\bar o_k`$ 为固定探针上位置平均的重叠率，$`\tau=0.8`$ 找再合并后受影响的专家。$`U`$ 用专家，其他路以冻结 $`\theta_1`$ 自教，修复阶段关掉错误回放。测试用的总恢复率则把各领域分数先平均，再取同式比值，避免小分母的领域统治均值。

### 实现、成本与读图

```text
将同源学生和全部专项专家做参数平均，另存冻结初版
用初始学生与各专家的判分差造专长题池和自教师池
学生快照逐题生成；教师在相同生成位置读取分布
按教师前 32 词加尾桶计算反向 KL，按位置、题、路线三级平均
失败题进池；启用回放后重新生成，答对就移出
用验证分找落后领域并重新合并，探测重叠后重分配教师
关闭错误回放，短训后只部署最终学生
```

**原文配方。** 工业起点是内部续训的 Qwen3.6-35B-A3B，六位同源专家。Qwen3.8-27B 判题，合并 164 次更新，每批 256 道新题，每题一次生成，单次模型调用最多 16K 生成词；学习率 $`10^{-6}`$。教师桶概率设 $`10^{-8}`$ 下限并重归一，单位置损失上限 10。随后 10 次修复。32 张 H100 上报告 550 与 35 GPU 小时，计到所选检查点。开放实验用 Qwen3-4B-Base 加 OpenThoughts3 起点，五个公开领域，各方法均 100 次、每次 128 题、每题一次，末 10 次留修复。工具对话没有逐轮可验答案时随机取题，关闭该路回放。工业私有专家、部分题源与跑分数据未披露。[训练配置](https://arxiv.org/pdf/2611.32515v1#page=11)

![原文 Branch and Consolidate Figure 2](assets/branch-fig2.png)

**原文 Figure 2（第 7 页）。** 横轴都是更新步数。左侧比较平均权重初始化与原学生，纵轴是学生前缀上候选词重叠。中图是全局按词平均时各路的实际权重，长推理和智能体路更重。右图比较带和不带冻结自教师时与初版的 KL，带自教师约在 0.12 附近趋平。[原图](https://arxiv.org/pdf/2611.32515v1#page=7)

![原文 Branch and Consolidate Table 6](assets/branch-table6.png)

**原文 Table 6（第 13 页）。** 开放五领域与同协议 IM-MOPD 比，恢复率 94.1% 对 97.5%，测试均分 69.5 对 70.4。工具用 pass@1，其他领域用 avg@3。修复推动 MedQA 74.7→77.3，FinQA 75.0→74.9，IFBench 59.4→58.8。工业 Table 2 的强基线 IM-MOPD、最佳纯合并 TIES、全方案恢复率为 79.8%、42.3%、97.0%。这些指标是在指定题池与各自初始分上计算的。[开放原表](https://arxiv.org/pdf/2611.32515v1#page=13) · [工业原表](https://arxiv.org/pdf/2611.32515v1#page=6)

![原文 Branch and Consolidate Table 3](assets/branch-table3.png)

**原文 Table 3（第 8 页）。** 同一工业训练预算下，一次改一个组件。以合并阶段的 91.3% 为对照，全局按词平均得到 60.7%，去自教师 60.8%，去回放 85.3%，去尾桶 74.3%。复现宜从公开五域开始，用同一探针、评估解码和检查点选择标准。方法依赖可平均的同源权重、校准过的路由评判，跨架构和教师质量悬殊时缺对应验证。[原表](https://arxiv.org/pdf/2611.32515v1#page=8)

<a name="paper-itrft"></a>
## 2. IT-RFT｜先推理筛弱教师，再训练学生接住有用行为

**原文与代码。** [Inference-Time Weak-to-Strong Transfer for Efficient Distillation](https://arxiv.org/abs/2611.35245)，11 月 25 日 21:32 UTC 提交，11 月 30 日 arXiv 公告。原文写明将公开代码，截至本次核对未定位作者发布的实现。附录 B 有生成、验证与训练配置。[v1 PDF](https://arxiv.org/pdf/2611.35245v1)

### 固定前缀上的最优策略

**原文事实。** 教师的单独成绩难以预测它能给大模型带来什么。作者固定大模型和两个小模型，逐步生成大模型能接住的解答。正教师是小基座经强化学习后的检查点，负教师是同一小基座。两教师读取同一前缀，训练前后的偏好差定义为信号。Direct-OPD 在自己的轨迹上优化这个信号；IT-RFT 先直接从对应的闭式策略采样，验证候选教师，然后固定接受的数据做监督微调。

![原文 IT-RFT Figure 1](assets/itrft-fig1.png)

**原文 Figure 1（第 2 页）。** 蓝色是固定模型，橙色是通过验证的回答和监督微调，绿色是部署时的单学生。要读清图中三类不同角色：选老师时不更新，生成训练集时不更新，只有接受数据上的 SFT 更新学生。[原图](https://arxiv.org/pdf/2611.35245v1#page=2)

```math
\begin{aligned}
\Delta_t(a)&=\log \pi_{T^+}(a\mid s_t)-\log \pi_{T^-}(a\mid s_t), \\
J(p;s_t)&=\sum_{a\in V}p(a)\Delta_t(a)-\beta D_{\mathrm{KL}}(p\Vert\pi_0), \\
\pi^*(a\mid s_t)&=\frac{\pi_0(a\mid s_t)\exp(\Delta_t(a)/\beta)}
 {\sum_{u\in V}\pi_0(u\mid s_t)\exp(\Delta_t(u)/\beta)}.
\end{aligned}
```

$`s_t=(x,y_{\lt t})`$ 是问题 $`x`$ 和已生成前缀，$`a,u`$ 为同词表 $`V`$ 中的候选词，$`p`$ 是待选的条件分布，$`\pi_0`$ 是冻结参考学生，$`\pi_{T^+},\pi_{T^-}`$ 为一对弱教师。$`\Delta_t(a)`$ 是采样前的相对偏好，$`\beta`$ 是避免偏离参考学生的正系数，$`\lambda=1/\beta`$ 是引导强度。把上式对 $`p(a)`$ 求导，加入归一化乘子，会得到 $`\Delta_t(a)-\beta(\log(p(a)/\pi_0(a))+1)`$ 对所有词相同。指数化再归一即闭式结果。也可将目标写为常数减 $`\beta D_{\mathrm{KL}}(p\Vert\pi^*)`$。

```math
\begin{aligned}
S_\tau(s_t)&=\{a:\max(\pi_{T^+}(a\mid s_t),\pi_{T^-}(a\mid s_t))\ge\tau\}, \\
\widetilde\Delta_t(a)&=
\begin{cases}
\Delta_t(a),&a\in S_\tau(s_t), \\
\min(\Delta_t(a),0),&a\notin S_\tau(s_t),
\end{cases} \\
\pi_{\mathrm{gate}}(a\mid s_t)&\propto \pi_0(a\mid s_t)\exp(\lambda\widetilde\Delta_t(a)), \\
\mathcal L_{\mathrm{RFT}}&=-\mathrm{mean}_{(x,y)\in B}\sum_{t=1}^{|y|}\log\pi_\theta(y_t\mid x,y_{\lt t}).
\end{aligned}
```

$`S_\tau`$ 是至少一位教师达到阈值 $`\tau`$ 的词集合，门控只去掉集合外的正奖励，保留负值；计算门控前须在两教师各自词表归一。$`B`$ 为正确且完整、格式通过的样本集，$`\theta`$ 为要更新的学生参数，最后一行是本文按算法写出的序列极大似然目标，批内长度归约须以实现配置为准。验证器在收集阶段作二元门槛。在同一提示下，接受后的分布正比于生成概率乘通过指示。训练学生时没有新的在线奖励。

**本文算例。** 只有两个词时，参考学生给 A/B 的概率为 0.25/0.75，正教师给 0.6/0.4，负教师给 0.3/0.7。取 $`\lambda=1`$ 后未归一质量为 $`0.25(2)=0.5`$ 与 $`0.75(4/7)\simeq0.429`$，A 从 25% 上升为约 53.8%。若两教师给某词 $`10^{-6}`$ 和 $`10^{-9}`$，在阈值 $`10^{-4}`$ 下不让近零词靠千倍比率上升。

**理论范围。** 原文固定有限前缀及学生特征矩阵 $`A`$，用 $`C=I_V-\mathbf1\mathbf1^\top/V`$ 消掉所有词共享的平移，$`D=\Delta C`$ 为中心化教师改变量。$`A^\dagger`$ 是伪逆，$`AA^\dagger`$ 投影到学生特征列空间。精确可实现当且仅当 $`(I-AA^\dagger)D=0`$，此时头权重可取 $`W^*=W_0+\beta^{-1}A^\dagger D`$。把头变化左乘 $`A`$ 即得到中心化目标，投影残差是表达不出的部分。原文在固定特征下还给出有界步长的梯度下降收敛；该结论没有覆盖完整网络训练或门控后所有新前缀。[理论原文](https://arxiv.org/pdf/2611.35245v1#page=7)

### 训练细节、比较与局限

```text
冻结大基座和小基座，训练多个小模型正教师检查点
在不重叠验证题上执行门控采样，比较成绩、长度与退化
按题域选正教师；每题用大基座引导采样一次
筛正确、完整和格式合格的答案，各域合并后监督微调
推理只加载更新后的大模型
```

**原文配方。** 参考学生 Qwen3-4B-Base，另验证 14B；教师 Qwen3-1.7B-Base 及其 GRPO 版本。数学、代码选第 400 步，指令选第 200 步。训练题分别来自 DAPO-Math-17k、code-r1-12k、IF-Nemotron。单域 6,400 题次、混合 19,200 题次；两个方法匹配题次，Direct-OPD 每题次四采样，IT-RFT 一采样。后者的默认 RFT 为 AdamW、批 64、学习率 $`10^{-5}`$、4 轮。单张 RTX Pro 6000 上 1K 长生成的测量，引导约 2.4K 词/秒，学生单跑 5.6K 词/秒。[原文配置](https://arxiv.org/pdf/2611.35245v1#page=19)

![原文 IT-RFT Figures 2 and 3](assets/itrft-fig23.png)

**原文 Figures 2–3（第 6 页）。** 上排验证不同检查点、有门和无门以及小老师自身，代码获益最明显。下排的横轴为老师强化学习步数，蓝线是不训练学生的采样，虚线是用相同教师训练 100 步的结果。早期代码第 40 步明显不一致，说明代理需要用真实训练校准；指令跟随较晚检查点虽分高但回答收缩。[原图](https://arxiv.org/pdf/2611.35245v1#page=6)

![原文 IT-RFT Figure 4](assets/itrft-fig4.png)

**原文 Figure 4（第 9 页）。** 单域比较蓝色引导加 RFT、红色 Direct-OPD，虚线给大基座和小正教师。纵轴为测试分，柱内 GPU 小时包含本次生成和学生训练。另看 Table 1 六套数学评测均值为 44.2/41.4/42.3，依次对应 IT-RFT、Direct-OPD、Waypoint-OPD，Minerva 仍落后。图中的 Math 聚合只取三套竞赛题。[原图与原表](https://arxiv.org/pdf/2611.35245v1#page=9)

![原文 IT-RFT Table 2](assets/itrft-table2.png)

**原文 Table 2（第 10 页）。** 混合三域中，对着 Avg. 与 GPU-hours 两列读。IT-RFT 为 47.1、14.8，Routed Direct-OPD 为 44.7、108.4；Delta-MOPD 为 45.5、100.4，代码单项更高。6.8–7.3 倍是该采样次数与训练配置下的测量。复现应记录教师预训练与 GRPO 成本的口径、每域保留率、训练生成次数及教师共享词表。缺少可靠验收器或更换教师词表的场景没有充分实验。[原表](https://arxiv.org/pdf/2611.35245v1#page=10)

<a name="paper-mobile"></a>
## 3. MobileLLM-R2｜协议和轨迹都对齐后，再蒸馏词概率

**原文与代码。** [MobileLLM-R2: Advancing On-Device Language Models from Reasoning to Agents](https://arxiv.org/abs/2611.39870)，11 月 29 日 16:55 UTC 提交，12 月 1 日 arXiv 公告。作者模型卡记录 11 月 30 日开放模型。核对到模型结构、推理实现、模板和发布权重；未核实本篇完整训练脚本。旧的 R1 训练仓只作参考。[v1 PDF](https://arxiv.org/pdf/2611.39870v1) · [作者项目](https://facebookresearch.github.io/MobileLLM/R2/) · [固定版本模型与实现](https://huggingface.co/facebook/MobileLLM-R2-2.5B/tree/16677b39fb98efb8a58cfd905b5baa2c25ae80e1)

### 教师需要看得懂学生留下的轨迹

**原文事实。** 此处聚焦 2.5B 学生的 OPD 前置条件。结构上先把不同来源的工具交互还原为带角色、接收方、工具结果的结构，再按学生与教师的 Muse-Glimmer 协议重写，并同步损失掩码和停止规则。行为上让最终老师重写部分数学、代码、科学解答。多轮代理不仅重写起始答案，还把老师交给学生实际访问过的中间状态，由老师重新执行后续交互直到终止，形成 Till-End 后缀，纳入第二阶段 SFT。第三阶段才在第二阶段学生生成的轨迹上，用完整词表前向 KL 做一轮 OPD。

![原文 MobileLLM-R2 Figure 2](assets/mobile-fig2.png)

**原文 Figure 2（第 3 页）。** 从左读预训练、中训、三个后训阶段。后训框中的 812K 是保留的在线轨迹数，跟前面两个 SFT 阶段用的样本数不同。[原图](https://arxiv.org/pdf/2611.39870v1#page=3)

![原文 MobileLLM-R2 Figure 6](assets/mobile-fig6.png)

**原文 Figure 6（第 11 页）。** 三种格式对应同一类天气调用。看 Muse-Glimmer 的自我推理、工具接收方、给用户回复和各自终止标记。训练转换要保留消息结构，测试时解析器才能恢复同一行动。[原图](https://arxiv.org/pdf/2611.39870v1#page=11)

```math
\begin{aligned}
(x,m)&=(R_\tau(M),m_\tau(M)), &
\mathcal L_{\mathrm{SFT}}&=-\sum_{t=1}^{T}m_t\log p_\theta(x_t\mid x_{\lt t}), \\
\hat a&=P_\tau(\hat x),\quad \hat x\sim p_\theta(\cdot\mid x_{\mathrm{ctx}}), \\
\mathcal L_{\mathrm{OPD}}&=\mathbb E_{x,y\sim\pi_\theta(\cdot\mid x)}
 \sum_{t=1}^{|y|}D_{\mathrm{KL}}(\pi_T(\cdot\mid x,y_{\lt t})\Vert\pi_\theta(\cdot\mid x,y_{\lt t})).
\end{aligned}
```

$`M`$ 是结构化交互，$`\tau`$ 是模板，$`R_\tau`$ 序列化，$`m_\tau`$ 产生掩码 $`m`$，$`x_t`$ 是序列第 $`t`$ 词，$`T`$ 是序列长度，$`p_\theta`$ 是学生。$`P_\tau`$ 从模型输出 $`\hat x`$ 解析动作 $`\hat a`$，$`x_{\mathrm{ctx}}`$ 是当前输入。OPD 文式重用 $`x`$ 表提示，$`y`$ 为学生生成，$`\pi_T`$ 为固定教师，$`\pi_\theta`$ 是学生策略。实现用先采样再优化的快照；这里的 $`\pi_T`$ 下标指教师，与上式表示长度的 $`T`$ 无关。SFT 只在有效助手词位反传，工具回执作上下文。OPD 的密集目标是软分布，两阶段都没有任务级强化学习奖励项。

**本文推演与算例。** 固定教师概率 $`q`$，前向 KL 的 $`\sum_v q_v\log q_v`$ 对学生是常数，剩下是交叉熵。学生 logits 梯度为 $`p_v-q_v`$。例：正确工具接收方与直接回复两个候选，老师给 0.8/0.2，学生给 0.3/0.7，梯度为 −0.5/+0.5，梯度下降提高工具接收方 logit。若一段交互中助手调用产生四监督词、工具回执二十词，正确掩码只计前四个词。再好的教师分布也无法把已经返回的「无权限」回执改成查询成功；让老师执行其后缀才能得到与纠正动作一致的新观察。

### 配方和受控对照

```text
将原始对话解析成消息、接收方、工具动作和观察
统一模板、损失掩码、输出解析和停止规则
对单轮题让教师重写部分解答
对多轮轨迹采一个学生访问状态，教师接管并执行到结束
对教师生成的有效后缀做交叉熵 SFT
用第二阶段学生生成，取教师全词表概率训练一轮前向 KL
部署学生，以同模板解析实际动作
```

**原文配方。** 2.5B 学生，Muse-Glimmer-30B 教师，共享 202,048 词。1.2T 预训练、两段各 105B 词中训，全文报告总量小于 2T；General SFT 约 240 万条，Agentic Reasoning SFT 加采样后约 880 万。OPD 保留约 81.2 万条，来源分别是 OpenMathReasoning 56.1 万、OpenCodeReasoning-2 18.4 万、OpenThoughts-Agent 6.6 万，四舍五入。每题 1 条，温度 0.6、top-p 0.95、上限 30,000 生成词。代码和代理生成训练时强制「先进入推理」的头；发现到达上限的重复循环时裁到起点后 64 词，无法识别循环的超长及畸形轨迹丢弃。OPD 一轮，批 1,024、32K 序列、学习率 $`5\times10^{-6}`$，表列 128 卡；OPD 独立 GPU 小时和完整私有教师成本未披露。[训练表和附录](https://arxiv.org/pdf/2611.39870v1#page=15) · [生成过滤](https://arxiv.org/pdf/2611.39870v1#page=25)

![原文 MobileLLM-R2 Table 6](assets/mobile-table6.png)

**原文 Table 6（第 12 页）。** 两列是同一配方在 SFT 后与 OPD 后的 AIME’24/25 均分。原模板 43.4→17.1，改模板 49.0→36.8，再加 25% 教师重写 43.9→54.9。起点自测最高的对照在蒸馏后并未最高，模板对齐与重写是两个干预。[原表](https://arxiv.org/pdf/2611.39870v1#page=12)

![原文 MobileLLM-R2 Table 8](assets/mobile-table8.png)

**原文 Table 8（第 13 页）。** 每列是继续一轮数学 OPD。无教师重写第一轮降到 26.7，到第四轮才回到 54.2；有重写一轮达到 54.9，之后没有持续升高。两行起点与 Table 6 各自对应独立比较，不能交叉拼接。[原表](https://arxiv.org/pdf/2611.39870v1#page=13)

![原文 MobileLLM-R2 Table 18](assets/mobile-table18.png)

**原文 Table 18（第 25 页）。** 同样 12,180 个候选交互，BFCL 多轮均分从朴素 OPD 19.00 到单轮接管 24.88、Till-End 30.75；仅留已验证后缀反降至 16.50，且有效行数降至 4,082。比较同时改变监督形式和数据覆盖，无法把提升全归于接管长度。整体阶段表还显示 BFCL 总分 48.1→50.6、SWE-Bench Verified 25.0→30.9，但 GSM8K 与 MBPP 小降。复现建议先核对工具往返序列、掩码和终止状态，再固定候选题做两类对齐的独立消融。[接管对照](https://arxiv.org/pdf/2611.39870v1#page=25) · [整体阶段表](https://arxiv.org/pdf/2611.39870v1#page=23)

<a name="paper-long"></a>
## 4. 长文档 OPSD｜教师多看批改意见，但沿学生的原词打分

**原文与代码。** [Post-Training Agents for Long-Document Reasoning](https://arxiv.org/abs/2611.30090)，11 月 23 日 05:51 UTC 提交，按 arXiv 公告时刻表和存档记录于 11 月 24 日首发。作者明确说明 9 月伴随博客描述同一次训练的早期阶段；本篇新增第三轮、成本与训练过程分析。相关底座和框架公开，私有反馈、全文训练样本、LoRA 及本研究完整管道未核实公开。[v1 PDF](https://arxiv.org/pdf/2611.30090v1) · [日期存档](https://mlsanity.com/paper/2611.30090/) · [作者伴随报告](https://surgehq.ai/blog/gdp-pdf-post-training)

### 第一轮的目标和长度预算

**原文事实。** 专业长文包含分散证据，学生先从公开题面生成完整回答。同一当前模型和 LoRA 在老师模式下多看一段以前的批改意见，针对本次学生实际写出来的词做 prefill 打分。老师的评分不经梯度。第二、三轮改用按验收要点评分的强化学习。本篇未单列 OPSD 架构图，以下引用实际实验曲线。

```math
\begin{aligned}
A_t&=-\lambda\big[\log\pi_\theta(y_t\mid x,y_{\lt t})-
 \mathrm{sg}(\log q_\theta(y_t\mid x,z,y_{\lt t}))\big], \\
L_{\mathrm{usable}}&=\min(L_{\mathrm{roll}}, L_{\mathrm{train}}, L_{\mathrm{pos}}), &
B_{\mathrm{new}}&=L_{\mathrm{usable}}-L_{\mathrm{teacher}}.
\end{aligned}
```

$`x`$ 是学生可见的题面和文档，$`z`$ 是离线批注，$`y_t`$ 是第 $`t`$ 个学生采样词，$`\pi_\theta,q_\theta`$ 共用参数但条件不同。$`\mathrm{sg}`$ 停止教师梯度，$`\lambda`$ 为固定缩放，实际值未见。$`L_{\mathrm{roll}},L_{\mathrm{train}},L_{\mathrm{pos}}`$ 是生成端、优化端和位置容量，$`L_{\mathrm{teacher}}`$ 为较长教师提示的实际词数，$`B_{\mathrm{new}}`$ 限制新词配额并受运行上限约束。预算非正拒绝样本；空白、失败、截断和超限不计完整训练回合。

**本文推演。** 给定前缀并固定当前教师概率，$`D_{\mathrm{KL}}(p\Vert q)=\sum_vp_v(\log p_v-\log q_v)`$ 的梯度可写成 $`\mathbb E_p[(\log p_v-\log q_v)\nabla\log p_v]`$，因为额外常数乘的得分梯度期望为零。因此把采样的优势当常数作局部更新，符号对应反向 KL 的下降方向。全序列前缀随策略变化，共享参数的教师也会变化，上述只解释当前固定前缀的信号。例：学生给正确词 0.1，老师多看批注给 0.4，若系数取 1，优势为 $`\log4\simeq1.386`$。可用窗若为 262,144，教师提示 250,000 词，则只允许新写 12,144 词，即使学生提示短得多。

### 后续奖励与真实训练成本

```math
r=\frac{\max\left(0,\sum_{i\in S}w_i-\sum_{i\in D}w_i\right)}
 {\sum_{i\in P}w_i}.
```

$`P`$ 是主要意图检查项，$`S\subseteq P`$ 是满足的主要意图项，$`D`$ 是触发扣分的附加失误项，$`w_i`$ 是严重度权重，主要项为 1、0.6、0.3，扣分项为 0.6。若主要项为空，定义 $`r=0`$。例：三个主项共 1.9，完成前两个，另触发 0.6 扣分，得 $`(1.6-0.6)/1.9\simeq0.526`$。后续两轮每题采 8 条，各条奖励用组内相对优势，论文配置含截断重要性采样和 0.20/0.28 非对称裁剪。第一轮没有这项验收奖励。附录给出后两轮配置，未完整写出该运行的更新式和实际总卡时。[奖励定义和运行表](https://arxiv.org/pdf/2611.30090v1#page=13)

```text
在长文档转录上取题，预先用外部模型写针对早期作答的批注
按更长的教师提示预留词预算，学生只看公开提示并生成
拼接教师提示与原学生词 ID，只做 prefill，逐词核对返回 ID
从教师与学生的 log 概率差形成优势，更新 rank-32 LoRA
随后按验收条款判每条答案，做两轮组相对训练
评估剥离教师批注，并分别测答对率、词数和工具回合
```

**原文配方。** Kimi-K2.7，作者引用的 Code 模型卡给出总参数约 1T、活跃约 32B。训练 rank-32 LoRA，原文配置 8×8 H200，训练把图表与页内图形转成文本，原始 PDF 超过 300 页且无法放入时过滤了 20 个任务。R1 600 个任务，R2 与 R1 不重叠的 865 个，R3 重用 R2。评估窗口 262,144，主评估最多选 16 张页图并加入相关性引导。复现可从附录检查并行度、原生 token ID 对齐和公开评估框架，不能以其替代未公开的训练样本和专用适配器。[底座模型卡](https://huggingface.co/moonshotai/Kimi-K2.7-Code) · [配置](https://arxiv.org/pdf/2611.30090v1#page=13) · [公开评估框架](https://ukgovernmentbeis.github.io/inspect_evals/evals/gdpval/)

![原文长文档 Figure 1](assets/long-fig1.png)

**原文 Figure 1（第 4 页）。** 横轴是被记录的 RL 运行进度，纵轴是训练题的加权验收奖励，按 32 步指数移动平均。初期约 0.37，峰值 0.74，末尾约 0.66。有多次回落；这条线测的是训练过程，不是自蒸馏单轮或留出集准确率。[原图](https://arxiv.org/pdf/2611.30090v1#page=4)

![原文长文档 Figure 2](assets/long-fig2.png)

**原文 Figure 2（第 6 页）。** 左图横轴平均输出千词、纵轴 100 道 GDP.pdf 的严格通过率。右图横轴助手回合，纵轴 220 道 GDPval 中拿到至少 90% 要点的题数。相比基座，M1 的右图回合 35.25→27.06，高分题 43→55；M2 到 72 题、33.33 回合。橙点的接口、推理档位与来源须按左右图分别读，左图严格通过取榜单、输出词量由作者实测。[原图](https://arxiv.org/pdf/2611.30090v1#page=6)

![原文长文档 Tables 3 and 4](assets/long-tables34.png)

**原文 Tables 3–4（第 5 页）。** M0/M1/M2 域内严格通过为 11.0/13.0/24.5%，其中 M2 四次 23、24、24、27%。只做 OPSD 的 M1 域外平均奖励 0.742，超过 M2 的 0.703，M3 为 0.746；M2 的满分和高分任务反而更多。R1 与后两轮数据不同，且没有配平的「从同基座只做 RL」对照，所以整条提升不能都归给自蒸馏。M3 三次域外评估有两次受早停样式影响而未报告成绩，选用第三次。私有题、裁判与文档渲染配置限制复现和跨系统比较。[原表](https://arxiv.org/pdf/2611.30090v1#page=5) · [选择说明](https://arxiv.org/pdf/2611.30090v1#page=7)

<a name="paper-note"></a>
## 5. SN-OPD｜让文本教师也读语音学生写的听音笔记

**原文与代码。** [What Words Cannot Carry: Paralinguistic Listening Notes for On-Policy Speech Language Model Distillation](https://arxiv.org/abs/2612.01296)，12 月 1 日 08:55 UTC 提交，12 月 2 日 cs.SD 公告。原文提供模型、训练和控制协议，未定位作者训练实现或专用检查点。实验用公开语音数据；大小模型底座另行发布。[v1 PDF](https://arxiv.org/pdf/2612.01296v1) · [Qwen2.5-Omni 底座](https://github.com/QwenLM/Qwen2.5-Omni)

### 为什么盲教师会抹掉有用的差异

**原文事实。** 文本相同的两段录音可能语气不同，直接匹配一个只读转录的教师分布会让学生减少依赖声音。Stage A 训练语音学生写描述语气的便签；Stage B 学生写便签并对同一份语音回答，文本老师也看同一便签。便签离散并停止梯度，冻结音频投影器，更新部分解码器注意力投影。选择题在选项范围内精确算反向 KL；开放对话主实验一半前缀来自学生，一半由预先生成的老师回复引导，严格全学生前缀另有实验。

![原文 SN-OPD Figure 2](assets/note-fig2.png)

**原文 Figure 2（第 4 页）。** 左边训练音频到笔记，右边让两个模型共用学生便签。依箭头看哪些输入各自可见：学生听原音，老师只读转录、任务和便签。答复损失更新解码器，声学投影梯度隔离，部署只用语音学生。[原图](https://arxiv.org/pdf/2612.01296v1#page=4)

```math
\begin{aligned}
\mathcal L_{\mathrm{blind}}
 &=\mathbb E_{A,T}D_{\mathrm{KL}}(p_{A,T}\Vert q_T) \\
 &=\mathbb E_T D_{\mathrm{KL}}(\bar p_T\Vert q_T)+I_S(Y;A\mid T), \\
\bar p_t(y)&=\mathbb E_{A\mid T=t}p_{A,t}(y).
\end{aligned}
```

$`A,T,Y`$ 是录音、转录与从学生分布抽到的回复；小写 $`a,t,y`$ 是具体取值。$`p_{a,t}`$ 是学生听到录音后的回复分布，$`q_t`$ 是老师仅看转录的分布，$`\bar p_t`$ 为相同转录的各种说法加权平均，$`I_S`$ 是在学生回复诱导分布上的条件互信息。推导：将每个回复的对数比拆为 $`\log(p_{a,t}(y)/\bar p_t(y))+\log(\bar p_t(y)/q_t(y))`$。第一项取期望定义为条件互信息，第二项对音频平均后正好是边缘回复分布的 KL。双方共享便签 $`V`$ 后把条件改成 $`(T,V)`$，剩余项是 $`I_S(Y;A\mid T,V)`$。这是总体恒等式；训练集若每个转录仅对应一个录音，经验条件分布退化，不能直接从经验互信息解释所有更新。

**本文算例。** 设同一句话以高兴和紧张两种方式说，各占一半。学生对祝贺/安抚分别给 0.9/0.1 与 0.1/0.9，盲教师总给 0.5/0.5。学生边缘已匹配老师，但每种录音损失都是 $`0.9\log1.8+0.1\log0.2\simeq0.368`$ nats，恰等于条件互信息。便签刚好区分两种语气，且老师利用正确时，两个损失都可降为零。若便签两次都写错为「平静」，教师仍给同一个目标。

```math
\begin{aligned}
\mathcal L_{\mathrm{note}}&=-\sum_{j=1}^{m}\log p_S(v^*_j\mid a,u,v^*_{\lt j}), \\
\mathcal L_{\mathrm{choice}}&=\sum_{c\in C}p(c)\log\frac{p(c)}{q(c)}, &
\mathcal L_{\mathrm{dialogue}}&=\frac{1}{L}\sum_{j=1}^{L}D_{\mathrm{KL}}(p_j\Vert q_j).
\end{aligned}
```

$`v^*_j`$ 是参考便签第 $`j`$ 词，$`m`$ 便签长，$`u`$ 是写便签的任务提示，$`p_S`$ 是学生生成模型。$`C`$ 是选项集合，$`c`$ 是选项字母，$`p,q`$ 是将选项 logits 单独归一得到的分布。$`L`$ 是回复词数，$`p_j,q_j`$ 在同一学生便签和回复前缀处取词分布。先生成的便签不承受回复损失，开放对话的损失不加指定措辞的交叉熵，没有强化学习奖励。本文推演：把选项或词分布的反向 KL 对学生 logit 求导，得到 $`p_i[\log(p_i/q_i)-D_{\mathrm{KL}}(p\Vert q)]`$，这里 $`i`$ 为一候选位置的类别。来自 softmax 的公共减项使梯度和为零。

### 训练、读图与证据强弱

```text
在训练录音和标注便签上，只对便签词做 NLL
冻结声学模块，选同一 Stage A 初始化和训练样本顺序
学生从新录音写便签并停梯度
文本教师和语音学生都看同一便签；盲和中性对照只改教师输入
选择题归一化选项，开放对话沿公共前缀平均逐词反向 KL
只更新指定解码器投影；测试时学生自己写便签和答复
```

**原文配方。** 7B 稠密语音学生与 30B-A3B 稀疏学生均从此前文本监督 X-OPD 起步；老师是冻结的 Qwen2.5-14B-Instruct。Level-2 从 2,585 条 EchoMind-Synthesis 录音池取训练样本，Stage A 220 次优化、每次 6 条，Stage B 120 次、每次 2 条。7B 第一阶段更新声学投影与第 20–27 层注意力投影，从零编号；第二阶段冻结声学部分。30B Stage A 约 7,557 万可训参数，B 阶段按便签缓存 14B 选项概率，未命中使用中性或空便签规则。开放对话用 320 训练项、300 测试项，并按案件标识和归一化转录去重。论文给出 AdamW、权重衰减 0.01、梯度范数 1 与各设置学习率，未核实 GPU 型号、墙钟与卡时。[附录训练配置](https://arxiv.org/pdf/2612.01296v1#page=12)

![原文 SN-OPD Tables 1 and 2](assets/note-tables12.png)

**原文 Tables 1–2（第 6 页）。** 在相同 600 道题上，7B 自己写便签时，Note-only 65.87，SN-OPD 69.70，230 回复更新的特权提示对照 X³-OPD 67.13。读 Table 2 的 Gold 同行，固定测试便签：7B 从 Stage A 75.30 到 Blind 67.77、Neutral 64.80、Shared 78.10。30B 同一行 Shared 81.37，Stage A 81.43，额外收益并不一致。MMSU 的 7B 两种含便签方法均为 62.45%，因此迁移收益主要已来自 Stage A。表一的便签更新数与回复更新数须分别看。[原表](https://arxiv.org/pdf/2612.01296v1#page=6)

![原文 SN-OPD Figure 3](assets/note-fig3.png)

**原文 Figure 3（第 8 页）。** 左边固定 40 对说话人与句子，每对有五种情感读法，柱是不同回复的比例，误差线为三个种子标准差；词句变了并不等同于语气辨识更准。右边 40 条中性录音做三选一，丰富时序笔记与提示一同改变，50% 对仅情感笔记 30%，不能单独归因于时序字段。两位模型裁判对开放对话中 Stage B 相对 Stage A 的评判不一致，另有 50 条双人盲听。复现要固定给对照的测试便签并报告闭合、空便签与回退比，跨口音和录音条件的稳定性仍待检验。[原图](https://arxiv.org/pdf/2612.01296v1#page=8) · [对话原表](https://arxiv.org/pdf/2612.01296v1#page=7)

## 补充阅读

- 入门可先对照「固定答案微调」和「学生先生成，教师沿途给信号」。[Thinking Machines Lab 作者博客](https://thinkingmachines.ai/blog/on-policy-distillation/) · [Hugging Face 蒸馏文档](https://huggingface.co/docs/trl/distillation_trainer) · [GKD 原论文](https://openreview.net/forum?id=3zKtaqxLhW)
- 从两类 KL 的概率权重入手，继续看相对优势、验证奖励和参数高效适配。[PyTorch KL 文档](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html) · [TRL GRPO 指南](https://huggingface.co/docs/trl/grpo_trainer) · [LoRA 原论文](https://arxiv.org/abs/2106.09685)
- 看工具消息为什么需要明确的角色、结束条件和可执行动作。[Hugging Face 聊天模板指南](https://huggingface.co/docs/transformers/chat_templating) · [MobileLLM-R2 作者项目](https://facebookresearch.github.io/MobileLLM/R2/) · [长文档作者伴随报告](https://surgehq.ai/blog/gdp-pdf-post-training)
