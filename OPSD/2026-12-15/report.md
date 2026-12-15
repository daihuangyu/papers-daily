# OPD 与 OPSD 论文精读 · 2026-12-15

## 先读这五篇

**1. 拿不到强老师的生成概率，怎样让学生学会解自己不会的题？** MinCPSD 请老师读学生的错解，判断是算错还是一开始选错了路，然后只给短提示。先试试学生是否会用这条提示，再写一条沿着原本错误方向的对照提示。训练时由冻结的学生副本比较两种提示的影响，给当前学生自己写出的步骤打分。做题时学生只看题目。[跳到 MinCPSD](#user-content-paper-min)

**2. 同一个老师，为什么能帮到新手，却可能让训练充分的学生退步？** 作者收集同一模型不同训练阶段的存档，在每个阶段比较权重相加、平均、合并和继续蒸馏。再按只有老师会、只有学生会、两者都会、两者都不会拆开成绩，看到老师可教的新题逐渐变少，学生原本擅长的题仍可能丢掉。[跳到后训练算术](#user-content-paper-arith)

**3. 师生对语音使用不同编码，怎样传递语气？** WaveRL 先将学生的回答解码成声音，再用老师自己的编码听一遍。老师给声音与文字、语气的匹配程度打分，训练时屏蔽静音带来的虚高分，再补上语义与音质检查。随后把候选回答放在同一组中比较，让学生多生成得分高的版本。[跳到 WaveRL](#user-content-paper-wave)

**4. 长视频越生成越偏，怎么纠正漂移又保留正在发生的动作？** DECODE 从模型现场生成的视频提取偏差，把偏差加到干净的真实历史上。同一个老师在两份历史下给出预测，学生只接收老师在粗轮廓上的修正，细节沿用受扰历史下的预测。开头几段另由冻结底模监督，减少错误从第一幕开始累积。[跳到 DECODE](#user-content-paper-decode)

**5. 反复去噪的视频模型怎样学会一步生成？** DDMD-V 把学生刚生成的视频重新加上离散噪声，让老师和一个跟踪学生行为的辅助模型都来预测原来的画面元素，再让学生向老师的方向更新。作者另加一个能同时看邻近画面和帧的判别器，让学生学到动作与纹理如何在连续帧中衔接。[跳到 DDMD-V](#user-content-paper-ddmd)

## 检索范围

北京时间 2026-11-15 至 2026-12-15 09:15。用 arXiv 初投和最新修订检索、论文搜索交叉发现，按原始 PDF、arXiv 首发公告、作者代码、全仓清单核对，收录 5 篇。下列首发日期采用 arXiv 公告日历。四篇公告标为 12 月 14 日、已在北京时间 12 月 15 日晨公开。三种学生分布上的监督分别作用在文本前缀、语音样本和视频的历史或重新加噪状态。WaveRL 属于奖励驱动的跨编码政策蒸馏，DDMD-V 的第二分支另用固定老师缓存。文中没有重跑作者实验。

<a name="paper-min"></a>
<a name="user-content-paper-min"></a>

## 1. MinCPSD: Distillation of a Black-Box Model into a Thinking Model with Minimal Contrastive On-Policy Self-Distillation

**首发** 2026-12-14 · [原文](https://arxiv.org/abs/2612.17933) · [PDF v1](https://arxiv.org/pdf/2612.17933v1) · [作者代码](https://github.com/jimmylihui/MinCPSD)

### 问题与训练流程

**原文事实。** 黑盒老师只返回文本。把完整解答作为目标的 SFT 容易把学生长推理变成简短断言，把完整解答放进 self-teacher 上下文也可能教会学生引用一个测试时不存在的提示。MinCPSD 先让黑盒老师读题、参考解和失败的学生链，定位第一处算错的位置，或首次走入错误策略的位置。老师写一条不含计算结果和答案的短提示。用该提示采样学生，至少有一条轨迹部分采用提示才接受，否则老师修订至预算耗尽。另写同样形式、朝旧错误方向的安慰剂。此后二者只进入冻结副本，当前学生每轮仅看题目。

![MinCPSD 原论文图 3](assets/min-fig3.png)

**图 3，PDF 第 5 页。** 左侧诊断与试用短提示会调用黑盒老师，中间三个冻结前向都评分同一个学生前缀，右侧反向 KL 更新学生。图中安慰剂仍谈同一道题，因而有机会抵消「有一段补充文字」本身对措辞的改变。

### 公式、梯度与算例

```math
\begin{aligned}
q_g(v\mid h)&=\frac{\pi_0(v\mid x,h)\pi_0(v\mid c_g,h)}
 {Z_h\,\pi_0(v\mid c_{g'},h)},\\
L(\theta)&=\mathbb E_{(x,g,g')\sim\mathcal D,\ y\sim\pi_\theta}
 \frac1T\sum_{t=1}^T D_{\rm KL}\!\left(\pi_\theta(\cdot\mid x,y_{\lt t})\Vert q_g\right).
\end{aligned}
```

$`x`$ 为题，$`h=y_{\lt t}`$ 是当前学生已写的前缀，$`v`$ 为候选 token，$`c_g,c_{g'}`$ 是含正提示与安慰剂的题目，$`\pi_0`$ 是每轮冻结的上一版学生，$`Z_h`$ 为对词表求和的归一化因子。对分式取对数，便是底模对数概率加正提示的变化、减对照提示带来的变化。$`T`$ 为轨迹长度，$`\mathcal D`$ 是筛过的三元组；在训练梯度中视采样和老师为固定。没有把题目对错当逐词强化奖励，题目正确性用于分层、验证和理论分析。

```math
\begin{aligned}
\Delta_h(v)&=\log q_g(v\mid h)-\log \pi_\theta(v\mid x,h),\\
A_h(v)&=Q_h(v)-\mathbb E_{u\sim\pi_\theta}Q_h(u),\\
\left.\frac{dJ}{d\eta}\right|_{\eta=0}
 &=\sum_h d(h)\omega(h)\,
 \mathrm{Cov}_{v\sim\pi_\theta}(\Delta_h(v),A_h(v)),\\
|\Pr_\pi(E)-\Pr_q(E)|&\le\sqrt{\varepsilon/2}.
\end{aligned}
```

$`Q_h(v)`$ 是从前缀选 $`v`$ 后继续到正确答案的概率，$`A_h(v)`$ 把它减去当前策略均值，$`d(h)`$ 是到达前缀的概率，$`\omega(h)`$ 为非负位置权重，$`\eta`$ 为沿 $`\Delta_h`$ 移动 logit 的步幅，$`J`$ 为成题概率。独立前缀 logit 的理想化下，softmax 微分给出 $`\pi_\theta(v)(\Delta_h(v)-\mathbb E_\pi\Delta_h)`$，乘后续价值求和即协方差。反向 KL 对固定前缀 logits 的负梯度正比于相同的中心化量。若 $`q\propto\pi\exp(cA_h)`$，便与成功率梯度同向。末式中 $`E`$ 是任意轨迹事件，$`\varepsilon`$ 为沿学生轨迹累加的 KL。按概率链式法则分解序列 KL，再用 Pinsker 得该界。共同 LoRA 参数和 AdamW 不满足前缀独立假设。

**本文推演。** 两种下一步原概率各半，正提示给第一步 0.8、第二步 0.2，对照给 0.6、0.4，未归一化权重便是 0.667、0.25。归一化第一步约 0.727，低于直接用正提示的 0.8。假如两路继续成功率 0.9、0.1，协方差为正，训练方向才有助于无提示答题。

### 实现、数据和复现

```text
以当前学生做四次无提示解题；优先取失败样本
黑盒老师诊断并写短提示；学生试用，接受后写同题安慰剂
每个 epoch 重新采学生解答；冻结副本用题目、正提示、安慰剂分别评分
对每个相同前缀合成目标，最小化逐词反向 KL，再重新诊断可迭代
部署删除两份提示，只运行学生
```

**原文事实。** Qwen3-4B／8B 都打开 thinking，黑盒老师按原文为 GPT-6 Luna。150 道 AIME／HMMT 中 41 道是 4B 四次自然作答全错，做近邻变体、验题和修订后留下 58 个数学训练样例。LiveCodeBench 分开检查 v1–v5 失败样本到 v6 的迁移与 v6 同类改题迁移。LoRA rank 32、缩放 64，AdamW 学习率 $`10^{-4}`$、梯度范数 1，四个 epoch、四题累积，4B 数学每轮 60 更新；训练轨迹上限 16k，评测 30k 加可选 1.5k 强制答题。专用训练、采样、评估脚本和部分数据已公布。总 GPU 小时、显存峰值和黑盒调用总账未披露。

![MinCPSD 原论文表 1](assets/min-table1.png)

**表 1，PDF 第 8 页。** 每格分原来会做的与难题两列口径，统一使用强制答题的 pass@4。4B 的 41 道难题从 2 题到 13 题，SFT 为 3、完整解答 OPSD 为 5；在原来会做的 109 道里，MinCPSD 保有 101 道、SFT 仅 2 道。8B 在 v1–v5 训练迁移到无重叠 v6 时，难题从 15.2% 降到 12.7%，Purified OPSD 16.5%。换成 v6 改题训练，MinCPSD 达 25.3%。

![MinCPSD 原论文图 4](assets/min-fig4.png)

**图 4，PDF 第 7 页。** 左边是 600 条数学轨迹里引用缺席上下文的比例，右边是达到 30k 上限的比例。4B 去对照校准为 39.7%，完整方法是 1/600、图按一位小数为 0.2%，完整解答 OPSD 是 5.5%。不同轴的柱子衡量不同现象。**局限。** 结果只训练一次，第三轮 4B 原本会的题由 109 变 98，数学主要是同理念改题，不能外推到任意未见领域。

<a name="paper-arith"></a>
<a name="user-content-paper-arith"></a>

## 2. The Arithmetic of LLM Post-Training: Merging and Distillation on a Moving Recipient

**首发** 2026-12-14 · [原文](https://arxiv.org/abs/2612.17722) · [PDF v1](https://arxiv.org/pdf/2612.17722v1) · [作者代码与分析数据](https://github.com/MasterZhou1/posttrain-arithmetic)

### 问题与方法

**原文事实。** 用相同 Qwen3 底座、相同数据顺序、不同种子训练独立分支，将来源分支最终的 RLVR 或 OPD 权重差移到另一个分支。随着接收模型越来越成熟，用同一老师做 OPD 或直接加旧更新都可能伤到接收模型独有的解题能力。论文随接收检查点推进重算逐题分层，并用同尺寸自老师、较大老师、TIES 与只缩小自身更新的对照区分这些因素。

![后训练算术原论文图 1](assets/arith-fig1.png)

**图 1，PDF 第 1 页。** 左图是两条训练分支和三种迁移方式。右图横轴是接收模型已做的 RLVR 更新步数，纵轴是相对接收检查点的准确率点数，阴影跨来源方向和评测集。固定来源更新从前期有益变为后期有害，平均和重新蒸馏逐渐分离。

### 权重空间、OPD 优势和诊断式

```math
\begin{aligned}
\Delta_s^{R}&=R_s-S_s,\quad \Delta_{r,s}^{O}=O_{r\to s}-S_r,\\
\theta_K&=S_t+u_t(K),\quad u_t(K)=R_t[K]-S_t,\\
\theta_{\rm add}&=\theta_K+\alpha\Delta,\quad
\theta_{\rm avg}=S_t+(u_t(K)+\Delta)/2,\\
\hat a_j&=\log\pi_T(y_j\mid x,y_{\lt j})
 -\log\pi_{\theta_K}(y_j\mid x,y_{\lt j}).
\end{aligned}
```

$`S_i`$ 为分支 $`i`$ 的 SFT 终点，$`R_i`$ 为 RLVR 终点，$`O_{r\to s}`$ 是让分支 $`r`$ 的 SFT 模型向分支 $`s`$ 的终点老师蒸馏后的参数。$`t`$ 是接收分支，$`K`$ 是其 RLVR 步数，$`\Delta`$ 是转移的增量，$`\alpha`$ 是直接加法尺度。最后一式用接收者采到的第 $`j`$ 个 token $`y_j`$ 在老师和采样学生的 log 概率差做 OPD 优势，$`x`$ 是题目；老师不更新。固定采样前缀时，最小化 $`-\mathrm{sg}(\hat a_j)\log\pi_\theta(y_j\mid x,y_{\lt j})`$ 的局部期望梯度是采样反向 KL 的梯度，因为归一化概率的 score 梯度期望为零。RLVR 的 GRPO 另有题目验证器的二值奖励；参数合并不生成样本也不计算奖励。

```math
\begin{aligned}
g&=Y(\theta')-Y(\theta)=\sum_{\sigma}w_\sigma r_\sigma,\\
w_\sigma&=|\mathcal U_\sigma|/N,\quad
r_\sigma=\frac{100}{|\mathcal U_\sigma|}
 \sum_{x\in\mathcal U_\sigma}(c_{\theta'}(x)-c_\theta(x)),\\
|\langle\nabla p_x,\Delta\rangle|
&\le \sqrt{p_x(1-p_x)}\sqrt{\Delta^\top F_x\Delta}.
\end{aligned}
```

$`Y`$ 为贪心正确率、$`N`$ 是题数、$`c_\theta(x)`$ 为单题对错、$`\sigma`$ 枚举四种师生对错组合、$`\mathcal U_\sigma`$ 为相应集合。将正确题数作差后按集合拆和即第一式；跨两步时对每项乘积展开得到题目权重变化、改进率变化和交互项。$`p_x`$ 是随机采样下的验证通过概率，$`F_x`$ 是采样 log 概率梯度的二阶矩。对 $`p_x`$ 求导，沿 $`\Delta`$ 是二值奖励和方向 score 的协方差；Cauchy–Schwarz 给出第三式。此界约束一阶变化，不等同于贪心准确率或全步长有限变化。

**本文推演。** 100 道题中只有老师会的 20 道、只学生会的 5 道，若 OPD 各学会 40%、忘掉 40%，净增 6 题。移动到 8 道和 15 道后，两种条件率不变也会净掉约 3 题。若方向 Fisher 长度为 1，$`p_x=0.5`$ 和 $`0.99`$ 时，上界分别为 0.5 和约 0.10。

### 协议、证据和复现

```text
同底座独立训练 SFT 与 RLVR 分支，归档多处接收检查点
固定来源权重差，并保留老师分支的 RLVR 端点
对每处接收者分别直接相加、平均、TIES，或重采其输出后做 OPD
同样流程用接收者自己当冻结老师，记录蒸馏自身漂移
逐题打标，计算分层变化，再比较整体贪心正确率
```

**原文事实。** 主分析 Qwen3-0.6B 三条分支，扩至 1.7B 和 8B，4B 一个不稳定组合。OpenR1-Math-220k 取 14,448 道作 SFT，RLVR/OPD 另有不相交的 14,448 道数学提示。比较用 1,024 同分布题和 2,960 道外部竞赛题。两协议均每题采样八次、学习率 $`10^{-6}`$、上限 2,048 token、关闭 thinking。协议 1 两遍 4,128 更新；协议 2 一遍、516 采集批、2,064 更新，对当前 microbatch 刷新归一化。平均无需再训练，但方向权重来自已训练分支。作者公开归档分析数据和 verl 配方，正文未给所有迁移的 GPU 小时与显存。

![后训练算术原论文表 2](assets/arith-table2.png)

**表 2，PDF 第 8 页。** 在 0.6B 第一分支的同分布题，步骤 0 同尺寸老师 OPD 17.6%、平均 17.3%；步骤 4,128 时，接收者 14.9%、直接加 10.2%、平均 21.8%、同尺寸 OPD 16.4%、TIES 19.6%，更大的 1.7B 老师 21.3%。第二分支同条件 1.7B 老师 25.0%，优于平均 21.1%，体现老师能力仍重要。

![后训练算术原论文图 3](assets/arith-fig3.png)

**图 3，PDF 第 8 页。** 横轴接收步数，图 a 显示平均对同尺寸蒸馏的领先，图 b 用同检查点自蒸馏校正训练漂移，图 c–f 进一步提取学生独有题的损失。平均从第 2,064 步起在两条轨迹都领先。打乱来源增量符号会消掉早期收益；仅保留 OPD 正优势仍丢失多数学生独有题。**局限。** 结论来自同家族、共享初始化的实验与数学贪心评估。不宜外推到不同架构或同时变化的数据配方。


<a name="paper-wave"></a>
<a name="user-content-paper-wave"></a>

## 3. WaveRL: Reinforcement Learning for Expressive Speech Distillation in Large Audio Language Models

**首发** 2026-12-14 · [原文](https://arxiv.org/abs/2612.18324) · [PDF v1](https://arxiv.org/pdf/2612.18324v1) · [作者项目与音频](https://mm-speech.github.io/WaveRL/) · [代码](https://github.com/MM-Speech/WaveRL)

### 机制与奖励

**原文事实。** 学生面对用户语音，输出文字及语音 token。老师是只负责语音合成的 TTS，未必用相同词表，也不能验证回答内容。WaveRL 把学生样本还原为波形，再编码到老师的语音空间，由冻结老师给「这段音频在这段回复文字和表达条件下有多可能」打分。打分是序列级回报的成分，老师概率没有直接作为学生下一 token 的 KL 目标。语义评判器独立看原请求和文本回答；五种质量惩罚检查说出来的话是否清楚完整。线上推理只调用学生。

![WaveRL 原论文图 1](assets/wave-fig1.png)

**图 1，PDF 第 3 页。** 左边常规 OPD 在共享语音词表做 token 监督，右边先转换波形，再在老师自己的所有 codebook 上打分。静音掩码只影响分数平均，完整上下文仍走老师前向。三个奖励来源合并后进入 GRPO。

```math
\begin{aligned}
w_i&=D_S(u_i),\quad z_i=E_T(w_i),\\
\ell_{ik}&=g_{ik}[z_{ik}]-\log\sum_{v\in\mathcal V_k}\exp g_{ik}[v],\\
\gamma_{ik}&=|F_{ik}\cap Q_i|/|F_{ik}|,\quad
m_{ik}=\mathbf 1[\gamma_{ik}\lt\tau_{\rm sil}],\\
R_i&=\lambda_T\frac{\sum_k m_{ik}\ell_{ik}}{\sum_k m_{ik}}
 +\lambda_S(s_i-3)/2-\sum_j P_i^j .
\end{aligned}
```

$`i`$ 是候选回答，$`u_i`$ 为学生语音 token，$`D_S`$ 解码波形 $`w_i`$，$`E_T`$ 把同一音频转成老师 token $`z_i`$。$`k`$ 索引某帧的一个 codebook 单元，$`\mathcal V_k`$ 是该头词表，$`g_{ik}`$ 在响应文本、表达条件和可见语音前缀下给出 logits。把 softmax 取 log 得第二行。$`F_{ik}`$ 为 token 覆盖的时间段，$`Q_i`$ 为短时 RMS 检出的静音，$`\tau_{\rm sil}`$ 为掩蔽阈值。$`s_i`$ 取 1–5，$`\lambda_T,\lambda_S`$ 是声学与语义权重，$`P_i^j`$ 是质量检查。空文本、过短或无有效发声等无效样本由约 −40 的分支覆盖，分母不会以零进入普通奖励。

附录的惩罚统一用正部 $`[a]_+=\max(a,0)`$。WER 超过 0.03 时罚 $`2\min(1,[e_i-0.03]_+)`$，DNSMOS 低于 2 时罚 $`0.1\min(2,[2-q_i]_+)`$，其中 $`e_i`$ 为 ASR 文字误差、$`q_i`$ 为质量分。首尾非语音各允许 0.5 秒，超额相加再乘 0.6，合计封顶 20 秒；欠结束符罚 0.5；将绝对幅值至少 0.999 的样本占比 $`f_i`$ 代入 $`0.5\min(1,[f_i-0.001]_+/0.05)`$ 防削波。阈值截断使合规样本无需靠增加停顿或质量底线来多赚分。

```math
\begin{aligned}
A_i&=\frac{R_i-\mu_R}{\sigma_R+\delta},\quad
\rho_{ij}=\frac{\pi_\theta(a_{ij}\mid h_{ij})}
 {\pi_{\rm old}(a_{ij}\mid h_{ij})},\\
\bar\rho_{ij}&=\mathrm{clip}(\rho_{ij},1-\epsilon,1+\epsilon),\\
J&=\mathbb E\,\frac1G\sum_i\frac1{N_i}\sum_j
  \left[\min(\rho_{ij}A_i,\bar\rho_{ij}A_i)-\beta K_{ij}\right],\\
K_{ij}&=e^{\eta_{ij}}-\eta_{ij}-1,\quad
\eta_{ij}=\log\frac{\pi_{\rm ref}(a_{ij}\mid h_{ij})}
 {\pi_\theta(a_{ij}\mid h_{ij})}.
\end{aligned}
```

$`\mu_R,\sigma_R`$ 是一题候选组的均值与总体标准差，$`\delta`$ 防除零，$`G`$ 是组大小，$`N_i`$ 是候选参与更新的动作数，$`a_{ij},h_{ij}`$ 是动作及前缀。$`\pi_{\rm old}`$ 是生成这一批的策略，$`\pi_{\rm ref}`$ 是冻结初始学生，$`\epsilon`$ 为裁剪阈值，$`\beta`$ 为 KL 系数，最小化 $`-J`$。同一候选动作共享标准化优势。固定前缀且动作从当前策略取样时，$`\mathbb E[e^\eta]=1`$，所以 $`K`$ 的期望是学生对参考的反向 KL。裁剪对正优势限制增概率的额外收益，对负优势限制减概率的额外收益。

**本文推演。** 说出的两部分老师对数概率为 −1.0、−1.4，另有三格静音各 −0.1。全平均为 −0.54，屏蔽静音后是 −1.2。若老师声学权为 1、语义打 4 且权 0.5，质量罚 0.10，总奖励为 −1.05。与同题 −1.45 的候选配对，有效标准化优势约为 +1 与 −1。

### 实现、对照和成本

```text
每题从当前学生采四个语音答案，保留文本、学生 token 与波形
用冻结老师的 tokenizer 重编码波形，以原始上下文一次性做 teacher forcing
对似然做静音掩蔽与有效性检查，再加语义评分、减音质与错读惩罚
组内标准化后，在学生动作空间计算裁剪 GRPO 和参考 KL
```

**原文事实。** 12,000 条语音请求共 28.36 小时，声学指令 3,859、UltraVoice 表达样本 4,048，其余含课程、会话与科学数学，部分由 IndexTTS-2.5 合成。Fun-Audio-Chat-8B 与 StepAudio2-mini 完整训练分别约 8.75B、7.66B 个可训参数，老师 Qwen3-TTS-1.7B 或 CosyVoice3-0.5B。每步 24 题×4 候选，6 个学生 worker，AdamW $`10^{-6}`$，梯度累积 4，KL 0.01、裁剪 0.2。作者代码文档指出 PPU-ZW810，论文未列整次训练设备小时。代码含训练与推理，作者将模型权重和数据标记为待发布。

![WaveRL 原论文表 1](assets/wave-table1.png)

**表 1，PDF 第 7 页。** Fun-Audio-Chat 的 VStyle Overall 从 3.82 至 4.14，对比离散评分 GRPO 4.04、兼容词表 OPD 3.83；StepAudio2-mini 从 3.20 至 3.49，但串接外部 TTS 达 3.65，表中后者有额外部署阶段。EchoMind 看 VES 与 EmoAlign 时要分开，Step 的 VES 从 4.05 至 4.23，而 EmoAlign 从 29.55 降到 29.20；WER 也从 1.76% 升至 1.89%。去语义奖励后 Step 的 Overall 2.65；Fun 去语义版本冻结更多参数，差异包含训练范围变化。

![WaveRL 原论文图 3](assets/wave-fig3.png)

**图 3，PDF 第 10 页。** 50 条 VStyle 对比中，左边声学偏好，右边语义偏好。Fun 对原版／兼容词表 OPD 的声学胜率分别 74%／66%，Step 对原版 70%。颜色分胜、平、负，语义多为平手；表 4 另显示 CosyVoice3 打分与人工一致率因静音屏蔽从 76.57% 至 82.52%。**局限。** 老师似然只是表达的代理，掩蔽和 ASR 阈值可能对自然停顿与口音有偏差，人工样本有限。

<a name="paper-decode"></a>
<a name="user-content-paper-decode"></a>

## 4. DECODE: Decoupling Unpredictable Content from Drift in Self-Distillation for Long Autoregressive Video Generation

**首发** 2026-12-14 · [原文](https://arxiv.org/abs/2612.18615) · [PDF v1](https://arxiv.org/pdf/2612.18615v1) · [作者项目](https://shawksliang.github.io/DECODE/) · [推理代码](https://github.com/shawksliang/DECODE)

### 问题与方法

**原文事实。** 长视频每生成一块，历史里的小乱色、纹理损失或人物变化就会进入下一次预测。旧 OPSD 用较干净历史的老师给受扰历史下的学生目标，然而两段历史动作不同，学生被要求预测自己看不到的细节，回归平均会发糊。DECODE 用线上学生的真实偏差造受扰历史，将老师的修正限制在低频，外加冻结底模锚定开头。模型仍按四个噪声级生成，并沿用原骨干的推理窗口。

![DECODE 原论文图 3](assets/decode-fig3.png)

**图 3，PDF 第 6 页。** 上图串起从真实前缀采学生长轨迹、将偏差嫁接、两次 EMA 老师前向到锚定损失。下左比较晚段同一时刻的真实和学生 latent，下右显示滤波只应用于老师两个预测的差。

### 从流匹配到频段监督

```math
\begin{aligned}
z_t&=(1-t)x+t\epsilon,\quad x=z_t-t(\epsilon-x),\\
h^D&=h^C+\lambda(h^S(T)-h^R(T)),\\
v_T&=v_\phi(z_t,t,h^C,c),\quad v_B=v_\phi(z_t,t,h^D,c),\\
v^\star&=v_B+P(v_T-v_B).
\end{aligned}
```

$`x`$ 是干净 latent 块，$`\epsilon`$ 是标准高斯噪声，$`t`$ 是噪声时间，路径微分为 $`\epsilon-x`$，从 $`z_t`$ 减去 $`t`$ 乘预测速度得到干净估计。$`h^C`$ 是真实早段历史，$`h^S(T),h^R(T)`$ 是偏移 $`T`$ 之后同位置的生成和真实历史，$`\lambda`$ 为嫁接程度，$`h^D`$ 是受扰历史；$`c`$ 为提示，$`v_\phi`$ 是学生参数的 EMA 老师。$`P`$ 为逐帧逐通道低通盒滤波。把末式展开成 $`P(v_T)+(I-P)v_B`$ 可见保留了受扰条件下的高频残差。盒滤波并非严格幂等的数学投影，「投影」是作者术语。两次前向保持噪声块相同。

```math
\begin{aligned}
L_P&=\|v_\theta-\mathrm{sg}(v^\star)\|_2^2,\quad
L_A=\|v_\theta-\mathrm{sg}(v_F)\|_2^2,\\
L&=\frac{\sum_{q=1}^{n_d}L_P^{(q)}+\sum_{q=1}^{n_a}L_A^{(q)}}{n_d+n_a},\\
n_d&=4L_d,\quad n_a=4K_a,\qquad
v_{\rm MSE}^\star=\mathbb E[v_T\mid z_t,t,h^D,c].
\end{aligned}
```

$`v_\theta`$ 是学生速度，$`v_F`$ 是冻结底模在相同开头输入的预测，$`\mathrm{sg}`$ 表示不向目标反传。$`q`$ 是块与噪声级配对，$`L_d,K_a`$ 分别是晚段监督块数、受锚定开头块数。末式是朴素 OPSD 回归的形式解：给定学生可见信息，对 MSE 求导归零得到条件均值；真实细节存在多种条件等可能版本时，平均可能损失纹理。无独立 RL 奖励。清洁批里 $`h^D=h^C`$，差值为零，因此目标回到老师同条件原预测。

**本文推演。** 将一处速度拆为粗成分与纹理成分。老师干净预测为 (6, −4)，受扰为 (4, +4)，如果滤波只保留第一维，目标为 (6, +4)。粗轮廓向老师移两个单位，纹理沿用可预测的当前符号。普通两种纹理 ±4 等可能时，回归它们的均值会变成 0。

### 数据、成本与对照

```text
从真实短开头开始，当前学生产生长轨迹并存下偏移后片段
在 latent 上把同位置的学生与真实差值加到较早的真实历史
EMA 老师分别前向干净和受扰历史；低通两预测之差得到目标
冻结底模给开头两块打锚，学生对目标回归，更新 LoRA 与 EMA
推理仅用学生四步自回归
```

**原文事实。** Pexels 约 350 条至少 56 秒、480p 的训练片，按切镜、光流、MUSIQ 和感知哈希筛选，编码为 832×480 视频的 latent。两骨干 Self Forcing 和 LongLive 均来自 Wan2.1-T2V-1.3B，LoRA rank 256。历史 33 块、四种偏移为 30–120 秒，低通核 5×5，$`\lambda=0.5`$，1/3 清洁样本；108 个目标投影和 8 个锚定查询。AdamW $`10^{-5}`$、300 步，两张 H100，每卡批 1。附录估算 DECODE 约 27 H100 GPU 小时，OPSD-V 220，所对照论文来源不同。作者提供推理、LoRA 和演示，训练和数据预处理代码未发布。

![DECODE 原论文表 1](assets/decode-table1.png)

**表 1，PDF 第 7 页。** MovieGen 前 120 提示、240 秒、同四步 Self Forcing 的合计 82.16，OPSD-V 82.62，DECODE 83.68。图像质量漂移越小越好，1.44→0.58；色差 9.43→4.96，末段锐度 0.96→0.89，仍低于不校正底模。LongLive 四步同组 83.79→84.07；Clean Forcing 带星号的 20 步版本供参照，不能当同算力。表 4 逐步加入嫁接、投影、锚后，从未加组件的 80.67／锐度 0.26 达 83.68／0.89；在嫁接与投影已启用时，锚使锐度 0.79→0.89。

![DECODE 原论文图 5](assets/decode-fig5.png)

**图 5，PDF 第 10 页。** 横轴与真实内容的相似度，纵轴与模型自身漂移的相似度。重采或 SVI 内容较接近但漂移不匹配，单用自身 rollout 漂移匹配却损失真实内容，嫁接位于两者之间靠近右上。**局限。** 纹理与漂移仍不能严密分离，作者的 1,000 段分析估算差值高频能量中 16% 属漂移。不能从平均分推断所有运动型提示都改善，更高分辨率和超出 240 秒没有相同强度的验证。

<a name="paper-ddmd"></a>
<a name="user-content-paper-ddmd"></a>

## 5. DDMD-V: Distilling Uniform Discrete Diffusion Models into a One-Step Video Generator

**首发** 2026-12-04 · [原文](https://arxiv.org/abs/2612.06298) · [PDF v1](https://arxiv.org/pdf/2612.06298v1) · [作者代码](https://github.com/viiika/DDMD-V) · [Mei 权重](https://huggingface.co/MeissonFlow/Mei)

### 核心机制

**原文事实。** 一步学生从全随机的离散格子直接输出视频 token 概率。它没有多步老师在中间走过的状态，因此先采自己生成的完整 token，再沿老师原来的离散扩散路径加噪。冻结老师在同一个中间状态预测干净 token，一个辅模型不断跟踪当前学生输出。两者分布差由冻结梯度方向传回学生。第二支路把学生 token 概率转成可微的期望嵌入，再用时空判别器与同提示同种子的老师缓存对比，督促影片跨位置与时间一致。

![DDMD-V 原论文图 2](assets/ddmd-fig2.png)

**图 2，PDF 第 5 页。** 右侧类别匹配的样本每步从学生获取；左侧对抗样本由固定老师缓存配对，两支用独立 mini-batch。红色梯度路径穿过期望嵌入，离散 token 抽样处走替代方向。

### 离散分布和两支损失

```math
\begin{aligned}
q_t^{\rm uni}(j\mid i)&=\alpha_t\mathbf1[j=i]+(1-\alpha_t)/K,\\
\pi_{\theta,n}&=\mathrm{softmax}(z_{\theta,n}),\quad
\hat x_n\sim\mathrm{Cat}(\pi_{\theta,n}),\\
p_\theta(x\mid c)&=\mathbb E_{\xi}\prod_{n=1}^{N}
 \pi_{\theta,n}(x_n\mid \xi,c),\quad x_t\sim q_t(\cdot\mid\hat x),\\
L_A(\phi)&=-\mathbb E\,N^{-1}\sum_n\log a_n[\hat x_n].
\end{aligned}
```

$`K`$ 为码本大小，$`i,j`$ 为干净及加噪 token，$`\alpha_t`$ 从均匀端的 0 到数据端的 1，示例均匀核每一行归一。实际训练用 URSA 的码本度量路径，起点仍均匀。$`c`$ 为提示，$`\xi`$ 是含 $`N`$ 个均匀起始 token 的网格，$`z_{\theta,n}`$ 是学生第 $`n`$ 格 logits。给定 $`\xi,c`$ 分格独立抽样，共用输入和全局计算令边际画面仍可协调。$`a_n=p^\phi_{A,n}(\cdot\mid x_t,t,c)`$ 为辅助预测，$`b_n`$ 为同输入下冻结老师预测。$`L_A`$ 负对数似然让辅助网络跟踪学生而非缓存老师。

```math
\begin{aligned}
D_\eta(a,b)&=(1-\eta)D_{\rm KL}(b\Vert a)+\eta D_{\rm KL}(a\Vert b),\\
r_n&=\log a_n-\log b_n,\\
g_n&=(1-\eta)(a_n-b_n)+
 \eta\,a_n\odot(r_n-\langle a_n,r_n\rangle\mathbf1),\\
L_{\rm bDM}&=\frac1{BN}\sum_{b=1}^{B}\sum_{n=1}^{N}
 \langle z_{\theta,n}(\xi_b,c_b),\mathrm{sg}(g_{b,n})\rangle .
\end{aligned}
```

$`\eta`$ 是反向 KL 权重，$`\odot`$ 逐元素乘，$`B`$ 为批量，$`b`$ 作批量索引时与老师分布 $`b_n`$ 区分。正向 KL 对辅助 logits 微分得 $`a-b`$，反向项由 softmax Jacobian 将 $`r+1`$ 减去受 $`a`$ 加权均值，常数抵消。因为抽样和再加噪不可微，在原始学生 logits 点积已经停止梯度的 $`g`$，使其反传方向正是 $`g`$；这是替代梯度，不是对完整离散视频似然直接求导。

```math
\begin{aligned}
h^f_n&=\sum_{k=1}^K\pi_{\theta,n}(k)E_k,\quad h^r_n=E_{y_n},\\
\widetilde h_n&=(1-m_n)h_n+m_n E_{u_n},\\
\frac{\partial\widetilde h^f_n}{\partial z_{\theta,n,j}}
&=(1-m_n)\pi_{\theta,n}(j)(E_j-h^f_n),\\
L_D&=\mathbb E_{\rm patch}[
 \mathrm{sp}(D_\psi(\mathrm{sg}(\widetilde h^f)))+
 \mathrm{sp}(-D_\psi(\widetilde h^r))],\\
L_S&=L_{\rm bDM}+\lambda_{\rm adv}\,
 \mathbb E_{\rm patch}\mathrm{sp}(-D_\psi(\widetilde h^f)).
\end{aligned}
```

$`E_k`$ 是有限标量量化（FSQ）码对应的向量，$`y_n`$ 是老师配对样例，$`m_n`$ 为共享替换掩码、$`u_n`$ 为替换 token。softmax 的概率变化使某 logit 的增量把嵌入期望拉向对应码，乘 $`1-m_n`$ 后替换格不传梯度。$`D_\psi`$ 是输出时空局部 logits 的判别器，$`\mathrm{sp}(z)=\log(1+e^z)`$，按 patch 与样本平均。$`L_D`$ 希望实样例得高分、学生样例低分，$`L_S`$ 的对抗项训练学生提高判别分，$`\lambda_{\rm adv}`$ 配平。没有外部标量强化奖励。

**本文推演。** 两个码的辅助概率为 0.75、0.25，老师为 0.5、0.5。$`\eta=0.5`$ 时，正向梯度第一个分量 0.25，反向为 $`0.75\times0.25\log 3\approx0.206`$，合为约 0.228。梯度下降压低第一个学生 logit。若码值 0 和 4、学生概率 0.75/0.25，判别器收到的期望嵌入是 1，第一 logit 的局部导数 −0.75，故能在不抽出硬 token 时继续传梯度。

### 实现与证据

```text
从 Koala 提示采样，让一步学生从均匀 token 网格生成视频
重新加噪，更新辅助网络，再由同状态的老师与辅助得到逐格梯度
独立取同提示、同种子老师缓存，训练三维判别器
累积两个学生梯度；部署去掉老师、辅助与判别器，只前向和解码
```

**原文事实。** 学生、老师和辅助皆为 URSA-1.7B 初始化，判别器随机初始化。Koala-36M 提示另造 9,600 条老师缓存，50 步、CFG 7，训练加噪时间均匀取 0.05–0.65，$`\eta=0.5`$。论文 8 张 H200、ZeRO-2、初段 2,000 更新学习率 $`10^{-5}`$，再 500 步 $`10^{-6}`$；每次学生更新 80 条新视频和 40 对缓存、辅网络每 5 次更新对应学生一次。未给完整训练墙时。**代码核对。** 作者发布配置同为每次学生更新 80 条新视频，改为每卡 1 条×10 微批；默认关掉共享替换，注释说发布模型开启。复核论文数字应固定其附录设置而非混用。配置和模型权重已公开。

**核心结果。** 表 1 在 VBench 用 946 提示各采 5 条，49 帧 320×512。一步学生 82.25，URSA 50 步／100 NFE 为 81.75，URSA 仅 1 步为 58.56。语义子分学生 76.56，对照 76.88；美学与成像也有差距。单 H200、BF16、批 1 的包括编解码墙时 72.26 秒→0.93 秒，约 77.7 倍。

![DDMD-V 原论文图 4](assets/ddmd-fig4.png)

**图 4，PDF 第 10 页。** 每行是老师采样步数，每列是人工或模型评审；蓝色支持老师、斜线平局、红色支持学生。50 步老师对一步学生时，人工 25% 对 27%，48% 平局。8 步老师明显落后；模型评审与人工平局率差异明显。

![DDMD-V 原论文表 2](assets/ddmd-table2.png)

**表 2，PDF 第 10 页。** 在同更新量的消融快照去掉判别器为 78.17，全 3D 为 81.68，将时间核降到 1 为 78.78。只覆盖低加噪的熵区间是 74.63，补 30% 靠近噪声源的样本到 81.45。不同于完整模型的 82.25，不直接比较为训练配方增量。**局限。** 文本对齐和画面分数不能代替动作逻辑判断；缓存和额外判别器把大量成本放在训练侧，只测有限时长与 URSA 家族。

## 补基础

- 如果第一次看 OPD，可从学生自己回答、老师对同一前缀出分开始。 [Thinking Machines Lab 作者文章](https://thinkingmachines.ai/blog/on-policy-distillation/) · [TRL 蒸馏训练器](https://huggingface.co/docs/trl/distillation_trainer) · [GKD 论文](https://proceedings.mlr.press/v235/agarwal24a.html)
- 要区分引导分布、奖励模型和 GRPO 的参考模型，可对照训练器的定义。 [TRL GRPO 文档](https://huggingface.co/docs/trl/grpo_trainer) · [Qwen3-TTS 官方仓库](https://github.com/QwenLM/Qwen3-TTS)
- 视频部分先读连续路径，再看均匀离散扩散与从少步老师转移能力的方法。 [Flow Matching](https://arxiv.org/abs/2210.02747) · [D3PM](https://arxiv.org/abs/2107.03006) · [URSA 作者代码](https://github.com/baaivision/URSA)
