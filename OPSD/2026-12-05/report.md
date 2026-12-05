# OPD 与 OPSD 论文精读｜2026-12-05

## 先读这五篇

**1. Recentering｜给蒸馏后的推理模型把内部状态校回去。** 一些模型蒸馏后更早答完，给足时间反而比原模型差，还会提到它实际没看见的参考答案。作者让原模型和学生一起读相同的预写答案，测量每隔几层的内部状态差，再从学生每层减掉新增的那部分偏移。这个校准只做一次，实际答题时既不用参考答案，也不用另外运行教师。[读精读](#paper-center)

**2. SSD｜让教师只在关键岔路上接管生成。** 学生完全自己写时，可能走到参考材料也帮不上忙的泛泛前缀；完全照老师写，又练不到自己会遇到的状态。作者让两边同时看同一段草稿，平时让学生写下一词，分歧大时让老师写。无论词是谁写的，两边仍然逐词对齐。这样节省的是到达同样表现所需的训练词数。[读精读](#paper-ssd)

**3. 跨词循环蒸馏｜让小模型读到上一个词留下的高层信息。** 教师更强时，小学生未必学得更多。作者比较两种办法：在每个词上重复走同一网络，或把上一个词算出的高层状态传给当前词。再把看标准解答和老师跟着学生草稿打分的训练交替进行，检查能否把一份已有的小模型直接改成循环版，免去重做预训练。[读精读](#paper-recur)

**4. DistillCast｜用事后雷达观测教学生当时该怎么预测。** 临近预报常把很强的降雨平滑掉，老的候选库也会跟不上不断更新的模型。作者让学生在线生成几种预报状态，额外用训练中已知的未来观测修正每种候选，早期看雨带整体形状，后期更重视强降水核心。让评分最高与最低的候选成对训练，实际预报时只用历史雷达。[读精读](#paper-cast)

**5. SaT｜让数值求解器站在学生犯错的位置给反馈。** 近似模拟器连续往前预测时，小误差会积累。作者让学生先走自己的几步，再让数值求解器从学生实际到过的位置分别往前走，告诉学生以当前状态为起点怎样遵守方程。模型同时比较场值和变化快慢的空间结构；部署时仍只运行学生。[读精读](#paper-sat)

检索窗为北京时间 2026-11-05 至 2026-12-05 09:15。arXiv 官方 API 返回 169 条记录，85 条命中既有历史别名。用同一天及近期分类公告补查，再核对所读版本、代码和全仓清单。本期同时纳入语言模型及以在线蒸馏为方法主线的预测与仿真研究。文中算例为本文推演。

<a name="paper-center"></a>
## 1. Recentering｜从每层残差流减去蒸馏带来的共同偏移

**来源。** [Shifted in Training, Recovered at Inference: Recentering Thinking Models in Privileged On-Policy Self-Distillation](https://arxiv.org/abs/2612.04920)，12 月 4 日 cs.CL 新投稿，v1 提交于 12 月 3 日 03:48 UTC。未核实到独立实现，论文有支撑复写的校准与编辑设置。[v1 PDF](https://arxiv.org/pdf/2612.04920v1)

### 问题与校准

普通 OPSD 中，冻结的原模型加上参考解法当教师，学生只读题并自己生成。老师在同一个学生答案前缀上给下一词分布，形成密集监督。作者观察到用 thinking 模式直接蒸馏后，短预算成绩常提高，但长预算成绩会降，商议或重新检查的措辞会少，并可能凭空说看过题解。本文的推理修正不变更此前的 OPSD 损失或模型权重。

![原文 Recentering Figure 3](assets/center-fig3.png)

**原文 Figure 3（第 4 页）。** 上部双模型读同一份题目和预写答案，取偶数层残差均值差。下部只运行学生，在偶数层输出减校准过的差分，覆盖提示和生成位置。柱高是结构示意。[原图](https://arxiv.org/pdf/2612.04920v1#page=4)

设 $`B,S`$ 分别为原模型和 OPSD 学生，$`h_L^M(x,j)`$ 是模型 $`M`$ 对相同 token 序列 $`x`$ 在第 $`L`$ 层、第 $`j`$ 个位置的层输出，已含残差连接。$`P`$ 是校准前缀集，每个 $`T_x`$ 是固定答案词窗。$`\delta_L(x)`$ 是单前缀均值差，$`o_L`$ 是跨前缀平均，$`b_L`$ 是实际扣掉的 bias。

```math
\begin{aligned}
\delta_L(x)&=|T_x|^{-1}\sum_{j\in T_x}(h_L^S(x,j)-h_L^B(x,j)),\\
o_L&=|P|^{-1}\sum_{x\in P}\delta_L(x),\\
b_L&=\alpha(o_L-o_{L-2}),\quad L\in\{2,4,\ldots,L_{\max}\},\quad o_0=0.
\end{aligned}
```

$`\alpha=1`$ 为默认力度，$`L_{\max}`$ 是最后编辑层。**本文推导。** 若先前扣掉的向量加法式传到高层，累加的 $`b_2+b_4+\cdots+b_L=\alpha o_L`$；直接每层扣全量 $`o_L`$ 会重复扣。真实后续非线性会改变偏移。逐层估计版依次应用低层编辑，用 $`b_L=\alpha n^{-1}\sum_{x,j}(h_L^{S_{\lt L}}-h_L^B)`$ 直接重测高层剩余，$`n=\sum_x|T_x|`$，$`S_{\lt L}`$ 是已减低层偏移的学生。该版前向更多，适用于报告中一次估计失稳的 OLMo 3。

**损失与奖励。** 原训练用标准参考条件 OPSD，$`y\sim\pi_S(\cdot\mid q)`$，教师分布 $`p_T(\cdot\mid q,c,y_{\lt t})`$，学生 $`p_S(\cdot\mid q,y_{\lt t})`$，$`q,c,t`$ 分别为问题、参考解、词位。所引用基础方案用前向 KL 型蒸馏 $`\sum_v p_T(v)\log(p_T(v)/p_S(v))`$，固定教师时无裁剪 logit 梯度是 $`p_S-p_T`$。原论文给出哪些结果采用 token-level clipping，未完整重列原训练超参或裁剪实现。校准阶段无梯度、无额外损失或标量奖励。[所用基础方法](https://arxiv.org/abs/2601.18734)

**本文算例。** 两个偶数层的平均偏移分别 $`o_2=(1,0.5),o_4=(1.8,0.2)`$。逐层差分是 $`b_2=(1,0.5),b_4=(0.8,-0.3)`$。若两次扣除可直接相加，第四层总共扣 $`(1.8,0.2)`$；若直接扣 $`o_2`$ 再扣 $`o_4`$，则会误扣 $`(2.8,0.7)`$。

### 训练、推理与读图

```text
按标准 OPSD 训练，保存训练前基座与学生
另备未用于训练和测试的问题及预写答案
两模型对齐分词，前向收集同一答案窗口的偶数层层输出
求平均差并做相邻编辑层差分，或逐层重估
加载学生；提示及每个新词前向均在选定层减固定向量
```

Qwen3 1.7B/4B/8B、OLMo 3 7B Think，LoRA rank 64；4B 和 OLMo 另有全参训练。训练用 OpenThoughts-Math-30K 的题和参考解，每步 32 题，各题至多一次。Qwen 用 128 个留出题各两份预写答案，共 256 前缀，取答案位置 32–255；4B/8B 编辑至 32 层，1.7B 至 24。OLMo 用 32 前缀及至多 16384 词窗口。一次估计每个前缀两次前向，无 GPU 小时、实际在线开销或完整训练算力披露。

![原文 Recentering Table 1](assets/center-table1.png)

**原文 Table 1（第 6 页）。** 120 道竞赛数学题，左侧 38912 新词预算，右侧 8192。4B LoRA 全预算 Base/OPSD/重新定中心为 62.0/59.1/63.1，短预算 17.5/28.1/26.5。看同预算的百分点，同一模型在短预算可能赢、长预算反而输。[原表](https://arxiv.org/pdf/2612.04920v1#page=6)

![原文 Recentering Table 4](assets/center-table4.png)

![原文 Recentering Figure 4](assets/center-fig4.png)

**原文 Table 4（第 8 页）与 Figure 4（第 5 页）。** Figure 4 的横轴是 4K–20K 生成词预算，纵轴是相对原模型的百分点，先读零线再比较同尺寸两曲线。 4B 同范数随机方向仅到 59.6/27.8，而真实方向 63.1/26.5。加大到 1.5 倍进一步减少虚假提及，但全预算降到 60.1。Table 2 的验证词计数和题解提及都只是行为代理。OLMo 一次估计会破坏部分输出，需要逐层版本。复现需固定生成预算、hook 位置和两组模型权重，对新任务单测校准窗迁移与因编辑引发的退化。[消融原表](https://arxiv.org/pdf/2612.04920v1#page=8) · [现象原表](https://arxiv.org/pdf/2612.04920v1#page=7)

<a name="paper-ssd"></a>
## 2. SSD｜用教师介入改造训练轨迹，保留全部词位监督

**来源。** [Speculative Self-Distillation enables Efficient Knowledge Internalization](https://arxiv.org/abs/2611.12016)，v1 提交于 11 月 9 日 07:53 UTC，按公告时刻表与当日记录首发为 11 月 10 日。读 11 月 24 日提交的 v2，同作品只计一次。[v2 PDF](https://arxiv.org/pdf/2611.12016v2) · [作者项目](https://ssd-distill.github.io/) · [代码](https://github.com/ShayanTalaei/SpeculativeSelfDistillation/tree/cccf657b6e67fb6f9a7f5353bf8062cc2bd16892)

### 混合生成与稠密 loss

文档闭卷内化时，离线用老师文本容易学到材料内容，但训练、测试前缀不同。纯在线学生可能早早写成泛泛答复，后半段老师能纠正的地方很少。SSD 把这些方法放在同一蒸馏目标下，只改产生训练前缀的策略。

![原文 SSD Figure 1](assets/ssd-fig1.png)

**原文 Figure 1（第 2 页，v2）。** 学生只看问题，教师多看材料，二者沿同一已采序列并行打分，分歧触发路由。无论当前来自谁，选定词都写进双方历史，学生在所有位置都更新。[原图](https://arxiv.org/pdf/2611.12016v2#page=2)

设 $`x`$ 为问题、$`C`$ 为仅教师可见材料，$`p_t=\pi_\theta(\cdot\mid x,y_{\lt t})`$、$`q_t=\pi_T(\cdot\mid x,C,y_{\lt t})`$，$`y_{\lt t}`$ 为公共前缀。$`m_t=(p_t+q_t)/2`$。$`\tau`$ 是分流阈值，$`g_t`$ 决定谁写当前词，训练目标 $`L`$ 无外部奖励。

```math
\begin{aligned}
\delta_t&=\tfrac12\mathrm{KL}(q_t\Vert m_t)
                +\tfrac12\mathrm{KL}(p_t\Vert m_t),\quad g_t=\mathbf1[\delta_t>\tau],\\
y_t&\sim(1-g_t)p_t+g_tq_t,\quad
L=\mathbb E_{y\sim\pi_{\rm mix}}\frac1{|y|}
               \sum_t\mathrm{KL}(q_t\Vert p_t).
\end{aligned}
```

$`\delta_t`$ 为常用的 Jensen–Shannon 分歧，等权给两路对共同混合分布的 KL。$`\pi_{\rm mix}`$ 是逐词决策诱导的整条轨迹分布，$`|y|`$ 是回复长。若 $`\tau\to\infty`$ 退化成学生生成的 OPSD；若 $`\tau=0`$，一旦不同就由教师生成，分布相同时两者等价。固定采集状态和教师，展开前向 KL 后教师熵是常数，学生 logit 梯度为 $`p_t-q_t`$。每个词仍要查询老师并计入损失，介入率不是监督率；训练词量节省来自更快到达目标成绩。

**本文算例。** 两个候选词的学生分布 $`(0.8,0.2)`$，老师 $`(0.2,0.8)`$，混合均值 $`(0.5,0.5)`$，JSD 约 0.193 nats。阈值 0.10 时老师生成，0.25 时学生生成。无论哪一方写下这个词，该词位的前向 KL 都约 0.832，并继续评分下一词位。

### 流程、数据与成本

```text
为任务准备材料和训练问题，学生输入去掉材料
两 worker 共享已选词序列，分别存各自的 KV 状态
每词先取师生分布，比较分歧，再从选中策略采词
对整条回复的全部位置算教师到学生的前向 KL
线上评估仅用学生，累计监督词数包括离线样本每次重复使用
```

Company Memo 是虚构企业材料，Wikipedia 是模型知识截止后的灾害文章，Science Q&A 为 SciKnowEval Chemistry Level 3。沿用 SDFT 划分，在验证集选 JSD/前向或反向 KL 阈及学习率。主模型 Qwen3-4B-Instruct-2507，另用 Qwen2.5-7B-Instruct 和 Qwen3-14B；主报告三训练种子。4B 图 4 在 A100 80GB，纯在线与离线各 1 卡、SSD 2 卡并行；14B 为 4×H100。Science Q&A 达到相近分数约 130/414 分钟，排除评估；计算占用的粗估是 $`2(130)/60\approx4.33`$ 对 $`414/60=6.9`$ 卡小时，不能把 69% 墙钟降幅当作 GPU 小时降幅。每百万监督词 41.38 对 41.54 分钟，双卡前向与复用部分抵消额外计算。

![原文 SSD Figure 4](assets/ssd-fig4.png)

**原文 Figure 4（第 6 页，v2）。** 横轴累计监督词，纵轴测试准确率，阴影是三训练种子样本标准差。离线对照取 SFT/FKL 中较强者，纯在线对照为 SDFT。三任务按作者取点省 48%、38%、69%，Company Memo 没达到在线最高分，取自身最高点且低约 1.35 点。[原图](https://arxiv.org/pdf/2611.12016v2#page=6)

![原文 SSD Tables 1–2](assets/ssd-tables.png)

**原文 Tables 1–2（第 7 页，v2）。** 按规模读 Science Q&A 的准确率和监督词数，14B 仅一次运行。7B 遗忘实验一般能力均值损失由在线 −4.47 降至 −1.38，Science Q&A 由 71.0 升到 73.5。原论文 Figure 7 扫阈比较准确率和词量，Figure 6 观察介入率自降，两者不能证明所有任务阈值都可迁移。复现要记录教师所读材料、训练和验证问题去重、双卡通信与缓存内存，并分开报墙钟和卡时。作者仓核对到配对采样、阈值切换、训练入口和复现实验配置，代码未重跑。[原表](https://arxiv.org/pdf/2611.12016v2#page=7) · [阈值与介入](https://arxiv.org/pdf/2611.12016v2#page=9)

<a name="paper-recur"></a>
## 3. 跨词循环｜用上一词的高层状态帮小模型吸收教师信息

**来源。** [Bridging Teacher-Student Capability Gaps with Recurrent Computation](https://arxiv.org/abs/2611.28603)，v1 11 月 21 日 06:28 UTC 提交，按公告时刻表及当日记录首发为 11 月 24 日。公开了训练、数据和架构细节，未定位作者完整代码。[v1 PDF](https://arxiv.org/pdf/2611.28603v1)

### 学生结构与训练

固定小学生参数不代表只有一种计算流程。Loop K 将全部层权重共享执行 $`K`$ 遍，并分别存各遍 KV；跨词循环把上个词已经算出的最终高层状态送到下个词，每个外显 token 仍一次骨干前向。原文 §3.1 与附录 A 用文字和式子描述结构，没有独立的原架构图；下面保留原实验图。

令 $`m_{t-1}`$ 是词位 $`t-1`$ 的最终隐状态，首词的输入记忆 $`m_0=0`$。$`x_i`$ 是第 $`i`$ 层流入的残差，先注入 $`x_i+\gamma_i m_{t-1}`$，$`\gamma_i`$ 可学习；另有两路线性投影产生反馈 key、value。局部的 $`k_i,v_i`$ 由当前输入得到。

```math
\begin{aligned}
 k_i^{\rm fb}&=W_i^k m_{t-1},& v_i^{\rm fb}&=W_i^v m_{t-1},\\
 [g_{\rm loc},g_{\rm fb}]&=2\sigma(G_i\,\mathrm{norm}(x_i)),\\
 k_i'&=g_{\rm loc}k_i+g_{\rm fb}k_i^{\rm fb},&
 v_i'&=g_{\rm loc}v_i+g_{\rm fb}v_i^{\rm fb}.
\end{aligned}
```

$`W_i^k,W_i^v`$ 将反馈状态变到各头可加的维度，$`G_i`$ 输出门的 logits，$`\sigma`$ 是 sigmoid，每个头的两门独立。两门无需和为 1；例如两 logits 为 0 时均为 1。三遍共享参数的并行训练首遍不给反馈，后两遍用上一次输出整体右移一词的隐状态，梯度跨遍传播，CE 用各遍而 KD 用最后一遍。推理保存真实上一词状态，普通 KV 数量与同骨干、同长度的基准相同，另需小状态。

设 $`y`$ 是标准答案词、$`c`$ 是参考解前缀，$`\hat c`$ 是学生自己采的答案前缀。$`p_T,p_S`$ 是教师及学生的温度 1 全词表预测。每个离线与在线步骤均带实际数据交叉熵 $`L_{\rm CE}=\mathbb E[-\log p_S(y\mid c)]`$。

```math
\begin{aligned}
L_{\rm TF}&=\tfrac12 L_{\rm CE}+
          \tfrac12\mathbb E_{c}\sum_v p_T(v\mid c)\log\frac{p_T(v\mid c)}{p_S(v\mid c)},\\
L_{\rm OP}&=\tfrac12 L_{\rm CE}+
          \tfrac12\mathbb E_{\hat c}\sum_v p_S(v\mid\hat c)\log\frac{p_S(v\mid\hat c)}{p_T(v\mid\hat c)}.
\end{aligned}
```

前一式的 KL 加权的是教师，后一式的 KL 加权的是学生。固定前缀时，反向 KL 对参数的导数为 $`\sum_v\nabla p_S(v)\log(p_S(v)/p_T(v))`$，因为 $`\sum_v\nabla p_S(v)=0`$。训练在这些已采前缀上计算全分布散度，采样停止梯度。OPD 步只消费当前批一次，再与 TF-KD 步等量轮换。没有强化学习的额外任务回报。

**本文算例。** 若局部 value 为 2，反馈 value 为 4，两门取 0.8 与 0.3，新值是 $`0.8(2)+0.3(4)=2.8`$。两门和大于 1 并不出错。再设参考答案上 CE 为 0.8、学生前缀的反向 KL 为 0.4，则在线步合成损失 0.6。学生写错的 sampled 词没有被 CE 当作正确标签。

### 配方、实验和限制

```text
从原始小模型、Loop K 或带反馈投影的学生初始化
教师冻结，偶数步在参考解前缀算 CE 和前向 KL
奇数步学生即时采数学解，算反向 KL，另在参考解上算 CE
跨词反馈训练三遍共享参数，推理按真上一词状态单遍滚动
用无教师但同结构的 CE 组分离架构收益和蒸馏增益
```

从头实验用 FineWeb-Edu 做 12 层约 0.43B 学生和 0.8–3.9B 教师；目标数学后训练用 OpenMathInstruct-2。在已有模型改造实验，学生 Qwen2.5-0.5B、教师 1.5/3/7B，4,384 步、约 2.3B token 一轮，在线步 512 条解、截到 512 词。反馈投影零初始化、输入用单位 RMS 状态，AdamW 新投影 $`10^{-4}`$、骨干 $`2\times10^{-5}`$。8 张 H100 上 Loop3/循环每步用时约为常规模型的 1.7/2.3 倍。另一个从头模型测解码延迟中，跨词循环是约 1.1 倍、Loop3 是 2.9 倍，不能用后者推算在线预填充或改造的训练时间。

![原文 Recurrent Figure 3](assets/recur-fig3.png)

**原文 Figure 3（第 8 页）。** 左端未标教师的点是各结构独立无教师 CE。预训练 0.5B 改造后在 7B 老师下，GSM8K/MATH500 的普通、Loop3、循环分别 53.7/37.6、55.2/39.4、57.5/41.6；无教师时循环已有 53.7/39.6。固定 3B 老师时，循环对自身无教师组增加 2.8/1.6 点，普通组增加 2.9/2.4 点，故最终分高不等于所有 OPD 增益更大。[原图](https://arxiv.org/pdf/2611.28603v1#page=8)

![原文 Recurrent Figure 2](assets/recur-fig2.png)

**原文 Figure 2（第 6 页）。** 另一个从头预训练起点实验，横轴类别为老师参数量，四面板分别对应两个测试集和两种蒸馏。3.9B 老师的 OPD 配方，循环 47.2/34.2，普通 36.5/28.2；OPD 在该文包含交替 TF-KD。基座小、任务窄、未覆盖匹配 GPU 小时或多种子显著性；复现要分别控制 token 预算与总训练计算、按模型做无教师对照并独立计 prefill。[原图](https://arxiv.org/pdf/2611.28603v1#page=6)

<a name="paper-cast"></a>
## 4. DistillCast｜训练时用未来观测做老师，学习逐步候选偏好

**来源。** [DistillCast: On-Policy Preference Optimization via Self-Distillation for Precipitation Nowcasting](https://arxiv.org/abs/2612.05292)，12 月 4 日 cs.AI 新投稿，v1 提交于 12 月 3 日 09:07 UTC。未核实开源实现，正文引用的实验附录未随本次 9 页 PDF 提供。[v1 PDF](https://arxiv.org/pdf/2612.05292v1)

### 在线候选与教师校正

天气降水临近预报要同时保持整条雨带和局部强降水。固定偏好库无法覆盖更新后的策略。令 $`x`$ 为预测前雷达序列，$`y`$ 为训练时已知的未来真值，$`y_{t+1}`$ 为模型自身去噪途中状态。$`p_\theta`$ 是下一反向步的条件转移。每步从学生抽 $`N`$ 个候选 $`y_t^i`$，$`t`$ 越大越接近噪声。$`\bar\alpha_t=\prod_{s=1}^t(1-\beta_s)`$ 是累计信号保留比例，$`\beta_s`$ 是噪声日程，$`\epsilon_\theta`$ 为噪声预测。

![原文 DistillCast Figure 2](assets/cast-fig2.png)

**原文 Figure 2（第 3 页）。** 学生状态先产生原候选，老师用真值误差梯度向更合理的方向改候选。原候选推进真实训练轨迹，原候选和改后候选共同排名，再用最高最低这对训练。[原图](https://arxiv.org/pdf/2612.05292v1#page=3)

```math
\begin{aligned}
y_t^i&\sim p_\theta(\cdot\mid y_{t+1},t,x),\\
\widehat y_{0,t}^i&=\frac{y_t^i-\sqrt{1-\bar\alpha_t}\epsilon_\theta(y_t^i,t,x)}
                         {\sqrt{\bar\alpha_t}},\\
\widetilde y_t^i&=y_t^i-\zeta\nabla_{y_t^i}\|\widehat y_{0,t}^i-y\|_2^2.
\end{aligned}
```

从高斯加噪关系代数重排可得到干净估计 $`\widehat y_0`$。教师此处没有独立网络，而是利用参数冻结于打分时点的学生、真值及一步状态梯度。$`\zeta`$ 为修正步长；误差的状态梯度是 $`2J_{\widehat y}^\top(\widehat y-y)`$，$`J_{\widehat y}`$ 是干净估计对当前状态的雅可比。小步一阶减少该平方误差，大步可能越出可学范围。实现时要用与底座训练一致的噪声调度，不能混用信号保留系数和其平方根。

### 排名奖励与偏好损失

早期评分 $`r_g^i=\cos(\widehat y_{0,t}^i,y)`$ 看预报和观测的空间形状。$`M=\mathbf1[y>\tau_{\rm ext}]`$ 只挑观测强降水处；局部分数 $`r_l^i=1-\mathrm{LPIPS}(M\odot\widehat y_{0,t}^i,M\odot y)`$，$`\tau_{\rm ext}`$ 为阈值、$`\odot`$ 是逐位置乘，LPIPS 是特征距离。$`\bar r_j^i`$ 是把候选池内的每种评分 min-max 到 0–1 后的值，$`v_j`$ 是该指标在候选池的归一化分数方差。$`\lambda`$ 控制指标区分度的影响。

```math
\begin{aligned}
s_t&=(T-t)/T,\quad \pi_l=s_t,\quad \pi_g=1-s_t,\\
w_j&=\frac{\pi_j e^{\lambda v_j}}{\sum_{k\in\{g,l\}}\pi_k e^{\lambda v_k}},\quad
r_i=\sum_{j\in\{g,l\}}w_j\bar r_j^i,\\
L&=-\mathbb E\log\sigma\!\left(\beta_{\rm DPO}
            [\ell(y_t^w)-\ell(y_t^l)]\right),\\
\ell(z)&=\log p_\theta(z\mid y_{t+1},t,x)-\log p_{\rm ref}(z\mid y_{t+1},t,x).
\end{aligned}
```

$`T`$ 是扩散时间总刻度，$`g,l`$ 代表全局和局部，$`w,l`$ 上标在偏好对代表胜负。$`\pi_j`$ 初期偏全局，$`w_j`$ 结合当步区分度并归一。$`p_{\rm ref}`$ 是冻结预训练参考，$`\beta_{\rm DPO}`$ 是对数比差尺度，$`\sigma`$ 为 sigmoid。化简可见 DPO 推高当前策略相对参考对赢家的 log-density 提升与输家提升之差；并非把每个老师候选当真值回归。分数是比较用奖励，不直接做策略梯度回报。

**本文算例。** 设 $`s_t=0.25`$，全局、局部分数方差 0.1 和 0.2、$`\lambda=2`$，则未归一权约 0.916 和 0.373，归一后约 0.711 和 0.289。若胜负相对参考的差为 0.4 且 $`\beta_{\rm DPO}=1`$，损失约 $`-\log\sigma(0.4)=0.513`$；交换标签得到 0.913。

### 训练评估与复现

```text
从训练雷达片段拆出历史序列和未来真值
学生沿当前反向轨迹取样，每步保留一个原候选继续
从每个候选计算干净估计，对真值误差求状态梯度后生成改进候选
对混合池按全局与局部指标打分，取最优和最差
按冻结参考的条件密度比训练；部署仅用历史雷达和学生
```

用 MeteoNet、SEVIR、HKO-7，模型为潜空间 CasCast/SynWeather 及像素 DiffCast/SynCastbase。正文预训练 4×140GB H200、100K 步、batch 16、AdamW 从 $`5\times10^{-4}`$ 调至 $`10^{-5}`$。在线 DDIM 20 个时点、随机度 $`\eta=1`$、每步 10 个原候选，潜空间只在 $`t\le900`$、像素在 $`t\le600`$ 排名。各模型参数规模、完整在线 GPU 小时和详细分割未核实。CSI 为 $`\mathrm{TP}/(\mathrm{TP}+\mathrm{FN}+\mathrm{FP})`$，分别是真报、漏报和误报事件数，值越大越好。

![原文 DistillCast Table 1](assets/cast-table1.png)

**原文 Table 1（第 4 页）。** MeteoNet、同底座分别比较基础模型、SynCast 和 DistillCast。CasCast 的 CSI-Avg 0.278→0.306，SynCast 为 0.288。论文标题性 183% 为最高阈值的 P16 池化 CSI 在 0.030→0.085 上换算，绝对增加 0.055，不代表总体预报误差跌 183%。[原表](https://arxiv.org/pdf/2612.05292v1#page=4)

![原文 DistillCast Tables 3–4](assets/cast-abl.png)

![原文 DistillCast Figure 4](assets/cast-fig4.png)

**原文 Tables 3–4 与 Figure 4（第 7 页）。** CasCast 修正步长 0/100/1000 的 CSI-Avg 0.280/0.306/0.282；太强修正不稳定。各数据集分别读全局、逐步加入局部与方差权后强降水 CSI。原 Figure 4 对比在线持续改善与固定偏好峰值后回落。结论受雷达区域、阈值和联合事件频率制约；要复现应对齐数据切分、池化和干净估计空间，并核对同一随机性下候选条件密度。[原图与消融](https://arxiv.org/pdf/2612.05292v1#page=7)

<a name="paper-sat"></a>
## 5. SaT｜用数值方程在学生访问的状态上提供纠正

**来源。** [Solver-as-Teacher: Solver-Guided On-Policy Post-Training Framework for PDE Foundation Models](https://arxiv.org/abs/2611.37497)，11 月 30 日在 cs.LG 公告，v1 提交于 11 月 27 日 14:10 UTC。作者发布训练、数据下载和推理入口，核对到示例与两种梯度模式，未重跑训练。[v1 PDF](https://arxiv.org/pdf/2611.37497v1) · [发布代码](https://github.com/tum-pbs/Solver-as-Teacher/tree/6aa6d73d35a66da74034839460e76b0acc80fa7a)

### 在同一当前状态比较接下来发生什么

真实 PDE 轨迹是从初态按方程演化得到的。神经学生连续推理时若已偏离真实轨迹，直接把真实轨迹的下一帧当目标，会同时要求纠正历史误差和预测新一步。SaT 的老师是数值求解器，直接从学生已经走到的状态开始演化，再将两条未来分支按时间对齐。它是确定性连续状态版 OPD，不需要语言 token 概率。

![原文 SaT Figure 1](assets/sat-fig1.png)

**原文 Figure 1（第 4 页）。** 左侧深色为学生自身轨迹，老师从每一个灰色位置向前分叉。中部把分叉纠正和可选参考轨迹锚相混合，右侧对照逐分支与逐深度的批量求解。原图为管线结构，不表示真实场误差。[原图](https://arxiv.org/pdf/2611.37497v1#page=4)

$`u(t)`$ 是空间域 $`\Omega`$ 上的场，满足 $`\partial_t u=F(u,\nabla u,\nabla^2 u,\ldots;\mu)`$，$`F`$ 是算子，$`\mu`$ 是 PDE 参数。学生 $`G_\theta`$ 从场预测下个宏时间步，$`\widehat u_{k+1}=G_\theta(\widehat u_k)`$。$`S^j(\widehat u_k)`$ 是把数值步进器 $`S`$ 从同一状态连续用 $`j`$ 次，教师支路无梯度。$`K`$ 为训练轨迹长，$`m_k=\min(m_{\max},K-k)`$ 防止分支越过可对齐时点。

```math
\begin{aligned}
W_d&=\sum_{k=0}^{K-1}\sum_{j=1}^{m_k}\gamma^k\lambda^{j-1},&
W_a&=\sum_{k=0}^{K-1}\gamma^k,\\
L_d&=\frac{1}{W_d}\sum_{k=0}^{K-1}\sum_{j=1}^{m_k}
 \gamma^k\lambda^{j-1}\ell(\widehat u_{k+j},S^j(\widehat u_k)),\\
L_a&=\frac{1}{W_a}\sum_{k=0}^{K-1}\gamma^k
 \ell(\widehat u_{k+1},u_{k+1}^{\rm ref}),\\
L&=(1-\alpha)L_d+\alpha L_a.
\end{aligned}
```

$`u^{\rm ref}`$ 是另一条从干净初态预计算的参考轨迹，$`\gamma,\lambda`$ 分别按起步时点和分支深度衰减，$`W_d,W_a`$ 把权重归一，$`\alpha`$ 只控制在线纠正与静态参考的相对比例。$`\alpha=0,0.5,1`$ 是 SaT-0、SaT-.5、SaT-1。最后一种改回解算轨迹匹配，仍在训练中展开学生轨迹，区别于只做一步的常规 SFT。

```math
\ell(\widehat u,u_S)=
 \beta_1\|\widehat u-u_S\|_{L^2(\Omega)}^2+
 \beta_2\sum_\xi(1+|\xi|^2)^s
        |\mathcal F(\widehat u)(\xi)-\mathcal F(u_S)(\xi)|^2 .
```

$`u_S`$ 是该对比项所用的教师或参考场，$`\mathcal F`$ 是离散 Fourier 变换，$`\xi`$ 是空间频率，$`s`$ 控制高频误差放大，$`\beta_1,\beta_2`$ 为组合权。正交 Fourier 模式下，空间 $`L^2`$ 差等于未加频率权的频域平方和；再乘 $`(1+|\xi|^2)^s`$ 给高频误差更大代价。主配置以 MSE 1、$`H^1`$ 0.5 加权。无标量奖励。BPTT 通过学生多步链更新，DAgger/detach 对已采状态独立前向，省激活内存，计算及梯度路径不同。

**本文算例。** $`K=3,m_{\max}=2`$，分支长度为 2、2、1，共五个求解步。取 $`\gamma=\lambda=1`$，若各分支场损失 1、2、3、4、5，则 $`L_d=3`$。参考误差为 4、7、4 时 $`L_a=5`$。$`\alpha=0.5`$ 的合成损失为 4。这里简化为标量，只展示同一个未来学生状态可以被不同出发点的分叉共同指导。

### 实现、配方与代价

```text
先用参考轨迹做预训练模型的一步热身
从训练初态用学生展开 K 步并记录状态
对每个已访问状态批量查询求解器未来若干步，停止老师梯度
同时间索引算 L2 与频域 Sobolev，按权重聚合后更新学生
测试从留出的初态仅运行学生 50 步，对照求解轨迹
```

七个 2D/3D 方程与流体任务，二维 APEBench 160×160、三维 Exponax 64×64。每任务 50 条训练轨迹、各 50 步，使用独立随机初态留出。六架构包括 DPOT-Ti、PDE-S、MPP-B、Poseidon-T、P3D-S、MORPH-Ti；学生约 5.2M–115.6M。学习型 OPD 对照用经同任务热身的 PDE-L 518M 或 P3D-L 181M。原文主网格单卡 A100、AdamW $`10^{-3}`$，二维/三维单步热身 80/40 epoch，分支上限 5，$`\gamma=\lambda=0.9`$，每架构与任务做配置选择。KS3D 单卡 SaT-0 约 3.1–5.9 小时，学习型 OPD 学生 18.7–22.0 小时，额外老师准备约 14.5 小时；同样只代表所测设置。

### 原论证与局限

![原文 SaT Table 1](assets/sat-table1.png)

**原文 Table 1（第 7 页）。** 分组读 50 步的 RMSE、Sobolev 和频谱误差，均越低越好。KS3D RMSE 的 SFT/学习型 OPD/SaT-1/SaT-.5/SaT-0 是 2.2190/0.3768/0.2893/0.2211/0.2238。表中散布来自不同主干，不是同一模型训练种子。SaT 在 23/24 主干组合有最低 RMSE 的某一变体，DT3D 的 MORPH-Ti 是学习型 OPD 略胜的例外。[原表](https://arxiv.org/pdf/2611.37497v1#page=7)

![原文 SaT Figure 5](assets/sat-fig5.png)

**原文 Figure 5（第 9 页）。** 每个小面板对应一个物理参数扰动任务，横向比较各方法，纵轴是跨模型平均的零样本 RMSE，越低越好。二维有 PITA、三维无该对照。SaT-0 在七项中都取得最低的跨模型平均 RMSE，但仅覆盖所选扰动范围。论文 §E.3 说用 held-out 轨迹监测并选点，公开代码文档明确区分 validation 与 final test，复现时应记录实际数据文件和选择依据。对于不稳定或超出求解器适用范围的学生状态，还需记录无效目标、步进误差以及与参考网格和分辨率的差异。[原图](https://arxiv.org/pdf/2611.37497v1#page=9) · [代码运行约定](https://github.com/tum-pbs/Solver-as-Teacher/blob/6aa6d73d35a66da74034839460e76b0acc80fa7a/docs/usage.md)

## 补充阅读

- 从学生自己作答、教师沿学生前缀给稠密信号读起。[Thinking Machines Lab 作者博客](https://thinkingmachines.ai/blog/on-policy-distillation/) · [TRL 蒸馏指南](https://huggingface.co/docs/trl/distillation_trainer) · [GKD 原论文](https://arxiv.org/abs/2306.13649)
- 对照前向、反向 KL 的概率权重，再看条件策略密度比如何用于偏好训练。[PyTorch KLDivLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.KLDivLoss.html) · [DPO 原论文](https://arxiv.org/abs/2305.18290) · [DDIM 原论文](https://arxiv.org/abs/2010.02502)
- 了解闭卷知识内化与求解器批处理。[SSD 作者项目](https://ssd-distill.github.io/) · [Exponax 文档](https://fkoehler.site/exponax/) · [SaT 训练示例](https://github.com/tum-pbs/Solver-as-Teacher/tree/main/examples/kolmogorov)
