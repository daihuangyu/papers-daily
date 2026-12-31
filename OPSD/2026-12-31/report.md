# OPD 与 OPSD 精读 · 2026-12-31

## 先读这五篇

**1. ReAscent。** 强化学习进入平台期时，模型仍在学会新题，也会忘掉一部分旧题。作者每轮都让一个从原始权重出发的学生先模仿上一轮模型，再独立做强化学习。前半段保留旧能力，后半段用验证器探索新解法，再把这一轮的模型交给下一轮。[跳到精读](#user-content-1-reascent-recursive-self-improvement-beyond-reinforcement-learning-plateaus)

**2. ReDAPT。** 把现有模型的中间层多跑几遍，模型起初并不知道怎么使用这些额外计算。作者先用示范教它在多次计算中逐步形成答案，再让它写自己的解题过程，用两个冻结教师的分歧补强下一步。论文把层数增加与训练配方的贡献分开比较。[跳到精读](#user-content-2-redapt-recurrent-depth-adaptation-for-large-reasoning-models)

**3. IPD。** 小模型只靠输入提示可以临时变好，部署时却得一直带着长提示。作者把规则、提示和例子留在训练里。老师只修学生失败的题，教师快照和提示改动都先在开发集验证。学生分别从正确修法、自身错误路径和已有成功示例学习，最后用普通提示作答。[跳到精读](#user-content-3-ipd-iterative-prompt-distillation-for-online-domain-adaptation)

**4. MiniCPM 双轨蒸馏。** 作者让两个学生分别学习两种教师。一位把示范学进参数，另一位在打分时临时阅读解题过程。两个学生仍用自己的推理前缀训练。作者再合并两组参数更新，并单独测试多次作答与加速解码，方便区分训练和推理分别带来了什么。[跳到精读](#user-content-4-improving-minicpm5-1b-reasoning-with-dual-track-distillation-tiny-giant-and-mosaic-decode)

**5. NextUpdate。** 蒸馏训练被打断时，一些回答已经评分，一些已经用于更新，直接恢复文件可能漏用或重复使用样本。作者让恢复后的训练端确认每条评分属于哪个模型、前缀和样本位置，再判断可否沿用。论文还比较何时值得换硬件，以及训练能跑起来后要如何验证准确率。[跳到精读](#user-content-5-what-survives-preemption-validating-llm-post-training-recovery-across-accelerators)

检索窗口为北京时间 2026-11-30 00:00 至 2026-12-31 09:15。收录五篇。首发日期取 arXiv 官方分类公告，v1 提交时间另列于清单。已按去版本 arXiv ID、DOI、规范 URL 和标题对照全仓索引与历史清单。教学算例标为「推演」。原文所报实验未独立重训。

<a name="user-content-1-reascent-recursive-self-improvement-beyond-reinforcement-learning-plateaus"></a>

## 1. ReAscent: Recursive Self-Improvement Beyond Reinforcement Learning Plateaus

首发公告 2026-12-29。[arXiv v1](https://arxiv.org/pdf/2612.45062v1) · [论文所用开源训练框架 slime](https://github.com/THUDM/slime)

### 原文机制与公式

作者观察到长时间 GRPO 后正确率停滞时，学习和遗忘仍在同时发生。令 $`E`$ 是固定评测集，$`c_i(x),c_j(x)\in\{0,1\}`$ 是两个检查点对同题的判定。获取率 $`A`$ 和遗忘率 $`F`$ 在全体题目上分别计错变对、对变错。逐题差 $`c_j-c_i`$ 只可能为正一、负一或零，故正确率差就是

```math
p_j-p_i=A-F,\qquad
A=\frac1{|E|}\sum_{x\in E}\mathbf1[c_j(x)>c_i(x)],\qquad
F=\frac1{|E|}\sum_{x\in E}\mathbf1[c_j(x)\lt c_i(x)].
```

固定 $`K`$ 步 RL 后的 $`A-F`$ 是作者定义的学习状态值。以 $`M_0`$ 为起始底座，$`T_0`$ 由第一次 GRPO 产生。第 $`r`$ 轮重新从 $`M_0`$ 初始化，把冻结教师 $`T_{r-1}`$ 的预测蒸馏给学生 $`S_r`$；随后从 $`S_r`$ 独立跑 GRPO 得 $`T_r`$。设 $`h_t=(x,y_{\lt t})`$ 为学生前缀，$`p_\theta`$ 为学生、$`q_{r-1}`$ 为教师，$`w_t`$ 为有效响应位置的权重。

```math
L_{\rm OPD}
=\mathbb E_{x,y\sim p_\theta}\sum_t w_t
 D_{\mathrm{KL}}(p_\theta(\cdot\mid h_t)\|q_{r-1}(\cdot\mid h_t)).
```

实践用采样词估计，负梯度是冻结的对数差 $`\log q_{r-1}(y_t)-\log p_\theta(y_t)`$ 乘学生对数概率梯度。固定前缀求导时，反向 KL 中常数项的贡献是概率梯度之和，等于零。GRPO 再为每题生成 $`G`$ 个回答，给符合格式者 1 分，且正确再加 1，无效格式为 0；以组均值 $`\bar R`$ 和标准差 $`s_R`$ 得 $`A_i=(R_i-\bar R)/(s_R+\delta)`$。$`\delta`$ 防止除零。训练最大化 $`\min(\rho_iA_i,\mathrm{clip}(\rho_i,0.80,1.28)A_i)`$ 的 token 均值；$`\rho_i`$ 是当前概率与抽样旧概率之比。原文一般式的参考 KL 权重和本实验的熵奖励均置零。每代增益由 $`p(S_r)-p(T_{r-1})`$ 加 RL 段的 $`A_r-F_r`$ 得到，跨轮相加时中间教师正确率抵消。

**推演。** 100 道题上教师对 60 题，学生蒸馏后对 59 题。随后新做对 8 题、忘掉 3 题，学生成为对 64 题的下一轮教师。蒸馏损失是一题，独立 RL 净增五题，整轮净增四题。用固定题目逐题对齐才能看到这些变化。

### 训练与原图解读

```text
从同一个底座先用验证器训练教师
每轮重置学生到该底座，让它在线生成并由上一代教师评分
蒸馏后用新优化器和原题集运行独立 GRPO
记录对应题目的得失和训练分，选择下一轮教师
推理时只保留选中的一代模型
```

![ReAscent 原图 2](assets/reascent-fig2.png)

**原图 Figure 2，v1 第 4 页。** 左边冻结教师看学生前缀，让学生回到接近教师的平台分。右边每个上升段代表独立 GRPO 的净收益，阶梯为示意。平台期的基准为直接继续 GRPO。[原图](https://arxiv.org/pdf/2612.45062v1#page=4)

![ReAscent 原表 2 和原图 3](assets/reascent-results.png)

**原表 Table 2 与原图 Figure 3，v1 第 6 页。** 读各子图第零轮方块及后续圆点。圆点是轮内峰值，菱形是各任务最好的轮次。六项的宏均值为首次 GRPO 80.12、Satori 81.88、RLoop 82.18、RISE 81.51、ReAscent 83.32。GSM8K 最好轮并非最后轮，不能用总平均推断任一检查点的部署成绩。原文还比较更新方向与反向／前向 KL 等变体，方向实验支持遗忘率下降，机制因果仍未确立。[原图表](https://arxiv.org/pdf/2612.45062v1#page=6)

Qwen3.5-9B 全参数训练，单节点八张 H200 141GB，两阶段批 32，OPD 每题四轨迹，GRPO 八轨迹，恒定学习率 $`10^{-6}`$，每轮 GRPO 最多 512 步。训练题和判定规则跨代固定，评测覆盖 MathQA、GSM8K、TACO、CommonsenseQA 等六项，单次贪心最长 8,192。未核实专用 ReAscent 公开代码与完整 GPU 小时。复现需对齐每一代的数据、训练步、上下文与检查点选择，多跑几轮的额外算力须单独记账。

<a name="user-content-2-redapt-recurrent-depth-adaptation-for-large-reasoning-models"></a>

## 2. ReDAPT: Recurrent Depth Adaptation for Large Reasoning Models

首发公告 2026-12-29。[arXiv v1](https://arxiv.org/pdf/2612.44397v1) · [作者代码](https://github.com/jet-ai-projects/ReDAPT)

### 原文机制与公式

模型由前段 $`P`$、共享核心 $`F`$、尾段 $`C`$ 组成。$`h=P(x)`$ 为输入的前段输出，$`B_s`$ 是第 $`s`$ 次经过共享核心得到的两组中间块输出。$`W`$ 是核心共享参数，$`\phi_s`$ 是分轮的残差读出参数。原文用可学习读出融合历史，默认三轮，初始空状态 $`B_0`$。

```math
B_s=F(h,B_{s-1};W,\phi_s),\qquad z=C(\mathrm{Read}(h,B_2,B_3)).
```

先在示范前缀上用最终 $`z`$ 的下一词交叉熵训练。共享参数收到各轮使用位置的梯度总和。然后闭环收学生回答，按更新块存储前缀与教师目标。$`b`$ 是产生该样本时的学生概率，$`T^+,T^-`$ 分别为增强教师与对应参考。$`r(v)=\log T^+(v)-\log T^-(v)`$，取学生最可能的 16 个词为 $`K`$，其余合成尾桶 $`\bot`$，集合记 $`\mathcal A`$。教师比值不外推尾桶，令 $`r(\bot)=0`$。

```math
q(v)=\frac{b(v)\exp(r(v)/\alpha)}{\sum_{u\in\mathcal A} b(u)\exp(r(u)/\alpha)},\qquad
L=\alpha^2m_b\sum_{v\in\mathcal A}b(v)\bigl(\log p_\theta(v)-\log q(v)\bigr)^2 .
```

$`\alpha=2`$ 控制目标偏移，$`m_b=\sum_{v\in K}b(v)`$ 降低尾桶占比很大位置的权重。最大化目标期望教师差并扣 $`\alpha D_{\mathrm{KL}}(q\|b)`$ 时，对各 $`q(v)`$ 求导再归一即可得到指数倾斜，此处为目标的推演。论文实际用加权平方对数差拟合，非直接用 KL。每项对训练 log 概率的导数正比于该词的对数误差与 $`b(v)`$。全过程无独立结果奖励。

**推演。** 当前学生给两种续写各 0.5，增强教师对第一种相对参考概率翻为四倍，对另一种不变。$`\alpha=2`$ 时第一种未归一权重为 1，第二为 0.5，目标分别为三分之二和三分之一。它是依据两个冻结分布的相对改变，教师自身概率高并不自动等于较大的倾斜。

### 实现、对照与复现

```text
把中间层变成共享的三轮核心，前后层只跑一次
在题解示范上先做 SFT，让三轮接上原有语言能力
每两百步用当前循环模型生成轨迹，两个冻结锚点重打分
固定这些前缀和目标训练一块，下一块刷新
推理保留三次核心计算及分轮 KV 缓存
```

![ReDAPT 原图 2](assets/redapt-fig2.png)

**原图 Figure 2，v1 第 3 页。** 上层箭头表示复用中间层权重；下方左图从已知解答给交叉熵标签，右图先由学生生成，再用锚点改变目标分布。相同训练配方的无循环模型是结构对照。[原图](https://arxiv.org/pdf/2612.44397v1#page=3)

![ReDAPT 原表 1](assets/redapt-table1.png)

**原表 Table 1，v1 第 5 页。** 每个底座先看 Original，再比较同为 SFT＋OPD 的非循环和循环行。相对起点，数学平均 +13.4 个百分点、代码 +19.3，四个 Qwen 多轮工具 +17.1。相对同配方非循环，分别约 +9.1、+6.3、+3.2。多次前向的计算与显存成本仍需另算。[原表](https://arxiv.org/pdf/2612.44397v1#page=5)

![ReDAPT 原表 2 至 5](assets/redapt-table2345.png)

**原表 Tables 2–5，v1 第 7 页。** 先按测试轮数检查 8B 的深度三轮与五轮，读 SFT 消融中只做 OPD 的低分。Table 5 按难度分层，30B-A3B 难题增益约从 7.81 到 14.54 点。末页进一步按轮替换检查点，论文观察后两轮比第一轮更能利用同一 OPD 更新。[原表](https://arxiv.org/pdf/2612.44397v1#page=7)

六底座覆盖 Qwen3-1.7B、4B、8B、30B-A3B、OLMo-3-7B-Think、Ministral-3-8B-Reasoning。SFT 两个 epoch，单 epoch 96,000 序列，来源 Logics-STEM、TESSY-Code-80K 与成功工具轨迹；GB300 8 或 16 卡。OPD 每块 3,200 题各四条，数学 400、代码 200 步，四个 Qwen 再用 EnvFactory 做 200 步，多域锚点按附录 B.3 配置。公开代码已核对入口，未核实整套训练开销。结论限于固定循环与这些锚点，复现需记录真实前向数和等生成预算下的准确率。


<a name="user-content-3-ipd-iterative-prompt-distillation-for-online-domain-adaptation"></a>

## 3. IPD: Iterative-Prompt Distillation for Online Domain Adaptation

Yuhang Wu，首发公告 2026-12-08。[arXiv v1](https://arxiv.org/pdf/2612.10844v1)

### 原文机制与公式

IPD 维护提示状态 $`P_t=(R_t,H_t,E_t)`$。$`R_t`$ 是最多六条的共享规则，$`H_t`$ 为各任务一条提示，$`E_t`$ 为每任务两个已验证样本。学生用默认提示。定期用开发集先评估当前学生，达到历史最高才更新教师快照 $`\phi_t`$，再锁定教师测试新提示，准确率不降低才接受。纠错率连续偏低可提前触发，平时每十步或初始化更新。教师只在学生生成错误时贪心补答，用验证器确认正确才纳入纠错集合。

令 $`A_t`$ 为学生正确集合，$`V_t`$ 为学生错误、引导教师答对的配对。$`y_S,y_T`$ 为学生与老师生成的答案，$`p_\theta`$、$`q_t`$、$`p_0`$ 分别是学生、冻结引导教师和无引导底座。$`D(a\|b;y)`$ 是对 $`y`$ 的每个答案前缀做 $`\sum_v a(v)\log(a(v)/b(v))`$ 再按有效长度平均。同一前缀下模型可使用不同上下文。

```math
\begin{aligned}
L={}&\mathbb E_{V_t}D(q_t\|p_\theta;y_T)\\
 &+\lambda\mathbb E_{V_t}D(p_\theta\|q_t;y_S)
 +\beta\mathbb E_{A_t}D(p_\theta\|p_0;y_S).
\end{aligned}
```

前向项展开后只剩老师软标签加权的交叉熵，反向项依学生当前分布对原错误轨迹上的选词施加修正。$`\lambda=0.25`$，$`\beta=0.04`$。最后项只在学生已答对时将它锚向底座，参数仅通过学生 LoRA 更新。没有过验纠错对时跳过更新。验证器二值量用于筛选、教师刷新和提示验证，GRPO 对照才把它直接当策略奖励。

**推演。** 同题学生误答而老师答对，若同一位置老师两词概率是 $`(0.8,0.2)`$、学生是 $`(0.5,0.5)`$，前向 KL 约 0.193 nats，反向约 0.223。假设这两支在简化例子里共享此一位置，它们加权成约 $`0.193+0.25\times0.223=0.249`$。实际前向项和反向项可能来自两条不同答案，进入损失的前缀不能互换。

### 实现、实验与复现

```text
用默认提示贪心热启动，收正确样例及错误缓冲
到刷新点先验证学生快照，再评估提示编辑
每题让学生采一条，错误题才让锁定的教师补一条
只接受验证成功的纠错，保留正确学生轨迹作底座锚定
计算三项 KL 更新 LoRA，部署丢弃提示状态和纠错教师
```

![IPD 原图 2](assets/ipd-fig2.png)

**原图 Figure 2，v1 第 3 页。** 左半图先验证教师快照再验证提示，右半图按学生正确、老师纠错成功分流，并标出不同方向的 KL。它是训练图，部署只带普通提示。[原图](https://arxiv.org/pdf/2612.10844v1#page=3)

![IPD 原表 1](assets/ipd-table1.png)

**原表 Table 1，v1 第 6 页。** 0.6B 十个留出目标上默认 37.17，MetaSPO 43.45，GEPA 48.12，匹配步数的 GRPO 48.16，DeepSeek 作提示编辑器的 IPD 49.30。各分数为任务评测，表中医疗列是题库结果。黑盒基线在评测时带学到的提示，IPD 与 GRPO 用默认提示。末列为三域训练分钟。[原表](https://arxiv.org/pdf/2612.10844v1#page=6)

![IPD 原图 3](assets/ipd-fig3.png)

**原图 Figure 3，v1 第 7 页。** 左图横轴为总分钟，右图为每步生成数。比较 GRPO 18.1 分钟和 IPD 9.0 分钟，同时观察不同提示编辑器的差异。附录 B 的三种子统计与主表协议有别。CrossNER 另做 20／40／60 步与每任务 2／4／8 例消融，增加容量或更新步不保证提高实体 F1。[原图](https://arxiv.org/pdf/2612.10844v1#page=7)

每域四个源任务，各 50 标注题，目标任务与源分开，平衡开发集 16，步批 16。底座 Qwen3-0.6B、Qwen3.5-4B、9B，LoRA 秩 16，以四张 A800 80GB 节点评测。图中时间受提示编辑服务和验证开销影响，未给整套 GPU 小时或 API 账单。未核实作者专用代码。复现时需固定失败触发、教师错误过滤和开发集切分；标签验证器质量与跨域泛化仍是限制。

<a name="user-content-4-improving-minicpm5-1b-reasoning-with-dual-track-distillation-tiny-giant-and-mosaic-decode"></a>

## 4. Improving MiniCPM5-1B Reasoning with Dual-Track Distillation, Tiny Giant, and Mosaic Decode

Haofeng Guo，首发公告 2026-12-22。[arXiv v1](https://arxiv.org/pdf/2612.33985v1) · [作者推理解码代码](https://github.com/xiaodev0-star/Mosaic-Decode)

### 原文机制与公式

两条训练轨都从 1.081B 的 MiniCPM5-1B 初始化学生。Claude 轨先用离线解题示范训练教师 LoRA，再冻结该教师。HanReason 轨用被冻结的底座读参考解，免去教师权重训练。在两条轨里，学生自己生成解题前缀，老师都在相同生成步评分。教师见到参考文字时需按生成步对齐教师与学生 logits，避免绝对位置错一格。

Claude 教师的监督损失为 $`-\sum_t m_t\log p_\phi(u_t\mid u_{\lt t})/\sum_t m_t`$。$`u_t`$ 是参考推理词，$`m_t`$ 只标推理正文，排除格式和终答。蒸馏时以 $`S_i,T_i`$ 表示位置 $`i`$ 的学生概率和冻结教师概率，$`N`$ 是整批全部有效推理位置，$`d_i(v)=\log S_i(v)-\log T_i(v)`$。定义局部 KL $`K_i`$ 和学生 logit $`z_i(v)`$。

```math
K_i=\sum_v S_i(v)d_i(v),\quad L=\frac1N\sum_i K_i,\quad
\frac{\partial L}{\partial z_i(v)}=\frac{S_i(v)}{N}\bigl(d_i(v)-K_i\bigr).
```

求导用 $`\partial S_i(u)/\partial z_i(v)=S_i(u)(\mathbf1[u=v]-S_i(v))`$，$`d_i`$ 自带的常数导数和为零。较长回答有效位置多，所以全批按 token 平均会给它更多总权重。实作每 128 位置投影词表、累积隐状态梯度，用同一 $`N`$ 贯穿微批。没有验证器奖励进入本 OPD 损失。

对第 $`j`$ 轨的低秩更新 $`\Delta W_j=s_jB_j A_j`$，$`s_j`$ 是 LoRA 缩放，$`A_j,B_j`$ 是因子。论文把 Claude 检查点 110 和 HanReason 80 分别按 $`\lambda=0.88`$ 和 $`1-\lambda`$ 加起来。

```math
W^*=W_0+[\lambda s_1B_1,\,(1-\lambda)s_2B_2]
\begin{bmatrix} A_1\\ A_2\end{bmatrix}.
```

分块矩阵相乘刚好得到两项加权更新，避免分别平均因子时出现交叉项，秩上界至多 32。**推演。** 若单个坐标的两个更新分别是 0.4 和 −0.2，融合后的变化为 $`0.88\times0.4+0.12\times(-0.2)=0.328`$。权重空间插值并不等价于对输出概率做同样加权。

### 实作、图表与复现

```text
分别训练离线轨教师或装入参考解上下文，锁定教师
各学生每步在线采十六条推理，沿相同步给词表打分
按全批有效位置数归一反向 KL，块式反向并更新 LoRA
用选定检查点相加权重，BF16 落盘
独立测融合单次生成与推理控制器，分开记准确率和吞吐
```

![MiniCPM 原图 1](assets/minicpm-fig1.png)

**原图 Figure 1，v1 第 1 页。** 左侧两轨在权重合并汇合；中间和右侧含额外推理控制和不同解码配置的数字。右侧 RTX 4060 Laptop 峰值 319.79 与原底座 49.53 tokens/s 所用生成条件不同，不能视为严格配平加速。Tiny Giant 用自然结束、可核查证据和角色权重累计投票，代价是比 SiftSC 用约 1.70 倍思考 token。[原图](https://arxiv.org/pdf/2612.33985v1#page=1)

![MiniCPM 原图 2](assets/minicpm-fig2.png)

**原图 Figure 2，v1 第 3 页。** 顶端是训练过的教师，第二行是在上下文里放参考过程的教师，均给学生自己走过的路径评分。底部比较两轨 checkpoint、88／12 合并和部署权重。固定单次解码的 Table 2 中，底座 143／588（24.32%），Claude 178／588（30.27%），HanReason 138／588，融合 179／588（30.44%）。融合相对 Claude 只多一题。[原图](https://arxiv.org/pdf/2612.33985v1#page=3)

![MiniCPM 原表 2](assets/minicpm-table2.png)

**原表 Table 2，v1 第 3 页。** 先看正确题数，再看平均思考 token。融合较底座减少约 246 个 token，较 Claude 单轨增加约 106 个 token。两项都应随正确率一起报告。[原表](https://arxiv.org/pdf/2612.33985v1#page=3)

![MiniCPM 原图 4](assets/minicpm-fig4.png)

![MiniCPM 原图 5](assets/minicpm-fig5.png)

**原图 Figures 4–5，v1 第 5 页。** 图 4 按学科比较基础模型与融合分数，图 5 显示在同长度阈值内有多少题结束。低于 512 token 的比例由 5.6% 到 38.4%。把 1,024 附近的跳变和其他长度一起读，能区分提前自然结束与预算截断。两轨、融合和有无控制器是不同层次的消融。[原图](https://arxiv.org/pdf/2612.33985v1#page=5)

Claude 和 HanReason 分别 6,224／6,384 训练题，按规范化题目聚类拆分，HanReason 从 42 域采样并做结构去重。两轨秩 16、缩放 32、389／399 步；附录 B 单步累计时间 9.73／12.71 小时，排除教师预训练、加载存档和评估，峰值已分配约 10 GiB。项目公开权重与解码目录，未由作者链接核实完整训练实现。588 道评测题也参与模型选择，单次提升需要独立评测；代码只验证文件可读，未运行。


<a name="user-content-5-what-survives-preemption-validating-llm-post-training-recovery-across-accelerators"></a>

## 5. What Survives Preemption? Validating LLM Post-Training Recovery Across Accelerators

Loki Chen 等，首发公告 2026-12-30。[arXiv v1](https://arxiv.org/pdf/2612.45686v1) · [论文使用的 veRL 版本](https://github.com/verl-project/verl/releases/tag/v0.9.1)

### 原文机制与公式

下一次 OPD 更新需要三类记录：学生在何种策略及题目实例上生成了哪些 token，哪一位教师在何种前缀上给了分数，哪些样本已被优化器消耗。把相同文本当作相同采样实例，可能把一个位置重复训练，同时漏掉另一个。NextUpdate 把上述记录与持久训练状态一起保存。新设备会验证优化器步、下一批题的实例身份、前缀和教师分，以及路线的质量证据。来自同样会话、仍未消费且身份一致的已评分样本可直接用；给定学生前缀仍可合法重评分，必要时回到已知边界。

正文未据此更改 OPD 的任务奖励或蒸馏目标。论文的系统公式关注恢复是否可用、完成某步要等多久。把 $`j`$ 记为任务、$`c`$ 为中断点、$`t`$ 为决策时间、$`d`$ 为设备池、$`a`$ 为恢复动作，$`P_t`$ 表示状态、消费身份、适用质量三条件成立。$`m`$ 是共同计时终点（比如持久提交更新 24），$`p=(d,a)`$ 是路径，$`\widehat W_t`$ 为获配等待，$`\widehat K_t`$ 为获配后余下加载、复用或重算、训练的耗时。原文恢复集合和完成时间为

```math
\mathcal A_t(j,c)=\{(d,a)\mid P_t(j,c,d,a)\},\qquad
\widehat T_t(p;m)=\widehat W_t(d)+\widehat K_t(p;m).
```

把替代设备和原设备的时间相减，较慢设备要靠提早获配补足自身启动和训练的差距。若原设备为 $`h`$，移动条件是 $`\widehat W_t(h)-\widehat W_t(d)>\widehat K_t(p_d;m)-\widehat K_t(p_h;m)`$。另用热态吞吐比 $`G_w(g)/G_w(h)\ge1`$ 选择满足任务速率的最小设备组 $`g`$，其中 $`w`$ 为工作负载。吞吐达标后仍要将冷启动时间计入 $`\widehat K_t`$。质量测试将同种子同训练步的恢复准确率和不间断 H100 对照求差，对预注册非劣界进行比较，任务计时和准确率分别验证。

**推演。** 中断时 256 条已打分，其中 128 条已训练。身份核对通过后，下一步复用剩余 128 条。若替代设备解封后比原设备多耗 125 秒，提早 240 秒能省 115 秒，若只提早 80 秒则原设备预计快 45 秒。这组时间差是原文实例的算术复算，模型是否能继续学还取决于规定的准确率验证。

### 实作、图表与复现

```text
只从已确认持久化的优化器断点恢复，读入未消费样本记录
按题实例、模型、前缀和教师分匹配下一次训练请求
复用可核对的目标，必要时重评分或从更早的已知边界重启
比较同一训练步的等待加恢复耗时，选择可用设备
提交更新后核对准确率界，并记录实际消费了哪些实例
```

![NextUpdate 原图 2](assets/next-fig2.png)

**原图 Figure 2，v1 第 3 页。** 三列工作类型提示每种断点要保存哪些状态。OPD 最下面分清已消费和待消费评分。实际 MI350X 到 H100 移交在新设备首步读入 128 个旧评分，审计对齐目标摘要并记录零次重打分。运行对齐本身没有提供该路线的精度保证。[原图](https://arxiv.org/pdf/2612.45686v1#page=3)

![NextUpdate 原图 3](assets/next-fig3.png)

**原图 Figure 3，v1 第 5 页。** 控制器中的验证器先给出可用路径，调度器再看设备报价。实线传 checkpoint，虚线传调度及控制消息。对照包括只看速度／断点时间的策略，以及重新生成待处理样本；实际恢复仍在消费时复查身份。[原图](https://arxiv.org/pdf/2612.45686v1#page=5)

![NextUpdate 原表 5 和原图 5](assets/next-results.png)

**原表 Table 5 与原图 Figure 5，v1 第 9 页。** 原始质量协议中 OPD 各路线未判通过；随后单独预注册、到第 80 步的双向 H100–MTIA 六个谱系达到 −1.5 个百分点界限。对比横轴差值、置信区间及预注册标线，并留意 MI350X 完成训练却因模板状态分歧无法评分。同种子 H100 veRL 对照也没建立继续学习；这与目标记录恢复成功是不同的证据。附录对比只检查文件摘要的控制，另报告检测误拒和设备随机流盲点。[原图表](https://arxiv.org/pdf/2612.45686v1#page=9)

OPD 实验用 GSM8K、0.6B 学生和 1.7B 或 8B 教师，原生与 veRL 恢复；35B 是论文其他后训练任务，不应计作 OPD 规模。硬件涵盖 H100、MI350X、MTIA 等，原文给中断到更新 24 的墙钟、检查点搬运及不同设备开销，未找到完整 OPD GPU 小时或成本。没有找到 NextUpdate 专用公开源码。复现要固定恢复路线、检查点、任务阈值和身份记录，同时报告无效样本和未评分谱系。

## 基础资料

- 用分类模型练习温度、软标签和 KL，再对照固定轨迹与学生在线轨迹的区别。[PyTorch 蒸馏教程](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html) · [Hugging Face OPD 入门](https://huggingface.co/learn/training-agents-course/en/unit3/off-policy-vs-on-policy)
- 查看生成和训练分离时的实现选项，以及如何写出按 token 计算的优势。[TRL 蒸馏文档](https://huggingface.co/docs/trl/en/distillation_trainer) · [Thinking Machines Lab 技术博客](https://thinkingmachines.ai/blog/on-policy-distillation/)
- 对照循环层实现和后训练配置，或查看 MiniCPM 推理解码入口。[ReDAPT 作者仓库](https://github.com/jet-ai-projects/ReDAPT) · [Mosaic Decode 作者仓库](https://github.com/xiaodev0-star/Mosaic-Decode)
