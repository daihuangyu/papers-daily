# OPD 与 OPSD 论文精读 · 2026-12-22

## 先读这五篇

**COGENT｜学生进步以后，原先的提示可能就没用了。** 作者专门训练一个写提示的模型，用当前学生拿到提示后能不能解题来评价提示。候选提示先在一批独立的作答中试用，再检查是否直接暴露答案、换个题目还能否奏效。通过检查的线索用来指导学生自己的作答。学生进步后，再让新一轮的表现反过来改变提示生成器。[跳到 COGENT](#user-content-paper-cog)

**OASIS｜用户说出口的要求，常常漏了最重要的顾虑。** 训练时让用户模拟器先写出可能的顾虑，再生成实际发送的消息。同一个助手模型分别看只包含对话的版本和附带顾虑的版本，比较它们如何评价学生已经写出的每个词。学生学会加强那些有助于回应实际需求的措辞和策略，部署时只看真实对话。[跳到 OASIS](#user-content-paper-oasis)

**PhysEvent｜生成视频很逼真，碰到关键时刻却可能不符合物理。** 老师在训练时多看到几帧，例如物体接触、放开或分离的瞬间。学生仍只有第一帧和文字，自己走去噪过程。老师在学生已经走到的位置示范怎样迈下一步。这样，接触帧提供的是纠正学生生成方向的线索，推理时也不用提前知道未来。[跳到 PhysEvent](#user-content-paper-phys)

**CoTAG｜图像模型每试一份草稿，训练都要先把它画出来打分。** 作者先用一批已经渲染的图训练能直接读视觉编码的评分器，用它分别训练美观、文字、构图三个专家。然后让一个学生生成编码，各专家只给自己擅长的题型评分，逐词把几个方向的经验传给学生。[跳到 CoTAG](#user-content-paper-cotag)

**HALO｜边缘设备请云端老师指导，回复到达时学生和题型都可能变了。** 系统先在设备本地答题，只在表现明显下跌时考虑连续请教。每多问一次，都估算老师回复回来时还有多少价值，同时考虑旧任务会丢掉多少能力、预算还剩多少。预计下一次不划算就结束这一轮。[跳到 HALO](#user-content-paper-halo)

本期窗口为北京时间 2026 年 11 月 22 日至 12 月 22 日 09:15，收录 5 篇。首发日期取 arXiv 类别公告日期，清单另存首版投稿时间。全仓按去版本 arXiv ID、DOI、规范 URL 及归一化标题去重。所有算例标为「本文推演」，论文图表来自列出的首版 PDF。

<a name="paper-cog"></a>
<a name="user-content-paper-cog"></a>

## 1. COGENT: Co-Evolving a Privileged Information Generator with Student Feedback for On-Policy Self-Distillation

[首版原文](https://arxiv.org/abs/2612.30374v1) · [原 PDF](https://arxiv.org/pdf/2612.30374v1)。公告 12 月 21 日。原文提到实现细节与 verifier，未找到作者独立训练仓库。

### 问题、结构与数据

提示是一种只在训练时给教师看的特权信息。固定提示可能太粗，也可能把答案透露给教师。作者先用多种提示类型给可学习的生成器冷启动，再交替做两件事。第一件事是让当前学生在不同提示条件下试题，筛选真正帮助解题而且能迁移的提示，训练生成器。第二件事是让冻结教师读经过训练的生成器给出的提示，在学生无提示的 rollout 上做正向 KL。此时学生改善会改变下一轮提示的价值。数学、编程与财务推理分别使用可验证结果，财务题仅作为推理基准。

![COGENT 原论文图 1](assets/cog-fig1.png)

原文图 1 从左到右是多类型提示冷启动、基于学生结果改进提示以及蒸馏。中间阶段的提示用于校准与训练生成器，右边阶段的学生使用仅有问题的输入。底部箭头表示把更新后的学生再送回校准。三种角色从同一基座初始化，教师在整个循环中冻结。

### 公式、推导与训练

原文式 4–7。$`G_\phi`$ 是参数为 $`\phi`$ 的提示生成器，$`x`$ 为问题，$`h`$ 为提示，$`D_{\mathrm{PI}}`$ 是冷启动样本。$`c_h`$ 与 $`n_h`$ 是独立校准集上的解对数和尝试数。使用 Jeffreys 先验 $`\mathrm{Beta}(1/2,1/2)`$，与二项似然相乘，得到两个形状参数分别为 $`c_h+1/2`$ 与 $`n_h-c_h+1/2`$，用后验均值而非直接命中比例。$`\pi_0`$ 是固定基模，$`y^\star`$ 为标准答案，$`\tau`$ 是某条作答，$`\mathrm{DA}`$ 是直接作答模板。

```math
\begin{aligned}
L_{\mathrm{cold}}&=-\mathbb E_{(x,h)\sim D_{\mathrm{PI}}}\log G_\phi(h\mid x),\\
\widehat p(h)&=(c_h+1/2)/(n_h+1),\\
L_1(h)&=\frac{\log\pi_0(y^\star\mid x,h,\mathrm{DA})
                   -\log\pi_0(y^\star\mid x,\mathrm{DA})}{|y^\star|},\\
L_2(h,\tau)&=\frac{\log\pi_0(\tau\mid x,h)-\log\pi_0(\tau\mid x)}{|\tau|}.
\end{aligned}
```

$`L_0`$ 拒绝包含归一化答案的提示。$`L_1`$ 量化提示能否在直接作答模板下抬高金答案概率。$`L_2`$ 量化作答对提示的依赖，分子按自回归链式法则可写成各 token 的 log 概率差之和。$`L_3`$ 对有合格变体的题用变体上的帮助除以原题帮助，并裁到 0–1。没有可验证变体或原帮助非正时按 1 处理。$`g(h)`$ 把硬检查、迁移和两个软衰减相乘，$`\lambda_1=1,\lambda_2=0.35`$。高 $`L_2`$ 也可能出自真正有用的线索。

```math
g(h)=\mathbf 1[L_0\ \mathrm{accepts}]\,
       L_3(h)\exp[-\lambda_1\max(L_1,0)-\lambda_2\max(L_2,0)] .
```

原文式 8–12。$`K`$ 是同一题候选提示数，$`s_t,a_t`$ 是学生第 $`t`$ 个位置的前缀与采样 token，$`\Delta_i`$ 是冻结基模加提示 $`h_i`$ 后该 token 的 log 概率增量，横线代表候选平均。$`c_t`$ 用协方差衡量哪类 token 的置信度增量和提示的解题效果一起升降。保留正协方差并归一到平均 1，均值为零退回均匀。两半校准数据权重的 Spearman 达到 1/3 才使用更细粒度。候选是 token、相邻 20 token 步、单条轨迹，最后回退均匀。

```math
\begin{aligned}
c_t&=\tfrac1K\sum_i(\widehat p_i-\overline p)(\Delta_i-\overline\Delta_t),
&\omega_t&=\frac{\max(c_t,0)}{\mathrm{mean}_{t'}\max(c_{t'},0)},\\
H(h)&=\frac{\sum_{\tau\in T_h}\lambda_\tau V(\tau)+1/2}{n_h+1}
                 -\widehat p(\varnothing),\\
R(x,h)&=g(h)\max(H(h),0)+\min(H(h),0),\\
L_{\mathrm{KD}}&=\mathbb E_{x,\tau\sim\pi_\theta}
       \lambda_\tau\sum_t\kappa_t\,\mathrm{KL}(q_{h^\star}\|\pi_\theta).
\end{aligned}
```

$`T_h`$ 是提示条件下的校准答案，$`V(\tau)`$ 是二元验证结果，$`\lambda_\tau`$ 是归一化轨迹权重，总和为 $`n_h`$，$`H(h)`$ 是带权成功改善，与普通实测成功率有区别。$`R`$ 限制正收益、保留负收益，用组相对策略梯度训练 $`G_\phi`$。$`q_{h^\star}`$ 是看提示的冻结教师下一词分布，$`\pi_\theta`$ 是只看题的学生，$`\kappa_t`$ 按所选粒度加权。KL 在学生的相同前缀上比较全分布，教师停止梯度。本文推演，两提示两次试题分别对 2、1 次，校准均值是 0.833、0.5。若后一提示仅帮助解这题而不能迁移，门为零，正的帮助也不会提高奖励。若某提示让帮助为 −0.2，门为 0 后惩罚仍是 −0.2。

```text
fit a hint generator on diverse prompt-hint pairs
repeat twice: sample candidate hints; calibrate on disjoint rollouts
              audit leakage and select reliable credit granularity
              update the hint generator with group-relative reward
              sample fresh hints and unaided student rollouts
              score those prefixes with the frozen privileged teacher
              update student with weighted forward KL
deploy the student with questions only
```

### 实验、算力与复现

主实验学生、生成器和教师均从 Qwen3-4B-Instruct 开始，学生全参学习率 $`10^{-5}`$，提示生成器 LoRA rank 16。每题通常 8 个提示、每提示 16 个试答。三随机种子，学生 400 更新、36K rollout 对齐。检验集含七个同域基准与两个答案扰动集，扰动题新标答经重跑程序或独立验证。附录 A10 的近似单种子账本列 COGENT 三阶段约 6 A100 小时，另列共享 rollout 池约 20–30 A100 小时与评测约 5 A100 小时。实验设备为 8 张 80GB A100，三阶段成本不可与已复用缓存的单项直接相加比较。

![COGENT 原论文表 2](assets/cog-table2.png)

原文表 2 是九数据集的无提示正确率，贪心解码，逐列比同域。等权平均 Base 56.37%，Fixed-PI-OPSD 58.04%，COGENT 63.82%。与 Fixed-PI 的差 5.78 点，论文的题目配对区间为 4.50–7.00 点。Code Contests 相较 Base 从 21.82 到 35.00。加权平均最后一列按题目数，读法不同。正文没有独立的核心量化曲线，表格为原始定量证据。

![COGENT 原论文表 3](assets/cog-table3.png)

原文表 3 的列为相对基模提升、校准帮助与审计漏率。冻结一次改进后的生成器，同域提升 3.50 点，完整交替训练 7.78 点。直接用原始帮助反复交替时，扰动反而是 −0.30 点。表 4 的累进消融单独隔离了硬 L0，两个软衰减项没有完整独立归因。复现需固定校准集划分、答案解析和 token 上限。依赖可靠 verifier 与可以验证的变题操作，原文也发现严格的分数格式会错拒等价答案。

<a name="paper-oasis"></a>
<a name="user-content-paper-oasis"></a>

## 2. Learning from What Users Do Not Say: Self-Evolving Assistants by Internalizing Latent Thoughts

[首版原文](https://arxiv.org/abs/2612.30186v1) · [原 PDF](https://arxiv.org/pdf/2612.30186v1) · [作者项目页](https://chenjiawei30.github.io/oasis/)。公告 12 月 21 日。可访问项目页和方法示例，未找到作者公开完整训练实现。

### 问题与架构

多轮会话只观察到用户说出的文字，决策还取决于用户未明说的预算、目标或顾虑。OASIS 用训练时的模拟器先预测这些想法，再产出公开消息。冷启动阶段让相同基座拿到潜在想法后生成较优应答，筛出效果好的轨迹，学生从只含对话的输入模仿。后续由学生自己互动再收集轨迹，冻结同一个 SFT 模型，把有想法和无想法两个视图对学生 token 的评价相减。差值只把特权上下文的增减传给学生。

![OASIS 原论文图 2](assets/oasis-fig2.png)

原文图 2 左边是模拟器在每个回合先构造不可见想法、再说一句话，中间是筛选成功对话并作离线 SFT，右侧是在线样本上的同权重双视图。部署路径只有可见对话。训练时的顾虑是模拟和标注条件，实际对话中的用户意图不一定能由文字唯一反推出。

### 公式、推导与训练

$`g`$ 是用户档案或任务目标，$`h_{t-1}`$ 是生成第 $`t`$ 句前已有的历史，$`z_t`$ 是潜在想法，$`u_t`$ 是公开话语，$`p_\phi`$ 为用户模拟器。$`D_U`$ 是有这四项的训练集。联合分布按条件概率乘法拆成两步，最大似然就分别学习「想到什么」与「怎么说出来」。学生可见 $`h_t`$，即加上 $`u_t`$ 的历史。$`y^+`$ 是特权助手产出的冷启动完整答复，前缀为 $`y^+_{\lt n}`$。$`D_{\mathrm{SFT}}`$ 是保留的成功交互中的回合对。分词级损失除以 $`|y^+|`$ 控制单条长回答占比。

```math
\begin{aligned}
p_\phi(z_t,u_t\mid g,h_{t-1})
 &=p_\phi(z_t\mid g,h_{t-1})p_\phi(u_t\mid g,h_{t-1},z_t),\\
L_U&=-\mathbb E_{D_U}\log p_\phi(z_t,u_t\mid g,h_{t-1}),\\
L_{\mathrm{SFT}}&=-\mathbb E_{D_{\mathrm{SFT}}}
       \tfrac1{|y^+|}\sum_n\log\pi_\theta^D(y_n^+\mid h_t,y_{\lt n}^+).
\end{aligned}
```

后训练令 $`\widehat y_t`$ 是学生本轮采样，$`\pi_{\mathrm{ref}}`$ 是冻结 SFT 权重，$`\ell^D_{t,n}`$ 是读可见历史和相同前缀时该 token 的 log 概率，$`\ell^P_{t,n}`$ 再给特权历史 $`z_{\le t}`$。$`m_{t,n}`$ 标记有有效想法，$`N_{\mathrm{valid}}`$ 是有效 token 数，$`N`$ 是总数，$`\ell_{\theta,t,n}`$ 是当前学生 log 概率。$`\mathrm{sg}`$ 不求导，$`\beta`$ 是 KL 稳定权重。

```math
\begin{aligned}
\Delta_{t,n}&=\ell^P_{t,n}-\ell^D_{t,n},&
\delta_{t,n}&=\ell^D_{t,n}-\ell_{\theta,t,n},\\
L_{\mathrm{PI}}&=-\mathbb E_{\tau}\tfrac1{N_{\mathrm{valid}}}
           \sum_{t,n}\mathrm{sg}(m_{t,n}\Delta_{t,n})\,\ell_{\theta,t,n},\\
\widehat D_{t,n}&=\exp(\delta_{t,n})-\delta_{t,n}-1,&
L&=L_{\mathrm{PI}}+\beta\,\mathbb E_\tau\tfrac1N\sum_{t,n}\widehat D_{t,n}.
\end{aligned}
```

固定轨迹的符号解释直接来自梯度 $`-\Delta\nabla\log\pi_\theta`$。正差提高概率，负差抑制。本文推导，在一个固定前缀、按学生采样且分布有共同支持时，$`\mathbb E_{\pi_\theta}\exp(\delta)=1`$，故估计量的期望是 $`\mathrm{KL}(\pi_\theta\|\pi^D_{\mathrm{ref}})`$。这是采样期望的恒等式。目标中的 $`\Delta`$ 是训练奖励，评测分数不回传。本文推演，同一回复词在两视图的概率分别 0.6、0.3，增益 $`\log2\approx0.693`$。当前学生给 0.4，得 $`\delta=\log(0.75)`$，该词的 KL 估计约 0.038。一个信号学习顾虑下偏好的说法，另一个限制学生整体漂移。

```text
fit a simulator to generate a thought followed by a user message
collect successful conversations using a privileged assistant
remove thoughts from inputs and fit the student by SFT
freeze the SFT reference
for student-simulated conversations:
    score student tokens with the same reference under both contexts
    subtract the observable score, mask missing thoughts, detach the gain
    update with weighted log-likelihood and observable-reference KL
```

### 数据、成本与读图

通用模拟器是 Qwen3-8B，在约一万条 ThoughtTrace 人类想法标注上微调，WildChat 提供轨迹起点。商业模拟器是既有 Qwen2.5-7B-Instruct，在 DianJin-CSC 训练拆分上构造对话。主比较的助手为 Qwen3-4B/8B，附录另测 Llama3-8B，训练及评估用 A800，SFT 用 LLaMA-Factory、BF16、采样用 vLLM。通用模拟器批量每设备 1、累积 2、学习率 $`10^{-5}`$、3 个 epoch。未披露助手循环的总 GPU 小时，也未给出正文可独立复现的全量训练清单。

![OASIS 原论文表 1](assets/oasis-table1.png)

原文表 1 每格斜线左侧为 GPT-OSS-120B 评审，右侧为 Qwen3-235B 评审，末列是变换后的 WB 分。8B 在 GPT-OSS-120B 下 Base −19.51、普通 OPD −17.91、OASIS-SFT 24.71、完整 37.66。4B 在 DianJin-CSC 自生成历史条件下策略准确率由 OASIS-SFT 的 29.33% 上升至 35.78%，参考历史协议另计。原文附三次训练重复，结果也受评审器、对话历史和任务分布影响。200 条独立 ThoughtTrace 对话，由 3 位标注者评估，8B 整体 61.1、冷启动 73.6、完整 79.9。

![OASIS 原论文图 3](assets/oasis-fig3.png)

原文图 3 固定原始 Qwen3-8B，在输入侧对比匹配的想法、无想法、随机换想法。沿同一雷达方向读类别分数，匹配才有稳定益处。原文表 5 将 SFT 换成近等量普通对话，8B 为 −17.50。仅在有特权 SFT 上追加同输入双视图 OPD，结果 24.98，相比完整 37.66。复现需严格把潜在想法从学生和评测输入移除，并固定模拟器、数据拆分、评审器及参考或生成历史。未说出口的偏好存在歧义，模拟器描述的动机可作训练信号，不能当成对真实用户心理的直接观测。

<a name="paper-phys"></a>
<a name="user-content-paper-phys"></a>

## 3. PhysEvent: Learning Physical Dynamics from Privileged Event Observations

[首版原文](https://arxiv.org/abs/2612.30109v1) · [原 PDF](https://arxiv.org/pdf/2612.30109v1) · [NVIDIA 公开训练数据之一](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes)。公告 12 月 21 日。核对原文与题名，未找到该方法独立训练代码。

### 问题与架构

从首图和文字生成视频时，何时碰上、碰了之后谁运动、支撑何时松开，往往是连续变化中最短、却最能影响后续的一段。均匀选多帧容易重复静止或稳定状态。原文先训练能接收稀疏未来帧的同骨干老师，再冻结。Qwen3.8-Max 离线在训练视频中找接触、释放、分离和形变，按可用性、置信度、时间合法性和间距过滤。蒸馏时老师得到首帧、文字及事件帧，学生只得到首帧和文字，并生成整段视频的潜变量去噪轨迹。老师在学生自己访问的状态上给一步去噪标签。

![PhysEvent 原论文图 2](assets/phys-fig2.png)

原文图 2 左边是从训练视频选择挥拍、接触、随挥三个示例事件。右边上下两条支路的条件不同，老师的条件中可见图块占据真实时间位置，其他位置遮挡。同一学生潜变量送给两路，更新来自教师预测和学生重算的距离。沿样本视频的帧序号与去噪迭代是两条不同的轴。

### 公式、推导与算例

原文式 1–7。$`V=(v_0,\ldots,v_{T-1})`$ 为训练片段，$`T`$ 是总帧数，文字 $`c`$ 和初始帧组成 $`h=(v_0,c)`$。$`K(V)`$ 是若干帧及时间索引，事件版写为 $`K_e(V)=\{(\tau_i,v_{\tau_i})\}_{i=1}^{m(V)}`$。老师条件 $`h_T=(h,K(V))`$。$`x_j`$ 为整个视频的第 $`j`$ 个去噪潜变量，$`\sigma_j`$ 是当前噪声等级，$`u_\theta`$ 和 $`u_\phi`$ 分别是学生和冻结老师转换到同采样器参数化后的速度。$`\bar x_j`$ 是切断梯度的访问点，$`S`$ 是选定监督步集合，均方对全部潜变量元素取平均。

```math
\begin{aligned}
\Delta\sigma_j&=\sigma_{j+1}-\sigma_j,&
x_{j+1}&=x_j+\Delta\sigma_j u_\theta(x_j,\sigma_j;h),\\
\mu^S_j&=\bar x_j+\Delta\sigma_j u_\theta(\bar x_j,\sigma_j;h),&
\mu^T_j&=\bar x_j+\Delta\sigma_j u_\phi(\bar x_j,\sigma_j;h_T),\\
\widehat L&=\tfrac1{2|S|}\sum_{j\in S}
           \mathrm{mean}\big[(\mu^S_j-\mathrm{sg}(\mu^T_j))^2\big].
\end{aligned}
```

$`\mathrm{sg}`$ 表示停止梯度。原文加减同一 $`\bar x_j`$。本文推导，这使单步的目标等于速度误差的均方乘 $`(\Delta\sigma_j)^2/2`$。步长影响实际权重，两个模型必须在同一噪声等级和同一潜变量上比较。例子设一个坐标 $`\bar x_j=2`$、噪声步长 −0.2，学生速度 1、老师速度 1.5，学生和老师终点是 1.8、1.7，半平方误差 0.005。老师的 1.7 是有事件证据时的预测值。OPD 使用预测匹配，无独立奖励网络或环境回报。

原文式 8–10。设固定联合分布 $`q`$ 下 $`Y`$ 是参考预测目标，$`C`$ 是学生目前看到的信息，$`K_\pi`$ 是按策略 $`\pi`$ 选择的额外帧。$`f_0,f_\pi`$ 是两种信息下的最优平方损失预测，$`T_\pi`$ 是实际教师，$`R_\phi(\pi)`$ 是其平方误差，$`\varepsilon_\phi(\pi)`$ 是它离最优预测的平方距离。

```math
\begin{aligned}
f_0&=\mathbb E_q[Y\mid C],&
f_\pi&=\mathbb E_q[Y\mid C,K_\pi],\\
G_\pi&=\mathbb E_q\|f_\pi-f_0\|^2,&
\varepsilon_\phi(\pi)&=\mathbb E_q\|T_\pi-f_\pi\|^2,\\
R_\phi(0)-R_\phi(\pi)&=G_\pi+\varepsilon_\phi(0)-\varepsilon_\phi(\pi).
\end{aligned}
```

展开 $`Y-T_\pi=(Y-f_\pi)+(f_\pi-T_\pi)`$ 的平方，交叉项在给定 $`(C,K_\pi)`$ 后期望为零，因 $`Y-f_\pi`$ 条件均值为零。再按相同逻辑展开 $`Y-f_0`$，得到误差差式。若事件帧在给定学生状态时对基准帧预测充分，则 $`G_e-G_b=\mathbb E_q\|f_e-f_b\|^2`$。这需要原文式 9 的条件，实验只是报告特定观察策略效果。即使追加信息，实际教师若不会利用它，近似误差可以抹掉优势。

```text
adapt the teacher on sparse frame conditions and full training videos; freeze
select timestamp-aligned event frames from each training clip
student: roll out denoising states from noise using initial frame and text
at selected detached states:
    teacher predicts one step given the extra event frames
    student recomputes one step without event frames
    minimize half mean squared step error on the student only
inference: initial frame and text only
```

### 数据、成本与读图

41,276 个片段来自 NVIDIA PhysicalAI 数据、WISA-80K、Physics101，49 帧、16 fps、1280×720。学生以 Wan2.1-I2V-14B 或 Cosmos 3 Nano 16B Base 起步，前者用冻结 VACE-SFT 教师，后者使用 SFT Keyframe 教师。OPD 300 次迭代，32 个 96GB 设备，AdamW $`2\times10^{-5}`$。原文未披露设备型号、总墙钟或全流程 GPU 小时。与只追加帧损失的 SFT 比，学生重算的前缀来自自己的潜变量分布。

![PhysEvent 原论文表 2](assets/phys-table2.png)

原文表 2 左为 Physics-IQ Verified，198 个条件、八生成种子均值与标准差。右为 Morpheus 聚合分。匹配学生初始化、老师和观察帧数时，Cosmos 主模型的无额外帧 45.3、均匀 47.9、随机 47.2、事件离策略 48.2、事件在策略 49.6。离策略事件方法仍提供事件帧，可用来评估学生轨迹采样的贡献。Wan 的 43.0 相较标准 SFT 35.0，Morpheus 0.6252，相较 SFT 0.4836。同一骨干内对照比主表里不同模型或公开结果更直接。

![PhysEvent 原论文图 4](assets/phys-fig4.png)

原文图 4 用同一出水片段对照无额外帧、均匀、随机、事件，沿时间从左到右比较水杯逐步变满时供水容器水位是否同步下降。箭头标的是案例差异，量化见表 2。复现需重建时间戳与裁剪同步，保持观察数匹配且冻结教师。事件定位依赖离线标注模型，缺少逐剪辑事件清单和训练代码时较难准确复跑。外推到训练中少见的交互、不同帧率和未观测作用力仍有不确定性。

<a name="paper-cotag"></a>
<a name="user-content-paper-cotag"></a>

## 4. CoTAG: Post-Training Visual Autoregressive Models in Native Code Space

[首版原文](https://arxiv.org/abs/2612.20154v1) · [原 PDF](https://arxiv.org/pdf/2612.20154v1) · [作者项目](https://tangc03.github.io/CoTAG.github.io/) · [作者训练代码](https://github.com/Multimedia-Semantic-Analytics-Lab/CoTAG)。公告 12 月 15 日。作者仓库有 train、configs、eval 与 inference，核对了目录，未重跑。

### 问题、架构与步骤

自回归生成器先生成视觉编码，再由冻结的随机渲染器转换成像素。一组候选图都经过渲染才算奖励，既慢，同一编码的单次像素得分还会受渲染随机性的影响。CoTAG 先将像素评价蒸馏为编码评分器，只需在准备训练评分器时渲染。然后分别训练美观、文字、组合三个专家。最终由统一学生生成编码，按题目标签找一个专家，在学生的每个编码位置上评分。方法的 OPD 核心在最后一段，多教师通过任务路由进入一个学生，对同一题不取教师平均。

![CoTAG 原论文图 2](assets/cotag-fig2.png)

原文图 2 左侧有像素渲染，用来造一次性训练标签。中间直接使用 Code RM 奖励训练三个专家。右侧老师看到的是学生真实生成的编码序列，教师对每个编码给 log 概率。部署仍需要冻结渲染器输出像素，省去的是专门在训练回路中逐候选画图打分的工作。

### 公式、推导与算例

原文式 6–10、13–14。$`c`$ 是提示，$`x`$ 是完整视觉编码，$`D(x;\xi)`$ 是以随机量 $`\xi`$ 渲染的图，$`R_{\mathrm{pix}}`$ 是像素奖励。$`f_k`$ 与 $`r_k^\star`$ 是同一提示内第 $`k`$ 条候选的编码评分和单次像素标签，$`\tau`$ 是 softmax 温度，$`g`$ 表示一组候选。

```math
\begin{aligned}
\overline R(c,x)&=\mathbb E_\xi R_{\mathrm{pix}}(c,D(x;\xi)),\\
p_k&=\frac{e^{f_k/\tau}}{\sum_{j\in g}e^{f_j/\tau}},&
p_k^\star&=\frac{e^{r^\star_k/\tau}}{\sum_{j\in g}e^{r^\star_j/\tau}},\\
L_{\mathrm{ListNet}}&=-\sum_g\sum_{k\in g}p_k^\star\log p_k .
\end{aligned}
```

校准研究用 20 次重复渲染估计期望奖励，评分器标签本身是单次像素评分。$`z_g,\widehat z_g`$ 是参考与预测的居中单位向量化秩，内积为 Spearman $`\rho_g`$。展开平方得到 $`\|\widehat z_g-z_g\|^2=2(1-\rho_g)`$。模型预测可以分成组共同偏差和同组内候选偏差，GRPO 的去均值消除共同偏差。原文也指出秩接近仍可能有得分间距差。记 $`P=I-\mathbf 1\mathbf 1^\top/K`$ 为把同组平均减去的矩阵，$`a(r)=Pr/(s(r)+\epsilon_0)`$ 为组优势，$`s(r)=\|Pr\|/\sqrt{K-1}`$。$`K`$ 是组大小，$`\epsilon_0=10^{-4}`$。把参考和预测的归一化得分方向分别接到各自的秩方向，再接到对方秩方向，三角不等式给出原文式 10 的三项上界。

原文式 4–5、15–16。$`d(c)`$ 是提示的领域标签，$`\pi_{d(c)}`$ 是固定专家，$`\pi_\theta`$ 为从同一 SFT 初始化的学生，$`s_t`$ 由提示和已生成的前缀组成，$`x_t`$ 为采样编码。$`\Delta=5`$ 是裁切阈值，$`\mathrm{sg}`$ 阻断梯度。

```math
\begin{aligned}
A_t&=\mathrm{clip}\big(\mathrm{sg}[\log\pi_{d(c)}(x_t\mid s_t)
                  -\log\pi_\theta(x_t\mid s_t)],-\Delta,\Delta\big),\\
L_{\mathrm{MOPD}}&=-\mathbb E_{c,x\sim\pi_\theta}
                        \sum_t A_t\log\pi_\theta(x_t\mid s_t).
\end{aligned}
```

固定前缀下，反向 KL 的求导含 $`\mathbb E_{\pi_\theta}[(\log\pi_\theta-\log\pi_T)\nabla\log\pi_\theta]`$，导数中额外常数 1 乘得分函数的期望是零。于是可用 log 比做样本梯度权重。原文按当前 token 截断并裁切，完整序列的精确梯度还会耦合下游 log 比。本文推演，学生一个编码概率 0.2、老师概率 0.5，$`A_t=\log 2.5=0.916`$，损失的局部梯度推高这个编码。若老师给 0.05，则系数为 −1.386，更新方向相反。GRPO 阶段用整条序列的单标量奖励，同时有截断策略比与参考 KL。MOPD 阶段由教师 token 评分代替组内打分。

```text
generate four SFT code samples per prompt, render once, score with pixel RMs
fit three code reward models with within-group ListNet
train HPS, OCR and GenEval specialists using separate code-space GRPO rewards
for each tagged prompt: sample fresh visual codes from the student
    select one frozen teacher by domain; compute detached clipped token gaps
    update student on its own code prefixes
decode final images using the frozen UniAR-SFT renderer
```

### 数据、算力与读图

原文以 UniAR-SFT 为生成骨干、BSQ 将 512×512 中间图表示成 256 token，冻结 SD3 渲染到 1024×1024。Code RM 是独立 16 层、宽度 2048、约 1.13B。原文未在训练设定中单列学生的总参数。奖励模型约 173K 美观、39K OCR、10K GenEval 已标注 rollout，按题分出 5% 验证。三个专家各 16,000 步，MOPD 在 42,593 条 BLIP3o-60k 带标签提示上训 1,000 步，多数为通用转 HPS，其余约 9,999 OCR 和 2,594 GenEval。8 张 H20，专家学习率 $`5\times10^{-6}`$，参考 KL 系数 0.1。附录注明 GenEval 奖励采用 40 epoch 检查点。

![CoTAG 原论文表 4](assets/cotag-table4.png)

原文表 4 比同混合任务、同 SFT 起点下不同后训练策略。五基准用固定渲染器、温度 0.1、CFG 2.5。CoTAG 在 LongText、DPG、OneIG 为 0.873、85.57、0.812，相对 SFT 端到端改善。HPS 0.310 低于 AR-DPO 的 0.315，GenEval 0.834 低于无渲染混合 GRPO 0.836。SeqKD 用离线专家输出，CoTAG 用学生前缀。表 3 的单专家各有强项及退步。这个对照支持多维折中，不能单独估计同一题上多个教师的互补。

![CoTAG 原论文图 4](assets/cotag-fig4.png)

原文图 4 柱子的纵轴是 8×H20 的墙钟小时，颜色分别区分 GRPO、训练反馈模型和最后的 MOPD。单 HPS 专家 283.8 对 72.5 小时。三奖励像素混训 352.6 小时，三个编码专家加融合 175.7 小时，最后一段 5 小时。成本归因要区分一遍评分器训练和可复用训练。复现需检查已标注数据、原始渲染器配置、任务路由和代码词表完全共享。编码代理在远离 SFT 采样分布时仍可能偏移，多教师路由也依赖先验领域标签。

<a name="paper-halo"></a>
<a name="user-content-paper-halo"></a>

## 5. Delay-Aware Online Distillation Scheduling for Continual Adaptation of Edge LLMs

[首版原文](https://arxiv.org/abs/2612.19665v1) · [原 PDF](https://arxiv.org/pdf/2612.19665v1)。公告 12 月 15 日。原文给出调度算法和实现配置，未找到作者独立代码。

### 问题与结构

在边缘设备上，学生按时答所有题，只有调度器同意才把自己生成的轨迹送云端老师打分。信号返回之前，学生参数可能已经变化、用户任务也可能切换。HALO 把问题拆成是否开启一段连续请教，以及持续几次。高低两个门槛减少反复开停，收到的历史回报用来估计当前延迟、可学习收益、遗忘和预算机会成本。远端分数用于未来的本地更新。

![HALO 原论文图 1](assets/halo-fig1.png)

原文图 1 左侧是本地立即响应与可选上传。右侧从学生 rollout 开始，调度后老师密集评分，返回时对当前学生更新。图的底部时间轴显示发出与应用两点，对应不同的模型和任务分布。这里的 OPD 描述轨迹收集时使用当时学生，实际梯度更新使用更晚的学生参数。

### 损失、时效与调度推导

原文式 1–9。时隙 $`t`$ 的请求 $`x_t`$ 来自可变化分布 $`D_t`$，学生参数为 $`\theta_t`$，轨迹 $`\tau_t`$ 含前缀状态 $`s_{t,h}`$ 与动作 token，长度 $`L_t`$。$`a_j`$ 为时隙 $`j`$ 是否发出请求，$`d_j`$ 是上传、老师推理、下载、排队的总延迟。$`R_t`$ 是在 $`t`$ 返回的请求集合，老师在旧前缀的分布是 $`y^T_{j,h}`$。$`\eta`$ 是学习率，$`\xi_{j,t}`$ 表示随机估计误差，$`c_t`$ 是当次调用成本。

```math
\begin{aligned}
R_t&=\{j\lt t:a_j=1,\ j+d_j=t\},\\
g_{j\to t}&=\left.\nabla_\theta
  \sum_{h=1}^{L_j}\mathrm{KL}(\pi_\theta(\cdot\mid s_{j,h})\|y^T_{j,h})
                                 \right|_{\theta=\theta_t},\\
\theta_{t+1}&=\theta_t-\eta\sum_{j\in R_t}(g_{j\to t}+\xi_{j,t}),\\
\min_{\pi_{\mathrm{sched}}}\ \ &\mathbb E\sum_{t=1}^T
       [\mathrm{err}_t(\theta_t)+\lambda_F F_t(\theta_t)],
 \qquad \sum_{t=1}^T a_t c_t\le B .
\end{aligned}
```

$`T`$ 是时隙总数，$`\mathrm{err}_t`$ 是当前服务错误，$`F_t`$ 是既有能力退化度，$`\lambda_F`$ 是保留权重，$`B`$ 是硬总预算。它们用于优化调度层。学生层只有蒸馏 KL，实验用 top-5 教师分布截断后在同一支持重归一，按返回事件更新。源文的陈旧系数写进调度收益预测，未作为乘子改写实际梯度。$`\widehat d_t`$ 为完成请求延迟的指数移动平均，无完成项则保留。当有新完成平均 $`\bar d_t`$ 后，用 $`(1-\beta_d)\widehat d_t+\beta_d\bar d_t`$ 更新，$`\beta_d`$ 为平滑因子，决策时未来延迟不可见。

原文式 10–20。令 $`\mu_{\theta,D}`$ 为对应政策和任务分布的状态占用，$`v_{\mathrm{loc}}`$ 是每个时隙学生与任务漂移上界折合的速率。相邻时隙用局部 Lipschitz 界，沿延迟窗口用三角不等式累加，即得陈旧度不超过 $`d_tv_{\mathrm{loc}}`$。假设新鲜 OPD 剩余误差 $`\Phi_k=q\Phi_{k-1}`$，$`q\in(0,1)`$，差分得首步新鲜收益 $`G_0=(1-q)\Phi_0`$ 和后续几何衰减。$`\bar d`$ 是稳定延迟，$`\rho_0`$ 为无延迟基准有效性，$`\alpha`$ 是指数时效参数，$`C_{\mathrm{loc}}`$ 是每次预期遗忘罚加预算机会成本。

```math
\begin{aligned}
G_k(\bar d)&=G_0\rho_0e^{-\alpha\bar d v_{\mathrm{loc}}}q^{k-1},\\
U(K;\bar d)&=\sum_{k=1}^K[G_k(\bar d)-C_{\mathrm{loc}}],\\
K_c^\star&=1+\frac{\log(G_0\rho_0/C_{\mathrm{loc}})
                   -\alpha\bar d v_{\mathrm{loc}}}{-\log q},\\
K^\star&=\max(0,\lceil K_c^\star\rceil-1),&
K^\star_{\mathrm{eff}}&=\min(K^\star,\lfloor B_{\mathrm{burst}}/\bar c\rfloor).
\end{aligned}
```

$`K`$ 是这一段连续调用的深度，$`B_{\mathrm{burst}}`$ 是该段预算，$`\bar c`$ 是假定常数的调用成本。令第 $`k`$ 次收益等于成本，取对数求 $`k`$ 得连续根。超过根后边际收益非正，恰等于零时选较短的最优长度。连续预算包络在有用深度前以斜率 $`1/\bar c`$ 上升，到达后饱和。本文推演，首步预计收益 1、$`q=0.5`$、成本 0.2，则三步收益为 1、0.5、0.25，继续到第四步的 0.125 不划算。延迟把收益整体乘 0.6 后，只有 0.6、0.3 两步可保留。若当段预算只容许一次，实际两者都只发一次。

原文式 21–24。$`\widehat A_t`$ 是从已完成请求学到的新鲜收益，$`\widehat\rho_t`$ 由延迟估计换算成有效性，$`\widehat D_t`$ 是预计遗忘。$`Q_t`$ 是虚拟预算队列，$`V`$ 为收益对预算的比例，$`B^r_t`$ 是剩余硬预算。$`\widetilde Z_t`$ 为临时状态，通过高门槛向上穿越进入 burst，低门槛下退出。

```math
\begin{aligned}
\widehat u_t&=\widehat\rho_t\widehat A_t-\lambda_F\widehat D_t,&
M_t&=V\widehat u_t-Q_tc_t,\\
a_t&=\mathbf 1[\widetilde Z_t=\mathrm{BURST},\ M_t>0,\ c_t\le B^r_t],\\
Q_{t+1}&=\max(0,Q_t+a_tc_t-B/T),&
B^r_{t+1}&=B^r_t-a_tc_t .
\end{aligned}
```

$`Q_t/V`$ 表示预算历时用快后的边际价格。所有 $`a_t=1`$ 都经过先验硬余额检查，归纳得每个样本路径的累计调用支出不越界。超过收益线或剩余预算不够会结束当前段。该控制器用可观测估计量近似理论 horizon，直接在线执行没有求解析根。

```text
serve locally and generate the current student trajectory
use historical returned delays to estimate the value of another request
enter burst when the quality gap crosses its upper threshold
if in burst and value exceeds budget price and enough budget remains: send
apply previously returned teacher scores to current student on stored prefixes
update delay, value and forgetting estimates, budget and burst state
```

### 实验、成本与复现

边缘学生 Qwen2.5-1.5B，单张 RTX 4090，四类注意力投影 LoRA rank 16、缩放 32，冻结基座。老师是 Qwen3.5-Plus API，参数量、API 全程费用和训练小时未披露。两个请求流取自 GSM8K 与 MMLU，慢分块切换和快交织构造不同漂移。延迟用带时间戳缓冲的软件注入，每条已返回监督做一次 LoRA 步。成本按报告的调用 token 计，和硬件墙钟是不同单位。

![HALO 原论文图 2](assets/halo-fig2.png)

原文图 2a 横轴连续请求次数，比较累积效用曲线的峰值；2b 横轴特征延迟，纵轴最佳段深，实测点与解析式相对照；2c 横轴单段预算，用不同延迟区分进入饱和的阈值。曲线验证的是设定区间的局部结构，对更剧烈、突发或重尾延迟没有同等证据。

![HALO 原论文表 I](assets/halo-table1.png)

原文表 I 在高延迟高漂移时 HALO 63.2%，最强基线 FIXED-RATE 为 58.2%，延迟无感知对照 57.6%。HALO 消耗总预算的 86.5%，常开、固定频率、随机和无延迟感知均用完。保留度 92.7%，从不更新的 NEVER 为 100%，但其高漂移准确率 54.3%。复现需按顺序记录任务流、申请时刻与返回时刻、教师 log 概率截断、可观测成本和旧任务保留度。论文的单机与软件注入设置无法直接代表真实云边网络，且线性收敛与缓慢变化是推导假设。

## 延伸资料

- 从学生采样、教师回算 log 概率到梯度实现。[Thinking Machines Lab · On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
- 查对教师评分、rollout 配置与 KL 选择。[Hugging Face TRL · Distillation Trainer](https://huggingface.co/docs/trl/distillation_trainer)
- 练习软目标、温度与知识蒸馏的最小实现。[PyTorch · Knowledge Distillation Tutorial](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html)
- 学习者访问哪些状态，专家就去哪里标注的经典出处。[Ross 等 · DAgger](https://proceedings.mlr.press/v15/ross11a.html)
- 对照流匹配采样中的噪声时间和 Euler 更新。[Diffusers · FlowMatchEulerDiscreteScheduler](https://huggingface.co/docs/diffusers/api/schedulers/flow_match_euler_discrete)
