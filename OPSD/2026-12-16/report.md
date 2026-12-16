# OPD 与 OPSD 论文精读 · 2026-12-16

## 先读这五篇

**1. 老师最看好的下一词，学生真能接下去吗？** SCOUT-OPD 先找学生犹豫、老师和学生又差不多同样犹豫的地方。它让学生分别沿老师的几个候选词把题做完，按最终对错重新分配老师的概率。续写次数少时先估算最坏的影响，证据弱就只挪一点。[跳到 SCOUT-OPD](#user-content-paper-scout)

**2. 学生需要学会老师的意思，也要照抄老师的用词吗？** SCS-OPD 先把读起来相同、数值相等或近义的候选词归组，让学生学每组应该占多少概率。再做两次可撤回的更新，看看加上组内用词偏好后，学生还能不能更好地选对组。只有能帮助选组的细节才进入正式更新。[跳到 SCS-OPD](#user-content-paper-scs)

**3. 老师提前知道答案时，怎样教学生过程，避免它学会猜答案？** DIGE 让老师在看答案和没看答案时各评一次学生的草稿。逐词学习普通老师的写法，同时按推理步骤汇总答案带来的额外反馈，把后续有用的线索分给前面的步骤。第二阶段去掉老师，只根据学生自己答题的结果练习。[跳到 DIGE](#user-content-paper-dige)

**4. 让学生写完一批长答案需要很久，能多用几次吗？** Encore 把首次评分缓存起来，每一遍用最新学生重算它对这些词的概率。它一直拿第一次采样的学生当参照，某个词的概率已变动太大就停止继续往同一方向推。这样可以省下多次生成和老师评分，试验也指出哪些做法经不起太多遍复用。[跳到 Encore](#user-content-paper-encore)

**5. 一个小模型怎样兼学数学、物理和科学编程？** Sumeru 先用完整证明教出一个严谨的老师，再让新学生跟它学，同时保留对不同答法的尝试空间。从这个学生出发分别练出领域专家，再让专家只教自己实测擅长的题。还留一位原来的老师守住证明能力，最后推理时只用合并后的学生。[跳到 Sumeru-4B](#user-content-paper-sumeru)

## 检索范围

北京时间 2026-11-16 至 2026-12-16 09:15。五篇均经 arXiv 首版 PDF、版本与公告核对，并与全仓标题、去版本 arXiv ID、DOI 和规范 URL 比对。清单按 arXiv 公告日历记首发，五篇于 12 月 15 日公告、北京时间 12 月 16 日上午已公开。实验数字来自原文，算例为本文推演。

<a name="paper-scout"></a>
<a name="user-content-paper-scout"></a>

## 1. Beyond Teacher Preference: Adapting On-Policy Distillation to Student Capability

**首发** 2026-12-15 · [论文](https://arxiv.org/abs/2612.21617) · [原 PDF v1](https://arxiv.org/pdf/2612.21617v1) · [作者列出的仓库](https://github.com/ddll8/SCOUT-OPD)

### SCOUT-OPD 如何挑分岔点

**原文事实。** 老师给某个 token 高概率，表示它自己偏好这种接法。后续由较小学生完成时，这个词未必通往最容易解对的路。作者先用学生熵与师生 KL 划分前缀，发现高熵低 KL 的 Q2 子集里，强制教师第一或第二候选后，学生最终成功率领先的比例 16.8% 对 16.6%，66.6% 打平。评估用 500 道 MATH500、每个候选做 16 次续写。算法从整个训练批次选最值得用真实结果校准的前缀。

![SCOUT-OPD 原论文图 4](assets/scout-fig4.png)

**图 4，PDF 第 4 页。** 左半由当前学生生成轨迹，教师前向获得相同前缀的分布。右半对每个候选续写多次，验证器判终局，风险约束把噪声大的概率修改收回。底部仍保留全体有效位置的普通 OPD。

### 核心公式与推导

```math
\begin{aligned}
H_S(h)&=-\frac{1}{\log|\mathcal V|}\sum_{v\in\mathcal V} S(v\mid h)\log S(v\mid h),\\
G(h)&=D_{\rm KL}(S(\cdot\mid h)\Vert T(\cdot\mid h)),\\
A_{\rm Q2}(h)&=\mathrm{pct}_{\mathcal B}(H_S(h))-
 \mathrm{pct}_{\mathcal B}(G(h)),\\
\mu_h&=\sum_{i=1}^K T(a_i\mid h),\quad
 \pi_{T,i}=T(a_i\mid h)/\mu_h,\\
\hat Q_i&=s_i/n_i,\quad
\pi_{P,i}=\frac{\pi_{T,i}\exp(\beta\hat Q_i)}
 {\sum_j\pi_{T,j}\exp(\beta\hat Q_j)},\quad d_i=\pi_{P,i}-\pi_{T,i}.
\end{aligned}
```

$`h`$ 为学生前缀，$`S,T`$ 是冻结采样学生和老师，$`v`$ 枚举词表 $`\mathcal V`$。归一化后学生熵在 0 到 1 之间。$`H_S`$ 衡量学生犹豫程度，$`G`$ 是差距大小。$`\mathrm{pct}_{\mathcal B}`$ 给出在当前全批 $`\mathcal B`$ 的百分位，取差后选最大 $`M`$ 个。$`a_i`$ 为老师 top-$`K`$ 非特殊 token，$`\mu_h`$ 是候选总质量。强制读入 $`a_i`$ 后从学生续写 $`n_i`$ 次，答对 $`s_i`$ 次。$`\beta`$ 调节经验胜率的影响，指数重权后仍归一化，所以移动 $`d_i`$ 加起来为零。

```math
\begin{aligned}
\rho_i&=\sqrt{\log(2K/\delta)/(2n_i)},\\
L_i&=\max(0,\hat Q_i-\rho_i),\quad U_i=\min(1,\hat Q_i+\rho_i),\\
g_h(d)&=\sum_{d_i\ge0}d_iL_i+\sum_{d_i\lt0}d_iU_i,\\
\alpha_h&=\begin{cases}1,&g_h(d)\ge-\epsilon\\
 -\epsilon/g_h(d),&g_h(d)\lt-\epsilon,\end{cases}\\
\pi_R&=\pi_T+\alpha_h d,\quad
\Delta\ell(h)=\sum_i p_\theta(a_i\mid h)\log(\pi_{T,i}/\pi_{R,i}),\\
L_{\rm SCOUT}&=\frac1Z\sum_j m_j[\ell_{\rm OPD}(h_j)+
 \lambda b_j\Delta\ell(h_j)],\quad Z=\sum_jm_j .
\end{aligned}
```

$`\delta`$ 是允许置信失败率，Hoeffding 界给每个候选半径 $`\rho_i`$，对 $`K`$ 个候选取联合界得到 $`[L_i,U_i]`$。最坏情况下增加概率的项按下界算、减少项按上界算，所以 $`g_h`$ 是该移动对条件成功率的保守下界。$`\epsilon`$ 为风险预算，$`\alpha_h`$ 是使 $`\alpha_hg_h\ge-\epsilon`$ 的最大比例。候选外概率保持不动，候选新质量为 $`\mu_h\pi_R`$，故整体局部损失的成功率界带有 $`\mu_h`$ 系数。对反向 KL 新旧相减，学生自身的对数项和候选外项抵消，得到 $`\Delta\ell`$。$`p_\theta`$ 为待更新学生，$`m_j,b_j`$ 标记有效位置与被选位置，$`\lambda`$ 配平。验证器仅构造停止梯度的目标，续写的 token 不直接反传。

**本文推演。** 候选组原为 (0.6, 0.4)，提案为 (0.3, 0.7)。若第一路成功率上界 0.8、第二路下界 0.4，则最坏变化为 $`0.3(0.4-0.8)=-0.12`$。允许降 0.03 就只移四分之一，目标为 (0.525, 0.475)。若这组总质量为 0.5，整词表预期成功率下界只下降 0.015。这个界针对固定前缀和冻结续写学生。

### 实现、数据和实验

```text
生成当前学生轨迹，计算每处学生熵和师生 KL 的全批排名
选 M 个最值得纠正的前缀，取老师 K 个候选
每个候选强制接词后用学生续写，统计验证器通过率
估计区间并收缩目标；对全体有效位置做 OPD，再叠加稀疏差值
推理仅用学生
```

**原文事实。** Qwen3-8B 固定教师，Qwen3-Base 0.6B/1.7B 用 MATH，4B 用 DAPO-Math-14k。每批 128 道题，全批选 4 处、每处 4 候选、每候选 4 条续写，$`\beta=2,\delta=0.1,\epsilon=0.05,\lambda=1`$。四张 GPU、三轮，原文写高性能 GPU，未提供具体型号和显存峰值。已有 GitHub 链接，检查时仓库为空。

![SCOUT-OPD 原论文表 1](assets/scout-table1.png)

**表 1，PDF 第 5 页。** 左半每题八条的平均正确率，右半至少对一条的题比例，Macro-6 对六个任务等权。1.7B 的 OPD/EOPD/本法 Avg@8 分别 25.67/26.61/27.41，Pass@8 是 41.34/43.67/45.54。4B 对 EOPD 的 Pass@8 只多 0.38 个百分点。带匕号的部分数据源自 EOPD，对 HMMT60 另按本文设置测。

![SCOUT-OPD 原论文图 5](assets/scout-fig5.png)

**图 5，PDF 第 7 页。** 左图横轴是估计训练算力的对数轴，纵轴是 1.7B Macro Pass@8，右侧为同组 Avg@8。表 3 的普通 OPD 为 12.54 GPU 小时，风险校准为 13.38，点估计不收缩为 13.65 且 Pass@8 只有 43.26。表 4 中批内选 4 个优于选 8 或 16 个。**局限。** 目标仅改老师 top-K，遗漏选项机会仍有限，检验依赖可用的终局验证器，也不能据此证实任意任务上都会保留真实成功率。

<a name="paper-scs"></a>
<a name="user-content-paper-scs"></a>

## 2. Structured Category-wise Selective On-Policy Distillation

**首发** 2026-12-15 · [论文](https://arxiv.org/abs/2612.21381) · [原 PDF v1](https://arxiv.org/pdf/2612.21381v1)

### 先决定概率给哪组，再决定组内给谁

**原文事实。** 在学生生成的前缀上，普通逐词 KL 同时学习组总概率与组内词的比例。作者以词形、数值规则、WordNet 等把老师 top-64 候选做成局部分区，主更新只对齐组概率。另取有候选延续与类别标签的辅助训练包，从同一参数和 AdamW 状态出发做两次试更新，评估组内残差是否帮助组级对齐。两个试验均撤销，只把通过检验的残差用于一次正式辅助更新。

![SCS-OPD 原论文图 1](assets/scs-fig1.png)

**图 1，PDF 第 3 页。** 四栏依次是分组、组级主更新、配对试验和正式提交。右侧提交仍含所有辅助包的组级损失，开关只管是否纳入各包的组内残差。

```math
\begin{aligned}
P_c&=\sum_{i\in C_c}p_i,\quad Q_c=\sum_{i\in C_c}q_i,\\
\widetilde P_c&=P_c/Z_p,\quad\widetilde Q_c=Q_c/Z_q,\quad
 u_{i\mid c}=p_i/P_c,\quad t_{i\mid c}=q_i/Q_c,\\
F&=\sum_c\widetilde P_c\log(\widetilde P_c/\widetilde Q_c),\\
d_c&=\sum_{i\in C_c}u_{i\mid c}\log(u_{i\mid c}/t_{i\mid c}),\\
D_{\rm KL}(\bar p\Vert\bar q)&=F+\sum_c\widetilde P_c d_c,\quad
R=\sum_c\mathrm{sg}(P_c)d_c .
\end{aligned}
```

$`i`$ 是前缀的共同支持上第 $`i`$ 个 token，$`p_i,q_i`$ 为学生与老师的全词表原质量，$`Z_p,Z_q`$ 为支持内总质量。$`C_c`$ 是第 $`c`$ 组，$`P_c,Q_c`$ 是组质量，波浪号表示在该支持内归一后的分布。$`u,t`$ 是组内条件概率，$`\bar p,\bar q`$ 是支持归一后的逐词分布。把 $`\bar p_i/\bar q_i`$ 写成组质量比乘条件概率比，取 log 后分别求和即 KL 链式法则。若把 $`d_c`$ 当常数，对归一化组质量加拉格朗日乘子，最优组质量正比于 $`\widetilde Q_c e^{-d_c}`$，组内越难匹配，逐词 KL 越会减少该组质量。$`R`$ 停掉通过原质量 $`P_c`$ 的梯度，单词组的残差为零，共享模型参数仍可能改组概率。

```math
\begin{aligned}
(\theta_b^{FR},\omega_b^{FR})&=U_\alpha(\theta_0,\omega;F_b+\beta R_b),\\
(\theta_b^{F},\omega_b^{F})&=U_\alpha(\theta_0,\omega;F_b),\\
\Gamma_b&=F_b(\theta_b^{F})-F_b(\theta_b^{FR}),\quad A_b=\mathbf1[\Gamma_b>0],\\
L_{\rm main}&=\frac{\lambda_{\rm distill}}{|\mathcal D_n|}\sum_{s\in\mathcal D_n}F_s,\quad
L_{\rm aux}=\frac1B\sum_b[F_b+\beta\,\mathrm{sg}(A_b)R_b].
\end{aligned}
```

$`U_\alpha`$ 是学习率 $`\alpha`$ 的一步 AdamW，$`\theta_0`$ 为主更新后参数，$`\omega`$ 为持久辅助状态，包含动量和计数。$`b`$ 为含固定前缀、候选延续、老师概率和分组的训练包，$`F_b,R_b`$ 由当前学生重打分，$`B`$ 是包数，$`\beta`$ 是组内权重。两条分支的共同初始损失相消，$`\Gamma_b>0`$ 表示加残差后的组级损失更低。$`\mathcal D_n`$ 为第 $`n`$ 轮在线学生前缀集，$`\lambda_{\rm distill}`$ 是主更新权重。训练没有额外强化奖励和参考 KL。

**本文推演。** 老师和学生都给「因此」组 0.6，但组内两个同义候选老师比重 0.8/0.2、学生 0.2/0.8，此时组级 KL 为零，组内 KL 约 0.832。给另一组组内 KL 0 时，若直接逐词优化且把各组内部差距视为固定，该组的最优质量约为 $`0.6e^{-0.832}/(0.6e^{-0.832}+0.4)=0.395`$。即使组内差只是用词，训练仍可能减少本来合适的组。

### 实现、实验与成本

```text
在线采学生前缀，给老师 top-64 候选分组，以组级 KL 更新学生
保存主更新后的参数和持久辅助优化器状态
对每个辅助包分别试更新组级加组内、只组级，逐次恢复快照
以两次组损失差设门槛，用所有包的组级项和通过的组内项正式更新
```

**原文事实。** 主要师生是数学强化的 Qwen3-4B → Qwen3-1.7B，另测 DeepSeek-R1-Distill-Qwen 7B → 1.5B。8 张 Ascend NPU，批 24、每题 2 条，双 AdamW 学习率 $`10^{-6}`$，主系数 0.5、残差 1.0。分组先处理词面与数字等价，近义组大小受限，细节在附录。每步采样和主更新 207 秒，门控试验 15 秒、正式辅助提交 17 秒，总 239 秒；只比较不同辅助门控时，专属代价是试验的 15 秒。论文提供分组规则与伪代码，未找到公开专用实现、完整辅助数据或总设备小时。

![SCS-OPD 原论文表 1](assets/scs-table1.png)

**表 1，PDF 第 5 页。** 同种子 21 下 AIME24/AIME25 采用八抽样均值，AMC23/MATH500 用五次。MATH500 本法 92.4，高于反向 KL 90.8 与 EOPD 91.0；AMC23 前向 KL 91.0 高于本法 88.5。三种子比较本法均值高于 Reverse-KL 和 EOPD，但 AIME25 的种子 42 本法低于两者。种子 17 的同包消融中，本法 92.7，组级独训 91.2，全部残差 91.6。

![SCS-OPD 原论文图 4](assets/scs-fig4.png)

**图 4，PDF 第 8 页。** 左中两图画组内残差与组级损失变化的散点，右图给入选、随机、拒绝更新的兼容率与置信区间。入选组更倾向改进组级损失，与门控设计相符，三组梯度幅度未匹配，不能据此独立证明泛化因果。**局限。** 词形近似可能合并语境中不同的 subword，逐包同批试验的收益不保证合在一起仍成立。

<a name="paper-dige"></a>
<a name="user-content-paper-dige"></a>

## 3. DIGE: Granularity-Decoupled On-Policy Distillation for Reasoning Tasks

**首发** 2026-12-15 · [论文](https://arxiv.org/abs/2612.20878) · [原 PDF v1](https://arxiv.org/pdf/2612.20878v1)

### 用到答案的老师怎样教中间步骤

**原文事实。** 逐词 OPD 只能看一个前缀上接哪个词，带参考答案的老师还会偏向直接写出与答案相符的词。DIGE 用同一个外部老师对每条学生轨迹评分两遍，一遍有参考答案，一遍没有。模仿老师原有分布的信号逐词保留，答案所增添的信号按推理步骤聚合，再让前段收到后续步骤的折扣反馈。第二阶段用最终答案验证做 RLVR。原文实验的老师和学生规模不同、参数独立。

![DIGE 原论文图 2](assets/dige-fig2.png)

**图 2，PDF 第 4 页。** 左边同一条学生轨迹上的两次老师前向分成两路，中间模仿逐词、信息按步和向前折扣，右边用无老师的组采样与可验证奖励。分段靠提示要求和双换行完成。

```math
\begin{aligned}
r_t^{\rm im}&=\log q(y_t\mid c_t)-\log\pi_{\rm old}(y_t\mid c_t),\\
r_t^{\rm info}&=\log q(y_t\mid c_t,h)-\log q(y_t\mid c_t),\\
r_t^{\rm hint}&=r_t^{\rm im}+r_t^{\rm info},\\
G_k&=\sum_{t\in S_k}r_t^{\rm info},\quad
 R_k=\sum_{i=k}^N\gamma^{i-k}G_i,\\
A_t&=r_t^{\rm im}+\alpha\frac{R_k-\mu_R}
 {(\sigma_R+\varepsilon)|S_k|}\qquad(t\in S_k).
\end{aligned}
```

$`c_t=(x,y_{\lt t})`$ 是题目和当下学生前缀，$`y_t`$ 来自采样策略 $`\pi_{\rm old}`$，$`q`$ 为冻结外部老师，$`h`$ 为附真值答案的模板。加减无提示老师的 log 概率即前三式。若有提示分布恰为按答案事件 $`A=a^\star`$ 做真实条件化，贝叶斯给出 $`r_t^{\rm info}=\log q(A=a^\star\mid c_t,y_t)-\log q(A=a^\star\mid c_t)`$。在一步内相邻 token 的两端相消，$`G_k`$ 可解释为该段答案后验的总增量。实际提示只是理想条件化的代理。$`S_k`$ 是第 $`k`$ 个有效段，$`N`$ 段，$`\gamma`$ 为折扣，$`\mu_R,\sigma_R`$ 为同一条轨迹的均值与总体标准差，$`\varepsilon`$ 防除零，$`\alpha`$ 配平。单段或方差为零时信息优势为零。长度归一保证同一步的信用被分给其 token。短段保留模仿项。

```math
\begin{aligned}
\rho_t&=\pi_\theta(y_t\mid c_t)/\pi_{\rm old}(y_t\mid c_t),\\
L_{\rm policy}&=-\mathbb E\,\mathrm{mean}_t
 \min[\rho_t A_t,\mathrm{clip}(\rho_t,1-\epsilon_l,1+\epsilon_h)A_t],\\
r(y)&=2\mathbf1[\mathrm{verify}(y)]-1,\quad
 A^{\rm II}(y)=\frac{r(y)-\mu_{\rm group}}{\sigma_{\rm group}+\varepsilon}.
\end{aligned}
```

$`\rho_t`$ 是新旧学生的词概率比，$`\epsilon_l,\epsilon_h`$ 为裁剪下上边距。固定每次 rollout 的信号，在正优势时限制把概率推得过高，负优势时限制压得过低。第二阶段 $`r(y)`$ 用规则核对最后答案，同题候选组的均值和标准差给 $`A^{\rm II}`$，广播给该条的全部 token。它沿用裁剪优化，失去逐词老师监督。

**本文推演。** 两步信息增益为 0、0.5，折扣 0.3 给回报 0.15、0.5。若只为理解相对标准化，均值 0.325、标准差 0.175，标准化为 −1 和 +1。较早一步虽收到正的原始回报，因低于同轨迹均值，其信息优势仍为负。这个反馈不估计「如果删除这一步会怎样」。

### 训练流程与对照

```text
学生每题生成八条分段解答，固定轨迹批
同老师分别对题目和带答案题目评分，计算模仿与信息差
将合格段的信息求和，反向折扣后按段归一化并广播
做裁剪策略更新，阶段结束后关掉老师、用题目验证器继续练
推理不用参考答案和教师
```

**原文事实。** Qwen3-4B/8B 的 non-thinking 学生，老师 Qwen3-30B-A3B-Instruct-2507（总 30B、激活 3B）。两阶段用 DeepMath 难度至少 6 的子集，批 64、采样 8、最大响应 16,384 token，温度 1，学习率 $`10^{-6}`$，$`\alpha=1,\gamma=0.3`$，信息段最短 10 token。16 张 80GB H100，附录表 6 给出 4B 的 140+180 步与 8B 的 240+200 步，单阶段与两阶段成本应分开比较。未给实际设备小时，未找到 DIGE 专用公开代码；Math-Verify 是可用的外部核验组件。

![DIGE 原论文表 1](assets/dige-table1.png)

**表 1，PDF 第 5 页。** 统一 non-thinking 测试九个任务，平均分对 4B 为 39.27→60.29→63.60，对 8B 为 42.25→61.94→64.02；它们分别对应初始、模仿阶段、强化阶段。4B 只用 GRPO 为 57.82，普通 OPD 57.61。阶段 II 总训练步数多于阶段 I，表 4 给各蒸馏基线追加 GRPO 的对照。表 2 的四任务里固定方案去掉未来折扣项后从 49.92 降到 49.01，表 3 里逐词模仿＋逐步信息优于两项都逐词。

![DIGE 原论文图 4](assets/dige-fig4.png)

**图 4，PDF 第 7 页。** 4B、关闭 thinking，横轴允许的样本数从 1 到 128，纵轴至少一次正确的比例。上为 AIME25，下为 LiveCodeBench v6，对比 OPD、OPCD 与 DIGE 阶段 I；曲线在不同采样区域之间的间距是覆盖率信号。**局限。** 双换行只能近似推理分段，未来信息相关性不能代替反事实信用；捷径由评判模型判断，分数随判定口径变化。

<a name="paper-encore"></a>
<a name="user-content-paper-encore"></a>

## 4. Why Use Rollouts Only Once? Encore: Efficient On-Policy Distillation with Anchored Rollout Reuse

**首发** 2026-12-15 · [论文](https://arxiv.org/abs/2612.20324) · [原 PDF v1](https://arxiv.org/pdf/2612.20324v1)

### 为什么可以重用答案

**原文事实。** 一批学生回答的生成和老师评分有时占掉八成时间。Encore 保存这批的生成策略概率及冻结老师目标，做多个学生遍历。每遍都用当前学生重算老师相对学生的 log 概率差，同时用当前概率和最初采样概率的比率做裁剪。每复用一遍省采样和老师评分，学生仍要前向和反传。论文用同一方案检验 OPD、G-OPD、Semi-OPD 和 OPSD，后两者的采样或 KL 口径不同。

![Encore 原论文图 1](assets/encore-fig1.png)

**图 1，PDF 第 1 页。** 上方标准 OPD 为四次优化各采一批，下面 Encore 用首批完成四遍。色块对应抽样、老师评分和更新，宽度来自基础学生实验时间。

### 概率比的作用域

```math
\begin{aligned}
r_t(\theta)&=\log q_t(y_t)-\log\pi_\theta(y_t\mid s_t),\\
\rho_t(\theta)&=\pi_\theta(y_t\mid s_t)/\pi_\phi(y_t\mid s_t),\\
J(\theta)&=\mathbb E_{\rm batch}\sum_t\min\!\left[
 \rho_t\bar r_t,\ \mathrm{clip}(\rho_t,1-\epsilon,1+\epsilon)\bar r_t
 \right].
\end{aligned}
```

$`s_t`$ 是题目与截至词 $`t`$ 的前缀，$`y_t`$ 是已生成 token，$`q_t`$ 是缓存老师目标，$`\pi_\phi`$ 是该批第一次的学生，$`\pi_\theta`$ 是当前学生。$`\bar r_t`$ 是本遍开头重算并停梯度的 $`r_t`$，$`\epsilon=0.2`$。正优势已增加超过上界、负优势已降低超过下界时，对应样本不再从那项继续得更新。首遍 $`\theta=\phi`$ 比率为 1，还原基础更新。常规 OPD 的差值就是逐词奖励，OPSD 的 top-16 前向 KL 用目标权重算各项，每项的比率仍相对第一次的学生。

```math
\begin{aligned}
F(\phi,\theta)&=\mathbb E_{y\sim\pi_\phi}\sum_t
 D_{\rm KL}(\pi_\theta(\cdot\mid s_t)\Vert q_t),\\
\|g(\theta,\theta)-g(\phi,\theta)\|&\le
 2G\sum_t\min(1,\sqrt{D_t/2}),\\
D_t&=\mathbb E_{y\sim\pi_\phi}\sum_{j\lt t}
 \log\frac{\pi_\phi(y_j\mid s_j)}{\pi_\theta(y_j\mid s_j)},\\
\mathrm{speedup}(K)&\simeq K/[1+(K-1)(1-f)].
\end{aligned}
```

固定 $`s_t`$、分布全支持且忽略剪裁，期望中的 $`\pi_\phi\rho_t`$ 正好替换为 $`\pi_\theta`$，当前重新计算的 log 差使梯度成为该处反向 KL 的负梯度。$`g=\nabla_\theta F`$，$`G`$ 是每个状态的梯度范数上界，$`D_t`$ 为旧新策略前缀联合分布的 KL。逐位置比较期望得到两倍总变差乘梯度上限，由 Pinsker 将总变差上界换成根号项。剪裁不硬性约束全轨迹的 KL，这个界也不替代之。$`K`$ 为遍数，$`f`$ 是首次采样与老师评分耗时占比，第一遍成本归一为 1，后续每遍只需约 $`1-f`$。

**本文推演。** 若某词首次概率 0.20、现在 0.25，正反馈下比率 1.25 已超过 1.2，上推被剪掉。从 0.20 到 0.23 比率 1.15，仍可更新。若 $`f=0.8`$，同样四遍分别生成四批要 4 个单位，复用为 $`1+3(0.2)=1.6`$，约快 2.5 倍。

### 数据、实验与成本

```text
从最新学生采样一批，记录初始概率和老师的目标
每一遍重新计算当前学生概率及 log 概率差
始终用第一次的学生概率作为剪裁分母
做满 K 遍再生成一批；部署用更新后的学生
```

**原文事实。** Qwen3-1.7B-Base 与关闭 thinking 的 1.7B 为学生，OPD 等用 Qwen3-4B-Instruct-2507，OPSD 用初始学生加参考解当教师。DAPO 14,116 道英文数学题，批 64×8，基础／非 thinking 上限 16,384／4,096。OPSD 用 OpenThoughts 解答数据、批 32×1、上限 1,024。全参数 AdamW，范数裁剪 1.0，四张 96GB GPU，单遍基线基础模型 OPD 70.7 GPU 小时，非 thinking OPD 14.3，OPSD 均值 1.3。表 5 给遍数与学习率，表 6 给成本组成。未找到作者专用代码。

![Encore 原论文表 2](assets/encore-table2.png)

**表 2，PDF 第 5 页。** 相同总遍数下比较 AIME24、AIME25、AMC23 的平均分和加速。基础学生 OPD 单遍 21.0，2 遍 21.1、快 1.76 倍，8 遍 19.5、快 4.39 倍。OPSD 单遍 26.5、2 遍均值 27.0，4/8 遍只有 23.1/21.0，种子数也由四减到二。OPSD 在四遍和八遍时的分数下降，限制了加速结论的适用范围。

![Encore 原论文图 3](assets/encore-fig3.png)

**图 3，PDF 第 7 页。** 左两图为回答平均长度随训练变化，中图是八遍时与采样学生的序列 KL，右图是相对单遍的最终准确率差。无锚八遍比单遍低 14.0 点，带锚低 1.6 点。该消融使用每遍一个优化更新，与表 2 的四更新协议不同。另在等 72 遍的 GRPO，增益从单遍 +7.4 掉至八遍 +0.7。**局限。** 多遍假定旧前缀仍接近当前状态分布，短回复、自蒸馏和稀疏奖励可能更快耗尽有用信息，未跨环境验证。

<a name="paper-sumeru"></a>
<a name="user-content-paper-sumeru"></a>

## 5. Sumeru-4B: Pushing the Frontier of Scientific Reasoning at 4B Scale

**首发** 2026-12-15 · [论文](https://arxiv.org/abs/2612.22238) · [原 PDF v1](https://arxiv.org/pdf/2612.22238v1) · [作者列出的模型入口](https://modelscope.cn/models/AI4SGI/Sumeru)

### 先保住探索，再组合专家

**原文事实。** 约一万条证明数据让小模型更会推导，连续做 SFT 后训练熵明显下滑。作者把证明 SFT 模型冻结，从同一个基底重开学生，在在线蒸馏里加当前学生的熵奖励。再从共享检查点训练物理、数学、化学与生物、科学编程四个专家，其中物理 RL 保存两个不同长处的检查点。最终先实测每个专家擅长哪些题，固定每题一个老师。保留初始 ER-OPD 检查点作第五位证明老师。推理为一个稠密 4B 模型。

![Sumeru 原论文图 2](assets/sumeru-fig2.png)

**图 2，PDF 第 6 页。** 左侧列证明和科学数据，中间从 ER-OPD、专科 RL 到整合三步，右侧示例按各老师通过率配题。同一个问题上教师选择在训练前完成，学生实际生成后才由分配到的老师评词。

### 共享桶、熵与多教师目标

```math
\begin{aligned}
B_t&=\mathrm{TopK}_{20}(\pi_{\rm old}(\cdot\mid h_t))\cup\{\bot\},\\
p(\bot)&=1-\sum_{a\ne\bot}p(a),\quad H(p)=-\sum_{a\in B_t}p(a)\log p(a),\\
A_t^q(a)&=\mathrm{sg}[\log q_t(a)-\log p_{{\rm old},t}(a)],\\
r_t(a)&=p_{\theta,t}(a)/p_{{\rm old},t}(a),\\
J_\beta(\theta;q,D)&=\mathbb E_{x\sim D,\ y\sim\pi_{\rm old}}
 \mathrm{mean}_t\bigg[
 \sum_{a\in B_t}p_{{\rm old},t}(a)\min(r_t A_t^q,
 \mathrm{clip}(r_t)A_t^q)+\beta H(p_{\theta,t})\bigg],\\
J_{\rm MOPD}(\theta)&=\sum_{j=1}^5\rho_j J_0(\theta;q_j,D_j^{\rm adv}).
\end{aligned}
```

$`h_t`$ 为题目与已生成前缀，$`B_t`$ 用旧学生 top-20 加尾桶 $`\bot`$，老师 $`q_t`$ 与旧新学生 $`p_{{\rm old},t},p_{\theta,t}`$ 都在相同位置合并剩余质量。$`a`$ 是某个桶，$`\beta`$ 为熵系数，$`A_t^q`$ 用冻结的 log 概率差。$`r_t`$ 进入裁剪的训练目标，按轨迹有效位置平均。未裁剪且新旧学生重合时，逐桶求和给反向 KL 的负梯度，概率的 score 均值为零。$`q_j,D_j^{\rm adv},\rho_j`$ 为老师、固定题集和混合权，$`\sum_j\rho_j=1`$。最后一阶段 $`\beta=0`$、裁剪 0.2，只有被指派的老师为该题供反馈，无额外 RL 奖励。

**推导。** 固定一个前缀和桶集合，最小化 $`D_{\rm KL}(p\Vert q)-\beta H(p)`$，将目标展开成 $`(1+\beta)\sum_a p(a)\log p(a)-\sum_a p(a)\log q(a)`$。加上概率和约束后逐项求导，得到 $`p^\star(a)\propto q(a)^{1/(1+\beta)}`$，对应软化温度 $`1+\beta`$。论文多遍优化时用了冻结旧优势，未裁剪代理相对等梯度缩放的教师软化另含旧策略漂移项，所以不能只把老师温度改成 1.5 就当作完整复现。

域内 RL 用长度归一的 GSPO 比率 $`s_i=[\pi_\theta(y_i\mid x)/\pi_{\rm old}(y_i\mid x)]^{1/|y_i|}`$，$`i`$ 索引同题候选，$`|y_i|`$ 为回复词数。把独立核验的原始回报 $`R_i`$ 在同题组内减均值、除标准差，所得优势用于裁剪 $`s_i`$。论文分别用可核验子答案、评分细则与科学程序测试给领域奖励。证明 SFT 对参考目标做带掩码的逐词负对数似然。

**本文推演。** 把候选简化为两个桶，老师概率 0.9/0.1。取 $`\beta=0.5`$，最优概率比从 9 降到 $`9^{2/3}\approx4.33`$，第一桶约 0.812，第二桶有更多机会。若某题甲、乙专家 16 次分别对 11、7 次，将该题路由给甲，不代表甲在整个学科上更强。

### 数据、算力与证据

```text
用约一万条证明和证明判断样本训练证明老师
新学生从同基底开始，采自己的轨迹做带熵的 top-20 加尾桶 OPD
由共享检查点用领域奖励训练专家
离线评测专家处理每道候选题的成功频次，为题集固定老师
合并阶段对学生的新轨迹做所分配老师的 OPD；部署不用老师
```

**原文事实。** 底座与专家是 Qwen3.5-4B，另在 Qwen3.5-35B-A3B 上检验 ER-OPD。证明语料 5,238 条解题与 4,762 条审阅题，证明 SFT 1,500 步、批 128。学生 ER-OPD 批 256 题、每批四更新、$`\beta=0.5`$，初始共享检查点取 60 批即 240 更新，生成上限 32K。MOPD 批 128×1、每批四更新、文本上限 64K，科学代码多轮上下文最长 256K。域内数据按子题、评分细则和程序测试组织，配题开发对照用 4,000 道人工分配题。未给可核算的总设备小时或完整集群成本。首版给出项目、GitHub 和模型入口，检查时 GitHub 与主页返回 404，Hugging Face 未公开读取；ModelScope 有页面，未核实可下载权重及训练文件。

![Sumeru 原论文图 7](assets/sumeru-fig7.png)

**图 7，PDF 第 15 页。** 三图用 400 次更新做相同进度比较，纵轴依次是四套均分、桶熵、未加熵项的 OPD 损失。最后节点普通 OPD 25.29%，$`\beta=0.5`$ 为 29.19%；末 50 更新平均熵 0.190 对 0.512 nats。每设定只有一次训练，评估有四次解码重复，不能当成四次独立训练。

![Sumeru 原论文表 1](assets/sumeru-table1.png)

**表 1，PDF 第 12 页。** 四个任务对六个共同检查点平均，手配题 Vanilla 与 RelativeADV 50.39/50.44；按实测优势配题后 51.81/51.68。该范围内，配题差值比换目标大。原表 2 中底座到最终模型，FrontierScience-Olympiad 42→59，IMO-ProofBench 20.4→44.4，SciCode 11.6→32.51。原表 3 中最强专业老师在 ProofBench 47.27，仍高于整合模型。**局限。** 配题效果依赖离线有限采样及可用评审，科学任务上的模型判分可能随提示或裁判改变。这些数字只覆盖论文列出的评测设置。

## 补基础

- 先理解学生自己访问的状态如何决定蒸馏信号。 [Thinking Machines Lab 的 OPD 文章](https://thinkingmachines.ai/blog/on-policy-distillation/) · [GKD 原论文](https://proceedings.mlr.press/v235/agarwal24a.html) · [TRL 蒸馏训练器文档](https://huggingface.co/docs/trl/distillation_trainer)
- 概率比、裁剪、组内标准化可以对照基础资料。 [PPO 原论文](https://arxiv.org/abs/1707.06347) · [TRL GRPO 文档](https://huggingface.co/docs/trl/grpo_trainer) · [Qwen GSPO 作者博客](https://qwenlm.github.io/blog/gspo/)
- 本期使用的公开数据与验证组件。 [DAPO](https://dapo-sia.github.io/) · [DeepMath-103K](https://huggingface.co/datasets/zwhe99/DeepMath-103K) · [Math-Verify](https://github.com/huggingface/Math-Verify)
