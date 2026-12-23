# OPD / OPSD 论文精读 · 2026-12-23

## 先读这五篇

**Jupiter。** 教师偷看参考答案后，常常跳过学生最难学会的那一步。作者先训练教师，让它既答对又不能提前引用自己还没推出的结果，再比较三种教法：给学生批改它自己的草稿，让学生模仿筛过的解答，以及先用筛过的解答训练一位看不到参考答案的教师，再请它批改草稿。[跳到精读](#user-content-paper-jup)

**SelfSCRIBE。** 只让教师批改学生的代码，无法知道教师自己写出的程序能否通过测试。作者让教师也答题，用同题通过的程序替换失败样本，把成功解法保存起来供后续训练，并将更多尝试和训练权重给难题。最后用缓慢跟随学生的教师提供每一步的词元概率，定期重置以减少长期漂移。[跳到精读](#user-content-paper-scribe)

**WorldOPD。** 读一份历史操作记录，练不到自己失手后会见到的画面。作者让教师先设计世界、规则和任务，再根据学生每一步实际操作更新模拟世界。教师凭借规则和成功条件，在学生走出来的路径上逐步指导。训练完成后，让学生到独立环境里检验这一套练习是否能迁移。[跳到精读](#user-content-paper-world)

**ConfluxNav。** 会听路标、会找物体、会跟人是三种不同能力。作者先分别练出专长教师，再让一台学生机器人实际尝试三类任务。它在哪类任务遇到转折、停下或失手，就由对应教师在同一个决策点打分。训练对极端分数做限幅，也试了更小的学生能保住多少能力。[跳到精读](#user-content-paper-conflux)

**Stronger, Yet Not Better。** 学生先补课更多、老师答对更多，最后蒸馏成绩仍可能更差。作者分别查教师能否补上学生会错的题、两者在学生草稿上会不会做出相近的下一步。短热身阶段，他们让监督训练多关注两者对下一步的判断接近的地方，然后沿用原有自蒸馏流程。[跳到精读](#user-content-paper-init)

**选题范围。** 北京时间 2026-11-23 至 2026-12-23 09:15，入选 5 篇。首发采用 arXiv 类别首次公告日期，均为 2026-12-22。清单提供 UTC 与北京时间的 v1 提交时间、规范链接及图表来源。SelfSCRIBE 直接比较并改变了 SDPO 的采样位置，适合作为对照阅读。

<a name="paper-jup"></a>
<a name="user-content-paper-jup"></a>

## 1. Judging the Thinking Pattern Enables Self-Distillation on Hard Reasoning Tasks

首发 2026-12-22 · arXiv:2612.35406 v1 · [摘要](https://arxiv.org/abs/2612.35406) · [原 PDF](https://arxiv.org/pdf/2612.35406v1)

### 原文事实 · 问题与机制

Jupiter 研究难数学和竞赛编程。参考解答能帮有特权信息的教师答对，但教师可能直接锁定答案，再为它补推导。初学者可以想象老师把答案纸翻过来看到了「9」，接着只解释为什么 9 行得通，却跳过怎么排除 8。作者让同一个基础模型当冻结裁判，逐项检查是否引用外部解答、先宣告答案、用未推出的目标值做检查，或给出论证不支持的结论。编程调整最后几类检查，包括要求手工走过示例。先训练特权教师，再对比直接 OPSD、在通过筛选的教师文本上 SFT、以及 SFT→OPD。第三条路线的评分教师只看题和前缀。

![Jupiter 教师训练及三条学生路线](assets/jup-fig1.png)

原文图 1。按 (a) 到 (c) 读。先看参考答案如何改变推导，再看裁判和教师训练怎样接到学生训练。三条分支的可比成绩以表 2 为准。[原文图 1](https://arxiv.org/pdf/2612.35406v1#page=2)

### 公式、推导与数值例子

教师生成轨迹 $`y`$，题为 $`x`$，参考为 $`c`$。令 $`y_{\lt t}`$ 为第 $`t`$ 步之前的词元，$`\pi_\phi`$ 为正在训练的教师，$`\pi_{\rm start}`$ 为教师训练的冻结起点。论文式 4、5 与附录 E 给出

```math
\begin{aligned}
\rho_t&=\frac{\pi_{\rm start}(y_t\mid x,y_{\lt t})}{\pi_\phi(y_t\mid x,c,y_{\lt t})},
&\kappa_t&=\rho_t-1-\log\rho_t,\\
G(x,y)&=\exp(-\lambda|\{t:\kappa_t>3\}|)\min(1,|y|/L(x)),\\
r(x,y)&=R(x,y)G(x,y)J(x,y).
\end{aligned}
```

$`R`$ 是最终答案或测试判定，$`J`$ 是所有裁判检查均通过的二值门控，$`|y|`$ 是长度，$`L(x)`$ 是学生尝试的中位长度（封顶 8000），$`\lambda=0.019`$。计数项专门惩罚显著分歧的位置。本文推演：在固定前缀按教师分布取期望，概率比的期望是 1，故 $`\mathbb E[\kappa_t]=D_{\rm KL}(\pi_\phi\Vert\pi_{\rm start})`$，这解释了估计器为什么非负且能测两者差异。两个位置超阈值且长度为中位长的一半时，$`G\approx0.481`$。若答对却触发一项裁判，$`r=0`$。GRPO 使用同题组内中心化、标准化的奖励作优势。$`i`$ 为轨迹号，$`\sigma_r`$ 为同组奖励标准差，$`\mu_r`$ 为组均值，$`u_{it}`$ 为新旧策略对同一已采词元的概率比，$`l,u`$ 是概率比的剪切边界。方差为零时，该组没有相对学习信号。

```math
A_i=(r_i-\mu_r)/\sigma_r,\qquad
\max_\phi\,\mathbb E_{i,t}\min\{u_{it}A_i,\mathrm{clip}(u_{it},l,u)A_i\}.
```

从原始策略梯度的优势乘对数概率形式出发，用概率比重用同批旧样本，再取两项较小值，可抑制对已有高优势行为的一次性大幅提升。论文教师 RL 无额外 KL。式 4 评价教师整条轨迹，后续学生蒸馏用的是逐词元分布。

写 $`p_t,q_t`$ 为同一学生前缀上的教师和学生分布，$`v`$ 为词元，$`D_{\rm KL}(p\Vert q)=\sum_v p(v)\log[p(v)/q(v)]`$。直接 OPSD 令 $`m_t=(p_t+q_t)/2`$，最小化词元平均或求和形式的

```math
D_{\rm JS}(p_t,q_t)=\tfrac12D_{\rm KL}(p_t\Vert m_t)+\tfrac12D_{\rm KL}(q_t\Vert m_t).
```

附录 C 中 SFT→OPD 用反向 KL $`D_{\rm KL}(q_t\Vert p_t)`$。二者都在学生的前 100 候选外加一个尾部概率桶上算。SFT 则在教师写出的前缀上最小化 $`-\sum_t\log q_t(y_t)`$。本文推演：若教师给两个词元的概率是 0.8 和 0.2，学生是各半，反向 KL 为约 0.223 nats。学生在自己访问的状态上提高第一个词的相对权重。

### 实现、成本与实验

```text
sample teacher traces with references
update teacher with group-relative advantages from R * G * J
keep up to two verified judge-passing traces per problem
compare SFT, frozen privileged teacher OPSD, and SFT-teacher OPD
during either OPD route, sample new student continuations before scoring
```

Qwen3-4B-Instruct-2507 同时提供学生、教师初始权重和冻结裁判。数学从 InT、POPE、Polaris 清理后筛 750 道基础模型 64 抽全错的题，650 训练、100 留出。Codeforces 留下 2635 道 16 抽全错题，2535 训练、100 留出。数学 OOD 用 AIME 2025、AIME 2026 与 HMMT Nov 2025，代码用 LiveCodeBench v6 的 131 题。训练各单节点 8 张 H100，教师数学 GRPO 热身 100 步后再训练 100 步，编程训练 150 步。SFT 5 轮，直接 OPSD 100 步，SFT→OPD 蒸馏 10 步。原文给了步数与学习率，端到端耗时和 GPU 小时没有披露。测试时只有普通题目，答案校验用最终结果或测试用例。

![Jupiter 教师训练曲线](assets/jup-fig4.png)

原文图 4。每个检查点抽 400 条带参考信息的域内轨迹。(a) 的分母是正确轨迹，(c) 的分母是所有轨迹，(b) 是正确训练轨迹的词元分数中位数。合读可区分「正确解答更像可学习示范」和「这种示范在全部样本中变多」。[原文图 4](https://arxiv.org/pdf/2612.35406v1#page=9)

![Jupiter 数学基线与主结果](assets/jup-table2.png)

原文表 2。4B、每题抽 32 次、每次最多 16,384 词元。硬题 pass@16 在 GRPO 200 步为 23.0%，Jupiter 三条路线依次为 34.8%（直接 OPSD）、43.1%（SFT）与 37.2%（SFT→OPD）。域外平均 pass@1 中，GRPO 100 步为 51.4%，未经裁判训练的 OPSD 为 24.3%，三条路线为 52.3%、53.0%、52.5%。附录消融中，仅过滤未训练教师的 SFT 硬题 pass@16 为 40.0%、域外 pass@1 为 40.9%。这些比较检验裁判筛选与教师学习的共同作用。本文推演：若从 $`n`$ 个样本中有 $`c`$ 个正确，无放回抽 $`k`$ 个时全部错误的组合比为 $`\binom{n-c}{k}/\binom nk`$，故至少一次成功的估计取其补集。[原文表 2、表 5](https://arxiv.org/pdf/2612.35406v1#page=9)

**局限与复现。** 裁判规则来自所选任务的错误样式，跨领域需要重新检查；少数成功样本会改变难题筛选。全文与抽样细节已核对，未定位作者训练仓库，也未重跑实验。复现优先核对难题划分、裁判阈值和等长抽样预算。

<a name="paper-scribe"></a>
<a name="user-content-paper-scribe"></a>

## 2. SelfSCRIBE: Self-Distillation Policy Optimization from Verified Teacher Rollouts

首发 2026-12-22 · arXiv:2612.34439 v1 · [摘要](https://arxiv.org/abs/2612.34439) · [原 PDF](https://arxiv.org/pdf/2612.34439v1)

### 原文事实 · 问题与机制

基线 SDPO 从学生轨迹找同题成功解或测试反馈，给带特权上下文的教师，然后请它在学生前缀上重评分。SelfSCRIBE 增加教师整条采样：先编程、再跑测试，通过的教师样本优先提供监督。不通过时从同题通过的教师样本等概率补一个。全组无通过则保留各自轨迹。它沿教师所写的前缀算损失，学生的在线采样用于生成特权上下文。其余改动是按题难度分配预算和权重、成功记忆、周期重置教师，以及用 GefenMuon 更新隐藏层二维矩阵。初学者可将这视作先让助教交一份可执行的答案并过测试，再把题目和助教写到一半的答案交给学生练习预测下一步。

![SelfSCRIBE 原算法](assets/scribe-algo1.png)

原文算法 1。原文在算法中给出整体流程。按学生采样、上下文拼接、教师采样与替换、优化及 EMA 顺序读，每批刷新样本。[原文算法 1](https://arxiv.org/pdf/2612.34439v1#page=7)

### 损失、数据分配与算例

$`x`$ 是题，$`i`$ 是同题样本槽，$`c_i`$ 是该槽特权上下文，$`\hat y_i\sim\pi_T(\cdot\mid x,c_i)`$ 是教师作答，$`P=\{j:r(x,\hat y_j)=1\}`$ 为通过槽集合。取源槽 $`s(i)=i`$（通过或 $`P`$ 为空），其余 $`s(i)\sim\mathrm{Uniform}(P)`$。令 $`h_{it}=\hat y_{s(i),\lt t}`$ 为被选教师轨迹的前缀。

```math
\mathcal L=\mathbb E_{x,\hat y}\sum_i\sum_t w_x
D_{\rm KL}\bigl(\pi_S(\cdot\mid x,h_{it})\Vert
\pi_T(\cdot\mid x,c_{s(i)},h_{it})\bigr).
```

$`\pi_S,\pi_T`$ 分别是学生与无梯度教师。求和覆盖有效词元，反向 KL 对学生加权，并把 top-K 之外合并成尾部桶。通过信号 $`r`$ 用于筛选，损失没有独立的 RL 策略梯度。本文推演：若三份教师输出只有第 2 份通过，三个槽改为同一第 2 份轨迹及原上下文，监督方向一致，独立样本数仍只有一份。

设 $`\hat p_x=S_x/T_x`$ 为累计成功数除以尝试数，$`\epsilon`$ 防止除零，$`u_x=1/\sqrt{\max(\hat p_x,\epsilon)}`$。分配 $`n_x\propto u_x`$，裁到 3–16、固定总样本 $`N=\sum_x n_x`$，未见题先给 8。每个槽的权重为

```math
w_x=u_x/\bar u,\qquad \bar u=\tfrac{1}{N}\sum_x n_xu_x.
```

按槽加权的平均恰好为 1，因为 $`\sum_x n_xw_x=N`$。本文推演：两题通过率 1/16、1/4 且未触发上下限时，尝试数比与槽权重比各为 2:1，整体监督量近似 4:1，实际还受长度影响。教师参数 EMA 更新 $`\bar\theta\gets(1-\rho)\bar\theta+\rho\theta`$，$`\rho=0.01`$，周期重置为学生权重。无重置时，年龄 $`k`$ 的权重为 $`\rho(1-\rho)^k`$，平均滞后约 99 步。原文周期重置缩短实际滞后。优化器用动量、五步 Newton–Schulz 正交化并对矩阵尺寸缩放；嵌入、输出头和归一化权重仍用 AdamW。

```text
allocate trials and token weights using accumulated pass rates
student: generate and test, update same-question success memory
teacher: condition on current feedback or memorized passing solution
teacher: generate, test, and replace failures where a sibling passes
fit reverse KL on selected teacher prefixes, then update or reset EMA
```

### 实验、代价与边界

题集是 LiveCodeBench v6 的 131 道 2025 年 2–5 月题。所有运行固定随机拆一半测试做训练验证器，仍在同一批题上用完整测试，每题验四次，共 524 个答案。留出能力用 IFEval 和 MMLU-Pro。Qwen3-8B 与 1.7B 各跑三种子 400 步。8B 用 4 张 B300，平均墙钟每步 SelfSCRIBE 237 秒、SDPO 113 秒，完整平均约 32 对 18 小时。1.7B 用单张 B300，416 对 253 秒，约 58 对 36 小时。单步和整段统计取作者原值，分母可能有额外评测开销。

![SelfSCRIBE 主实验](assets/scribe-fig3.png)

原文图 3。先看 LCBv6 能力曲线，再看两个留出能力组成的记忆率。末步 8B 的代码通过率与记忆率为 55.0% / 98.2%，SDPO 为 51.5% / 87.1%；1.7B 为 41.5% / 95.3%，SDPO 为 35.4% / 90.1%。记忆率是两项相对基座成绩的乘积，波段是种子标准差。[原文图 3、表 1](https://arxiv.org/pdf/2612.34439v1#page=2)

![SelfSCRIBE 五项去除消融](assets/scribe-fig6.png)

原文图 6。同一 8B 条件每列移除一项，上排读 LCBv6、下排读 IFEval，绿橙为三个成对种子均值。去掉自适应分配让 8B IFEval 低 2.2 个百分点。训练与 LCB 验证问题重合，适合判断同题通过隐藏测试的变化。作者提供优化器和提示设置，未定位训练代码。延迟比较是等步数，不能从该实验判断等墙钟预算谁更好。[原文图 6、复现实验设置](https://arxiv.org/pdf/2612.34439v1#page=12)

<a name="paper-world"></a>
<a name="user-content-paper-world"></a>

## 3. WorldOPD: On-Policy Distillation for Agents in Teacher-Simulated Worlds

首发 2026-12-22 · arXiv:2612.33946 v1 · [摘要](https://arxiv.org/abs/2612.33946) · [原 PDF](https://arxiv.org/pdf/2612.33946v1)

### 原文事实 · 有状态的模拟

Agent 的动作会改变下一次观察。只从历史记录里的每回合起点采样，虽然回合内前缀由学生生成，下一轮起点仍可能来自旧轨迹。WorldOPD 让教师同时负责三个角色：写任务环境，按规则运行学生动作，最后为每条学生轨迹打逐词元的分布分数。教师知道初始状态、交互规则和完成条件，学生看到任务、公开动作接口及逐轮观察。

![WorldOPD 教师模拟与评分架构](assets/world-fig2.png)

原文图 2。沿上方看世界和任务生成，沿中间看学生行动、教师状态更新和观察返回，沿下方看同一批学生前缀进入前向 KL。对照图 1 的历史重放，观察来源决定学生错误是否会影响后续练习。[原文图 2](https://arxiv.org/pdf/2612.33946v1#page=3)

### 公式、流程与算例

给定领域 $`\delta`$，教师生成世界 $`\omega=(\iota,w,z_0,o_0)`$，分别为动作接口、规则、初始状态、初始观察，随后生成可达且初始未满足的任务 $`(x,c)`$。$`G_\phi`$ 为教师生成器，$`h_t`$ 为当前学生历史，$`a_t`$ 为它的语言响应，$`b_t`$ 为可执行动作，$`\bar h_t`$ 只保存动作与公开观察。

```math
\begin{aligned}
\omega &\sim G_\phi(\cdot\mid\delta),\qquad
(x,c)\sim G_\phi(\cdot\mid\omega,\delta),\\
a_t &\sim \pi_\theta(\cdot\mid h_t),\qquad b_t=\mathrm{act}(a_t),\\
(\Delta z_t,o_{t+1},e_t)&\sim T_{\rm env}(\cdot\mid\omega,c,z_t,\bar h_t,b_t),\\
z_{t+1}&=\mathrm{Apply}(z_t,\Delta z_t),\qquad
h_{t+1}=(h_t,a_t,o_{t+1}).
\end{aligned}
```

$`\Delta z_t`$ 是状态补丁，$`e_t`$ 是终止标记，$`T_{\rm env}`$ 是教师扮演的转移模型。若前置条件不满足，模拟器返回失败并保留受影响状态。令 $`s=(h_t,a_{t,\lt j})`$ 是第 $`j`$ 个词元之前的真实学生前缀，$`\kappa=(z_0,w,c)`$ 是特权上下文，$`d_B`$ 是批内前缀的经验分布，重复访问也计入。教师概率记 $`p_\phi(v\mid s,\kappa)`$，学生为 $`q_\theta(v\mid s)`$。

```math
\begin{aligned}
\ell_\phi(s)&=\sum_v p_\phi(v\mid s,\kappa)
\log\frac{p_\phi(v\mid s,\kappa)}{q_\theta(v\mid s)},\\
\mathcal L_{\rm OPD}&=\mathbb E_{s\sim d_B}\ell_\phi(s),\\
\mathcal L_{\rm joint}&=\mathcal L_{\rm GRPO}(\theta;B)+
\lambda\mathbb E_{s\sim d_B}[m(s)\ell_\phi(s)] .
\end{aligned}
```

前向 KL 展开后，第一项 $`\sum_v p_\phi\log p_\phi`$ 对学生参数为常数，更新等价于按教师概率加权的交叉熵。联合试验令 $`m(s)=1`$ 只在模拟前缀上开蒸馏，混合批次的真实与模拟轨迹均进入 GRPO 奖励学习，论文所用比重与系数分别为 0.5 与 1。纯 WorldOPD 只用第一条蒸馏式。本文推演：实验台上学生按「读取温度」而从未加热，模拟器反馈仍是初始态，教师建议「先加热」的概率 0.8 对学生的 0.5，若只看两选项，KL 约 0.193 nats。错误自然产生了一个新的练习点。

```text
generate world rules and candidate tasks, then keep the task pool fixed
reset to initial state for each rollout
repeat: student acts, teacher applies state patch and returns observation
score each fresh student token prefix with hidden world context
update student by forward KL; repeat under its new policy
```

### 原始对比、训练成本与局限

![WorldOPD 跨环境基线与消融](assets/world-table2.png)

原文表 2。每种方法 512 个训练实例，分别用 Qwen3-8B→1.7B 和 14B→4B，目标环境为 ALFWorld、TextWorld Cooking、ScienceWorld。平均 Score 从 6.29 到 15.10，以及 18.72 到 34.95。4B 的单环境 OPD 中最大平均 Score 是 32.33；改用教师轨迹的 W-replay 是 31.51，换成外域模拟的 W-ood 是 33.35。沿表的 Score 与 Success 两列分开读，ALFWorld 两者定义相同，另外两项允许局部得分。[原文表 2](https://arxiv.org/pdf/2612.33946v1#page=4)

![WorldOPD 同等累计步数迁移实验](assets/world-fig4.png)

原文图 4。横轴是目的环境里的适应轮数，圈标记与直接目的环境 OPD 相同的累计训练步数。4B 模拟预训练随后可以从同一权重向三个环境分支。跨任务联合训练与此图对应的适应是不同实验。[原文图 4](https://arxiv.org/pdf/2612.33946v1#page=6)

数据从 128 个生成世界各取 4 个任务。作者提供 5 轮、AdamW、学习率 $`10^{-6}`$、最多 8 张 H20 和 top-16 蒸馏相关配置。表 4 给 1.7B 每轮监督 72K 词元、17.7 分钟，4B 为 68K、24.2 分钟。教师生成任务池和模拟调用的端到端总 GPU 小时没有明确披露。推理时学生在目标环境自己行动。模拟器状态一致性、现实中遗漏的规则、以及生成任务覆盖面都影响迁移。代码搜索与原文链接未定位到作者训练实现，复现时应保存世界定义、状态补丁、验证日志及环境重置的随机种子。[原文表 4 和配置](https://arxiv.org/pdf/2612.33946v1#page=5)

<a name="paper-conflux"></a>
<a name="user-content-paper-conflux"></a>

## 4. ConfluxNav: Unifying RL Specialists via On-Policy Distillation for Generalist Embodied Navigation

首发 2026-12-22 · arXiv:2612.34907 v1 · [摘要](https://arxiv.org/abs/2612.34907) · [原 PDF](https://arxiv.org/pdf/2612.34907v1) · [作者项目页](https://luoac.github.io/ConfluxNav-web/)

### 原文事实 · 专长与决策路由

在 Habitat 里，找椅子、按文字路线走、跟住行人各有不同的奖励。共享 SFT 后，作者从同一 4B 底座分别训练三位冻结 RL 教师。学生从自己的 SFT 初始化出发，按数据集抽固定配额，独立行动；把途中的保留决策位置交给该来源的唯一教师评分。共享动作词表把航路点等动作表示成离散词元，学生可以降低模型大小。评估时不使用专长路由或教师。

![ConfluxNav 多教师 OPD 原架构](assets/conflux-fig5.png)

原文图 5。按 1–4 读：学生亲自走，事件选择器决定采哪些决策，同源教师重评分，然后以限幅的逐词元优势更新。不同教师在不同训练实例出现。[原文图 5](https://arxiv.org/pdf/2612.34907v1#page=8)

### 原文公式、梯度推导和奖励

实例为 $`\xi`$，路由到 $`\psi(\xi)`$。$`e`$ 是一个学生回合，$`S_e`$ 是保留决策集合，$`t`$ 为其中一个决策，$`j`$ 是该响应词元下标。$`x_{t,j}`$ 包含当前观察和已生成的动作响应前缀，$`y_{t,j}`$ 为学生采到的词元，$`N`$ 为所有有效词元数。

```math
\begin{aligned}
\delta_{t,j}
&=\log\pi_\theta(y_{t,j}\mid x_{t,j})
  -\log\pi_{\psi(\xi)}(y_{t,j}\mid x_{t,j}),\\
\ell_c(\delta)&=\begin{cases}
\delta^2/2,&|\delta|\le c,\\
c|\delta|-c^2/2,&|\delta|>c,
\end{cases}\\
\mathcal L_{\rm OPD}
&=\tfrac1N\sum_{e\in B}\sum_{t\in S_e}\sum_j\ell_c(\delta_{t,j}),\qquad c=3.
\end{aligned}
```

$`B`$ 是训练批次。固定一个前缀并令学生分布为 $`p`$、教师为 $`q`$，反向 KL 为 $`\mathbb E_p[\delta]`$。对词元分布求导会出现两项，一项是 $`\mathbb E_p[\delta\nabla\log p]`$，另一项是 $`\sum_v p(v)\nabla\log p(v)=\nabla\sum_v p(v)=0`$。在固定采到的词元上对平方损失求导，就得到第一项的样本估计 $`\delta\nabla\log p`$。限幅后，该乘数限制在 $`[-3,3]`$。本文推演：若 $`\delta=-4`$，损失为 7.5，梯度乘数为 −3，梯度下降会提高这个动作词元的概率。式 16 采用反向 KL 方向；式 17 是稳健的代理损失，且梯度不穿过采样出来的轨迹。

奖励只在教师 RL 阶段使用。路线跟随用 $`\exp[-\mathrm{DTW}(P,P^\star)/(3|P^\star|)]`$ 衡量学生路径 $`P`$ 与参考路径 $`P^\star`$，归一长度降低长路径偏差。把上面的路径保真度记为 $`\nu`$。令 $`\kappa(d;r,w)`$ 为停止门控距离核，$`d_T`$ 为终点距离。路线成功额外获 $`1+\nu`$，错误停止额外获 $`0.1\nu-0.25`$，其余获 $`0.1\nu-0.5`$，都叠加 $`0.5\kappa(d_T;9,2)`$。

物体导航的路径效率由初始最短距离 $`d_0`$ 除以 $`\max(d_0,L)`$，$`L`$ 为实际路长；停止门控的终点塑形与成功档或失败档合算。跟踪的质量和回报示意如下。

```math
\begin{aligned}
f_t &= v_t\,\chi_{\rm ang}(\theta_t)\chi_{\rm dist}(d_t),\\
m_t&=\frac{\sum_{i=1}^{10}\gamma^{i-1}
\exp[-(\epsilon_i^2+\lambda_m^2\phi_i^2)/(2\sigma_m^2)]}
{\sum_{i=1}^{10}\gamma^{i-1}},\\
R_{\rm EVT}&=\mathbf 1_{\rm success}-0.5\,\mathbf 1_{\rm collision}
+\tfrac{1}{T_{\rm norm}}\sum_{t=1}^{T_e}(0.7f_t+0.3m_t).
\end{aligned}
```

$`v_t`$ 为可见性，$`\theta_t,d_t`$ 为角度和距离，$`\chi`$ 在容许区间为 1，越界后按距离平方指数扣分。$`\epsilon_i,\phi_i`$ 分别为第 $`i`$ 个预测航路点相对地图最短路径参考的距离与方向误差，$`\lambda_m`$ 做单位换算，$`\sigma_m`$ 定宽，$`\gamma=0.8`$ 更看重近期航路点。$`T_e`$ 是实际决策数，$`T_{\rm norm}`$ 在提前终止时采用上限，少走不能抬高平均值。学生阶段的梯度来自教师分布，跟踪奖励不会再直接计算。新手可以想象学员看到人要出画面时练一次转向，老师只需在这一帧表明哪些转法好。

```text
initialize three specialist teachers with shared SFT
RL-train each teacher using its task reward, then freeze it
draw 128 source-stratified instances and one student episode each
keep at most 32 selected decisions per episode; mask padding
score sampled action tokens by routed teacher and update clipped K2
```

### 数据、图表和复现

路由为 R2R/RxR、HM3D v1/MP3D/HM3D-OVON、EVT-Bench DT，分别供指令、物体、跟踪教师。学生 4B、2B、0.8B 用相同流程。SFT 16 张 H100 约 22 小时；RL 每个专长用 8 张 RTX PRO 5000 Blackwell；MOPD 在 8 张 GPU 上学习率 $`10^{-6}`$，未明确披露该阶段墙钟。作者项目页连到 LightNav-0.5；完整训练复现实验脚本未核实。复现需统一训练与部署的动作词表、传感器配置及源配额。

![ConfluxNav 三个尺寸的全景 MOPD 实验](assets/conflux-fig8.png)

原文图 8。所有曲线为全景相机，按 R2R、MP3D 与 Tracking DT 三列看成功率，实心点定位报告权重。表 V 的 4B MOPD 三任务为 79.5% / 65.8% / 82.1%，相应单项专长 78.7% / 67.1% / 82.1%。表 VI 对比同时跑多任务 RL 的 74.2% 平均成功率，MOPD 为 75.8%；0.8B 对照为 66.3% 与 69.4%。多任务模型仍在 MP3D 丢给专家 1.3 个点，在 2B 跟踪丢给同尺寸多任务 RL 1 个点。[原文图 8、表 V 与表 VI](https://arxiv.org/pdf/2612.34907v1#page=13)

![ConfluxNav 相机条件与跟踪基线原表](assets/conflux-table4.png)

原文表 IV。分别读单目与多视角，以及 STT 和 DT 两种 EVT-Bench 协议。DT 单目 4B 跟踪 RL 专家成功率 84.2%，MOPD 81.7%；全景两者均为 82.1%。这说明相机条件改变了差值。覆盖仍受模拟数据、路由类别与现场相机的限制，且表 IV 的成功率、跟踪率和碰撞率是不同指标。[原文表 IV](https://arxiv.org/pdf/2612.34907v1#page=12)

<a name="paper-init"></a>
<a name="user-content-paper-init"></a>

## 5. Stronger, Yet Not Better: Demystifying Self-Distillation Initialization

首发 2026-12-22 · arXiv:2612.31820 v1 · [摘要](https://arxiv.org/abs/2612.31820) · [原 PDF](https://arxiv.org/pdf/2612.31820v1)

### 原文事实 · 能力与可学性

相同模型当学生和教师，学生只读题目，冻结教师可读参考解、标准答案或短提示。即使 SFT 热身的学生做对更多题，或换一种提示让教师成绩更高，最后自蒸馏后的排名也可能变化。作者将起点拆成 SFT 权重和教师上下文两项，控制后续训练。先测教师在哪些题能补学生，再测逐词元分歧。短热身里，两者在学生草稿上的下一步相近通常伴有更大的蒸馏收益。作者据此提出 LD-SFT，只在热身时重新分配人工监督词元的权重。

![OPSD 初始化研究的原框架](assets/init-fig1.png)

原文图 1。先看左侧如何更换热身模型与教师信息；再看如何测互补性和分歧，最后看权重如何进入 SFT。实测终点以图 12 和表 1 为准。[原文图 1](https://arxiv.org/pdf/2612.31820v1#page=1)

### 指标、损失与推导

设 $`N`$ 道题、教师上下文方案 $`r`$，$`a_i^{T_r},a_i^S`$ 分别是教师和学生在题 $`i`$ 的多次采样成功率。$`A_r`$ 是平均优势，$`R_r`$ 是把题目按学生失手概率归一化后的教师补救分。

```math
A_r=\tfrac1N\sum_{i=1}^N(a_i^{T_r}-a_i^S),\qquad
R_r=\sum_i \frac{1-a_i^S}{\sum_j(1-a_j^S)}a_i^{T_r}.
```

当学生仍有错题时，补救权重相加为 1。本文推演：学生两题的成功率是 0.2、0.8，教师方案甲为 0.9、0.5，乙为 0.6、0.8；两者平均优势均为 0.20，补救分分别为 0.82 与 0.64。遇到最容易失手的地方，甲给出的可用信息更多。若学生所有题都已达 100%，分母为 0，需要把补救分视为无定义。

令 $`p^S_t,p^T_t`$ 为同一前缀上的学生和特权教师下一词元分布，后者有额外信息 $`z`$。学生在普通题目上采样出长为 $`L`$ 的轨迹。论文式 1 写成对每个样本有效长度平均的分歧，本文实验用全词表反向 KL。它对学生概率高但教师认为不合适的词元施加较大代价。LM 词元 $`v`$ 的概率比提供逐步监督。

```math
\mathcal L_{\rm OPSD}=
\mathbb E_{x,y\sim p^S}\left[\frac1L\sum_{t=1}^{L}\sum_v
p^S_t(v)\log\frac{p^S_t(v)}{p^T_t(v)}\right].
```

LD-SFT 热身则在固定参考解前缀上用另一条损失。令 $`D_t=D_{\rm JS}(p^T_t,p^S_t)`$，JSD 用两者中点下的对称 KL，$`\hat D_t`$ 是 $`D_t`$ 在本批有效词元内的百分位；$`R_t`$ 为可达性分数，$`\tau`$ 控制快速衰减，$`\alpha`$ 控制重加权强度，$`w_{\min}`$ 为下限，$`\overline R`$ 为均值。$`C_t`$ 是监督目标词元的交叉熵，$`M`$ 是有效词元数，$`\mathrm{stopgrad}`$ 停止求导。

```math
\begin{aligned}
R_t&=\exp(-\hat D_t/\tau),\qquad
w_t=\max(1+\alpha(R_t-\overline R),w_{\min}),\\
\widetilde w_t&=w_t\,\mathrm{stopgrad}\!
  \left(\frac{\sum_j C_j}{\sum_j w_j C_j}\right),\\
\mathcal L_{\rm LD}&=\tfrac{1}{M}\sum_t\widetilde w_tC_t.
\end{aligned}
```

分子分母相约后损失的数值尺度等于原始 CE。停止对权重和归一因子求导，保留了不同词元对更新的相对贡献。本文推演：若 $`C=(1,3)`$、$`w=(1.2,0.8)`$，因子为 $`4/3.6`$，权重变为约 1.333、0.889，总 CE 仍是 4。短热身的目标是让模型先学特权帮助下自身也比较容易走到的推导步骤。无额外 RL 奖励。

```text
for each SFT batch, score reference prefixes with and without privilege
rank JSD over loss-bearing tokens, detach reweights and CE normalizer
update SFT adapter, save checkpoints with equal budgets
freeze a chosen checkpoint as privileged teacher
sample new normal-prompt student trajectories and fit reverse KL
evaluate student on held-out math prompts with eight samples each
```

### 图表、成本与可复现性

![短长热身的 JSD 与收益相关性](assets/init-fig11.png)

原文图 11。比较短、长 SFT 条件下 4B 与 8B 的 JSD 和 OPSD 增益相关系数。看 4B 的代表性 Pearson 值从 −0.884 到 0.495，8B 从 −0.965 到 −0.174。进一步比较「最佳增益」和「均值增益」的各条曲线，长训后方向和强度有尺度差异。[原文图 11](https://arxiv.org/pdf/2612.31820v1#page=7)

![LD-SFT 不同模型尺寸的蒸馏起点与增益](assets/init-fig12.png)

原文图 12。Qwen3 的 1.7B、4B、8B 均先热身 100 步，再做 OPSD；斜线柱体代表热身结束成绩，上方空白段代表蒸馏后增益。每个尺寸用各自选出的权重强度。选点方式和共同测评集会影响比较结论。[原文图 12](https://arxiv.org/pdf/2612.31820v1#page=9)

![LD-SFT 主结果与替代基线](assets/init-table1.png)

原文表 1。Qwen3-4B 和参考解教师，分别读 avg@8、相对热身增益及自助法区间。Vanilla SFT→OPSD 三集为 69.17 / 60.42 / 39.58，LD-SFT→OPSD 的分项最佳为 72.92 / 63.75 / 43.33。AIME24 与另外两项的最佳权重强度存在差异；Top-k OPSD 对照为 71.25 / 62.08 / 41.67。随机、容易词元、高分歧加权都是不同热身消融。[原文表 1](https://arxiv.org/pdf/2612.31820v1#page=10)

数据为 OpenThoughts math 30k OPSD 的 29,434 条数学示范，按 99% / 1% 划分。教师用 thinking 模式读取参考、答案或由对应底座模型生成的短提示，学生用非 thinking 模式生成。OPSD 各 100 更新、每 25 步存档，批 32、LoRA 秩 64 和缩放 128、学习率 $`5\times10^{-6}`$、生成上限 1024。评测每题八次，avg@8 是正确样本比例，pass@8 只要八次有一次答对即记该题通过，上限 30,000。单张 H100 80 GB，表 38 比较普通 SFT 与 LD-SFT 的每步 14.03 对 19.84 秒，全流程约 2.54–3.40 对 2.68–3.53 小时，峰值保留显存 57.21 对 62.96 GB。

约 93% 的训练轨迹触及 1024 上限，长解难题上的结论受截断影响。现有结果来自指定数学模型、任务、尺度和超参数，相关性不能单独说明因果。原文给了代码地址，核查时 GitHub 返回 404。保留链接供复核，实验未重跑。[原文附录](https://arxiv.org/pdf/2612.31820v1#page=34) · [论文给出的代码地址](https://github.com/LWang-Laura/OPSD_Initialization)

## 补充阅读

- OPD 概念、学生采样和教师密集监督。读作者团队如何把动态采样与离线蒸馏对比。[Thinking Machines Lab 作者博客](https://thinkingmachines.ai/blog/on-policy-distillation/)
- KL、软标签和最小可执行蒸馏。先掌握什么是学生的 softmax，再对照日报里的 KL 方向。[PyTorch 官方蒸馏教程](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html) · [Hugging Face TRL 蒸馏训练文档](https://huggingface.co/docs/trl/distillation_trainer)
- 交互任务里分布偏移从何而来。练习策略改变访问到的状态，可与 WorldOPD 的重置和模拟动作对照。[DAgger 原文](https://proceedings.mlr.press/v15/ross11a.html)
