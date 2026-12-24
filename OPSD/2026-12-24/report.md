# OPD / OPSD 论文精读 · 2026-12-24

## 先读这五篇

**HI-OPD。** 智能体走了几十步才知道任务成败，教师逐词批改时也看不到后面的结果。作者让教师在智能体行动时给建议，等任务结束再回看动作和环境反馈，把最后的成败分给不同回合。走得对的一步可以少模仿，走偏的一步就多参考老师。[跳到精读](#user-content-paper-hi)

**CS-OPD。** 学生选错了一个词时，教师可能知道还有好几个可行选项，却把概率过分集中在其中一个。作者先把教师分数的集中程度调到适合学生的尺度，再找出被学生低估的选项。训练只要求学生给这些选项合计留出足够的概率，每个选项分多少仍由学生决定。[跳到精读](#user-content-paper-cs)

**MOPD-Bench。** 数学、编程、指令和环境操作各有专长教师。怎样用一个学生学全？作者让十种训练法共用相同教师、题目和顺序，分别比较只问当值教师、比较多个候选词，以及让六位教师一起评分。再单独检验中途进展、成本和连续做多步任务时的失误。[跳到精读](#user-content-paper-bench)

**SOPD-UIR。** 同一模型修雨纹、模糊及噪声时容易顾此失彼。作者请专长教师在学生实际走过的去噪步骤上指出改图方向，每次只随机选一小段更新。完整去噪流程照常运行。最后再训练一版能一步完成修复的学生。[跳到精读](#user-content-paper-sopd)

**OPD 理论与 Pass@k。** 学生常走的路径能获得较密集纠正，偶尔才走的路径可能完全没见过教师建议。论文用证明和实验说明这种覆盖差异，也展示了一个评测陷阱：模型可以靠更常答对容易题提高单次成绩，同时丢掉原本偶尔答得对的难题。[跳到精读](#user-content-paper-theory)

**本期范围。** 北京时间 2026-11-24 至 2026-12-24 09:15。五篇所列日期为 arXiv 类别首次公告，原始 v1 提交时间与版本记录分别见清单。保留多教师基准及连续去噪的研究，因为两者直接检验学生生成轨迹上的 OPD。

<a name="paper-hi"></a>
<a name="user-content-paper-hi"></a>

## 1. HI-OPD: Hindsight-Informed On-Policy Distillation for Long-Horizon LLM Agent

首发 2026-12-23 · arXiv:2612.37194 v1 · [摘要](https://arxiv.org/abs/2612.37194) · [原 PDF](https://arxiv.org/pdf/2612.37194v1)

### 原文事实 · 问题与架构

多轮任务的好坏取决于后续动作和环境变化。普通 OPD 每次只让教师看当前前缀，容易把教师自己的冗长操作也教给学生。HI-OPD 让同一冻结教师承担两个角色。第一遍在每个学生词元处，从当前历史计算逐词模仿信号。第二遍在回合结束后读动作、观察、最终分和同类任务历史基线，把进展估计分给各回合。教师事后评分不读学生的推理文本，作用对象是已经实际执行的动作。直觉上，助教先给草稿逐行反馈，交作业后再指出哪一步真正让任务离目标更近。

![原论文图 2，逐词模仿与逐回合回顾两条信号](assets/hi-fig2.png)

原文图 2。上部是学生采样和冻结教师逐词打分，下部在终局后比较相邻成功估计。正的回合进展降低模仿权重；出错回合得到更强模仿。右侧的训练前后比例是机制示意，实测训练动态见原文图 3。[原文图 2、图 3](https://arxiv.org/pdf/2612.37194v1#page=3)

### 公式、推导和算例

轨迹有 $`K`$ 回合，$`R`$ 是终局环境得分，$`b_g`$ 是任务 $`g`$ 所属类别的近期得分基线。冻结教师事后输出 $`C_0,\ldots,C_K`$，分别估计起点和每个动作后的成功机会。令 $`\rho`$ 为首尾偏差，$`\widehat\Phi_k`$ 为校准势函数，$`\Delta_k`$ 为回合信用。

```math
\begin{aligned}
\rho&=(R-b_g)-(C_K-C_0),\\
\widehat\Phi_k&=b_g+C_k-C_0+k\rho/K,\\
\Delta_k&=C_k-C_{k-1}+\rho/K,\qquad
\sum_{k=1}^{K}\Delta_k=R-b_g .
\end{aligned}
```

求和时中间项相消，合计只留下 $`\widehat\Phi_K-\widehat\Phi_0`$。类别基线由近期类别均值与全局均值以样本数和先验权重混合。标准差 $`s`$ 从最近 10 批的非常数评价估计，以校准集初始尺度 $`s_0`$ 的 0.25 倍作下限。同一回合的每个词元共享 $`\widetilde\Delta_k=\Delta_k/s`$；$`\kappa=1`$ 控制 sigmoid 的斜率，$`\lambda`$ 在每个任务台上用中途 OPD 检查点配平两项的均方根大小。

```math
\begin{aligned}
A_{ki}^{\rm OPD}&=\log\pi_T(y_{ki}\mid c_{ki})
 -\log\pi_{\rm old}(y_{ki}\mid c_{ki}),\\
w_k&=2\,\mathrm{sigmoid}(-\widetilde\Delta_k/\kappa),\\
A_{ki}&=\lambda\widetilde\Delta_k+w_k A_{ki}^{\rm OPD}.
\end{aligned}
```

$`y_{ki}`$ 是第 $`k`$ 回合第 $`i`$ 个学生词元，$`c_{ki}`$ 是目标、历史和已有词元，$`\pi_T`$ 与 $`\pi_{\rm old}`$ 分别是冻结教师与该批采样学生。第一项用回合得失给词元同向反馈，第二项用同词元概率比做反向 KL 的样本策略梯度。实现把 $`A_{ki}`$ 停止求导，当前学生 $`\pi_\theta`$ 与旧策略的概率比记作 $`r_{ki}`$，$`L_k`$ 是回合响应长度，$`\epsilon=0.2`$。论文式 9 最小化

```math
-\mathbb E_k\,\frac{1}{L_k}\sum_i
\min\{r_{ki}A_{ki},
\mathrm{clip}(r_{ki},1-\epsilon,1+\epsilon)A_{ki}\}.
```

本文算例：两轮的教师估计为 0.3、0.7、0.6，实际以 1 分结束，基线 0.2。余量是 0.5，每轮加 0.25，信用为 0.65、0.15，总计 0.8。若把基线与真实结果固定，退化成常数评价会将 0.8 均摊，两轮都看不出本身的贡献差别。这是信用分配估计，其叙事是教学直觉，不能单凭一条轨迹识别因果效应。

```text
collect one student trajectory per task; store sampled token logprobs
ask frozen teacher for next-token scores at the same prefixes
after the episode, score action-observation history with outcome
calibrate endpoints; normalize credit and compute imitation weights
PPO-update student, then refresh category and scale statistics
```

### 数据、成本、基线与边界

ALFWorld 评估含已见 140、未见 134 和部分重合训练的硬题 121；WebShop 500 个测试目标；ScienceWorld 1308 个实例。分别执行至多 30、15、30 回合，每任务四种解码种子。二值成功和连续匹配／实验分均为环境信号。Qwen3-30B-A3B-Instruct 冻结教师蒸馏到 Qwen3-0.6B、1.7B、4B。OPD 每任务单条采样，64 回合每次更新、250 次；强化学习组 8 抽、172 次更新。共享框架、提示及评价脚本，预算单位不同。作者报告回顾评分额外增加 5.85% 教师词元，训练硬件、完整耗时或 GPU 小时未明确披露。推理只保留学生与环境。

![原论文表 1，三类交互任务及多尺寸基线](assets/hi-table1.png)

原文表 1。每个学生尺寸横向读同一场景，评分 Score 和成功率是两指标。4B 在 ALFWorld 未见集 58.58%，教师 41.42%、标准 OPD 39.37%；WebShop 成功率 40.70%，教师 18.45%、标准 OPD 19.45%。ScienceWorld 成功 24.50%，教师 24.24%。ALFWorld 硬题反而 EOPD 和教师均为 25.21%，HI-OPD 为 23.14%。[原文表 1](https://arxiv.org/pdf/2612.37194v1#page=5)

![原论文表 2，信用和模仿权重消融](assets/hi-table2.png)

原文表 2。1.7B 固定权重时，ALFWorld 未见集从均匀信用的 39.74% 到回顾信用 46.08%；加入动态权重达 54.66%。仅给均匀信用加动态权重反而为 38.81%。复现应对齐同一个回合切分、基线滑窗与低方差下限，保存每回合信用和评价失败的回退。对观测含糊、成功难判的新环境仍需验证教师评分。原文和标题搜索未发现作者训练仓库，未重跑。[原文表 2 与附录 A/B](https://arxiv.org/pdf/2612.37194v1#page=6)

<a name="paper-cs"></a>
<a name="user-content-paper-cs"></a>

## 2. CS-OPD: On-Policy Distillation with Calibrated Set Supervision

首发 2026-12-23 · arXiv:2612.36722 v1 · [摘要](https://arxiv.org/abs/2612.36722) · [原 PDF](https://arxiv.org/pdf/2612.36722v1)

### 原文事实 · 从压低单个词到补足一组选择

学生写到步骤中间选出一个词，教师给这个词较低分。仅把已采词压低会把质量散向许多无关选择，直接拟合教师全分布又可能照抄它对少数词的过强偏好。CS-OPD 用原始概率比判断正负，正反馈保留原 OPD。负反馈时先在同一候选集缩放教师分数，再找学生相对低估的一组词，匹配这组词的合计概率。对新手而言，像是批作业时告诉学生下一步应优先在「化简、变形」这一组选项中考虑，组内具体先选哪种仍留给学生。

![原论文图 1，CS-OPD 的两条反馈路径](assets/cs-fig1.png)

原文图 1。左图用原始教师与学生评分决定走哪一支，中图重标定教师候选再选缺口集合，右图把该集合和其全词表补集当作二分类做分布匹配。[原文图 1](https://arxiv.org/pdf/2612.36722v1#page=2)

### 公式、推导、算例及程序

对学生真实前缀 $`h`$，$`p_T`$ 是冻结教师，$`q_0`$ 是采样学生，$`q_\theta`$ 是更新学生。$`a=\log p_T(y\mid h)-\log q_0(y\mid h)`$ 用采样词 $`y`$ 的原始分数确定正负。令 $`S`$ 为教师前 16 词，$`C=S\cup\{y\}`$，$`\sigma_C`$ 为同一集合内对数概率的总体标准差，$`M_C`$ 是教师给 $`C`$ 的合计概率。

```math
\begin{aligned}
\alpha&=\mathrm{clip}\bigl(\sigma_C(q_0)/\sigma_C(p_T),0.25,4\bigr),\\
p^\star(i)&=M_C\,p_T(i)^\alpha/\sum_{j\in C}p_T(j)^\alpha,\\
D&=\{i\in S:p^\star(i)>q_0(i)\},\qquad
P=\sum_{i\in D}p^\star(i),\quad Q=\sum_{i\in D}q_\theta(i).
\end{aligned}
```

$`p^\star`$ 保持候选顺序与总质量。教师标准差过小或无效时回到 $`\alpha=1`$。正文推导：若在固定候选、总质量与路由下，教师的集合内概率先被抬至 $`\beta`$ 次幂再统一归一，标准差乘 $`\beta`$，无剪切时重新算出的 $`\alpha`$ 除以 $`\beta`$，合成幂次数抵消。$`D`$ 只来自教师候选，采样词本身也可进入。$`P`$ 由教师设定，$`Q`$ 随学生改变。

```math
\begin{aligned}
\ell_-&=P\log(P/Q)+(1-P)\log[(1-P)/(1-Q)],\\
\frac{\partial\ell_-}{\partial Q}&=\frac{Q-P}{Q(1-Q)}.
\end{aligned}
```

将词表按 $`D`$ 与补集分组，KL 分解为组概率 KL 加两边条件分布 KL；在固定组质量、允许内部自由改变时，最小的条件损失由保留学生的组内分布取得。这给出二项 KL 形式。对学生 logits 求导，集合内权重是 $`(Q-P)q_\theta(i)/Q`$，集合外是 $`(P-Q)q_\theta(i)/(1-Q)`$；绝对值和为 $`2|P-Q|`$。算例给定 $`P=0.60,Q=0.40`$，损失约 0.081 nats，关于 $`Q`$ 的梯度 −0.833。到 0.60 时梯度为零，独立最大化集合概率则会继续把质量推向 1。

正反馈路径用固定 $`a`$ 的 PPO 型 clipped surrogate。任一路径按全部有效输出词元归一，空集合仍保留在分母，训练没有答案奖励、额外熵奖励或参考策略 KL 惩罚。推理只用学生。

```text
generate student responses and score the same prefixes with the teacher
raw logratio nonnegative: keep the clipped sampled-token update
raw logratio negative: calibrate the candidate scores and freeze deficit set
compute Bernoulli KL between target mass and current student mass
average over every nonpadding response token, including zero contributions
```

### 数据、结果、消融及代码状态

训练从 Qwen3-1.7B-Base 和 0.6B-Base 直接开始，冻结教师分别为 Qwen3-4B-Instruct-2507 和 Qwen3-4B。DAPO-Math-17K 提供 17,917 个题目，只向教师和学生提供同题提示。主对照一轮，1.7B 主配对批 264、67 步，训练最多 8192 词元、评估最多 31,744。单节点 4 张 A100 80 GB，3 张学生、1 张教师；论文未给全程 GPU 小时。AMC23、MATH-500、MinervaMath 一题八抽，AIME24 三十二抽；Pass@8 对 AIME 仍在八抽预算下计算。代码搜索未确认有作者实现，附录 A 有稳定计算补集和训练掩码的细节。

![原论文表 1，两种尺寸的平均正确率与 Pass@8](assets/cs-table1.png)

原文表 1。1.7B 四集合平均正确率和 Pass@8 分别为 25.13% / 51.54%，标准 OPD 20.31% / 46.90%，适配 AOPD 23.69% / 49.89%，仅组质量且不校准为 23.71% / 48.82%。0.6B 相应为 18.34% / 39.12%，标准 OPD 4.23% / 21.52%。个别题集和指标并非均有优势，三种子均值需结合论文配对区间。[原文表 1](https://arxiv.org/pdf/2612.36722v1#page=5)

![原论文图 5，负分支目标对得分与长度的影响](assets/cs-fig5.png)

原文图 5。1.7B 固定校准，在同一个 MATH-500 上对比组质量 KL、带系数的单侧对数目标和不带系数版本。联合读正确率与回答长度，Bernoulli 组质量为 51.90% 且约 2422 词元，两种单侧损失都会把整组推向概率 1。局限是任务全为数学、教师头仅 16 个选项，分支依赖冻结教师的覆盖。复现可对空集、全词表补集、裁剪边界和长度截断分别做一致性检查。[原文图 5 与附录](https://arxiv.org/pdf/2612.36722v1#page=6)

<a name="paper-bench"></a>
<a name="user-content-paper-bench"></a>

## 3. Benchmarking Multi-Teacher On-Policy Distillation for Practical Capability Consolidation

首发 2026-12-23 · arXiv:2612.36522 v1 · [摘要](https://arxiv.org/abs/2612.36522) · [原 PDF](https://arxiv.org/pdf/2612.36522v1) · [作者项目页](https://aim-uofa.github.io/MOPD-Bench) · [代码](https://github.com/aim-uofa/MOPD-Bench)

### 原文事实 · 在同一套训练里比较十种方法

三种单回合能力是数学、代码、指令，三种多回合能力为 ALFWorld、WebShop、Search-QA。每个尺度从同一 Qwen3.5 底座各自用 GRPO 练出六个专家，冻结后作教师。统一学生从原底座开始，每步只轮到一个任务域，根据当前策略产生响应。比较三种基础 OPD、四种单教师改式迁移以及三种多教师变体。环境分用于记日志，蒸馏不使用它更新学生。直觉是给所有班级用相同题库、师资和考卷，量清楚「多问五位老师」是否帮到需要连续做十几步的题。

![原论文图 1，校准后的对比设计及研究规模](assets/bench-fig1.png)

原文图 1。左列解释为何要用共同设置，右列从六域教师到十方法、三尺度、十四评测及 450 次中间检查点评估。教师参考线是每个域由它自己的专家上场得到的拼合成绩。[原文图 1](https://arxiv.org/pdf/2612.36522v1#page=2)

### 统一训练损失与路由机制

设 $`c_t`$ 为学生采样前缀，$`y_t`$ 是采到的词，$`q_d`$ 是已知域 $`d`$ 的冻结专家，$`p_{\rm old}`$ 为采样策略。基本方法的 $`A_t`$ 是停止求导的奖励式信号，输入上一节相同的 PPO 剪切形式。若改用 top-K，$`S_t`$ 是学生或教师挑的 $`K=32`$ 个词，$`\bar p_\theta,\bar q_d`$ 均在这同一个集合内各自归一，$`M`$ 仅含学生响应词元。

```math
\begin{aligned}
A_t&=\log[q_d(y_t\mid c_t)/p_{\rm old}(y_t\mid c_t)],\\
\bar p_\theta(v\mid S_t)&=\frac{p_\theta(v\mid c_t)}{\sum_{u\in S_t}p_\theta(u\mid c_t)},\\
\mathcal L_{\rm local}&=\frac{1}{|M|}\sum_{t\in M}\sum_{v\in S_t}
 \bar p_\theta(v\mid S_t)\log\frac{\bar p_\theta(v\mid S_t)}{\bar q_d(v\mid S_t)} .
\end{aligned}
```

本文推演：若某词学生概率 0.25、教师 0.50，$`A_t=\log 2`$ 约 0.693。一次全批更新的起点概率比为 1，此时梯度为 $`-A_t\nabla\log p_\theta(y_t\mid c_t)`$。若只保留两个学生候选，原概率 0.25、0.15 会变成本地 0.625、0.375，剩余 0.60 的尾部质量不受这一局部散度直接约束。

四种单教师改式中，ExOPD 令教师相对底座的位移放大后再减学生相对位移；EOPD 门控教师熵高的位置，AOPD 门控负优势位置加教师分布监督，vOPD 从采样位移中减掉不求导的局部负反向 KL 作控制变量。Latent-MOPD 随同域更新次数从隐藏态对齐渐变到词元监督。另两种方法每个词元都查六教师，且需要参考底座 $`\pi_{\rm ref}`$。

MOPD-Router 令 $`e_i=\log q_i-\log\pi_{\rm ref}`$、$`g_i=\log q_i-\log p_{\rm old}`$ 为候选词向量。超过内积阈值后，用正余弦分数归一成权重，按权重平均采样优势。TrustMOPD 先在候选集中心化 $`e_i`$ 去除常数偏移，取欧氏长度 $`d_i`$，用预先估计的教师平均尺度 $`\mu_i`$ 校准。$`\gamma`$ 为权重尖锐程度，$`m(v)`$ 是加权对数分数，$`q_{\rm mix}`$ 是候选集内的软最大归一概率。

```math
w_i=\frac{(d_i/\mu_i)^\gamma}{\sum_j(d_j/\mu_j)^\gamma},
\qquad
m(v)=\sum_iw_i\log q_i(v\mid c_t),\qquad
q_{\rm mix}(v)=\frac{e^{m(v)}}{\sum_{u\in S_t}e^{m(u)}} .
```

归一指数等价于以 $`w_i`$ 为指数的几何混合，目的是给位移相对明显的专家更大话语权。附录算法 S1–S11 定义阈值和其他目标项。测试不需要这些教师。

```text
train six same-scale specialist teachers with domain rewards and freeze
iterate balanced domain schedule; use shared task stream for each method
sample one student response or interactive episode per task
mask prompts, padding, and observation tokens
choose the loss; query matched or all six teacher policies as required
update student and export each 20-step checkpoint
```

### 数据、算力、核心结果及可复现性

单回合训练取 DAPO-Math-17K 17,917 条、AceCode-hard 20,822 条、IFBench 多约束集 95,373 条。交互端是 3,553 个 ALFWorld 游戏、6,410 个 WebShop 目标，以及 169,615 个 Search-R1 训练问答。论文固定三尺度 2B、4B、9B，训练都 300 步、每域 50 步、每步 32 题一抽、AdamW 全参更新。每个运行用 8 张 Google TPU v7x。十四项指标等权，最终竞赛数学每题 32 个解码种子、其他四个；过程评估频次及抽样数更低。

![原论文图 2，相同更新步与相同 TPU 时间须区别解读](assets/bench-fig2.png)

原文图 2。上排按步看十四基准等权平均，横虚线是专家拼合参考。下排固定 300 步看 TPU 芯片小时和最终表现。最终表 1 中，样本 OPD 在 2B/4B/9B 分别 51.01%、70.03%、72.30%，教师拼合 52.44%、69.50%、72.11%。4B TrustMOPD 为 70.36%，9B 为 69.07%。基本样本 OPD 各用 88.7、152.2、206.1 TPU 小时，全部六师路由为其 1.27–1.94 倍；等 TPU 时间的 4B / 9B 路由仅到约 140–160 步。全研究记账 12,915.4 TPU 小时，训练 5,171.5，评估 7,743.9。[原文图 2 与成本对照](https://arxiv.org/pdf/2612.36522v1#page=6)

![原论文图 3，单轮均值掩盖多轮失败](assets/bench-fig3.png)

原文图 3。上排各尺度分开画十一项单轮和三项交互，虚线为对应专家。下排看 2B WebShop 动作格式崩溃、ALFWorld 权重与 9B TrustMOPD 路由漂移。这是诊断与受控制的目标替换，路由漂移和下游失分的相关性仍不等于因果拆分。公开仓库已核验含训练与交互目录；复现时固定教师池、域混合顺序、最大回合数和等预算检查点。只有一个模型家族及一个教师训练方案，不能将相对排名移植到所有任务。[原文图 3](https://arxiv.org/pdf/2612.36522v1#page=7)

<a name="paper-sopd"></a>
<a name="user-content-paper-sopd"></a>

## 4. SOPD-UIR: Generative Unified Image Restoration via Sub-trajectory On-Policy Distillation

首发 2026-12-23 · arXiv:2612.36321 v1 · [摘要](https://arxiv.org/abs/2612.36321) · [原 PDF](https://arxiv.org/pdf/2612.36321v1) · [作者仓库](https://github.com/PolyU-VCLab/SOPD-UIR)

### 原文事实 · 连续状态上的 OPD

同一个生成模型要修复不同退化。作者先用成对图像和 flow matching 把 Qwen-Image-Edit 训成无任务提示的 TF-UIR，再对七种退化独立做有任务提示的监督教师。教师在学生采出的真实去噪状态上给局部修复方向。每次只在随机的连续窗口做带梯度学生预测，保留完整无梯度 rollout。没有将其他模型生成的修复路径当作学生练习状态。初学者可想象老师检查学生自己修到一半的照片，每次抽连续五步详批，下一张再换批阅位置。

![原论文图 3，完整学生轨迹与局部监督窗](assets/sopd-fig3.png)

原文图 3。上半图展示退化输入和噪声进入学生的完整轨迹。下半图按这次图片的退化类型选择一位教师，于同样的状态匹配速度。图例蓝色代表冻结，橙色代表可训练。[原文图 3](https://arxiv.org/pdf/2612.36321v1#page=5)

### 流匹配推导、随机窗口和一步蒸馏

$`x_0`$ 是干净图像潜变量，$`\varepsilon`$ 是噪声，$`r_t\in[0,1]`$ 是时刻 $`t`$ 的噪声系数。$`v_t`$ 是插值对 $`r_t`$ 的导数。将 $`x_t=x_0+r_tv_t`$ 对 $`x_0`$ 与 $`\varepsilon`$ 变形，得到以下预测对应关系。

```math
\begin{aligned}
v_t&=\varepsilon-x_0,\qquad x_t=(1-r_t)x_0+r_t\varepsilon,\\
\hat x_0&=x_t-r_tv_t,\qquad \hat\varepsilon_t=x_t+(1-r_t)v_t,\\
\hat x_{t-1}&=x_t+(r_{t-1}-r_t)v_t .
\end{aligned}
```

同一学生状态 $`x_t`$ 代入两模型，减法会抵消所有 $`x_t`$。若速度平方误差为 $`E_v`$，三个对应损失为 $`r_t^2E_v`$、$`(1-r_t)^2E_v`$ 和 $`(r_{t-1}-r_t)^2E_v`$。本文算例：速度差 2、$`r_t=0.8`$ 和 $`r_{t-1}=0.7`$ 时，$`E_v=4`$，三类平方差为 2.56、0.16、0.04。即使差异来源一致，选不同预测空间也会对同一时间步给不同权重。

令 $`\tau\sim p_\theta`$ 是学生走出的整条 $`T`$ 步轨迹，$`w`$ 为窗口长，$`s`$ 从 1 至 $`T-w+1`$ 均匀抽。$`v_t^S,v_t^T`$ 分别是同一退化输入与状态下的学生和对应教师速度；教师另得任务提示。

```math
\mathcal L_{\rm SOPD}=
\mathbb E_{\tau,s}\sum_{t=s}^{s+w-1}\|v_t^S-v_t^T\|_2^2.
```

样本状态从图中分离，教师无梯度，损失回传至窗口内逐步计算的学生速度。本文推演：$`T=40,w=5`$ 时，边缘一步只可能出现在 36 个合法窗口的一个；远离边缘的某一步在五个窗口里。这不是每一步等概率，复现时需保持同一个索引方向与窗口规则。

一步蒸馏增加由正弦位置编码和 MLP 组成的步长 $`d`$ 条件。$`v_\theta(t,d)`$ 简写带当前潜变量与低质条件的速度。用冻结多步模型在 $`d=0`$ 给局部目标 $`v_{\rm multi}`$，用两个相邻半步的速度均值 $`v_{\rm half}`$ 给一致性目标。第二个半步从第一个实际更新后的状态读入。$`\mathrm{sg}`$ 表示停止梯度。

```math
\mathcal L_{\rm shortcut}
=\|v_\theta(t,0)-\mathrm{sg}(v_{\rm multi})\|_2^2
 +\|v_\theta(t,d)-\mathrm{sg}(v_{\rm half})\|_2^2 .
```

两半步各乘 $`d/2`$ 的总位移等于一个步长 $`d`$ 乘其平均速度，故这两个输出可比较。部署一步模型用 $`d=1`$。正式教师与学生都采用监督损失。论文用带 PSNR 或 PSNR、MUSIQ 的 RL 教师作为探索性对照。

```text
supervised LoRA: construct one generalist and seven single-task teachers
roll out all 40 denoising states without a gradient graph
sample and synchronize a legal window start across ranks
score each detached window state with same-input teacher and student
accumulate student velocity loss; optionally fine-tune shortcut head
```

### 数据、代价、实验与边界

七类配对图像覆盖去模糊、去雪、低照、去噪、去雨、去雾和超分。GoPro、RealBlur 等提供模糊对，Div2K 合成噪声与 SIDD 真实噪声互补，超分用 LSDIR 的 30,000 张 512×512 清晰块走 Real-ESRGAN 退化管线。TF-UIR 和教师各 25,000 次、SOPD 300 次、一步版 5000 次，均批 32、LoRA 秩 8、8 张 A800。论文给基座名称，未单列可训练参数总数或训练全部教师的综合 GPU 小时。

![原论文表 2，无提示、有提示与一步基线](assets/sopd-table2.png)

原文表 2。沿列分别查看像素误差 PSNR、结构 SSIM、感知距离 LPIPS 和分布 FID；无参考质量量表左标 Δ 时比较与真图值的距离。四十步 SOPD-UIR 的 PSNR / LPIPS 27.5544 / 0.1647，TF-UIR 为 26.5171 / 0.1806，有任务提示的 TF-UIR 为 27.1168 / 0.1744；一步 SOPD 达 27.4648 dB。标准离线状态上的速度蒸馏为 27.1161 dB，RL 教师版 26.7583 dB，见表 S2。[原文表 2](https://arxiv.org/pdf/2612.36321v1#page=7) · [原文表 S2](https://arxiv.org/pdf/2612.36321v1#page=15)

![原论文表 4，同一设备下完整窗口与五步窗口](assets/sopd-table4.png)

原文表 4。8 张 A800 同设备比较 40 对 5 步监督，两者采样均 3.06 分钟。优化从 13.70 降到 1.74 分钟；总耗时 16.76 对 4.80 分钟，PSNR 27.59 对 27.55 dB。表 S3 固定首五、中五、末五分别为 27.4307、27.3705、26.8349 dB，随机窗 27.5544。已知退化路由和同类成对训练数据限定了结论，复合未知退化的恢复需额外验证。作者仓库仅 README 和伪代码，训练、推理、权重仍在发布清单，未复跑。[原文表 4](https://arxiv.org/pdf/2612.36321v1#page=10) · [原文表 S3](https://arxiv.org/pdf/2612.36321v1#page=16)

<a name="paper-theory"></a>
<a name="user-content-paper-theory"></a>

## 5. Theoretical Analysis of On-Policy Distillation: Generalization and Pass@k

首发 2026-12-22 · arXiv:2612.33415 v1 · [摘要](https://arxiv.org/abs/2612.33415) · [原 PDF](https://arxiv.org/pdf/2612.33415v1)

### 原文事实 · 训练误差与新轨迹覆盖

一轮 OPD 用旧学生 $`\pi_{\rm old}`$ 收集前缀，更新后的学生 $`\pi`$ 会走到不同的地方。完整响应的误差要在新学生自己的前缀上计。给定提示 $`X\sim\rho`$，长度 $`H`$ 的回答为 $`Y`$，第 $`h`$ 个位置前的状态 $`S_h=(X,Y_{\lt h})`$。$`\pi_T`$ 为固定教师，$`\ell_h(s)`$ 是同一前缀的词元级反向 KL，$`P_{\pi,h}`$ 是新学生对应前缀分布。$`\widehat R`$ 用 $`n`$ 条旧学生轨迹实际访问到的 $`S_{ih}`$ 求平均。

```math
\begin{aligned}
\mathcal E_{\pi_T}(\pi)&=\mathbb E_X D_{\rm KL}(\pi(\cdot\mid X)\Vert\pi_T(\cdot\mid X))\\
&=\sum_{h=1}^{H}\mathbb E_{S_h\sim P_{\pi,h}}\ell_h(S_h),\\
\widehat R&=\frac1n\sum_{i=1}^n\sum_{h=1}^H\ell_h(S_{ih}).
\end{aligned}
```

推导用自回归概率乘积，把整条响应对数比拆成逐词元和，再对同一步的下一词取条件期望。$`P_\pi`$ 与 $`P_{\pi_{\rm old}}`$ 是均匀抽时间再抽前缀的联合分布。令 $`\Xi=\chi^2(P_\pi\Vert P_{\pi_{\rm old}})`$，即旧前缀分布下密度比与 1 之差的平方平均。$`W`$ 统一限制局部学生／教师概率比，$`K(\pi)`$ 是事先固定的前缀自由编码的模型描述长度（nats），$`1-\delta`$ 为界的置信度。原论文式 4 可写成

```math
U=2\widehat R+\frac{8H\log W\,[K(\pi)+\log(1/\delta)]}{3n},
\qquad
\mathcal E_{\pi_T}(\pi)\le U+\sqrt{H\log W\,U\Xi}.
```

$`U`$ 从经验损失和编码复杂度控制旧分布风险。换测度时，风险差是密度比偏差乘损失的期望；Cauchy–Schwarz 给平方根项，局部 KL 非负且不超过 $`\log W`$，可用均值控制二阶矩。需要新前缀有旧分布支持。式 5 另构造最坏情形，下界含 $`\sum_j P_j(1-r_j)^n`$，其中 $`r_j`$、$`P_j`$ 分别为旧学生和教师到罕见前缀的概率，常数由可区分教师参数决定。本文算例：若旧学生只给一个分支 1% 访问概率，100 次仍有约 36.6% 机会一次也没访问。这个节点的无监督歧义无法靠低训练 loss 判断。

### Pass@k 的平方根界和同一学生的反向变化

定义单次成功率 $`p_\pi(X)=\Pr[c(X,Y)=1\mid X]`$，$`c`$ 是正确性判定，$`k`$ 是独立尝试数。全错概率取补集后再按提示平均。

```math
\begin{aligned}
\mathrm{Pass}_k(\pi)&=\mathbb E_X[1-(1-p_\pi(X))^k],\\
|\mathrm{Pass}_k(\pi_T)-\mathrm{Pass}_k(\pi)|
 &\le \min\{1,\sqrt{k\epsilon/2}\},
\qquad \mathcal E_{\pi_T}(\pi)\le\epsilon .
\end{aligned}
```

同一提示的 $`k`$ 条独立答卷将联合 KL 乘 $`k`$，Pinsker 控制事件差，再用 Jensen 得平均的平方根界。定理 4 在 $`\epsilon\le1/(80k)`$ 构造至少 $`(3/40)\sqrt{k\epsilon}`$ 的差，因此最坏界保持不变时需要 KL 随 $`1/k`$ 缩小。精确近端更新则用 $`\alpha`$ 权衡教师和起点 $`\pi_0`$ 的序列 KL：

```math
\begin{aligned}
\pi_+&=\arg\min_{\nu}
\bigl[\alpha\mathcal E_{\pi_T}(\nu)
 +(1-\alpha)\mathbb E_X D_{\rm KL}(\nu\Vert\pi_0)\bigr],\\
\pi_+(y\mid x)&\ \propto\ \pi_T(y\mid x)^\alpha\pi_0(y\mid x)^{1-\alpha}.
\end{aligned}
```

按提示把对数项合成一个未归一的对数分布，归一常数与 $`\nu`$ 无关，故最优点是几何混合。教师可能在难题上相比学生更喜欢另一条正确路径，同时不认可学生原本偶尔能走完的路径。几何混合会惩罚两者不重叠的答案。本文算例仅解释指标：两题等权，单次成功率从 (0.50,0.10) 变成 (0.56,0.06)，Pass@1 从 30% 到 31%，Pass@8 却约从 78.3% 到 69.4%。这个例子没有复现论文定理 5 的完整构造。

### 原图、数据、程序和适用范围

![原论文图 1 至 2，对齐误差与多抽样曲线](assets/theory-fig1-2.png)

原文图 1–2。图 1 上排是匹配损失，下排是 1−Pass@1，虚线为同尺寸冻结教师。图 2 看横轴从 1 到 64 次独立尝试，4B 的 AMC23 C60→C80 单次由 67.42% 到 68.16%，Pass@64 却由 97.50% 到 95.00%；AIME25 C80→C100 对应 20.00% 到 20.21%，56.67% 到 53.33%。两个是选出的例子，论文附录报告更多检查点比较。[原文图 1–2](https://arxiv.org/pdf/2612.33415v1#page=7)

![原论文表 1，题组分解与采样预算](assets/theory-table1.png)

原文表 1。每题 64 条，逐行读易题、难题、首次解出及其余题。AMC23 两道硬题合计只有 4 个成功后变为 1 个，却造成几乎全部 Pass@32 的下降；20 道易题多了 71 个正确样本却没有提高 Pass@64。AIME25 的首次解出抵消了一半难题覆盖损失。这是检查点间事后分组诊断。[原文表 1](https://arxiv.org/pdf/2612.33415v1#page=8)

![原论文图 4，合成任务验证误差阶和近端反例](assets/theory-fig4.png)

原文图 4。左图固定采样预算观察 KL 误差变小时差距如何缩小，中图固定目标差距看采样预算与允许误差，右图逐步改变初始 KL 并追踪单抽增益与多抽损失。对数斜率来自合成设定，不应直接拟合长答卷的实际性能。[原文图 4](https://arxiv.org/pdf/2612.33415v1#page=25)

```text
train each same-size teacher by two GRPO epochs on DAPO-Math-17K
reset the student to the corresponding frozen base initialization
sample fresh student trajectories, score prefixes and update with OPD
at checkpoints grade 64 samples per problem; estimate by sampling budget
for bound stress tests, encode TinyLoRA and measure the new prefix shift
```

模型为 Qwen3 Base 0.6B、1.7B、4B。RL 教师用答案奖励，其后冻结，学生 OPD 学两轮、每题一抽、学习率 $`3\times10^{-6}`$、批 128、上限 7168 词元，主结果画第一轮。附录报告实际学生支持截断至 16 候选。0.6B 的短答 AQuA 另有 97,371 训练提示、四词元轨迹和 3152 个 TinyLoRA 系数，并用 4096 条各策略新轨迹估计风险；这个界验证条件与长文本 OPD 不同。教师、学生的评估分别用四、八张 GPU，未给完整训练墙钟与总 GPU 小时。未找到作者仓库。复现需固定题目、种子、温度和样本预算，同题估算时可用 $`1-\binom{n-c}{k}/\binom{n}{k}`$ 消除无放回组合估计偏差；改动数值假设应重新推导界。理论的有界概率比与可编码条件不能由少数样本中的低 KL 保证。

## 补充阅读

- 先了解为什么在学生自己的草稿上用教师打分。[Thinking Machines Lab 作者博客](https://thinkingmachines.ai/blog/on-policy-distillation/)
- 用软标签和 KL 做最小练习，再对照教师候选与学生采样。[PyTorch 蒸馏入门](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html) · [TRL 蒸馏官方文档](https://huggingface.co/docs/trl/distillation_trainer)
- 想了解多步错误如何改变后续遇到的状态，可读 DAgger 的分布偏移论证；连续去噪则可对照流匹配调度器的时间步定义。[DAgger 原论文](https://proceedings.mlr.press/v15/ross11a.html) · [Diffusers 调度器文档](https://huggingface.co/docs/diffusers/api/schedulers/flow_match_euler_discrete)
