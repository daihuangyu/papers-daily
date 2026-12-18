# OPD 与 OPSD 论文精读 · 2026-12-18

## 先读这五篇

**DSD。** 蒸馏时，有些词应该变得更常出现，有些词应该少出现。只挑师生分歧最大的地方，往往会挑出太多需要压低的词。作者把两种方向分开，在各自组内等比例挑选最强的信号。这样既能去掉大量弱信号，又能保留原先「鼓励」与「纠正」的比例。 [跳到 DSD](#user-content-paper-dsd)

**TOSS。** 连续处理没有答案的新任务时，同一个模型反复给自己打分，可能逐渐把早期误判当作知识。作者让模型先产生多份答案，再为每份答案配上不含它自己的高置信度参考意见。固定的教师提供底稿，随任务更新的教师只在意见支持同一改动方向时做小幅修正。 [跳到 TOSS](#user-content-paper-toss)

**ReOPD。** 机器人刚开始练习时很少成功，单靠最终成败很难学。先听教师又可能一直学不到比教师更好的动作。作者让训练前期优先模仿、后期优先用任务成败，次要信号只有和主信号方向一致时才参与。真机上，人可以接管并留下纠正片段，以便学生继续练习。 [跳到 ReOPD](#user-content-paper-reopd)

**Dual Teacher。** 图像生成器需要在一组图片里维持同一主体，又要遵照每张图各自的姿态和场景要求。作者先让多张图一起去噪，再让学生自己走过生成过程。两个教师分别教学生延续原模型的单图能力和新学到的跨图一致性，教师的分工随去噪阶段改变。 [跳到 Dual Teacher](#user-content-paper-dual)

**PACE。** 智能体常把大半训练时间花在重复走完出错前的步骤。作者记下错误出现前能重新起跑的状态，优先重练最近确实在改善的错误类型，并避开过时或反复练过的状态。每次练习仍由当前策略继续探索，成功与失败给总体反馈，同一模型读到纠错提示后再提供更细的引导。 [跳到 PACE](#user-content-paper-pace)

## 检索与筛选

北京时间 2026-11-18 00:00 至 2026-12-18 09:15。核对 arXiv 提交和修订流、论文首版、分类公告与全仓历史清单，入选五篇。首发采用 arXiv 分类公告日，v1 提交时间另存于清单。研究问题集中于 OPD 或 OPSD 的目标、数据、实施或证据。 [arXiv 公告规则](https://info.arxiv.org/help/availability.html#announcement-schedule)

<a name="paper-dsd"></a>
<a name="user-content-paper-dsd"></a>

## 1. Direction-Stratified Distillation: Directional Supervision and Gradient Concentration in On-Policy Distillation

首发 2026-12-17。官方仓库可取得训练入口、数据目录和评估脚本。本期核对了文件入口。 [原文](https://arxiv.org/abs/2612.26111) · [v1 PDF](https://arxiv.org/pdf/2612.26111v1) · [作者代码](https://github.com/baidu-frontier-research/DSD)

### 原文 · 同样是分歧，增概率和减概率要分开挑

在学生自己的解题或代码回复上，教师给每个已生成 token 打分。学生已很爱用的词，如果教师几乎不给概率，可以产生任意大的负对数比。学生偶然用到一个它原本不太看好的词，教师赞成它时会给正信号，但这类词本来就不容易被学生采中。原文测得，一把尺子保留 40% 时，正组留下 27.22%，负组留下 47.31%。DSD 每条回复分正负组，各取最高 40% 的绝对分歧，零信号不计；再对一个批次里全部入选位置取平均，尽量维持原有正负数目比例。

![DSD 原文 Figure 1](assets/dsd-fig1.png)

图 1（PDF 第 2 页）左侧由学生采样、教师打分、分方向筛选到更新。下游前缀保留全部生成 token，标记决定该位置是否有直接损失。右侧横轴是保留比例，纵轴是 1.5B 数学验证设置所关联的评估均分；横向对照为全 token OPD、ExOPD、TIDE 与 TIP。40% 是图中试验点的经验最优。

### 公式与推导

```math
\begin{aligned}
h_t&=(x,y_{\lt t}),\quad y_t\sim p_t=\pi_{\bar\theta}(\cdot\mid h_t),\\
q_t(v)&=\pi_T(v\mid h_t),\quad A_t(v)=\log\frac{q_t(v)}{p_t(v)},\\
D_t&=\sum_{v\in\mathcal V}p_t(v)\log\frac{p_t(v)}{q_t(v)},\\
D_t&=\mathbb E_{v\sim p_t}[-A_t(v)],\qquad
\nabla D_t=-\mathbb E_{v\sim p_t}[A_t(v)\nabla\log p_t(v)] .
\end{aligned}
```

$`x,y,h_t`$ 依次是题、在线学生回复、第 $`t`$ 位前缀。$`p_t,q_t`$ 是学生采样点和冻结教师的概率；$`v,\mathcal V`$ 是词与共享词表；$`D_t`$ 是固定前缀上的逆 KL。求导时被积函数和取样概率都依赖学生。展开 $`\nabla(p\log(p/q))`$ 后，额外的 $`\sum_v\nabla p_t(v)=0`$，就得到末式。这解释了实现为何把 $`A_t`$ 停梯度后乘当前学生的对数概率。论文也讨论词表 top-$`k`$ 的截断和：先全词表 log-softmax，再在学生最可能的 $`k`$ 个词取相同索引，不做子集重新归一化。DSD 主实验采用采样 token 代理，只筛位置。

```math
\begin{aligned}
\mathbb E_{v\sim p_t}e^{A_t(v)}&=\sum_v p_t(v)\frac{q_t(v)}{p_t(v)}=1,\\
\Pr(A_t\ge a\mid h_t)&\le e^{-a}\quad(a>0),\\
I_\pm(y)&=\{t:\ \pm A_t(y_t)>0\},\\
K_\pm(y)&=\mathrm{Top}_{\rho}\bigl(I_\pm(y);|A_t(y_t)|\bigr),\\
K_B&=\{(i,t):t\in K_+(y_i)\cup K_-(y_i)\},\\
L_{\rm DSD}(\theta)&=-\frac{1}{|K_B|}
 \sum_{(i,t)\in K_B}\mathrm{sg}[A_{it}]\log\pi_\theta(y_{it}\mid h_{it}).
\end{aligned}
```

第一式要求两模型同词表、学生具正支持。对非负随机变量 $`e^{A_t}`$ 用 Markov 不等式即得正尾界，负尾没有相同界。$`I_\pm,K_\pm`$ 为候选与保留组，$`\rho`$ 为保留率，$`i`$ 是回复编号，$`K_B`$ 是整批损失位置，$`\mathrm{sg}`$ 停梯度。每组保留数与组大小近似成正比，所以批平均中各方向的系数近似保持，取整和空组会影响小样本。各组均值仍因取其强信号而改变。奖励只来自对数比，基准评分不参与逐 token 选权。

**本文算例。** 九个示意位置中，四个正信号为 1.4、0.9、0.2、0.1，四个负信号为 −4、−3、−2、−0.3，另一个为零。保留非零的 50%，全局取绝对值会选一正三负，分组取两正两负。若学生给某词 0.20、教师给 0.01，信号约 −3.00，梯度倾向降低其概率。这只是师生分布之差，不能判定该词在语义上犯错。

### 实现与证据

```text
for each fresh student response:
    score its emitted tokens on their original prefixes with both models
    detach teacher-minus-behavior log probabilities
    rank positive and negative positions separately by magnitude
    retain the same fraction in each nonempty group
average the masked sampled-token loss over selected batch tokens
evaluate with the student alone
```

数学用 DAPO-Math-17K，从 JustRL-DeepSeek-1.5B 蒸馏到 DeepSeek-R1-Distill-Qwen-1.5B，另有 Qwen3-14B 到 Qwen3-4B-Base。代码用 Eurus-2-RL-Data 的代码部分，教师为 Qwen3-14B 或 Qwen3-Coder-30B-A3B-Instruct，学生 4B。AdamW 一轮、批量 64、学习率百万分之一，在线样本温度 1、最长 8,192 token。评估温度 0.7，数学与代码生成上限分别 16,384、4,096。全文未见总卡时和具体 GPU 型号。师生均仍评分全回复，保留 40% 本身无法推出 60% 的算力节约。

![DSD 原文 Table 1](assets/dsd-table1.png)

表 1（PDF 第 6 页）先读独立验证列 AIME24，再看五个基准的平均。1.5B 中 Vanilla OPD 33.24、TIDE 33.69、DSD 35.22，教师 34.41；14B 到 4B 中 Vanilla OPD 22.06、DSD 22.46，教师 29.13。各行都是学生自采样，ExOPD、TIDE、TIP 改训练目标或选词。表 3 的 1.5B 数学消融同为 40% 时，全局排名 34.48、分组 35.22；表 4 的代码对应 55.21、55.47。个别指标上其他方法更好。

![DSD 原文 Figure 3](assets/dsd-fig3.png)

图 3（PDF 第 10 页）按从左到右的保留率 80%、60%、40%、20% 看遗漏梯度。横轴更新步数，纵轴是遗漏梯度在全梯度上的归一化投影 $`\langle G_{\rm rem},G_{\rm all}\rangle/\|G_{\rm all}\|_2^2`$，其中两个向量分别用遗漏位置和全位置。等于遗漏向量范数比乘夹角余弦，因此小值可能来自抵消和方向差异。20% 保留时投影可超过 0.10，40% 时绝对值约低于 0.02。图 4 以八个批次梯度的均值范数除以相对均值的均方根偏差来估 SNR，40% 以上曲线接近。结果来自这些初始化与任务；比例、跨 tokenizer 和更长训练均需另外验证。适合复现时固定批和教师，在各方法间核对实际正负保留率与每步参与梯度位置数。

<a name="paper-toss"></a>
<a name="user-content-paper-toss"></a>

## 2. TOSS: Test-Time On-Policy Self-Distillation for Continual Self-Improvement

首发 2026-12-17。论文列出的 GitHub 仓库可访问，核验时仓库为空。 [原文](https://arxiv.org/abs/2612.25962) · [v1 PDF](https://arxiv.org/pdf/2612.25962v1) · [作者代码入口](https://github.com/LMMMEng/TOSS)

### 原文 · 用同题多份回答建立无标签教师

任务按流到达，学习当前任务时旧样本不可用，标签只用于评估。学生每题采 16 个含分析和最终答案的回复。对其中一条作教师强制评分时，把它从候选中移走，丢掉分析或答案缺失的其余回复，在剩下结果中按平均 token 对数概率取 8 个。两个教师都看这些参考，其中冻结教师还额外跑一次不看参考的条件。对比冻结教师有无参考的变化，再决定移动教师的修正能否进入目标。学生训练时只看输入和自己的前缀，最终评估也只用学生。

![TOSS 原文 Figure 2](assets/toss-fig2.png)

图 2（PDF 第 4 页）按采样、留一意见组、两教师、限幅目标读。被丢的文字不进教师上下文，当前回复则以 teacher forcing 逐位置比较。末端学生分布对软目标求逆 KL。中间两种教师是同架构的不同权重，不是额外调用一个更大模型。

### 公式、推导与算例

```math
\begin{aligned}
\mathrm{conf}(r_i)&=\frac1{L_i}\sum_{j=1}^{L_i}\log\pi_\theta(w_{ij}\mid x,w_{i,\lt j}),\\
a_v&=\log\pi_{\theta_0}(v\mid C_i,w_{i,\lt j}),\\
z_v&=\log\pi_{\theta_0}(v\mid C_\varnothing,w_{i,\lt j}),\\
f_v&=\log\pi_{\bar\theta}(v\mid C_i,w_{i,\lt j}),\\
g_v&=a_v-z_v,\quad \delta_v=f_v-a_v,\quad
u=1-\max_v e^{z_v}.
\end{aligned}
```

$`x`$ 是输入图与问题，$`i,j,v`$ 索引回复、位置、词表候选。$`L_i,w_{ij}`$ 是回复长度和已生成词。平均令长短回复可按几何平均词概率比较。$`C_i,C_\varnothing`$ 分别是带其他意见和仅原输入的上下文。$`\theta,\theta_0,\bar\theta`$ 是学生、冻结基模型、跟踪教师。$`a,z,f`$ 是三路逐词表对数分布。$`g`$ 在同参数上隔离意见作用，$`\delta`$ 在同意见上隔离权重差，$`u`$ 从冻结教师的无意见分布取不确定度。

```math
\begin{aligned}
s_v&=\lambda\mathbf1[\delta_vg_v>0]\,u\,\mathrm{clip}(\delta_v,-c,c),\\
q_v&=\frac{\exp(a_v+s_v)}{\sum_b\exp(a_b+s_b)},\\
L&=\mathbb E_{x,r}\frac1N\sum_i\frac1{L_i}
      \sum_j\mathrm{KL}(\pi_\theta^{ij}\Vert q^{ij}),\\
\bar\theta&\gets \alpha\bar\theta+(1-\alpha)\theta .
\end{aligned}
```

$`s_v`$ 是限幅增量，$`\lambda,c`$ 定整体强度和截断半径，$`b`$ 遍历词表。$`q^{ij}`$ 是本位置停止梯度的软目标，$`\pi_\theta^{ij}`$ 是只看输入的学生，$`N`$ 为采样数。没有额外的多数票结果奖励。$`\alpha`$ 是教师 EMA 系数，参数每步更新。由 $`0\le u\le1`$ 直接得加到未归一分数上的偏移绝对值最多 $`\lambda c`$。**本文推导** 对固定两词的对数赔率，归一化项抵消，所以两词相对偏移至多 $`2\lambda c`$；门关上一词的增量后，别处仍能通过归一化改变该词概率。

**本文算例。** 冻结教师无意见输出 (0.6, 0.4)，看意见后 (0.7, 0.3)，移动教师看相同意见输出 (0.8, 0.2)。两词改动同号，取 $`\lambda=0.5,u=0.4,c=1`$，得到增量约 0.027、−0.081。重归一后第一词约为 0.722，位于 0.7 和 0.8 之间。若移动教师反给第一词 0.65，第一词的门关闭。

### 实现、协议与局限

```text
initialize frozen teacher, tracking teacher and student from the base
for each unlabeled task in stream order:
    sample sixteen replies for each current example
    for each reply, assemble the eight best valid other opinions
    score frozen-with-panel, frozen-without-panel, and EMA-with-panel
    form detached guarded target and update via reverse KL
    update EMA and carry it and the student to the next task
evaluate the final student on every task
```

每个任务随机从测试集取 100 条无标签样本，两轮，AdamW 学习率百万分之一，EMA 0.99，$`\lambda=0.5,c=1`$。用 8 张 H100，评估四种底座，分别为 Qwen3-VL 8B、4B 和 Qwen2.5-VL 7B、3B。七个任务为 ScienceQA 等数据集，三个随机任务顺序取均值与标准差。实验按完整测试集评估，包含先前用于无标签适应的输入；两套流外数据另测泛化。论文未报总卡时、吞吐或三路教师 forward 相对投票基线的成本。

![TOSS 原文 Table 1](assets/toss-table1.png)

表 1（PDF 第 6 页）横向七个任务，右两列为全流完成后的平均准确率和遗忘指标。8B 从 56.36 到 60.37，对 TTRL 的 56.79 提高 3.58 个百分点；3B 从 33.33 到 50.99，对 TTRL 的 47.52 提高 3.47 个百分点。TTRV、TTPO 与 TTRL 走同一任务流；4B 的某些单任务分数较差。表 2 独立检查 POPE 与 MME 感知，4B 和 3B 的 TOSS MME 低于各自基模型，因此泛化改进要分指标读。

![TOSS 原文 Table 3](assets/toss-table3.png)

表 3（PDF 第 8 页）固定 8B，对比限幅系数、教师平滑和意见数量。$`\lambda=0`$ 得 57.07，0.5 得 60.37，1.0 回落至 58.44；直接用学生的 $`\alpha=0`$ 得 58.21。8 个意见胜过单意见和全部候选。表 C 另外比较方向门，平滑门 60.13 低于硬门 60.37，差 0.24 个百分点。留一规避显式自抄，但其他意见仍可能共享错误；更长任务流、严格分离适应样本的评估以及算力对齐都是未验证条件。

<a name="paper-reopd"></a>
<a name="user-content-paper-reopd"></a>

## 3. Leaping Beyond the Teacher via Reinforced On-Policy Distillation for Robotic Manipulation

首发 2026-12-17。已核实作者项目页、对应 GitHub 仓库和公开的训练目录。 [原文](https://arxiv.org/abs/2612.26675) · [v1 PDF](https://arxiv.org/pdf/2612.26675v1) · [作者项目](https://zzzyzh.github.io/reopd.github.io/) · [代码](https://github.com/zzzyzh/ReOPD)

### 原文 · 从模仿到独立探索

学生控制机械臂，环境一般到整条轨迹结束才给成功或失败。ReOPD 用固定 4B 教师给学生刚试过的动作打分，再与环境反馈共同训练 1B 学生。学生保留教师语言骨干的前四分之一层。初期教师主导，避免一次失败把所有局部好动作都压低；后期环境主导，允许学生发展教师很少做但有用的动作。OFT 并行输出 256 桶离散动作；Flow 从高斯噪声逐步生成连续动作，五步中随机挑两步使用可计算密度的随机去噪，推理全部回到确定性迭代。真机 HIL 用人类接管后执行的动作另行更新。

![ReOPD 原文 Figure 2](assets/reopd-fig2.png)

图 2（PDF 第 4 页）上方从环境采样到计算优先级并更新。下左图从视觉和指令经共享骨干接价值头、离散 logit 头或连续速度头。下右图给同一回放缓冲区里的自主及人工动作。图中教师为固定 SFT 检查点，环境分配的是一段动作的共同优势。

### 公式、推导与算例

```math
\begin{aligned}
d_t&=r_t+\gamma m_tV(s_{t+1})-V(s_t),\\
A_t^{\rm env,raw}&=d_t+\gamma\lambda_{\rm GAE}m_t A_{t+1}^{\rm env,raw},\\
A_{tj}^{\rm OPD}&=\log q_j(a_{tj}\mid s_t)-\log p_{{\rm old},j}(a_{tj}\mid s_t),\\
\widetilde A_{tj}^{\rm OPD}&=A_{tj}^{\rm OPD}/
      \sqrt{\mathrm{mean}_{t,j}[(A_{tj}^{\rm OPD})^2]} .
\end{aligned}
```

$`t,j`$ 索引决策和段内位置；$`s_t,a_{tj},r_t`$ 是观测状态、已执行动作项和环境奖励，末步外奖励为零。$`m_t`$ 屏蔽终止后的 bootstrap，$`V`$ 是价值头，$`\gamma,\lambda_{\rm GAE}`$ 为折扣和累积系数。$`d_t`$ 是一步时序差分残差，递推展开后得到它们的加权和。环境优势标准化为 $`\widehat A_t^{\rm RL}`$，广播到所有动作位置。$`q_j,p_{{\rm old},j}`$ 是教师和学生采样快照在相同状态下的概率；OFT 对已执行动作桶取 softmax 概率。教师信号除批 RMS，保留符号和零点。价值头另用环境回报作回归目标。

```math
\begin{aligned}
\omega_n&=\frac{(1-\varphi)n}{\varphi(N-1)+(1-2\varphi)n},\\
\alpha_n&=\tfrac12\left(1-\frac{\tanh(\kappa(\omega_n-1/2))}
                                       {\tanh(\kappa/2)}\right),\\
u,v&=\mathrm{order}_{\rm weight}
 (\alpha_n\widetilde A^{\rm OPD},(1-\alpha_n)\widehat A^{\rm RL}),\\
A^{\rm ReOPD}&=u+\mathbf1[uv>0]v .
\end{aligned}
```

$`n,N`$ 为当前与总迭代数，$`\kappa=6`$ 控制过渡陡峭程度，$`\varphi=1/4`$ 指定交接点。代入 $`n=0,N-1`$ 得权重 1 和 0；代入 $`n=\varphi(N-1)`$ 得 $`\omega_n=1/2`$、$`\alpha_n=1/2`$。第三行是本文对原文分段式的简写：按系数大小把对应加权项置为领导 $`u`$ 或跟随 $`v`$，平局环境领导。指示函数把相反方向归零，因此次要信号无法翻转主导符号。人工动作绕过融合，优势改用本批最大标准化环境优势。

```math
\begin{aligned}
\rho_{tj}&=p_{\theta,j}(a_{tj}\mid s_t)/p_{{\rm old},j}(a_{tj}\mid s_t),
\quad \rho_t=\prod_j\rho_{tj},\\
\rho_t^{(j)}&=\rho_{tj}\,\mathrm{sg}[\rho_t/\rho_{tj}],\\
J&=\widehat{\mathbb E}_t\sum_j
 \min\!\bigl(\rho_t^{(j)}A_{tj},
 \mathrm{clip}(\rho_t^{(j)},1-\epsilon_-,1+\epsilon_+)A_{tj}\bigr).
\end{aligned}
```

$`p_{\theta,j}`$ 是更新中的学生，$`\rho_t`$ 是动作段联合概率比，位置代理 $`\rho_t^{(j)}`$ 数值相同但只对第 $`j`$ 项传梯度。$`A_{tj}`$ 是融合后的信用，采样和信用固定，$`\epsilon_-,\epsilon_+`$ 为 0.2、0.28。最大化 $`J`$，以其负值作为策略损失。Flow 在同一随机去噪步 $`k`$ 改用共享协方差 $`\sigma_k^2 I`$ 的高斯密度。对同一个采样行向量 $`z`$，取教师对数密度减旧学生对数密度，抵消常数，有

```math
A_{tkj}^{\rm OPD}=\frac{\|z-\mu_{{\rm old},j}\|_2^2-\|z-\mu_{T,j}\|_2^2}{2\sigma_k^2}.
```

$`\mu_{{\rm old},j},\mu_{T,j}`$ 为学生与教师预测的转移均值，$`I`$ 是单位阵。当前学生对旧学生的联合比是逐行高斯对数比求和再取指数，平方和即原文 Frobenius 范数。训练在被选中的两次随机转移各用一次段级裁剪，平均其目标。

**本文算例。** 教师归一信用 +0.8，环境 −0.5。初期 $`\alpha=0.75`$ 主导分 +0.6，冲突环境丢掉；末期 $`\alpha=0.25`$ 主导分 −0.375，冲突教师丢掉。若两者同为正分 0.8 和 0.5，后期融合为 0.575。离散动作分两位的概率比为 1.1、1.2 时，均按联合 1.32 判断裁剪，但各位只传该位置梯度。

### 实现与证据

```text
warm start teacher and student from supervised demonstrations
for each iteration:
    run the current student in closed loop and cache actual actions
    get terminal rewards and compute shared chunk advantages
    score the same stored bins or random transitions with the teacher
    scale credits, select scheduled leader and gate the follower by sign
    optimize the clipped chunk-ratio policy and the value head
    for human moves use batch-max environment credit directly
deploy the student policy with deterministic flow steps if applicable
```

原文仿真为 8 张 RTX PRO 5000，真机单张 RTX 4090；总卡时未披露。LIBERO 学生 SFT 每任务一条示范，教师使用套件全量示范。RoboTwin 学生每任务 1,000 条，教师另有 500 条随机化示范。仿真迭代采 512 条、四个 mini-batch；LIBERO Long 最多 400 轮，其余套件 250 轮。真机 Franka、Tianji 每任务预算分别 100、200 条，前期还要有人执行接管。论文报告真机 1B OFT 单段推理 37.6 毫秒，约为教师速度的 2.1 倍。

![ReOPD 原文 Table 2](assets/reopd-table2.png)

表 2（PDF 第 6 页）三次运行的 LIBERO 四套件，按每任务 50 次评估。OFT、Flow 总均分 98.3%、98.6%，7B VLA-OPD 为 93.4%，3B πRL 为 98.3%。不同外部模型的 SFT 和轨迹总量不同。RoboTwin 表 1 每任务 128 次评估，OFT 与 Flow 平均 84.3%、86.9%，论文 4B 对应教师为 72.1%、74.5%。

![ReOPD 原文 Figure 4](assets/reopd-fig4.png)

图 4（PDF 第 8 页）四列为套件，两行为离散与连续头。横轴训练迭代，纵轴单次运行成功率，横虚线为同动作头的 4B SFT 教师。对相同的 1B 初始化比较 RL、OPD 与组合，曲线能看启动速度和后期平台。图 5 的阶段权重和门控消融、附录的随机转移数量消融显示收益依赖阶段切换与符号一致性。图 4 为单次曲线，表格才汇报三次统计。RoboTwin 逐任务训练和四个真机任务范围有限，成功标签主要靠终局及人工；完整重训还取决于预训练与机器人示范能否取得。

<a name="paper-dual"></a>
<a name="user-content-paper-dual"></a>

## 4. Dual Teacher On-Policy Correction for Multi-Image Fine-Tuning

首发 2026-12-16。未定位专用训练仓库或内部训练图组下载，公开基础模型可单独复核。 [原文](https://arxiv.org/abs/2612.23617) · [v1 PDF](https://arxiv.org/pdf/2612.23617v1) · [官方底座](https://huggingface.co/Qwen/Qwen-Image-Edit-2511)

### 原文 · 联合生成学会一致性，也会学出串图

对同一参考图与多个文本提示，逐张独立采样会使主体变化；让每张图互看全部图像 token，图组一致性提高，但文本语义、背景和脸部可能从别的输出串过来。SFT 用文本注意力掩码限制每图只读自己的描述，保留跨图视觉通信。以 0.1 概率丢参考图，迫使网络从其他带噪图学方法。帧轴 RoPE 将输出排在 0 至 $`N-1`$，参考图错开到 10。接着学生自己跑去噪轨迹，冻结单图教师作独立预测，随学生 EMA 更新的多图教师作联合预测，两者都在学生实际走过的状态回归速度。

![Dual Teacher 原文 Figure 2](assets/dual-fig2.png)

图 2（PDF 第 3 页）左侧显示联合 DiT 欲读的输入、每图文本与掩码；右侧显示 SFT 移离单图生成分布后，两个教师在同一学生状态的输出如何进入损失。箭头区别单图独立前向与多图联合前向。

### 原文公式和本文推导

```math
\begin{aligned}
p_{\rm ind}(x\mid r,c)&=\prod_{i=1}^N p_{\rm base}(x_i\mid r,c_i),\\
\mathcal A(V_i)&=V_r\cup\bigcup_{j=1}^N V_j\cup T_i,\\
P_{i,h,w}&=(i-1,h,w),\quad P_{r,h,w}=(\Delta,h,w),\\
L_{\rm trans}&=\mathbb E_{\tau\sim p_\theta}\sum_t
 D\bigl(p_\theta(\cdot\mid z_t,c)\Vert p_\phi(\cdot\mid z_t,c)\bigr).
\end{aligned}
```

$`x=(x_1,\ldots,x_N),r,c=(c_1,\ldots,c_N)`$ 是目标组、参考和图别提示。首式是独立生成的条件分解，联合模型解除该假设。$`V_i,V_r,T_i`$ 指第 $`i`$ 张视觉、参考视觉与第 $`i`$ 张文本 token，$`\mathcal A`$ 为可见域。$`h,w`$ 是区域坐标，$`\Delta=10`$ 为参考帧位。$`p_\theta,p_\phi`$ 是师生转移，$`\tau,z_t,t`$ 表示轨迹、潜状态和离散时间，$`D`$ 是转移散度。依原文通用 OPD 描述，流匹配用带权速度回归实现。若两高斯转移方差固定相同，KL 等于均值差平方除以两倍方差；Euler 均值差等于步长乘速度差，便得到带权速度回归的直觉。此处推导用于解释，不额外假定实验使用随机高斯转移。

```math
\begin{aligned}
z_\sigma&=\mathrm{Concat}_{i=1}^N(z_{\sigma,i}),\\
v_B&=\mathrm{Concat}_i f_{\theta_B}(z_{\sigma,i},\sigma),\\
v_M&=f_{\theta_M}(z_\sigma,\sigma),\quad v_S=f_\theta(z_\sigma,\sigma),\\
\lambda_M(\sigma)&=(1-\sigma)\alpha_L+\sigma\alpha_H,\quad \lambda_B=1-\lambda_M,\\
L_{\rm OPD}&=\mathbb E_{z_\sigma\sim\tau_\theta}
  [\lambda_B\|v_S-v_B\|^2+\lambda_M\|v_S-v_M\|^2],\\
\theta_M&\gets \mu\theta_M+(1-\mu)\theta .
\end{aligned}
```

$`\sigma`$ 是归一化噪声级，$`z_{\sigma,i}`$ 是每张生成图的带噪潜变量，$`f`$ 是速度网络，$`B,M,S`$ 分别为冻结单图、多图 EMA 和学生分支。$`\alpha_L=0.2,\alpha_H=0.8`$，越早高噪越让多图教师定结构，低噪由单图教师更多决定细节。$`\theta_M`$ 与学生均从 SFT 初始化，$`\mu=0.9`$。对 $`v_S`$ 展开并配方，得到与回归目标 $`\lambda_Bv_B+\lambda_Mv_M`$ 仅差一个与学生输出无关的常数。整个 OPD 没有单独结果奖励。原文 SFT 阶段学习参考条件下的流匹配速度，OPD 阶段才用学生去噪状态以及此处的两个教师目标。

**本文算例。** 同一标量速度分量，单图教师是 1、多图教师是 3。噪声 0.75 时多图权为 0.65，最优速度 2.3；噪声 0.25 时权为 0.35，最优速度 1.7。实际速度是整组潜空间向量，各图提示仍由掩码提供约束。

### 数据、成本与实验

```text
curate same-subject real groups and image-specific descriptions
joint-SFT on noisy images with per-image prompt masks and occasional reference drop
initialize student and EMA multi-image teacher from SFT; freeze the base copy
roll out ten ODE steps from the student
at visited latents run separate-image base and joint-image EMA passes
regress velocities with noise-dependent weights, then update EMA
at inference generate the specified image group jointly
```

内部 120K 图组中，2、3、4 张输出占 58.75%、26.29%、14.96%。按元数据聚合，滤分辨率、重复与质量；人像使用检测、嵌入匹配和 Qwen3-VL-32B-Instruct 复核并标注提示，排除遮挡和明显拷贝。两组骨干为 Qwen-Image-Edit-2511 与 Qwen-Image-2.1，本文未从该论文独立确认两组总参数，各阶段使用 rank 64 LoRA、全局批 64、学习率万分之一。SFT 15,000 步、OPD 500 步。表 8 在 8 张 GPU 上分别是 105.1 加 53.2、121.7 加 36.6 卡时；表未注明训练卡型号。默认推理 40 步、672×960。附录列不同底座／阶段 CFG 配置，不能假定所有行共用一个引导值。

![Dual Teacher 原文 Table 1](assets/dual-table1.png)

表 1（PDF 第 6 页）Human 测试集按各底座分块。输出互相一致用 O–O，对参考一致用 I–O，另看脸部拷贝、文本对齐、质量和跨图泄漏。Edit-2511 的 SFT-Multi 到 OPD，O–O ArcFace 0.5478 → 0.6013，I–O ArcFace 0.5668 → 0.6446，泄漏 0.094 → 0.038。原始 Base 泄漏为 0，OPD 尚有残余。单图 SFT 与多图 SFT 使用同一图源数据，Base-Prev／AllPrev 逐图追加先前出图当参考；DreamShot 等外部系统的生成架构不同。

![Dual Teacher 原文 Figure 5](assets/dual-fig5.png)

图 5（PDF 第 8 页）用 Edit-2511 比较有无参考丢弃时，其他输出图的视觉注意权重变化；横轴为噪声级与去噪步骤，纵轴为层，颜色显示注意力质量的百分点差，受控比较为同骨干的 SFT 设计。更多跨图关注提供可行机制，仍需用表 3 的一致性、画质与串图验证。表 3 去 EMA 的 O–O ArcFace 0.5793，完整 0.6013；固定平权和单一教师都有代价。方法重点是一参考、小图组和身份一致性，缺内部数据和完整代码，不能凭公开底座复刻数值。合规取得的数据可帮助复现损失，但不能补齐原作者的数据分布。

<a name="paper-pace"></a>
<a name="user-content-paper-pace"></a>

## 5. PACE: Progress-Aware Curriculum from Execution Feedback for Agentic Reinforcement Learning

首发 2026-12-16。原文和定向检索未找到专用训练仓库。附录公开算法、恢复规则、诊断提示及训练超参。 [原文](https://arxiv.org/abs/2612.23090) · [v1 PDF](https://arxiv.org/pdf/2612.23090v1) · [ALFWorld 官方代码](https://github.com/alfworld/alfworld)

### 原文 · 先决定练哪类错误，再决定从哪一步重来

完整交互成本高，从旧前缀继续可以集中练习，但历史状态会过时，也可能反复练同一批。外部诊断模型找出失败轨迹中最先被判为错误的行动，给出类型与置信度；训练将错误前的历史、源策略 logprobs、恢复信息和用过次数入池。分桶键为任务类型与错误类型。每轮先按两个窗口错误下降量选桶，再按记录动作概率漂移、重练次数和不确定性选场景。回放历史动作以重建环境，剩余步数内由当前学生继续，保持大部分完整从头采样。技能文本只用于采完后的评分，不出现在学生的采样或部署输入。

![PACE 原文 Figure 2](assets/pace-fig2.png)

图 2（PDF 第 4 页）从左到右是环境反馈和记忆、两级课程、完整及局部采样与加权更新。中间的类别进展和场景优先级决定分配，右侧错误发生率决定该类别的训练权重。箭头回到左侧的完整任务供应统计与候选状态。

### 公式、机制与算例

```math
\begin{aligned}
r_{bk}^{v}&=N_{bk}^{v}/N_{qk}^{v},\quad G_{bk}=r_{bk}^{\rm old}-r_{bk}^{\rm recent},\\
D_{ik}&=\frac1{L_i}\sum_j\Big|\log\pi_k(a_{ij}\mid h_{ij})
                            -\log\pi_{k_i}(a_{ij}\mid h_{ij})\Big|,\\
\Delta H_{ik}&=H_k(x_i^{\rm fork})-H_k(x_i^{\rm initial}),\\
V_{ik}&=-\lambda_D P_{bk}(D_{ik})-\lambda_C P_{bk}(C_{ik})
                        +\lambda_H P_{bk}(\Delta H_{ik}).
\end{aligned}
```

$`b=(q,e)`$ 是任务类别 $`q`$ 与错误类 $`e`$，$`k`$ 迭代，$`v`$ 是旧／新窗口。$`N^v_{bk}`$ 数最早错误归此类的失败，$`N^v_{qk}`$ 数可用的同任务类完整采样。两窗口均有数据、桶非空且 $`G>0`$ 才参与局部练习选桶，其余仍可能由完整采样覆盖。$`i,j,L_i`$ 为案例、行动内容位置、所用位置数；$`a_{ij},h_{ij}`$ 是旧行动及对应历史，$`\pi_k,\pi_{k_i}`$ 是当前与收集时策略。$`D`$ 小表示记录动作概率仍相近，不能代表整词表 KL。$`C_{ik}`$ 计过去 20 轮有效局部组重练数。$`H_k(x)`$ 对独立短探针逐位计算全词表熵 $`-\sum_vp_v\log p_v`$ 后取平均，$`x^{\rm fork},x^{\rm initial}`$ 为局部起点和初始点。$`P_{bk}`$ 是桶内筛后升序百分位，用 $`(\mathrm{midrank}-1)/(n-1)`$ 化到同一尺度，单例取 0.5。三权重皆 1，选 $`V`$ 最大案例。保留较高熵差供探索，同时扣除漂移与重复。

```math
\begin{aligned}
q_u&=R_{g,j}-0.1I_u,\quad A^{\rm out}_{ut}=(q_u-\bar q_g)M_{ut},\\
A^{\rm skill}_{ut}&=\alpha_s\,\mathrm{sg}\!\left[
 \log\frac{\pi_{\rm old}(a_{ut}\mid x_u,z_u,a_{u,\lt t})}
                {\pi_{\rm old}(a_{ut}\mid x_u,a_{u,\lt t})}\right],\\
\widetilde r_{bk}&=(N_{bk}^{\rm recent}+1)/(N_{qk}^{\rm recent}+2),\\
w_{bk}&=\widetilde r_{bk}/\mathrm{mean}_{b'\in\mathcal B_k}\widetilde r_{b'k},\\
\widehat A_{ut}&=w_u(A^{\rm out}_{ut}+A^{\rm skill}_{ut}).
\end{aligned}
```

$`u,t`$ 分别是环境一步的回复行和该行的新 token，$`g,j`$ 是采样组、组内轨迹。$`R_{g,j}`$ 是终局奖励，$`I_u`$ 标无效行动，$`\bar q_g`$ 按该组摊平后的回复行均值。$`M_{ut}`$ 是有效 token 掩码，组优势不除标准差。$`x_u,z_u,a_{ut}`$ 是学生原提示、诊断模型提炼的技能、已生成词。外部模型给步骤或回合纠错说明，真正打分是同一批冻结策略 $`\pi_{\rm old}`$ 对相同 token 有无技能的似然比，系数 $`\alpha_s=0.001`$。有步骤技能优先，缺有效技能的 token 优势为零。$`\mathcal B_k`$ 是本轮计划用于局部采样的类别，Beta(1,1) 平滑避免零率，$`w_{bk}`$ 归一至这些类别简单平均为一。完整轨迹 $`w_u=1`$，局部取所属类别权重。

```math
\begin{aligned}
\rho&=\pi_\theta(a\mid h)/\pi_{\rm old}(a\mid h),\\
L_c&=\max(-\widehat A\rho,-\widehat A\,\mathrm{clip}(\rho,0.8,1.2)),\\
L_{\rm PPO}&=
 \begin{cases}
 \min(L_c,-3\widehat A), & \widehat A\lt0,\\
 L_c, & \widehat A\ge0 ,
 \end{cases}\\
d&=\log[\pi_\theta(a\mid h)/\pi_{\rm ref}(a\mid h)],\\
L_{\rm KL}&=\mathrm{clip}(e^{-d}+d-1,-10,10),\\
L_{\mathcal M}&=\frac{\sum_{ut\in\mathcal M}M_{ut}(L_{\rm PPO}+0.01 L_{\rm KL})}
                       {\sum_{ut\in\mathcal M}M_{ut}} .
\end{aligned}
```

$`\theta`$ 是训练策略，$`h,a`$ 简写为该行条件和采样词。$`\rho`$ 换算当前与采样策略概率，$`L_c`$ 是 PPO 损失写法，负优势再限尖峰。$`\pi_{\rm ref}`$ 固定为 RL 初始策略；$`d`$ 的未裁剪表达式若在当前策略取期望，$`e^{-d}`$ 期望为一，因而只余逆 KL，这说明附录里所谓低方差估计。类别权已在 $`\widehat A`$ 内，不缩放 KL。$`\mathcal M`$ 为微批，先各微批按有效 token 平均再累计梯度，和全批一次性按 token 平均可能不同。

**本文算例。** 一桶完整任务前期 50 条里 15 次首错，最近 50 条里 9 次，$`G=0.30-0.18=0.12`$。另一个入选桶最近 4 次，两桶平滑错误率分别 10/52、5/52，归一化权 1.333、0.667。第一桶某行结果优势 +0.2，技能让这个词概率从 0.10 到 0.20，学生优势约 $`1.333(0.2+0.001\log2)=0.268`$。该项被加权，因为本次局部采样的桶错误仍更常见。

### 实现、预算、基线与读图

```text
warm up from initial environment states and diagnose finished trajectories
for each iteration:
    select eligible error categories using prior full-rollout windows
    rank valid cases by drift, reuse and short-probe entropy difference
    restore each selected historical prefix under its original budget
    sample fresh local and full continuations with the current actor
    diagnose completed trajectories and score replies with and without skills
    apply incidence-weighted advantage, dual-clipped PPO, and reference KL
    record valid local uses; refresh categories from full rollouts
at evaluation use only the actor, starting every task from its beginning
```

实验为 Qwen3-1.7B、4B，在 ALFWorld、WebShop 和搜索问答上做 200 轮，10 轮完整采样热身。ALFWorld、WebShop 每轮 32 组，局部最多 8 组；搜索 128 组，局部最多 16；每组八条新续写。窗口各五轮，误差池上限 512 案例。外部 Qwen3.8-Flash-125B 同时提取技能与错误标签，诊断失败不造技能信号。历史动作重放消耗原任务步数，恢复失败屏蔽对应组。原文详细配置为一节点八张 GPU、4B ALFWorld 学习率百万分之一、梯度裁剪 2.0；未查到具体训练 GPU 型号、全程 GPU 小时或外部诊断调用的总成本。

![PACE 原文 Table 1](assets/pace-table1.png)

表 1（PDF 第 7 页）用 4B 的最终检查点。ALFWorld 是 274 个任务的 pooled micro 成功率，搜索是七个数据集均分，WebShop 同时报得分和成功率，三方向在总均分等权。PACE 总分 73.79、OPID 66.43、GRPO 63.13；4B ALFWorld PACE 92.15，Skill-SD 84.85。模型 1.7B 上 WebShop 成功率 OPID 反而更高。原文每设置四次固定权重解码，只反映推理波动。不同基线的训练辅助计算不等。

![PACE 原文 Figure 3](assets/pace-fig3.png)

图 3（PDF 第 8 页）三图分别是同共有完整任务的成功率、每轮新采 actor token 百万数、按名义查询预算的成功率。比较 4B ALFWorld 的 GRPO、OPID 与 PACE。图内约 32% 是找相同成绩后对 OPID 做线性插值的查询节省，未包含探针、恢复、技能诊断与其他训练算力。表 2 在共用训练器、恢复规则与局部额度下，完整采样 83.94、最近失败 86.86、双层分配 92.70；表 3 去重练惩罚降至 84.31、去发生率加权到 89.05。持续难错可能因进展为零被局部课程跳过。跨环境复现还需可靠的早错标签与可恢复历史，现有发布不足以直接重跑整个流水线。

## 基础阅读

- OPD 用学生能到达的前缀来问教师。在读 DSD、ReOPD 或 PACE 之前，可先看在线与离线的采样条件如何改变监督。 [Thinking Machines Lab 团队文章](https://thinkingmachines.ai/blog/on-policy-distillation/) · [GKD 基础论文](https://proceedings.mlr.press/v235/agarwal24a.html) · [TRL 蒸馏实现文档](https://huggingface.co/docs/trl/distillation_trainer)
- 想连起轨迹奖励、重要性采样和裁剪，可对照 PPO、GRPO 与 GAE 的定义。 [PPO 原文](https://arxiv.org/abs/1707.06347) · [GAE 基础论文](https://arxiv.org/abs/1506.02438) · [TRL GRPO 文档](https://huggingface.co/docs/trl/grpo_trainer)
- 流匹配把生成看作借速度场将噪声推向数据的过程，有助于理解连续动作和多图潜状态为何蒸馏的是速度或转移密度。 [Flow Matching 论文](https://arxiv.org/abs/2210.02747) · [Diffusers 官方调度器文档](https://huggingface.co/docs/diffusers/api/schedulers/flow_match_euler_discrete)
