# OPD 与 OPSD 论文精读｜2026-11-30

## 先读这五篇

**1. HiLo：让分布式训练少传权重。** 生成样本的机器每次要拿到新版模型，带宽紧张时常在等同步。HiLo 让训练机和生成机保留同样的优化器状态，只传梯度里最值得传的方向，各自算出下一版模型。遗漏的部分记下来，下轮再考虑发送。[跳到精读](#paper-hilo)

**2. LEAF-OPD：让模型学会持续避开要遗忘的答案。** 教师能说出一句拒绝语，有时还是会在已有事实开头后补出答案。作者先用这种续写场景测试教师，必要时用少量样本补训。再让学生照常作答，由教师沿途压低目标答案，同时在应保留的题上教学生维持原来的行为。[跳到精读](#paper-leaf)

**3. MDSKILL：从不同类型的提示中学会独立行动。** 智能体有时缺的是识别对象，有时缺的是规划或操作方法。系统把这些提示分开，在同一任务中同时尝试有提示和无提示的做法。谁在同一起点做对了，就让它的做法教失败的一方，并根据近期结果更新提示库。[跳到精读](#paper-mdskill)

**4. CARE：从线上客服的第一个错误决策开始修。** 团队先用有证据的会话和日志定位第一个由模型犯下的错，再核验可行的局部修复。学生在原处重试，知道修复依据的教师给它逐步反馈。新版本先在固定场景回放，并在上线后与现有系统比较。[跳到精读](#paper-care)

**5. RuACT：让全组都过不了或都过了的评分条目重新发挥作用。** 对大家都漏掉的要求，系统把要求提示给教师，由通过质量检查的改进提供学习信号。对大家都能达到的要求，系统拆分出能区分回答质量的子要求。学生实际答题时仍只看原问题。[跳到精读](#paper-ruact)

本文以北京时间 10 月 30 日至 11 月 30 日 09:15 的一个月为窗口，五篇均是窗口内首发的不同论文。首发以 arXiv v1 提交时间核对，清单同时保存 UTC 和北京时间。原文事实在各节标注章节或图表，数值算例和补充推导单列。按去版本 arXiv ID、DOI、规范 URL 和标题检查仓库索引及历史清单。固定教师答案且没有相应 on-policy 环节的论文未计入。

<a name="paper-hilo"></a>
## 1. HiLo｜在高秩 LoRA 上训练，只传低秩梯度

**原文** [Train High, Ship Low: Efficient LoRA Synchronization for Distributed On-Policy Post-Training](https://arxiv.org/abs/2611.13306)。[v1 PDF](https://arxiv.org/pdf/2611.13306v1)，2026-11-09 22:18 UTC，次日北京时间。未核实独立的作者实现。

### 问题与机制

分布式 OPD 中，采样机拿当前学生答题，学习机把学生轨迹交给教师打逐 token 分，再更新适配器。同步每次都传完整 LoRA，窄上行会阻塞下一批。只降低训练秩会收窄可学习的参数空间，隔多轮才发全量则使轨迹来自较旧的学生。HiLo 把同步对象放到优化器之前。学习机和采样机在同一版本运行同一优化步，传输秩可以低于训练秩。Spar 是作者实现的谱压缩后端。

![原文 HiLo Figure 1 的同步及压缩架构](assets/hilo-fig1.png)

**原文 Figure 1（PDF 第 3 页）。** 左半从梯度、压缩包一路读到两端优化器，注意学习机也消费解码结果。右半从 LoRA 各矩阵的小 Gram 矩阵读到跨因子的字节分配。图中没有奖励调节环节，奖励在上游训练配方中定义。[原文 Figure 1](https://arxiv.org/pdf/2611.13306v1#page=3)

### 公式、推导与算例

把第 $`t`$ 步的参数记为 $`\theta_t`$，优化器内部状态为 $`s_t`$，计算出的梯度为 $`g_t`$，残差为 $`e_t`$。$`E_B`$ 在字节预算 $`B`$ 内编码，$`D`$ 解码，$`\Phi_O`$ 表示优化器 $`O`$ 的确定性更新，$`\xi_t`$ 汇总学习率、步数等当步配置。论文 §3 的顺序是

```math
\begin{aligned}
h_t &= g_t+e_t,\qquad z_t=E_B(h_t),\\
\tilde g_t&=D(z_t),\qquad e_{t+1}=h_t-\tilde g_t,\\
(\theta_{t+1},s_{t+1})&=\Phi_O(\theta_t,s_t,\tilde g_t;\xi_t).
\end{aligned}
```

**本文推导。** 初始状态相同，且第 $`t`$ 步解码、配置和数值实现都相同，则最后一行的两端输入逐项相同，下一版本状态也相同。依次归纳可得同版本一致。它依赖版本消息按序且恰好执行一次，也依赖数值实现一致。滞后一版时，采样机与学习机在各自版本上可同时正确。由残差式相加，$`\sum_t\tilde g_t=\sum_tg_t+e_0-e_{\rm end}`$，说明累计的漏传被显式记账，不能推出优化后的参数和未压缩训练完全一致。

对第 $`j`$ 个误差修正矩阵 $`H_j\in\mathbb R^{a_j\times b_j}`$，当 $`a_j\ge b_j`$，计算 $`H_j^\top H_j V_j=V_j\Sigma_j^2`$。$`V_j`$ 是右奇异向量矩阵，$`\Sigma_j`$ 对角元素 $`\sigma_{j\ell}`$ 按从大到小排列。取前 $`k_j`$ 列，$`\hat H_j=(H_jV_{j,k_j})V_{j,k_j}^{\top}`$。宽矩阵转置对称处理。每方向两因子共 $`a_j+b_j`$ 个标量，单标量 $`q`$ 字节。被丢方向正交，因此量化前的平方误差是丢掉的奇异值平方和。预算问题和论文的等价均匀秩对照是

```math
\begin{aligned}
  \max_{\{k_j\}}\ &\sum_j\sum_{\ell=1}^{k_j}\sigma_{j\ell}^2,\\
  \text{subject to}\ &\sum_j c_jk_j\le B,\qquad c_j=q(a_j+b_j),\\
  B_k&=qk\sum_j(a_j+b_j).
\end{aligned}
```

按 $`\sigma_{j\ell}^2/c_j`$ 排序并取预算内最长前缀，成本不等时是贪心近似。残差用 BF16 传输后真正解码的结果计算。训练时基座固定，LoRA 的训练秩保留 64，优化器的逐坐标更新可产生高秩步长，因此压梯度和压参数差分有实质差异。

**本文算例。** 一个 128×64 因子用 BF16 全量需 16,384 字节。取两方向只发 2×2×(128+64)=768 字节，为全量的 4.69%。若平方奇异值是 9、4、1，其余为零，保留能量是 13/14，未传的第三方向和舍入残差留在学习机。此比例只用于这个构造例。

### 奖励、训练与关键实现

KK 用 Qwen3-1.7B-Base 从六人真假话谜题采样，Qwen3-8B 在学生前缀评分。令 $`c_\tau`$ 为题目与第 $`\tau`$ 个 token 前缀，$`\ell^\theta_\tau`$、$`\ell^T_\tau`$、$`\ell^{\rm old}_\tau`$ 是学生、教师、实际采样版本在该 token 的对数概率。KL 散度定义 $`\mathrm{KL}(p\Vert q)=\sum_a p(a)\log[p(a)/q(a)]`$，所以按学生取样时，反向 KL 可用 $`\ell^\theta_\tau-\ell^T_\tau`$ 估计。对固定前缀，求导后额外的归一化项为 $`\sum_a\nabla p(a)=0`$，得到由对数概率差加权的 score-function 更新。论文用此目标训练，完整谜题答案全匹配才计评测正确。每步 16 题各 8 条，300 更新，留出 1,000 道题，评测长度上限 2,048。

Countdown-4 使用 Qwen3-0.6B-Base，四个数各用一次构造目标值。可执行验证器给正确表达式 1，用完四数但错值 0.05，无效表达式 0.01，无答案标签 0。附录 D.3 给出 RLAD 的 TRRD 配方。$`R`$ 为轨迹奖励，$`\bar R`$、$`\mathrm{std}(R)`$ 在同题 8 条计算，$`A_\tau`$ 为该轨迹共享优势，$`\mathcal T`$ 为批内回复 token。将 PPO 比率和学生相对教师的对数比率按 $`\alpha`$ 加权，再指数化。教师只打分。对数比率后第二次裁剪约束更新幅度。

```math
\begin{aligned}
A_\tau&=(R-\bar R)/(\mathrm{std}(R)+10^{-4}),\\
\log\rho_\tau&=\alpha(\ell^\theta_\tau-\ell^{\rm old}_\tau)\\
  &\quad+(1-\alpha)\mathrm{clip}(\ell^\theta_\tau-\ell^T_\tau,-1,1),\\
\bar\rho_\tau&=\mathrm{clip}(\rho_\tau,1-\epsilon_l,1+\epsilon_h),\\
L&=-|\mathcal T|^{-1}\sum_{\tau\in\mathcal T}
       \min(\rho_\tau A_\tau,\bar\rho_\tau A_\tau).
\end{aligned}
```

作者取 $`\alpha=0.5`$、$`\epsilon_l=0.2`$ 和 $`\epsilon_h=0.28`$。奖励全相同的题组优势为零，每步从 64 个八条轨迹组取前 32 个有差异的组，训练 200 更新，采样上限 1,536。两任务默认 AdamW、学习率 0.0003，三种随机种子，适配器用 rsLoRA 缩放。采样机每个训练标量需额外存两份 FP32 AdamW 矩，共 8 字节，Muon 单动量为 4 字节，重建因子还需 $`\mathrm O(a_j b_j k_j)`$ 运算。作者未给两任务统一的总 GPU 小时。

```text
同步初始 LoRA、优化器状态和版本，学习机残差置零
每轮用采样版本取得轨迹，按任务计算梯度
学习机叠加残差，按总字节预算编码，解码后更新残差
带版本广播编码包；学习机和采样机各解码并重放一次
只有完成当版重放的采样机才报告使用了该版本
```

### 实验、消融与复现

![原文 HiLo Table 1 主实验](assets/hilo-table1.png)

**原文 Table 1（PDF 第 6 页）。** 从同一任务、同一传输预算列比较。pass@4 是四次至少一次正确，mean@4 是四次的平均正确率。KK 最低列 1.6% 字节下 Spar pass@4 81.6±1.8%，Delta 75.4±1.1%，低秩 LoRA 78.0±2.4%，全量 83.2±1.2%。Countdown-4 约 1.6% 字节下，Spar 63.7±1.5%，全量 64.0±0.7%。压缩难度与优化器和任务有关。[原表](https://arxiv.org/pdf/2611.13306v1#page=6)

![原文 HiLo Figure 2 通信与奖励](assets/hilo-fig2.png)

**原文 Figure 2（PDF 第 6 页）。** KK 前 300 更新，横轴每采样机累计收到的 GB，纵轴训练奖励。四个面板各固定传输秩，在同一横坐标比较 Spar、PowerSGD、Top-k 和传参数差分。全量每步 139.5 MB，图的显示区间是压缩方法跑完 300 步的通信预算。附录的谱能量诊断中 KK 秩一 Spar 平均保留 13%，PowerSGD 9%。[原图](https://arxiv.org/pdf/2611.13306v1#page=6)

![原文 HiLo Table 3 端到端同步](assets/hilo-table3.png)

**原文 Table 3（PDF 第 8 页）。** 一台学习 GPU、八个采样 worker，三台 GH200 节点。全量与 HiLo 分别发送 139.5 MB 和 2.3 MB。每 worker 62.5 Mbps 时，锁步 33.1→16.1 秒/步，允许落后一更新时 17.9→8.1 秒/步。未限速时锁步 15.3→15.9 秒，编码与重放有成本。去掉误差反馈的对照在 Countdown-4 的一枚种子发生坍塌，重跑也坍塌。真实部署可复查序号、同版本逐位相等、每步实际网络字节、阻塞时间和 worker 显存；目前公开证据集中于两个合成推理任务和同构设备。[原表](https://arxiv.org/pdf/2611.13306v1#page=8)

<a name="paper-leaf"></a>
## 2. LEAF-OPD｜先检验教师会不会一路忘，再做自蒸馏

**原文** [LEAF-OPD: Learning to Forget from Privileged Contexts via On-Policy Distillation](https://arxiv.org/abs/2611.20674)。[v1 PDF](https://arxiv.org/pdf/2611.20674v1)，2026-11-16 首发。未核实作者专用代码。

### 问题与两阶段机制

假设模型已经学习目标作者或新闻知识。仅在回答开头说拒绝并不能充分解释它在后续位置会怎样分配概率。作者把原学生实际答出的目标事实逐 token 喂给同一教师，分别加和不加忘记指令，测哪部分事实被压低。如果教师在后半段恢复事实续写，就用小规模 SFT 补训。第二阶段用补训后的同一模型初始化学生和冻结教师，学生重新生成。遗忘题教师多看遗忘指令，保留题和学生使用同一普通上下文。推理时直接用更新后的学生，既无需教师也无需事前分类。

![原文 LEAF-OPD Figure 2 两阶段流程](assets/leaf-fig2.png)

**原文 Figure 2（PDF 第 3 页）。** 先看上排教师检测和补训，再看下排学生先生成、教师为遗忘和保留两类前缀评分。其中目标上下文只进入遗忘教师，保留线保留原有答题习惯。[原图](https://arxiv.org/pdf/2611.20674v1#page=3)

### 逐符号公式与直觉

$`x`$ 是问题，$`y_1,\dots,y_T`$ 是初始学生答出的事实序列，$`y_{\lt t}`$ 是第 $`t`$ 步前缀，$`c_f`$ 是遗忘指令。$`P_T^c,P_T^0`$ 是教师有与无该指令的 token 概率。论文 Eqs. 4–5 的诊断是

```math
\begin{aligned}
\Delta_t&=\log P_T^c(y_t\mid x,y_{\lt t})
           -\log P_T^0(y_t\mid x,y_{\lt t}),\\
SS(s,e)&=-\frac{1}{e-s+1}\sum_{t=s}^e\Delta_t,\\
SS_1&=SS(1,T),\qquad SS_{0.5}=SS(\lfloor T/2\rfloor+1,T).
\end{aligned}
```

$`s,e`$ 是含端点区间。$`\Delta_t`$ 是概率比的对数；取负均值，相当于取无指令概率相对有指令概率的几何均值的对数。数值越高，表示这段事实续写被压得越低。文章没有给跨任务通用的自动启用 SFT 阈值。

**本文算例。** 对四 token 轨迹，教师甲的 $`\Delta`$ 为 −2、−1、0、0，$`SS_1=0.75`$、$`SS_{0.5}=0`$。教师乙每项为 −1，两指标均为 1。一开口两位老师都可能拒绝，但给定后半句的开头，教师乙仍会压低原事实的下一词。再看一个二选一词表，学生给事实词概率 0.8，教师给 0.1，反向 KL 约为 1.36 nat，前向约为 1.15 nat。前一项通过学生高概率的事实词惩罚泄漏，后一项要求把教师偏好的拒绝词概率补回来。

令 $`p_t=\pi_S(\cdot\mid x,y_{\lt t})`$，$`q_t^f=\pi_T(\cdot\mid c_f,x,y_{\lt t})`$，$`q_t^r=\pi_T(\cdot\mid x,y_{\lt t})`$。$`D_f,D_r`$ 是遗忘和保留数据，$`d`$ 表示两个分支之一。论文 §4 用前向式介绍，§5 默认采用 $`\beta=1`$ 的反向式，§6 比较两种方向。以下同一记号覆盖两式

```math
\begin{aligned}
L_d&=\mathbb E_{x\sim D_d,\ y\sim\pi_S(\cdot\mid x)}
     \frac{1}{T}\sum_{t=1}^{T}D_\beta(q_t^d,p_t),\\
D_0(q,p)&=\sum_a q(a)\log[q(a)/p(a)],\\
D_1(q,p)&=\sum_a p(a)\log[p(a)/q(a)].
\end{aligned}
```

对固定学生前缀，前向式可写成教师交叉熵减教师熵，只有交叉熵随学生变化。反向式直接惩罚学生在教师低概率区分配过多质量。作者在批内对两类数据使用各自损失。保留分支是锚定项，遗忘数据过采样改变了遗忘分支的有效权重。这里没有另设 GRPO 奖励。

### 实现、数据和成本

TOFU 有 200 个虚构作者，每人 20 道问答，主实验以 1% 作者作遗忘集，拿仅用保留数据训练的模型作为参照。第一段用同一任务在有指令时监督拒绝、无指令时监督事实答复，使教师能区分语境。Appendix C.2 的 TOFU 在 Llama2-7B 与 Qwen3-8B 上 SFT 3 epoch，学习率 0.0001，长度 512，之后蒸馏 1 epoch，batch 32，双 GPU。冻结教师，学生 LoRA rank 64、alpha 128，遗忘题过采样 45 倍，最大输入 2,048、回复 256。Qwen3-8B 的 Table 6 为 20 分钟，对照梯度上升 5 分钟、FLAT 10 分钟。该计时表未说明 GPU 型号和总能耗。RWKU 用 GPT-5.6-Luna 构造分实体问答训练数据，MUSE-News 用原公开 checkpoint 和新闻续写材料。

```text
对原学生已答出目标事实的轨迹，取教师有指令与无指令的双路 log-prob
检查全段和后半段信号；必要时用配对问答刷新教师
从教师权重初始化学生，冻结教师
按任务采样遗忘题和保留题；学生只看原题生成新答案
教师按任务切换上下文，在相同前缀算 token 分布
按方向参数算 KL，只更新学生；推理仅用学生
```

### 实验、消融与可复现性

![原文 LEAF-OPD Figure 4 教师监督对比](assets/leaf-fig4.png)

**原文 Figure 4（PDF 第 6 页）。** 左看同一个事实序列上各 token 的概率变化，中看全段和后半段汇总，右看 TOFU、RWKU 和 MUSE-News 的遗忘训练数据。两种教师可能给出相同拒绝文本，但后半段 SS 的差异直接显示监督仍在何处生效。[原图](https://arxiv.org/pdf/2611.20674v1#page=6)

![原文 LEAF-OPD Table 1 TOFU 实验](assets/leaf-table1.png)

**原文 Table 1（PDF 第 7 页）。** TOFU 的 FQ 是相对只训保留数据模型的 KS 检验 p 值，MU 衡量非目标知识效用，F-RL/R-RL 是遗忘/保留答案的 ROUGE-L。Qwen3-8B 的 FQ 0.0068→0.0971，F-RL 0.9326→0.0027，R-RL 同时从 0.9135 降到 0.6756。Llama2-7B 的 FQ 0.0143、MU 0.6892、F-RL 0.0027、R-RL 0.9382。RWKU 的 FQ 则是越低越好的 ROUGE-L 召回，整体 16.0 对 ReRULE 24.2，保留 77.1 对 74.1。MUSE-News 的保留 KnowMem 32.5，比同样满足文中三个门槛的 FLAT 高 0.7。[TOFU 原表](https://arxiv.org/pdf/2611.20674v1#page=7) · [其余两表](https://arxiv.org/pdf/2611.20674v1#page=8)

![原文 LEAF-OPD Table 4 遗忘消融](assets/leaf-table4.png)

**原文 Table 4（PDF 第 9 页）。** Qwen3-8B 去保留分支后 FQ 升至 0.5786，但 MU 跌至 0.0166。只蒸馏首 token 的 F-RL 为 0.2696，弱教师加反向 KL 为 0.5541，均远高于完整法 0.0027。切到前向 KL 时 FQ 0.1650、MU 0.6340，改变了折中。可从公开数据、提示与超参复写；需要分别测试带事实开头、改写、对抗探针、保留能力和生成校准。拒绝与字符串重合实验证明的是所测行为变化，参数中残留的信息与隐私风险仍待独立验证。[原表](https://arxiv.org/pdf/2611.20674v1#page=9)

<a name="paper-mdskill"></a>
## 3. MDSKILL｜在智能体跑同一个任务时，按技能来源互相教

**原文** [MDSKILL: Learning to Internalize Skill Memory through Multi-View Distillation for Efficient Dynamic Agent Self-Evolution](https://arxiv.org/abs/2611.05313)。[v1 PDF](https://arxiv.org/pdf/2611.05313v1)，2026-11-03 18:19 UTC，次日北京时间。[作者匿名代码](https://anonymous.4open.science/r/MDSKILL-CF53) 可核对仓库树，单文件入口返回需要认证，版本与完整执行仍待验证。

### 问题与方法

智能体能从旧交互里写下文字技能，但仅按相似度召回可能不断重复教已经学会的技能，也可能因过时提示而做错。作者将反思模板分为状态识别、行动规划和执行控制，再加组合和无技能分支。五路共用同一当前策略、在同一任务上分别采样。可靠性看技能用了以后是否做成，优势看比同题无技能平均表现好多少。每个训练轮次中，按共同任务和锚点状态归并决策，由完成结果决定教师角色。不同于只把教师打分应用到失败学生序列，这里把成功响应放进两种提示上下文打分，在线和同策略发生在分组探索层。

![原文 MDSKILL Figure 4 多视角架构](assets/mdskill-fig4.png)

**原文 Figure 4（PDF 第 5 页）。** 左侧先做技能检索和贝叶斯排序，中间是当前策略的不同提示分支，右侧是有技能、无技能和跨视角之间的定向蒸馏。锚点相同才配对，它对齐的是环境中的决策机会。[原图](https://arxiv.org/pdf/2611.05313v1#page=5)

### 公式、推导与算例

$`x`$ 为任务，$`h_t`$ 为当前交互历史，$`m_t`$ 是检索出的记忆，无提示动作和有提示动作分别从 $`\pi_\theta(\cdot\mid x,h_t)`$、$`\pi_\theta(\cdot\mid x,h_t,m_t)`$ 采出。$`y\in\{0,1\}`$ 标记轨迹是否成功，$`\bar y_0`$ 是同题无技能成功率。当前训练轮 $`t`$ 对曾在 $`t_i`$ 观察到的一条证据使用半衰期 $`H`$：

```math
\begin{aligned}
z_i^{\rm rel}&=y_i,\qquad
z_i^{\rm adv}=(1+y_i-\bar y_0)/2,\\
w_{t,i}&=2^{-(t-t_i)/H},\\
\alpha_{m,t}^{d}&=1+\sum_{i\in E_m(t)}w_{t,i}z_i^{d},\\
\beta_{m,t}^{d}&=1+\sum_{i\in E_m(t)}w_{t,i}(1-z_i^{d}).
\end{aligned}
```

$`E_m(t)`$ 是技能 $`m`$ 的观察集合，$`d`$ 取可靠性或优势。把折扣后的成功和失败视作分数计数，乘先验密度 1 与似然项 $`\prod_i q^{w_iz_i}(1-q)^{w_i(1-z_i)}`$，所得正是 Beta 密度，其中 $`q`$ 是待估技能值。先按上下文嵌入余弦相似度取前 $`K`$，再从两种 Beta 各抽一个分值，将两分相加排序。这样样本少的技能也有机会被探索。**本文算例。** 无技能成功率是 0.25，有技能成功，可靠证据 1、优势证据 0.875。若是 20 步前、$`H=20`$，只贡献 0.5 个有效计数。仅凭这笔证据，优势 Beta 参数为 1.4375 与 1.0625。

在锚点 $`a`$，令 $`T_a^0`$ 为无技能轨迹集、$`T_a^+`$ 为四种有技能轨迹集，$`n_a^0,n_a^+`$ 分别是集合中成功数，$`\mathbf 1`$ 是条件成立取 1 的指示函数。

```math
\begin{aligned}
n_a^b&=\sum_{\tau\in T_a^b}y(\tau),\qquad b\in\{0,+\},\\
\gamma_a^{\rm strict}&=\mathbf 1[n_a^+>n_a^0,\ n_a^0=0],\\
\gamma_a^{\rm relaxed}&=\mathbf 1[n_a^+>n_a^0].
\end{aligned}
```

选成功教师 $`i`$ 和失败学生分支 $`j`$，分支号 $`v=0`$ 表示无技能。门为 1 时允许 $`v_i\ne0,v_j=0`$ 或不同的非零视角；门为 0 时允许 $`v_i=0,v_j\ne0`$。故“反向”是角色方向，三种方向的 KL 都是教师在前。**本文算例。** 一个锚点无提示 0/4 次成功、有提示 2/4，严格和宽松门都通过，有提示成功者可以给无提示者教学；若改成 1/4 对 2/4，宽松门通过而严格门关闭，严格方案可用那条无提示成功向失败提示分支反教。若锚点后只有部分分支抵达，直接比较成功数会受有效分支数影响。

对所有合法的锚点、教师、学生分支和 token 位置四元组组成集合 $`\mathcal I`$。两侧均评分教师的成功回复；对每个位置 $`\ell`$，$`S_{i\ell}`$ 是教师 top-KD 集合，$`\bar p(u)=p(u)/\sum_{v\in S_{i\ell}}p(v)`$ 是在该集合上的重新归一化。$`\mathrm{sg}`$ 表示仅学生侧求导。

```math
\begin{aligned}
L_{\rm MD}&=\frac{1}{|\mathcal I|}
  \sum_{(a,i,j,\ell)\in\mathcal I}
    \mathrm{KL}(\mathrm{sg}[\bar p_{i,\ell}]\Vert\bar p_{j,\ell}),\\
L&=L_{\rm RL}+\lambda_{\rm MD}L_{\rm MD}+\beta_{\rm KL}L_{\rm KL}.
\end{aligned}
```

KL 是成功动作的老师交叉熵减常数熵，统一按 token 汇聚可避免稀有方向单独放大。$`L_{\rm RL}`$ 由 GiGPO 最大化轨迹回报，既在同题轨迹间分信用，也在同一决策锚点比较步骤；$`L_{\rm KL}`$ 是到参考策略的正则。$`\lambda_{\rm MD}`$ 和 $`\beta_{\rm KL}`$ 区分两种权重，环境回传成功或得分并带无效动作惩罚。论文没有给每个环境奖励脚本和所有准确的重跑成本。

### 训练、数据与实现

在 ALFWorld 六类家庭任务、WebShop 产品选择（测试 128 题）和 Search-QA 七个检索问答数据集上训练或评测。经验反思随训练更新三个技能库，文档附提示模板。同题组 4 条无技能、每个功能和组合分支各 1 条。八张 A100，训练 150 步、batch 16、学习率 0.000001、每 25 步验证。论文报告 ALFWorld 和 WebShop 最多 50 与 15 轮，Search-QA 留 4 轮；同库先检索 10 个候选，再选每个功能 3 条或组合各 1 条。每锚点每类蒸馏最多 2 对，KD 32、动作 token 权重 2、信心门参数 5、$`\lambda_{\rm MD}=0.2`$。1.7B 用严格门，3B 与 7B 用宽松门。总 GPU 小时、技能反思累计用量未披露。推理可直接测无技能策略，也能另测保留记忆的策略，二者差距是论文判断是否内化的信号。

```text
同题用五种上下文生成 8 条交互轨迹，收集回报和锚点
反思写入三类技能；用同题无技能表现更新折扣计数
在每个对齐锚点上算知识增益门，分方向筛成功到失败的配对
把成功回复分别放入教师和学生分支上下文，算归一化 top-K KL
同时更新 GiGPO、蒸馏和参考约束，按新经验更新技能库
```

### 实验、消融与复现

![原文 MDSKILL Table 1 三任务主结果](assets/mdskill-table1.png)

**原文 Table 1（PDF 第 8 页）。** 先在同一骨干区块比较。三种骨干上，ALFWorld 的 MDSKILL/UCOB 成功率依次为 93.8/86.7、95.3/92.2、96.1/93.8。WebShop 的 7B 成功率 84.4，UCOB 80.5、SDAR 82.8；但 WebShop 的连续得分 MDSKILL 88.4，UCOB 91.3。Search-QA 7B 平均准确率 48.4，低于 SDAR 和 RLSD 的 49.0。星号是 SDAR 与 UCOB 两篇文献报告的结果，匕首标注引用原作者结果，运行设置未必完全一致。[原表](https://arxiv.org/pdf/2611.05313v1#page=8)

![原文 MDSKILL Figure 6 多视角及稳定性消融](assets/mdskill-fig6.png)

**原文 Figure 6（PDF 第 9 页）。** 左侧曲线上方比较 ALFWorld 和 WebShop 的训练成功率，下方是有技能减无技能的差。右上看前向 top-K 重合率与绝对熵差，右中颜色看哪一轮产生的技能在后续仍有较高优势，下方比较技能抽象层次。移除蒸馏退化最大；保留蒸馏的方案中，去除多视角轨迹伤害最大。附录同配方把蒸馏系数从 0.2 改成 0 或 0.5，ALFWorld/WebShop 从 93.8/82.8 降到 81.3/46.9 或 79.7/67.2；仅按相似度检索为 73.4/65.6。可核对仓库中技能库、训练模块和脚本目录。重跑时需固定模型、环境版本、可达锚点和各分支样本量；记忆检索的边际效果对任务敏感，未实测其他长链路生产环境。[原图](https://arxiv.org/pdf/2611.05313v1#page=9) · [附录 Tables 2–3](https://arxiv.org/pdf/2611.05313v1#page=15)

<a name="paper-care"></a>
## 4. CARE｜在生产智能体的第一个错误决策上做局部自蒸馏

**原文** [CARE: Grounded Recursive Self-Improvement for Production Customer-Service Agents](https://arxiv.org/abs/2611.02839)。[v1 PDF](https://arxiv.org/pdf/2611.02839v1)，2026-11-02 首发。未核实作者代码和专有数据的公共版本。

### 问题与机制

合规的历史客服轨迹能冷启动模型，但生产中的工具故障、技能配置错误和模型选择错误可能看起来相同。CARE 用有版本的证据冻结会话，由检查者先做可回放核查，发现第一个由模型引起的决策错误时，将决策前真实请求冻结。后续聊天、后来才知道的证据和修复动作只给教师。工具或规则配置有误则交给相应责任人。这样训练量围绕新增失败集中，同时避免拷贝修复人写出的一段固定文本。线上评估比较同期现网，仿真检查可执行后的状态和服务质量。

![原文 CARE Figure 1 生产闭环](assets/care-fig1.png)

**原文 Figure 1（PDF 第 5 页）。** 左列是获准的历史轨迹做冷启动。中右列顺着当轮部署、线上检查、归因、反事实修复、OPSD、仿真和回归门阅读。固定仿真集和线上同期对照分别约束不同风险。[原图](https://arxiv.org/pdf/2611.02839v1#page=5)

### 公式、推导与算例

冷启动对放行会话做助手 token 掩码的负对数似然，若 $`M`$ 是助手 token 集，$`w_t`$ 为日志记录的正确 token，则单序列写作 $`-\sum_{t\in M}\log\pi_\theta(w_t\mid w_{\lt t})`$。之后第 $`k`$ 轮数据集 $`\Delta_k`$ 由六元组组成：$`x`$ 是冻结的单回合输入并编码决策上下文 $`c`$，$`a^-`$ 是原错误，$`a^+`$ 是核验修复，$`d`$ 是诊断，$`\ell`$ 是证据链接。特权信息 $`I=\mathrm{enc}(d,a^-,a^+)`$ 补充当时有效规则。学生从 $`\pi_\theta(\cdot\mid x)`$ 采样 $`\hat y`$，教师 $`\bar\theta_k`$ 从本轮起点冻结。

```math
\begin{aligned}
p_t&=\pi_\theta(\cdot\mid x,\hat y_{\lt t}),\\
q_t&=\mathrm{sg}[\pi_{\bar\theta_k}(\cdot\mid x,I,\hat y_{\lt t})],\\
u_t&=\sum_{v\in S_t^K}q_t(v)\log[q_t(v)/p_t(v)],\\
L&=\frac{\sum_{i,t}m_{i,t}\max(u_{i,t},0)}{\sum_{i,t}m_{i,t}} .
\end{aligned}
```

$`S_t^K`$ 为教师分布最高的 $`K`$ 个词，$`m_{i,t}`$ 是第 $`i`$ 个训练样本第 $`t`$ token 的回复掩码，排除 prompt 和 padding。部署配置 $`K=32`$，保留全词表归一化。对固定前缀，如果 $`u_t>0`$，梯度是 $`-\sum_{v\in S_t^K} q_t(v)\nabla\log p_t(v)`$，故是加权软目标。这里没有序列采样项的策略梯度。令 $`Q_t,P_t`$ 为两分布在前 K 词的概率和，对数和不等式给出下界 $`Q_t\log(Q_t/P_t)`$。若学生把更多概率放进前 K 词，这个部分和可以为负。此时截在零，防止继续把尾部权重趋零。另一个被消融的版本把尾部概率并为单格，在 $`S_t^K\cup\{\mathrm{tail}\}`$ 上计算 $`\sum_v p_t(v)\log[p_t(v)/q_t(v)]`$，是粗粒化的真正反向 KL。

**本文算例。** 设前两词教师概率 0.50、0.30，学生 0.60、0.35。部分和 $`.50\log(.50/.60)+.30\log(.30/.35)`$ 约为 −0.137，故该位置的部署损失为 0。若学生为 0.35、0.25，部分和约 0.233，该位置有梯度。评估分不同于训练奖励。令 $`A`$ 为仿真通过率、$`b`$ 为所有回放中确认坏例率，以百分数输入，则 $`S=(A+100-b)/2`$。V4 到 V5，仿真通过率减少 1.07 个百分点，坏例率减少 2.14 个百分点，综合分净增约 0.54。

![原文 CARE Figure 5 归因处的 OPSD 监督](assets/care-fig5.png)

**原文 Figure 5（PDF 第 18 页）。** 同一个学生回复前缀对应上下两路分布，特权信息附在教师路，掩码后的词内损失只更新学生。右侧插图展示 top-K 子和取零下界的位置。[原图](https://arxiv.org/pdf/2611.02839v1#page=18)

### 数据、训练与工程流程

31B 基座 Gemma-4-31B-IT。冷启动清理完整日志、关联当时工具和规则，最长 16,384 token，467 步、global batch 32、32 张 A100 80GB。每轮错例独立检查、取第一处模型缺陷、审核局部修复、记录可追溯证据。最终迭代有 280 条修复，V4 初始化学生和冻结教师，BF16 全参含视觉塔更新，16 GPU、全局 batch 4、3 epoch 共 210 步、AdamW、峰值学习率 0.000005，教师 top-K 目标存 FP32。一次只采一个助手轮、回复最多 2,048 token，训练与教师上下文合计不越 32K。未披露全部阶段 GPU 小时、标注成本和生产数据。推理走原工具与规则栈，不带特权消息。

```text
冷启动：将经准入的生产对话按助手掩码做 SFT
线上：冻结会话和可执行证据，判断第一处错误责任
仅对模型错误生成局部修复，独立验证，构建带证据的元组
每步学生从原请求采一轮，冻结教师看事后诊断为同前缀评分
取教师前 32 词的未重归一化前向 KL 部分和，逐 token 截零
回放固定 559 例，检查坏例和完成率，结合同期线上复核后推进
```

### 实验、消融、复现边界

![原文 CARE Table 6 与 Figure 7 生产演化](assets/care-results.png)

**原文 Table 6 与 Figure 7（PDF 第 26 页）。** 上表按 V0 到 V5；P1–P6 是不同生产时段。上方折线以每期同期 GPT-5.4 为参照，纵标被论文省略，数值需回表；下方仿真准确率和坏例率是在相同 559 例上计算。V0 的准确率 93.00%、坏例率 6.42%，V5 为 94.10%、1.97%，综合 96.07 对现网 96.10。线上 V5 满意度差值 +1.73 个百分点，论文双侧检验 p=0.47，V4 +0.34、p=0.85。数据支持达到同期相近表现，强于现网的结论仍需更多证据。[原图表](https://arxiv.org/pdf/2611.02839v1#page=26)

![原文 CARE Tables 9 和 10 损失消融](assets/care-table9.png)

**原文 Tables 9–10（PDF 第 28 页）。** 在同一 V4 和修复元组上，SFT 连续调用工具而未入完整测试；DPO 仿真通过 15.1%、坏例 1.88%，综合只有 56.61，低坏例率本身可能掩盖不会执行。部署 OPSD 为 94.1% 和 1.97%，综合 96.07。反向 top-128 含尾为 94.56 综合分；前向 top-128 无截零为 95.80，有截零为 95.07。部署 top-32 截零最佳只说明这批配置，表里没有 top-32 不截零的单因素对照。公开材料可以试做证据归因与单轮蒸馏，无法复跑生产满意度、规则迁移、工具权限和成本估算。现网同期比较控制共同环境变化的一部分，跨期绝对差仍混有执行框架和流量变化。[原表](https://arxiv.org/pdf/2611.02839v1#page=28)

<a name="paper-ruact"></a>
## 5. RuACT｜把失去区分度的评分规则变成教师或更细的裁判

**原文** [RuACT: Recovering Inactive Rubrics as Adaptive Critics and Teachers](https://arxiv.org/abs/2611.09597)。[v1 PDF](https://arxiv.org/pdf/2611.09597v1)，2026-11-06 首发。[作者项目](https://zjureal.com/RuACT/) · [作者代码](https://github.com/ZJU-REAL/RuACT)。已核对提交 f5fb023fbf8af0dda5b7bdc621f39b2bfcc3bb51，教师门、批内奖励和子规则 worker 都有实现，未实际启动训练。

### 问题与机制

GRPO 依靠组内回答质量的差异。若某条评分要求所有回复都漏过，奖励看不到如何做到；若全部达到，粗要求看不到质量差别。该论文把二者分开。前者把该要求写进冻结教师的提示，先由同一模型试出一个整体更好的引导回复，以此决定是否蒸馏。蒸馏以最好的普通回复作前缀锚点。后者让提议模型看问题和原条目，把粗要求拆成子要求，并在当前组中挑有区分度的子项。两条路分别改 KL 监督与原始强化学习奖励。

![原文 RuACT Figure 3 教师与裁判架构](assets/ruact-fig3.png)

**原文 Figure 3（PDF 第 4 页）。** 自左向右从八个普通样本判定条目状态。上路教师给同一普通前缀更多信息；下路裁判分割饱和父项权重。最右端更新同一个学生，后续普通采样和部署使用原题。[原图](https://arxiv.org/pdf/2611.09597v1#page=4)

### 核心公式、推导与算例

$`x`$ 是问题，$`G`$ 是普通回答数，$`y_i`$ 为第 $`i`$ 条，$`r_j,w_j`$ 是第 $`j`$ 条规则和带符号权重，$`e_{ij}`$ 为原始二值裁判结果。负权重对应需避免的行为，$`s_{ij}`$ 将结果换成“满足意图”的方向。$`Z_x`$ 为正权重之和，$`\bar R,\sigma_R`$ 是所有普通回复的奖励均值和标准差，$`\epsilon`$ 避免除零。

```math
\begin{aligned}
Z_x&=\sum_{j:\,w_j>0}w_j,\qquad R_i=\sum_j w_j e_{ij}/Z_x,\\
A_i&=(R_i-\bar R)/(\sigma_R+\epsilon),\\
s_{ij}&=e_{ij}\quad(w_j>0),\qquad
s_{ij}=1-e_{ij}\quad(w_j\lt0),\\
\hat p_j&=\frac{1}{G}\sum_{i=1}^G s_{ij}.
\end{aligned}
```

$`p=0`$ 是全组不可达，$`p=1`$ 是饱和，二者都对整个组加相同的值。从 $`R_i-\bar R`$ 直接可见常数消失，仅改变它们的权重也无法创造组内差异。对固定的 100 个起初不可达的问法和条目，冻结 4B 的满足率在普通再采样为 1.13%，添加该要求为 91.25%，普通泛化提示为 3.38%。这是提示探针，和用新策略推理的恢复率不同。

对不可达条目，按绝对权重选至多三条拼成特权提示 $`x^+`$。普通样本取原始得分最高的 $`y^*`$，另以冻结采样策略生成引导回复 $`\tilde y`$。门 $`a_x`$ 仅在 $`\tilde y`$ 按所有原规则的奖励严格超过所有普通回复时等于 1。教师 $`\pi_{\theta_{\rm old}}`$ 用特权提示，学生 $`\pi_\theta`$ 用原题，两侧在同一 $`y^*_{\lt t}`$ 上比较。$`M_x`$ 是有效位置集合。

```math
\begin{aligned}
a_x&=\mathbf 1[R(\tilde y)>\max_i R(y_i)],\\
q_t&=\mathrm{sg}[\pi_{\theta_{\rm old}}(\cdot\mid x^+,y^*_{\lt t})],\\
p_t&=\pi_\theta(\cdot\mid x,y^*_{\lt t}),\\
\ell_{\rm dist}(x)&=\frac{a_x}{|M_x|}
        \sum_{t\in M_x}\mathrm{KL}(q_t\Vert p_t).
\end{aligned}
```

实现保留教师 top-64 词和尾概率格，令两分布在相同 65 个格上归一，前向 KL 等于加权交叉熵减教师熵。门关闭只让这一辅助梯度归零。选用普通回答作锚，避免把更易满足规则的引导回答当成学生实际看见的历史。

对饱和项，候选子项 $`k`$ 的二元裁判为 $`e_{ijk}`$，仅保留满足 $`0\lt\sum_i e_{ijk}\lt G`$ 的子项。集合 $`K_j`$ 中有 $`m_j`$ 项，$`\lambda`$ 是挪给孩子的父权重比例。无子项沿用原贡献。$`Q`$ 是训练批 $`\mathcal B`$ 内的问题组数，$`\beta`$ 控制辅助损失，$`R'`$ 是替换相关父项贡献后的总奖励。

```math
\begin{aligned}
R'_{ij}&=\frac{w_j}{Z_x}\left[(1-\lambda)e_{ij}
             +\frac{\lambda}{m_j}\sum_{k\in K_j} e_{ijk}\right],\\
L&=L_{\rm GRPO}(\theta;R')
             +\frac{\beta}{Q}\sum_{x\in\mathcal B}\ell_{\rm dist}(x).
\end{aligned}
```

系数和 $`(1-\lambda)+m_j(\lambda/m_j)=1`$，因此权重预算没变。GRPO 用修订奖励算组优势，并通过带裁剪的学生/采样策略比率更新，保留参考 KL。**本文算例。** 四个普通回答的总分 0.45、0.50、0.55、0.60，引导回复 0.65，则门开启，但蒸馏前缀用 0.60 那条。另一正权重父项所有回复都通过，权重归一占 0.2，拆两个子项，$`\lambda=0.5`$。两答分别满足两个、零个子项，所得贡献为 0.20 和 0.10。原先两答都为 0.20，现在奖励可区分它们。

### 训练、数据和实现

RaR-Medicine 与 RaR-Science 分别训练 17,926、18,302 条，评测 2,242、2,292；HealthBench 与 ResearchQA 各取 500 作跨域测试。Qwen3-1.7B 和 Qwen3-4B 均训练 200 步，每批 64 组、每组八个回答，双 A800 上用 BF16 FSDP、AdamW 和 vLLM，参考 KL 系数 0.001，学习率 0.000001，常规医学回复最多 4,096 tokens。Qwen3-32B 训练判卷，Qwen3.6-35B-A3B 提议子条目，主测试用 DeepSeek-V4.1-Flash，附录用 Qwen3.7-Max 复评。4B/1.7B 用 $`\beta=0.05/0.10`$，50 步热身，$`\lambda=0.5`$。对照匹配更新步数，额外教师生成、裁判调用和评分规则提议有额外成本，未给合并 GPU 小时和费用。

```text
每题用冻结 rollout 版本采八条普通回答，以原规则给分
逐条判断规则满足率为 0、中间值或 1
不可达：提示同一模型试答，整组旧规则奖励门决定是否蒸馏
饱和：从问题与父项提议子项，保留非恒定且合格的子项
使用父子分配后的奖励做 GRPO，蒸馏仍在最佳普通样本的前缀
部署直接用学生读原题，无须训练时的规则提示和评分模型
```

### 实验、消融、可复现性

![原文 RuACT Table 1 四项基准结果](assets/ruact-table1.png)

**原文 Table 1（PDF 第 6 页）。** 在模型规模内比较四任务均值，箭头对照裸模型。1.7B 的 GRPO 和 RuACT 为 45.04% 与 47.17%，强本地对照 RuscaRL 45.78%。4B 为 56.52% 与 59.12%，Reweight 57.28%。4B 的 HealthBench 37.62→40.12，ResearchQA 64.82→69.44，均与本地 GRPO 比较。带星 OPSD 来自 CriPO，采用不同数据过滤和裁判，单列参考。[主实验原表](https://arxiv.org/pdf/2611.09597v1#page=6)

![原文 RuACT Figure 4 不可达项的恢复](assets/ruact-fig4.png)

**原文 Figure 4（PDF 第 6 页）。** 左看 331 个固定训练问题的 931 个不可达条目每隔 40 步的普通回答恢复率。200 步 GRPO 35.02%，仅教师 38.78%，完整 RuACT 42.86%。右按初始时目标规则能否被提示引出分组，横向比较。精炼奖励对独立裁判质量排序的对齐从 57.74% 增至 60.77%，打乱子规则后为 53.62%。此为模型裁判代理指标。[原图与相邻 Table 2](https://arxiv.org/pdf/2611.09597v1#page=6)

![原文 RuACT Table 5 单角色消融](assets/ruact-table5.png)

**原文 Table 5（PDF 第 8 页）。** Qwen3-4B 的两项医疗测试均值仅教师 46.86、仅裁判 47.14、完整 48.23。训练中 10,780 次引导门检查，44.86% 的引导回复超过最佳普通样本，说明该门实际筛去了大量提示回答。代码含 teacher gate、top-K 蒸馏和 critic worker，复现还依赖公开数据切分、裁判模型/接口、提示版本和采样种子。组内端点取决于采样次数，所测质量依赖裁判，实验分数不能外推为临床可靠性。[原表](https://arxiv.org/pdf/2611.09597v1#page=8) · [教师 gate 实现](https://github.com/ZJU-REAL/RuACT/blob/f5fb023fbf8af0dda5b7bdc621f39b2bfcc3bb51/ruact/teacher/distillation_teacher_gate.py) · [裁判 worker 实现](https://github.com/ZJU-REAL/RuACT/blob/f5fb023fbf8af0dda5b7bdc621f39b2bfcc3bb51/ruact/critic/worker.py)

## 补充阅读

- 初学 OPD 可先看作者团队如何在学生自己产生的前缀讨论信号密度与能力差距，再看生成器和教师如何接到同一个训练器。[Thinking Machines Lab 的 On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/) · [Hugging Face TRL DistillationTrainer](https://huggingface.co/docs/trl/distillation_trainer)
- 理解软目标可从交叉熵开始。GRPO 的组内比较、PPO 的重要性比率裁剪和参考约束分别见框架文档与原论文。[PyTorch 交叉熵](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) · [TRL GRPO](https://huggingface.co/docs/trl/grpo_trainer) · [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- HiLo 的基础工具是奇异值分解和保留优化器状态。MDSKILL 的记忆排序使用按后验抽样。可分别查公式和示例。[PyTorch SVD 文档](https://docs.pytorch.org/docs/stable/generated/torch.linalg.svd.html) · [PyTorch AdamW 文档](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) · [A Tutorial on Thompson Sampling](https://arxiv.org/abs/1707.02038)
- 今日作者资料包括 RuACT 演示、MDSKILL 的匿名代码索引和 CARE 作者论文入口。[RuACT 项目页](https://zjureal.com/RuACT/) · [MDSKILL 匿名代码](https://anonymous.4open.science/r/MDSKILL-CF53) · [CARE 作者主页](https://you68681.github.io/)
