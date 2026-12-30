# OPD 与 OPSD 精读 · 2026-12-30

## 先读这五篇

**1. 优势符号。** 一位老师自己解题更强，学生跟它学却可能退步。作者固定学生写出的答案，比较两个老师在哪些词上分别建议增加或降低概率，再找出建议最强的位置。把这些位置上相反的建议换掉或跳过，能恢复相当一部分成绩。短时间强化学习得到的检查点也能帮助定位这些冲突。[跳到精读](#user-content-1-a-few-advantage-signs-can-make-or-break-on-policy-distillation)

**2. LiveOPD。** 异步训练可以边采样边更新，但学生算训练分时若沿用采样时的旧概率，已经和老师一致的词也会被继续推开。作者在更新时重新算当前学生的概率，保留旧概率做采样修正，并比较是否值得重建生成缓存。作者在指定硬件上发现，保留缓存并更新训练分的计算依据，就能减少等待且保持接近同步训练的结果。[跳到精读](#user-content-2-liveopd-advantage-freshness-governs-stability-in-asynchronous-on-policy-distillation)

**3. 逐项 KL 截幅。** 一些自蒸馏训练先涨后跌。作者逐词检查把过大损失截平以后，其他词的梯度如何重新分配概率，再追踪低秩权重在后期往哪里走。最后用单独留出的题目选学习率，并比较最终检查点，避免把碰巧出现的最高分当成改动带来的收益。[跳到精读](#user-content-3-pointwise-kl-clipping-and-late-training-drift-in-on-policy-self-distillation)

**4. Sharpen-OPSD。** 眼前最顺的一步，后续可能有很多不确定分支。作者让学生同时试走多条短路径，再让冻结的原模型短暂向前试探，用结果决定哪些路径值得继续探索、哪些片段值得多学。训练过的学生测试时仍一次生成，不再运行这套搜索。[跳到精读](#user-content-4-sharpen-opsd-future-mass-guided-on-policy-self-distillation-from-sharpened-distributions)

**5. SparseOPD。** 减少注意力能加速解码，但模型一旦走上不同的推理路径，后面容易越来越偏。作者让稀疏学生生成自己的路径，再让使用完整注意力的原模型评价这些真实前缀。每隔一段时间重新采样，并试验只监督学生最不确定的一部分位置。[跳到精读](#user-content-5-learn-from-your-better-self-on-policy-recovery-for-sparse-language-models)

检索窗口为北京时间 2026-11-30 00:00 至 2026-12-30 09:15。本期五篇均在 arXiv 2026-12-29 的官方分类公告中首次列出。清单另存 v1 提交时间及原始 PDF 核验信息。候选与全仓各日清单和索引按标题、arXiv 去版本 ID、DOI 与规范地址去重。数值算例注明「推演」。实验数字基于相应论文的报告条件，未独立复跑训练。

<a name="user-content-1-a-few-advantage-signs-can-make-or-break-on-policy-distillation"></a>

## 1. A Few Advantage Signs Can Make or Break On-Policy Distillation

Yanquan Chen 等，首发公告 2026-12-29。[原文 v1](https://arxiv.org/pdf/2612.44503v1) · [项目页](https://njunlp.github.io/Signs/) · [作者代码](https://github.com/NJUNLP/Signs)

### 原文问题与机制

在同一个初始学生和同一任务上，教师自身分数无法预测学生增益。原文在数学、代码、指令遵循、工具选择四类上对照强弱教师，强教师自身平均高 3.55 个百分点，学生却平均只提升 0.27 点，另一组学生提升 10.34 点。作者控制同一学生前缀，把蒸馏信号拆成方向和强度。先固定强度、换符号，验证方向的影响；再在有效参考教师绝对优势最大的 20% 位置，专门替换或屏蔽与待检教师相反的符号。强化学习实验使用早期 RL 检查点作为方向参照，说明参考策略可以在尚未完成整个 RL 训练时提供信息。

### 关键公式与推演

题目为 $`x`$，$`h_t=(x,y_{\lt t})`$ 是学生回答到第 $`t`$ 个位置时的前缀，$`y_t`$ 是采出的词。$`p_\theta(v\mid h_t)`$ 与 $`q(v\mid h_t)`$ 为师生概率，$`\theta`$ 只更新学生。固定采样位置时，反向 KL 为 $`D=\sum_v p_\theta(v)\log(p_\theta(v)/q(v))`$。对学生求导时熵项的常数贡献为 $`\sum_v\nabla_\theta p_\theta(v)=0`$，再用 $`\nabla p=p\nabla\log p`$，得到

```math
-\nabla_\theta D
 = \mathbb E_{v\sim p_\theta}[A(v)\nabla_\theta\log p_\theta(v)],\qquad
 A(v)=\log q(v)-\log p_\theta(v).
```

$`A_t=A(y_t)=s_t m_t`$，$`s_t=\mathrm{sign}(A_t)`$，$`m_t=|A_t|`$。实践用采样词、学生 top-16／64 重新归一的子集或全词表估计。把参考优势记为 $`A^R_t`$，待检优势记 $`A^T_t`$，$`S`$ 为参考绝对优势的前 $`\rho`$ 比例，$`D_S`$ 为 $`S`$ 中非零且异号的集合。Replace 对 $`t\in D_S`$ 置 $`A'_t=|A^T_t|\mathrm{sign}(A^R_t)`$，Mask 置 $`A'_t=0`$，其余维持原值。采样版损失是负的 $`\mathrm{stopgrad}(A'_t)\log p_\theta(y_t\mid h_t)`$ 在有效位置上的平均。屏蔽项仍计入分母，部分任务另有采样与训练概率比校正。训练奖励是教师对数差；独立 GRPO 对照才用判题奖励。

**推演。** 某关键位置学生给「复查」0.2，参考教师给 0.4，待检教师给 0.1，两优势约 +0.693 与 −0.693。如果它在临界集合，Replace 会提高「复查」的概率，Mask 让该位置的蒸馏项梯度归零。两位老师即使最可能的下一词相同，给这个实际采样词的概率也可能分居 0.2 两侧。

### 实作与实验

```text
在线生成学生轨迹并缓存每个位置
两位教师对同样的实际采样词评分
按参考教师绝对优势对有效位置排名
在前一部分的异号位置换号或清零，保留原归一化分母
更新学生后采新轨迹，部署时独立使用学生
```

![论文 Figure 1](assets/sign-fig1.png)

**原图 Figure 1，v1 第 1 页。** 从左到右检查原始师生任务分、互换符号后的训练、随机翻转容忍度及关键位置的干预。虚线教师分数和实际学生曲线用途不同，后者以初始学生作为增益基准。[原图](https://arxiv.org/pdf/2612.44503v1#page=1)

![论文 Figure 7](assets/sign-fig7.png)

**原图 Figure 7，v1 第 7 页。** 左图五个词里第二和第四被参考选中，只有第二异号。右侧横轴是训练步，纵轴是数学 Macro Avg@16；把随机异号与关键位置异号按正负数量配平，关键换号回补约 89.5% 的差距，随机换号 43.0%。[原图](https://arxiv.org/pdf/2612.44503v1#page=7)

![论文 Figure 8](assets/sign-fig8.png)

**原图 Figure 8，v1 第 7 页。** 三个子图分别用本任务单位观察数学、代码、指令遵循。数学原老师单用约 41.9，筛掉关键异号达 55.7，随机屏蔽约 41.5。右图用 Replace 的收益归一到 100%，不能当准确率直接比较。[原图](https://arxiv.org/pdf/2612.44503v1#page=7)

![论文 Figure 9](assets/sign-fig9.png)

**原图 Figure 9，v1 第 8 页。** 比较选择 10%、20%、30% 和不同强度、熵选位。比较同图同列，增加到 30% 收益有限，单靠高熵不等价于参考优势。论文报告无参考的温度等启发式未恢复主要收益。[原图](https://arxiv.org/pdf/2612.44503v1#page=8)

主要学生是 DeepSeek-R1-Distill-Qwen-1.5B 和 Qwen2.5-Coder-1.5B-Instruct。数学教师 JustRL-1.5B 对比 R1-Distill-7B，代码及指令分别用 Nemotron-1.5B 和 UltraData-IF-1.5B 对照，工具选择用 Hammer2.1-1.5B／7B。数据按域构造，数学 DAPO-Math-17K，代码 Open-R1 Codeforces，指令 UltraData-SFT-2605，工具 xLAM-function-calling-60K。数学 200 步、51,200 条 rollout，其他域 300 步、19,200 条；单节点八加速卡、BF16 FSDP、AdamW。附录 Table 23 从相同 JustRL 第 400 步开始，屏蔽版 46.66 GPU 小时得 50.38%，继续 GRPO 47.25 GPU 小时得 47.99%。这是某一配置的后续开销，已生成参考检查点不计入。排除重叠与疑似重叠题后优势缩小，参考获取在新任务仍是瓶颈。复现应记录参考和待检备选概率、同数随机选位以及非零掩码比例，不能只看终局总分。


<a name="user-content-2-liveopd-advantage-freshness-governs-stability-in-asynchronous-on-policy-distillation"></a>

## 2. LiveOPD: Advantage Freshness Governs Stability in Asynchronous On-Policy Distillation

Hejian Sang 等，首发公告 2026-12-29。[原文 v1](https://arxiv.org/pdf/2612.42984v1)

### 原文问题与机制

异步采样的工作进程每隔数次更新才拿到新学生权重。一条长回答可能跨过权重同步，旧 token 的真实采样分布有记录。对一个 token，旧采样概率和当前训练概率承担了不同角色。前者能修正谁抽到了样本，后者决定学生当下是否已经和老师一致。论文把两者在优势里的系数解耦，并将缓存保留或重建作为独立的系统开关。教师每位置只给实际采样词的一个标量，训练端一次前向、一次反向便能更新。

### 关键公式、推导与算例

固定前缀 $`x`$，抽到 $`y`$。简写 $`t=t(y\mid x)`$（冻结教师）、$`q=q(y\mid x)`$（工作进程抽样时所记录）、$`p=p_\theta(y\mid x)`$（训练端当前）。$`\alpha`$ 是当前基线权重，$`N`$ 为批内有效位置。$`w=\min(p/q,2)`$ 是截断重要性权重，$`\mathrm{sg}`$ 让权重和优势均不参与反传。

```math
A_\alpha=\log t-\alpha\log p-(1-\alpha)\log q,\qquad
L=-\frac{1}{N}\sum_{i=1}^{N}\mathrm{sg}(w_i A_{\alpha,i})\log p_i.
```

理想情况下 $`w=p/q`$，用采样分布 $`q`$ 求期望时权重将之换成 $`p`$。代入 $`A_\alpha=\log(t/p)+(1-\alpha)\log(p/q)`$，用上一节固定状态反向 KL 的导数，得到

```math
-\mathbb E_q[\nabla L]
  =-\nabla_\theta D_{\mathrm{KL}}(p\|t)
   +(1-\alpha)\nabla_\theta D_{\mathrm{KL}}(p\|q).
```

左式按单位置理解。$`\alpha=1`$ 使额外项消失，$`\alpha\lt1`$ 对旧分布做梯度上升，$`\alpha>1`$ 则引入锚定。把教师项和锚定项合并并吸收与学生无关的常数，等价于以权重 $`\alpha`$ 学一个几何混合目标，密度按 $`t^{1/\alpha}q^{1-1/\alpha}`$ 归一。这个恒等式假设全支持和精确比率。论文另证明使用同一正截断权重时，$`p=t`$ 对 $`\alpha=1`$ 仍逐抽样给零；若 $`q\ne t`$，其他系数通常会继续更新。$`\alpha=1`$ 的内点唯一性来自各项正加权后若所有 logit 更新为零，各类别的加权优势须与 $`p`$ 成比例，迫使各优势同号或全零；两归一分布不同的对数比有正也有负。

**原文两词算例。** $`q=(0.1,0.9)`$，学生和教师实际已经相同 $`p=t=(0.4,0.6)`$。取截断权重 2 和 $`2/3`$，旧基线优势为 $`\log4`$ 和 $`\log(2/3)`$。对首词 logit 求期望更新，第一项为 $`0.1\times2\times\log4\times0.6`$，第二项为 $`0.9\times(2/3)\times\log(2/3)\times(-0.4)`$，总和约 +0.264。当前基线令两个优势都为 0。该差值不是任务奖励，终局分只用于这里的评估。

### 实作与实验

```text
异步工人采样，逐 token 记录抽样时学生对数概率
冻结教师回填同 token 在相同前缀的对数概率
训练 GPU 重算当前学生概率，构造截断权重与混合优势
冻结两项后更新一次；每隔指定步同步学生权重
分别记录缓存方式、同步间隔、轮次分数、长度和截断数
```

![论文 Figure 2](assets/live-fig2.png)

**原图 Figure 2，v1 第 2 页。** 左侧沿时间读抽样和权重广播，右侧读三种优势区间。保留缓存只省重算，记录每个 token 的抽样概率仍必要。同步对照每步同步且用当前基线。[原图](https://arxiv.org/pdf/2612.42984v1#page=2)

![论文 Figure 3](assets/live-fig3.png)

**原图 Figure 3，v1 第 6 页。** 横轴 $`\alpha`$，纵轴分别为非思考数学 Pair 1 的偏离与中心化修正量，采用对数坐标。原文在该扫描看到中位偏离下降 569 倍，不能按线性纵轴读。提高学习率后的区间改变，部分高学习率对照仅一次种子；思考数学的截断在较小系数已缓和。[原图](https://arxiv.org/pdf/2612.42984v1#page=6)

![论文 Table 5](assets/live-table5.png)

**原表 Table 5，v1 第 7 页。** 八张 H200 上比较同步、保留缓存异步与中心化方式，数学 112.9 秒／步对 50.2 秒／步（2.25 倍），64k 多轮任务 573.9 对 91.0（6.31 倍）。训练自身用时接近，等待份额下降才解释主加速。另见 Table 3，$`U=16`$ 的多轮有效任务分当前基线 25.0%、未经中心化的旧基线 5.5%；$`U=4`$ 差距不同。两套任务的步耗时不能混在一起比较。[原表](https://arxiv.org/pdf/2612.42984v1#page=7)

数学训练用 DAPO-Math-17K，两个教师配置为 Qwen3-4B-RL-Math 到 Qwen3-1.7B、JustRL-1.5B 到 R1-Distill-Qwen-1.5B；各 279 步、有效批 256，最大回复 7,168。多轮配置 Qwen3.6-27B 到 Qwen3.5-9B，训练用 tmax-4k，Terminal-Bench 2.1 评估 89 题各 8 次，以有效任务分为主，缺失奖励在附录列上下界。缓存重建和 PPO 截断未整体胜出，权重截断也会偏离精确推导。原文给逐步墙钟和配置，未给完整总账；提到仓库历史日志，但未核实具名公开训练仓库。复现时保留抽样概率、同步版本与缺失任务记录，及时报告末轮和中途退化。

<a name="user-content-3-pointwise-kl-clipping-and-late-training-drift-in-on-policy-self-distillation"></a>

## 3. Pointwise KL Clipping and Late-Training Drift in On-Policy Self-Distillation

Shangquan Sun 等，首发公告 2026-12-29。[原文 v1](https://arxiv.org/pdf/2612.42562v1)

### 原文问题与机制

基础模型复制为冻结教师，教师多读标准解，学生自己写出题解，师生在同一前缀上比较。公开配方把正向 KL 中每个词的贡献上限截到 0.05。作者发现被截词的自身梯度消失，但软最大值把所有词绑在一起，没被截词的训练仍能压低被截词的 logit。然后固定训练数据、教师及架构，在不同速率和微批量下沿训练时序量化 LoRA 更新，区分后期单向移动与围绕好解来回摆动。

### 关键公式、推导与算例

$`p_j`$ 是学生 softmax 后的概率，$`q_j`$ 为冻结教师在同前缀给词 $`j`$ 的概率，$`z_j`$ 为学生 logit，$`c`$ 为截幅。$`S`$ 为未截幅的词，$`M`$ 是其中的教师概率和。省略跨位置平均及温度因子，损失与梯度为

```math
L_t=\sum_v\min\bigl(q_v\log(q_v/p_v),c\bigr),\quad
M=\sum_{v\in S}q_v,\quad
\frac{\partial L_t}{\partial z_j}=Mp_j-\mathbf 1[j\in S]q_j.
```

原因是未截项的导数为 $`-q_v(\mathbf 1[j=v]-p_j)`$，截幅区斜率为零。无截幅时 $`M=1`$，导数是 $`p_j-q_j`$。当词 $`j`$ 超过正上限，必有 $`q_j>p_j`$，无截幅会提高此 logit，有截幅却因 $`Mp_j>0`$ 而压低它。该判断针对局部 logit，实际梯度仍经由共享参数、多个位置和 AdamW 叠加。

**推演。** 教师概率 $`(0.7,0.3)`$、学生 $`(0.4,0.6)`$，第一词的贡献约 0.392，第二约 −0.208。只第一词被截。其无截幅梯度 −0.3，截幅后梯度 +0.12。作者的保号对照用前向值相同、反向乘冻结缩放系数的损失保住这一项方向，仍训练出较差学生。

对 $`k`$ 步，累计学习率 $`S_k=\sum_{i=1}^k\eta_i/\eta_0`$，$`\eta_0`$ 是官方初始速率。线性衰减 300 步的总面积就是约 150 个初始速率步；三分之一初始速率下，同样 300 步只积累约 50。LoRA 稠密等效改变量 $`\Delta W_k=(\alpha/r)B_k A_k`$，$`r`$ 为秩，$`\alpha`$ 为缩放常数，两矩阵串接并跨层汇总。计算相邻检查点的增量余弦与总路长除端点直线距离，描述每步朝向是否一致。

### 实作与实验

```text
学生生成非思考短轨迹，冻结教师读标准解并给同一前缀概率
计算每个词的 KL 项并截幅，仅更新 LoRA
每 50 步保存，报告未截梯度、截幅质量、权重方向和路径
在 AIME22/23 留出题选学习率，固定后报告最终步测试分
用相同检查点比较保号、缩放、权重平均和提前停止
```

![论文 Figure 1](assets/clip-fig1.png)

**原图 Figure 1，v1 第 2 页。** 左侧比较教师和学生额外信息，右侧同一位置的示意 logit 更新。先看最高概率词超过截幅，再检查截幅是否改变更新方向。原文 Table 1 的 256 条自采样测量显示最可能词被截比例 36%–39%，平均每个被截位置的行为与右图的局部机制一致。[原图](https://arxiv.org/pdf/2612.42562v1#page=2)

![论文 Figures 2–3](assets/clip-fig23.png)

**原图 Figures 2–3，v1 第 6 页。** 上图按训练步数对比官方速率、微批量 1 与低速率，横向虚线是未训练模型。下图改为累计速率，1.7B 约在累计 50 前后较好、超过 70 后下滑。4B 官方从较好检查点到最终下降约 6 点。原文给某官方单种子检查点后段的增量余弦 +0.67 到 +0.81，权重路径比直线长约 7%。仅末端缩小权重或限制范数未普遍复现低学习率收益。[原图](https://arxiv.org/pdf/2612.42562v1#page=6)

![论文 Table 5](assets/clip-table5.png)

**原表 Table 5，v1 第 7 页。** 先读取留出均值列选择半速率 46.5，再读右侧最终测试 41.0，对照官方 38.1。三分之一速率在测试列 42.3，但其留出均值低于半速率。若直接按右列选就使用了测试信息。保号损失在半速率最终 34.7，对比截幅 41.0，匹配末端距离后仍有差。[原表](https://arxiv.org/pdf/2612.42562v1#page=7)

两种规模 Qwen3-1.7B、4B，OpenThoughts 30,000 数学题与参考解，LoRA 秩 64、缩放 128、AdamW、有效批 32、300 步，训练最长 1,024 token，评测思考模式 12 次采样、上限 38,912。主配方四卡，部分对照两卡，使用 ZeRO-2，未核实具体 GPU 型号与完整账单。原文的约一小时是对既有 1.7B 配方的描述。未确认本研究专用代码。12 篇报告规则的调查以及少数种子局限了外推，可复核学习率选择、末轮、种子和微批量是否一致。


<a name="user-content-4-sharpen-opsd-future-mass-guided-on-policy-self-distillation-from-sharpened-distributions"></a>

## 4. Sharpen-OPSD: Future-Mass-Guided On-Policy Self-Distillation from Sharpened Distributions

Yu Zhang 等，首发公告 2026-12-29。[原文 v1](https://arxiv.org/pdf/2612.42559v1)

### 原文问题与机制

对整条回复的冻结模型概率取幂，能把质量集中于它原先偏爱的少数回答。只降低逐 token 温度无法知道某个前缀的后续概率究竟有多集中。Sharpen-OPSD 每步用当前学生快照推进多个候选，各走一段就用冻结起始模型试探少量后续。短后续估算两件事：哪些候选得更多探索机会，以及哪些已经生成的块值得提高似然。最终学生把这一训练信号内化，测试时独立从自身概率采样。

### 关键公式、推导与算例

$`x`$ 是题目，下文简写条件于 $`x`$。$`p_T`$ 为冻结初始模型。$`h`$ 是候选前缀，$`a`$ 是最多 $`B`$ 个 token 的下一个合法块，$`u`$ 则是直到 EOS 或长度上限的剩余后缀。$`\alpha>1`$ 是锐化指数，$`Z_\alpha`$ 是整条回答求幂后的归一常数。

```math
\pi_\alpha(y)=p_T(y)^\alpha/Z_\alpha,\quad
\zeta_\alpha(h)=\sum_u p_T(u\mid h)^\alpha,\quad
\pi_\alpha(a\mid h)=\frac{p_T(a\mid h)^\alpha\zeta_\alpha(ha)}{\zeta_\alpha(h)}.
```

对所有补全求和得到前缀边际 $`p_T(h)^\alpha\zeta_\alpha(h)/Z_\alpha`$，把 $`ha`$ 与 $`h`$ 两个边际相除即得块条件式。$`\zeta_\alpha`$ 大意味着冻结模型在该前缀的后续更集中，其对数正比于 Rényi 熵的负值。抛开未来质量相当于假设它在所有候选都一样。对结束前缀空后缀概率是 1。原文定理 1 将有限看远 $`H`$ 的块条件近似的 KL 上界写为 $`\log(\zeta_\alpha^{(B+H)}(h)/\zeta_\alpha(h))`$。把两条件相除时，每个截短后缀质量不小于完整质量，所以留下这个共同归一项作为上界。增加 $`H`$ 能收紧截短界，增加试探次数 $`R`$ 控制的是采样误差。

**推演。** 两个候选块当前概率都 0.5，后续分别是 $`(0.9,0.1)`$、$`(0.5,0.5)`$，取 $`\alpha=2`$，下一步质量 0.82 与 0.50，正确的整序列幂分布把约 62.1% 给第一块，局部温度仍各 50%。例子只演示质量集中，集中本身不能保证答案正确。

$`q`$ 是降温后学生快照给块的提议概率，$`g`$ 是降温冻结教师给试探后缀的提议概率，$`d_i`$ 是第 $`i`$ 个块的对数重要性增量。

```math
\widehat\zeta(h)=\frac1R\sum_{r=1}^R\frac{p_T(u_r\mid h)^\alpha}{g(u_r\mid h)},\quad
u_r\sim g,\qquad d_i=\alpha\log p_T(a_i\mid h_i)-\log q(a_i\mid h_i).
```

有限看远的求和可用 $`g`$ 抽样的期望估计，因为分母与抽到该后缀的概率相消。结束后用仍在生成粒子的平均 log 增量做长度填补，记作 $`\tilde d_i`$。$`N`$ 是粒子数，$`W_i`$ 为未引入当轮看远的基础归一权重。$`\rho_i`$ 是重采样概率，$`U_i`$ 是被选中副本的残余权重。只有基于 $`W_i`$ 计算的有效样本数小于阈值 $`\kappa N`$ 才重采样。

```math
\rho_i=\frac{W_i\widehat\zeta(h_i a_i)}{\sum_j W_j\widehat\zeta(h_j a_j)},\quad
\mathrm{ESS}=\frac1{\sum_i W_i^2},\quad U_i=\frac{W_i}{N\rho_i}.
```

选中次数期望 $`N\rho_i`$ 与残余权重分母相消，故归一前保持原基础测度的条件期望。训练侧不带上一轮的累计粒子权重。以 $`b`$ 记轮次、$`S_{bi}`$ 为该块的最终存活副本数，$`\bar L_x`$ 为末端序列平均长度，$`p_\phi`$ 是当前训练学生：

```math
c_{bi}=\frac{S_{bi}\exp(\tilde d_{bi})\widehat\zeta(h_{bi}a_{bi})}
{\sum_j S_{bj}\exp(\tilde d_{bj})\widehat\zeta(h_{bj}a_{bj})},\qquad
L_x=-\frac1{\bar L_x}\sum_{b,i:\,|a_{bi}|>0}c_{bi}\log p_\phi(a_{bi}\mid h_{bi}).
```

真实前向 KL 展开后，教师熵对学生是常数，留下加权负似然。不同前缀的理论条件分母未知，论文实际在同轮候选和存活谱系上归一，是近似代理。试探 token 不进入训练损失，无额外判题奖励；GRPO 对照用正确性奖励。

### 实作与实验

```text
从当前学生快照的降温分布扩展每个候选块
冻结教师计算块概率，用短后缀估算未来质量
识别短序列偏置并修正分数，按基础 ESS 决定是否重采样
记录谱系和残余权重，结束后统计每个块保留副本数
只在生成块上拟合加权似然，部署时单次生成
```

![论文 Figure 2](assets/sharp-fig2.png)

**原图 Figure 2，v1 第 6 页。** 中间展开了块采样、短看远、祖先重采样和损失加权，右侧是单次推理。两条复用未来质量的通路都在训练期；无看远 OPPD 为最接近的对照。[原图](https://arxiv.org/pdf/2612.42559v1#page=6)

![论文 Table 1](assets/sharp-table1.png)

**原表 Table 1，v1 第 9 页。** 五项数学竞赛分别选各自峰值，最后平均，因此未必来自同一检查点。三底座 Sharpen-OPSD 均值 21.91、25.17、22.05，OPPD 为 19.58、23.11、20.16。另列 GRPO 与基础模型；它们共用任务但验证信号不同。[原表](https://arxiv.org/pdf/2612.42559v1#page=9)

![论文 Figure 4](assets/sharp-fig4.png)

**原图 Figure 4，v1 第 10 页。** 写着各教师来源的颜色，实线与有填充标记代表启用锐化与看远，虚线和空标记是未锐化对照；水平虚线为 1.7B 基础模型。这是机制消融的平均准确率训练曲线。附录 Table 5 对 $`H`$、$`R`$ 等做单因素消融，F 比较固定算力的粒子数控制。[原图](https://arxiv.org/pdf/2612.42559v1#page=10)

Qwen3-4B-Base、8B-Base 和 Qwen2.5-Math-7B，OpenR1-Math-220k 抽 4,000 个题面，300 步全量微调，BF16、8-bit AdamW；每步两题，每题 16 粒子。$`B=64`$、$`\kappa=0.5`$，看远两次最多各 16 token，前 20% 步将指数从 1 升至 4。附录 F 的 4B 三种对照分别为 16 粒子本法 7.01 GPU 小时、16 粒子 OPPD 6.12、24 粒子 OPPD 12.05，属于指定实验的计算量，未披露完整费用。未确认作者代码。方法可能放大底座的错误模式，收益还受长度修正、粒子退化及看远噪声影响。复现应同时汇报固定最终步、等算力和同题同种子条件。

<a name="user-content-5-learn-from-your-better-self-on-policy-recovery-for-sparse-language-models"></a>

## 5. Learn from Your Better Self: On-Policy Recovery for Sparse Language Models

Zhiyi Hong 等，首发公告 2026-12-29。[原文 v1](https://arxiv.org/pdf/2612.45180v1) · [项目页](https://aceee-1222.github.io/sparseOPD/) · [作者代码](https://github.com/ACEEE-1222/sparseOPD)

### 原文问题与机制

稀疏注意力只看部分历史。相同模型权重切换到稀疏解码后，先改变一个词，下一步再根据新前缀续写，错误可能持续累积。Dense Ref. 与 Sparse Ref. 权重一致，作者先分别切换预填充与解码以定位影响。SparseOPD 用稠密执行的冻结初始模型当教师、当前稀疏执行模型当学生；一轮先由学生收新轨迹，老师对这些真实前缀打分，随后用这些固定前缀优化一段，再更新轨迹。数据、执行和软标签对照分开，便于定位收益来自哪里。

### 关键公式、推导与算例

对前缀 $`s`$，$`q(v\mid s)`$ 是冻结稠密教师、$`p_\theta(v\mid s)`$ 是稀疏学生；两者各取 top-64 的并集 $`V_{64}`$，其余概率分别加到同一个尾桶，得到 $`\bar q,\bar p`$。$`\mathcal B`$ 指并集再加尾桶。$`d_{\theta_r}^{\rm sparse}`$ 是第 $`r`$ 轮由该轮学生采样出的前缀分布，$`\theta`$ 为轮内训练参数。

```math
L_{\rm F}(s)=\sum_{v\in\mathcal B}\bar q_v\log\frac{\bar q_v}{\bar p_v},
\qquad
L_{\rm R}(s)=\sum_{v\in\mathcal B}\bar p_v\log\frac{\bar p_v}{\bar q_v},
\qquad
L_{\rm OPD}=\mathbb E_{s\sim d_{\theta_r}^{\rm sparse}}L_{\rm F/R}(s).
```

固定前缀与分桶，$`L_{\rm F}`$ 展开成教师熵的负项加加权学生负似然。对桶 logits 求导得到 $`\bar p-\bar q`$；真实尾桶由多词组成，向原词表 logits 反传时需经过尾概率求和。反向 KL 则比较学生常走的候选在老师那边是否概率过低，求导方式见第一篇。硬标签的 CE 对照只用一个目标词：稠密轨迹 CE 用这条参考轨迹的词，OPD-CE 在稀疏前缀取教师最大概率词。原方法没有额外奖励，另设 verifier 驱动的 GRPO 对照。LowP-40 对每条已采轨迹按记录的学生采样词对数概率排序，保留最低 40% 的可监督位置，仅这些位置投影到词表进行蒸馏。

**推演。** 学生常接「就此作答」的概率 0.7，稠密教师在同一个已偏的前缀给 0.2，另一个「复查」分别给 0.3 和 0.8。正向 KL 的第一个 logit 梯度是 +0.5，下降更新会给「复查」更多质量。这一步在学生真实会到的前缀发生，稠密轨迹若从未走到这里就无法提供这个监督。LowP 依置信度选位，亦可能保留稀有格式词，效果需由跨任务结果验证。

### 实作与实验

```text
取同底座，一个用完整注意力冻结，一个用稀疏注意力训练
每轮以稀疏学生在新题面生成，冻结稠密教师评分
按师生 top-64 并集与尾桶计算 KL，或按 LowP 先选位置
固定这轮前缀更新二十步，再用新学生生成下一轮轨迹
推理继续用稀疏执行，比对每 token 与每整题耗时
```

![论文 Figure 3](assets/sparse-fig3.png)

**原图 Figure 3，v1 第 5 页。** 左侧由稠密教师的固定轨迹决定状态，右侧先由稀疏学生生成，再由两种执行评分同一个前缀。箭头回到下轮采样位置是有无 on-policy 的区别。两侧可以用相同正向 KL 作控制。[原图](https://arxiv.org/pdf/2612.45180v1#page=5)

![论文 Table 2](assets/sparse-table2.png)

**原表 Table 2，v1 第 7 页。** 数学每题生成八次，Mean@8 是八次平均，Pass@8 关注至少一解正确，Hit-cap 越低越好；代码 v6 单次。Qwen3-4B 的 AIME Mean@8 从稀疏参考 44.17 到固定 FKL 60.42、OPD-FKL 62.08、OPD-RKL 63.33，稠密为 63.75。4B 的代码 OPD-FKL 分数略低于固定 FKL，达到上限的比例却由 16.00% 降到 5.71%。原文另报告稀疏状态硬标签通过 OPD-CE 也有贡献。注意不同尺度最好的 KL 方向可能不同。[原表](https://arxiv.org/pdf/2612.45180v1#page=7)

![论文 Figure 4](assets/sparse-fig4.png)

**原图 Figure 4，v1 第 8 页。** 左图是不同批量和上下文长度的每 token 加速。右图以一整题的速度比为横轴、HMMT Pass@8 为纵轴，圆面积表示触及长度上限的比例。与稠密参考相较，4B OPD-FKL 在此套件的请求加速 1.73 倍。Table 3 的 LowP-40 训练时间从 22.70 到 19.04 小时，AIME、HMMT、代码改变量 −0.41、+0.38、−0.57 点，需结合计算节省判断。[原图](https://arxiv.org/pdf/2612.45180v1#page=8)

Qwen3-4B、Qwen3-14B、Ministral-3-14B。稀疏注意力块 128 token，主配置取一个 sink、16 个近邻和 15 个相似度高的全局块。固定训练集 3,200 条，包含数学、长上下文回放及代码，按有效 token 配比 40%／25%／35%，代码用 LiveCodeBench v1–v5，v6 留给最终评估。全部 200 步、全参 BF16、批大小 16、十轮各 20 步，单节点八张 NVIDIA RTX 6000D，提供单节点用时。作者代码和项目页可读。长轨迹筛选、硬件和实现差别会影响吞吐，训练开销和推理收益应分别测量。复制诊断时应锁定注意力模式、采样规则、稀疏块预算和终止条件。

## 基础资料

- 用一个分类模型练习软标签、温度和 KL，再看学生采样与固定训练文本的区别。[PyTorch 蒸馏教程](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html) · [Hugging Face OPD 入门](https://huggingface.co/learn/training-agents-course/en/unit3/off-policy-vs-on-policy)
- 核对训练工具和损失的实现选项，结合本期优势符号与异步比率的解释。[TRL 蒸馏官方文档](https://huggingface.co/docs/trl/en/distillation_trainer) · [Thinking Machines Lab 技术博客](https://thinkingmachines.ai/blog/on-policy-distillation/)
- 对照作者的公开项目材料及代码，观察蒸馏符号和稀疏状态实验怎么构造。[Signs 作者项目页](https://njunlp.github.io/Signs/) · [SparseOPD 作者项目页](https://aceee-1222.github.io/sparseOPD/)
