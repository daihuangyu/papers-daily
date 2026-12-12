# 2026-12-12 VLM 后训练论文精读

## 论文速读

### 1. CARTER｜把工具留给真正需要它的题

模型会为已经能直接回答的问题裁图或执行代码，也可能多次查看同一片区域。作者先让小模型在关工具的情况下多答几次，再用这些答题结果训练一个轻量探针，估计下一题是否有机会直接解决。

训练时，有把握的题收到一句「优先直接回答」的提示，答对且没用工具会得额外鼓励。其他题仍自由探索，答对的轨迹再比较谁用工具更省。上线只用训练后的模型，不再运行这个探针。[精读](#paper-carter)

### 2. WISE-GRPO｜把答案盖住，看别人能不能靠过程答对

模型判一件商品是否符合查询时，可能抓住标题里的词，等选好答案后再硬编解释。作者盖住模型最先写出的标签，让三个能力较弱的评审只看原图文和部分推理，自己接着推，最后选标签。

如果他们逐渐能找回标准答案，原模型的推理就得到额外奖励。对照里还换入一段格式相同但无关的推理，检查评审到底是在用证据，还是在响应熟悉的模板。[精读](#paper-wise)

### 3. WordPin｜把 OCR 抄出来的每个词放回页面

一页表单里可能印了十次同一个词，单看拼写很难分辨它对应哪个框。作者保留现有 OCR，另训一个小模型给词和框配对。它一边读文本里前后几个词，一边学页面上哪个框在阅读顺序里接在另一个框之后。

最后再做一次一对一分配，尽量让相邻词落在正确的相邻框上。这很适合给 PDF 搜索结果高亮，也能检验抽取字段时模型是否指对了原文位置。[精读](#paper-word)

### 4. C-Vis｜根据小模型最近做错的题，出下一轮图形练习

每轮先用固定小测找出模型薄弱的主题，以及它刚好能学会的题目难度。一个角色写图形计划和题目，另一个只拿到计划，负责画图。解题模型对新图多答几次，用多数答案作伪标签，并剔除过易、过难的样本。

下一轮再看小测成绩，进步时把预算向更难题倾斜。论文适合拿来比较「多生成相似题」和「按薄弱点有目的地生成」的效果。[精读](#paper-cvis)

### 5. MIRA｜让推理过程自己选看分割、语义还是深度

数物体时需要知道哪些像素属于同一个物体，判断远近时更需要深度。作者让模型在文字过程里插入不同类型的视觉标记，再用现成视觉模型教这些标记对应的隐藏向量保留什么信息。

第二阶段同时奖励答对和选对视觉类型，并继续约束隐藏向量。想检查模型用了什么，可以把向量解码成掩码或深度图。当只想要答案时，模型可直接在内部使用这些向量。[精读](#paper-mira)

## 技术精读

窗口为 2026-11-12 至 2026-12-12。首次公开日期用 arXiv v1 提交记录的 UTC 日，归档用北京时间。页码为固定 v1 PDF 的物理页。算例及延伸推导分别标记。此次由 macOS 本机使用现有 SSH 补位，托管执行环境仍待核验。

<a name="paper-carter"></a>

### 1. CARTER｜将「要不要调用」与「调用几次」分开优化

**CARTER: Capability-Aware Reinforcement for Tool-Efficient visual Reasoning**，2026-12-10。两种策略骨干为 Qwen3-VL-4B-Thinking、Qwen3-VL-8B-Thinking，主要机制消融用 4B。未找到可核验的专用代码、权重或作者博客。[arXiv](https://arxiv.org/abs/2612.16930) · [原文 v1](https://arxiv.org/pdf/2612.16930v1)

![CARTER：必要性探针、组路由及双分支优势](assets/carter-method.png)

图源：原文 Figure 2，p.3。由左到右，探针只控制哪组训练请求加上直接作答提示。两支 rollout 都保有工具，标答校验在两个分支的辅助项之外独立进行。评测用原始问题。[原图所在页](https://arxiv.org/pdf/2612.16930v1#page=3)

#### 生成之前判断一次，生成之后只奖励通过校验的解法

先冻结 SFT 策略 $`\pi_0`$。每题采 8 条禁止工具的回答，有任一个答对就标为 0，全错标为 1。对生成前最后一个输入 token 取各层隐藏向量并拼接。线性分类器读这个向量，得分 $`p_\phi(x)`$ 越大表示对这次采样协议而言越需要工具。附录 A.2 报告探针训练 1,981 题，按 993 与 988 分两类。标签表示经验可解性，重跑种子或增加无工具采样数会改变标签。

```math
\Pr(z_g=1\mid x)=
\begin{cases}
1 & p_\phi(x)\le 0.01\\
0.5 & 0.01\lt p_\phi(x)\lt 0.5\\
0 & p_\phi(x)\ge 0.5 .
\end{cases}
```

$`x`$ 为图和问题，$`z_g`$ 是整个组是否加提示。阈值把探针高置信件、摇摆件和更可能依赖工具的件分开。组内 $`G=8`$ 条响应都用同一设置，避免同一 GRPO 组混入两种提示。令 $`s_i\in\{0,1\}`$ 表示第 $`i`$ 条的结果正确位、$`m_i`$ 表示实际工具调用次数。训练时标量结果奖励始终是 $`s_i`$，分支只改优势。

```math
\begin{aligned}
A_i^{\rm out}&=(s_i-\bar s_g)/(\sigma_g+10^{-6}),\\
A_i^{\rm adh}&=\lambda(Q_i-\bar Q_g),\qquad \lambda=0.2,\\
n_g&=\min\big(\{m_j:j\in C_g^{\rm eff}\}\cup H_x\big),\\
d_i&=\frac{[m_i-n_g]_+}{n_g+1},\qquad f_i=\frac1{1+d_i^2},\\
A_i^{\rm eff}&=\eta(f_i-\bar f_g),\qquad \eta=0.1,\\
A_i&=A_i^{\rm out}+z_g A_i^{\rm adh}+(1-z_g)A_i^{\rm eff}.
\end{aligned}
```

$`\bar s_g,\sigma_g`$ 是组内二元结果的均值与标准差。指导分支只在留给训练的正确轨迹上求 $`\bar Q_g`$ 和 $`A_i^{\rm adh}`$，$`Q_i=1`$ 需正常结束、未使用或尝试调用工具且未生成代码。自由分支的资格集 $`C_g^{\rm eff}`$ 要求正确、正常结束并有可验答案，$`H_x`$ 是同题历史有效解的工具次数。两分支均在各自资格集中心化，资格不符或集合为空置零。$`[u]_+=\max(u,0)`$，$`n_g+1`$ 防零除，也让同样多一次调用在原来简单的题里扣得更重。

手算例：自由组正确的两条用了 1、3 次，缓存中曾有 0 次正确解，则 $`n_g=0`$，$`f_i`$ 为 .5 和 .1，均值 .3，附加优势 +.02 和 −.02。第三条用 0 次却答错，附加项为 0。若组里有对有错，结果优势差为 $`1/(\sigma_g+10^{-6})`$。对于论文的 $`G=8`$，即使用样本标准差也不超过 .535，辅助项最坏减少 .2，故正确条仍排在错误条前。只有正确且取值不同的轨迹才增加组内效率信号。

```math
\mathcal L_{\rm clip}=-\mathbb E\min\left(\rho_i A_i,
  \mathrm{clip}(\rho_i,1-\epsilon,1+\epsilon)A_i\right).
```

这是策略更新的简化写法。$`\rho_i`$ 表示当前模型相对生成策略的概率比，$`\epsilon`$ 是剪裁半径，底层训练按生成 token 实现。论文设置 KL 系数为 0。实践中应在同一提示组内对齐 KL 与动作屏蔽，并分开记录工具返回 token。

```text
fit_probe(frozen_sft_hidden_states, labels_from_8_tool_free_answers)
for x in training_questions:
    guided = sample_once_for_group(probe(x))
    trajectories = rollout(x, guidance=guided, tools_still_enabled=True, group=8)
    score_all_outcomes(trajectories)
    if guided: center_no_tool_preference_among_correct(trajectories)
    else: center_cost_preference_among_verified_correct(trajectories, history[x])
    update_policy_with_clipped_grpo(trajectories)
```

#### 训练数据、成本与主实验

从 Thyme、PixMo-Points、RefCOCO、FineVision、MMPR-Tiny、UltraData 等采样。Qwen3.5-27B 生成并修正代码辅助轨迹，保留约 70K 最终正确的 SFT 轨迹。对 SFT 模型重复采样，移除每次都答对的题，约 20K 题进入 RL。SFT 三轮、batch 128、峰值学习率 $`10^{-5}`$，Adam 后接 cosine；RL batch 256、每题 8 条轨迹、学习率 $`10^{-6}`$、单轮上限 15,000 token。探针 CPU 拟合为秒级，主模型 GPU 型号、总墙钟与工具 API 耗费未列明。附录把探针训练数据与可靠性评估隔离。

![CARTER：感知和理解任务上的外部模型对照](assets/carter-perception.png)

图源：原文 Table 1，p.6。Acc 是正确率，Call Rate 是至少调用一次的响应比例，Calls/Q 含无调用答案，Acc/Step 为准确率除以 $`1+\mathrm{Calls/Q}`$。4B 在 V*Bench 为 77.49%、0.068 调用/题；外部模型的训练语料与工具实现可不同，算法级对照见附表。[原图所在页](https://arxiv.org/pdf/2612.16930v1#page=6)

![CARTER：同 4B 基座、12 基准算法对照](assets/carter-grpo.png)

图源：原文 Table 5，p.12。12 项算术平均，GRPO、HDPO、CARTER 的准确率分别为 60.47、60.58、62.79，调用分别为 2.036、0.782、0.185 次/题。与两基线差距约 2.21–2.32 点，调用分别减少约 76% 和 91%。MathVision-mini 上 HDPO 52.30 高于 CARTER 50.99。个别任务的取舍要读每列。[原图所在页](https://arxiv.org/pdf/2612.16930v1#page=12)

![CARTER：同模型开关工具带来的准确率和开销差](assets/carter-frontier.png)

图源：原文 Figure 3，p.8。左两面板实色部分为关闭工具后的分数，斜纹表示开启工具后的增益。右两面板是平均工具次数。TIR-Bench 仍明显需要工具，不能把低平均调用解释为每题都可直接答。[原图所在页](https://arxiv.org/pdf/2612.16930v1#page=8)

![CARTER：四诊断集的分支消融](assets/carter-ablation.png)

图源：原文 Table 4，p.8。SFT+GRPO 到完整版为 52.78→53.52、3.363→0.409 次/题；去遵循优势为 3.074 次/题，去效率优势为 1.043 次/题。随机路由远多于学到的路由。此四集统计与 12 项总表分开。[原图所在页](https://arxiv.org/pdf/2612.16930v1#page=8)

**复现检查。** 用同一 SFT 检查策略与同一工具容器记录正确率、每题调用、每类调用墙钟和返回长度。保持推理时无训练提示；做探针阈值校准、历史缓存隔离与错误直接解比例。可将 MI-MMSearch 作为多图工具使用附加评测，今天不计入主选五篇。[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) · [GRPO 文档](https://huggingface.co/docs/trl/en/grpo_trainer) · [MI-MMSearch](https://arxiv.org/abs/2612.17347)

<a name="paper-wise"></a>

### 2. WISE-GRPO｜把过程奖励变成可验的标签恢复

**Let the Weak Judge: Annotation-Free Process Rewards for Multimodal E-commerce Relevance**，2026-12-10。策略分别以 Qwen2.5-VL-3B-Instruct、Qwen3-VL-4B-Instruct 初始化。每个设置用同家族基座训练弱评审，未核验专用代码、作者博客或三项工业数据发布。[arXiv](https://arxiv.org/abs/2612.16666) · [原文 v1](https://arxiv.org/pdf/2612.16666v1)

![WISE-GRPO：按题目难度蒸馏、前缀复判和训练更新](assets/wise-method.png)

图源：原文 Figure 1，p.2。上方用基座采样结果将简单、前沿和困难例分流。下方左侧是逐前缀的评审，右侧把格式、结果和可恢复性合成轨迹奖励。[原图所在页](https://arxiv.org/pdf/2612.16666v1#page=2)

#### 评审看得到图像和推理片段，看不到首答标签

策略按「标签、解释」顺序输出，测试用第一段标签。每条解释解析成 $`K`$ 段。第 $`k`$ 段评审输入原始问题与图片 $`x`$，接续到第 $`k`$ 段为止的推理，重新采样自己的判断。评审先推理后交答案；策略首答被遮蔽。委员会训练用易例的三个互斥子集，冷启动策略用能力边缘样本；困难例另加 oracle 事实提示重新生成。训练过程无需给每个中间步骤额外人工打标签，仍使用问题的标准标签、oracle 合成和任务模板。正式评审信号使用成员正确的比例，诊断报告可另用多数票。

```math
\begin{aligned}
R_k(c)&=\frac1M\sum_{j=1}^M\mathbf1[\widehat y_{k,j}=y^\star],\\
R(c)&=\lambda_{\rm acc}\mathbf1[\widehat y=y^\star]
    +\lambda_{\rm fmt}(R_{\rm tag}+R_{\rm step})/2
    +\lambda_{\rm proc}\sum_{k=1}^K\alpha_k R_k(c),\\
A_i&=(R(c_i)-\bar R)/\sigma_R.
\end{aligned}
```

$`c_i`$ 是当前组生成的第 $`i`$ 条候选，$`\widehat y`$ 是策略首答，$`y^\star`$ 为正确标签，$`\widehat y_{k,j}`$ 是第 $`j`$ 个评审在第 $`k`$ 个前缀结束后给出的标签，$`M=3`$。$`R_{\rm tag},R_{\rm step}`$ 核验标签和步格式，$`\alpha_k`$ 按步非递减，三个 $`\lambda`$ 平衡监督。$`\bar R,\sigma_R`$ 为组均值和标准差，训练对每条计算裁剪的 GRPO 代理损失。$`R_k`$ 衡量「对当前这批评审，这些文字和视觉证据足不足以完成」，含评审先验与补全能力。

手算例，使用教学权重 $`(.2,.3,.5)`$。若三步正确评审数为 1、2、3，过程项在乘 $`\lambda_{\rm proc}`$ 前等于 $`.2/3+.3(2/3)+.5=.767`$。另一条首答也对、评审一直只有一个答对，只有 .333。若随机无关前缀也总能得 .767，说明该任务委员会本来就会，仅拿原始恢复率会高估过程信息。这解释了论文的三个测试输入。渐进加权更看重整合步骤，个别可用早期步骤不必单调。

```text
easy, frontier, hard = split_examples_by_oracle_and_base_rollouts(labeled_pairs)
committee = train_3_weak_models_on_disjoint_easy_splits(easy)
policy = cold_start_sft(frontier, regenerate_hard_with_factual_hints(hard))
for rollouts in sample_groups(policy, size=8):
    for trajectory in rollouts:
        prefixes = strip_policy_label_and_cut_by_step(trajectory)
        scores = [fraction_correct(committee, p, image_and_query) for p in prefixes]
        set_reward(trajectory, final_label, structure, progressive_sum(scores))
    update_clipped_grpo(policy, rollouts)
```

#### 对照、成本与如何发现全能评审饱和

四项为公开 Amazon ESCI 和工业 QGR、CGI、NSM。已学习的 RL/DPO 变体使用同样冷启动和约 90K RL 数据池。附录 F 报告 ZeRO-2、FlashAttention-2、bf16，SFT/评审 2 轮、batch 64、学习率 $`10^{-5}`$。RL 1 轮、group 8、batch 64、学习率 $`2\times10^{-6}`$，最大输入 8,192、输出 4,096 token。WISE 计时 113.5 h，对结果 GRPO 30.6 h，约 3.7 倍。评审成员同一步可并行，逐步验证仍昂贵。GPU 卡型及精确 GPU 小时未列明；评审在推理时不参加。

![WISE-GRPO：真实前缀、随机前缀和无前缀对照](assets/wise-recovery.png)

图源：原文 Figure 2，p.4。纵轴为 1、2、3 步，横轴是恢复正确率。实心点读真片段，空方块读无关片段。CGI 无前缀本身已很强，前缀提升空间相对小。用原图文作无前缀基线可以估计先验，恢复率本身无法证明策略首答依赖之后才生成的推理。[原图所在页](https://arxiv.org/pdf/2612.16666v1#page=4)

![WISE-GRPO：完好推理和四类错误推理的评分分布](assets/wise-diagnostic.png)

图源：原文 Figure 4，p.6。在 20K 完好、80K 错误推理构成的诊断集，看完好栏与错误栏的评分分布重叠。作者比较 WISE-RM 和静态监督 PRM，后者仍给许多错误轨迹高分。分布来自受控诊断，和生产流量误报率属于不同统计。[原图所在页](https://arxiv.org/pdf/2612.16666v1#page=6)

![WISE-GRPO：八个组别的结果和答案顺序消融](assets/wise-main.png)

图源：原文 Tables 1–2，p.7。先读每组 Acc，再读细粒度类别 F1。相对结果奖励 GRPO，八组准确率提升约 1.5–4.8 点，Qwen2.5-VL-3B 完整法 ESCI Acc 87.15。答案先行在八组都超过推理先行，逐步加权较均匀权重平均高 1.48 点。实验为单种子，工业样本无法按公开途径完整重建；最高文本重叠桶也见到略降。[原图所在页](https://arxiv.org/pdf/2612.16666v1#page=7)

**复现检查。** 先用公开 ESCI 做子集，分出 oracle 训练池、弱评审训练池和评价集。比较无前缀、无关同格式片段和真实片段，插入「正确标签伪装为解释」的单独探针检查标签泄漏。报告类别 F1、低重叠桶和耗时。对其他标签空间先确认弱评审有提升余量。[Amazon ESCI](https://github.com/amazon-science/esci-data) · [监督微调入门](https://huggingface.co/learn/smol-course/unit1/1) · [DeepSeekMath 的 GRPO](https://arxiv.org/abs/2402.03300)

<a name="paper-word"></a>

### 3. WordPin｜冻结 OCR，另学页面上每个词的阅读位置

**WordPin: Putting Words Back on the Page for VLM-Based Document OCR**，2026-12-10。定位器有 238.3M 参数，利用现有 OCR 的 transcript。论文称将随文发布语料、基准、代码和 checkpoint，未核验到公开下载入口或独立作者博客。[arXiv](https://arxiv.org/abs/2612.16237) · [原文 v1](https://arxiv.org/pdf/2612.16237v1)

![WordPin：文本和视觉双路匹配及全页分配](assets/word-method.png)

图源：原文 Figure 2，p.3。上路逐词取查询，下路并行生成词框和视觉 key，中间的 PAW 由前后词更新候选分数，末端 AGA 做一对一分配。已有 VLM-OCR 本身保持冻结。[原图所在页](https://arxiv.org/pdf/2612.16237v1#page=3)

#### 三个尺度共同拆开重复词

文本路径读 OCR transcript。字形与文本位置形成 $`q_i`$，单层窗口注意力读取前后 $`\delta=3`$ 个词，再全局建模。视觉路径用预训练 DETR 风格的候选框编码器取 $`K=1300`$ 个词框 $`b_j`$，另一视觉内容编码器经 RoIAlign 提取框内容 $`c_j`$，加位置编码形成 $`k_j`$。设维度 $`D`$，兼容度和行内信念为：

```math
s[i,j]=\frac{\langle q_i,k_j\rangle}{\sqrt D},\quad
A_i=\mathrm{softmax}_j(s[i,\cdot]),\quad
\widehat b_i=\sum_j A_i[j]b_j.
```

最后一项是训练时的可导框。给单个框 $`b_j`$ 的分数增加一点，其权重上升，坐标向这个框靠近，让 L1 和 GIoU 损失能传到匹配器。若一个词不在原图，存在头读取词向量、汇聚框内容和分数行统计。附录说明对应行与汇聚特征在该头入口切断梯度。

PAW 把候选框变成有向阅读图。$`\mathrm{place}_{j,l}`$ 用局部版面描述子预测「框 $`j`$ 后读 $`l`$」；$`\mathrm{sim}_{j,l}`$ 用框右缘和后继框字形、及镜像左缘比较，用带温度 log-sum-exp 聚合边缘小格。$`\mu,\alpha`$ 是学习权重，$`M_{j,l}`$ 是合成后继分数。

```math
\begin{aligned}
\gamma_{j,l}&=\exp(\mathrm{place}_{j,l}-\max_{l'}\mathrm{place}_{j,l'}),\\
M_{j,l}&=\mathrm{place}_{j,l}+\mu\,\gamma_{j,l}\mathrm{sim}_{j,l},\\
s[i,\cdot]&\leftarrow s[i,\cdot]+\alpha(A_{i-1}M+A_{i+1}M^\top).
\end{aligned}
```

减行最大值令峰值的门为 1，版面不可信的远处重复词门会指数衰减。$`A_{i-1}M`$ 把前词的信念沿正向传播，$`A_{i+1}M^\top`$ 从后词反向找前驱，同时更新所有词。假设上一词唯一且在框 2，两个候选框 7/11 得分分别为 .80/.81，$`M_{2,7}=.9,M_{2,11}=.1,\alpha=.2`$，若忽略后词，它们更新至 .98/.83，本来略输的候选现在更可信。这是论文传播公式的教学算例。

![WordPin：后继矩阵的门控证据和真实页面上的边](assets/word-paw.png)

图源：原文 Figures 3–4，p.4。左边用版面排除几何较近但阅读顺序错误的词，再用邻接字形消歧。右边热图是有向后继得分的概率视图，行、列位置不同，不能把热图当成对称距离矩阵。[原图所在页](https://arxiv.org/pdf/2612.16237v1#page=4)

#### 一对一约束和训练损失

```math
\max_{\{j_i\}}\ \sum_i s[i,j_i]+\lambda\sum_i\mathrm{succ}(j_i,j_{i+1}),
\qquad \mathrm{succ}(j,l)=\mathrm{softmax}_l(M_{j,\cdot}).
```

$`j_i`$ 是词 $`i`$ 被分到的框，要求一个框最多给一个已接受的词。$`\lambda=1`$。每个相邻词的位置成对参与总分，精确求解一般困难。论文先匈牙利分配，再固定上一轮前后邻居，把两侧后继分当作本词线性分数，重解三轮。保留目标最高的一轮，所以相对初始匈牙利目标不会下降。例：两个候选分配独立总分 1.91 与 1.84，若关联分 .12 与 .42，总目标为 2.03 与 2.26，选后者。此步骤只在推理时做。

训练由 soft-IoU 选框交叉熵、软框的 L1+GIoU、注入不存在的词后的 presence BCE、检测器的 objectness＋框损失、字形 ACE，以及对真后继的 placement 行交叉熵组成。对 $`A_i`$ 的选框交叉熵可写 $`-\sum_j \widetilde u_{ij}\log A_i[j]`$，其中 $`\widetilde u_{ij}`$ 由超过阈值的 IoU 归一化构造，可容纳贴近同一真框的多个 proposal。论文训练的是匹配器和定位子模型，AGA 的组合目标无需反传。

```text
words = read_transcript_and_split(ocr_text)
boxes, contents, page_features = visual_candidate_encoder(image, top_k=1300)
queries = encode_words_with_window_and_global_context(words)
scores = query_key_compatibility(queries, boxes, contents)
successor = gated_directed_reading_map(page_features, boxes)
scores, present = one_synchronous_paw_update(scores, successor)
assignment = hungarian(scores[present])
for _ in range(3):
    assignment = rematch_conditioned_on_previous_neighbors(assignment, scores, successor)
return highest_joint_score_assignment()
```

#### 核心实验和使用边界

约 127K 训练页，transcript 由 LightOnOCR-2 生成，词框对应自动处理。评测 672 页、143,816 个词、67,790 个重复词，Gemini-3.1-Pro transcript 由人工对到原页；来自票据、表单、普通文档、书籍、档案。单 B200 上约 40 小时，seed 0，联合训练 1 epoch、AdamW $`10^{-4}`$、batch 12。WordPin 的 238.3M 参数包括 111.6M 检测编码器、112.7M 内容编码器、12.0M 文本编码器、1.7M 匹配器；其余为小训练头。推理耗时也测于单 B200。

![WordPin：五域的定位和重复词准确率](assets/word-main.png)

图源：原文 Table 1，p.6。准确率以对应词的正确框 IoU≥0.5 判定，DA 仅看重复词，平均按词加权。WordPin 98.2/97.9，复用 WordPin 检测器但改为 Anchor 对齐为 93.7/91.6。0.13 s 对 Gemini API 41.6 s 得 320 倍，属于论文的定位阶段和硬件/接口口径，均排除 transcript 生成，不能直接当成完整 OCR 加速。[原图所在页](https://arxiv.org/pdf/2612.16237v1#page=6)

![WordPin：相同页面的粗排、锚点和词框预测](assets/word-quality.png)

图源：原文 Figure 5，p.7。紫标是真值里的重复词，预测列绿色正确、红色位于另一词、蓝色在正确词上但未达 IoU 门槛、橙色框偏离、留白无匹配。原文 Table 2 中裸模型 Acc/DA 88.6/79.3，加入局部上下文及 PAW 后 argmax 97.7/96.9，匈牙利 98.1/97.7，AGA 98.2/97.9。又如只用版面 96.6/95.1，去门控的字形融合降至 93.2/89.9。收益主要来自双路表征及训练，最后全局分配有小而一致的增益。[原图所在页](https://arxiv.org/pdf/2612.16237v1#page=7) · [消融表](https://arxiv.org/pdf/2612.16237v1#page=6)

**复现检查。** 用真实 OCR transcript 与人工真值评词框，并额外报告文本错误、缺词、候选召回以及整页生成耗时。换用其他 OCR 时作者只在共同可评的词子集另作比较，应分开看覆盖和配对精度。含竖排、多语字符、繁复多栏或同词跨行的页面应单独测试。[LightOnOCR-2](https://huggingface.co/lightonai/LightOnOCR-2-1B) · [RoIAlign 文档](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.roi_align.html) · [匈牙利匹配接口](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html)

<a name="paper-cvis"></a>

### 4. C-Vis｜让弱主题、难度边界和最近进步共同决定训练数据

**C-Vis: Targeted Self-Evolution of Vision-Language Models via Autonomous Curriculum Synthesis**，2026-12-09。主干 Qwen3-VL-8B-Instruct、Qwen3.5-9B。作者主页列出原文，未核验独立仓库、权重或方法博客。[arXiv](https://arxiv.org/abs/2612.15338) · [原文 v1](https://arxiv.org/pdf/2612.15338v1) · [作者发表清单](https://shq-ml.github.io/)

![C-Vis：探针测验、课程配额和解耦合成](assets/cvis-method.png)

图源：原文 Figure 2，p.4。左侧使用固定探针规划四主题三档难度。右侧 proposer 只接主题、难度，coder 只拿视觉计划，solver 对渲染产物用多数答案形成伪标签，过滤后回流到 GRPO。[原图所在页](https://arxiv.org/pdf/2612.15338v1#page=4)

#### 三个量分别回答「练什么」「练多难」「是否应再加压」

240 题探针用 GPT-6 Sol 一次构造，在表格、统计图、函数图、感知与谜题四主题和三档难度内平衡。$`a^t_{c,d}`$ 是第 $`t`$ 轮对主题 $`c`$、难度 $`d`$ 的 Avg@8 答对率，$`a_c^t`$ 是主题内汇总准确率。$`B=640`$ 是每轮目标，通过整数配额精确分给各桶。

```math
\begin{aligned}
p(c)&=\epsilon/|\mathcal C|+(1-\epsilon)
      \frac{1-a_c}{\sum_{i\in\mathcal C}(1-a_i)},\\
w(d\mid c)&=a_{c,d}(1-a_{c,d}),\qquad
p(d\mid c)=\frac{w(d\mid c)}{\sum_{j\in\mathcal D}w(j\mid c)},\\
\widetilde p(d\mid c)&=\frac{p(d\mid c)e^{l_d\Delta a^t_c}}
                         {\sum_{j\in\mathcal D}p(j\mid c)e^{l_j\Delta a^t_c}},\\
p(c,d)&=p(c)\widetilde p(d\mid c).
\end{aligned}
```

$`\mathcal C,\mathcal D`$ 为主题集、难度集。$`\epsilon=.2`$ 留出均匀覆盖。$`w`$ 是把答对看成伯努利事件时的方差，也等于 $`.25-(a_{c,d}-.5)^2`$，所以最接近一半答对的桶优先。$`l_d`$ 三档为 −5、0、5，$`\Delta a_c^t`$ 是同主题较上轮的准确率变化，首轮置零。任意两档的比例被乘上 $`\exp[(l_d-l_j)\Delta a^t_c]`$，提高时难题相对扩容。比例乘 $`B`$ 后取整，再把剩余名额发给小数最大的桶。

手算例：四主题答对率 .2/.4/.6/.8，总错误率 2，最弱主题预算比例为 .05+.8×.8/2=.37，最强为 .13。某主题简单、中等、难分别 .8/.5/.2 时三档初值 .16、.25、.16。该主题提高 .1 后，乘 $`e^{-.5},1,e^{.5}`$，归一化约 15.9%、40.9%、43.2%。若全部桶皆零方差或小探针跨轮波动过大，实践可加平滑或置信区间；论文未披露这种回退实现。

#### 画图、投票与奖励

proposer 由同基座用 GPT-6 Sol 生成的热启动指令做一次 SFT，生成视觉计划、问题和辅助答案。coder 是未适配基座，只收计划，按模板在沙箱执行绘制，失败后依据错误重试。隐藏问题和答案减少绘图时直接嵌入解答。当前 solver 对同一新图问题抽 $`m=10`$ 个答案。$`\widetilde y`$ 是多数伪标签。原文的 $`\widehat a`$ 是对这组自生成答案的一致度代理，真值仍可能未知。

```math
\left|\widehat a-\tfrac12\right|\le\Delta,\quad \Delta=.3;\qquad
r_i=\mathbf1[\widehat y_i=\widetilde y],\quad
A_i=\frac{r_i-\bar r}{\sigma_r+\varepsilon}.
```

第一式决定是否保留样本，第二式给 rollout 的语义结果打二元奖励，第三式是常见 GRPO 组内归一化写法，$`\varepsilon`$ 为数值稳定项。例：10 条答案六条 A、四条 B，被保留并用 A 作监督。若真值其实 B，自训练也会放大错误；仅控制一致度无法判断方向。原文 Table 7 里 solver 投票与 GPT 参考标签的一致率为 51.7%，即使整体基准有提升，伪标签噪声仍相当大。全部 10 条同答 A 的样本被过滤，避免同分组占预算。论文把 proposer、coder 在后续轮次保持冻结，只更新 solver。图形代码执行应放隔离环境，数据集应保存渲染图与可独立核对的数量或几何真值。

```text
proposer = sft_on_offline_warm_start_examples(base_model)
coder = frozen_base_model
for round_id in range(4):
    scores = evaluate_avg_at_8(solver, fixed_240_item_probe)
    quotas = allocate_topics_and_tilt_difficulty(scores, previous_scores, total=640)
    while quotas.have_unfilled_slots():
        plan, question, aux_answer = proposer(quotas.pick_bucket())
        image = render_and_check_in_sandbox(coder, plan)
        vote, agreement = majority_answer(solver, image, question, samples=10)
        if valid_image_and_middle_agreement(image, agreement): retain(image, question, vote)
    grpo_update_solver(group_size=8, verify_against=retained_vote_labels)
```

#### 四轮训练的增益和成本边界

四轮各收 640 张图问题对，共 2,560 个保留样本，八张 H20，ms-swift，LR $`10^{-6}`$，每题 8 条 rollout。数据合成、验证与训练合计约 56 H20 GPU 小时为论文给出的 Qwen3.5-9B 预算，和单独训练墙钟口径不同。240 是课程探针数，另有离线 proposer 热启动，不能解读为完全无外部数据。基座总运行峰值显存和热启动 GPU 小时未单列。表 8 同基座固定 GRPO 标注约 4K、~44 H20 小时，平均 64.4，而 C-Vis 67.3，绝对 GPU 时间更高。与纸面 Vision-OPD 的 6.2K、~110 H20 小时、63.2 相比，论文估计 C-Vis 学习阶段开销约一半，各方法的开销边界仍需逐项对齐。

![C-Vis：七个视觉推理基准的主表](assets/cvis-main.png)

图源：原文 Table 3，p.7。读最后一列七基准平均。8B 基座 55.2、固定数据 GRPO 55.5、C-Vis 58.7。9B 63.7、64.4、67.3。MathVision 在 9B 为 47.4→55.9；8B 的 MMMU 61.6 略低于固定 GRPO 61.7。两个同基座对照比跨其他模型的排名更能说明方法改动。[原图所在页](https://arxiv.org/pdf/2612.15338v1#page=7)

![C-Vis：相同 8B 基座数据对照和迭代增长曲线](assets/cvis-dynamics.png)

图源：原文 Table 4 和 Figure 3，p.8。与 MM-Zero 在同一基座上的总平均 56.9 对照，C-Vis 为 58.7。下方第一面板横轴为轮，R1→R2 的训练奖励下降伴随合成难度变化。中间两面板读相对基座提升，最右侧 VisualPuzzles 的难题 24.7→30.1 是 +5.4 点。训练奖励与固定测试准确率不宜比较绝对值。[原图所在页](https://arxiv.org/pdf/2612.15338v1#page=8)

![C-Vis：课程调度与角色拆分消融](assets/cvis-ablation.png)

图源：原文 Tables 5–6，p.9。历史倾斜去掉后 MathVerse 73.1→70.4、VisualPuzzles 48.4→46.8。合并 proposer 与 coder 后，渲染且过筛的有效率为 3.6%（完整 25.9%），MathVision 54.6（完整 55.9）。过滤会共同影响题图有效性和难度分布。[原图所在页](https://arxiv.org/pdf/2612.15338v1#page=9)

**复现检查。** 将探针与调参集分开，公开每轮题目的主题、难度漂移、渲染率、分桶伪标签错误率。需要抽样核对文本题意和图中的数据一致性。把固定数据 GRPO 与相同累计 rollout 或相同 GPU 小时的版本分开比较。[ms-swift 文档](https://swift.readthedocs.io/) · [Matplotlib 教程](https://matplotlib.org/stable/tutorials/index.html) · [TRL GRPO 文档](https://huggingface.co/docs/trl/en/grpo_trainer)

<a name="paper-mira"></a>

### 5. MIRA｜用不同视觉教师约束推理过程中自选的隐藏向量

**MIRA: Multimodal Interleaved Reasoning with Adaptive Visual Tokens**，2026-12-09。骨干是带 CoVT 视觉标记的 Qwen2.5-VL-7B。项目页可访问，专用 Code 入口仍显示 Coming soon。CoVT 是上游实现，链接可用于核对视觉 token 约定。[arXiv](https://arxiv.org/abs/2612.15131) · [原文 v1](https://arxiv.org/pdf/2612.15131v1) · [作者项目与说明](https://kueichun3748.github.io/MIRA-project-page/) · [CoVT 上游代码](https://github.com/Wakals/CoVT)

![MIRA：交错 SFT、视觉对齐和 IRPO](assets/mira-method.png)

图源：原文 Figure 2，p.4。第一阶段对 Gemini 生成的文字与视觉类型序列做 SFT，并将视觉隐藏向量对齐到外部教师特征。第二阶段从策略采样，右上用类型集合奖励，右中保留视觉对齐。输入仍为原图和问题。[原图所在页](https://arxiv.org/pdf/2612.15131v1#page=4)

#### 从词表里的类型，到真正受监督的视觉信息

词表包含文本 token 和 SAM、DINO、Depth 的特殊标记。选哪类、插在何处由模型生成。$`h_{\rm vis}^{(m)}`$ 是对应模态 $`m`$ 的输出隐藏向量，$`\phi_m`$ 将它投影到教师空间，SAM 与深度还接解码头。论文中用于可视化的一个分割标记代表 8 个连续 SAM token，DINO/Depth 各用 4 个。这里的生成符号是离散的，实际视觉内容位于连续向量。

```math
f_{\rm vis}^{(m)}=\phi_m(h_{\rm vis}^{(m)}),\qquad
\mathcal L_{\rm align}=\mathcal L_{\rm SAM}+\mathcal L_{\rm DINO}+\mathcal L_{\rm Depth},\qquad
\mathcal L_{\rm SFT}=\mathcal L_{\rm CE}+\lambda\mathcal L_{\rm align}.
```

$`\mathcal L_{\rm CE}`$ 教模型预测示范中的下一 token，$`\lambda=.75`$。SAM 使用 Dice 与 BCE，深度用逐像素 $`L_1`$，DINO 用教师与投影特征之间的 MSE。以教学简化为例，四个像素的真掩码为 (1,1,0,0)，概率为 (.9,.6,.2,.1)，软 Dice 为 $`2(.9+.6)/(2+1.8)\approx .789`$，对应 Dice 损失约 .211。提高前景概率或压低背景都可降损。这类监督让视觉标记携带可检查的视觉量；图中的颜色掩码是教师对齐的目标或预测可视化，推理过程中无需每次重新询问外部模型。

#### 选择哪种视觉信息也参与奖励

给一题的标注集合 $`G`$（由 Gemini 3 Flash 预测，另用人工约 500 题校验），已生成类型为 $`\widehat G`$。重用一种类型仍只计成一个集合元素。按集合精确率 $`P=|G\cap\widehat G|/|\widehat G|`$、召回率 $`U=|G\cap\widehat G|/|G|`$，做调和平均得：

```math
r_{\rm F1}=\frac{2|G\cap\widehat G|}{|G|+|\widehat G|},\qquad
R=r_{\rm ans}+r_{\rm fmt}+\omega_{\rm F1}r_{\rm F1}.
```

$`r_{\rm ans}`$ 奖励终答，$`r_{\rm fmt}`$ 奖励合法结构，$`\omega_{\rm F1}=.5`$。真值 {SAM, Depth}、生成 {SAM, DINO} 时 $`r_{\rm F1}=.5`$，额外 .25。三类全选得 $`2\times2/(2+3)=.8`$，额外 .4，恰好选对两类得 .5。由此可见，集合 F1 仍允许「全选」得较高分，也没有直接计视觉时延、标记位置和重复次数。复现要核验两集合都为空时的约定，正文公式分母为零，主文未明确该边界。

```math
\begin{aligned}
\mathcal L_{\rm IRPO}&=\mathcal L_{\rm GRPO}+\lambda_{\rm align}\mathcal L_{\rm align},\\
\rho_t&=\pi_\theta(a_t\mid s_t)/\pi_{\rm old}(a_t\mid s_t),\\
\mathcal L_{\rm GRPO}&=-\mathbb E\min\left(\rho_t\widehat A_t,
                 \mathrm{clip}(\rho_t,1-\epsilon_l,1+\epsilon_h)\widehat A_t\right)
                +\lambda_{\rm KL}\mathcal L_{\rm KL}.
\end{aligned}
```

$`a_t,s_t`$ 是 token 和当前上下文，$`\widehat A_t`$ 由整轨迹合成奖励在组内计算；$`\epsilon_l,\epsilon_h`$ 是下、上剪裁距离。KL 限制相对参考策略的漂移。$`\lambda_{\rm align}=5\times10^{-3}`$，继续约束 rollout 内选中视觉标记的投影。辅助奖励让策略学什么时候用哪类渠道，对齐正则使被使用的向量还可解码。两者通过不同梯度路径起作用。

```text
traces = synthesize_interleaved_text_and_modality_tags(teacher, labeled_images)
sft(covt_initialized_vlm, traces, token_ce_plus_visual_alignment)
for image, question, answer, modality_set in rl_examples:
    rollouts = sample_interleaved_sequences(policy, image, question, count=5)
    rewards = [answer_reward(r) + format_reward(r) + .5 * set_f1(tags(r), modality_set)
               for r in rollouts]
    update(clipped_grpo(rollouts, rewards) + .005 * align_invoked_latents(rollouts))
```

#### 数据、成本和模型到底学会选什么

SFT 从 Visual CoT 与 SPAR-7M 采题，Gemini 3 Flash 得 43K 条，持有真实答案、模态解释和 few-shot 样本，规则筛除不合法序列。IRPO 用 Vision SR1-47K 和 SAT 的 QA，并为每个问题生成模态伪标签。人工约 500 题的对照上，Gemini 标注 micro-F1 .91，关键词基线 .66。第一阶段 LR $`2\times10^{-5}`$，第二阶段 EasyR1、200 步、global batch 128、每题 5 rollout，均用四张 H200。墙钟、训练 GPU 小时、教师 API 成本未列明。附录仅 16 问的推理时间里，MIRA 2.96 s、CoVT 1.75 s、PixelReasoner 4.10 s。

![MIRA：6 个视觉指标的主结果和随机种子波动](assets/mira-main.png)

图源：原文 Table 1，p.6。均分由 V*、BLINK、CV-Bench 2D/3D、HRBench 4K/8K 六项组成。Qwen2.5-VL-7B 69.1，CoVT 72.4，CrystaL 74.0，MIRA 76.5±.2（三种子）。CV-Bench 3D 74.5→87.3，深度 +13.7 点。跨研究模型配方各异。附录同 SFT 数据和预算直接测 CoVT 72.6 对 MIRA 阶段一 74.6，为交错结构提供更贴近的对照。[原图所在页](https://arxiv.org/pdf/2612.15131v1#page=6) · [同预算对照](https://arxiv.org/pdf/2612.15131v1#page=14)

![MIRA：三题选择的视觉类型和解码示例](assets/mira-cases.png)

图源：原文 Figure 4，p.7。由左至右是分割用于计数，深度用于前后判断，以及先分割再用 DINO 细认类型。框是定性个案，需要结合 Table 2 的独立人工模态标注观察。MIRA 对 CoVT 总模态选择 F1 .81 对 .64，其中 Depth .88 对 .55。[原图所在页](https://arxiv.org/pdf/2612.15131v1#page=7)

![MIRA：token 选择奖励和视觉对齐正则的独立贡献](assets/mira-ablation.png)

图源：原文 Tables 3–4，p.8。上表在同阶段一 checkpoint 起跑，仅 SFT 74.6，普通 GRPO 75.6，只加对齐 76.0，只加类型奖励 76.1，二者 76.5。下表是在保留对齐时加入 token 奖励，人工模态 F1 .69→.81。奖励与对齐的实验可控制训练差异，图像向量是否因果参与最终答案仍可用删除或替换向量的干预单独检验。[原图所在页](https://arxiv.org/pdf/2612.15131v1#page=8)

**复现检查。** 分开复现题级集合标签和像素级视觉拟合。用同一 checkpoint 实测禁止、替换、打乱视觉向量后的正确率，排除只是模型学会输出标记样式。报告视觉标记数量与实际解码时延，并记录外部教师的错误域。[SAM 作者仓库](https://github.com/facebookresearch/segment-anything) · [DINOv2 作者仓库](https://github.com/facebookresearch/dinov2) · [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) · [EasyR1](https://github.com/hiyouga/EasyR1)

## 按问题选精读

| 正在解决的问题 | 跳转 | 先对照的量 |
| --- | --- | --- |
| 视觉工具调用太多 | [CARTER](#paper-carter) | 答对率、调用次数、真实耗时 |
| 模型先选答案再硬编理由 | [WISE-GRPO](#paper-wise) | 真前缀、无关前缀、无前缀 |
| 同词出现多次，OCR 找错框 | [WordPin](#paper-word) | 重复词准确率、候选召回 |
| 图形训练数据越刷越相似 | [C-Vis](#paper-cvis) | 分桶得分、伪标签独立核验 |
| 模型推理时要选择何种视觉信息 | [MIRA](#paper-mira) | 模态选择 F1、移除向量对照 |

基础材料：[监督微调课程](https://huggingface.co/learn/smol-course/unit1/1) · [GRPO 课程](https://huggingface.co/learn/llm-course/chapter12/4) · [TRL SFT 文档](https://huggingface.co/docs/trl/en/sft_trainer)

原文版本、页码、裁图范围与校验信息见 [图源清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-12/assets/SOURCES.md) 和 [manifest](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-12/manifest.json)。
