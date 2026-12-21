# 2026-12-21 VLM 后训练论文精读

北京时间 2026-12-21 · 检索窗口 2026-11-21 至 2026-12-21 · 5 篇 · 本机补位执行

## 论文速读

### 1. MolmoWeb2｜让小模型在网页上做完多步任务

先用广泛网页轨迹教点击、翻页和查找，再增加难题并多抽轨迹后半段。最后同题并行试很多条路线，由评估器按任务是否完成打分。4B 在 Online-Mind2Web 上从第二阶段监督训练的 52.6% 升到 60.3%。[跳到精读](#paper-molmo)

### 2. EPD｜让看得到标注的老师教学生实际走得通的路线

学生读大切片时每次只能看一块。作者先从同一局面试走几种选择，并让学生自己接着读，再把教师评分小幅推向学生能利用的选项。改变空间最值钱的步骤获得更多调整额度。[跳到精读](#paper-epd)

### 3. WorldSeek MINI｜让 196 MB 模型从训练开始就使用低比特权重

学生每次前向都用将来部署的低比特权重，跟着两个更大的模型学哪些图文候选排前面。最后平均两个训练阶段的主权重再量化。图像检索的收益主要在训练见过的任务类型。[跳到精读](#paper-mini)

### 4. AWD｜图文配得不太好，也可以留着做蒸馏

一张照片与图注只对上一部分时，收紧「图和这句必须配对」的训练信号，仍让学生学教师给图和文字的表示。作者只调整依赖配对正确的损失，图像分类和检索均受益。[跳到精读](#paper-awd)

### 5. LAM-MathDiag｜先核对学生手写证据，再评价讲解是否有用

先教模型指出草稿中错在哪、引用什么证据，再用分项奖励评价纠错、解释和迁移。事实门没过，漂亮讲解也拿不到正向奖励。最后修复失败案例，把改好的示范回灌给模型。[跳到精读](#paper-lam)

## 技术精读

五篇于 12 月 16 日或 17 日在 arXiv 首发。原论文数字、教学算例与复现建议分别注明。第四篇为小双编码器的蒸馏训练，第五篇为 27B 专项后训练。

<a name="paper-molmo"></a>

## 1. MolmoWeb2｜两段监督训练与异步在线强化学习

[首发与论文](https://arxiv.org/abs/2612.27067) · [原文 v1](https://arxiv.org/pdf/2612.27067v1) · [Ai2 作者博客](https://allenai.org/blog/molmoweb2) · [代码](https://github.com/allenai/molmoweb) · [模型与数据](https://huggingface.co/collections/allenai/molmoweb2)

### 从网页截图到任务完成

单步识别按钮不够。一个寻找景点开放日期的任务要读标题、核对当前页、遇到无结果时回退、最后总结。作者训练 2B、4B、9B、27B 四个规格，输入包含截图、指令和近期交互。历史长度试验由 10 扩到 20 步，WebVoyager 约 +4 点、Online-Mind2Web +3 点，再扩到 30 步两者各约 +2 点。近史让模型知道刚看过什么，代价是更长的上下文。正文统一使用 30 步历史和当前动作监督。

数据 MolmoWebMix2 汇集约 33K 轨迹、589K 步。旧流水线产出约 11.9K 条广域成功轨迹，强教师 GLM-5.3-Flash 教约 14.3K 条更难单站任务与 3.3K 条多网站任务，另有拒绝训练集。第一阶段用宽覆盖浏览、截图定位、屏幕问答，第二阶段集中更难轨迹并加入拒绝样本。完成与否在示范阶段也会过滤，部分总体数据只来自既有或内部来源。作者没有把网页交互的每一个动作都当作独立专家标签。

![两段 SFT 与在线 RL 的论文训练流程](assets/molmo-method.png)

原文 Figure 3，PDF 第 6 页。从左至右看第一段构建基本操作，第二段再分配高难度和多页面数据，右侧异步收集和评估结果。底部指标是按所示模型和基准比较，不能用这条图估计所有尺寸的训练预算。[原图页](https://arxiv.org/pdf/2612.27067v1#page=6)

### 按轨迹时刻抽样，再按同题完成率更新

SFT 为第 $`r`$ 行设置权重 $`w_r=k_r+1`$，$`k_r`$ 是从 0 开始的动作索引。一个轨迹四行的采样权重为 1、2、3、4，最后一步抽到概率 0.4，第一步 0.1。若按权重汇总，同长度内对后半段更有覆盖，较长轨迹也得到更大总权重。作者第一阶段较难 GLM-5.3-Flash 轨迹行占比从 39.3% 变为 56.3%，说明该变体同时改变来源混合。损失仍为当前动作文本及推理 token 的负对数概率，历史作为上下文。

每题发出 18 条轨迹，保留最先结束的 16 条。$`R_i\in\{0,1\}`$ 是 GPT-6 Luna 对第 $`i`$ 条任务是否完成的二元判定，整条轨迹的动作共享同一回报。设 $`\bar R`$、$`\sigma_R`$ 为组均值和标准差，组内优势 $`A_i=(R_i-\bar R)/\sigma_R`$，零方差组丢弃。异步采集用的旧策略可能不同于训练器所用旧权重，因此再按 token 加截断重要性权重。用下式说明裁剪与重权的作用：

```math
r_{it}=\frac{\pi_\theta(a_{it}\mid h_{it})}{\pi_{\mathrm{old}}(a_{it}\mid h_{it})},
\qquad
\omega_{it}=\min\left(2,
\frac{\pi_{\mathrm{old}}(a_{it}\mid h_{it})}{\pi_{\mathrm{roll}}(a_{it}\mid h_{it})}\right).
```

$`h_{it}`$ 是历史和局部 token 前缀，$`a_{it}`$ 是位置 $`t`$ 的输出 token，$`\pi_\theta`$ 为当前可更新策略，$`\pi_{\mathrm{old}}`$ 表示训练侧重算基准，$`\pi_{\mathrm{roll}}`$ 表示当时采样器。GRPO 对 $`\min(rA,\mathrm{clip}(r)A)`$ 求均值并加上截断权重，KL 系数为零。若训练侧与采样侧给同 token 概率为 0.3、0.1，原始纠正倍数 3 被截在 2，减少超大权重。精确聚合和掩码以代码为准。轨迹若有动作超过六个权重版本则丢弃，回放池最多 24 组。保留先结束的 16 条会改变采样分布，论文报告额外浏览时间 8%–12%。

```text
sft = train_on_current_actions(reweighted_wide_data, then_harder_data)
for tasks in online_rl:
    trajectories = first_16_completed(out_of_18_per_task(tasks))
    reward = judge_once_per_trajectory(trajectories)
    groups = remove_stale_and_flat_reward_groups(trajectories, reward)
    grpo_update(groups, group_advantage=True, tis_clip=2, kl=0)
```

原文 9B 两段 SFT 配方用 32 张 GB300、全参含视觉塔、global batch 128、学习率 3e-6，26,000＋3,521 步约 38＋5 小时。RL 以 24 张训练卡和 8 张 rollout 卡并行约 40 小时，典型每步 20 组×16 条、温度 0.8、Adam 5e-7，训练每轨迹最多 50 个动作。作者报 2B 推理需要约 8 GB 显存，这是部署成本。单次 GPT-6 Luna 在 106 条人标核验轨迹上有 76% 一致率，作者估计每千次判定 1.2 美元，浏览服务和训练卡另计。

### 小模型收益与评估边界

![不同模型尺寸和网页任务的主对照](assets/molmo-main.png)

原文 Table 6，PDF 第 10 页。在线评估带不同判分器标注，先读同一判分协议列。MolmoWeb2-2B、4B、9B、27B 的 Online-Mind2Web 主报告分别 45.1、60.3、66.8、75.3。27B 的 Odysseys Perfect 46.0，2B 为 6.5，长期复杂任务仍受模型大小影响。[原主表](https://arxiv.org/pdf/2612.27067v1#page=10)

![各尺寸的逐阶段训练对照](assets/molmo-ablation.png)

原文 Table 7，PDF 第 11 页。4B 第二阶段 SFT→RL 在 Online-Mind2Web 为 52.6→60.3，Odysseys Perfect 为 19.3→30.5；2B 的 DeepShop 43.8→40.9，表明不是每个尺寸和任务都提升。9B 行的 DeepShop 51.3→65.8。Table 5 还报告 DeepShop 结束时给答案的比例 64.7→84.2，回退增多和任务成功是不同观测。真实网站内容、登录状态和判分器会变化，复现先固定自然搜索任务集、评估截图与独立判分器，再看重复、完成和正确率。作者已公开代码、权重和部分数据，实际在线训练仍依赖独立服务。[逐阶段原表](https://arxiv.org/pdf/2612.27067v1#page=11) · [行为原表](https://arxiv.org/pdf/2612.27067v1#page=9)

<a name="paper-epd"></a>

## 2. EPD｜按学生可执行性修正特权教师的逐步目标

[首发与论文](https://arxiv.org/abs/2612.28253) · [原文 v1](https://arxiv.org/pdf/2612.28253v1) · [作者代码](https://github.com/shipinboluo/EPD)

### 老师知道去哪，学生得能读懂到达后的画面

整张切片只能从低倍概览依次缩放至细区域。教师训练时可访问病灶标注，学生看逐步读出的图块；指导往某个小区域的动作即使正确，学生如果分辨不出要素或后续读图预算用尽，也未必能完成报告。作者在 CAMELYON16、17 研究数据上用 Qwen3-VL-8B，在五层图像金字塔里分导航 N、视野回答 F、整片报告 R。S0 训练读图器，S1 对脚本导航做行为克隆，S2 在学生自己采样的状态上蒸馏。所有比较共享起始探查：低倍筛查每个组织区域再强制读 16 处，低倍预读另计，实验读图预算为 64 个新视野。训练可用病灶标注，推理分支只获取观测和共享预读结果。

![可执行特权蒸馏的导航分支、KL 预算与三层目标](assets/epd-method.png)

原文 Figure 2，PDF 第 3 页。左上是逐步读图区别，右上复制环境试航，左下给不同导航步分预算，右下将同一方法用于视野作答与报告。图里的病灶框是训练特权条件。[原图页](https://arxiv.org/pdf/2612.28253v1#page=3)

### 执行差距、KL 投影和分配推导

设 $`s_t`$ 为学生第 $`t`$ 步已观察状态，$`Q^\pi(s_t,a)`$ 为做动作 $`a`$ 后由学生策略 $`\pi`$ 自行读完的期望回报。教师 $`m_t`$ 给动作分布。执行差距是 $`\Delta_{\mathrm{exec}}=\max_a Q^\pi(s_t,a)-\mathbb E_{a\sim m_t}Q^\pi(s_t,a)`$。它测的是学生继续做时相对最佳动作的损失。作者只验有限候选，包含教师前二、学生已执行与最高概率动作、规划器推荐，最多五个。对每个候选复制环境，执行后让学生贪心多读四个格并报告。回报 $`r_c`$ 用真值诊断标签对数概率加半权阶段标签对数概率，阴性不含后者。以教师候选分布和 0.2 均匀混合为基准，候选优势 $`\hat A_t(c)=r_c-\mathbb E_b r`$，未验动作优势设零。

```math
q_t^*=\arg\max_{q:\,D_{\mathrm{KL}}(q\|m_t)\le\varepsilon_t}
\sum_a q(a)\hat A_t(a),\qquad
q_t^*(a)=\frac{m_t(a)\exp(\hat A_t(a)/\beta_t)}{Z_t}.
```

$`\varepsilon_t`$ 是允许离老师多远的 KL 半径，$`\beta_t`$ 是拉格朗日乘子，$`Z_t`$ 是对所有动作的归一化常数。对 $`q(a)`$ 拉格朗日式求导，得到 $`\log(q(a)/m_t(a))=\hat A_t(a)/\beta_t+\text{常数}`$；二分找乘子满足半径。若老师二选一概率为 0.8、0.2，学生后续优势为 0、1，教学例取 $`\beta_t=1`$ 后第二个动作约 0.405，KL 约 0.109。它获得更多概率，仍保留教师知识。阈值内分支优势差太小，作者直接保留教师。

令 $`g_t`$ 为分支优势最大减最小，$`E=n_v\bar\varepsilon`$ 为 $`n_v`$ 个验证导航步共享的预算。由 Pinsker，上界改进与 $`g_t\sqrt{\varepsilon_t}`$ 成比例。记 $`z_t=\sqrt{\varepsilon_t}`$，Cauchy–Schwarz 下要最大化点积且 $`\sum z_t^2\le E`$，取 $`z_t\propto g_t`$，即半径正比于 $`g_t^2`$。若两步跨度 1 和 2、总预算 0.5，不考虑上限分得 0.1 和 0.4。作者每轨迹验最多四个导航步，均预算 0.3、单步上限 1、保留原教师的跨度阈值 0.02。题中短分支估计偏差仍可能改变排序，不能把近似推导当训练收益保证。

```text
for state in student_on_policy_slide_trajectory():
    candidates = union_teacher_student_planner_actions(state)
    returns = [report_score(clone_and_continue(state, a, reads=4)) for a in candidates]
    advantage = center_candidates(returns, mixed_teacher_baseline)
    remember_target_inputs(state, advantage)
radii = allocate_navigation_budget_by_squared_span()
targets = tilt_teacher_inside_kl_ball(radii, remembered_states)
update_student_jsd_and_labeled_auxiliary_loss(targets)
```

主训练 LoRA rank 64、dropout 0，90 步，分为 45＋45，S2 每步八张切片各两条，学习率 1e-5、EMA 0.05，导航 JSD 权重 0.5，标签辅助 CE 权重 0.3，F/R 半径 0.3。一次 90 步用单卡 A800 26.7 GPU 小时，约无导航和视野投影设定的 1.73 倍。作者单卡批 16 的推理约 32 秒一片，前置共享筛查另计。

### 在同一读片环境比较，避免把研究集 AUROC 当临床结论

![CAMELYON16 与 17 的主结果](assets/epd-main.png)

原文 Table 2，PDF 第 7 页。共同初始化和读图预算下，C16 EPD 为 0.888 AUROC，反向 KL OPD 为 0.852，GRPO 为 0.817。C17 五站点 500 片 EPD 0.899，对照最高 0.866。孤立肿瘤细胞召回 0.525 对强基线 0.447，按每片一个假阳性视野计算。外部模型和同环境训练方法分组阅读。[原主表](https://arxiv.org/pdf/2612.28253v1#page=7)

![导航、视野回答与预算消融](assets/epd-ablation.png)

原文 Table 3，PDF 第 8 页。取消视野投影为 0.848，取消导航为 0.859，导航改均分 0.863，完整为 0.888。更长训练可能减少高倍查看，使小病灶检出退步。研究只在公开回顾性数据和该交互环境上验证，原始切片需另行获取。代码树有环境、训练、目标与评估，未复跑作者实验。[原消融页](https://arxiv.org/pdf/2612.28253v1#page=8)

<a name="paper-mini"></a>

## 3. WorldSeek-Embedding-Mini｜在 3/4 bit 权重网格里学检索排序

[首发与论文](https://arxiv.org/abs/2612.28382) · [原文 v1](https://arxiv.org/pdf/2612.28382v1) · [作者代码](https://github.com/WorldSeek-AI/WorldSeek-Embedding-Mini) · [公开模型](https://huggingface.co/WorldSeek-AI/WorldSeek-Embedding-Mini)

### 小模型在什么样的约束下接近大教师

图文检索要求把照片、说明文字或带图文档映射到向量空间，再找到最相似项。低比特量化会改变向量几何，先浮点训练再量化不一定保住排名。MINI 保持 EmbeddingGemma 2 的 0.44B 结构，99.7% 参数以 3/4 bit 编码，文件 196.2 MB，约为 bf16 源权重 877.6 MB 的 22%。注意这是权重体积，运行显存还包括解码、激活和缓存。学生从 3/4 bit 前向获得梯度，以 WeMM-Embedding-9B、Qwen3-VL-Embedding-8B 及浮点源模型为不同阶段教师。可以模仿样本之间谁更相似，不要求各模型的嵌入坐标或宽度一模一样。

![低比特自蒸馏、批内排序与权重合并四阶段](assets/mini-method.png)

原文 Figure 3，PDF 第 5 页。先适应网格、再从缓存的教师学习，随后加在线数据扩域，最后对两个检查点的浮点主权重做均值，再映射回同一量化格式。黄色分数使用去重后的测试协议。[原流程图](https://arxiv.org/pdf/2612.28382v1#page=5)

### QAT、成对分布 KL 与算例

设 $`\theta`$ 是 FP32 主权重，$`Q_b(\theta)`$ 是量化到部署网格的权重，$`b`$ 由参数组决定。注意力等用 4 bit，部分前馈与 token 嵌入用 3 bit，按组保留尺度，阶段间配置略有变化。训练前向用 $`Q_b(\theta)`$，反向通过直通估计让梯度近似流回 $`\theta`$。离散前向适应舍入误差，反向梯度只是近似。最终模型用 $`Q_b((\theta_1+\theta_2)/2)`$，$`\theta_1,\theta_2`$ 分别为阶段 1 和阶段 2 检查点，不能直接平均整数编码。

令 $`u_i,v_j`$ 是归一化查询及候选嵌入，$`S_{ij}=u_i^\top v_j/\tau_S`$ 是学生相似度 logit，$`T^m`$ 是教师 $`m`$ 自己的相似度矩阵。$`P_i`$ 表示正样本集合，$`E_i`$ 表示从分母移除的冲突负例。定义 $`\sigma_r`$ 为逐行 softmax。学生一方面以匹配数据训练 NCE，另一方面以教师的整行排序分布为目标。第一阶段的双向公式可写为

```math
\begin{aligned}
\mathrm{NCE}(S)&=-\frac1B\sum_i\log
\frac{\sum_{j\in P_i}\exp S_{ij}}{\sum_{j\notin E_i}\exp S_{ij}},\\
L_{\mathrm{rel}}&=\tfrac12\sum_m w_m
\left[D_{\mathrm{KL}}(\sigma_r(T^m)\|\sigma_r(S_c))
+D_{\mathrm{KL}}(\sigma_r((T^m)^\top)\|\sigma_r(S_c^\top))\right].
\end{aligned}
```

$`B`$ 为批大小，$`S_c`$ 对应持有缓存教师表示的子批，$`w_m`$ 为教师权重。交替对查询和候选方向做对称 NCE，组成 $`L_{\mathrm{con}}`$；主损失是 $`0.5L_{\mathrm{con}}+0.5L_{\mathrm{rel}}`$。在多教师排序 KL 中，权重依据教师批内准确率计算，最后约 0.40、0.26、0.34；全体教师都给负例不低于标注正例的候选可移出分母。教学例：教师给同查询两候选概率 $`(0.8,0.2)`$，学生 $`(0.6,0.4)`$，KL 为 $`0.8\log(0.8/0.6)+0.2\log(0.2/0.4)\simeq0.092`$。梯度会提高第一候选 logit，并给第二候选保留非零概率。用教师坐标逐维 MSE 会要求两个空间先对齐，此法只需要各自能计算候选相似度。

```text
masters = init_fp32_from_embeddinggemma()
for batch in stage_schedule:
    student_similarity = encode_with_quantized_forward(masters, batch)
    sources = cached_or_online_teacher_similarities(batch)
    loss = symmetric_contrastive(batch, student_similarity)
    loss += weighted_row_and_column_kl(student_similarity, sources)
    straight_through_update(masters, loss)
packed = quantize_and_pack(mean(stage1_masters, stage2_masters))
```

0a 自蒸馏 2,400×32，前 800 步渐进量化。0b 12,000 步中按内部验证选择第 4,000 步、batch 160，0c 三教师暖身 512×64。阶段 1 为 2,048×64，样本约 5.8 万个不同图文或文档对，部分有缓存打分。阶段 2 先续训 1,280 步再进行 25,000×128，98 个来源、约 320 万行，教师在线打分。AdamW，主要阶段学习率 1e-5。训练视觉 token 大多 120–140，文档可 280，评测用 280。全轮训练壁钟与卡时未核验，模型卡可用于复现推理。

### 同名源模型两套分数必须分开

![36 个图像检索任务的主结果](assets/mini-main.png)

原文 Table 4，PDF 第 8 页。MINI 60.8 Hit@1，相对已发表的 EmbeddingGemma 2 57.3 提高 3.5 点；对作者自己的相同框架重跑 52.8 提高 8.0 点，作者没有复现源论文 57.3。主增益源于训练包含的 20 类任务，训练外 16 类约低 1 点。MMTEB 的 131 个文本任务 57.8，较匹配来源低 2.7 点。作者对 MINI 自己训练数据剔除可识别的泄漏查询，不能验证各教师看过的全部数据。[原主表](https://arxiv.org/pdf/2612.28382v1#page=8) · [文本原表](https://arxiv.org/pdf/2612.28382v1#page=9)

![阶段 1 同预算控制和比特宽度扫参](assets/mini-ablation.png)

原文 Tables 10–11，PDF 第 14 页。读左边同初始化的是否学排序与替换训练目标，也看右边从同一主权重换成不同存储网格时的效果；后者部分格式没有重新训练。第 13 页同 0b 对照去教师仅 53.9，而两教师 60.7，最大进步已发生在 0b，不能全部归给最后权重合并。作者公开了权重、部署实现和导出脚本，完整训练流水线与内部开发数据未核验。复现应固定查询模板、候选池、视觉 token 和相同去重条件。[原消融页](https://arxiv.org/pdf/2612.28382v1#page=14) · [原阶段对照](https://arxiv.org/pdf/2612.28382v1#page=13)

<a name="paper-awd"></a>

## 4. AWD｜弱对应时软降对比损失，保留教师关系蒸馏

[首发与论文](https://arxiv.org/abs/2612.28714) · [原文 v1](https://arxiv.org/pdf/2612.28714v1)

### 同一对数据可以同时有好监督和坏监督

一张猫坐在绿色沙发上的照片配文「我周末最喜欢的一角」，图和句子有关系但未细说猫的位置。把该配对强当唯一正样本会增加噪声。冻结教师仍能提供猫、沙发、颜色的图像特征和跨图候选关系。AWD 的做法是保留样本，按教师余弦，只调整直接相信数据集一对一配对的损失。用 CC12M 和 DataComp-M 两种噪声环境测试，并对照已有 I-ACID、H-ACID 的选样方式。此篇学生为从零训练的小双编码器，适合借鉴目标设计，规模和训练成本不同于对话 VLM 的 LoRA。

![弱匹配例子、语料分数与加入 AWD 的收益示意](assets/awd-method.png)

原文 Figure 1，PDF 第 2 页。左侧图片例子说明配文可能仅弱相关，右侧按语料和蒸馏协议对比零样本分类。柱高的差值依赖教师与学生设定，详细检索分数看 Table 1。[原图页](https://arxiv.org/pdf/2612.28714v1#page=2)

### 用稳健中心和尺度把余弦改成损失权重

设教师图、文归一化嵌入 $`v_i^T,t_i^T`$，相似度 $`s_i=(v_i^T)^\top t_i^T`$。$`\mu`$ 为余弦中位数，$`Q=(q_{75}-q_{25})/2`$ 为半四分位距。$`\alpha`$ 控制门的斜率，$`\sigma`$ 为 sigmoid：

```math
w_i=2\sigma\left(\alpha\frac{s_i-\mu}{Q}\right),\qquad
L=\frac1B\sum_i\left[
w_i(\ell_{\mathrm{CLIP},i}+\lambda_I\ell_{\mathrm{ICL},i})
+\lambda_C\ell_{\mathrm{CRD},i}+\lambda_F\ell_{\mathrm{FD},i}\right].
```

$`B`$ 是样本数，$`\ell_{\mathrm{CLIP}}`$ 以数据给的配对为正例，对图到文和文到图做交叉熵。$`\ell_{\mathrm{ICL}}`$ 改为学生图配教师文、学生文配教师图，仍依赖标签正对，因此两项都乘 $`w_i`$。$`\ell_{\mathrm{CRD}}`$ 让学生对齐冻结教师的批内相似度 softmax，$`\ell_{\mathrm{FD}}`$ 匹配同模态特征，后两项不随配对降权。$`\lambda_I,\lambda_C,\lambda_F`$ 是原各分支权重，实测 1、1、8。校准以当前批的中位数和半四分位距做 0.99 EMA，逐语料自动调整。若 $`s=\mu`$，权重 1；若 $`\alpha=1,s=\mu\pm Q`$，为约 0.538 和 1.462。如果不可靠的正配对损失是 2、关系损失是 1，则弱图的有效合计由 3 变成约 2.076，关系监督仍然为 1。全批分数不对称时均权不必恰为 1；退化尺度为零的防护应在实现测试中确认。

```text
for images, captions in data:
    teacher_vectors = frozen_teacher(images, captions)
    center, scale = ema_of_median_and_quartiles(teacher_vectors.pair_cosine)
    gate = 2 * sigmoid((teacher_vectors.pair_cosine - center) / scale)
    positive_losses = clip_pair_loss() + cross_teacher_pair_loss()
    teacher_losses = relation_kl() + 8 * feature_matching()
    update(mean(gate * positive_losses + teacher_losses))
```

CLIP-KD 用 ViT-B/16 学生、PE-Core-G14-448 教师，TIPSv2 用 ViT-B/14 学生、TIPSv2-g/14 视觉教师，文本教师用于给门打分。主跑 50k 步、分析 20k，64 张 H100、global batch 16,384、224×224、AdamW 峰值学习率 5e-4、weight decay 0.2。CLIP-KD 重用教师表示，每步测得约 1% 开销；TIPSv2 额外调用文本教师，约 5.5%–6.2%。这些是相对每步成本，不代表低算力全训练。

### 两套语料和噪声梯度的结果

![AWD 与 CLIP-KD、ACID 抽样的匹配主对照](assets/awd-main.png)

原文 Table 1，PDF 第 7 页。先按训练语料和分支分组。固定 CLIP-KD 后，CC12M 所列指标平均 +3.5 点，ImageNet-1k 零样本 +3.9；DataComp-M 平均 +1.1，ImageNet-1k +1.6。结合 ACID 仍有增益。数据选择和每样本所承担的监督作用可以同时改变。[原主表](https://arxiv.org/pdf/2612.28714v1#page=7)

![只改硬配对信号的消融、噪声比例与门斜率曲线](assets/awd-ablation.png)

原文 Table 4 与 Figures 2–3，PDF 第 9 页。只重权 CLIP 平均 +2.1，CLIP＋ICL +2.6，全部重权 +1.4。噪声比例约 75% 时双方总体得分下降但相对有收益，全部为低分样本时仅约 +0.1。右图的平坦区说明 $`\alpha`$ 不必调得很窄，不能从该图推出任意语料门控都有效。教师余弦可能偏向常见对象或长配文，弱对应也可能包含罕见概念。公开代码和权重尚未独立核验，复现应按语料验证分数校准并同时测过滤、全损失重权和选择性重权。[原消融页](https://arxiv.org/pdf/2612.28714v1#page=9)

<a name="paper-lam"></a>

## 5. LAM-MathDiag｜先锚定手写错因，再给教育反馈奖励

[首发与论文](https://arxiv.org/abs/2612.28730) · [原文 v1](https://arxiv.org/pdf/2612.28730v1) · [作者项目和样例](https://ai-for-edu.github.io/LAM-MathDiag/) · [公开模型记录](https://huggingface.co/easylearning/LAM-MathDiag)

### 诊断任务的难点是读学生实际写了什么

学生把 $`2(x+3)`$ 写成 $`2x+3`$，需要定位原式和结果的对应一行，指出乘数没有分配到常数，并给更正与自查建议。若草稿看不清，应把原因作为待验证假设。作者用 Qwen3.8-27B 训练输出五字段：作答状态、可见证据、错因、修正、面向学生的解释。冻结视觉塔和对齐层，语言线性层挂 LoRA。SFT 样本合并题目、答案、手写图和独立事实审计，按有效采用、事实成立但重写、证据冲突或缺失则留出三路处理。SFT 只监督助手回答 token，优化正确输出的负对数概率。纸笔 MathTrace 有 1,419 份 K–12 提交，主要是评估数据，不能与 SFT 训练样本数混写。

PRECDU 评估将诊断拆成六维、18 项，每项 0–4，对高分设证据和数学验证门。强化学习还用域内可核验提示训练分项。在训练后期，对仍失败的错误定位、原错验证、迁移预防样本做离线修复。局部图取证与符号程序验证提交式、修正式和普适等式，再生成错误例与正确对照，和真实案例按比例混合。这一步把验证好的轨迹回灌到权重，部署应只看输入图文和模型输出。

![HG-PRECDU-GRPO 的提示课程、局部核验和更新路径](assets/lam-method.png)

原文 Figure 6，PDF 第 14 页。左侧看提示比例如何递减，中间看格式、引文、事实核验，右侧看标准化优势怎样被证据门限幅，底部是剥掉提示后的训练重放。[原训练图](https://arxiv.org/pdf/2612.28730v1#page=14)

### 分项标准化与证据门

每题采六条，四回合无提示条数为 4、4、5、6，其余给予脚手架。符号检查给 JSON 格式、语言、思考预算和引用重叠分，冻结 rubric 评估器给 $`C,D,E,R2,R3`$ 若干通道及事实门。令 $`r_{i,d}`$ 为轨迹 $`i`$ 在通道 $`d`$ 的分数，$`\mu_d,\sigma_d`$ 为同组六条的均值和标准差，$`\epsilon`$ 防止除零。$`g_i=1`$ 表示 JSON 正确且诊断状态与核过的事实一致。教学通道集合 $`\mathcal C_{\mathrm{ped}}=\{D,E,R2,R3\}`$。门失败时将这些通道的正优势截零，负优势保留；其余通道仍按常规优势。设 $`\bar r_d^{(k)}`$ 为第 $`k`$ 轮纯无提示样本均分，$`w_{d,0}`$ 是原通道权重，权重与落后程度的幂成正比：

```math
z_{i,d}=\frac{r_{i,d}-\mu_d}{\sigma_d+\epsilon},
\qquad
w_d^{(k)}\propto w_{d,0}(1-\bar r_d^{(k)}+\delta)^\gamma,
\qquad
A_i=\sum_d w_d^{(k)}\tilde z_{i,d}-\lambda(1-g_i).
```

$`\delta`$ 是平滑下限，$`\gamma`$ 控制补短板强度，$`\tilde z`$ 为门处理后的优势。归一化 $`w`$ 让总权重为 1，$`\lambda`$ 惩罚失败。例子：解释通道优势 1.2、权重 0.3，事实门成功可贡献 0.36；失败贡献变 0，再扣事实惩罚。若解释本来 −0.4，仍贡献 −0.12。这防止讲得流畅盖过答非所问。所有通道方差接近零则跳过。

指导轨迹训练时去掉提示，在统一输入下重算新旧策略概率。只保留达到门要求、正优势过阈值的指导轨迹并折扣它们。设 $`\rho_{it}`$ 是新旧策略 token 概率比，$`u_{it}=\log(\pi_{\mathrm{ref}}/\pi_\theta)`$ 为该 token 的参考相对新策略对数比。用非对称裁剪 DAPO 的负收益，加上 $`\beta(\exp u_{it}-u_{it}-1)`$ 的参考 KL 估计。$`\beta`$ 控制约束，参考从 SFT 冻结得来。加提示生成、去提示训练使收集分布与训练分布有差；因此伪代码要保留是否指导、过滤与折扣字段。

```text
model = sft_assistant_only(audit_adopt_rewrite_and_holdout(training_work))
for unguided in [4, 4, 5, 6]:
    group = sample_six_with_annealed_hints(model, unguided)
    channel_rewards, fact_gate = verify_locally(group, evidence_facts)
    advantage = standardized_gated_deficit_weighting(channel_rewards, fact_gate)
    replay = strip_hints_filter_and_discount(group, advantage)
    update_with_asymmetric_clipped_objective(replay, frozen_sft_reference)
consolidate_verified_repairs_and_contrastive_cases()
```

原文报告一轮证据 SFT、四回合 RL 共 233 次 DAPO 更新；未核验足够的硬件和总卡时信息，不能从更新数反推出成本。Stage 3 的独立工具修复和符号校验成本也应另算。

### 评分器复核、形成过程与局限

![六套数学诊断基准与双判分平均](assets/lam-main.png)

原文 Table 2，PDF 第 9 页。8,718 题，使用 GLM-5.3-Flash 和 DeepSeek-V4.1-Flash 双判分，基础 Qwen3.8-27B 50.4，Omni-Edu-27B 50.8，LAM 72.8，Claude-Fable-5.1 73.5。DrawEduMath 63.0、MathTrace 81.1。模型同属 27B 的差异不代表单一训练环节的因果效果。作者复核 1,230 项的判分结果，两个裁判均同意的批准率指标不能解释为模型给学生的诊断正确率。[原主表](https://arxiv.org/pdf/2612.28730v1#page=9) · [判分审核原图](https://arxiv.org/pdf/2612.28730v1#page=11)

![撤除提示时奖励、事实门和截断的变化](assets/lam-ablation.png)

原文 Figure 9，PDF 第 17 页。左图为各训练回合的纯无提示通道分数，中图看事实门通过率和截断率，右图看参考 KL 与裁剪。作者报告门通过率至 72.8%、截断 30.8%→15.9%。这是课程内训练轨迹，非独立的有门/无门对照。未核验全训练流水线，公开作者站有案例与模型记录。复现可将图中文字识别、错起点、符号改正分项评估，特别单列图像不全、歧义与原错并非唯一的样本。[原过程图](https://arxiv.org/pdf/2612.28730v1#page=17)

## 按问题选精读

- 网页模型能否用在线奖励学会回退与完成？[MolmoWeb2](#paper-molmo)
- 教师拥有学生看不见的证据怎么办？[EPD](#paper-epd)
- 小检索模型怎样用低比特训练保留排名？[WorldSeek MINI](#paper-mini)
- 图文弱配对应该删掉，还是只降某项损失？[AWD](#paper-awd)
- 手写作业诊断怎样防止解释脱离证据？[LAM-MathDiag](#paper-lam)

## 入门资料

- 组相对优势、裁剪和参考策略，可与此次网页 RL 及数学诊断对读。[Hugging Face GRPO 文档](https://huggingface.co/docs/trl/grpo_trainer)
- 教师学生的 KL 方向，以及为什么可在学生轨迹上取监督。[On-Policy Distillation 原论文](https://arxiv.org/abs/2306.13649)
- 从浮点权重、舍入到 QAT，理解部署和训练前向的一致性。[PyTorch Quantization-Aware Training 官方博客](https://pytorch.org/blog/quantization-aware-training/)
- 从双编码器相似度开始，区分硬配对和冻结教师监督。[OpenAI CLIP 官方博客](https://openai.com/index/clip/)
- 网页任务的训练细节与公开资源可对照作者解读。[Ai2 MolmoWeb2 作者博客](https://allenai.org/blog/molmoweb2)

[检索与代码核验](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-21/manifest.json) · [原图及页码](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-21/assets/SOURCES.md) · [PDF 验证记录](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-21/assets/QA.md)
