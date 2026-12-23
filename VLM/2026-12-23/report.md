# VLM 训练与后训练论文精读 · 2026-12-23

检索窗口为 2026-11-23 至 2026-12-23（北京时间），本期收录 5 篇，论文日期按 arXiv v1 公开记录。云端日程仍暂停，本期经本机补位。

## 论文速读

### 1. EvidenceWeave · 怎么确认搜索训练题真的要看图？

一道题可能用三张图拼出来，却能靠搜索网页文字直接答对。作者先拆出一条条有证据支持的小问，测试拿走前提或在线视觉工具后还能否回答。接着从最终问题倒着拼依赖，把中间答案改写成描述，避免在题面直接泄露。最后只留下答案正确且确实调用视觉工具的教师轨迹，用它们监督训练 27B 搜索模型。适合想看多模态搜索训练数据怎么造的人。[读精读](#paper-evidence)

### 2. NodeSnap · 先指位置，再判断网页里该点哪个元素

点击「提交」时，坐标可能同时落在按钮、表单和整块容器里。作者先让冻结的 3B 模型在截图上给一个大概位置。再为每个候选元素做一个向量，里面合并该处像素、元素文本、框大小及与指向点的距离。模型一次读完这些向量，小型打分头再从中做选择。整个方案只训练约 650 万个新参数，适合看如何把视觉定位与网页结构结合。[读精读](#paper-node)

### 3. Skill-π · 从已做对的题里提炼能反复使用的解题方法

模型先把一批相似的成功解答整理成通用技能。遇到靠自己还答不出的问题时，它先找几条相关技能，选两条各自试答多次。训练分别奖励「选的技能是否合适」和「在相同技能下这次是否用对」。新提出的方法要有多题支持，而且日后真的帮其他题解对，才得到奖励。适合想理解如何从自生成轨迹积累跨题能力的人。[读精读](#paper-skill)

### 4. GEAR · 让视觉 Agent 学会写可检验的过程评分规则

只奖励任务完成，Agent 很难知道是哪一步走错。作者让同一个 3B 模型轮流担任执行者和规则编写者，再用一个冻结的检查模型判断每条规则是否被满足。某条规则只有在多次尝试里和环境真实反馈相关，才会用来给中间动作加分。相关性长期走弱时，会把加分减回零。适合看多轮强化学习的过程奖励怎么做筛选和退场。[读精读](#paper-gear)

### 5. 空间提示敏感性 · 做对更多题以后，模型会更容易信错提示吗？

研究比较 2B 和 500M 模型在后训练前后的表现。同一张图和同一道题，分别不给提示、给正确提示或给反向提示，再把两个选项交换顺序。作者同时看模型在没提示时答得怎样、错提示会拉低多少分，以及训练后的变化是否只是偏爱选项一。两种小模型在不同数据上有不同结果。[读精读](#paper-spatial)

## 技术精读

<a name="paper-evidence"></a>

### 1. EvidenceWeave · 多模态搜索题的构造证据与求解证据

arXiv v1 公开记录为 2026-12-21。全参数学生是 Qwen3.5-27B，教师轨迹由 Qwen3.7-Plus 合成。收录这篇 27B 论文是因为它直接研究多模态搜索后训练的数据质量。 [论文](https://arxiv.org/abs/2612.34262v1) · [原文 PDF](https://arxiv.org/pdf/2612.34262v1)

#### 从原子证据到可训练任务

![EvidenceWeave 证据资格、依赖组合和提问流程](assets/ev-method.png)

图源为 Figure 2，第 5 页。图从左到右分别检查证据是否支持答案、选定谁是下游前提，再把中间实体的名字改写为定义它的条件。判断「需要像素」「需要在线访问」「需要知道上一步」时，要分别做干预。 [原图](https://arxiv.org/pdf/2612.34262v1#page=5)

任务写为 $`T=(q,a,\Omega)`$，即题目和输入媒体、参考答案、工具环境。访问档位 $`\lambda_0,\lambda_t,\lambda_m`$ 分别表示无工具、增加文字检索、再增加在线视觉检索与检查。题面自带的图三档都保留。第 $`i`$ 个原子问答用对象集合 $`U_i`$ 作输入，以 $`v_i`$ 为目标对象、$`a_i=\mathrm{val}(v_i)`$ 为答案。$`I_i`$ 是条件和值绑定，$`\varepsilon_i`$ 是源证据。$`I_i\cup\{q_i,\varepsilon_i\}\vdash_{\lambda_i}a_i`$ 表示在有限访问级别下这组信息足以答题。对用于**解释**原证据的前提 $`u`$，保持证据和其他约束不变，删除该前提和值描述后，理想情况是 $`I_i^{-u}\cup\{q_i^{-u},\varepsilon_i\}\nvdash_{\lambda_i}a_i`$。定位证据用的前提另查，因为把已定位的来源交给模型，会预先完成本应由该前提承担的搜索。

选出原子问题集合 $`L`$，若上游 $`j`$ 的目标对象 $`v_j`$ 是下游 $`i`$ 的输入，则建边 $`j\to i`$。论文要求每个非公开输入有唯一生产者，且图无环、只有一个终点 $`i^\star`$。描述 $`Q_i`$ 包含尚未公开的对象变量。按拓扑次序作如下替换（原文 Eq. 2）

```math
R_L(i)=Q_i[z_{v_j}\leftarrow R_L(j)]_{j\in\mathrm{pred}_L(i)},
\qquad Z_L=R_L(i^\star).
```

$`\mathrm{pred}_L(i)`$ 为前驱集合，$`R_L`$ 是逐步展开的描述，$`Z_L`$ 是最终的查询意图。无前驱时直接用 $`Q_i`$。图无环保证每次替换都向已知输入靠近，有限步终止。依赖对象身份合并，不能只按答案字符串合并同名实体。合成后再跑无工具与文本检索探针，识别来自写法和外部来源的捷径。查询难度由底座的可解率操作化，取决于模型、搜索和预算。

**举例（本文构造）。** 截面图编号 14 指工作室 F，另一张轴测图把该工作室标为 6。如果题面直接说工作室 F，截面图就可跳过。用「截面图编号 14 指向的工作室」定义它，才保留第一步。若网页文字已列有 14→F→6，仍不具备在线视觉必要性。用假想模型做 4 次无工具试答，只要其中一次答案就是 6，该题就不能进入论文的无工具筛后集合。

#### 训练目标、数据与成本

正确且调用视觉工具的 Qwen3.7-Plus 轨迹组成监督文本，未使用在线 RL。把教师轨迹记作 $`\tau`$、教师输出位置记为 $`M(\tau)`$，标准 SFT 可以理解为最小化 $`-\sum_{t\in M(\tau)}\log\pi_\theta(\tau_t\mid q,\tau_{\lt t})`$。此式是本文对预期监督位的教学说明，具体输出 mask 以实现为准。工具调用是经过校验的训练样本的一部分，工具调用次数本身没有被当作标量 RL 奖励。

```text
facts = qualify_source_support_and_access(retrieved_records)
relations = check_interpretive_and_retrieval_premises(facts)
dag = grow_backward_from_one_terminal(relations)
query = rewrite_intermediate_values_as_defining_relations(dag)
if any_correct(no_tool_samples(backbone, query, n=4)):
    discard(query)
else:
    log_difficulty(full_react_samples(backbone, query, n=8))
    retain_teacher_solutions(answer_correct=True, visual_tool_used=True)
fine_tune_student_on_retained_trajectories()
```

略超 10,000 条问题、约 19,000 条教师轨迹，按题 90/10 切分。全 27B 和视觉编码器参与训练，BF16，256k 上限，AdamW 1e-6，global batch 128，3 epochs、405 步。报告 64 workers、序列并行 8、数据并行 8。没有把它换算为未报告的训练卡时。约 3.4 万美元属于数据构造到教师合成，同一总额约合每题 3.2 美元或每轨迹 1.8 美元，二者不可相加，也不含训练与评测。 [附录 E](https://arxiv.org/pdf/2612.34262v1#page=20)

#### 实验怎么看

![EvidenceWeave 搜索基准与底座对照](assets/ev-main.png)

图源为 Table 1，第 9 页。五个深度搜索任务平均从 39.4% 到 46.4%，四个事实搜索任务从 78.5% 到 79.1%。还要看单独的 MMSearch 79.3%→78.0%。统一评测运行有共同工具和预算，每题四次采样，表中带标记的外部结果沿用各自论文的评估设置。数据质量测试的无工具命中率为 4.7%，是问题难度诊断，不能与测试准确率直接相减。 [原表](https://arxiv.org/pdf/2612.34262v1#page=9) · [无工具探针](https://arxiv.org/pdf/2612.34262v1#page=8)

![EvidenceWeave 同底座语料比较与前提资格消融](assets/ev-ablation.png)

图源为 Table 5，第 22 页。具体比较只取四个任务，固定底座、教师和训练，公开语料 388M–994M tokens 对底座平均 -0.5 至 +2.9 点，EvidenceWeave 335M tokens 为 +7.2 点。无前提资格的缩小规模变体为 +3.9 点。样本预算不同，仅支持方向性证据。复现可先固定检索快照、生成预算和裁判，比较删前提与删访问两种干预，避免把「当前搜索没搜到」解释成绝对不可解。作者项目可访问，作者 README 显示代码和语料仍在机构开源审核，当前可查项目文档和素材。 [原表](https://arxiv.org/pdf/2612.34262v1#page=22) · [作者项目](https://github.com/Academic-Hammer/EvidenceWeave) · [MMSearch-R1 论文](https://aclanthology.org/2026.acl-long.114/) · [MMSearch-R1 代码与作者博客入口](https://github.com/EvolvingLMMs-Lab/multimodal-search-r1)

<a name="paper-node"></a>

### 2. NodeSnap · 用连续指向辅助小模型选网页节点

arXiv v1 公开记录为 2026-12-16。冻结 Holo1.5-3B（GUI 专用）或 Qwen2.5-VL-3B-Instruct，仅训练候选特征投影和评分头。 [论文](https://arxiv.org/abs/2612.32392v1) · [原文 PDF](https://arxiv.org/pdf/2612.32392v1) · [代码](https://github.com/FixIA-Open-Research/NodeSnap)

#### 两段式定位、元素表示与概率目标

![NodeSnap 从空间指向到元素分数](assets/node-method.png)

图源为 Figure 1，第 2 页。上半是干净截图、初始指向和重叠候选框。下半把图像区域、元素文字、几何及指向先验投到各节点向量，随任务历史交给冻结解码器。该步一次给每个候选的分数，没有额外为每个候选生成一段文本。 [原图](https://arxiv.org/pdf/2612.32392v1#page=2)

设 $`b_i`$ 是第 $`i`$ 个候选框，$`V_{rc}`$ 是截图特征网格行 $`r`$、列 $`c`$ 的向量，$`A_{irc}`$ 为候选框与该网格单元交面积。区域特征 $`v_i=\sum_{r,c}A_{irc}V_{rc}/\sum_{r,c}A_{irc}`$ 是对重叠部分加权平均。另把候选的 DOM 文本（最多 48 token）送进冻结解码器均值池化，框本身编码八个归一化几何数。指向坐标 $`p`$ 提供四个数：像素距离除以视口对角、是否包含、包含框按面积从小到大排的 $`1-k/m`$（$`k`$ 从 0 数，$`m`$ 为包含框数）、相对最大候选面积。无效坐标则四项置零。四部分拼接，经 MLP 与 LayerNorm 变为 2,048 维，向量常模按底座词嵌入平均范数缩放。

解码器在候选位置输出 $`h_i`$，分数 $`y_i=w^\top h_i+w_0`$，$`w,w_0`$ 为可训练评分权重和偏置。合格节点集合为 $`\mathcal T`$，候选共有 $`N`$ 个。原文 Eq. 2 可改写为

```math
\mathcal L=-\log\sum_{i\in\mathcal T}\frac{\exp y_i}{\sum_{j=1}^{N}\exp y_j}
=\log\sum_{j=1}^{N}\exp y_j-\log\sum_{i\in\mathcal T}\exp y_i.
```

第二式由公共分母提出后拆对数得到。梯度是所有候选的 softmax 权重，减去仅在合格集合归一化的权重。因此允许多个合格节点间自由分配概率质量。**手算。** 若三个框的概率为 0.5、0.3、0.2，第二和第三都合法，则交叉熵 $`-\log(0.3+0.2)\approx0.693`$。若强行只把第三当唯一目标，则变成 1.609。位置只是一个可被其他证据推翻的软信号。

```text
point = frozen_vlm(clean_screenshot, goal, action_history)
grid = frozen_vision_encoder(clean_screenshot)
for candidate in page_candidates:
    pixel_features = pool_pixels(grid, candidate.box)
    features = concatenate(pixel_features, encode_text_box_and_point_prior(candidate, point))
    element_tokens.append(trainable_projection(features))
hidden = frozen_decoder(goal, action_history, sort_in_reading_order(element_tokens))
scores = trainable_linear_head(hidden.element_positions)
train_on_probability_mass_of_valid_elements(scores)
```

训练/验证分别为 55 个网站 3,744 屏、18 个网站 1,358 屏。默认完整模型约 6.5M 训练参数，12 epochs、MLP 宽 1,024。Lite 约 3.2M、6 epochs、宽 512。AdamW 1e-3、weight decay 0.01、10% warmup，4×2 屏累积，单张 12 GB Titan V。论文未给完整卡时。第一阶段由同一个固定坐标提示对齐训练和对照。 [实现与复现](https://arxiv.org/pdf/2612.32392v1#page=20)

#### 三组泛化测试与可复现边界

![NodeSnap 对比纯指向及无指向先验](assets/node-main.png)

图源为 Table 3，第 14 页。表中按跨任务、跨网站、跨领域排列。括号统计各 seed 的配对显著性。Holo1.5-3B 在跨领域由 28.3% 到 36.4%，原表用未四舍五入数算提升 8.0 点。跨任务 25.7%→39.9%，跨网站 24.2%→31.0%。通用 Qwen 在跨网站 +2.2 点，低于该划分分辨阈值，证据不足以称显著。 [原表](https://arxiv.org/pdf/2612.32392v1#page=14)

![NodeSnap 先验、容量与 LoRA 消融](assets/node-ablation.png)

图源为 Figure 4，第 15 页。同一底座上更大 MLP、延长训练和 LoRA 的对照，有助于区分容量和指向先验。扩大无先验模型没有取得完整方法可比的增益。额外选择阶段相对纯指向增加 85% 解码 token，并多一次视觉处理。静态单步元素准确率也不能推成动态网页端到端成功率。重跑可先固定截图、DOM、候选顺序、坐标解析和随机种子，再检查嵌套容器是否被错误计为命中。作者仓库可读，含 nodesnap.py、reproduce.sh、结果和分析文件。已核对公开实现的区域池化、四个指向特征和投影评分头。本文未重跑作者实验。 [消融](https://arxiv.org/pdf/2612.32392v1#page=15) · [计算开销](https://arxiv.org/pdf/2612.32392v1#page=18) · [Holo 权重](https://huggingface.co/FixIA/NodeSnap-Holo1.5-3B) · [DOM 标准](https://dom.spec.whatwg.org/)

<a name="paper-skill"></a>

### 3. Skill-π · 把自生成轨迹变成可复用技能

arXiv v1 公开记录为 2026-12-19。受控的 SFT-only 实验用 Qwen2.5-VL-3B/7B，完整技能与策略共同训练另报 Qwen2.5-VL-7B 和 Qwen3-VL-8B。 [论文](https://arxiv.org/abs/2612.32245v1) · [原文 PDF](https://arxiv.org/pdf/2612.32245v1)

#### 技能抽象、选择与分支探索

![Skill-π 技能构造、使用与演化](assets/skill-method.png)

图源为 Figure 2，第 4 页。冷启动先从多题的成功轨迹中找共通策略。每题检索出的技能走多条分支，分支里再采多条解题轨迹。后续把确实产生新成功的候选策略放进缓冲区，等有足够独立题目支持再抽象成技能。同一个模型承担选择、用技能解题和提炼策略。 [原图](https://arxiv.org/pdf/2612.32245v1#page=4)

技能包含视觉状态 $`v_j=(\mathrm{domain}_j,\mathrm{pattern}_j,\mathrm{operation}_j)`$、描述 $`\delta_j`$、解题策略 $`\rho_j`$ 和经验效用 $`u_j`$。先取视觉状态相容的技能，从模型生成的查询向量和技能描述向量里按相似度检索 Top-$`L`$，其中编码器固定。模型选 $`K`$ 条不同技能，每条采 $`G`$ 条回答。设 $`r_{ikg}`$ 是题 $`i`$ 在第 $`k`$ 条技能的第 $`g`$ 次作答得到的验答分，$`\overline r_{ik}`$ 为该分支均值。原文 Eq. 2–3 的两级比较为

```math
\begin{aligned}
\overline r_{ik}&=\frac{1}{G}\sum_g r_{ikg},\\
A^{\mathrm{sel}}_{ik}
&=\frac{\overline r_{ik}-\mathrm{mean}_{j}(\overline r_{ij})}
{\mathrm{std}_{j}(\overline r_{ij})+\eta},\\
A^{\mathrm{util}}_{ikg}
&=\frac{r_{ikg}-\overline r_{ik}}
{\mathrm{std}_{h}(r_{ikh})+\eta}.
\end{aligned}
```

分子减去对应组的平均分，$`\eta`$ 防标准差为零。选择信号跨分支比较，使用信号只比较同一技能分支内的回答。新提案先跨题聚类，等抽出的技能被后续题复用，用 $`u_j\gets(1-\alpha)u_j+\alpha\overline r_j`$ 更新效用。$`\alpha`$ 为新证据权重，$`\overline r_j`$ 为该次复用的平均奖励。跨构造组的有效提案再按效用归一化得到演化优势，未成熟的提案不进该阶段更新。

每类优势只作用于该决策生成的 token，通过 GRPO 比率剪裁更新。比率是新旧策略在同一历史对已采样 token 的概率比，晚到反馈的分母取提案当时的生成策略。总优化目标为使用、选择和演化三项加权，减去对参考策略的 KL，附录使用选择权重 0.3、演化权重 0.5。**手算。** 两条技能各选四次作答，其中 A 对三次、B 对一次。分支平均为 0.75 和 0.25，整体均值 0.5。用总体标准差、忽略稳定项，选择优势约 +1、-1。但 B 内答对的那条仍有 $`(1-0.25)/\sqrt{0.1875}\approx1.73`$ 的使用优势。选的方法较差和这一次用对可以同时成立。

```text
skills = abstract_shared_strategies(successful_trajectories)
for question in unresolved_questions:
    matching = filter_by_visual_state(skills, question)
    available = retrieve_top_5(matching, policy_retrieval_query(question))
    branches = select_two_different_skills(available)
    scores = [verify(sample_answers(question, skill, n=8)) for skill in branches]
    update_selection_between_branch_means(scores)
    update_use_within_each_branch(scores)
    buffer_policy_proposal_when_supported(question, branches, scores)
    turn_supported_groups_into_skills_and_update_proposals_after_future_reuse()
```

#### 数据、成本和证据边界

受控 SFT-only 实验沿 VISTA 的数据划分与底座，温度 1，最多 2,048 输出 token，每题 10 rollout、三轮各 3 epochs。完整 RL 使用 Vision-SR1-Cold-9K 和 Vision-SR1-47K，冷启动全参 3 epochs、1e-5。RL LoRA rank 64、scaling 128、1e-6，8 张 A800，BF16。每题检索五条、选择两条、每条采八次。跨题组默认至少五个独立样本，题目相似度门槛 0.80。Appendix Table 8 三轮各花 63.2、60.6、58.6 GPU·小时，分别含采样、GRPO、技能操作，不含任意环境下可推广的吞吐保证。平均 rollout 从 735 降到 648 token，表内没有单独隔离技能对长度的因果作用。 [训练配置](https://arxiv.org/pdf/2612.32245v1#page=19) · [卡时表](https://arxiv.org/pdf/2612.32245v1#page=22)

![Skill-π 七基准准确率](assets/skill-main.png)

图源为 Table 2，第 8 页。Qwen2.5-VL-7B 的七基准平均 58.3%，完整 Skill-π 为 65.5%。Qwen3-VL-8B 是 70.3%→75.4%。对照 ThinkLite-VL-7B 的 62.9% 来自另一训练流程。论文的 3 倍演化效率和 2.7 倍数据效率对应 SFT-only 的同协议自提升实验，量度每轮改善和新训练轨迹产量，不能理解为同预算推理快 3 倍。 [原表](https://arxiv.org/pdf/2612.32245v1#page=8) · [受控对照](https://arxiv.org/pdf/2612.32245v1#page=7)

![Skill-π 技能功能与信用消融](assets/skill-ablation.png)

图源为 Table 4，第 9 页。平均 65.5%，去掉选择 62.9%、使用 62.3%、演化 62.7%，两个辅助信用权重归零时 63.2%。另外 Table 6 的扁平轨迹 GRPO 得到 63.6%，阶段化信用为 65.5%。复现优先做相同 16 条采样的无技能对照，也要分别报告原本会做却被错误技能带偏的比例。保留技能—题目来源关系并按来源去重，防止把记住答案当成复用技能。未独立核验作者实现、权重或博客。 [组件消融](https://arxiv.org/pdf/2612.32245v1#page=9) · [信用对照](https://arxiv.org/pdf/2612.32245v1#page=21) · [VeRL 文档入口](https://github.com/volcengine/verl) · [GRPO 入门实现](https://huggingface.co/docs/trl/main/en/grpo_trainer)

<a name="paper-gear"></a>

### 4. GEAR · 用环境检验模型写出的过程评分规则

arXiv v1 公开记录为 2026-12-19。执行者和 rubricator 共享 Qwen2.5-VL-3B 参数，靠提示区分角色。判断某条准则是否满足的 verifier 是另一个冻结的 3B 模型。 [论文](https://arxiv.org/abs/2612.32310v1) · [原文 PDF](https://arxiv.org/pdf/2612.32310v1)

#### 从单步轨迹到通过准则的奖励

![GEAR 环境、规则生成与过程监督](assets/gear-method.png)

图源为 Figure 1，第 4 页。先有求解器 rollout，环境给出轨迹结果。模型写出草案规则，冻结检查者看执行证据给满足与否。与环境一致的规则才回到单步训练，草案本身不直接当奖励。 [原图](https://arxiv.org/pdf/2612.32310v1#page=4)

每条规则 $`\rho_k=(d_k,q_k,w_k)`$ 含类型、自然语言条件和权重。四个类型是空间定位、动作合法、跨步一致、状态进展。冻结检查者对同一条规则与 $`N`$ 条轨迹给二值向量 $`\mathbf v_k`$，环境反馈 $`\mathbf z`$ 可是最终成功或回报。保留 $`\mathrm{corr}(\mathbf v_k,\mathbf z)>\alpha`$ 且两向量方差均非零的规则，$`\alpha=0.1`$。相关是 Pearson，用去均值后的向量内积除以两者范数，消除正比例尺变化。具体单步用 $`V_\phi(\rho_k,h_t,c_t,a_t,o_{t+1})`$，其中 $`h_t`$ 为历史、$`c_t`$ 推理、$`a_t`$ 动作、$`o_{t+1}`$ 执行后观测。检查者不接收用于判断对齐的环境目标 $`z`$，且不会把整条轨迹的通过值无差别复制给每一步。

令 $`\lambda(u)`$ 是第 $`u`$ 次更新使用的过程奖励幅度，$`\mathcal R_{\mathrm{valid}}`$ 为通过规则集。写成奖励（原文 Eq. 17–22）

```math
\begin{aligned}
r_t^{\mathrm{sol}}
&=r_t^{\mathrm{env}}+\lambda(u)\,
\mathrm{norm}\!\left(\sum_{\rho_k\in\mathcal R_{\mathrm{valid}}}w_k V_\phi(\rho_k,h_t,c_t,a_t,o_{t+1})\right),\\
r^{\mathrm{rub}}
&=K_{\mathrm{valid}}/K+\eta_{\mathrm{format}}\mathbf 1[\mathrm{parse}(\widehat{\mathcal R})].
\end{aligned}
```

$`\mathrm{norm}`$ 按可达最小/最大分值归一化，$`K`$ 是规则槽数，缺失无效计零。$`\eta_{\mathrm{format}}`$ 控制格式奖励。$`\lambda(u)`$ 先升到 0.2，按维度跟踪历史相关性，持续过低按衰减因子下降并可退回零。单条准则仍需在比较组内过门槛或符合附录的历史回退条件。两角色分别算 PPO 优势，参数梯度合并为 $`J=J_{\mathrm{sol}}+\omega J_{\mathrm{rub}}`$，其中 $`\omega=0.01`$。没有假设两个梯度方向一致。

**手算。** 五次推箱子里，环境成功向量是 (1,1,0,0,0)，第一条准则满足向量同样如此，相关 1。第二条始终通过，标准差为零直接不合格。某一步环境奖励为零、规则归一分 0.75、当前过程权重 0.2，则这一步拿到 0.15。若数据分布转变后这条规则已失去预测价值，保持 0.2 会继续奖励偶然相关的动作，故要监控并退场。

```text
solver, rubric_writer = two_prompts_for_one_sft_model()
verifier = freeze(distill_binary_rubric_judgments())
traces = rollout_in_environment(solver)
drafts = propose_rubrics(rubric_writer, traces, environment_feedback)
valid = check_nonconstant_pearson_alignment(drafts, verifier, traces)
solver_rewards = env_reward + scheduled_weight * grade_local_transitions(valid)
rubric_rewards = acceptance_fraction(valid) + parse_bonus(drafts)
update_shared_params_with_two_ppo_objectives(solver_rewards, rubric_rewards)
```

#### 公开结果、数据和代价

冷启动 40,000 条 Doubao-Seed-1.6-thinking 合成样本，3B 全参 SFT 五轮，32,768 token 截断、学习率 2e-5。另用 4,000 条 Gemini 2.5 Pro 标注的规则—轨迹对蒸馏检查者。正文比较合用与分用两种优化，在其报告配置里峰值合计 431.5 vs 783.2 GB、计算 29.5 vs 31.2 GPU·小时，部署骨干分别为 3B 与 6B。峰值数字不是单卡条件。完整训练各阶段的硬件型号与端到端时间没有独立核验。 [冷启动和 verifier](https://arxiv.org/pdf/2612.32310v1#page=15) · [计算口径](https://arxiv.org/pdf/2612.32310v1#page=17)

![GEAR 环境成功率与图形重建分数](assets/gear-main.png)

图源为 Table 1，第 7 页。五类环境覆盖推箱子、冰湖、导航、模拟物体操作与 SVG 重建。相同 3B 训练骨干下，GEAR 总分 0.87、VAGEN-Full 0.82、Vanilla-PPO 0.26、SFT 0.35。SVG 列用图相似度，其他用环境成功率，总分读作跨任务合成。附录四任务、三种子均分 GEAR 0.843±0.007，VAGEN-Full 0.778±0.013。不能与五任务主表混作同一协议。 [原表](https://arxiv.org/pdf/2612.32310v1#page=7) · [种子与尺寸迁移](https://arxiv.org/pdf/2612.32310v1#page=16)

![GEAR 规则冷启动、校验、演化和调度消融](assets/gear-ablation.png)

图源为 Table 2，第 8 页。导航平均完整版 0.87，去掉验证 0.78，去掉随训练演化的规则 0.76，去掉调度 0.84。固定基础环境种子，重跑随机规则、恒定规则和仅在成功集上看似相关的规则来测筛选是否稳健。对连续多组全成全败的数据应分开报告监督覆盖与最终表现。相关筛选和小模型评判的可靠性都依赖轨迹分布。未核验专用实施或作者博客。 [消融](https://arxiv.org/pdf/2612.32310v1#page=8) · [Gymnasium FrozenLake 文档](https://gymnasium.farama.org/environments/toy_text/frozen_lake/) · [PPO 基础](https://spinningup.openai.com/en/latest/algorithms/ppo.html)

<a name="paper-spatial"></a>

### 5. Spatial Context Sensitivity after RLVR · 检验训练后是否更容易受错提示影响

arXiv v1 公开记录为 2026-12-10。比较 Qwen3-VL-2B-Instruct 与 SmolVLM2-500M-Video-Instruct，后训练用 LoRA。贡献是成对行为和梯度分析。 [论文](https://arxiv.org/abs/2612.32788v1) · [原文 PDF](https://arxiv.org/pdf/2612.32788v1)

#### 变量控制、训练和分析边界

![空间提示的实验设计](assets/spatial-method.png)

图源为 Figure 1，第 2 页。第一个面板固定图片和语义问题，改变附带提示和选项次序。中间从同一初始化各跑一条 SFT、RLVR 流程。右边分别做隐藏集和诊断子集分析。梯度只在训练时原答案次序的诊断输入计算，不能据此宣称排序翻转后都有相同机制。 [原图](https://arxiv.org/pdf/2612.32788v1#page=2)

从 SAT 静态题选深度与相对距离二选一题，1,024/128/256 分作训练、开发、测试，按感知哈希汉明距离不超过 4 的近重复图组切分。外部 CV-Bench 用 1,200 个 3D 题。条件 $`C_0,C_+,C_-`$ 分别是不提示、正确关系、反向关系。训练按 25/60/15% 抽样，选项次序均匀反转。两方法从同一指令底座各训练 4,096 个 prompt、8 个/步、共 512 步，语言注意力 Q/K/V/O 上 LoRA rank 16、scaling 32、dropout 0.05。SFT 在输出 token 做 CE，学习率 1e-4。RLVR 用严格解析的二值对错奖励、8 采样/题、温度 1、AdamW 5e-6、KL 0.02、剪裁 0.2。每 128 步保存，按开发集跨任务条件宏平均选 checkpoint。只报小模型参数和上述训练预算，未独立核验所用 GPU、用时或峰值显存。

对于模型 $`s`$、题 $`i`$、提示 $`c`$ 和正确选项位置 $`o`$，定义 $`p_{sico}`$ 为成功率。隐藏集是一次 greedy 是否正确，另一个子集按多次采样统计。按正确选项位置均衡后的敏感性见原文 Eq. 1

```math
\overline p_{sic}=\tfrac12(p_{sic1}+p_{sic2}),\qquad
D_{si}=\overline p_{si,+}-\overline p_{si,-}.
```

同样值得看的是 $`\overline p_{si,0}-\overline p_{si,-}`$，它衡量错提示的损害。$`D_{si}`$ 变大也可能是正确提示更有帮助。**手算。** 若原模型无提示 60%、有利 75%、冲突 45%，差距 30 点、惩罚 15 点。训练后变为 70/90/40，差距 50 点、惩罚 30 点。干净条件进步 10 点，但在冲突条件上退步 5 点。若小模型总答选项一，正确选项一/二各出现一次，均衡平均就只有 50%。

#### 梯度探针为何与 GRPO 不同

在诊断子集里，作者临时给同一注意力位置接额外 probe LoRA。矩阵 $`A`$ 固定且跨模型共享，$`B=0`$ 因而不会改变前向输出。$`\ell_c(y)`$ 是在指定提示下、用教师强制的答案数字 token 平均对数概率。设 $`y_g,y_w`$ 为对与错的可显示选项，论文比较

```math
g_c=\left.\nabla_B[-\ell_c(y_g)+\ell_c(y_w)]\right|_{B=0},
\qquad S=\frac{g_+^\top g_-}{\lVert g_+\rVert\,\lVert g_-\rVert}.
```

探针在问：把正确答案与错误答案的分数差拉开，两个条件各自希望朝哪个方向更新？归一化后点积只看方向，即余弦值。零初始化并不意味着梯度为零，因为 $`BAx`$ 对 $`B`$ 的导数仍取决于非零的 $`Ax`$。作者把训练前后余弦下降与条件准确率差距上升做相关，不是重放训练时的策略梯度。等分的 GRPO 组中心化后没有相对优势，正解很少的组也难从采样中取得比较信号，故另做探针。

```text
for base in (qwen_2b, smolvlm_500m):
    sft, rlvr = train_from_same_base_with_matched_prompts(base)
    for question in held_out_questions:
        for relation in (none, supportive, contradictory):
            for order in (original, reversed):
                collect_paired_answer(base, sft, rlvr, question, relation, order)
    bootstrap_by_image_group()
    measure_teacher_forced_margin_gradients_on_original_order_anchors()
```

#### 核心实验与位置偏差

![小模型在无提示、正提示和错提示下的隐藏集准确率](assets/spatial-main.png)

图源为 Table 1，第 3 页。看 Qwen seed 42 的 CV-Bench，干净准确率由 81.88% 到 84.08%，冲突条件 44.92%→40.12%，正负提示差距扩大约 11.08 点。另一 seed 在两个基准同样扩大。SmolVLM 的差距在 SAT 扩大 38.87 点，在 CV-Bench 缩小约 4.04 点，后者来自正确提示条件退步，冲突提示也未改善。Qwen SFT 在冲突条件反而进步，SmolVLM SFT 在 CV-Bench 正/负提示是 100% 对 0%。因此需要分别按底座、训练方法和解析协议报告。 [原表](https://arxiv.org/pdf/2612.32788v1#page=3)

![提示条件的梯度余弦与行为差距](assets/spatial-diagnostics.png)

图源为 Figure 3，第 4 页。左为正确与冲突提示的 probe 梯度余弦，训练前后的均值分别从 0.141→-0.020 和 0.574→0.288。右两图横轴是各图余弦下降、纵轴是次序均衡后的差距上升。Qwen、SmolVLM 的相关系数为 0.549 和 0.297，但只用翻转次序的行为差异后为 0.273 和 -0.137，证据不支持因果解释。两组独立的诊断样本各 96 张，按训练中混合奖励经历选择，和隐藏集不是同一分布。诊断条件下差距扩大 22.62、49.25 点。SmolVLM 还在 CV-Bench 无提示时 98.96% 的回答选第一项。 [诊断图和 Table 2](https://arxiv.org/pdf/2612.32788v1#page=4)

复现时先核对严格与宽松解析、去图对照、图片分组及选项顺序。SFT 和 RLVR 匹配的是 prompt 数，生成成本与入选 checkpoint 步数不同。训练中正确提示出现频率更高，且两模型家族不同，下一步应做平衡提示比例与双顺序梯度的独立实验。未核验作者代码或博客。 [LoRA 教程](https://huggingface.co/learn/llm-course/chapter11/4) · [SmolVLM2 作者技术博客](https://huggingface.co/blog/smolvlm2)

## 按问题选精读

- 哪些搜索题有必须获取的视觉证据，读 [EvidenceWeave](#paper-evidence)。
- 如何用 3B 模型指对网页元素，读 [NodeSnap](#paper-node)。
- 怎样根据后续解题表现训练技能选择，读 [Skill-π](#paper-skill)。
- 如何让 Agent 的中间奖励接受环境检验，读 [GEAR](#paper-gear)。
- 如何比较小模型面对错误提示的表现，读 [空间提示敏感性](#paper-spatial)。

图表均裁自对应 arXiv v1 PDF。图号、页码和原图校验见 [图源表](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-23/assets/SOURCES.md)，版面检查见 [交付核验](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-23/assets/QA.md)。此前内容见 [12 月归档](https://github.com/daihuangyu/papers-daily/blob/main/VLM/archive/2026-12.md)。
