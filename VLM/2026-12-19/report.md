# 2026-12-19 VLM 后训练论文精读

北京时间 2026-12-19 · 检索窗口 2026-11-19 至 2026-12-19 · 5 篇 · 本机补位执行

## 论文速读

### 1. 证据课程｜让模型自己选题，但让图像证据决定答案

同一个模型反复答出同一个错误时，多数票会把错误变成训练标签。作者让冻结的物体检测器先确定图里有什么，再编出有证据的问题。两份题分别试教两步，拿另一批照片测谁教得更好。这种课使 9B 的十一项平均从 75.58% 升到 78.61%。[跳到精读](#paper-ground)

### 2. VANTAJ｜让 0.8B 评估器分清换说法和改事实

把「关抽屉」换成同义说法应当还算对，换成「开抽屉」或「关柜门」就应扣分。作者在同一批训练里比较正确改写、细小错误与人类评分，再让同一个小模型输出一个分数。这个分数可用于判对错、比较答案和估计人类偏好。[跳到精读](#paper-vantaj)

### 3. CodeWeave｜用游戏规则生成对得上的图文推理示范

程序先算答案并画出各步状态，再让训练数据整理模型挑有用的画面、把步骤写清楚。之后用这些图文交错的示范微调模型。作者发现，规划和视觉规则题很受益，逐步执行状态的题更适合先对照纯文字推理。[跳到精读](#paper-weave)

### 4. TimeCheck｜视频定位把长事件截短，补长事件题有多大用

固定 8B 模型后，作者分别改抽题、奖励和视频输入。让各长度的训练题均衡出现，两套测试里超过 40 秒的事件定位各提高约 10 点。该预算下改奖励未见可靠收益。[跳到精读](#paper-time)

### 5. Pinterest 搜索｜离线模型看原图，线上小模型做相关性打分

一个 4B 教师看查询、原图和文字，给每条结果分配五档相关性概率。小学生模型同时读查询与图片描述，学这些概率，再加上已有搜索特征打分。实验同时比较了复杂查询的收益和更长输入的吞吐代价。[跳到精读](#paper-search)

## 技术精读

五篇均在 12 月 16 日或 17 日首发。正文中的表格数字来自论文指定协议，手算例与伪代码用于拆解机制。图源按固定 v1 PDF 的物理页定位。

<a name="paper-ground"></a>

## 1. Grounded Learning Curriculum｜用正视觉证据定义答案，用试教进步给出题者信用

[首发与论文记录](https://arxiv.org/abs/2612.29446) · [原文 v1](https://arxiv.org/pdf/2612.29446v1) · [作者项目](https://mbzuai-oryx.github.io/Grounded-Self-Evolving-Curriculum/) · [作者代码](https://github.com/mbzuai-oryx/Grounded-Self-Evolving-Curriculum)

### 多数票与高分歧为什么会误导

自进化常让同基座的出题者和作答者彼此供数。若作答者五次都看错，极高一致性仍可产生错误伪标签。作者在七个检查点上发现，一致犯错占错误多数票的 14.5%–76.7%。另一个问题是，答复分散可能来自有难度，也可能来自题目前提错误。作者在有可执行真值的合成场景上用熵奖励训练出题者，非法题比例 20.8%→36.5%，加合法性检查后为 18.8%。该实验只诊断风险，不能估算自然照片里的比例。

方案用冻结 RT-DETRv2 做检测，置信阈值 0.85。可执行语法只问某个对象是否同时满足水平、竖直两项空间关系，必须找到同一框作为见证。比如问哪个物体在椅子左侧且在桌子上方。程序保存所有有正证据的类别，检测不到对象时跳过题；可验证范围因此限于存在性，缺失检测无法支持「图里没有」或「只有一个」。模型训练看到原图和问题，检测框只用于构造监督。主训练有 256 张 COCO unlabeled2017、851 道题和独立 64 张探测图；验证用 COCO val2017 的 1,839 道支持题与人工框。模型端和探针端均不使用测试答案。

![检测题库、两路试教与独立探针](assets/ground-method.png)

原文 Figure 3，PDF 第 5 页。先看左侧正证据菜单，再看中间两份题如何从同一作答者状态起步，最右边分别更新出题选择与保留一路作答者。保留路线由独立公平硬币决定。[原图页](https://arxiv.org/pdf/2612.29446v1#page=5)

### 两个损失与公平分支的推导

设 $`I,q`$ 是图和问题，$`W(I,q)`$ 是受支持答案集合。$`\ell_\theta(a\mid I,q)`$ 是作答者参数 $`\theta`$ 给完整答案 $`a`$ 的对数概率，含结束 token，使不同答案事件可相加。集合对数概率 $`s_\theta=\log\sum_{a\in W}\exp\ell_\theta(a\mid I,q)`$，损失 $`L_S=-s_\theta`$。若类别「杯子」「瓶子」各有概率 0.35、0.25，集合负对数是 $`-\log(0.60)\simeq0.51`$；只用杯子当标签是约 1.05。反传到集合内答案的对数概率，权重与答案概率占集合概率的比例相同。集合外的潜在真答案仍没有被直接鼓励。

出题者 $`\pi_\phi(q\mid I,M)`$ 用参数 $`\phi`$ 给同图候选菜单 $`M`$ 做 softmax。每个窗口抽四张教学图，各抽一个问题，两次独立组批 $`B_0,B_1`$。两个 Solver 连同优化器状态各从同处出发，各更新两次。$`U_b`$ 为分支 $`b`$ 在独立探针集合 $`P`$ 上的平均 $`s_{\theta_b}-s_\theta`$，$`\Delta=U_0-U_1`$。出题者优化

```math
L_P=-\tfrac12\,\mathrm{sg}(\Delta)
\left[\sum_{q\in B_0}\log\pi_\phi(q\mid I_q,M_q)
-\sum_{q\in B_1}\log\pi_\phi(q\mid I_q,M_q)\right].
```

$`\mathrm{sg}`$ 表示不反传试教增益，$`I_q,M_q`$ 是题的图和菜单。设 $`h_b=\nabla_\phi\log P_\phi(B_b)`$，两组独立且 $`\mathbb E h_b=0`$，展开 $`\mathbb E[(U_0-U_1)(h_0-h_1)]/2`$ 时，两交叉项期望为零，两同批项都等于即时探针收益的策略梯度。这个结论依赖当前 Solver 固定、采样独立，且针对原始梯度。例子 $`U_0=0.031,U_1=0.011`$，损失给第一组的对数概率系数 −0.010，给第二组 +0.010。即使第一组分高，公平分支规则仍可能保留第二组，避免把两抽样中的最大值混进实际 Solver 训练分布。

```text
menus = compile_supported_existential_questions(frozen_detector, teach_images)
for window in sample_four_images(menus):
    branches = [sample_one_question_per_image(window) for b in range(2)]
    models = [clone_state_and_take_two_answer_set_updates(batch) for batch in branches]
    gains = [mean_probe_log_mass_delta(model, held_out_probes) for model in models]
    update_proposer_with_detached_difference(branches, gains)
    solver = models[fair_coin()]
```

两个角色的 LoRA 均为 rank 8、缩放 16，只挂每四层的语言注意力投影，基座冻结。学习率分别为 Solver 2e-5 和 Proposer 2e-4，优化器 AdamW。Qwen3.5-9B 在四个 AMD MI250X GCD 上 8,000 个 Solver 更新约 85.6 小时，冻结出题者但保留双路试教约 77.8 小时，单路约 42.2 小时。作者报的是单次运行的壁钟，三个种子及跨模型额外成本另计。

### 效果主要来自标签锚定，选题再贡献一部分

![三种 Qwen 初始模型与后训练的十一项比较](assets/ground-main.png)

原文 Table 1，PDF 第 7 页。读同基础模型、同评测协议行。Qwen3.5-9B 75.58→78.61，Qwen2.5-VL-7B 增 2.88 点，Qwen3-VL-8B 增 2.60 点。9B 关闭 thinking，不能直接和官方 thinking 分数相比；不同论文标注的引用结果也未必同协议。域内 9B 69.82→84.63。[原主表](https://arxiv.org/pdf/2612.29446v1#page=7)

![监督目标和出题信用的成对消融](assets/ground-ablation.png)

原文 Table 3，PDF 第 9 页。固定进步出题，把多数票改成检测证据，十一项平均 76.18→78.61；固定证据，把冻结出题者换成进步出题，77.31→78.61。等壁钟单路对照 77.37。8.8% 教学题含多个支持答案，集合目标相对随机选一个答案的总体收益很小。作者在人工标注下估计约 11% 的检测支持断言仍错，域内语法也只覆盖双空间关系。复现可先检查教学图、探针图和测试图互斥，再核对克隆的优化器与随机状态。代码树已核验，未复跑训练。[原消融](https://arxiv.org/pdf/2612.29446v1#page=9)

<a name="paper-vantaj"></a>

## 2. VANTAJ｜0.8B 单分数评估器如何学会看细节

[首发与论文记录](https://arxiv.org/abs/2612.27728) · [原文 v1](https://arxiv.org/pdf/2612.27728v1) · [起点模型](https://huggingface.co/Qwen/Qwen3.5-0.8B)

### 数据构造先控制只改哪个事实

评估「开冰箱拿出杯子」的视频回答时，换时刻、动词、宾语或者省掉要求的对象，都会改变正确性。作者将答案、同义改写和只改一处的错误组成同组。诊断集 OffByOne-Act 有 4,651 条，来源 EPIC-KITCHENS-100、GTEA Gaze、GTEA Gaze+、Charades；后面三源是本评估器未见的训练域。训练独立从 31 个公共来源组织 268,046 样本、139,720 组，排除共享图、视频或问题的评估数据。覆盖同义、等价数值格式、动作和对象替换、缺失必要信息、人类偏好与分级评分。删掉必要字段视为错误，省略可选描述还可能正确但质量变低。视频用横跨片段的四帧拼成 2×2 图。

![原子改写、六类训练信号与共享分数](assets/vantaj-method.png)

原文 Figure 2，PDF 第 3 页。从左侧对照集读起，保持问题和证据相同、仅修改一个可检验事实；中间所有分支训练同一个评分头；右侧同一分数用作判定、排序和相关性评估。[原架构图](https://arxiv.org/pdf/2612.27728v1#page=3)

### 一个 logit 的六类约束

令 $`h_i`$ 为输入问题、媒体／参考与答案条件下的末 token 隐状态。线性头 $`J_i=w^\top h_i+b`$，$`w,b`$ 为共享权重与偏置，$`s_i=\sigma(J_i)`$ 用于阈值 0.5 判对错。定义 $`\ell(z,y)=-y\log\sigma(z)-(1-y)\log(1-\sigma(z))`$，即 sigmoid 二元交叉熵，$`[u]_+=\max(0,u)`$。同组做掩码聚合，缺少某种监督的样本不产生那一项。

```math
\begin{aligned}
L={}&L_{\mathrm{BCE}}+0.5L_{\mathrm{pair}}+0.5L_{\mathrm{rank}}\\
 &+0.3L_{\mathrm{grade}}+0.3L_{\mathrm{human}}+0.3L_{\mathrm{cross}} .
\end{aligned}
```

- **对错与受控对比。** 文本 BCE 权重 1、媒体 BCE 权重 0.5，有两种标签时将正确性取较小者。$`L_{\mathrm{pair}}`$ 在显式配对对比取 $`[1-J_i+J_j]_+`$，其中 $`i,j`$ 为较佳、较差答复。$`L_{\mathrm{rank}}`$ 用同一单位间隔处理组内所有已知质量顺序的配对。合法改写共享正确标签，公式没有强制两个正确改写的 logit 相等。
- **组内等级与人类评分。** 三档质量 $`g_i\in\{0,1,2\}`$ 被拆成两个阈值任务 $`\ell(J_i-b_k,\mathbf{1}[g_i>k])`$，$`b_k`$ 是有序学习阈值。人类评分在四个有序阈值 $`d_k`$ 上做 $`\ell(J_i-d_k,t_{ik})`$；$`t_{ik}`$ 是归一化评分量化后超过 $`k`$ 的评分者比例。只有均值 $`u_i`$ 时，软目标是 $`\mathrm{clip}(4u_i-k,0,1)`$。
- **跨例人类评价。** 在同标注源、不同媒体、均分差至少 0.0625 的配对上，取 $`[4|u_i-u_j|-\mathrm{sgn}(u_i-u_j)(J_i-\bar J_j)]_+`$。$`\bar J_j`$ 是停止梯度的缓存对照分数。目标间隔随评分差放大，帮助跨图像比较。

**手算。** 同图两个回答的 logit 为 0.8 和 0.2，虽选对排序，单位间隔损失仍是 0.4。较好答案再上升 0.4 或较差下降 0.4 便触到边界，此后该项梯度为零。如果人均分 0.8 对 0.55，跨例也要求 1.0 logit 间隔。视频证据和文字参考共同决定谁该高分。

```text
sets = controlled_correct_and_incorrect_edits(public_annotations)
for groups in pack_complete_sets(sets):
    logits = shared_linear_head(last_token_hidden(groups))
    binary, pairs, rankings, grades, ratings, cross = masked_losses(logits, groups)
    update_lora_and_thresholds(binary + .5*pairs + .5*rankings
                              + .3*grades + .3*ratings + .3*cross)
```

使用 Qwen3.5-0.8B、视觉塔冻结，语言 LoRA rank 16、scale 32，适配器学习率 2e-4，头部 1e-3。3,000 次更新，每组走两遍，同组样本保持在一个更新里。原文提供推理 GPU 对照和输入算力估计，完整训练卡时未披露。

### 受控近错与开放域判分是两种检验

![OffByOne-Act 的四数据集 AUC 及错误类型](assets/vantaj-main.png)

原文 Table 1，PDF 第 4 页。重点看总体 AUC 和五个错类的列；0.8B 提示基座 81.6，UnifiedReward 2.0 9B 为 95.1，VANTAJ 为 99.95。逐类训练留出时，漏掉对象一栏由 99.99 变到 90.81，说明该错误类型的直接监督影响较大。AUC 对所有阈值排序，不能直接解释为任意部署阈值下的准确率。[原诊断表](https://arxiv.org/pdf/2612.27728v1#page=4)

![原子监督与独立评分头的匹配预算消融](assets/vantaj-ablation.png)

原文 Table 4，PDF 第 8 页。匹配骨干和预算时，原子组相对原始单分数方案在 24 个基准中 23 个提高。只补自然负样本的 OffByOne AUC 93.06，原子单头 99.95，说明负例内容与对照位置也重要。跨 24 个基准中 16 个进前五；CapArena 零样本 61.0 对 LLaVA-Critic-72B 的 64.0，作者对匹配输入估算约 940 倍 FLOPs 差，该比率不能换算成实际服务加速。四帧可能错过短动作，受控替换也未覆盖自然生成的连续错误。作者表示将发布训练数据和权重，目前未核验专用代码或检查点。[原消融](https://arxiv.org/pdf/2612.27728v1#page=8) · [计算开销图](https://arxiv.org/pdf/2612.27728v1#page=7)

<a name="paper-weave"></a>

## 3. CodeWeave｜从可执行游戏记录构造图文交错 SFT

[首发与论文记录](https://arxiv.org/abs/2612.28943) · [原文 v1](https://arxiv.org/pdf/2612.28943v1) · [BAGEL 基座](https://github.com/ByteDance-Seed/Bagel)

### 程序锁住答案与状态，整理模型负责解释

用生成模型从空白编一道题，文本、图和答案容易错位。CodeWeave 给每个游戏写状态、规则、转移和渲染器，同一个程序样本产出初始视觉输入、规则提示、参考答案、执行轨迹和候选画面。任务分三类：按规则追踪状态、按目标规划、从视觉里定位规则约束。执行轨迹首先保证游戏逻辑。Qwen3.6 Plus 看到这些记录后，压缩重复文字并从已有画面里挑关键帧。它只能引用已有图的键，不重新绘制训练目标，且要保留答案。序列化检查图键、解析结果、空解释和答案一致性，再过滤反复犹豫、自我纠正严重的分析。

23 个游戏生成 158,968 条记录，16 个训练游戏 107,984 条，七个保留游戏 50,984 条不用于训练与报告中的实验。过滤后留下 81,808 条训练。按同一批保留样本，图引用由 644,276 降至 335,367，平均每例从 7.88 到 4.10。最终评估含 1,760 题，横跨 23 游戏。作者用两个标注者抽检，训练轨迹在事实正确、图文对齐、任务相关三项通过率均超过 97%，生成轨迹超过 89%。这是样本审查比例，不能代替全量程序验收。

![可执行程序、图像选择和验证串接](assets/weave-method.png)

原文 Figure 1，PDF 第 2 页。看左侧规则库如何给中间模块提供参考答案和渲染候选。右侧文本与图键共同进入序列化，训练目标包含输出的中间图，失败键会在过滤阶段被发现。[原架构图](https://arxiv.org/pdf/2612.28943v1#page=2)

### 交错轨迹的数据约束和训练损失

令 $`q`$ 为输入问题、$`a_{\mathrm{raw}}`$ 为程序生成的原始分析、$`C`$ 为有键的候选图像集合、$`y`$ 为代码核验的答案、$`\mu`$ 为任务元信息、$`p`$ 为整理提示。原文用 $`a_{\mathrm{ref}}=M(q,a_{\mathrm{raw}},C,y,\mu;p)`$ 表示整理模型。抽取 $`K=\mathrm{Refs}(a_{\mathrm{ref}})=(k_1,\ldots,k_m)`$，要求每个键 $`k_i`$ 对应 $`C`$ 中的一幅图。可排列多段文字后插图，同一合法图片也可复用。比如程序从格子 1 向右走两步得到 3，保留初始格 1 和最终格 3、删去一张重复格 2 的图，仍能让文字说清两次转移。任何称最终格 4 的序列应在验答案阶段拒绝。

论文把训练写为文本交叉熵加中间图 MSE。用通用记号解释，文本目标位置 $`\mathcal T`$、图像监督位置 $`\mathcal V`$ 分别训练

```math
L_{\mathrm{text}}=-\frac{1}{|\mathcal T|}\sum_{t\in\mathcal T}\log p_\theta(y_t\mid c_t),\qquad
L_{\mathrm{image}}=\frac{1}{|\mathcal V|}\sum_{i\in\mathcal V}\|f_\theta(c_i)-v_i\|^2 .
```

$`\theta`$ 是可训练权重，$`c`$ 是当时的图文上下文，$`y_t`$ 是目标文字 token，$`v_i`$ 是基座图像分支的监督目标，$`f_\theta`$ 是其预测。这是损失角色的教学形式，论文报告 CE+MSE，噪声时程和内部损失缩放未在主文展开。比如图像分支单维目标 0.7、预测 0.4，平方项 0.09；同样文字正确 token 概率 0.8，单 token CE 约 0.223。Text-CoT 仍看初始图，但去掉中间生成图，训练只含 CE。图文设置推理时可生成 512×512 中间图、编码回上下文继续，最多 15 个交错回合、每回合 4,000 文本 token。

```text
for task in executable_games:
    question, states, answer = simulate_and_solve(task, seed)
    inventory = render_keyed_candidate_states(states)
    sequence = refine_text_and_select_image_keys(question, states, inventory, answer)
    if syntax_valid(sequence) and answer_preserved(sequence, answer):
        store_interleaved(sequence, inventory)
sft(bagel, text_cross_entropy=True, image_mse=True)
```

主模型 BAGEL-7B-MoT 全参数微调，包含 Qwen2-7B 文本基座、SigLIP 与 Flux VAE。主对照统一 8k 步，8 张 H200，AdamW，学习率从 1e-5 到 1e-6，100 步预热、BF16、50K token 批预算、每例最多 15 图、FSDP 加激活重算。每 1,000 步存权，未报告壁钟总成本，也未计入数据整理模型调用成本。混合组将 CodeWeave 和 Zebra-CoT 按 1:1 抽样。

### 相同训练预算下，按任务瓶颈看图像是否有帮助

![游戏准确率、训练步数及迁移曲线](assets/weave-main.png)

原文 Table 3 和 Figure 5，PDF 第 6 页。按游戏宏平均，基座 33.61，原始轨迹 47.45，Text-CoT 55.14，完整 CodeWeave 58.23。域内完整法 61.57，域外混合数据 52.45 高于完整法 50.60。曲线看 6k 至 8k 步域内仍提高，域外略降。作者依据这两个切分选择训练长度，不能把域外得分解释为完全独立的盲选结果。[原结果页](https://arxiv.org/pdf/2612.28943v1#page=6)

![按主要推理瓶颈及通用测试集拆开的对照](assets/weave-ablation.png)

原文 Tables 4–5，PDF 第 7 页。域内规则约束完整法 71.94 对 Text-CoT 59.08，域内状态执行反向由 59.22 降至 51.04。通用评估 ChartQA 从基座 61.82 到 71.08，MathVista 72.60 降到 69.50。训练清洗后保留的原始对照为 51.48，说明构成与图文重写都影响总分。作者报告 Janus-Pro-7B 和 Qwen3-VL-8B 相对 Text-CoT 约 +3.39 与 +1.87 点，后者推理时只输出文字。专用代码、训练集和权重尚未核验。复现可先固定任务种子、轨迹键和训练 token 预算，再分别改文字、选图和渲染清晰度。[原消融页](https://arxiv.org/pdf/2612.28943v1#page=7)

<a name="paper-time"></a>

## 4. TimeCheck｜固定 8B 主线后分开测采样、奖励和帧数

[首发与论文记录](https://arxiv.org/abs/2612.27970) · [原文 v1](https://arxiv.org/pdf/2612.27970v1) · [TimeLens 基线与数据](https://github.com/TencentARC/TimeLens)

### 时长偏差如何测，补哪些题能改变它

时间定位输入一个视频和短语，需预测匹配动作的起止秒数。普通模型更容易只圈出长动作其中一小段。ActivityNet 重标测试中，参考时长超过 40 秒的题组平均真值 98.1 秒，Qwen3-VL-8B 基座平均输出 70.9 秒，定位基线 66.6 秒。可见该现象在这次 SFT 与 GRPO 前已经存在。作者固定发布的 TimeLens SFT 权重，主线从 Qwen3-VL-8B-Instruct 起步，标准输入 2 FPS、query 在视频后、视觉 token 预算 14,336。GRPO 训练候选来自五套公共定位数据，原候选池只有 6.4% 事件至少 20 秒。

默认按模型自身低重叠的难例抽取 2,500 题。长度均衡把候选按真值事件长度分四档，每档占 25%，档内仍按同难度原则抽题。20 秒及以上在默认抽样中占 11%，均衡后 25%。另一个提高长事件的设定达 42%。这改的是数据组成；期间固定基座、监督初始化、输入帧数和 GRPO 目标。评估保留 Charades、ActivityNet、QVHighlights 重新标注的 TimeLens-Bench 主结果，并回到共享问题上的原标注，对比标注风格是否在推高指标。

![TimeCheck 的控制设置、偏差、输入与推理对照](assets/time-method.png)

原文 Figure 1，PDF 第 2 页。左上列固定基座、数据、输入，中间比较长短偏差与不同目标，下面分别看补帧、测试时检查、采样候选质量。比较前先辨别同设定对照和用参考答案挑出的上界。[原图页](https://arxiv.org/pdf/2612.27970v1#page=2)

### 区间交并比、组中心优势与可核验手算

令真值 $`y=[s,e]`$、预测 $`\hat y=[\hat s,\hat e]`$，起止点以秒计，$`d=\max(0,\min(e,\hat e)-\max(s,\hat s))`$ 是交集长度，$`e-s+\hat e-\hat s-d`$ 是并集。区间非退化时，标准奖励是

```math
R(\hat y,y)=\mathrm{tIoU}(\hat y,y)
=\frac{d}{(e-s)+(\hat e-\hat s)-d}.
```

例如真值 [10,70]、模型 [25,55]，交集 30 秒并集 60 秒，奖励 0.5。若预测 [0,80]，并集 80 秒、交集 60 秒，奖励 0.75，可见扩大区间能救一些被截短案例，但泛化到本来已很准的短题会损失。作者直接把默认答案拉长到均衡模型的平均预测长度后，ActivityNet 反而下降 2.30 mIoU。改善来自定位到更好的区间，简单拉长不能复制。

同题 $`G=8`$ 个采样各得 $`R_i`$，基线优势 $`A_i=R_i-\sum_jR_j/G`$，不除组标准差，使用裁剪策略梯度且无参考 KL 惩罚。若四个奖励 0、0.25、0.5、0.75，教学算例的平均 0.375，最高奖励优势 0.375。把贪心答案奖励 0.65 用作对所有采样的基准，最高优势变 0.10，四条中三条都被压低。作者比较了贪心基线、贪心加入组、按事件长度给贪心加权与更改采样等奖励传递设定。100 步预算、单种子时几种改目标尝试没有可靠提升。延长到 300 步的一些重跑也未可靠超过基础对照。Oracle 最佳候选需要真值，现实不能用它挑答案。

```text
pool = score_candidate_difficulty(released_sft, training_queries)
mix = sample_equal_counts_by_reference_duration(pool, total=2500)
for batch in train_batches(mix, prompts=8):
    candidates = sample_intervals(batch, count=8)
    reward = temporal_iou(candidates, batch.annotation)
    advantage = reward - mean_per_query(reward)
    update_grpo(candidates, advantage, kl_penalty=0)
```

主实验 100 步，每步 8 题、每题 8 答复，学习率恒定 1e-6。一次主 GRPO 运行四张 H200 约 5.5 小时、约 22 卡时；单模型三套测评约 4.5 卡时，整项系统研究超过 1,000 卡时。原作者的 TimeLens SFT 开销独立，不能算入这次 GRPO 的 22 卡时。

### 长事件均衡提高较多，换标注后幅度回落

![长事件截短曲线和按时长分档的主对照](assets/time-main.png)

原文 Figure 2 和 Table 1，PDF 第 5 页。图左是平均预测减平均参考，虚线 0，长事件明显偏短；图右是按参考时长看 mIoU 变化。重标 ActivityNet 52.77→54.86，QVHighlights 65.32→68.16，Charades 55.21→55.20。超过 40 秒的 ActivityNet 63.9→75.3，QVHighlights 62.4→72.6。原标签仍有长事件 +5.94、+7.49 点，幅度更小。作者做了按视频整组 bootstrap，防同片多个问题让区间过窄；主要训练变体多为单种子，不能用测试置信区间代替训练方差。[原主结果页](https://arxiv.org/pdf/2612.27970v1#page=5)

![帧数和 token 预算的拆分对照](assets/time-ablation.png)

原文 Table 2，PDF 第 6 页。Charades 默认 2 FPS、14,336 token 55.21，同 token 预算换 4 FPS 为 57.61，预算加倍到 28,672 为 57.94。视频前后都放 query 的 58.64 还重训了监督与 RL，并据测试结果选择 4 FPS，不能归成单变量结论。测试时重看对初读帧少的题更有帮助，选多个采样的规则未稳定胜过贪心。论文承诺公开 TimeCheck 代码、数据和权重，目前只核验到论文与单独基线记录。复现重点是固定 SFT 权重、按视频重采样、同时报告两套标注与不同事件时长。[原输入消融](https://arxiv.org/pdf/2612.27970v1#page=6)

<a name="paper-search"></a>

## 5. Pinterest 图像搜索｜4B 视觉教师蒸馏到轻量交叉编码器

[首发与论文记录](https://arxiv.org/abs/2612.27420) · [原文 v1](https://arxiv.org/pdf/2612.27420v1) · [Qwen3-VL-4B 起点](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)

### 让图像参与标注，再用廉价特征支撑线上

用户找「适合三人组的复古万圣节服装」时，标题含关键词却只有一人就不完全满足需求。作者让 Qwen3-VL-4B-Instruct 教师同时读用户查询、图像、标题、描述、看板标题和历史高参与查询。标签 L1 至 L5 表示从高度不相关到高度相关。约 80 万对的多语言监督训练集以人工标注为主，GPT-5 标签占 3.75% 补人工少的语种。同一验证子集上其精确匹配人工约 65%，因此辅助标注仍有噪声。训练语言 LoRA，冻结视觉塔和对齐模块。最终教师只解一个评分 token，离线给数百万日志对产生软分布。

学生的 MiniLMv2 多语言模块在线读取查询和图像说明文字，包括合成图注、标题、描述、看板和历史查询。将查询与候选文本拼起来做跨文本注意力，再与 DCNv2 结构化特征塔融合。用联合序列可检查多个属性是否同时命中，但视觉事实在生产学生中主要经描述和既有嵌入特征传递。图注看漏对象数量时，学生无法单靠蒸馏重建像素证据。部署 6 层、50 token，查询预留 16，候选离线分词缓存，查询按批复用。FP8、CUDA Graph 与批处理是运行优化，教师和学生的评分定义相同。

![轻量学生如何合并交叉编码与搜索结构化特征](assets/search-method.png)

原文 Figure 3，PDF 第 4 页。看上两路文本先联合编码，底部结构化特征并入融合 MLP，右上虚线监督只在训练可见。输出始终是五档分数。教师架构见原文上一页 Figure 2。[学生原图](https://arxiv.org/pdf/2612.27420v1#page=4) · [教师原图](https://arxiv.org/pdf/2612.27420v1#page=3)

### 单 token 质量分布与软标签为什么能传不确定性

设 $`x=(q,p)`$ 为查询 $`q`$ 与候选 $`p`$，$`z_{t_\ell}`$ 是教师给评分符号 token ID $`t_\ell`$ 的 logit，$`\ell\in\{1,\ldots,5\}`$ 为等级，$`u_\ell`$ 是学生五分类头 logit，$`p_{S,\ell}`$ 是对 $`u`$ 做 softmax 后的概率。教师 SFT 用标注等级的负对数，学生用冻结的五档软标签：

```math
p_{T,\ell}=\frac{\exp z_{t_\ell}}{\sum_{j=1}^{5}\exp z_{t_j}},
\qquad
L_{\mathrm{KD}}=-\sum_{\ell=1}^{5}p_{T,\ell}\log p_{S,\ell}.
```

$`j`$ 遍历五档。用 $`\log p_{S,\ell}=u_\ell-\log\sum_j\exp u_j`$ 展开交叉熵，对 $`u_\ell`$ 求导就是 $`p_{S,\ell}-p_{T,\ell}`$。等价于正向 KL 加教师固定的熵。假设教师分布 $`(0,0,0.1,0.6,0.3)`$、学生 $`(0.02,0.03,0.15,0.4,0.4)`$，第 4 档梯度 −0.2、第 5 档 +0.1。学生会给 4 档更多质量，同时还有动力保留教师的第 5 档软概率。教师期望分数 $`\mathbb E[\ell]=4.2`$；硬目标 4 则丢失端点不确定性。部署前还可检查各语种的预期分数校准，而不只看 argmax 对错。

在线顶部排序用 $`\mathrm{sDCG}@K`$，把前 $`K=8`$ 个结果的等级 $`\ell_k`$ 按 $`1/\log_2(1+k)`$ 折扣后求和，再除以同序固定全满分 $`5`$ 的加权和。$`k`$ 是排名。$`\mathrm{b5\text{-}sDCG}`$ 把等级换成 $`\mathbf{1}[\ell_k=5]`$，对应满分归一改为 1。举个 $`K=2`$ 的例子，把 5 与 4 依序排比反排分数高，前者 $`(5+4/\log_2 3)/(5+5/\log_2 3)\simeq0.923`$，反过来约 0.877。可用固定分母把召回到更多高等级结果也记入在线收益。

```text
teacher = fit_qwen_lora(annotated_query_image_text_pairs)
for query, pin in search_log_pairs:
    distribution = grade_softmax(teacher.first_token_logits(query, pin))
    save_student_pair(query, pin.caption_and_metadata, distribution)
student = train_joint_miniLM_and_feature_fusion(distilled_pairs)
day_cache = pretokenize_pin_text_for_ranker()
serve_with_shared_query_tokens(student, day_cache, fp8=True)
```

教师 8 张 A100、25,000 步、AdamW 5e-5、每卡 batch 4、余弦退火和预热。学生 BF16 也在 8 张 A100 训练，主要线上候选用连续 14 天蒸馏数据。论文未提供总训练卡时、结构化特征塔与线上学生总参数。线上单机 p90 增约 5 ms、峰值吞吐降 16%，服务集群容量约加 15% 后维持服务目标。这组系统指标涵盖一起调用的参与度和相关性模型；不能与独立相关性模型 microbenchmark 互换。

### 匹配人工测试与线上随机实验各说明什么

![教师 A/B 归因与学生模型单独吞吐表](assets/search-main.png)

原文 Tables 1–2，PDF 第 6 页。相对 XLM-RoBERTa-large 教师，图片+文字 4B 的整体准确率相对 +6.3%，RMSE −16.6%，复杂查询准确率 +4.8%。这是相对增幅。学生表固定数据与 CUDA Graph batch 128，6 层 50 token 0.793 准确率、0.487 RMSE、182.1 batches/s；100 token 0.803、0.463、83.0。无交叉编码器吞吐 1465.0，表只量相关性模型，和端到端 16% 降幅衡量范围不同。[原离线结果](https://arxiv.org/pdf/2612.27420v1#page=6)

![仅改教师输入与线上更改学生长度的对照](assets/search-ablation.png)

原文 Tables 3–4，PDF 第 7 页。固定学生及蒸馏样本， 将教师改成图文，复杂查询准确率的相对增益从 +1.2% 到 +3.0%，RMSE 减幅从 4.0% 到 10.1%。线上只改交叉编码设置：复杂查询 50 token 的 sDCG 提升 +0.40%，100 token +0.64%；b5-sDCG 分别 +2.94%、+4.94%。组合教师＋学生相对旧控制的另一个线上实验为复杂查询 b5-sDCG +6.43%，基线不同。部署选 50 token 是容量与质量的折衷。无专用公开训练代码和生产日志，公开基座可用于小型复现，需单独控制图注质量、语言和候选截断。[原消融与线上结果](https://arxiv.org/pdf/2612.27420v1#page=7) · [组合实验](https://arxiv.org/pdf/2612.27420v1#page=8)

## 按问题选精读

- 模型自己造题和核验答案时，怎样减少一致犯错？[证据课程](#paper-ground)
- 小评估器怎样分清同义改写和事实错误？[VANTAJ](#paper-vantaj)
- 怎样批量生成能对齐图文状态的 SFT 数据？[CodeWeave](#paper-weave)
- 视频定位训练应该先调采样、奖励还是画面？[TimeCheck](#paper-time)
- 视觉教师怎样把搜索质量转给线上小模型？[Pinterest 图像搜索](#paper-search)

## 入门资料

- 检测框、标签与置信阈值的含义，便于理解「正证据」从哪里来。[Hugging Face RT-DETRv2 文档](https://huggingface.co/docs/transformers/model_doc/rt_detr_v2)
- 空间、语言适配与评估器训练如何插入小适配器。[Hugging Face PEFT 文档](https://huggingface.co/docs/peft/index)
- 组内奖励、采样与裁剪更新。具体 TimeCheck 的无方差归一化和零 KL 以论文为准。[TRL GRPO 文档](https://huggingface.co/docs/trl/grpo_trainer)
- 为什么搜索双塔先召回，交叉编码器再联合看 query 和候选。[Sentence Transformers 交叉编码器文档](https://www.sbert.net/docs/cross_encoder/usage/usage.html)
- 作者提供的案例与参考实现可用于读图，旧基线的代码与新方法的发布状态在正文分别注明。[证据课程作者项目](https://mbzuai-oryx.github.io/Grounded-Self-Evolving-Curriculum/) · [TimeLens 作者仓库](https://github.com/TencentARC/TimeLens)

[去重与代码核验清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-19/manifest.json) · [原图图号、页码与授权](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-19/assets/SOURCES.md) · [渲染检查](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-19/assets/QA.md)
