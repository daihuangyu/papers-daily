# 2026-12-17 VLM 后训练论文精读

北京时间 2026-12-17 · 检索窗口 2026-11-17 至 2026-12-17 · 5 篇 · 本机补位执行

## 论文速读

### 1. VGDPO｜修正视觉幻觉时保住有用细节

两条回答说对了颜色，其中一条又捏造了物体。VGDPO 先把图像缩小成马赛克，检查哪些词失去图像后会变得难预测，再把错误回答拆成短语与正确答案对照。它据此减轻对劣质回答中共用视觉信息的连带惩罚，并让好答案在清晰原图下比在马赛克下更容易生成。小模型幻觉率与覆盖度都可能下降。[跳到精读](#paper-vgdpo)

### 2. RuleZero｜先写能验答案的规则，再让模型出题与解题

一个模型扮演规则设计者、程序编写者和解题者。程序从规则生成题目与标准答案，然后把同一道题做成图像版和文字版。系统挑出文字能答对、图像版还有学习空间的题，让模型专练视觉这一步。作者在 4B、9B、27B 三个规模上观察到平均提升。[跳到精读](#paper-rulezero)

### 3. VisualReasoningGym｜让一张图持续产出难度合适的训练题

研究者把数物体、读数值、比深度等做成可验答案的小动作，再用程序串成多步题。系统按每张图的实时正确率解锁更难题，并可挑选有对有错的答题组更新模型。8B 在同一留出题库从 53.11% 提升到 70.97%，手动课程也有效。[跳到精读](#paper-gym)

### 4. SPOT｜让 4B 模型指出商品页面哪里图文不一致

研究者用相似商品图和改写后的标题、卖点、描述造有针对性的错配。模型学习输出出错字段，也学习把同类错误的内部表示拉近。训练会在结构化字段和网页截图之间切换，便于同一个模型处理两种输入。[跳到精读](#paper-spot)

### 5. WAVe｜让每张图临时调节 CLIP 读类别名称的方式

模型根据当前图像生成一小组低秩权重增量，对文本编码器不同层、不同注意力投影分别调节，再算图像与候选类名的相似度。适合关注小算力迁移和新类别泛化的读者。[跳到精读](#paper-wave)

## 技术精读

四篇研究生成式 VLM 的偏好、强化学习或监督后训练。第五篇研究冻结 CLIP 的轻量分类适配。五篇均于 12 月 15 日在 arXiv 首发。下文的数值算例与示意伪代码用于解释机制。实测成绩来自所标原表。

<a name="paper-vgdpo"></a>

## 1. VGDPO｜From Squeezing to Grounding

[论文与首发记录](https://arxiv.org/abs/2612.24442) · [原文 v1](https://arxiv.org/pdf/2612.24442v1) · [作者代码](https://github.com/iLearn-Lab/NeurIPS26-VGDPO)

### 问题与训练数据

直接偏好优化 DPO 把同一图问下的好回答和坏回答作为一对。比如好回答说「三只红杯」，坏回答说「三只红杯和一只蓝碗」。整条坏回答被压低时，模型也可能降低「三只红杯」这段真实事实的概率。论文把这个问题称为 squeezing。VGDPO 从 TPR 的 21.4k 集合取 6k 偏好对，对五个骨干做同数据量对比，其中包括 Qwen3.5-2B、Qwen2.5-VL-3B 和 7B/13B 模型。原文 第 4.1 节 报告两轮、批量 64、学习率 1e-6、DPO 系数 0.1、8 张 RTX PRO 6000。预处理另需冻结参考模型给原图及其破坏版本打分，论文未给端到端 GPU 小时。

![VGDPO 的视觉依赖评分、短语定位和两个训练分支](assets/vgdpo-method.png)

原文 Figure 2，PDF 第 4 页。先读上排左侧的清晰图与马赛克分差，再看右侧短语对齐。下排左侧是好、坏回答比较，右侧固定同一条好回答只改变图片。两条支路共同决定更新方向。[原图页](https://arxiv.org/pdf/2612.24442v1#page=4)

### 从视觉敏感性到偏好损失

设 $`m`$ 为原图，$`m'`$ 为 32×32 马赛克，$`x`$ 为问题，$`y_t`$ 是第 $`t`$ 个 token，$`y_{\lt t}`$ 是同一条答案的前缀。$`\pi_{\mathrm{ref}}`$ 为固定参考模型。对原图和马赛克分别做 teacher forcing，比较同一个 token 的对数概率。符号正值表示破坏图像后模型更难预测该词。

```math
D_t=\log\pi_{\mathrm{ref}}(y_t\mid m,x,y_{\lt t})
-\log\pi_{\mathrm{ref}}(y_t\mid m',x,y_{\lt t})
```

对长 $`L`$ 的回答，阈值 $`\delta(y)=\sum_t D_t/L`$，严格大于该阈值的索引为集合 $`V`$。这提供长度归一的响应内排序。再对答案做短语切分，使用 all-MiniLM-L6-v2 编码。对拒绝回答短语 $`p_j^-`$，令 $`s_j=\max_i\cos(e(p_j^-),e(p_i^+))`$，其中 $`e`$ 是短语嵌入，$`p_i^+`$ 是采纳回答第 $`i`$ 个短语。$`s_j\le\eta`$ 就把这段短语覆盖的 token 放进潜在错误集合 $`E`$。作者主设定的相似阈值 $`\eta=0.7`$。这里余弦分差是文本匹配信号，视觉分差是对扰动的敏感性。它们都受同义改写、前缀和马赛克保留的低频信息影响。

对拒绝回答，风险 $`\rho_l=|V_l\cap E|/|V_l|`$。采纳回答没有错误短语筛选，$`\rho_w=|V_w|/L_w`$。把两个负分支的系数分别设为 $`\beta_l^-=\beta(1-\lambda\rho_l)`$ 和 $`\beta_w^-=\beta(1-\lambda\rho_w)`$。$`\beta`$ 控制总体偏好间隔，$`\lambda`$ 调整风险折扣，原文使用 0.6。复现时应单独记录 $`|V_l|=0`$ 的样本，并在实现里明确回退策略。论文方法部分的比率式未给这种分母为零的规则。

记 $`a(y;m)=\log[\pi_\theta(y\mid m,x)/\pi_{\mathrm{ref}}(y\mid m,x)]`$，其中 $`\theta`$ 是训练中的策略参数。序列对数概率可按条件 token 对数概率求和。记 $`\sigma(z)=1/(1+\exp(-z))`$，两条间隔与联合目标是

```math
\begin{aligned}
z_l &= \beta a(y_w;m)-\beta_l^-a(y_l;m),\\
z_c &= \beta a(y_w;m)-\beta_w^-a(y_w;m'),\\
\mathcal L &= -\mathbb E[\log\sigma(z_l)]
-\gamma\,\mathbb E[\log\sigma(z_c)] .
\end{aligned}
```

$`y_w`$、$`y_l`$ 分别是采纳、拒绝回答，$`\gamma`$ 是视觉对比分支乘数。由 $`d[-\log\sigma(z)]/dz=-(1-\sigma(z))`$，固定其他项时，拒绝序列评分的损失导数为 $`\beta_l^-(1-\sigma(z_l))`$，梯度下降降低这个评分。系数减小只直接压小这一项，模型共享参数与归一化仍会耦合两段回答。视觉对比提供额外的好回答梯度，破坏图下的好回答作为该分支的负样本。

**手算。** 假定拒绝答案 4 个视觉敏感 token 中 3 个落在低相似短语，$`\rho_l=0.75`$。算例取 $`\beta=0.1,\lambda=0.8`$，负系数变为 $`0.1(1-0.8\cdot0.75)=0.04`$。若两间隔恰好都为零，拒绝分数的局部梯度从 0.05 变成 0.02。这个例子只比较同一间隔处的系数。

```text
for image, question, chosen, rejected in preference_pairs:
    mosaic = downsample(image, side=32)
    ref = cache_reference_logprobs(image, mosaic, chosen, rejected)
    visual_sets = tokens_above_each_answer_mean(ref.image - ref.mosaic)
    error_spans = low_similarity_phrases(rejected, chosen)
    rejected_risk = visual_overlap(visual_sets.rejected, error_spans)
    chosen_ratio = len(visual_sets.chosen) / len(chosen)
    z_preference = compare_chosen_and_rejected(rejected_risk)
    z_visual = compare_same_chosen_on_image_and_mosaic(chosen_ratio)
    update(negative_log_sigmoid(z_preference)
           + gamma * negative_log_sigmoid(z_visual))
```

### 核心实验与复现边界

![VGDPO 五种骨干的原文主表](assets/vgdpo-main.png)

原文 Table 1，PDF 第 6 页。按骨干分组后看相同 6k TPR 训练行。AMBER Hal 越低越好，Cover 越高越好，POPE、HallusionBench 和 MMHal 指标定义各异。Qwen3.5-2B 的 AMBER Hal 从基础模型 69.3、同量 DPO 47.7 降到 13.1，Cover 则从 76.6、72.3 降到 56.0。POPE All 从 DPO 的 88.4 到 89.5，MMHal 分数从 4.82 到 3.95。Qwen2.5-VL-3B 的 HallusionBench aAcc 比 DPO 从 43.57 到 49.15，同时 MMHal 3.89 到 3.46。保真、覆盖和评审偏好应一起看。[原主表](https://arxiv.org/pdf/2612.24442v1#page=6)

![VGDPO 视觉对比权重及风险比率定义消融](assets/vgdpo-ablation.png)

原文 Tables 2–3，PDF 第 8 页。Table 2 先看 $`\gamma`$ 各行，原作者选 0.4 综合平衡。Table 3 对照风险分子与分母的定义，视觉交集除以视觉 token 数保留较直接的诊断意义。Table 4 还改变图像颗粒度和腐蚀方式，评估对同一扰动的敏感性。[原消融页](https://arxiv.org/pdf/2612.24442v1#page=8)

公开树能核验 LLaVA/Muffin 训练和参考概率预计算脚本。小骨干的可执行配置、匹配数据权限和同指标评测需再核对。马赛克可能仍保留物体颜色和布局，短语相似也可能漏掉数量和否定差异。迁移时可先人工标注几十组共享正确短语，分别核查被降低的错误和被削弱的正确细节。

<a name="paper-rulezero"></a>

## 2. RuleZero｜先有可执行规则，再做自博弈

[论文与首发记录](https://arxiv.org/abs/2612.23921) · [原文 v1](https://arxiv.org/pdf/2612.23921v1) · [作者项目](https://yuanzhang.cc/RuleZero) · [作者代码](https://github.com/Gumpest/RuleZero)

### 三个角色如何产生可验证视觉题

规则提议者先定义题族和关系，例如 3×3 方格中每行按规则旋转图形；合成者把规则写成可运行程序。程序先采样潜在场景状态，再由规则计算金答案。可信执行、答案重放、题族约束和指纹去重用来筛候选。它用同一潜在状态做两种观察，一种渲染图片，一种用文字描述可见信息。作答模型分别看两个版本，答案由相同程序核验。布局、关系矩阵和几何题覆盖范围由作者设计的题族决定。

![RuleZero 的三角色、图文镜像和联合更新](assets/rulezero-method.png)

原文 Figure 3，PDF 第 3 页。沿上排从规则到代码到验题，再向下看同一场景的图和文字。末端两个成功率共同反馈出题侧，视觉答案核验独立反馈解题侧。[原图页](https://arxiv.org/pdf/2612.23921v1#page=3)

### 桥接奖励、组内优势和开销

设 $`K`$ 为一版题的采样次数，$`a_t`$、$`a_v`$ 分别为文字和图像正确样本数除以 $`K`$。记 $`[z]_+=\max(z,0)`$。出题侧的视觉桥接奖励如下。

```math
R_{\mathrm{bridge}}=4a_v[a_t-a_v]_+.
```

文字至少比视觉容易时，把二次式配方得到 $`R_{\mathrm{bridge}}=a_t^2-4(a_v-a_t/2)^2`$。固定文字成功率，视觉成功率在它的一半时奖励最大。全不会、全会、文字没有优势三种情况都不会给正奖励。比如文字答对率 0.8、视觉 0.4，奖励 $`4\cdot0.4\cdot0.4=0.64`$；视觉若只有 0.1，奖励 0.28。这是理想分数的手算，真实值随有限采样波动。

不合法程序给合成者 −1。规则提议者拿其子候选奖励的均值，解题者逐条取对错 1 或 0。视觉更新所用样本保留有对有错的组。三角色从同一现有 Qwen3.5 模型开始，共享策略，用角色提示区分。$`R_i`$ 表示同一角色同一输入下第 $`i`$ 次采样奖励，组内优势可写成常用 GRPO 形式 $`A_i=(R_i-\bar R)/(\mathrm{std}(R)+\epsilon)`$，$`\bar R`$ 与标准差来自组内，$`\epsilon`$ 防止除零。若解题组奖励为 1、1、0、0，在忽略平滑项、使用总体标准差时，优势为 1、1、−1、−1。旧策略采样的答案在更新时通过概率比校正，参考策略 KL 抑制无约束漂移。Appendix Table 6 报合成者损失权重 2、提议者 1、KL 系数 0.01、学习率 1e-6。图文作答先于出题侧更新采集，解题阶段会重用该视觉样本。

```text
for round in range(3):
    for step in range(12):
        rules = sample_proposer(shared_policy)
        programs = sample_synthesizer(shared_policy, rules)
        scenes = execute_validate_and_deduplicate(programs)
        text_group, image_group = solve_both_views(scenes, shared_policy)
        generation_scores = visual_bridging(text_group, image_group)
        grpo_update_proposer_and_synthesizer(generation_scores)
        grpo_update_solver(mixed_groups(image_group), binary_correctness)
```

GRPO 的常用 token 裁剪写法可帮助核对训练代码。设 $`u_{it}=\pi_\theta(y_{it}\mid x,y_{i,\lt t})/\pi_{\mathrm{old}}(y_{it}\mid x,y_{i,\lt t})`$。$`i`$ 是轨迹、$`t`$ 是输出 token、$`x`$ 是角色提示和对应输入，旧策略 $`\pi_{\mathrm{old}}`$ 用来采样，$`\pi_\theta`$ 是更新中的策略。设 $`\varepsilon`$ 为允许的比率偏移、$`\beta_{\mathrm{KL}}`$ 是 KL 权重，最小化目标可用下式解释。具体的 minibatch 规约和低方差 KL 估计应以训练配置为准。

```math
\begin{aligned}
v_{it}&=\mathrm{clip}(u_{it},1-\varepsilon,1+\varepsilon),\\
\mathcal L_{\mathrm{GRPO}}&=-\mathbb E_{i,t}\min(u_{it}A_i,v_{it}A_i)
+\beta_{\mathrm{KL}}D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}}).
\end{aligned}
```

这里 $`D_{\mathrm{KL}}`$ 衡量新策略和冻结参考策略的分布差，$`\mathbb E_{i,t}`$ 是在生成 token 上取平均的示意。假如成功轨迹优势为 1，当前比率 1.3、允许偏移 0.2，裁剪后的正优势收益是 1.2。提高这一 token 的概率超过边界时，裁剪收益不继续增加。生成侧和解题侧各自构造奖励组，同一个裁剪目标由不同奖励驱动。

硬件为 32 张 A100 80 GB，均为 3 轮、每轮 12 步。9B 的 3 轮作者报 7.4、5.2、3.9 小时，总计 16.5 小时，涵盖任务合成和更新。若持续占满 32 张卡，约 528 卡时是占用估算。该设定不应按 36 步直接类比只有求解采样的 RL 方案。按论文回合统计，接受实例为 1272、1185、741 个。

### 核心实验与使用限制

![RuleZero 按 4B、9B、27B 和 17 项任务列出的原文主表](assets/rulezero-main.png)

原文 Table 1，PDF 第 6 页。每组从左到右比较基础、VQPlay、M2Zero、RuleZero。跨 17 个基准宏平均，4B 50.1→53.3，9B 54.3→58.4，27B 57.2→60.9。视觉逻辑与空间推理、视觉数学、通识视觉、组合感知、代码的增益不同，先看任务栏再解释总分。[原主表](https://arxiv.org/pdf/2612.23921v1#page=6)

![RuleZero 奖励形式和冻结合成者的原文消融](assets/rulezero-ablation.png)

原文 Tables 2–3，PDF 第 8 页。9B 的另两种题目奖励取得 56.5、57.1，桥接奖励是 58.4。冻结合成者时，视觉数学 63.1、代码 70.6，联合演化为 65.0、73.5。冻结实验支持出题程序继续改进能影响跨域成绩，结果还取决于题族和生成算力。[原消融页](https://arxiv.org/pdf/2612.23921v1#page=8)

作者代码树包含评测和训练框架。代码生成的规则仍要依赖人工设计的执行接口、检查器和题族，图文等价性也依赖渲染和文字模板。当文字版泄露计数或关系而图片版遮挡时，桥接分会混入呈现偏差。复现建议先固定题族、检查器、采样数和生成时间，再比较冻结与可演化的合成者。

<a name="paper-gym"></a>

## 3. VisualReasoningGym｜用验证结果驱动每张图的训练课程

[论文与首发记录](https://arxiv.org/abs/2612.24740) · [原文 v1](https://arxiv.org/pdf/2612.24740v1) · [NVIDIA 作者项目](https://research.nvidia.com/labs/lpr/visualreasoninggym)

### 从静态图像到可在训练中继续出题的环境

普通视觉问答数据中的题目是固定的。模型练习数某类物体后，同一道题的 8 条回答可能很快都对，组内相对奖励就很难提供信号。作者把九个图像来源整理为可复用场景，包含自然图、科学图、图表等。VLM 提取属性，SAM 3 对对象掩码和计数做一致性筛选。需要透视线索的子任务还用 Depth Anything 3 估深度。元数据经整理后支持 34 个原子任务和 26 类组合程序。原图始终是题目的一部分，训练模型只见问题与图像，原子标签供程序核验。

形式化地，$`g_{k_i}(I,M;\xi_i)=(q_i,a_i)`$。$`I`$ 是图像、$`M`$ 是结构化元数据、$`k_i`$ 是原子任务类型、$`\xi_i`$ 是采样参数、$`q_i`$ 是子题、$`a_i`$ 是程序算出的子答案。组合程序 $`f_\phi`$ 由模板与参数 $`\phi`$ 决定，最终目标 $`y=f_\phi(a_1,\ldots,a_n)`$。D0 单个原子任务，D1 到 D7 分别是 3 到 9 个原子答案的组合。这个分层把题目的计算规模做成可控变量。例子是先分别数箱中红杯与蓝杯各 2、3 只，再数托盘有 1 只，要求出前两类合计减去托盘数，程序给出 $`2+3-1=4`$。元数据标错会同时影响多个新问题，所以一致性筛选是验证上限的一部分。

![VisualReasoningGym 图像、原子任务和组合程序](assets/gym-method.png)

原文 Figure 3，PDF 第 5 页。上排走通一个环境的构造过程，下排同图不同题级对照。读图时注意下排训练题会显式给出要执行的原子问题，系统持有原子答案与最终答案用于验证。[原图页](https://arxiv.org/pdf/2612.24740v1#page=5)

### 课程解锁与可验证奖励

每个图像环境从 D0 起步。先均匀抽环境，再从其当前窗口均匀抽已解锁级别。最高难度累积至少 16 次 rollout 并达到 70% 正确率，就解锁下一级、重置计数，并只保留最高三档。作者还可过采样问题，保留同时有正确和错误的整组用于模型更新，所有采样结果都计入课程。这样，训练计算可以集中在有区分度的题目，采样计算仍会因丢组增加。

用 $`r_i=0.9\,\mathbf{1}[\mathrm{answer}_i\ \mathrm{correct}]+0.1\,\mathbf{1}[\mathrm{valid\ format}_i]`$ 表示答案与格式奖励，正确性使用程序答案检查，$`\mathbf{1}`$ 是指示函数。作者用 GRPO，参考 KL 系数 0.001，温度 1，学习率 1e-6，每题 8 个 rollout。基础 Qwen3-VL-8B-Thinking 批量 32 prompts、最大回复 8192 token，DeltaPrompt 分支为 64 和 6144。DeltaPrompt 已接受过 235B 教师蒸馏，因此其 73.26 属于另一初始化。主文未给该 8B 设定的全流程卡时。Nemotron-Omni-30B 扩展为 100 步、每步 500 prompts、每题 16 个 rollout，区分于 8B 主试验。

**手算与推导。** 假设一次生成的正确概率 $`p`$ 固定、每个答复独立。8 条全对概率 $`p^8`$，全错概率 $`(1-p)^8`$，两者互斥。于是得到

```math
P_{\mathrm{mixed}}=1-p^8-(1-p)^8 .
```

当 $`p=0.5`$，混合组约 99.22%。$`p=0.99`$ 时约 7.73%。差异来自采样全对的概率随能力上升，真实答案相关性会改变比例。如果同一最高档的两组各 8 条合计答对 12 条，正确率 75%，足以解锁下一档。全对但格式不同的组仍可能有很小的格式奖励差，这与是否按答案正确性保留该组是两个决策。

```text
for environment in training_images:
    state[environment] = frontier(level=0, keep_last=3)
for step in training:
    for image in uniform_sample_images():
        level = uniform_choice(state[image].unlocked_window)
        question, answer = program_generate(image, level)
        group = sample_policy(question, image, count=8)
        correct = verify_answers(group, answer)
        state[image].observe(level, correct)
        if group_is_mixed(correct) or not filter_enabled:
            add_to_training_batch(group, answer_reward_plus_format)
    grpo_update(training_batch, reference_kl=0.001)
```

### 同题库变化与迁移验证

![VisualReasoningGym 的主表与在线课程曲线](assets/gym-main.png)

原文 Table 1 和 Figure 5，PDF 第 8 页。主表看 1000 张留出图像上的 8000 题。8B 基座 53.11%，文字 RL 57.05%，只做 D0 为 55.98%，手动课程 65.25%，自适应课程 70.97%。Pass@5 连续通过档数从 4.68 到 6.07，八档全过的图像比例从 40.5% 到 62.1%。逐题准确率依据单次答复，pass@5 按五次中至少一次通过，级别计数还要求从 D0 连续过关。图中难度分布逐步上移，可和固定留出样本曲线一起看。[原实验页](https://arxiv.org/pdf/2612.24740v1#page=8)

![VisualReasoningGym 外部迁移与 Nemotron 扩展实验](assets/gym-transfer.png)

原文 Tables 2–3，PDF 第 9 页。同解码设定下，8B 基座在 14 项外部设置平均由 52.69 到 56.34，有 11 项提高。VisualProbe 的三难度平均 32.81→41.43。DeltaPrompt 的 ZEROBench-Sub 20.90→20.66。30B 扩展在自己的 16,384-token 留出测试中为 51.86%→59.50%。比较不同骨干要核对 token 上限、图像处理和评审协议。[原迁移页](https://arxiv.org/pdf/2612.24740v1#page=9)

作者项目可访问，数据按钮标记为 Coming soon，暂无独立核验的训练代码与样本下载。完整复现需要原图再分发权限、相同元数据抽取以及图像级拆分。课程的因果消融可固定总生成 token、保留组数和图像覆盖率，分别比较自适应、手动及关闭混合组过滤的设置。

<a name="paper-spot"></a>

## 4. SPOT｜在同一个模型里学习判错和定位字段

[论文与首发记录](https://arxiv.org/abs/2612.24215) · [原文 v1](https://arxiv.org/pdf/2612.24215v1) · [Qwen3-VL-4B 起点权重](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)

### 如何造只有一个字段出错的训练例

MIRROR 从 8,000 个匿名来源商品开始，对齐结构化字段与截图两种表示。相似商品图通过 CLIP ViT-L/14 与 FAISS 检索，图像错配从前 10 个近邻取，增加颜色、款式接近造成的难度。其他错配用生成式改写制造，目标字段是标题、卖点或描述。结果有 14,000 训练条目和 2,000 平衡测试条目，各条目可有两种呈现。每轮训练先随机给条目分配一种呈现再喂模型，避免简单把两种版本当两份独立样本。两种输入信息仍可能因为截图排版和 OCR 难度而有差异。

输出中的总体判别（是否错配）和字段分类合并为字段输出，类别为 Not Present、Title、Image、Features、Description。预测具体字段就同时给出了全局判断。模型在字段前输出专用 token `<CONTR>`，提取该位置末层隐状态用于监督对比。这样分类与生成使用相同前缀状态，并能做难例的场景诊断。

![SPOT 区分生成损失与跨样本对比损失](assets/spot-method.png)

原文 Figure 2，PDF 第 4 页。左侧看两条损失如何连到字段输出与专用 token，右侧样本矩阵区分同标签与跨标签配对。模型分类粒度是字段，图中的表示学习也基于该字段标签。[原图页](https://arxiv.org/pdf/2612.24215v1#page=4)

### 多正样本对比损失如何计算

设 $`h_i`$ 为样本 $`i`$ 的专用 token 隐状态，$`z_i=h_i/\|h_i\|_2`$ 为单位向量，$`s_{ij}=z_i^\top z_j`$ 是余弦相似度。$`P(i)`$ 是同字段标签且排除自身的样本，$`N(i)`$ 为异标签样本。温度 $`\tau=0.07`$。原文 Eq. 5 先加总所有正样本的指数权重，再取对数。

```math
\mathcal L_i=-\log
\frac{\sum_{j\in P(i)}\exp(s_{ij}/\tau)}
{\sum_{j\in P(i)}\exp(s_{ij}/\tau)+
 \sum_{k\in N(i)}\exp(s_{ik}/\tau)} .
```

令 $`b_j=s_{ij}/\tau`$，记所有候选 softmax 为 $`p_j`$、只在正样本内归一的概率为 $`p_j^+`$。把损失写成两个 log-sum-exp 的差，导数 $`\partial\mathcal L_i/\partial b_j=p_j-\mathbf{1}[j\in P(i)]p_j^+`$。负样本的梯度为正，分数下降。正样本的梯度非正，但同组里高分正样本可能主导分子。比如把相似度经温度缩放后指数权重简化成两正一负，正样本 4、2，负样本 2，则损失 $`-\log(6/8)\simeq0.288`$。负权重提升至 6，损失升到 $`-\log(6/12)\simeq0.693`$。这是按分子整体比较的目标。

生成损失 $`\mathcal L_{\mathrm{CE}}=-\sum_o\log p_\theta(y_o\mid y_{\lt o},I,T)`$ 为逐 token 交叉熵，$`o`$ 是输出位置，$`T`$ 是元数据文本，$`I`$ 是对应视觉输入。序列也含专用 token。联合损失 $`\lambda\mathcal L_{\mathrm{CE}}+(1-\lambda)\mathcal L_{\mathrm{contrastive}}`$。作者在截图的权重消融报告 $`\lambda=0.8`$ 最佳设置。跨卡收集 $`G\times B`$ 向量，$`G`$ 为卡数、$`B`$ 为每卡 batch，提高少数类遇到正样本的机会。若锚点全局也无同类样本，工程实现可跳过该锚点并记录比例，原文公式无法直接计算空分子。作者使用 Qwen3-VL-4B-Instruct，默认冻结视觉编码器与 MLP 适配器，仅训练语言部分，AdamW，学习率 2e-6，全局 batch 64，8 张 A100 40 GB，未报告完整计费时长。

```text
for epoch in training:
    choose_one_format_per_item(metadata, screenshot)
    for batch in shuffled_items:
        states, token_logits = forward_teacher_forced(batch)
        anchors = normalize(states.at_special_token)
        pool, labels = distributed_gather(anchors, field_labels)
        contrast = logsumexp_all_except_self(pool) - logsumexp_same_class(pool)
        generation = cross_entropy(token_logits, field_output_tokens)
        update(lambda_ce * generation + (1 - lambda_ce) * contrast)
```

### 精度、字段定位和合成数据偏差

![SPOT 结构化商品字段的原文结果](assets/spot-main.png)

原文 Table 3，PDF 第 7 页。先以同骨干「全量语言部分 CE 微调」作对照，再看标签合并与对比损失的增量。全局 Precision 74.8→83.9，F1 71.7→81.4，字段 F1 50.2→66.0。仅合并标签的字段 Precision 为 67.8，完整方法 66.3，合并和对比的收益随指标变动。[原主表](https://arxiv.org/pdf/2612.24215v1#page=7)

![SPOT 截图结果和两种输入格式联合训练比较](assets/spot-ablation.png)

原文 Tables 4–5，PDF 第 8 页。Table 4 固定截图测试，零样本、全语言微调、只合并标签、完整模型的全局 F1 分别为 55.9、84.9、87.0、94.5，字段 F1 分别为 22.8、53.5、64.7、84.0。Table 5 用两组行分别比较截图与元数据测试时的模态专用模型和混合输入训练。应按同一测试呈现形式比较。截图把字号、布局和视觉位置一起引入任务。[截图对照](https://arxiv.org/pdf/2612.24215v1#page=8)

原始商家数据来源匿名，公开代码与检查点未独立核验。人工构造的错配可能留下模板、相似图检索或编辑伪影。作者还报告带 20% 不一致率的小型真实设置，类别比例与平衡合成测试有变化。生产使用还需检查自然错配率、多字段同错、商品近重复和站点切换。输出字段类别可指导人工复核，截图中错误证据框需要另行训练或验证。

<a name="paper-wave"></a>

## 5. WAVe｜按图像动态生成文本编码器的低秩更新

[论文与首发记录](https://arxiv.org/abs/2612.23630) · [原文 v1](https://arxiv.org/pdf/2612.23630v1) · [CLIP 官方介绍](https://openai.com/index/clip/)

### 分类迁移的切入点

预训练 CLIP 把图与候选类别文本编码到同一空间。常规提示调优学习文本提示，静态低秩微调给一类任务学一套共享更新。WaMod 让当前图像在编码类别名之前决定一部分文本编码权重。比如面对航空照片与照片里的宠物，同一文本分类编码器可以选择利用不同的视觉属性。该方法保留图像和文本骨干权重，只训练调制器与低秩投影。任务是监督小样本分类，“模型大小”以 CLIP ViT-B/16 预训练骨干和秩 4 参数化为准。

![WaMod 的两个编码器、调制器和动态权重](assets/wave-method.png)

原文 Figure 3，PDF 第 4 页。下方图像编码器输出视觉 token，调制器用这些 token 更新上方文本编码器的投影。右侧把查询、交叉注意力、前馈、潜在对齐和低秩权重生成展开。最后的语义空间仍用于图文相似度分类。[原图页](https://arxiv.org/pdf/2612.23630v1#page=4)

### 矩阵形状、分类目标与零初始化

设 $`V=E_v(I)`$ 是冻结视觉编码器对图像 $`I`$ 的 token 序列。$`\ell`$ 是文本 Transformer 层，$`s\in\{Q,K,V,O\}`$ 是查询、键、值、输出投影的类型，其中集合中的 V 表示值投影。原权重 $`W^{\ell,s}`$ 尺寸 $`h\times h`$，$`h`$ 是文本隐维度。每个索引用自己的可学习调制查询。查询先对视觉 token 做交叉注意力，再经 FFN 和潜在对齐，得到随输入变化的 $`A_{\ell,s}(V)\in\mathbb R^{h\times r}`$。$`B_{\ell,s}\in\mathbb R^{r\times h}`$ 是对应层和投影类型自己的可学习矩阵，推理时在不同输入间共享。$`r`$ 是低秩瓶颈。

```math
\widetilde W^{\ell,s}=W^{\ell,s}
+\Delta W^{\ell,s},\qquad
\Delta W^{\ell,s}=A_{\ell,s}(V)B_{\ell,s}.
```

矩阵乘积的所有列都是 $`A`$ 的列向量的线性组合，所以秩最高为 $`r`$。取 $`h=2,r=1`$，若当前图片产生 $`A=(2,1)^\top`$，固定 $`B=(0.1,-0.2)`$，增量两行分别是 $`(0.2,-0.4)`$ 和 $`(0.1,-0.2)`$。另一图把 $`A`$ 改为 $`(1,0)^\top`$，只有第一行变化。设 $`G=\partial\mathcal L/\partial\Delta W`$，矩阵微分给 $`\partial\mathcal L/\partial A=GB^\top`$、$`\partial\mathcal L/\partial B=A^\top G`$。当 $`B`$ 零初始化时，起点与冻结骨干输出一致，第一步这个乘积支路的梯度直接流向 $`B`$，待 $`B`$ 非零再流向 $`A`$ 生成器。

在分类阶段，以 $`v`$ 表示图像的全局编码，$`t_c(V)`$ 为将候选类别 $`c`$ 文本通过适配后文本编码器所得编码。$`\tau`$ 是相似度温度。选择高相似度类，通过类监督更新调制器。分类的 softmax 与常规监督损失可写成以下教学形式。

```math
p(c\mid I)=
\frac{\exp(\cos(v,t_c(V))/\tau)}
{\sum_{j}\exp(\cos(v,t_j(V))/\tau)},\qquad
\mathcal L_{\mathrm{cls}}=-\log p(c^*\mid I).
```

$`j`$ 遍历候选类别，$`c^*`$ 是标注类别。该实验使用 SGD、学习率 3e-4、batch 5、余弦学习率调度。11 个数据集用 16-shot 基类数据做 base-to-novel 评测，更新 8000 步。ImageNet 跨数据集迁移设置更新 1600 步。调制器隐维 $`h_p=512`$、秩 4、12 层全调制，单张 RTX 3090，论文对三随机种子平均，未给壁钟与逐图推理开销。

```text
freeze(pretrained_image_encoder, pretrained_text_encoder)
for image, class_id in few_shot_training:
    visual_tokens, image_feature = frozen_image_encoder(image)
    for layer, projection in text_attention_projections:
        factor_a = modulator[layer, projection](visual_tokens)
        delta = factor_a @ factor_b[layer, projection]
        effective_projection[layer, projection] = frozen_weight + delta
    class_features = encode_class_names(effective_projection)
    logits = cosine_similarity(image_feature, class_features) / temperature
    update_modulator_and_factor_b(cross_entropy(logits, class_id))
```

### 主结果、消融和部署代价

![WaMod 与提示调优及动态适配方法的十一数据集原文比较](assets/wave-main.png)

原文 Table I，PDF 第 6 页。左上 Average 看基类 83.68、新类 76.83、调和平均 HM 80.11。HM 用 $`2BN/(B+N)`$，$`B,N`$ 分别为基类和新类准确率，较弱一侧对 HM 影响更大。80.11 对比较方法平均 HM 的相对提升为 5.08%，该比例的分母是竞争方法均值。CLIP、CoOp、MaPLe、FATE 等逐项列出。论文另报在 10 个无额外监督目标数据集准确率平均 67.01%，以及 ImageNet 四个分布转移变体平均 60.76%。[原主表](https://arxiv.org/pdf/2612.23630v1#page=6)

![WaMod 初始化、秩和调制深度的原文消融](assets/wave-ablation.png)

原文 Figure 4 和 Table VII，PDF 第 9 页。上图随机初始化、下图零初始化，比较相同秩后可看出零初始化最佳落在秩 4，随机初始化最佳落在秩 1。右侧 3 层 HM 77.72、12 层 80.11。原文 Table V 还报告只随图生成 $`A`$ 比同时生成 $`A,B`$ 的 HM 高 1.87 点。层数和秩的结论需在固定训练分布及同一骨干下读。[原消融页](https://arxiv.org/pdf/2612.23630v1#page=9)

没有独立核验的官方代码或权重。低秩乘积可避免显式组装全矩阵，推理仍要为每张图重新得到条件化类别文本向量，缓存类别向量的收益会受影响。复现时优先同时报告较静态基线的准确率差、类别数依赖的延迟和峰值显存。分类结果没有覆盖生成式 VLM 的长链推理和工具调用。

## 按问题选精读

- 想减少 2B 或 3B 模型的视觉幻觉，先看同量偏好对和覆盖率消融。[VGDPO](#paper-vgdpo)
- 想让模型自行生成可核验训练题，先比较三角色的奖励和图文镜像。[RuleZero](#paper-rulezero)
- 已有带标注图片，想动态增加组合推理难度，先看课程解锁和匹配基线。[VisualReasoningGym](#paper-gym)
- 想做图文矛盾检测，先看域内错配生成、字段对比和截图迁移。[SPOT](#paper-spot)
- 关心单卡小样本适配，先看低秩更新的形状和文本特征重算。[WaMod](#paper-wave)

## 入门资料

- DPO 从一对采纳和拒绝回答学习相对偏好。可以先读训练输入与目标，再看 VGDPO 的两个负分支。[TRL DPO 文档](https://huggingface.co/docs/trl/dpo_trainer)
- GRPO 让同题多次生成共享一个相对奖励基线，理解组内归一化再看课程采样。[TRL GRPO 文档](https://huggingface.co/docs/trl/grpo_trainer)
- 任务生成、环境采样和课程学习背景。[Lil’Log Meta Reinforcement Learning](https://lilianweng.github.io/posts/2019-06-23-meta-rl/#training-task-acquisition)
- 先用文本类名与图片向量的相似度理解 CLIP 分类，再看低秩更新。[OpenAI CLIP 官方博客](https://openai.com/index/clip/) · [LoRA 原论文](https://arxiv.org/abs/2106.09685)
- 作者实现与项目可核验范围见各论文开头和清单。第三篇作者页提供方法概览与示例，可结合图像环境一节入门。[VisualReasoningGym 项目页](https://research.nvidia.com/labs/lpr/visualreasoninggym) · [RuleZero 项目页](https://yuanzhang.cc/RuleZero)

[检索、去重与代码清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-17/manifest.json) · [原图图号、页码与授权](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-17/assets/SOURCES.md) · [渲染检查](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-17/assets/QA.md)
