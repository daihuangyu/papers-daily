# 2026-12-18 VLM 后训练论文精读

北京时间 2026-12-18 · 检索窗口 2026-11-18 至 2026-12-18 · 5 篇 · 本机补位执行

## 论文速读

### 1. ThinkMorph-MiHa｜看图卡住时，换一种办法再试

同一道题都示范直接回答、文字推理、模型自己画辅助图、调用程序看返回图。再加入少量救场示范，例如裁图没找到目标，就改用生成图标出位置。最后用答对与否强化路线选择。导航题第一步走错后的正确率从 44.7% 升到 65.2%。[跳到精读](#paper-miha)

### 2. MA-OPD｜让 0.8B 学生分别学会看彩色图和热成像

学生先看两张图作答。师生用同一份答案，分别在双图、彩色图、热图和无图四种条件下评分。训练既看哪种图帮了老师，也单独学两种图合用时多出来的作用。在双图目标定位中，学生比普通蒸馏命中更多目标。[跳到精读](#paper-maopd)

### 3. StreamDuo｜回忆过去看简短描述，判断现在看原始画面

一个教师只看较早片段各自的文字描述，另一个只看近期原始帧。先用标准答案检查该由谁教，再让同时看较早与近期画面的学生学答题。实际回答时，学生把历史描述和近期画面合起来看。收益主要来自回溯历史。[跳到精读](#paper-stream)

### 4. MDA｜让图像词元和文字词元各自选该回看的模型层

普通微调后，视觉感知题和推理题可能越来越依赖相近的深层信息。MDA 把模型分成几段，分别用图像和文字生成查询，从前面各段取回有用表示。起步时只轻微介入。在相同 259K 指令数据上，2B 的推理平均从 49.2 升到 53.1。[跳到精读](#paper-mda)

### 5. EventReasoner｜让小模型学会从事件相机的亮度变化里答题

训练先把事件记录画成模型能看的图，再用彩色原图写有单一正确答案、尽量无法靠文字猜中的问题。模型先学答题格式，然后用类别查验和数值误差奖励反复练习。4B 的事件图像验证准确率从监督微调后的 19.10% 提高到 32.00%。[跳到精读](#paper-event)

## 技术精读

五篇均于 2026-12-16 在 arXiv 首发。下文将原论文数值、用于讲解的手算例和复现建议分开。图表按各 v1 PDF 的物理页码定位。

<a name="paper-miha"></a>

## 1. ThinkMorph-MiHa｜视觉想象、工具使用和失败恢复

[论文与首发记录](https://arxiv.org/abs/2612.27115) · [原文 v1](https://arxiv.org/pdf/2612.27115v1) · [作者演示](https://thinkmorph.github.io/miha)

### 同一题的四份示范如何构造

有些题需要对小物体放大，有些题需要在脑中把拼图拼好，也有些题直接读图就行。若训练集 A 总是教剪裁工具，训练集 B 总是教画图，模型可能根据问题写法选路。作者混合独立来源后发现，只把 VStar 问题改成 ThinkMorph 的措辞，模型从 0% 自绘变为 67%。他们在同一题下组织直接回答、文字推理、原生图像编辑、外部工具四种轨迹。9,628 道题共 42,685 条轨迹，95.2% 的题四种路线齐全。任务含 Frozen Lake 导航、VStar 类细粒度搜索、深度比较和拼图。工具轨迹用程序输出图，例如从高分辨率图裁一块。图像生成目标来自可渲染答案或源数据，文字推理由已有轨迹和 GPT-5.2 组织。近重复测试题需排除。

切换轨迹在三类任务中占 3.6%–8.8%。数据构造者根据正确标注识别第一步失败。模型看到工具返回图或失败生成图，需自己从图中指出失败，再走另一条路。失败图作为上下文，训练屏蔽其图像损失。切换方向可以是工具到自绘，也可以是自绘到工具。训练示范里不能把「这一步错了」作为运行时的隐含真值输入。

![同一道 VStar 题的四种路线和切换例](assets/miha-method.png)

原文 Figure 2，PDF 第 2 页。纵向对照同一问题的独立路线。工具调用产生的绿色图是观察，自绘产生的紫色图是模型输出。最后一行看第一张自绘错误后如何改用裁图。[原图页](https://arxiv.org/pdf/2612.27115v1#page=2)

### 文本、自绘和工具回执如何共享一条训练轨迹

$`Q`$ 是图像和问题，$`T=(s_1,\ldots,s_n,a)`$ 是 $`n`$ 个中间步骤与最终答案 $`a`$。每个 $`s_i`$ 可能是文字、模型自绘，或工具调用 $`c_i`$ 和回执 $`o_i`$。$`\hat s_i`$ 是模型实际生成的部分，工具步只包含调用。模型条件概率按链式法则分解。

```math
P_\theta(T\mid Q)=P_\theta(a\mid Q,s_{1:n})
\prod_{i=1}^nP_\theta(\hat s_i\mid Q,s_{\lt i}).
```

$`\theta`$ 为模型参数，$`s_{\lt i}`$ 含已返回的工具观察。交叉熵 $`L_{\mathrm{CE}}`$ 取文本目标 token 的负对数概率，工具调用也算文本。自绘图由 VAE 编码成 $`z`$，高斯噪声 $`\epsilon`$ 和时间 $`t\in(0,1)`$ 构造 $`z_t=(1-t)z+t\epsilon`$。$`t=\sigma(u)`$，其中 $`u`$ 从标准正态抽样。对这条直线随时间求导得目标速度 $`\epsilon-z`$。生成专家 $`v_\theta`$ 从带噪 latent、时间与前文预测速度，平均平方误差 $`L_{\mathrm{MSE}}=\|v_\theta-(\epsilon-z)\|^2`$。总损失 $`L_{\mathrm{CE}}+L_{\mathrm{MSE}}`$，权重均为 1。后续步骤看干净的图像 token。比如 $`z=2,\epsilon=-1,t=0.25`$，混合值 1.25，速度标注 −3，预测 −2 时单维平方误差为 1。只访问干净回执上下文的工具图没有这项损失。

起点 BAGEL-7B-MoT 是 7B 激活、14B 总参数。SFT 更新语言模型两位专家，冻结 ViT 和 VAE 编码器。全任务训练 5 轮、每步 64 条轨迹、学习率 2e-5、10 步预热，4 张 H100 用约 11 小时，约 44 卡时为占用估算。单任务比较按相同步数和 token 预算，结果应与全任务成绩分开读。

RL 从全任务 SFT 开始，12,178 题，16 组×16 条轨迹每步，温度 1。令 $`R_i`$ 为第 $`i`$ 条最终答案的二元验证奖励，$`A_i=(R_i-\bar R)/\sigma_R`$，分母是组内标准差，同分组设零。用新旧文本 token 概率比 $`u`$ 做 $`\min(uA_i,\mathrm{clip}(u,0.8,1.28)A_i)`$，这是 DAPO 式非对称裁剪。正优势的概率比 1.4 则收益最多 1.28 倍优势。工具和自绘图都在采样期间实际产生，但重放时当作观察，只优化文本专家的 rank-64 LoRA，学习率 1e-5，无 KL 惩罚。最多 12 轮、每轮 2,048 新 token，超 40,960 上下文或截断轨迹排除。原文未披露该阶段完整卡时。

```text
for question in train:
    demonstrations = align_four_routes(question, same_visual_input=True)
    add_verified_failure_then_switch(demonstrations)
    sft_update(text_targets, generated_image_targets, context_images)
for question_group in rl_data:
    samples = rollout_with_tools_and_frozen_image_expert(question_group)
    rewards = check_final_answer(samples)
    grpo_text_update(samples.complete_only, rewards, clip=(0.8, 1.28))
```

### 看总平均，也看固定路线和分布外下降

![ThinkMorph-MiHa 的五基准结果与大规模代理参考](assets/miha-main.png)

原文 Table 4，PDF 第 8 页。列为导航、搜索、深度、拼图和分布外拼图，平均 69.7→72.4，HardBLINK 61.8→71.5，VisPuzzle 87.5→95.8，BLINK-J 66.7→60.0。BAGEL 起点 36.5，ThinkMorph 68.8，GPT-5 68.0。Qwen3.8-27B 纯工具代理在作者设置下为 90.6，使用不同规模与推理配置。VStar 的 MiHa pass@1 是八次采样均值，不能当成 pass@8。[原主表](https://arxiv.org/pdf/2612.27115v1#page=8)

![切换示范比例的反事实训练对照](assets/miha-ablation.png)

原文 Table 11，PDF 第 19 页。0%、50%、100% 指构造的切换示范预算比例。VSP 第一条路径错时，正确率 44.7→60.3→65.2，首路径本身正确的样本三种配置均接近 99%。这个条件切片用于区分恢复能力与第一次出图或调用的能力。作者还反复采样以得到指定路线，强制路线结果附带被选中的样本条件和额外推理开销。[原消融表](https://arxiv.org/pdf/2612.27115v1#page=19)

工具集合是手工定义的任务专用操作。分布外下降及原文按路线报告的失衡提示，二元终局奖励会改变技能和路线频率。可以先复现同题多路线与只加切换示范的正交对照，同时记录调用预算、首步失败率和失败后正确率。作者页有示例，数据与模型标为待发布，专用代码未独立核验。

<a name="paper-maopd"></a>

## 2. MA-OPD｜把跨传感器蒸馏拆成单模态和相互作用

[论文与首发记录](https://arxiv.org/abs/2612.26839) · [原文 v1](https://arxiv.org/pdf/2612.26839v1) · [0.8B 起点权重](https://huggingface.co/Qwen/Qwen3.5-0.8B)

### 学生先采样一次，师生按四种观察重打分

可见光图带颜色、纹理，热像反映热信号。联合输入有时会干扰 9B 教师，尤其当某个传感器严重劣化时。从联合预测直接蒸馏，学生可能学习到这种干扰。作者用有 RGB-T SFT 初始化的 Qwen3.5-0.8B，在对齐彩色与热图的输入上生成一个回答，只对这组 token 前缀评分。冻结教师是 Qwen3.5-9B。同一个问题和同一个前缀下，两个模型各做联合 RT、彩色 R、热成像 IR、无图 L 条件的前向打分。四次重新评分共用一个 rollout，训练计算仍包括额外前向与学生反传。

![MA-OPD 在同一条学生轨迹上做四种条件评分](assets/maopd-method.png)

原文 Figure 2，PDF 第 3 页。先沿中间固定同一自采样轨迹，再看四行不同的传感器条件。右侧三条损失分别处理联合分布、可靠单模态贡献、无法相加的交互项。[原架构图](https://arxiv.org/pdf/2612.26839v1#page=3)

### Shapley 型权重如何得到，损失分别匹配什么

设 $`X\in\{T,S\}`$ 指教师或学生，$`p_X^m`$ 是条件 $`m`$ 下的完整 next-token 分布，$`g_{X,t}^m=\log p_X^m(y_t)`$ 是采样到的 token $`y_t`$ 的对数概率，统一前缀。以下省略位置 $`t`$。单独加入模态 $`m`$ 的分数变化为 $`M_X^m=g_X^m-g_X^L`$。已看到另一模态 $`\bar m`$ 时的边际为 $`g_X^{RT}-g_X^{\bar m}`$。两种加入顺序等概率，平均得到

```math
a_X^m=\tfrac12[(g_X^m-g_X^L)+(g_X^{RT}-g_X^{\bar m})],
\quad w^m=\frac{[a_T^m]_+}{[a_T^R]_++[a_T^{IR}]_++\epsilon}.
```

$`[z]_+`$ 为正部，$`\epsilon`$ 防除零，$`w^m`$ 由冻结教师提供，且只用于单模态 KL。将 $`a_X^R+a_X^{IR}`$ 展开，两种单独预测相消，得到 $`g_X^{RT}-g_X^L`$。和为联合输入相对无图的贡献，但裁剪后权重只表达教师对已采样 token 的正贡献。这里是模型内部函数的归因。对齐视角或环境遮挡仍需独立实验证明传感器真实可靠性。

记 $`D^m=D_{\mathrm{KL}}(p_T^m\|p_S^m)`$，即教师分布对 $`\log(p_T^m/p_S^m)`$ 的词表期望。正向 KL 的梯度鼓励覆盖教师给概率质量的候选。令 $`I_X=g_X^{RT}-g_X^R-g_X^{IR}+g_X^L`$，由减去两个单模态增益可得。正、负交互都可以学习。

```math
\begin{aligned}
L_{\mathrm{joint}}&=\mathbb E_t D^{RT},\\
L_{\mathrm{MSD}}&=\mathbb E_t\sum_{m\in\{R,IR\}}
\big[w^mD^m+(M_S^m-M_T^m)^2\big],\\
L_{\mathrm{CID}}&=\mathbb E_t(I_S-I_T)^2,\qquad
L=L_{\mathrm{joint}}+L_{\mathrm{MSD}}+L_{\mathrm{CID}}.
\end{aligned}
```

$`\mathbb E_t`$ 对有效输出 token 取均值。比如老师在无图、彩色、热像、联合条件下的对数概率分别 −3、−2、−2.6、−1.3。彩色归因为 $`(1+1.3)/2=1.15`$，热像为 $`(0.4+0.7)/2=0.55`$，权重约 0.676 和 0.324，交互 $`I_T=0.3`$。若学生交互 −0.1，该 token 的 CID 为 0.16。这个例子分别对齐整个词表的分布和一个实际 token 的变化，两个监督量尺度不同。

```text
for rgb, thermal, question in paired_examples:
    tokens = student.sample((rgb, thermal), question, max_new_tokens=32)
    conditions = [(rgb, thermal), rgb, thermal, no_image]
    teacher_scores = frozen_teacher.rescore(conditions, question, tokens)
    student_scores = student.rescore(conditions, question, tokens)
    weights = positive_teacher_attribution(teacher_scores).detach()
    update(joint_forward_kl(teacher_scores, student_scores)
           + modality_loss(weights, teacher_scores, student_scores)
           + interaction_squared_error(teacher_scores, student_scores))
```

训练采用 RGBT-GroundBench 和 DV 的 2,048 样本，64 次更新、batch 32、AdamW、BF16、学习率 2e-6、最多 32 个输出 token。未披露训练 GPU 型号、总时长或完整 SFT 成本。论文另报单 A100、BF16、batch 1、32 token 上限、四次预热的推理实测，原 0.8B 为 1.93 GiB 与 0.390 秒，MA-OPD 为 2.36 GiB 与 0.369 秒。没有额外可学习推理参数也可能有不同的实际显存占用，计量条件见 Table 4。

### 收益集中在定位，问答收益有限

![MA-OPD 的双图模型与蒸馏基线比较](assets/maopd-main.png)

原文 Table 1，PDF 第 6 页。五项宏平均标准 OPD 48.53、Vision-OPD 54.94、S-OPD 55.97、MA-OPD 58.11。RGBT-GroundBench 定位 S-OPD 61.02→65.09，Degraded-1K 51.80→55.30，LasHeR 13.39→16.86。DV-500 问答则 90.80→90.60，RGB-Th 62.83→62.70。定位指标为 IoU 至少 0.5 的比例，问答使用不同的准确率定义。[原主表](https://arxiv.org/pdf/2612.26839v1#page=6)

![MA-OPD 的模态消融与五个数据集的多模态分数](assets/maopd-ablation.png)

原文 Table 2 和 Figure 3，PDF 第 7 页。优先对比同 SFT 初始化的双图列，RGBT-GroundBench 完整 65.09，去交互 63.21，去单模态 61.35，四条件基线 RGB-T OPD 53.50。下图每组为教师、SFT、标准 OPD 和完整方法，紫值是双图。先对同一数据集的刻度，才能比较单图与双图各自的变化。[原消融页](https://arxiv.org/pdf/2612.26839v1#page=7)

专用作者代码和检查点未独立核验。四种条件的聊天模板、填图顺序和对齐坐标是复现关键，尤其单图分支不能因为编号或位置移位泄漏额外信息。实验主要涉及配准 RGB-T 与短框坐标输出。可先在相同样本上测四条件对数分差、遮盖无效 token、检查模态权重对预定义劣化的响应，再做训练。

<a name="paper-stream"></a>

## 3. StreamDuo｜让历史回溯与实时视觉各有老师

[论文与首发记录](https://arxiv.org/abs/2612.26075) · [原文 v1](https://arxiv.org/pdf/2612.26075v1) · [项目演示](https://polyu-vclab.github.io/StreamDuo-page/) · [作者代码](https://github.com/PolyU-VCLab/StreamDuo)

### 哪些视觉信息需要保留成图，哪些可以写成字

流式答题只看查询时刻之前的画面。同一题如果问「刚才屏幕上是什么字」，需要近期原帧。如果问「几分钟前打开过哪扇门」，可能历史摘要就够。直接把更多旧帧拼进上下文，会与近期帧竞争注意力。设查询时刻 $`t`$，$`Q_t`$ 为问句、$`R_t`$ 为近期帧、$`H_t`$ 为早期抽样帧，二者互斥。冻结同一基座 $`\theta_0`$ 作为描述器 $`C_{\theta_0}`$，把早期切为有时间顺序的片段 $`H_{t,j}`$，其中 $`j`$ 是片段编号，历史摘要 $`M_t=[C_{\theta_0}(H_{t,1}),\ldots,C_{\theta_0}(H_{t,J_t})]`$。$`J_t`$ 为截至 $`t`$ 的片段数。各片段独立写，避免把前段错误描述传给后段。查询前可增量构建，作者的问答延迟排除了这部分费用。

学生训练输入 $`(Q_t,H_t,R_t)`$，即旧帧与新帧的原始双流。两个教师都是同初始化冻结 VLM，历史教师输入 $`(Q_t,M_t)`$，当前教师输入 $`(Q_t,R_t)`$。推理时去掉两个教师，学生读摘要加近期帧。主实验使用 Qwen3-VL-Instruct 4B、8B。对每个带真值问题，从历史描述、近期帧、两者联合三个条件得到是否答对 $`(b_H,b_R,b_C)`$。仅保留联合答对且至少一个单视角正确的题。$`(1,0,1)`$ 只交给历史教师，$`(0,1,1)`$ 只交给近期教师，$`(1,1,1)`$ 两者各占一半。历史与近期必须合起来才会的 $`(0,0,1)`$ 被过滤。这是可验证选择的好处，也是训练支持集的边界。

![StreamDuo 的四部分原图](assets/stream-method.png)

原文 Figure 2，PDF 第 5 页。左上是历史描述和实时原帧，左下是冻结的两种教师如何监督同一个完整视频输入学生。右侧是路由过滤与 56K 数据结构。注意训练和测试时学生读到的历史表示不同。[原架构图](https://arxiv.org/pdf/2612.26075v1#page=5)

### 蒸馏位置、KL 方向和双教师算例

对数据项 $`z`$，在第一答案位置对词表 $`\mathcal V`$ 取分布 $`p_S(v\mid z)`$ 与 $`p_{T,j}(v\mid z)`$，$`v`$ 是 token，$`j`$ 是选定的教师视图。$`\mathcal T_z`$ 表示有效教师集合，$`\mathrm{sg}`$ 截断教师梯度。按原论文方法，学习目标是首个答案位置的逆向 KL。复现时不要拿长自由文本全部 token 的蒸馏成本代入。

```math
L=\mathbb E_z\frac{1}{|\mathcal T_z|}\sum_{j\in\mathcal T_z}
\sum_{v\in\mathcal V}p_S(v\mid z)
\log\frac{p_S(v\mid z)}{\mathrm{sg}[p_{T,j}(v\mid z)]}.
```

从定义展开，两教师等权时，目标是学生的负熵项减去老师对数概率的均值。令 $`g_v=\sqrt{p_{T,H}(v)p_{T,R}(v)}`$ 并把 $`g`$ 归一化，就得到和原目标仅差常数的逆向 KL。比如二选一，历史教师 $`(0.9,0.1)`$、当前教师 $`(0.6,0.4)`$，几何均值约 $`(0.735,0.200)`$，归一后约 $`(0.786,0.214)`$。等权概率平均则 $`(0.75,0.25)`$。这是固定两分布、学生可自由选分布下的教学推导，实际共享参数受数据和其他样本约束。如果两个老师都极少给某个答案概率，逆 KL 会更重罚学生在该答案放质量。

数据集 StreamDuo 56K 含 56,081 条筛后问答，来自 LLaVA-Video、LongVideo-Reason、NExT-QA 等公开源。历史单路 9,813、实时单路 28,244、双路 18,024。训练采用语言侧 LoRA rank 16、scale 32、AdamW、峰值学习率 2e-5、余弦退火、有效 batch 64、一轮、种子 42。论文未报告训练卡时或历史字幕全量预处理总成本。

```text
for example in public_timestamped_qa:
    history, recent = prefix_split(example.video, example.query_time)
    captions = independent_clip_captions(history)
    validity = verify_views(example.answer, captions, recent, captions + recent)
    views = choose_teacher_views(validity)
    if not views:
        continue
    student = answer_first_token_distribution(history + recent, example.question)
    teachers = [frozen_distribution(view, example.question) for view in views]
    update_lora(mean(reverse_kl(student, teacher) for teacher in teachers))
```

### 把输入表示的收益与蒸馏的收益相互对照

![StreamDuo 的 OVO-Bench 主结果](assets/stream-main.png)

原文 Table 1，PDF 第 7 页。按即时感知和历史回溯两组读，4B 在相同摘要输入条件下无蒸馏 69.73→72.65，8B 71.77→74.51。4B 历史组 57.94→63.19，实时组 81.51→82.12。8B 历史组 60.77→66.47，实时组 82.77→82.55。基线采帧保留方式有差异，例如 4 帧 SimpleStream 8B 平均 67.53，不能归结为纯训练收益。[原主表](https://arxiv.org/pdf/2612.26075v1#page=7)

![StreamDuo 教师视图对照与跨骨干迁移](assets/stream-ablation.png)

原文 Tables 5–6，PDF 第 10 页。4B 只用历史、实时或联合老师的 OVO-Bench 分别为 70.17、69.73、71.37，双老师 72.65。对应 StreamingBench 为 77.66、82.15、81.95、82.67。右表 Qwen3-VL-2B 在相同摘要管线 64.83→67.14。第 9 页 Table 4 的 360 秒样例按十次平均，预计算摘要条件下 StreamDuo-8B 首 token 0.65 秒、总问答 0.68 秒，对照 4 帧 SimpleStream 为 0.64、0.65 秒。若摘要要在线现生成，还需另计这一阶段。[原消融页](https://arxiv.org/pdf/2612.26075v1#page=10) · [原延迟表](https://arxiv.org/pdf/2612.26075v1#page=9)

作者提供数据构造、第一答案蒸馏和评测入口。复现应保证所有分支按查询时间截断、相同视频去重，并单记字幕生成耗时及历史缓存大小。历史描述可能遗漏细小文字、把事件说错，也可能在字段变动后需要淘汰。两视图均失败却联合能答对的题被剔除，本文结果不能直接说明这种互补题变好了。

<a name="paper-mda"></a>

## 4. MDA｜让视觉和文本各自检索有用的历史网络层

[论文与首发记录](https://arxiv.org/abs/2612.26203) · [原文 v1](https://arxiv.org/pdf/2612.26203v1) · [Qwen3-VL-2B 起点权重](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)

### 只用通用指令监督，改哪一处能提升推理

作者用公开 LLaVA-instruct-mix-VSFT 的 259K 通用图文指令，没按推理题筛选或加入 CoT。观察到普通 SFT 后深层图像与文本表示的 CKA 变高，且推理题与感知题的层贡献分布更像。其假设是，读图、读字与组合推理需要不同深度的证据。作者将 28 层 2B 骨干分为四块，每块七层，让当前块输出根据各模态上下文检索先前块状态。该方法仍用 LoRA 微调注意力和 MLP 投影，MDA 是额外侧路。

![MDA 的跨层检索及模态拆分机制](assets/mda-method.png)

原文 Figure 1，PDF 第 2 页。左两图对比直接传递残差与按深度取回历史表示。中图两支分别产生视觉、文本深度查询。右图 CKA 描述表示相似，routing swing 描述两类任务的深浅分配差异。两项都是机制探针，最终比较见主表。[原图页](https://arxiv.org/pdf/2612.26203v1#page=2)

### 形状、深度 softmax 和为什么有一个块数系数

设 $`L`$ 为总层数、$`K`$ 为块长、$`B=L/K`$ 为块数。$`H_j[i,t,:]`$ 是块 $`j`$ 的样本 $`i`$、token $`t`$ 的 $`d`$ 维状态。对当前块 $`b`$，用布尔掩码 $`M^{m}_{it}`$ 标记模态 $`m`$ 的位置，$`c_i^m=\sum_tM^{m}_{it}H_b[i,t,:]/(\sum_t M^{m}_{it}+\epsilon)`$。$`m`$ 可取视觉或文字，$`\epsilon`$ 避免空掩码除零。每种模态独立学习两层线性瓶颈 $`q_i^m=W_2^mW_1^m c_i^m`$，矩阵尺寸分别 $`d\times r_b`$ 与 $`r_b\times d`$。$`r_b`$ 是瓶颈宽度。用查询与 RMSNorm 后的历史块状态作点积，沿块编号归一化，对未归一化的原值加权。

```math
\begin{aligned}
s^m_{itj}&=\langle q_i^m,\mathrm{RMSNorm}(H_j)[i,t,:]\rangle,\\
\pi^m_{itj}&=\frac{\exp s^m_{itj}}{\sum_{k=1}^b\exp s^m_{itk}},\\
A^m_{it}&=b\sum_{j=1}^b\pi^m_{itj}H_j[i,t,:].
\end{aligned}
```

$`k,j`$ 都是可读的块下标。因 $`\pi`$ 对深度求和为 1，均匀深度权重会在乘 $`b`$ 后还原 $`\sum_j H_j`$，保留一种类似累积残差的尺度。$`g_b^m=\sigma(\alpha_b^m)`$ 是该块该模态的标量门，初值 $`\alpha_b^m=-2`$ 对应约 0.119。输出 $`(1-g_b^m)H_b+g_b^m A^m`$，再按 token 模态掩码拼回统一序列。手算一个维度，历史值 1、3，权重 .25、.75，当前值 3。聚合 $`2(0.25+2.25)=5`$，门设 .12 时输出 $`0.88\cdot3+0.12\cdot5=3.24`$。注意乘块数后模块能放大幅值，门控和同尺度消融是必要对照。

训练是标准 SFT，常见目标 $`-\sum_{t\in\mathcal A}\log p_\theta(y_t\mid y_{\lt t},I,Q)`$，$`\mathcal A`$ 为受监督的输出位置。作者保留预训练骨干，训练 LoRA 与新路由参数。以 2B 的 $`d=2048,r_b=128,B=4`$，两模态各有降维和升维矩阵，参数量 $`4dr_b+2B=1{,}048{,}584`$，约占 2B 的 0.05%。这不等于所有可训练参数，也不代表 KV 或历史状态显存开销为零。2B 的 LoRA rank 64、scale 128、dropout .05，AdamW、batch 16、BF16、序列 2,048、一轮、预热 3%、学习率 5e-6。原文未给训练卡数、总时长或推理基准延迟。

```text
history = []
for block in transformer_blocks:
    current = block(sequence)
    history.append(current)
    for modality in (image_tokens, text_tokens):
        query = projection[modality](masked_mean(current, modality))
        scores = dot_against_normalized_blocks(query, history)
        aggregate = len(history) * depth_softmax_weighted_sum(scores, history)
        output[modality] = gated_blend(current, aggregate, modality)
    sequence = splice_by_token_modality(output)
update_with_supervised_token_cross_entropy()
```

### 对照、消融与实现风险

![MDA 的六基准同协议比较](assets/mda-main.png)

原文 Table 1，PDF 第 5 页。三推理与三感知任务分别宏平均。冻结基座分别 47.3、80.9，普通 SFT 49.2、79.9，LoRA-MoE 51.9、80.1，MDA 53.1、80.3。MathVista 54.4→61.3 是主要提升之一，TextVQA 77.3 持平。各方法同数据和直答评测，参数预算仍随 PEFT 方法不同，解释时直接看相应配置。主表是单次结果。[原主表](https://arxiv.org/pdf/2612.26203v1#page=5)

![MDA 的共享查询、固定查询和瓶颈消融](assets/mda-ablation.png)

原文 Table 2，PDF 第 6 页。默认推理平均 53.1，共享查询 50.9，固定查询 50.4，token 级无块结构 50.4，瓶颈 256 为 51.7。摘掉模态拆分后 MMMU 反而 44.6→46.5。作者还在 8B 和 OneVision-7B 报推理平均 64.9→66.0 和 54.8→56.3。跨骨干下的进步幅度较小，因此单看主模型的平均收益容易高估通用幅度。[原消融表](https://arxiv.org/pdf/2612.26203v1#page=6) · [跨骨干原表](https://arxiv.org/pdf/2612.26203v1#page=9)

未独立找到专用训练代码与权重。重建时优先确认模态池化是否遵循自回归的可见前缀，避免 teacher forcing 时把将来答案 token 纳入当前查询，并测逐 token 解码与整序列重放的一致性。这是面向复现的检查，论文未提供实验证据表明有泄漏。还应记录跨块状态保存、KV cache 实现和输出域变化。

<a name="paper-event"></a>

## 5. EventReasoner｜用可验证的奖励微调事件视觉

[论文与首发记录](https://arxiv.org/abs/2612.26759) · [原文 v1](https://arxiv.org/pdf/2612.26759v1) · [代码与两份数据清单](https://github.com/GregXu247/EventReasoner)

### 什么是事件图像，怎么确保题目需要看图

普通帧传感器定时读出整个画面。事件传感器在局部亮度变化超过阈值时提供位置、时间和正负两种变化方向。作者把 N-ImageNet 的约 50 ms 事件在像素上累积，正事件用红色、负事件用蓝色，构成 640×480 图像，约 300 个视觉 token，再输入 Qwen3-VL-4B。虽然原始事件时间分辨率很高，此分支的模型只见聚合结果。视频分支切成 32 个约 25 ms 的事件小段，逐段输出 288×224 图像并按时间排序，共约 1,008 个视觉 token。

题目生成只在建设数据时访问对照 RGB。GLM-5.3-Flash 依据图、类名和定义写「用途和动作推断」「位置和关系」「直接识别」三个层级之一，禁止直接写出类别、同义词、上位词和颜色。第二阶段删掉图中不可见或线索有误的问法。再让只有题干和 1,000 个候选类的 DeepSeek-V4.1-Flash 猜。猜中就降低提问层级后重写，反复失败替换同类别图片。最终训练 20,000、验证 4,000，各类 20/4 条。三层共 3,228、15,104、5,668 题，验证用重标的 ReaL 纠正部分类别并人工检查疑似有歧义的问题。作者用同一文字模型再追问三次，21,717 道始终猜不中。该筛选对其他文本模型的泛化另需评估。

![EventReasoner 的数据分层和组内奖励流程](assets/event-method.png)

原文 Figures 2–3，PDF 第 2 页。上图内外环是训练与验证题类型，RGB 小图用来帮助读者理解形状，模型输入是画出的事件图。下图看同一事件题采多条答案，只有通过类别核验的回答得到正奖励，梯度作用在语言 LoRA。[原图页](https://arxiv.org/pdf/2612.26759v1#page=2)

### 为什么先 SFT，再用二元与近似数值奖励

SFT 用真实类别作为输出，优化回答 token 交叉熵，让起点适应事件纹理，提高组中至少一个正例的概率。将初始 rank-8 LoRA 用三轮 SFT 后合并，然后新挂 rank-8 LoRA 做 GRPO，视觉编码器冻结。事件图像的回答先小写并替换标点为空格，命中类名整词片段或恰好等于类名则 $`r_i=1`$，否则 0。$`i`$ 是第 $`i`$ 条采样。速度方向分类对七个方向类精确匹配。计数和距离的正参考值 $`a`$ 与解析的有效预测 $`\hat a`$ 采用下面的比例奖励。无效解析给 0。

```math
r(\hat a,a)=
\left(\frac{\min(\hat a,a)}{\max(\hat a,a)}\right)^4
=\exp\big(-4|\log(\hat a/a)|\big),\quad a,\hat a>0.
```

后一个等号是本文推导，等价于对数空间的绝对误差。比如参考 10，预测 8 奖励 $`0.8^4=0.4096`$，预测 12.5 奖励也是 0.4096。预测 5 则 $`0.5^4=0.0625`$。这样奖励可区分都未完全答对的组，较近答案的增益更明显。文中给出的公式对双方同为零的边界没有直接定义，做数值解析时需检查官方 reward 实现及数据范围。方向、计数验证要求精确，距离验证容许相对误差 0.1，区分训练塑形与验证打分。

设 $`\bar r`$、$`\sigma_r`$ 是同题 $`G=8`$ 条采样的均值和标准差，$`A_i=(r_i-\bar r)/\sigma_r`$，同分组无相对信号。组内若奖励为 1、1、0、0，忽略稳定项、用总体标准差，优势为 1、1、−1、−1。概率比 $`\rho_i`$ 为新策略相对采样策略给该答案的比，示意损失为

```math
L=-\mathbb E_i\min\big(\rho_i A_i,
  \mathrm{clip}(\rho_i,0.8,1.2)A_i\big)
  +\beta D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}}).
```

$`\pi_{\mathrm{ref}}`$ 是 SFT 参考，$`\beta=0.04`$ 控制漂移。训练实现里 token 级概率与规约以作者代码为准；上式用于解释原图的轨迹级写法。每步四题、每题八条，学习率 2e-6、温度 1，图像 RL 共 30,000 步，按每步 32 条估算约 96 万条采样。视频用 EventMind，1,197 场景 78,118 训练题、133 场景 9,514 验证题，1 轮 SFT、7,000 步 RL。硬件和训练总时长未披露，不能由生成条数推算 GPU 小时。

```text
questions = build_tiered_questions(rgb_reference, category_labels)
questions = filter_text_only_guessing_and_validate(questions)
images = render_event_polarities(recordings)
sft = fit_lora(images.train, questions.train, label_answers)
for question, event_observation in training:
    group = sample_from_current_policy(question, event_observation, count=8)
    reward = verify_by_answer_type(group, reference)
    advantage = group_relative_advantage(reward)
    update_language_lora(group, advantage, frozen_reference=sft)
```

### 为什么奖励边界比更长的推理更重要

![EventReasoner 在事件图、事件视频及训练阶段上的原表](assets/event-main.png)

原文 Tables I–III，PDF 第 3 页。事件图基座 5.28%、仅 SFT 19.10%、直接 RL 7.38%、SFT 后 RL 32.00%。原因之一是基础策略生成正确类名的概率太低，GRPO 收不到足够的组内差异。视频对比 SFT→SFT+RL 总分 23.45→28.05，计数 52.81→65.07、距离 12.60→17.59、方向 43.42→45.78。模型从 RGB 预训练出发，SFT 提供传感器适应，不能把全部提升归给奖励。[原主表页](https://arxiv.org/pdf/2612.26759v1#page=3)

![EventReasoner 的训练步数曲线与奖励消融](assets/event-ablation.png)

原文 Figure 4、Table IV，PDF 第 4 页。左图横轴更新步数、纵轴验证准确率，两条曲线分别允许或要求显式思考；图像成绩在约 24,000 步后接近 32%，带思考标签的变体低 1.3–4.3 点。右表是中途固定训练预算后的奖励消融，图像标签匹配 27.10 对精确匹配 26.15，视频比值奖 26.35 对相对误差奖 25.87。作者另试给上位类 0.5，模型学会枚举泛化类名，准确率跌到 0%。这是奖励可被投机利用的直接例子。[原消融页](https://arxiv.org/pdf/2612.26759v1#page=4)

官方树可见两套 JSONL、构造过滤、SFT 入口与 GRPO 奖励插件。事件原始数据许可和重建需独立获取。类名匹配可能接受冗长枚举或忽略否定语义，故宜同时记录严格答案、重复词比例和不同文字模型的盲测。N-ImageNet 单帧聚合与原生连续事件流保留的信息不同，真实动态场景要单独测。

## 按问题选精读

- 工具裁图失败后怎样教模型换路？[ThinkMorph-MiHa](#paper-miha)
- 想针对两个传感器蒸馏 0.8B 学生？[MA-OPD](#paper-maopd)
- 想让小模型读长流式视频并兼顾即时感知？[StreamDuo](#paper-stream)
- 只有通用指令数据，该怎样在小骨干内分配视觉与推理深度？[MDA](#paper-mda)
- 小模型如何用可验证奖励适应事件相机？[EventReasoner](#paper-event)

## 入门资料

- **先读基础。** Transformer 中的矩阵形状与注意力，适合配合 MDA 的跨块 softmax 阅读。[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- **理解训练反馈。** 看同题多次生成如何得到组内优势，以及概率比如何裁剪。[TRL GRPO 官方文档](https://huggingface.co/docs/trl/grpo_trainer)
- **理解蒸馏。** 围绕同前缀上的分布比较，可以先读前向 KL、逆向 KL 和 on-policy 的定义。[On-Policy Distillation 原论文](https://arxiv.org/abs/2306.13649)
- **看作者示例。** 自绘与工具换路可对照真实演示，流式摘要图可对照项目页的证据路由。[MiHa 作者页](https://thinkmorph.github.io/miha) · [StreamDuo 作者页](https://polyu-vclab.github.io/StreamDuo-page/)
- **看视觉输入。** 先认识事件相机怎么输出变化，而后对照本文事件帧渲染。[苏黎世大学事件视觉入门资料](https://rpg.ifi.uzh.ch/ev-benchmarks.html)

[检索、去重及代码核验](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-18/manifest.json) · [原图裁切来源](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-18/assets/SOURCES.md) · [渲染检查](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-18/assets/QA.md)
