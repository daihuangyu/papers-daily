# 2026-12-08 VLM 后训练论文精读

## 论文速读

### 1. 按回答长度选教师｜放大细节前，先想想会不会裁掉证据

同一张大图，读小物体上的字和比较两个物体的位置，应该用不同视野。学生先从降质整图答题。每批回答最短的一部分交给看目标裁图的老师，其余交给看清晰整图的老师。无论分给哪位，老师都逐词评估学生自己写出的答案。

短回答往往围绕单个目标，长回答更常提到框外物体。用长度选视野，不需要再跑一个模型判题，也减少了裁图教师给框外证据错误打分的机会。[精读](#paper-crop)

### 2. FT-GRPO｜结果打平时，怎样挑出更值得学习的回答

强化学习有时给多条回答相同分数，例如它们全答错，虽然有的认真核对了图，有的反复念同一段。作者用基座模型的注意力数据训练一个小预测器，辨别回答何时还在利用图片。然后只在同分回答内用它排先后，限制调整幅度。

这样，原奖励较高的回答仍排在较低的前面。论文看到重复和截断减少，单纯偏好短答也能止住一部分循环，但容易伤到需要多步推理的题。[精读](#paper-faith)

### 3. 两词元指点｜每个坐标只写一个词，模型还会不会正常聊天

通用视觉模型已经能指出某个目标，却常用一串标点和数字写坐标。作者给横纵坐标各用一个专用词，让模型从约五万条公开定位样本学这种写法，并用邻近位置也得小分的目标教它容忍微小偏移。解码时也综合邻格概率，按规则决定继续报点还是结束。

只教指点会让原本会的问答和工具调用退化。再用原模型自己的普通回答混合定位题复习，能恢复很多通用技能。这个方法对连续报许多点尤其节省解码时间。[精读](#paper-point)

### 4. Blind RL｜训练时把图拿掉，为什么看图考试也可能涨分

作者把同一批训练题分成两路。一组保留图，另一组全程只看问题文字，但两组都用同样的答案评分训练，考试时都恢复图片。他们再造三类小题，分别让文字足够、文字有误导、文字几乎没用，观察提升来自哪里。

即使训练时没图，模型也能在考试时少卡在重复推理里、更多给出有效答案。但是文字提示与图冲突时，去图训练会放大错误捷径。单看榜单涨分，无法知道模型是否更会看图。[精读](#paper-blind)

### 5. UrbanAtlas｜先拆成可检查的小动作，再判断城市变化

给模型几张不同时期的街景或卫星图，它要比较改了什么、哪个时期变化最大。作者让模型先写下要做的操作，再逐项给出中间观察和最后答案。操作在模型内部完成，类似自己按步骤走一遍检查表。

训练给格式、步骤选择、中间结果和答案各打分，还根据练习数据上哪些分项更能区分好回答来调整权重。精读里特别区分这种内部检查和真正访问外部地图或检索接口。[精读](#paper-urban)

## 技术精读

选题窗口为 2026-11-08 至 2026-12-08。日报按北京时间归档，论文日期采用已核实的 arXiv v1 UTC 提交日，并检查会议或项目入口是否有更早公开记录。实验数字为论文所报，算例与推导为本文补充。图号及页码以固定 v1 PDF 的物理页为准。

<a name="paper-crop"></a>

### 1. When the Crop View Becomes Privileged｜按生成长度决定教师看整图还是裁图

2026-12-04 v1。实验用 Qwen3.5 2B、4B、9B。问题是局部放大能提高细节可读性，却可能删掉推理所需的比较对象。学生回答来自有上下文的整图，若裁图教师也要为这句话逐词评分，就可能惩罚合理的框外提及。[论文](https://arxiv.org/abs/2612.07441) · [固定原文](https://arxiv.org/pdf/2612.07441v1)

#### 一次 rollout，只选择一种教师视野

![两题的学生推理和裁图范围](assets/crop-method.png)

图 1-1（原 Figure 1，p.2）。紫色虚框是教师裁图窗口，蓝色是真值框及关于目标的词，橙色标出窗口外的区域词。短轨迹只需要目标，长轨迹也会用到下方植物和雪。图上的框和文字颜色为论文说明用途，推理阶段无需标框。[原图](https://arxiv.org/pdf/2612.07441v1#page=2)

学生图由原图按 0.3–0.6 的均匀比例缩小，另以概率 0.5 加高斯噪声。教师用同权重系的指数移动平均副本。两种允许的教师输入是清晰原图、含真值框的裁图。裁窗宽高约原图一半，在包含框的位置均匀选一个并不放大；约 7% 的大框则用保持原图宽高比的最小可含窗口。统一清理约 10% 题中会随视图改变含义的图像侧方指称，保留以物体为参照的关系。每题固定一次窗口，所有同题轨迹共享选中的教师。

令 $`i`$ 为本批题，$`\ell_{ij}`$ 为其第 $`j`$ 条生成长度，$`n=8`$，$`B`$ 是题数，$`s=0.35`$ 是裁图题比例。$`\mathrm{rank}_B`$ 为按均长升序的组内排名，从 1 开始。$`\theta,\bar\theta`$ 是学生和 EMA 老师参数。写成通用 EMA 更新，$`\eta=0.05`$。$`P,Q`$ 为在同一学生前缀下教师/学生的下一词分布，下面是 0.5 混合的 JS 形式。论文实现对 Top-100 词元计算，正文未完整披露候选集并集和截断重归一化细节。

```math
\begin{aligned}
\bar\ell_i&=\frac1n\sum_{j=1}^{n}\ell_{ij},&
g_i&=\mathbf{1}[\mathrm{rank}_B(\bar\ell_i)\le\lceil sB\rceil],\\
\bar\theta&\gets(1-\eta)\bar\theta+\eta\theta,&
M&=(P+Q)/2,\\
D_{\mathrm{JS}}(P,Q)&=\tfrac12 D_{\mathrm{KL}}(P\Vert M)
                       +\tfrac12 D_{\mathrm{KL}}(Q\Vert M).
\end{aligned}
```

$`g_i=1`$ 用裁图，否则原图。$`D_{\mathrm{KL}}(P\Vert M)=\sum_k P_k\log(P_k/M_k)`$；训练按学生采样前缀逐词匹配，冻结教师，不反传长度排名，也没有 RL 奖励。**手算。** 4 道题的均长是 60、190、80、120，则 $`\lceil0.35\times4\rceil=2`$，第一和第三题用裁图。向上取整仅用于这个算例，实际切分边界按训练实现。若某处简化后双方对两个词的概率分别是 (0.8,0.2) 和 (0.4,0.6)，均值 (0.6,0.4)，两方向相对均值的 KL 约 0.0915、0.0811，JS 约 0.0863。**本文推导。** 对称地混合两方可统一度量分歧，但对被裁掉内容产生的分歧，下降的 loss 不保证答案更好，因此关键在教师输入。

```text
for prompts in batches:
    paths = student.sample(degraded_images(prompts), count=8)
    crop_group = shortest_mean_length_questions(paths, fraction=0.35)
    for question, path_set in grouped(paths):
        teacher_image = crop(question) if question in crop_group else original(question)
        teacher_scores = ema_teacher.score(path_set, teacher_image)
        student.update(js_on_sampled_prefixes(path_set, teacher_scores))
    update_teacher_ema()
```

伪代码按题展示计分；实际实现应按训练批聚合损失后再更新学生和 EMA。训练为 Vision-OPD-6K 的 6,241 道带框题，65 步，每步 96 题、4 张 H200、最多生成 1,024 词元、温度 1、学习率 $`2\times10^{-6}`$、前 10 步 warmup。推理贪心至多 4,096，Qwen2.5-72B-Instruct 判分。未核实专用训练源码或训练权重，时间、GPU 小时、峰值显存和费用未披露。路由规则只需已有长度，不能推出三种视图的实际吞吐完全相同。[Vision-OPD](https://arxiv.org/abs/2605.18740) · [Qwen3.5 作者博客](https://qwen.ai/blog?id=qwen3.5)

#### 局部与跨实例至少分开看

![整图、裁图和长度路由的八基准比较](assets/crop-results.png)

图 1-2（原 Table 1，p.3）。ALL 是八基准等权均值，Local/Rel./Gen. 是子任务分组各自去平均。4B 同代码、种子、数据和超参的全图、全裁、按长路由为 71.36、70.74、72.87；路由对纯裁图的关系组是 75.24 对 69.67。9B 路由总体高，关系组 72.78 仍低于全图 73.35；不能把总体改善理解成各尺度所有能力都涨。公开 S2VOPD/Vision-OPD 仅复评，未用同样的题目清理。[原表](https://arxiv.org/pdf/2612.07441v1#page=3)

![不同选教师规则和裁图比例](assets/crop-ablate.png)

图 1-3（原 Table 2 及 Figure 2，p.4）。曲线横轴是同批送裁图教师的比例，纵轴是相对无裁图的分数差；各点为独立重训。4B 的随机 35% 为 72.09，长度路由 72.87。比例是在报告的八基准上选的，下一次应用应在独立验证集选。短到长五分位的框外提及/目标提及用规则测为约 0.19 至 0.61，用 judge 为 0.11 至 0.30。证据支持长度有信息，仍可能混入题型、输出模板或采样温度的作用。复现应在相同视图、同样裁框和固定采样预算下比较真正跨框的子集。[消融和分析](https://arxiv.org/pdf/2612.07441v1#page=4)

<a name="paper-faith"></a>

### 2. FT-GRPO｜用视觉注意力代理打破同分，严格限制扰动

2026-12-04 v1。Qwen3-VL-8B-Thinking 全参后训练。答对/答错或 IoU 型奖励分辨率有限，GRPO 对同分的轨迹给同一优势。原文将注意力代理用作同分优先级，减少对独立得分级别的干扰。[论文](https://arxiv.org/abs/2612.06666) · [固定原文](https://arxiv.org/pdf/2612.06666v1)

#### 用一次冻结前向给学生的完整回答打分

$`a^{l,h}_{t,u}`$ 是第 $`l`$ 层第 $`h`$ 头从生成词位 $`t`$ 对上下文 $`u`$ 的归一化因果注意力。$`\mathcal R`$ 是回答词位集合，$`\mathcal V`$ 是视觉词位集合，先按视觉列和再除生成长度得到每个头的平均注意量。拼成 $`\Phi`$ 后，经 $`L_2`$ 正则的逻辑回归 $`f_\psi`$ 输出标量，$`w,b`$ 为线性权重及偏置。标签只用答案内容正确与否，去掉格式影响。该公式把每层头保留为一个特征，36×32 共 1,152 个。

```math
\begin{aligned}
\phi_{l,h}&=\frac{1}{|\mathcal R|}
          \sum_{t\in\mathcal R}\sum_{u\in\mathcal V}a^{l,h}_{t,u},&
f_\psi&=\frac{1}{1+\exp[-(w^\top\Phi+b)]},\\
r_i&=s_i+0.1m_i,&
A_i^{(0)}&=(r_i-\bar r)/(\sigma_r+\epsilon).
\end{aligned}
```

$`s_i`$ 是答案规则判分（定位用 IoU），$`m_i`$ 是有效格式指示。原文 Eq. 1 用无偏组标准差 $`\sigma_r`$ 和稳定项 $`\epsilon`$。RL 的每条新 rollout 先送冻结基座再跑前向抽特征，探针也冻结。探针从 6,000 问×8 条拟合/检验，按题 4,800/1,200，和 RL 的 4,000/400/1,000 划分不是一回事；两者中的 RL 验证及测试题不进入探针拟合。

![注意力特征的正确性预测对比](assets/faith-probe.png)

图 2-1（原 Table 1，p.2）。无结构平均注意 AUROC 0.592、分层均值 0.674、保留层头 0.796；标签打乱 0.478。这个表描述统计判别，不能判断回答究竟看对了哪一个物体。论文未给完整独立架构图，方法用原文第 3 节和下列公式、伪代码说明。[原表及方法](https://arxiv.org/pdf/2612.06666v1#page=2)

#### 扰动的数学边界

部分同分时，$`C`$ 是大小 $`K\ge2`$ 的同优势簇，$`\Delta_C`$ 为到最近不同优势的间隔。$`\rho_i`$ 是按探针分升序且从 0 开始的秩。全组同分时用探针的中心化标准化分数，分母的阈值 $`\tau=0.01`$。$`\beta`$ 是当前批非全同分组的基础绝对优势均值；若没有这些组就取 0。$`\alpha=0.5`$ 是论文主实验扰动幅度。

```math
\begin{aligned}
\tilde A_i&=A_i^{(0)}+
 \alpha\Delta_C\left(\frac{\rho_i}{K-1}-\frac12\right),
 &&i\in C,\ \mathrm{partial\ tie},\\
\tilde A_i&=\beta\frac{f_i-\bar f}{\max(\sigma_f,\tau)},
 &&\mathrm{full\ tie}.
\end{aligned}
```

替换的是 GRPO 裁剪目标中的优势，未同分项保持原值。为说明它接进哪里，写出常见的逐词最小化形式。$`u_{it}`$ 是新策略与旧策略赋予已采样词元的概率比，$`\xi`$ 是裁剪宽度，$`D_{\mathrm{KL}}`$ 是到参考策略的约束，$`\lambda_{\mathrm{KL}}`$ 为其系数。公式省略掩码、响应长度归约和实现中的熵项。

```math
\mathcal L=-\mathbb E_{i,t}
 \big[\min\{u_{it}\tilde A_i,\mathrm{clip}(u_{it},1-\xi,1+\xi)\tilde A_i\}\big]
 +\lambda_{\mathrm{KL}}D_{\mathrm{KL}}.
```

已采样词元概率比过大时，正优势臂的额外收益饱和；负优势臂在概率比过小时同理。$`\tilde A_i`$ 是整条回复共享的信号，探针的视觉信息仍以回复级传播。**本文推导。** 秩从 0 到 $`K-1`$ 平均正好一半，偏移之和为零。若两不同级别的基础间隔为 $`d`$，两端分别最多朝中间移动 $`\alpha d/2`$，合起来不超过 $`d`$。$`\alpha=1`$ 可能接触边界，主设置 0.5 留有间距。**手算。** 两条优势都为 0.3，下一个级别 0.9，最近差为 0.6 时，低、高 probe 各扰动 −0.15、+0.15，变成 0.15、0.45。全错同分时另一式仍可能鼓励相对更像正常作答的错误轨迹，原文在被选检查点估到全同分组中 13.7% 为这种全错组。

```text
for group in sampled_responses:
    verified = task_reward_plus_format(group)
    base_adv = standardize(verified)
    features = frozen_base_attention(group.sampled_paths)
    probe = frozen_logistic_probe(features)
    if is_full_tie(verified):
        adv = rescale_centered_probe(probe, batch_non_tied_scale)
    else:
        adv = rank_inside_equal_rewards_only(base_adv, probe, alpha=0.5)
    optimize_clipped_grpo(group, adv)
```

#### 重复减少时还剩多少解题能力

![同训练配方下的保持域与域外准确率](assets/faith-results.png)

图 2-2（原 Table 2，p.3）。报告从 vanilla 的验证曲线预选 150 步，统一应用各组。域内总均值 69.3 到 72.7（配对区间 +1.6 至 +5.4），7 个域外均值 47.5 到 49.9，排除了低崩溃的 SLAKE；表最右 Overall 是另一个 12 列均值。短答控制域外 51.4，但域内 48.4，数学掉得多。训练/测试没有共用图题对，51 题共享图片；排它们后域内增量仍约 3.4。[原表](https://arxiv.org/pdf/2612.06666v1#page=3)

![同分校准与重复截断，以及不同强化强度](assets/faith-ablate.png)

图 2-3（原 Figure 1 和 Table 3，p.4）。七个域外任务的 4-gram 重复和截断从 15.3%/18.3% 到 10.6%/12.6%。更强约束 0.75 对两个崩溃指标更好，域内略低；直接加权探针的组在域外及压重复上表现更强，域内 70.9，且可能反转原分顺序，两者没有同等调参。主实验的探针训练结束后在同题正误配对排序上约 0.553，置信区间含随机，需注意代理漂移。[原图与消融](https://arxiv.org/pdf/2612.06666v1#page=4)

两张 H200，250 步，每步 16 题×8，Verl 全参，$`10^{-6}`$ 起、余弦、5% warmup，参考 KL 0.04，熵系数 0.001，输入和输出各 4,096。需额外冻结基座重算前向，论文未总计显存、挂钟与卡时。作者公开训练、探针拟合与评估脚本，以及 split manifest；已拟合探针、训练权重和重复控制估计器未随当前版发布。复现时先生成探针并核对按题划分、同分聚类、公差与优势零和，再观察高分但读错图的反例。[作者实现](https://github.com/isabee426/break-the-loop) · [GRPO 训练文档](https://huggingface.co/docs/trl/en/grpo_trainer)


<a name="paper-point"></a>

### 3. Low-Cost Post-Training for Faster Pointing｜把坐标写成两个可学习的词元

2026-12-03 v1。适用场景包括找按钮、在图上标实例、对多目标逐个计数。传统输出逐位拼写数值和 JSON，可读性好，但每多一个位置就多做许多次自回归前向。本文研究直接用专用词元表示离散坐标，考察能否只改模型的小部分参数，保住指点精度并缩短解码。四个基座是 Gemma 4 E2B/E4B 与 Qwen3.5 2B/9B。[论文](https://arxiv.org/abs/2612.06627) · [代码](https://github.com/HindsboNikolaj/two-token-pointing)

![从原始图像与点标注到新坐标序列](assets/point-method.png)

图 3-1（原 Figure 1，p.1）。硬币问句要求输出多点。上方的照片叠加了几种模型的点，下方的色条对照发布版、JSON 微调和坐标词元的实际输出。每个匹配实例的横纵坐标按固定顺序成对发出，最后结束。训练和部署使用同一坐标约定。[原图](https://arxiv.org/pdf/2612.06627v1#page=1)

#### 词表、标签和损失

两个轴共享 1,001 个坐标词元，轴由当前位置的奇偶决定。近似地，原图宽 $`W`$ 高 $`H`$ 内的点 $`(u,v)`$ 量化为 $`(\mathrm{round}(1000u/W),\mathrm{round}(1000v/H))`$，实际解码须遵循实现的边界。比如 1,000×500 的图上 (175,350) 写成坐标词元 175、700。正弦初始化给相邻坐标相近的结构，Gemma 复用保留词元，Qwen 扩展词表。解码器注意力和前馈层加 LoRA，坐标相关行也可训练，四模型实际可训练比例 0.87%–1.59%。每张图的点顺序在管线里决定，多个点仍是顺序预测。指不到时，第一个动作走结束分支。

不用 one-hot 强迫模型只给中心格分数。令 $`c`$ 是真值坐标，$`\sigma=2`$ 为格单位的标准差，$`k`$ 枚举可用坐标格，$`z_k`$ 和 $`p_\theta(k)`$ 是该输出位置对应的 logit 与预测概率。对坐标位置使用邻域软标签，结束符仍用硬标签。

```math
q_k=\frac{\exp(-(k-c)^2/(2\sigma^2))}
          {\sum_{j=0}^{1000}\exp(-(j-c)^2/(2\sigma^2))},\qquad
\mathcal L_{\mathrm{coord}}=-\sum_{k=0}^{1000}q_k\log p_\theta(k).
```

对 softmax 的每个 logit 求导时，$`\partial\log p_k/\partial z_i=\mathbf 1[k=i]-p_i`$，交叉熵因此给 $`\partial\mathcal L/\partial z_i=p_i-q_i`$，非坐标候选在该位置的目标质量为零。直觉是落点差一格和差四格很不一样，对中心格的相对权重分别是 $`e^{-1/8}\approx0.8825`$ 和 $`e^{-16/8}\approx0.1353`$。分母会处理靠近边缘时邻格被截断的情况。这一阶段是 SFT，规则用于标签和推理终止。

推理时对坐标后验做同尺度的邻域平滑，再取峰值位置。完成一对后把结束符概率与所有坐标质量相比较。令 $`p_e`$ 是结束符概率，$`p_C=\sum_{k=0}^{1000} p_k`$ 是坐标总质量。结束判据为 $`p_e/(p_e+p_C)>0.4`$。比如结束符 0.20、坐标总计 0.60，各坐标最大 0.12，此时整体还有兴趣报点，比例 0.25，所以继续。每个正样本输出 $`N`$ 个点时用 $`2N+1`$ 个词元（含结束符），其他格式开销另算。阈值在 PointArena 测试上调过，外部迁移应用最好用独立验证集选。

#### 数据、速度与通用能力的代价

按图像划分 49,990 条训练、5,555 条验证。训练集含 32,032 条 PixMo，9,000 条 RefCOCO 系由掩码采内部点，3,965 条计数型指点和 4,993 条目标不存在。负例用于学习停止，不能只训练有目标的图。H100 单卡首阶段每轮 7.9–13 小时，放在单卡上下文下相当于每轮约 8–13 卡时。论文报告最多三轮的模型，补训另有一轮，补训时长与逐阶段显存未核验。第二阶段用基座自生成 17,205 条通用任务的目标回答，与等量定位题混合。步骤示意如下。

```text
make_pointing_set(image_group_split=True)
initialize_coordinate_embeddings_and_lora(base)
sft(pointing_train, gaussian_coordinate_targets, hard_eos_target)
general_targets = base.generate(non_pointing_prompts)
sft(balance(general_targets, pointing_examples), epochs=1)
decode_pairs_with_smoothed_coordinates_and_stop_mass()
```

![各基座、JSON 与坐标词元的准确率](assets/point-results.png)

图 3-2（原 Table 3，p.5）。同一 Qwen3.5-2B 上，PointArena 发布基座 57.2，一轮 JSON 71.0，一轮坐标词元 68.0，三轮坐标词元 70.1。四种基座三轮坐标训练均有提升（相对发布基座 +4.5 至 +18.4 点），同数据同轮数的 JSON 在这一准确率评估中更高。应分别看格式压缩收益和新增标注收益。2B 三轮版在目标不存在的准确率为 97.2，基座 88.2。[原表](https://arxiv.org/pdf/2612.06627v1#page=5)

![单点、多点与增量速度](assets/point-speed.png)

图 3-3（原 Table 4，p.6）。单张 H100、40 张 1024×768 图、串行，读 Point total 与 Incremental 两列。Qwen3.5-2B 的单点 156→118 ms，追加一点 64.5→4.8 ms，Qwen3.5-9B 对应单点 351→139 ms。Moondream 增量 5.0 ms，但首个点为 63 ms，且使用自己的推理引擎。批量、不同硬件和更大图像的吞吐需单测。[原表](https://arxiv.org/pdf/2612.06627v1#page=6)

![只学指点和混合复习后的精度](assets/point-replay.png)

图 3-4（原 Table 5，p.7）。2B 基座、仅指点、复习的通用平均分 69.2/2.4/66.5，PointArena 分数 57.2/68.0/68.0。字幕指标 49.1/0/38.1，Gemma E2B 复习后 PointArena 54.7→51.3，恢复程度因任务和基座而异。[原表](https://arxiv.org/pdf/2612.06627v1#page=7)

公开仓库含数据构建、种子划分、训练、复习和解码。有些数据下载步骤仍需按维护者指引处理，已训练适配器未核验。先在一张图手动核对坐标零点、边缘格、EOS 概率与多实例排序，再做严格隔离的阈值和速度测量。[作者实现](https://github.com/HindsboNikolaj/two-token-pointing) · [TRL SFT 入门](https://huggingface.co/docs/trl/en/sft_trainer) · [Qwen3.5 作者博客](https://qwen.ai/blog?id=qwen3.5)

<a name="paper-blind"></a>

### 4. Seeing is Not Necessary｜训练看不到图，能解释看图考试的多少增益

2026-12-04 v1。讨论 MMRLVR 的总分何时能代表视觉落地。两条训练分支共享模型初始化、题目、标准答案和评估，唯一主要干预是一路用图片和文字、另一路不传图片。两路测试时都恢复图片。盲训效果包含模型已有的视觉能力，还可能包含语言先验、输出整理和减少无效推理；因而测的是增量可解释性。[论文](https://arxiv.org/abs/2612.06700) · [固定原文](https://arxiv.org/pdf/2612.06700v1)

![标准和去图 RL 的对照与证据路径](assets/blind-method.png)

图 4-1（原 Figure 1，p.2）。沿顶端分叉看两个训练输入，再汇合到相同的多模态评估。下方的探索分成先验、一般解题及过程行为。读平均增益时先确认比较对象是同一基座，其次才看跨模型平均。[原图](https://arxiv.org/pdf/2612.06700v1#page=2)

#### 组内奖励相同，改变的是采样时的证据

训练用 ViRL39K、PhysRL-38K、筛掉不可自动验证长答题后的 Thyme-RL 及 CLEVR。实验覆盖 Qwen3-VL 4B/8B、Qwen2.5-VL-7B、LLaVA-OneVision、InternVL3.5-8B、Gemma 3 4B IT。作者另以 Qwen3.8-27B 的图文对照辅助分层，构造可控 ToySet 检验偏差。取图为 $`I`$、问题 $`x`$ 和已知答案 $`y^*`$。遮图变量 $`V\in\{I,\varnothing\}`$ 在各训练臂固定。用准确性和格式构成可验证奖励。以下是本文用于理解组比较的简写，格式权重写成 $`\lambda_f`$。$`r_i`$ 为第 $`i`$ 条输出的总分，$`A_i`$ 为供 GRPO 更新用的组内标准化优势，$`\epsilon`$ 处理零方差。

```math
\begin{aligned}
y_i &\sim \pi_{\mathrm{old}}(\cdot\mid V,x),\\
r_i &= \mathbf 1[\mathrm{extract}(y_i)=y^*]+\lambda_f R_{\mathrm{fmt}}(y_i),\\
A_i &= (r_i-\overline r)/(\mathrm{std}(r)+\epsilon).
\end{aligned}
```

先减组均值，把同一题正确率造成的基准难度部分消掉，再按组内波动缩放。剪切策略损失用 $`A_i`$ 调节提高或压低这条轨迹的概率，基础形式见第二篇。举例只演示准确性项，四个回答奖为 (1,1,0,0)，用总体标准差 0.5 得 (1,1,-1,-1)。其中两条正确轨迹走的是文字推测还是读图，在奖励上完全相同。训练干预就是用文字输入也执行这组更新。

```text
for arm in (standard, blind):
    actor = reload_same_baseline()
    for questions, images, expected_answers in training_batches:
        inputs = pair(questions, images) if arm == standard else questions
        responses = sample_groups(actor, inputs, group_size=8)
        scores = score_answers_and_format(responses, expected_answers)
        update_grpo_actor(actor, inputs, responses, scores)
    evaluate_with_images(actor, shared_benchmarks)
```

EasyR1/VLMEvalKit，训练使用四张 H100，推理用 H100 和 RTX 5090，精确卡时未报告。ViRL39K、PhysRL 的 rollout batch 256、global train batch 128、学习率 $`10^{-6}`$，一轮。Thyme 报告 rollout 512、学习率 $`5\times10^{-6}`$，一轮。CLEVR rollout 256、学习率 $`10^{-6}`$，30 步，Gemma 崩溃故表中用第 5 步。每题 8 条轨迹，推理长度上限 32,768。可用这些约束近似重建实验矩阵，无法据此推出总费用。

#### 先看反事实小题，再读基准汇总

![三种文字条件下的视觉冻结与盲训对照](assets/blind-toy.png)

图 4-2（原 Table 1，p.4）。L1 语言提示干净且充分，L2 描述看似合理但在部分题与图不符，L3 文字仅留很少线索。Qwen3-VL-4B 在 L3 上训练后再按三种提示评估，基座 92.49/79.46/76.41，标准 92.86/90.55/89.51，冻结视觉编码器 92.49/90.03/88.91，冻结语言部分 91.96/82.96/81.55，盲训 92.41/84.52/79.76。冻结编码器仍能由语言侧更好利用编码特征，不能推出图片没用。[原表](https://arxiv.org/pdf/2612.06700v1#page=4)

![基座、标准 RL 和 Blind RL 在真实任务上的分组结果](assets/blind-results.png)

图 4-3（原 Figure 2，p.5）。同列比较浅色基座及两根训练柱，纵轴为准确率。设基座 $`I_0`$、标准 $`S`$、去图 $`B`$，论文用 $`100(B-I_0)/(S-I_0)`$ 表示去图追回的标准增益比例。因为先扣基座，只衡量后训练新增部分。若 60→65 对 60→63，就是 3/5 或 60%。当标准增益很小，比例会变得不稳定；文中剔除标准 RL 降分的四个组合再汇总，解释范围随之缩小。在 19 个组合中，两种 RL 对推理文本造成的共同语义变化，与盲训追回比例的 Pearson $`r=0.676`$，相关性不能定位观察变化的原因。[原图](https://arxiv.org/pdf/2612.06700v1#page=5)

![一致与冲突线索的分表](assets/blind-priors.png)

图 4-4（原 Figure 3 和 Table 2，p.5）。一致/冲突两列上，基座 80.26/77.08。使用 L2 的去图训练为 87.30/74.70，有图为 92.36/84.52。只改语言线索和训练视野就呈现相反方向，说明整体分数会掩盖文字与视觉冲突条件。L3 盲训为 86.90/77.38，为对照提供另一参照。[原图表](https://arxiv.org/pdf/2612.06700v1#page=5)

![重复、长度与不同过程类别的变化](assets/blind-repeat.png)

图 4-5（原 Figure 5，p.7）。按推理行为类别看训练前后。实线为标准，虚线为盲训。文章另用同页 Figure 6 查看超长与重复。例如 PhysRL 中标准分支的实际生成截断率从 62.9% 到 36.1%，去图从 62.6% 到 41.2%。两个模型都变得更少复述，正确答案命中和视觉真实性仍需分别衡量。[原图](https://arxiv.org/pdf/2612.06700v1#page=7)

泛化时应同时报告标准、盲训和测试移除视觉三套条件，按同图冲突改写做配对，再查评分器是否将不必要的长答案当作证据。作者专用训练及数据管线未核验，框架本身公开。[EasyR1](https://github.com/hiyouga/EasyR1) · [视觉语言模型课程](https://huggingface.co/learn/smol-course/unit3/1)

<a name="paper-urban"></a>

### 5. UrbanAtlas｜把多时相观察写进过程奖励，让 8B 学会按步骤比图

2026-12-04 v1。输入是两个或多个时间的卫星图与街景图，目标有区域变化识别、改变比例、跨视角一致性和社会经济指标分组。相邻时间的外观可能受季节、拍摄角度、分辨率影响。只奖励最后一个类别会给跳过证据的猜测同样的高分。UrbanAtlas 把观察过程标成可评分的内部工具和中间结果，再做 GRPO。主实验中的 virtual tools 是写在轨迹里的有名操作，模型根据当前图推演其结果，执行过程没有外部地图服务器。[论文](https://arxiv.org/abs/2612.07530) · [固定原文](https://arxiv.org/pdf/2612.07530v1)

![多视角任务数据、结构化轨迹和强化阶段](assets/urban-method.png)

图 5-1（原 Figure 1，p.2）。输入从多时间图像开始，中段把先观察哪些区、再比什么写成工具选择和中间结论，输出端的结构、调用、过程、最终答案进入训练奖励。图中 SAT 配置把卫星视野作为主要证据，STV 用街景作主要证据，按任务也可引入另一源。[原图](https://arxiv.org/pdf/2612.07530v1#page=2)

#### 如何给内部观察以及工具选择分配分数

13,256 道训练题分为 SAT 6,129、STV 6,127、cross-view 400、通用 600，覆盖五类任务模板，此外有 22 个工具与 1,900 个评估样本（12 个设置）。数据管线按时间和位置配对，构造观察区域、变化类别、比例或排序型任务，并配上可检查的中间目标及工具集合。GDP、人口、房价、楼高等经济类是区域标注或派生分组，图像只提供可观察的弱线索。结果分数应按所评分类读。

令 $`c`$ 枚举格式、工具、过程与最终答案四分项，$`w_c`$ 为当前外层权重。令 $`k`$ 为中间步骤，$`\alpha_k`$ 为步骤权重，$`r_{\mathrm{target},k}`$ 比对该步目标，$`r_{\mathrm{check},k}`$ 描述步骤形式或检查效果。$`C_{\mathrm{req}}`$ 和 $`O_{\mathrm{tool}}`$ 量化需要的操作覆盖与顺序，$`P_{\mathrm{disc}}`$ 和 $`U_{\mathrm{over}}`$ 给避免不推荐调用和避免过度调用的分数，$`Q_{\mathrm{rel}}`$ 为相关度。论文将同一单位的得分归一化加权。

```math
\begin{aligned}
R &= \frac{\sum_c w_c R_c}{\sum_c w_c},\\
R_{\mathrm{tool}} &= 0.45 C_{\mathrm{req}}+0.20 O_{\mathrm{tool}}
                  +0.15 P_{\mathrm{disc}}+0.10 U_{\mathrm{over}}+0.10 Q_{\mathrm{rel}},\\
R_{\mathrm{proc}} &= \frac{\sum_k \alpha_k(0.7 r_{\mathrm{target},k}+0.3 r_{\mathrm{check},k})}
                           {\sum_k \alpha_k}.
\end{aligned}
```

离散题 $`R_{\mathrm{acc}}=\mathbf 1[\hat y=y^*]`$。数值误差 $`e=\hat y-y^*`$ 则用 $`\exp[-\lambda H_\delta(e)]`$，其中 $`H_\delta`$ 在小误差时为 $`e^2/2`$，大误差时为 $`\delta (|e|-\delta/2)`$。这样原点附近连续、远处线性增加惩罚，指数再把它转回 (0,1]。演示取 $`\delta=1,\lambda=1`$，误差 0.5 给 $`e^{-0.125}\approx0.882`$，误差 2 给 $`e^{-1.5}\approx0.223`$。实际任务单位和尺度遵循原文，例子不代表作者的配置。

动态调整在验证 rollout 上统计分数对解题的区分度。$`\rho_c`$ 是分项与最终成功信号的 Pearson 相关，$`\sigma_c`$ 为该分项标准差，$`q_c`$ 为非零比例。$`\varepsilon`$ 给小方差下界，$`\gamma`$ 给平滑，$`p_c`$ 是先验权重。文中列 $`\varepsilon=\gamma=0.02`$，格式、工具、过程、答案的先验为 0.05/0.10/0.15/0.70。按论文，归一化前后还有权重的边界限制；步骤权重以相同类型的统计量 $`S_k`$ 构造。

```math
S_c = \max(\rho_c,0)\max(\sigma_c,\varepsilon)q_c,\qquad
w'_c=p_c(S_c+\gamma),\qquad
\alpha_k=\frac{S_k+\gamma}{\sum_j(S_j+\gamma)}.
```

相关系数先裁掉负值，标准差阻止全组几乎相同的分项主导，非零比例惩罚长时间无信号的规则。例若某分项相关 0.5、标准差 0.2、非零比例 0.8，那么 $`S_c=0.08`$。先验 0.10 得未归一化权重 0.010，比同先验、零相关的 0.002 高五倍。归一化后所有分项仍争同一份总量，验证分布改变时统计量也会变。权重拟合出的是关联，可能偏好容易打分的步骤。

```text
examples = align_views_and_times_then_build_rubrics()
for update in training:
    samples = rollout_internal_tool_tags(actor, examples, k=5)
    components = evaluate_format_tools_process_answer(samples)
    if refresh_due(update):
        weight = estimate_clipped_reward_weights(validation_rollouts)
    score = weighted_reward(components, weight)
    update_grpo(actor, score, reference_kl=0.01)
```

Qwen3-VL-8B，4 张 80GB A100、全参 FSDP BF16、全局 256、rollout batch 1,024、每题采 5 次、学习率 $`10^{-6}`$、KL 0.01，提示和输出分别至多 3,000/2,048。公开附录未给可核实的端到端用时和峰值显存。调用标签由模型生成，分类基准也可能被地理外观相关性影响。

#### 读总体表、移除对照和迁移实验

![基准准确率与变化比例列](assets/urban-results.png)

图 5-2（原 Table 1，p.5）。Overall 为 0.608，发布基座约 0.447，相对 +35.9%，绝对约 +0.161。STV 均分 0.474→0.609，SAT 0.420→0.606，变化比例列 STV 0.350→0.740、SAT 0.165→0.685。比例任务是基准内的命中能力，和用地变化连续值的跨城测量误差属于不同指标。[原表](https://arxiv.org/pdf/2612.07530v1#page=5)

![不同训练项和视角消融](assets/urban-ablations.png)

图 5-3（原 Figures 2–3，p.5）。一面比较去掉虚拟工具或相应过程奖励，另一面比较移除一种视角的训练数据。从训练集移除街景数据后，SAT 变化比例降 0.170，STV 降 0.125。按相同任务列看差值，工具信息与输入证据的效果不能用单独一组得分互相替代。[原图](https://arxiv.org/pdf/2612.07530v1#page=5)

![未见城市及外部数据的迁移表现](assets/urban-transfer.png)

图 5-4（原 Figures 4–5，p.6）。五个报告为留出的城市为旧金山、圣保罗、内罗毕、利兹、巴黎。留出 SAT 变化比例 0.120→0.525。DynamicVL 单步聚合 23.9→26.6，多步 5.4→5.6，两组差值大小不同；UrbanWell 17 组中有 11 组改善。不能从留出城市成功推出跨时间、季节或不同分辨率的效果。[原图](https://arxiv.org/pdf/2612.07530v1#page=6)

![固定和动态奖励权重之比较](assets/urban-credit.png)

图 5-5（原 Table 9，p.13）。相同结构下把固定权重换成动态权重，SAT 比例 0.590→0.685，STV 0.695→0.740。建议在复现中把采样预算、先验和验证切分锁住，报告不同权重更新时间及种子波动。论文承诺公开数据和代码，当前未核验可下载的项目、训练工具规则或权重。[原表](https://arxiv.org/pdf/2612.07530v1#page=13) · [Qwen3-VL 官方实现](https://github.com/QwenLM/Qwen3-VL) · [GRPO 文档](https://huggingface.co/docs/trl/en/grpo_trainer)

## 按问题选精读

| 你最想看什么 | 对应论文 |
| --- | --- |
| 学生怎样从高清裁图取到细节，又保留整图关系 | [长度路由蒸馏](#paper-crop) |
| 怎样让同分奖励也参与控制退化，保留推理 | [FT-GRPO](#paper-faith) |
| 小预算 SFT 怎样缩短定位，同时保住聊天能力 | [两词元指点](#paper-point) |
| 看图评测涨分，有多少来自语言和输出行为 | [Blind RL 反事实](#paper-blind) |
| 让 8B 对多视角时序任务的中间结论负责 | [UrbanAtlas](#paper-urban) |

基础资料可先看 [图像文本模型课程](https://huggingface.co/learn/smol-course/unit3/1)、[SFT 训练入口](https://huggingface.co/docs/trl/en/sft_trainer)、[GRPO 文档](https://huggingface.co/docs/trl/en/grpo_trainer) 和 [自蒸馏训练文档](https://huggingface.co/docs/trl/en/distillation_trainer)。本期未复跑论文模型。五篇固定版本、代码链接和核验范围见 [清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-08/manifest.json)，图表页码与裁图来源见 [来源表](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-08/assets/SOURCES.md)。
