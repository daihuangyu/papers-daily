# 2026-12-10 VLM 后训练论文精读

## 论文速读

### 1. ComposeRL｜让第一张图的答案决定第二张图怎么算

模型会数棋子、也会解角度题，却未必会把两种能力接起来。作者把第一题答案写进第二题的条件，还做了一次平移，让原来的第二题答案仍然有效。比如数出两枚棋子，再加 60，得到第二题要用的 62 度。

训练时分开判中间答案和最后答案。即使没走到最后，前面做对的部分也有反馈。作者只用两环任务训练，再拿三环和四环来测，比较同样训练单题的模型能走多远。[精读](#paper-compose)

### 2. VA-OPD｜把「看到图才会写的词」从老师答案里找出来

老师看清晰局部，也看一份没有图像内容但位置安排相同的输入。它对学生已写出的同一句话打两次分。真实视野才支持的词会得到额外权重，光凭文字就很容易猜的词得到的加成较小。

作者还设门槛，避免图片一遮住便大幅涨分的罕见词被推上去。学生最后仍用整图作答。这个方法值得和前两天的裁图路由对着读，两者分别改老师给出的词分与老师接收的视觉证据。[精读](#paper-va)

### 3. GAM｜让模型直接圈出视频中同一动作的每次发生

普通视频模型常把起止时间写成文字。作者改成同时放入多个候选片段，每个候选与各帧比较，分三步判断哪帧开始、哪帧结束、片段中有哪些帧属于动作。这样一张视频里动作反复出现，也可以同时找出来。

训练用真实边界与框里的帧作监督，再要求置信度更偏向圈得准的片段。另一版本把空间压缩放到视频和问题交互之后，让小模型先看全细节再汇总。[精读](#paper-gam)

### 4. RLTR｜让同一个剪枝器适应多种保留比例

作者先给每个图像小块一个基本重要性，再按问题内容微调。在训练中，同一个排名截取不同长度，就得到一组从宽松到严格的保留列表。冻结的原模型看各自保留的图像词元，给标准答案打分。

这些分数共同训练一个排序器，因此换预算时不必重训一个新模型。精读区分了图像词元、总计算量和实测速度，三者的下降幅度并不一样。[精读](#paper-rltr)

### 5. EvoSight｜用成功纠错告诉模型该练哪种工具操作

图像读错了，后面的计算可能仍然完全正确。作者让同一模型分别重看图像、检查工具记录，再由另一个角色合并反馈。那些从答错变答对的过程，被总结成可复用的检查习惯。

它再用这些习惯筛选大模型的现成示范，继续训练。论文单独比较训练阶段学到的收益和上线后多运行核验的收益；基座每词约激活 3B 参数，但全部权重是 35B。[精读](#paper-evo)

## 技术精读

选题窗口为 2026-11-10 至 2026-12-10。首次论文日期用 arXiv v1 UTC 提交日，归档使用北京时间。页码指固定 v1 PDF 的物理页。实验数字取自原文，推导和手算例在文中注明。

<a name="paper-compose"></a>

### 1. ComposeRL｜用可验证的跨视觉子任务，把中间步骤放进序列级强化学习

2026-12-04 v1。常见多任务训练将读图、数物体、动作识别与数学放进同一数据集，但模型一次只做一类。ComposeVQA 要求不同图、不同任务间有一条显式依赖，ComposeRL 对链接两题的中间量给部分反馈。主实验为 Qwen3-VL-2B/4B-Instruct。[论文](https://arxiv.org/abs/2612.07193) · [固定原文](https://arxiv.org/pdf/2612.07193v1)

![原子题分组、数值桥和训练测试划分](assets/compose-method.png)

图 1-1（原 Figure 2，p.3）。左半把 Vero 的原子视觉题筛成可输出数值和可接收条件两个池；右上以棋盘和几何图演示跨域桥；右下计数矩阵按先后能力区分训练样本，测试另外有深度 2、3、4。[原图](https://arxiv.org/pdf/2612.07193v1#page=3)

#### 把原有答案留在数据里，用偏移制造真实依赖

源数据分五域，图表/OCR、空间/动作、STEM、知识/识别、定位/计数。Qwen3.8-27B 和规则筛选先导题与后继题，附录报告训练所用原子题 38,929 道，测试所用原子题 29,238 道。先导要求唯一标量，选项可按固定双射转为整数。后继要有真正影响求解的数值条件。取不同领域及不同图像的题，使先导真值 $`y_1^\star`$、模型预测 $`\hat y_1`$ 驱动后继条件，$`c`$ 是后继原始参数。

```math
\Delta=c-y_1^\star,\qquad
\tilde c=\hat y_1+\Delta,\qquad
\tilde c-c=\hat y_1-y_1^\star.
```

第三式从前两式相减得到，表明先导误差完整移到后继条件。如果原条件 62 度、先导真值 2，则偏移是 60。答出 2 恢复 62 度，图中的后继答案仍是 28 度。答成 3 则套入 63 度，即便解后题算法对，也在解另一个问题。程序检查等式、输入引用和验证规则，模型审计缺少首题图能否走捷径。数据配对机制仍需盲化审计，不能由设计直接推出所有题都无捷径。[数据过滤附录](https://arxiv.org/pdf/2612.07193v1#page=15)

#### 中间答案奖、序列概率比和低频成功信号

$`R_{\rm mid},R_{\rm term}`$ 是格式解析后用原任务规则得到的中间和终答分，数值匹配按各题容忍度。$`R_{\rm fmt}`$ 是结构合规分，结构非法时两个答案分清零。主配方奖励如下，正文系数按原文保留。

```math
R_i=(1-\lambda_{\rm fmt})(1-\lambda_{\rm mid})R_{\rm term}
   +\lambda_{\rm mid}R_{\rm mid}+\lambda_{\rm fmt}R_{\rm fmt}.
```

$`\lambda_{\rm fmt}=0.2,\lambda_{\rm mid}=0.25`$ 时终答、中间、格式系数分别 0.60、0.25、0.20。三项全满按式为 1.05，不能当作已归一至 1 的概率。格式对且中间对、终答错得 0.45，相比两题都错但格式对的 0.20 有正区别。易解析的中间结果与隐式思维过程也应分开，精确中间值合格无法保证走了正确视觉推理。

GSPO 以整条生成 $`o_i`$ 为动作，$`L_i`$ 是其长度，$`\pi_\theta,\pi_{\rm old}`$ 分别为当前和采样策略。$`\varrho_i`$ 是词元概率比的几何平均；$`A_i`$ 将同题候选的奖励减均值，再除组标准差加 $`\delta`$。$`\epsilon`$ 为裁剪宽度。

```math
\begin{aligned}
\varrho_i&=\exp\!\left({1\over L_i}\sum_t
       \log{\pi_\theta(o_{it}\mid o_{i,\lt t},q)\over
                    \pi_{\rm old}(o_{it}\mid o_{i,\lt t},q)}\right),\\
A_i&={R_i-\overline R\over\mathrm{std}(R)+\delta},\qquad
J=\mathbb E_i\min\!\left(\varrho_i A_i,
                      \mathrm{clip}(\varrho_i,1-\epsilon,1+\epsilon)A_i\right).
\end{aligned}
```

示意两个位置的新旧概率比分别 0.8 和 1.2，序列比为 $`\sqrt{0.96}\approx0.980`$。几何平均减少单纯因为生成较长而使乘积变极端的现象。原文参考 KL 系数为 0，还用了临近上下文上限的软超长惩罚，式中省略。训练从同一基座开始，每组 8，batch 256，初始 $`10^{-6}`$ 余弦，40 步 warm-up 后打开中间监督，训练回复至 8,192，评测至 16,384。GSPO 裁剪宽度为 $`3\times10^{-4}`$。2B 352 步用八张 A800-80GB，4B 176 步用八张 H100。精确显存峰值、4B 墙钟、模型审计费用未披露。[GSPO 原文](https://arxiv.org/abs/2507.18071)

```text
precursors, successors = audit_and_partition_vero_tasks()
paired = form_cross_domain_chains(precursors, successors)
for questions in paired.depth_two_training:
    paths = sample_group(actor, questions, size=8)
    score = verify_format_and_intermediate_and_final(paths)
    update_sequence_policy(actor, score, enable_mid_after_warmup=True)
evaluate_depths_and_atomic_tasks_separately(held_out_split)
```

![单项与二至四环组合的主结果](assets/compose-main.png)

图 1-2（原 Table 1，p.6）。2B 的 Flat-RL 深度 2/3/4 为 30.40/23.65/16.37，ComposeRL 为 48.96/41.23/35.44。4B 的深度 3/4 为 52.02/48.96。只训两环、测试三四环，分数为终答 mean@1，不能和取多个候选的 pass@8 混读。2B 单项均值 60.32，对照 59.79，组合增益并未对应同量级的单项提升。[原表](https://arxiv.org/pdf/2612.07193v1#page=6)

![编码计算、时长与加倍基线](assets/compose-cost.png)

图 1-3（原 Table 5，p.7）。2B 同步数输入词从 1.05B 到 2.00B，墙钟 39.50 到 58.81 小时。若八卡贯穿训练，约 316 和 470.5 卡时，本文据墙钟换算。[原表](https://arxiv.org/pdf/2612.07193v1#page=7)

![双倍训练步骤及无数值依赖对照](assets/compose-budget.png)

图 1-4（原 Table 6，p.7）。Flat-RL 加倍步骤的深度四 15.89，Concat-RL 无依赖拼接是 6.66，完整方法 35.44。输入或输出预算对照可减轻疑虑，整条组合轨迹依然包含不同上下文与监督结构。[原表](https://arxiv.org/pdf/2612.07193v1#page=7)

![深度三的中间匹配率和奖励开启时机](assets/compose-steps.png)

图 1-5（原 Figure 3，p.8）。左图要求两个中间值都正确，2B 为 29.60→49.90%，4B 为 35.80→62.70%。右边按步显示终答和首问准确率，中间奖开启前后应沿同一种量看。论文称数据和实现将在接收后公开，当前未核验可访问的专用代码或权重。复现首先锁住原子池和分割，再在组合题上测试遮首图、改偏移、同预算训练和逐层错误分布。[原图](https://arxiv.org/pdf/2612.07193v1#page=8) · [奖励与训练入门](https://huggingface.co/docs/trl/en/grpo_trainer)

<a name="paper-va"></a>

### 2. VA-OPD｜减去无图教师的词偏置，再蒸馏更有视觉依据的分布

2026-12-03 v1，作者注明 AAAI 2027 接收。仅给 EMA 教师一张放大的局部图，教师还是可能把来自语言共现的合理词当作高概率目标。VA-OPD 让同一个 EMA 对同一学生前缀看两种输入，抬高从真实视觉得到增益的词。实验覆盖 Qwen3.5-4B/9B。[论文](https://arxiv.org/abs/2612.08163) · [Vision-OPD](https://arxiv.org/abs/2605.18740)

![两个视图和门控后的学生目标](assets/va-method.png)

图 2-1（原 Figure 1，p.3）。左示基座失误，中间上方两路教师共用权重与已生成前缀，下方学生按 JSD 学整形目标，右示部署。裁图与完全腐蚀的视图在视觉词位置布局上一样，差在内容。明亮颜色更多支持词并不会自动证明人类所说的因果对齐。[原图](https://arxiv.org/pdf/2612.08163v1#page=3)

#### 逐词指数倾斜和门控怎么配合

设 $`s_t`$ 是学生第 $`t`$ 个前缀与整图条件。$`v^+`$ 是局部证据，$`v^-`$ 从同一预处理张量做扩散腐蚀。论文设累积保真系数为 0，所以只剩噪声，文本和词元布局仍在。$`\ell_t^\pm(w)`$ 是 EMA 教师给候选词 $`w`$ 的 logits，$`p_t^\pm`$ 是软最大归一化。$`a_t(w)=\ell_t^+(w)-\ell_t^-(w)`$。两套 log-softmax 的差等于这个差去掉一个对当前步所有候选共享的常数。它在重新归一化后消失，所以可把差理解为模型条件概率比形成的近似视觉信号；噪声条件与真实文本边缘分布的等价性仍是近似。

```math
\begin{aligned}
H_t&=\{w:p_t^+(w)\ge\gamma\max_v p_t^+(v)\},\\
\hat\ell_t(w)&=\begin{cases}
   \ell_t^+(w)+\lambda a_t(w),& w\in H_t,\\
   -F,&w\notin H_t,
 \end{cases}\\
\tilde q_t&=\mathrm{softmax}_{K}(\hat\ell_t).
\end{aligned}
```

可行门 $`H_t`$ 只按有图教师的相对概率设定，$`\gamma=0.1`$ 偏好可信词，$`\lambda=1`$ 定放大力度，$`F=10^4`$ 为有限抑制，$`K=100`$ 为按学生取的候选集。附录说明在保留支撑上重归一化。若两个词「红」「蓝」有图概率 0.60/0.40，腐蚀后 0.30/0.70，都过门，则新未归一权 $`(0.60^2/0.30,0.40^2/0.70)=(1.20,0.229)`$，归一化得 0.84/0.16。另一词若有图概率小于最大值的十分之一，因图像一挡就涨很多也会被门屏蔽。这是手算玩具例。

**推导。** 在固定门内，$`\tilde q_\lambda(w)=p^+(w)e^{\lambda a(w)}/Z(\lambda)`$，分母 $`Z`$ 对过门词求和。对 $`\lambda`$ 求导，$`\partial_\lambda\log Z=\mathbb E_{\tilde q_\lambda}a`$，再求一次得到方差 $`\mathrm{Var}_{\tilde q_\lambda}a\ge0`$。因此同一前缀下平均放大的视觉差随强度单调，不代表解题准确率也单调。论文按 $`\rho=0.5`$ 混合学生分布 $`P_t=\pi_\theta(\cdot\mid s_t)`$ 和教师目标 $`\tilde q_t`$ 成 $`M_t`$，再各算一个 KL。混合中两方分母至少分别含自身一半概率，因而 JSD 上界为 $`\log2`$。

```math
\begin{aligned}
M_t&=\tfrac12(P_t+\tilde q_t),\\
\mathcal L&=\mathbb E_{y\sim\pi_\theta}\!\left[\sum_t\left(
     \tfrac12 D_{\rm KL}(P_t\Vert M_t)+
     \tfrac12 D_{\rm KL}(\tilde q_t\Vert M_t)\right)\right].
\end{aligned}
```

上述为正文的蒸馏信号，附录还列出采样更新的 GRPO 风格中心化与 rollout 概率比修正。这里的监督来源是双视图教师分布，没有额外由过程判官打的奖励或参考 KL。实现按学生轨迹，教师不沿自己的答案另起一条采样。

```text
for image, crop, question in train:
    paths = rollout(student, image, question, count=8)
    for prefix in valid_student_positions(paths):
        pos = ema.score(crop, prefix)
        neg = ema.score(noise_in_same_visual_layout(crop), prefix)
        shifted = gate_then_tilt(pos, neg, student_top_k=100)
        collect_js_divergence(student.score(image, prefix), shifted)
    update_student_from_rollout_batch()
    update_ema(rate=0.05)
```

训练 Vision-OPD-6K，一轮，verl FSDP，六张 A100-80GB，96 prompts 每批、8 条 rollout，输入 8,192、回复 1,024，上限每设备 9,216 tokens，AdamW $`2\times10^{-6}`$，10 步 warm-up。第二教师前向让训练更贵，论文未给整轮时长、峰值显存与卡时。部署没有双视图前向。当前未核验 VA-OPD 专用源码或权重。[实现附录](https://arxiv.org/pdf/2612.08163v1#page=14)

![主结果与额外幻觉基准](assets/va-main.png)

图 2-2（原 Tables 1–2，p.6）。八项主均值 4B 的基座/普通 Vision-OPD/VA-OPD 78.39/80.44/81.57，9B 为 80.59/82.52/83.97。4B HallusionBench 从 Vision-OPD 65.93 到 69.51，基座仍是 72.66。9B ZoomBench 64.50→62.84，均分提高仍有任务取舍。同域训练行使用相同数据协议，双前向成本并未匹配。[原表](https://arxiv.org/pdf/2612.08163v1#page=6)

![空间任务与 JSD 训练曲线](assets/va-spatial.png)

图 2-3（原 Figures 3–4，p.7）。雷达图把 CV-Bench 细分成计数、关系、距离、深度。9B 关系题基座 96.5、Vision-OPD 82.9、VA-OPD 95.4。下图训练损失看下降与震荡的尺度，较低损失只说明训练匹配，更强泛化要另看主表。作者同数据下把 $`\lambda=0`$ 当作去掉优势倾斜的对照。[原图](https://arxiv.org/pdf/2612.08163v1#page=7)

![按有图教师置信度对齐后看分布改动](assets/va-diagnostic.png)

图 2-4（原 Figure 5，p.14）。横轴按生成词的有图教师 log 概率分桶，比较初始与训练后的目标整形和 JSD，越高置信度时两路差异受限。复现先核验视觉布局不变、两路 logits 是否同时归于一个词表、门在哪些类目关掉了关键罕见词。可以用同图改问题、同问题改图、独立验证选强度，检查比较是否依靠不自然的全噪声输入。[原图](https://arxiv.org/pdf/2612.08163v1#page=14) · [蒸馏训练入门](https://huggingface.co/docs/trl/en/distillation_trainer)

<a name="paper-gam"></a>

### 3. GAM｜在预训练 VLM 内新增片段槽，并行给出一个或多个时间区间

2026-12-05 v1。把时间戳当文本生成，需要模型同时学会看动作和写数字。小数格式正确也可能偏离事件边界，重复动作还可能漏报。GAM 将视觉、问题和可训练的片段槽一起送进 VLM，直接生成有分数的时间区间。主干用 Qwen3.5-0.8B/2B/4B。[论文](https://arxiv.org/abs/2612.09057) · [作者项目页](https://groundanymoment.github.io/)

![片段槽与边界、成员和置信度训练](assets/gam-method.png)

图 3-1（原 Figure 2，p.4）。紫色是视觉词元，黄色为问题，绿色为候选槽。每槽有三路输出。开始和结束决定是哪段，成员头判断区间里有没有问到的动作。GAM 在主干前压缩每帧空间词元，GAM-High 在语言模型看过完整空间特征后才汇总，时间采样网格相同。[原图](https://arxiv.org/pdf/2612.09057v1#page=4)

#### 三个预测头和有质量感知的正例

冻结视觉塔得到 $`T`$ 个时间位置、每位置 $`L`$ 个空间特征。标准配置用 $`R=16`$ 个共享可学习池化查询，然后与文本及 $`K=32`$ 个槽拼接。全注意层改为双向，线性注意层保留预训练因果运算。取片段槽状态 $`h_k`$、位置状态 $`f_t`$，用各头投影 $`W^a_h,W^a_f`$、L2 归一化以及学得的缩放 $`\gamma_a`$ 计算分数。$`a`$ 为 start、end、member 三种头。$`S_k,E_k,M_k`$ 分别为三类 logits。

```math
\begin{aligned}
z^a_k(t)&=\gamma_a
   \langle \mathrm{norm}(W^a_hh_k),\mathrm{norm}(W^a_ff_t)\rangle,\\
(s_k,e_k)&=\arg\max_{s\le e}\{S_k(s)+E_k(e)\},\\
p_k&=\mathrm{sigmoid}
 \left(\alpha{ \sum_{t=s_k}^{e_k}M_k(t)\over e_k-s_k+1}+c\right).
\end{aligned}
```

$`\alpha,c`$ 是槽之间共享的校准参数。边界只由开始与结束头决定，置信度来自该段成员平均。第 $`k`$ 个槽有预设多尺度时间锚，仅用于分配标签。锚与某真实段最大交并比至少 0.5 则为正，0.4 至 0.5 之间忽略，其余负。若真段数不多于槽数，再用匈牙利分配保证每个真段有一份不同的正槽，保留其他阈值正例。非穷举标注只监督匹配正槽，避免把未标动作当背景。

令 $`G_{\mu(k)}`$ 是该槽匹配的真实段、$`I_k=[s_k,e_k]`$ 为预测，$`\mathrm{sg}`$ 截断梯度。$`q_k`$ 为置信度软目标，正例最低 0.25，负例为 0。$`\mathrm{BCE}(p,q)=-q\log p-(1-q)\log(1-p)`$。原文将置信误差平方乘二元交叉熵，促使模型改正高置信误框。边界和成员各按其位置标签做 BCE，三项损失等权。

```math
\begin{aligned}
q_k&=0.25+0.75\,\mathrm{sg}[\mathrm{IoU}(I_k,G_{\mu(k)})],
       \qquad k\in\mathcal P,\\
\ell_{\rm pres}(k)&=|p_k-q_k|^2\mathrm{BCE}(p_k,q_k),\\
\mathcal L&=\mathcal L_{\rm boundary}+\mathcal L_{\rm member}+\mathcal L_{\rm presence}.
\end{aligned}
```

**数值例。** 真值帧 3–6，预测 4–7，交集 3、并集 5，IoU 为 0.6，目标 0.70。若置信 0.9，误差倍率 0.04，BCE 约 0.765，乘积约 0.031。预测框完全不交也保留 0.25 的正例目标。由于区间由离散 argmax 选出，置信损失不直接沿 IoU 改写边界，仍需要边界监督。

```text
for video, query, annotated_spans in grounding_mix:
    frames = frozen_video_tower(video)
    states = multimodal_backbone(add_slots_and_query(frames, query))
    start, end, member = compare_slots_to_time_positions(states)
    intervals = decode_valid_start_end(start, end)
    target_slots = match_anchors_and_cover_each_annotation(annotated_spans)
    optimize_boundary_membership_and_quality(intervals, member, target_slots)
return consensus_rank_and_temporal_nms(intervals)
```

推理多事件形态以原置信度 0.05 以上候选按重叠投票，原置信低于 0.2 的候选不作为输出。再按共识序贪心去重，阈值 IoU 大于 0.5，最多返回 10 段。单事件只取第一名。训练混合 TimeLens-100K、OMTG-56K、LongVALE、COIN、ActivityNet-Captions、QVHighlights、ProcObject-10K、Soccer-GMR，预处理去重。八张 H200 140 GiB、batch 64、AdamW，主干学习率 $`10^{-5}`$、池化和预测头 $`10^{-4}`$、5% warm-up；标准主实验 8 轮，高分辨率 3 轮，视觉塔冻结。墙钟时长、训练峰值和总卡时未披露。[训练细节](https://arxiv.org/pdf/2612.09057v1#page=12)

![九套视频时间定位的主结果](assets/gam-main.png)

图 3-2（原 Table 1，p.6）。九个基准拆成十个评估设置，读最右 mIoU 和 R1@0.5。GAM 0.8B 为 44.4/43.5，同数据的文本式 0.8B SFT 为 38.8/39.0，Qwen3.6-27B 为 43.5/43.5。标准 4B 是 47.8/48.2，高分辨率 0.8B 是 47.9/48.0。0.8B SFT 与标准 GAM 轮数不同，跨系统训练算力未对齐。[原表](https://arxiv.org/pdf/2612.09057v1#page=6)

![视频定位性能与推理浮点计算](assets/gam-eff.png)

图 3-3（原 Figure 3，p.7）。横轴 TFLOPs/查询，纵轴两类定位指标，每个基准最多随机抽 200 题计 FLOPs。标准 0.8B 为 57.41 TFLOPs/题，约 Qwen3.6-27B 的 8.7%。池化后移增加序列长度，不能由参数少推出高分辨率版也一定更快。[原图](https://arxiv.org/pdf/2612.09057v1#page=7)

![多槽分配与软质量标签的消融](assets/gam-abl.png)

图 3-4（原 Tables 3–4，p.8）。三轮 0.8B 消融中，二值正例置信平均 34.19 mIoU，IoU 感知 43.25，差 9.07 点。ST-Evidence 42.6→41.1，有回落。一对多加投票 43.25 对一对一 41.71；该行同时改分配和投票，不能只归因于一个。复现时先核对采样频率和从闭区间帧索引到秒的转换，测近邻重复事件是否会被 NMS 合并。作者项目展示原图和方法，GitHub 按钮目前禁用，未核验公开训练源码或模型。[原表](https://arxiv.org/pdf/2612.09057v1#page=8) · [项目](https://groundanymoment.github.io/)

<a name="paper-rltr"></a>

### 4. RLTR｜把视觉词元的排名作为 RL 动作，由冻结 VLM 给每个预算打分

2026-12-07 v1。仅拿图文相似度剪枝，不一定保留原模型作答所需的笔画或参照物。分别为每个预算训练会重复开销，也可能让 10% 与 30% 视野选到完全不同的小块。RLTR 冻结 Qwen3-VL-2B 或 LLaVA-1.5-7B，训练一个文本残差剪枝器和共享排序策略。基础模型参数不做更新。[论文](https://arxiv.org/abs/2612.10406) · [作者代码](https://github.com/JHW5981/RLTR)

![文本残差、排序采样和多预算奖励](assets/rltr-method.png)

图 4-1（原 Figure 2，p.3）。左边先在视觉词元间做自注意，再用视觉状态查询图文键值，按很小权重加回。中间不同 Gumbel 扰动产生多个排序，每条序列截成多段。右边冻结模型给真值答案打分，整条排序只有一个用于更新的聚合奖励。[原图](https://arxiv.org/pdf/2612.10406v1#page=3)

#### 视觉基础排序和文本补偿

设 $`V,T`$ 为入语言模型前带位置信息的视觉和文本特征。$`H^{(0)}=V`$，三层剪枝块各产生融合残差 $`Z^{(b)}`$，其中自注意的输出再作为对图文的交叉注意查询，随后线性层与 RMSNorm。$`w_s,b_s`$ 是最终投影和偏置，$`\eta=0.1`$ 控制更新，$`q_i`$ 是第 $`i`$ 个视觉词元的排序 logit。

```math
q=Vw_s+b_s+\eta\sum_{b=0}^{B-1}Z^{(b)}w_s,\qquad B=3.
```

展开残差关系得到视觉线性底分和问题相关修正，参数仍可能共享。小例子，底分 0.65/0.60，选“杯子颜色”时第二块的残差内积 0.8 乘 0.1 加为 0.08，于是第二块的 0.68 超过第一块。排序阶段不需要阈值定二分类。

每条 rollout 给每个 $`q_i`$ 加 $`\lambda g_i`$，其中 $`g_i`$ 独立服从标准 Gumbel、$`\lambda=0.05`$。取最高的 $`M`$ 个成为有序前缀 $`a=(i_1,\ldots,i_M)`$，分母只含仍未选出的索引集合 $`U_j`$。Gumbel-max 给第一次抽取软最大概率，移除抽到的项再递推，得到 Plackett–Luce 的有序概率。

```math
\pi_\theta(a\mid I,T)
 =\prod_{j=1}^M {\exp(q_{i_j}/\lambda)
              \over\sum_{i\in U_j}\exp(q_i/\lambda)} .
```

手算用已除温度的指数权重 (4,2,1)，先选 A、再 B 的概率是 $`(4/7)(2/3)=8/21`$，先 B、再 A 是 $`(2/7)(4/5)=8/35`$。两条在保留两个时掩码一样，保留一个时不同。因此重要性比必须跟踪实际排序动作，不能用同掩码合并的概率替代。各预算选定后应保持原词元空间位置交给基座。

#### 用真实答案的对数概率评估保留集合

$`\rho_k`$ 对应预算保留比例，$`m_g^{(k)}`$ 为第 $`g`$ 个排序截到前 $`\lfloor\rho_k N_v\rfloor`$ 的掩码，$`N_v`$ 为视觉词元数。$`L`$ 是给定真值答案 $`y`$ 的词元长度，$`p_\phi`$ 为冻结 VLM，$`w_k`$ 是阶段权重。

```math
r_g^{(k)}={1\over L}\sum_{t=1}^{L}\log
 p_\phi(y_t\mid y_{\lt t},T,V[m_g^{(k)}]),\qquad
R_g=\sum_k w_k r_g^{(k)}.
```

四个预算 40/30/20/10% 等权，奖励越接近 0 越好。举例两条轨迹四档对数分分别为 (−0.1,−0.2,−0.5,−1.6) 与 (−0.2,−0.3,−0.5,−0.6)，均值 −0.60 与 −0.40，策略更偏好在严格预算也能维持语义的第二条。GRPO 先将 $`R_g`$ 按同题组均值和方差标准化，再用整前缀新旧概率比剪切更新。剪切宽度 0.1，另有对 SFT 初始排序政策的 KL，系数 0.01。冻结 VLM 的真值概率通过这条分数提供监督，不向它回传梯度。

```text
warm_start_pruner_on_supervised_mixture()
for image, question, gold in rl_subset:
    logits = visual_base_plus_text_residual(image, question)
    orders = gumbel_sample_rankings(logits, count=20)
    masks = prefix_masks(orders, [0.40, 0.30, 0.20, 0.10])
    scores = frozen_vlm_gold_loglikelihood(masks, gold)
    update_pruner_with_group_clipped_loss(orders, mean_over_budgets(scores))
```

SFT 用 DocVQA、A-OKVQA、ChartQA、RefCOCOg 等共 19,978 条指令样本，去重并排除各评估切分，RL 随机抽约 10%。SFT 一轮 BF16、$`2\times10^{-5}`$、10% warm-up；RL 一轮、$`10^{-5}`$。Qwen 剪枝器 75.5M、LLaVA 324.6M，表 3 的 2B 剪枝器对照行报告 2.83 GPU 小时和 38.6 GB。它与表 4 后续轨迹训练 2.5 小时采用不同统计口径，不能相加成全流程账单，未核验完整卡数和费用。[源码入口](https://github.com/JHW5981/RLTR)

![分模型和预算的主结果](assets/rltr-main.png)

图 4-2（原 Table 1，p.5）。Qwen 10% 仅保留视觉词元时，整体能力保留 88.4%，端到端相对 FLOPs 65.7%；GlimpsePrune 87.7%/70.8%。30% 时 RLTR 95.1%/73.6%，PDrop 93.5%/86.0%。LLaVA 10% 时 RLTR 95.9%/35.1%，SparseVLM 97.2%/40.7%；看对延迟更敏感还是对保分更敏感。[原表](https://arxiv.org/pdf/2612.10406v1#page=5)

![横轴反向的计算前沿](assets/rltr-frontier.png)

图 4-3（原 Figure 3，p.4）。两行是不同底座，横轴相对 FLOPs 从左至右减少，每点是不同保留比例。虚线是未剪基准。单项中读图文字提升明显，低预算的 MME、GQA 等分数仍会掉；只报相对均值看不到这种形态。[原图](https://arxiv.org/pdf/2612.10406v1#page=4)

![H20 延迟、预算插值和预热消融](assets/rltr-ablate.png)

图 4-4（原 Tables 2–4 和 Figure 4，p.6）。同一 H20、BF16、batch 1，Qwen 20% 时 RLTR 首词 46.7 ms、56.7 词/秒，对 VisionZip 44.3 ms、58.4 词/秒，但表中额外显存 47.3 MB 对 214.3 MB。仅 SFT 与 SFT+RL 在 10% 保留相差 4.9 个保留百分点，从零 RL 低于只预热。25% 未训练预算保留 93.2%。复现记录实际视觉长度、位置索引、GPU 型号和并发，并测试超稀疏 OCR 与不同分辨率。作者树内找到 Qwen GRPO 示例和训练器。示例为固定 20% 保留、10 条生成，与论文四档、每题 20 条排名的设置不同，未核验可直接复现论文配方的命令或发布权重。[原图表](https://arxiv.org/pdf/2612.10406v1#page=6)

<a name="paper-evo"></a>

### 5. EvoSight｜把自查成功后的修复过程，变成可迁移的工具使用训练需求

2026-12-07 v1。图上格子位置错一行，后续 Python 可以精确算出错误答案。EvoSight 把「先重新识图」与「已有输出是否支持结论」拆为并行检查，再从答错转答对的实例推导下一轮训练重点。基座 Qwen3.6-35B-A3B 总 35B、每词约激活 3B。它是本期工具强化方向的对照，模型存储和 H200 训练开销高于小型稠密底座。[论文](https://arxiv.org/abs/2612.10223) · [固定原文](https://arxiv.org/pdf/2612.10223v1)

![同模型的核验编排与训练样本选择](assets/evo-method.png)

图 5-1（原 Figure 3，p.3）。上面从最初答案派检查，感知角色用原图与独立的 Python 会话查行列；证据角色读完整先前轨迹，问工具究竟检验了什么；决策角色汇总矛盾并追加反馈。下面组合由失败到成功的纠错过程、归纳需求和精选的教师轨迹。被评估模型本身不接收参考答案。[原图](https://arxiv.org/pdf/2612.10223v1#page=3)

#### 同一套权重给三个角色，不同角色拿到不同证据

令 $`x`$ 为图和问题，$`\tau(x)`$ 为首次答题轨迹，包括思路、工具调用、观察和答案。核验编排记为 $`\mathcal H_\theta`$，给出反馈 $`F`$，$`p_\theta`$ 用相同参数续写修正版 $`\tilde\tau`$。感知专家看相关图和具体问题，看不到初始解题文本，可减少因看到旧答案而受锚定；证据专家反而需要完整前史，才能判断哪句推断超出观察。最多两轮、共五个感知或证据检查，同一轮可并行，最多追加一次聚合反馈。

```math
F(x)=\mathcal H_\theta(x,\tau(x)),\qquad
\tilde\tau(x)\sim p_\theta(\cdot\mid x,\tau(x),F(x)).
```

训练筛选的起点是 Zebra-CoT 题上 Kimi K3 的 27,743 条工具轨迹，只保留终答对的示范。用它们冷启一轮。再拿 7K 图文问答，让冷启版自己答并自查，筛首次错且复查对的样本。对这些样本，同模型从初始、修正及专家记录提取下次该怎么检验的描述，作为案例级学习偏好。用 Qwen3-Embedding-0.6B 编码，余弦距离的平均链接聚类成 16 组，同模型为每组归纳通用规则。

冻结的数据评估阶段，把每条 Kimi 轨迹的步骤各映射到一个相关偏好或无关，$`r(\tau)`$ 是相关步骤比例，$`n_{\ell_1},n_{\ell_2}`$ 是出现最多的两类各自计数。$`D_s`$ 是得分排名前 30% 的 8,323 条教师轨迹。下面 $`p_\theta`$ 按生成位置计算似然，工具输出留在上下文中。筛选分不是 策略更新中的奖励或二元偏好标签。

```math
s(\tau)=r(\tau)(n_{\ell_1}+n_{\ell_2}),\qquad
\mathcal L_{\rm SFT}=-\sum_{(x,\tau)\in D_s}\log p_\theta(\tau\mid x).
```

**手算。** A 条轨迹 10 步，6 步有关，其中前两类占 5 步，分数 3；B 条 5 步、4 步有关、全在前两类，分数 3.2。A 若再补 5 个同类别且真实相关步骤，比例和头部计数一起升高，可能反超，因此该式偏好更集中但也可能偏向较长的高相关示范。报告反思所依赖的数据只来自「模型能够纠正」的错误，难以见到自查也失败的类型。

```text
cold = supervised_finetune(base, correct_tool_teacher_traces)
pairs = collect_wrong_to_correct_revisions(cold, training_questions)
needs = cluster_and_summarize(cold, pairs, num_groups=16)
labeled_steps = classify_teacher_steps(cold, needs, teacher_traces)
selected = take_top_fraction(score_relevance_and_concentration(labeled_steps), .30)
evolved = supervised_finetune(cold, selected, iterations=300)
evaluate(evolved, with_and_without_verification=True)
```

![工具轨迹轮数和思考长度](assets/evo-data.png)

图 5-2（原 Figure 4，p.5）。左边横轴助手回合，样本中位数 5；右边按回合分箱统计思考字符，不能拿字符数当训练或推理 token 数。冷启全语言模型 SFT 1 轮，冻结视觉编码器和投影，16 张 H200、全局 32 条 packed 序列，长度至 131,072，AdamW $`4\times10^{-6}`$、衰减 0.01、余弦和 2% warm-up。继续 SFT 300 步；未披露墙钟、显存峰值、Kimi 标注接口费用。[原图](https://arxiv.org/pdf/2612.10223v1#page=5)

![用工具与不用工具的主要结果](assets/evo-main.png)

图 5-3（原 Table 1，p.6）。同底座且同继续训练步数，随机选 Kimi 数据的 SFT 基线四项均值 54.3，完整 EvoSight 59.2，绝对 +4.9 点。BabyVision 58.59→67.78，PerceptionBench 57.00→62.89。工具比较共用 SWE-Vision Python，预算和多专家前向数仍可能不同；PerceptionBench 使用固定 300 题子集，最后是三种评估随机种子的均值。[原表](https://arxiv.org/pdf/2612.10223v1#page=6)

![针对训练与在线核验的控制](assets/evo-ablate.png)

图 5-4（原 Table 2，p.7）。BabyVision 的基座继续 SFT、只加核验、只换训练数据、两者都启用是 58.6、62.1、64.3、67.8。只换数据的对照分离出训练侧收益，同时线上核验有额外开销。去感知专家降到 64.4，去证据专家降到 66.2。只按步骤相关度是 63.6，加入前两类集中计数 64.3。若复现，应冻结工具设置对照随机筛选和偏好筛选，记录可能由模型共享盲区造成的错误确认，并分别测有无测试时核验。已核验上游 SWE-Vision 链接，未核验 EvoSight 专用训练源码、精选数据或权重。[原表](https://arxiv.org/pdf/2612.10223v1#page=7) · [上游工具框架](https://github.com/UniPat-AI/SWE-Vision) · [SFT 训练文档](https://huggingface.co/docs/trl/en/sft_trainer)

## 按问题选精读

| 想深入的一个问题 | 论文 |
| --- | --- |
| 中间监督能否帮助模型做更长的视觉推理链 | [ComposeRL](#paper-compose) |
| 如何压低只靠语言猜中物体的教师概率 | [VA-OPD](#paper-va) |
| 小 VLM 怎么精准找出多次出现的动作 | [GAM](#paper-gam) |
| 一个策略怎样覆盖多个视觉词元预算 | [RLTR](#paper-rltr) |
| 怎样把模型成功纠错变成新的训练重点 | [EvoSight](#paper-evo) |

入门可看 [视觉语言模型课程](https://huggingface.co/learn/smol-course/unit3/1) 与 [Qwen3.5 作者博客](https://qwen.ai/blog?id=qwen3.5)，进阶可对照 [GRPO](https://huggingface.co/docs/trl/en/grpo_trainer)、[SFT](https://huggingface.co/docs/trl/en/sft_trainer) 和 [on-policy 蒸馏](https://huggingface.co/docs/trl/en/distillation_trainer) 文档。本文未复跑作者模型。[论文与代码清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-10/manifest.json) · [原图出处](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-10/assets/SOURCES.md)
