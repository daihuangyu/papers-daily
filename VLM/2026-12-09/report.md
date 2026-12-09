# 2026-12-09 VLM 后训练论文精读

## 论文速读

### 1. TROVE｜裁图里哪些细节值得老师教

学生从整图答题，老师看同一张图，再多看一批经过加权的局部图像小块。路由器先按问题给每个小块分配权重，老师再沿学生已经写出的答案逐词指导。

“看起来有关”不等于“教了有用”。作者复制同一个学生，分别让它从有局部证据和无局部证据的老师各学一步，然后用另一批题检查两者的答题变化。这个差异反过来训练路由器。部署只带学生。[精读](#paper-trove)

### 2. StreamAPD｜视频还没播到目标事件，模型能先等一等吗

离线视频模型容易答错时间点，也常在应该等待时抢答。作者先用同一个模型搭一个多步教师。遇到当下问题就先查当前片段，不够再翻过去。遇到等待事件的请求，教师每次判断该跳过、留证据还是回答，并过滤已说过的内容。

学生学一个明确的“回答”或“沉默”信号。老师确实要回答时，再用选过的帧给学生的回答逐词评分。上线后学生直接读已见视频，输出决定和回答。[精读](#paper-stream)

### 3. 注意力自教学｜模型自己找到了物体，为什么还选错方向

有的小模型说不清谁在左边，却已经把两件物体定位得相当准。作者用冻结模型自己的注意力找出两个中心，按题目里的方向比较，自动得到训练标签。

训练只把一个向量加在专门回答的位置。试题仍有人工标签用于评估，训练和选轮都用自动标签。在小模型上它能改善读出，若定位本身错了，或者基座已擅长读出，收益就小。[精读](#paper-slot)

### 4. ANCHOR｜检索找到了真片段，生成器为何还是答错

一个人可能在视频里多次做相似动作，检索会把它们一起返回。作者在训练包中保证放进真片段，再混入同视频最像的假线索，让当前模型对每道题给出多种回答。

每条答案既拿语义正确分，也拿证据定位分。第二个分数来自冻结基座复读该答案时对真片段的注意力。用两种分数共同更新生成器，部署时照常接检索器。[精读](#paper-anchor)

### 5. SAGE｜把读小字和局部核查交给短时工作的助手

负责全局的 4B 或 9B 模型先决定能否直接答。需要工具时，它给助手发局部任务和一份已有的操作步骤。助手在自己的上下文里裁图、读图或计算，最后只把简短结论和证据送回。

作者从大模型成功和失败的轨迹里提炼操作步骤，又用筛选后的多角色轨迹训练小调度器。实验能看出分开记历史和复用操作步骤各自贡献多少。[精读](#paper-sage)

## 技术精读

本期窗口为 2026-11-09 至 2026-12-09，按 arXiv v1 UTC 提交日记录，归档使用北京时间。方法、硬件与核心数字来自固定 v1 或作者代码。推导和手算例均单独标明。页码指原 PDF 的物理页。

<a name="paper-trove"></a>

### 1. TROVE｜用学生学完一小步的收益训练视觉证据路由器

2026-12-07 v1。连续裁窗会把相关物体和背景一起交给教师。让裁窗被关注更多往往有效，但注意力大也可能只是背景纹理显眼，并不能说明学生学得更快。TROVE 在 Vision-OPD 的学生生成轨迹上做蒸馏，用配对的短期参数更新检验局部小块值不值得教。[固定论文](https://arxiv.org/pdf/2612.10933v1) · [Vision-OPD 原文](https://arxiv.org/abs/2605.18740)

![TROVE 证据构造和双层优化](assets/trove-method.png)

图 1-1（原 Figure 2，p.3）。左列是普通裁图蒸馏，中列由问题和局部视觉特征生成连续权重，右列上半是真学生更新，下半是路由器对两条虚拟训练分支评分。部署时只有学生读原图，不调右半的路由器。[原图](https://arxiv.org/pdf/2612.10933v1#page=3)

#### 弄清楚哪个模型看什么

训练数据 Vision-OPD-6K 共 6,241 条，有整图 $`I_i`$、局部图、问题 $`q_i`$ 和答案 $`a_i`$。对第 $`i`$ 题，冻结视觉编码器给局部视野输出词元 $`u_{ic}`$，$`c`$ 是图块索引。路由器用冻结教师末层的问题与局部图混合池化、局部图的全局特征和当前块的投影计算内容分 $`s^{\mathrm{cont}}_{ic}`$。另以块间相对行、列偏移形成平均位置偏置 $`b_{ic}`$。以下 $`E_{ic}`$ 是注入老师的加权块，$`\sigma`$ 是 sigmoid，$`\phi`$ 是路由器参数，$`\theta,\bar\theta`$ 是学生、EMA 老师的 LoRA 参数。

```math
M_{ic}=\sigma(s^{\mathrm{cont}}_{ic}+0.5b_{ic}),\qquad E_{ic}=M_{ic}u_{ic}.
```

$`M_{ic}`$ 逐块独立缩放，和无需为 1。手算一块内容分 1.2、位置偏置 −0.4，总分 1.0、权重约 0.731。另一块总分 −1.0 得 0.269。数据形态和教师输入长度决定额外开销，连续加权本身没有跳过这些词元的计算。学生只看整图，从自己生成的前缀 $`y_{i,\lt t}`$ 做逐词对齐。论文先在有效回复位置取平均，再在内批取平均。若 $`P_{it},Q^b_{it}`$ 分别表示学生、分支 $`b`$ 的教师分布，蒸馏损失与两条虚拟更新写作如下。$`A`$ 是带当前优化器状态 $`\omega`$ 的一步更新，$`\mathrm{on}`$ 和 $`\mathrm{off}`$ 分别使用或撤掉额外局部证据，整图在两臂都保留。

```math
\begin{aligned}
\mathcal L^b_{\mathrm{in}}&=\mathbb E_{i\in B_{\mathrm{in}}}
  \left[|T_i|^{-1}\sum_{t\in T_i}D_{\mathrm{JS}}(P_{it},Q^b_{it})\right],\\
\theta^b&=A(\theta,\omega,\nabla_\theta\mathcal L^b_{\mathrm{in}}).
\end{aligned}
```

$`D_{\mathrm{JS}}`$ 是双方各对混合分布做 KL 再平均。$`T_i`$ 是有效生成位置集合。$`R(\vartheta)`$ 表示外批中参数为 $`\vartheta`$ 的学生对参考答案分配的平均概率，$`p_b=R(\theta^b)`$。$`\mathcal L_{\mathrm{CE,on}}`$ 是 evidence 分支对正确答案序列的逐词交叉熵。$`\mathrm{sg}`$ 对其参数停止反传。正差值越高，softplus 部分越小。

```math
\mathcal L_{\mathrm{out}}
 =\log\!\left(1+\exp(\mathrm{sg}[p_{\mathrm{off}}]-p_{\mathrm{on}})\right)
 +\mathcal L_{\mathrm{CE,on}}.
```

**推导与手算。** 两臂共享同起点、优化器状态、内批和学生采样。把外批分数 $`R`$ 在起点作一阶展开，两臂相减时起点项消失。一次 SGD 的近似增益会与 $`-\nabla R(\theta)^\top(g_{\mathrm{on}}-g_{\mathrm{off}})`$ 同号，其中 $`g_b`$ 是内批梯度。比如起点正确概率 0.30，无证据一步后 0.37，有证据后 0.46。额外证据的收益是 0.09，直接比初始得到的 0.16 会把正常更新收益也算给证据。对比项约 $`\log(1+e^{-0.09})=0.649`$，而打平是 0.693。对单步 SGD，路由器梯度包含 $`\partial_\phi\nabla_\theta\mathcal L^\mathrm{on}_{\mathrm{in}}`$，它刻画证据如何改变学生梯度。这也说明简单把老师所有 logits detach 会切断外环。论文附录讨论通用优化器映射，而 SGD 仅用于说明。[推导附录](https://arxiv.org/pdf/2612.10933v1#page=18)

```text
for inner, outer in paired_batches:
    paths = sample_student_on_original_images(inner)
    targets = teacher_logits(inner, paths, router(inner.crops))
    start = snapshot_trainable_state_and_optimizer()
    on = differentiable_virtual_step(start, js(paths, targets))
    off = virtual_step(start, js(paths, teacher_without_extra_crops))
    update_router(softplus(p_correct(off, outer).detach()
                            - p_correct(on, outer)) + answer_ce(on, outer))
    commit_student_update_from_inner_loss()
    update_ema_teacher()
```

学生和教师均为 Qwen3.5-9B，冻结基座，rank 8、alpha 16，EMA 0.05。学生和路由器用 AdamW，学习率分别 $`3\times10^{-5}`$ 和 $`10^{-4}`$，内外 batch 各 8，8 张 H200、两轮。作者配置给出学生提示 4,608、教师提示 6,144、训练回复 128 上限。训练还须为虚拟分支保梯度，论文未披露总卡时、显存峰值和相对同预算的端到端训练耗时。[作者配置与双层实现](https://github.com/ECNU-RAIL/TROVE)

#### 六项主结果与外批消融

![同底座和跨底座的细粒度理解结果](assets/trove-results.png)

图 1-2（原 Table 1，p.6）。对照同一 9B 底座的行，六项平均基座 73.37，Vision-OPD 79.68，TROVE 81.49。ZoomBench 从基座 52.07 到 68.52，HR-Bench 4K 从 85.75 到 89.88。蓝底为作者复评或新方法，非蓝底对照涉及公开引用结果，比较时训练配方和算力未统一。摘要的 +1.81 点恰是对 Vision-OPD 的差；若以表内数值最高的其他 9B 行 VisionRL2 80.10 为参照，差为 1.39 点。[原表](https://arxiv.org/pdf/2612.10933v1#page=6)

![双层目标的消融与域外结果](assets/trove-ablate.png)

图 1-3（原 Tables 2–3，p.8）。等权局部图 79.58，基于相似度加权 78.99，无对比损失 78.43，无答案交叉熵 79.36，完整 81.49。用更新前学生作对照 78.80，联合更新 79.80。四个域外任务平均 88.41，Vision-OPD 86.10；指标仍是作者统一评估下的表内结果。[原表](https://arxiv.org/pdf/2612.10933v1#page=8)

![路由器组成和是否使用不同外批的对照](assets/trove-router.png)

图 1-4（原 Figure 3，p.8）。左侧逐任务比较内容、位置与两者结合；右侧把外批复用成内批和保留独立外批对比。复用的验证更像在奖励刚学过的题，作者报告同批 80.22，完整 81.49。可先用小批样本记录配对分支的种子、优化器快照、LoRA/路由器梯度和内外分组，再做跨题对照。虚拟步差值只识别固定管线里的短期反事实，不能直接证明某个块在所有问题上有因果作用。[原图](https://arxiv.org/pdf/2612.10933v1#page=8) · [蒸馏基础](https://huggingface.co/docs/trl/en/distillation_trainer)

<a name="paper-stream"></a>

### 2. StreamAPD｜用两个决策词元把先找后答和等待时机蒸馏进视频模型

2026-12-07 v1。离线整段问答与时序互动有两个差异。现场问句的“现在”可能指最后几秒，旧片段越相似越容易误答。主动监控还要在触发前保持沉默，触发后避免连续复读。训练前的 StreamAgent 在同基座外面搭流程，StreamAPD 将其决策和证据条件下的分布交给学生。[论文](https://arxiv.org/abs/2612.11333) · [作者项目页](https://alexios-hub.github.io/StreamAPD-Page/)

![StreamAgent 教师与 StreamAPD 单阶段训练](assets/stream-method.png)

图 2-1（原 Figure 3，p.4）。上半 Immediate Answering 按当前片段、证据充分性、需要时的历史检索走。Proactive Monitoring 在等待/缓存帧/作答之间切换，回答审查负责防重复。下半蓝色分支只监督回答或沉默，紫色分支只在回答时对齐内容。老师由自己选出的证据作条件，学生保留截至当前的完整输入窗。[原图](https://arxiv.org/pdf/2612.11333v1#page=4)

#### 一条样本可以只教何时开口

从 ThinkStream 抽约 10K 视频-问题对，按 1 FPS 处理，覆盖回顾、即时及主动互动。教师预提取动作决定、答题帧。因连续流里静默样本占多数，PSTL 在状态跃迁附近选择静默监督，避免始终不答成为廉价解。给学生新增响应词元 $`s_r`$ 和静默词元 $`s_s`$。$`x`$ 是学生能看到的历史窗口，$`x'`$ 是教师选帧，$`q`$ 是题目，$`d`$ 为教师决定，$`y_{\lt t}`$ 为学生在给定响应词元后自己生成的前缀。$`p_S,p_T`$ 为学生、冻结教师的下一词分布。原文把回答分歧沿生成位置求和；公开实现用 Top-20 JSD，并对静默序列追加的一位 EOS 同样做硬标签交叉熵。下式沿用正文简写，省略额外 EOS 与批归约。

```math
\mathcal L=-\log p_S(d\mid x,q)
 +\mathbf 1[d=s_r]\sum_{t=1}^{L}
 D_{\mathrm{JS}}\!\left(p_T(\cdot\mid x',q,y_{\lt t}),
                         p_S(\cdot\mid x,q,s_r,y_{\lt t})\right).
```

交叉熵对决策 token 的 logit 梯度为预测概率减目标 one-hot。假设教师要求沉默，学生给沉默 0.2、回答 0.8，决策损失为 $`-\log0.2\approx1.609`$，内容项严格为 0。若教师要求回答且学生给回答 0.8，决策损失 0.223；两个示意词元的 JSD 为 0.04、0.07，则总损失 0.333。训练时教师的标签决定是否走内容臂，即使学生起初会乱选时机也能学习正确分支。SFT 对照直接模仿教师句子，APD 则对学生实际写出的前缀给分布信号。这个方法没有独立的环境奖励。

```text
for window, question, decision, teacher_frames in stream_agent_labels:
    loss = decision_ce(student(window, question), decision)
    if decision == RESPONSE:
        prefix_path = sample(student, window, question, RESPONSE)
        loss += answer_js(student, frozen_teacher, prefix_path,
                          student_frames=window, teacher_frames=teacher_frames)
    update_language_model_and_decision_tokens(loss)
```

Qwen3-VL-8B、Qwen3.5-4B/9B 三种底座，各自同底座教师，并测 9B 教 4B。冻结视觉塔和跨模态投影层，只训练语言模型和新增词元。verl，全局 60，一轮，余弦 $`10^{-6}\to10^{-7}`$。作者 README 给出的 9B 启动例为 3 个学生节点加 1 个教师节点、每节点 8 卡。此为可运行拓扑示例，论文未统一披露各主结果运行的 GPU 型号、墙钟或总卡时。作者仓库公开训练、推理、评估配置与模型入口。已核实公开模型卡与存档版本。README 记载推理代码先于本文发布，今天以完整论文首发日期入库。[代码及训练指南](https://github.com/Alexios-hub/StreamAPD) · [损失实现](https://github.com/Alexios-hub/StreamAPD/blob/main/streamapd/training/losses.py)

#### 等待、回答、保留离线能力各有代价

![九个流式基准的两种改动与跨尺寸教师](assets/stream-results.png)

图 2-2（原 Table 1，p.6）。总体最后一列按十个指标汇总九套基准。Qwen3.5-9B 的基座 35.70，外置 Agent 48.08，APD 48.84。SB-Pro 从 27.20 到 55.60，IPIBench 从 8.89 到 31.09；PhoStream 42.00 低于外置 Agent 47.58。4B 自教 46.52，9B 教 4B 到 48.20，SB-Pro 涨而 OVO 回落。评估窗默认最多最近 64 帧，1 FPS；其他原生流式系统可使用自身内存机制。[原表](https://arxiv.org/pdf/2612.11333v1#page=6)

![决策和内容损失的对照](assets/stream-ablate.png)

图 2-3（原 Table 4，p.8）。仅决策使 IPIBench 8.89→22.36，却会在另三项输出空答；仅内容蒸馏 SB-Pro 33.20。联合 JSD 为 55.60 和 31.09，Reverse KL 在两项分别 55.60 和 31.29。相对 Agent-SFT，JSD 在 IPIBench 的过早答 329→218，按时答 529→584。比较必须同时记录延迟、静默和空答，单一时机分不能代表有用应答。[原表](https://arxiv.org/pdf/2612.11333v1#page=8)

![离线能力和推理延迟](assets/stream-speed.png)

图 2-4（原 Tables 6–7，p.10）。离线四套基准、三种底座，降幅最多 1.00 点。9B 的 IPIBench 实验中采用 vLLM 与 prefix KV cache，作者相对外置 Agent 测得整体 2.25 倍、应答步 2.67 倍加速。外置 Agent 多调用不同提示/帧，缓存复用受影响。生产复现要分段记录静默频率、延迟计时起点、历史窗截断和缓存命中；等待触发晚于采样帧仍可能漏掉短事件。[原表](https://arxiv.org/pdf/2612.11333v1#page=10) · [视觉语言模型入门](https://huggingface.co/learn/smol-course/unit3/1)

<a name="paper-slot"></a>

### 3. 注意力自教学｜把空间定位信息接到作答读出上

2026-12-04 v1。模型错误可以出在没定位物体，也可以出在定位后没正确读出相对方向。本文从同一次冻结前向提取名词指向的图像注意，构造几何伪标签，然后仅学习一个对所有输入共用的隐藏向量。涵盖 Qwen3.5、Qwen3-VL、LLaVA、Gemma 4，主体评估 0.8B–9B，27B 用于观察适用边界。[论文](https://arxiv.org/abs/2612.08398) · [固定原文](https://arxiv.org/pdf/2612.08398v1)

![一次冻结前向、几何伪标签、答案槽向量](assets/slot-method.png)

图 3-1（原 Figure 1，p.2）。左侧从题干里的两个名字读注意图，中心按方向比较给出选项，右侧在原提示末尾复制一个词元，在指定层为这个额外位置加向量。示例图上的红框是资料原有标注，训练伪标签由注意力规则构造。[原图](https://arxiv.org/pdf/2612.08398v1#page=2)

#### 从平均注意到可训练的伪标签

冻结前向在约 44% 解码深度取最近的普通 softmax 注意层，混合架构的线性层不直接替代它。匹配物体词，按头平均其图像注意，减去图后全部文本词元的平均背景注意，屏蔽低于第 75 百分位的值。以下 $`w_j^o`$ 表示清理后物体 $`o`$ 对格 $`j`$ 的权重，$`\mathbf g_j`$ 是格中心。若分母无效、找不到名词或规则不确定，就退回基座答案。CV-Bench 按题指定的轴比较质心；EmbSpatial 对四个带方向的句子打有符号偏移，选最大的正值。

```math
\mathbf c_o=\frac{\sum_j w_j^o\mathbf g_j}{\sum_j w_j^o},\qquad
h'=h+\min(1,\|h\|/\|u\|)u,\qquad
\mathcal L=-\log\sum_{v\in F(\hat a)}p(v\mid h').
```

$`h`$ 为答案槽该层状态，$`u`$ 为共享向量，$`F(\hat a)`$ 是自动选项 $`\hat a`$ 的多种可接受首词形式。范数帽让添加量至多等于原状态大小。手算横坐标 1、3 的两个格，物体 A 权重 3、1 得 1.5，物体 B 权重 1、3 得 2.5，规则给 A 在左。若输出 A 的三种词元形式合计 0.6，损失是 0.511；若 $`\|u\|=4,\ \|h\|=2`$，实际增量长度为 2。真值不用来训练或选轮，测试精度仍需已标注题。

三维距离使用每头的图像质量与空间熵选定位头。每物体从图像注意质量前 30% 的头里给最低熵三头投票，跨训练数据取前三；针对相应题读平均头图的半峰连通区域和框底中心。$`x`$ 是底中心横坐标，$`y_b`$ 是底纵坐标，$`y_h`$ 是地平线，$`W`$ 为图宽，$`f`$ 是按 60 度水平视场得的焦距。平地、水平相机、相机高作为公共比例时，逆投影得到 $`X=(x-W/2)/(y_b-y_h)`$、$`Z=f/(y_b-y_h)`$。同焦距下距地平线 100 像素的脚点，估计深度是 50 像素的另一点的一半；地平线以上退回二维中心距。相机俯仰、悬空或不在同一地面会破坏近似。

```text
for fold in grouped_cross_validation:
    cache = encode_frozen_prefixes(fold.train)
    choices = spatial_rule(read_cleaned_object_attention(cache))
    slot_seed, slot_mlp = fit_answer_slot_ce(cache, choices, epochs=4)
    select_epoch_with_held_out_pseudolabels()
    deploy_only_vector(slot_mlp(slot_seed))
```

AdamW $`3\times10^{-4}`$、衰减 $`10^{-4}`$、最多 4 轮，冻结前缀可缓存。5 折位置关系实验的单折 455 训练、65 验证；CV-Bench Relation 共 650，EmbSpatial-2D 共 2,434。训练常用 256 维种子、约 470 万参数小 MLP 生成向量，评估时只存向量。作者也做了直接优化 $`u`$ 的对照；小 MLP 的训练参数与最终部署大小属于不同口径。[实现细节](https://arxiv.org/pdf/2612.08398v1#page=3)

#### 看收益是否只是抄训练标签

![四个模型系列的监督与无监督答案槽对照](assets/slot-results.png)

图 3-2（原 Table 1，p.4）。Qwen3.5-2B 在 CV-Bench 左右和上下题，冻结 77.7，几何伪标签 88.6，伪标训练 91.8，人工标签版 94.0。头号条件是伪标签比基座强，Gemma E4B 关系题伪标签精度 77.7，低于基座 82.5，向量仅 84.5，区间含零。9B 的 EmbSpatial-2D 88.5 和冻 27B 的 88.9 接近，限于该项。[原表](https://arxiv.org/pdf/2612.08398v1#page=4)

![只训一套关系题迁移到十六个任务](assets/slot-transfer.png)

图 3-3（原 Table 2，p.5）。冻结、伪标向量、人工 LoRA、伪标 LoRA 的比较来自同切分。作者先在源训练池的两半互相重标，再用新伪标签拟合一个向量，验证仍用原始注意力伪标签。同域基准从 91.8 到 89.8。向量 16 项均值提升 7.5，12 项显著；近域 +9.9、远域 +5.2，伪标 LoRA 是 +14.9/+5.9。3DSRBench 中高度和邻近子组下降，不能从总体迁移推断每类空间关系都改善。[原表](https://arxiv.org/pdf/2612.08398v1#page=5)

![T4 成本与部署参数](assets/slot-cost.png)

图 3-4（原 Table 3，p.6）。相同 2B、两张 T4 的单折墙钟，向量 15.3 分钟，伪标 rank-8 LoRA 43.8 分钟，约 0.51 与 1.46 卡时，假设两卡在整个所报区间均占用。部署 2,048 个标量、8 KB vs. LoRA 160 万可训练权重、6.4 MB。LoRA 合并后不增加提示长度，槽位多一个词元。用空图、错配图或随机标签做反事实，是排查模板捷径的低成本对照。[原表](https://arxiv.org/pdf/2612.08398v1#page=6)

![二维地图解三维近远的示例](assets/slot-distance.png)

图 3-5（原 Figure 4，p.7）。原图、全头平均热图、定位头框和地面投影依次比较。全头图扩散会抹掉脚点，定位头给几何规则更紧的框。2B 距离题另做专训，从 64.7 到 78.8；27B 的定位-读出差距很小，继续训练未必有益。当前未核验专用代码、向量权重或独立作者博文。[原图](https://arxiv.org/pdf/2612.08398v1#page=7) · [PEFT LoRA 文档](https://huggingface.co/docs/peft/en/developer_guides/lora)

<a name="paper-anchor"></a>

### 4. ANCHOR｜用真证据时间戳校准视频 RAG 生成器的偏好

2026-12-02 v1。视频检索出来的多个片段可能是同一个人做相似动作，答得通顺也可能来自错误片段。论文先用含真证据的受控实验把生成器与召回问题分开，再让生成器在候选答案中偏好兼顾正确和证据定位的回答。主底座 Qwen3-VL-4B-Instruct 与 Gemma-4-E4B-it，补充 Gemma-4-E2B。[论文](https://arxiv.org/abs/2612.03246) · [固定原文](https://arxiv.org/pdf/2612.03246v1)

![视频块构造、候选评分和策略更新](assets/anchor-method.png)

图 4-1（原 Figure 2，p.3）。最左把标注证据放进同视频难负样本；中间每题采样多条，原生成器的冻结副本复看每条回答在哪里看图，文本判官独立核对答案；最右按同题相对分更新。冻结副本与文本判官均只在训练使用。[原图](https://arxiv.org/pdf/2612.03246v1#page=3)

#### 把答对和看对拆成两个评分

$`q,x,y_i,y^*`$ 分别为问题、拼接的帧块、第 $`i`$ 条答案和参考答案。文本判官 Qwen3.6-35B-A3B 读题与答案对，仅比较首词 YES/NO 的 logit 差 $`\ell_i`$。$`\tau=2`$ 让相近答案仍有区分。另一条分支冻结初始化生成器 $`\pi_0`$，将 $`y_i`$ 教师强制输入，取固定三头从答案预测位置到视觉词元的注意。头由训练校准子集对证据的定位 AUROC 选出。对时间单元 $`u`$，总质量归一化后的 $`a_{iu}`$ 在该候选所有可见时间单元上和为 1；原文对头、目标词位置与时间单元内视觉词元求和。$`d_u`$ 是与最近标注证据的时间距离，$`\sigma=4`$ 秒为奖励核宽。

```math
C_i=\sigma_{\mathrm{sigmoid}}(\ell_i/\tau),\qquad
S_i=\sum_u a_{iu}\exp\!\left(-d_u^2/(2\sigma^2)\right),\qquad
r_i=C_i+3.5 S_i.
```

$`C_i`$ 约束语义正确，$`S_i`$ 衡量冻结锚点与时间标注重叠的程度。$`d_u=0`$ 时核权为 1，移开 8 秒变为 $`e^{-2}\approx0.1353`$。**手算。** 候选 A 的 $`C_A=0.8`$，对真片段和 8 秒外分别投 0.6/0.4，$`S_A\approx0.654`$。B 对应 $`C_B=0.9`$、注意 0.2/0.8，$`S_B\approx0.308`$。总分约 3.09 和 1.98，两条的均值中心化优势约 +0.55/−0.55。这种排序允许更扎实的候选战胜语义略高但证据弱的候选，意味着过大系数也可能压过真正答对的回答。注意靠近证据本身只是代理，不能证明内部因果依赖。

策略从 $`G=8`$ 条同输入候选的奖励里减均值 $`\bar r`$。直接中心化保留组间绝对奖励差的尺度，论文未除以标准差。$`\rho_{it}`$ 为训练策略与采样策略在同一词元上的概率比，$`\epsilon`$ 是裁剪宽度，$`\beta`$ 控制到冻结锚点的 KL。下面是最大化的简写，省略长度细节。

```math
A_i=r_i-\bar r,\qquad
J=\mathbb E_{i,t}\min\{\rho_{it}A_i,
    \mathrm{clip}(\rho_{it},1-\epsilon,1+\epsilon)A_i\}
    -\beta D_{\mathrm{KL}}(\pi_\theta\Vert\pi_0).
```

训练从 V-RAGBench 训练题取 120 秒一块。标注跨度重叠的块连续并保持时间顺序，插入位置随机；其他槽填同视频检索排名最高的非证据块，$`k=3,5,10`$ 等比例。作者用 Qwen3-VL-Embedding-8B 取候选。训练和域内评估保证证据存在，CG-Bench 则用实际 top-k，不保证命中。在域内 $`k=3`$ 删掉 25 个证据本身已经占三块的题，以保证还有干扰。域内评估 300 题、域外 315 题，各设置合计数和样本区别见附录。

```text
heads = rank_frozen_heads_on_training_calibration_subset()[:3]
for questions in batches:
    videos = embed_and_insert_gold_block_at_random_slot(questions)
    answers = rollout(generator, videos, group_size=8, temperature=1)
    correctness = judge_yes_no_logits(answers, references)
    grounding = frozen_anchor_temporal_mass(answers, videos, heads, gold_times)
    update_lora_with_centered_clipped_grpo(correctness + 3.5 * grounding)
```

LoRA rank 64、alpha 128，语言模型线性层，推理合并。75 步，每步 12 个输入，最多 256 新词元、3 张 H200，AdamW $`5\times10^{-5}`$、权重衰减 0.01。监督对照共享数据、底座、LoRA 和视觉预算，约匹配输入数量；GRPO 每输入多 rollout 加锚点与判官，墙钟、峰值显存、卡时和判官费用未统一披露。[训练附录](https://arxiv.org/pdf/2612.03246v1#page=14)

#### 比较固定证据、不同干扰量和真实检索

![域内受控实验和域外检索主结果](assets/anchor-results.png)

图 4-2（原 Table 1，p.6）。读域内 Noisy Avg.，Qwen 35.92→48.53、Gemma 34.55→44.61 点，分别 +12.61/+10.06。Qwen SFT 是 39.54。CG-Bench All 在真实检索下，Qwen 37.60→41.38，Gemma 28.17→36.93。域内另锁定基座在无干扰时已答对的子集，两模型在有干扰时均比 SFT 高 11.3 点，区间见附录，减少把整体解题变强误作抗扰的可能。[原表](https://arxiv.org/pdf/2612.03246v1#page=6) · [受控子集](https://arxiv.org/pdf/2612.03246v1#page=7)

![多个重复场景中的原论文注意热图](assets/anchor-attention.png)

图 4-3（原 Figure 4，p.8）。各列为检索片段，同一人的重复出现让无关片段很像真片段。彩色区域是预测时注意力，真证据列用 GT 标，示例中完整模型更集中且答对。单例用来读机制，整体证据定位见论文同页 Figure 5。[原图](https://arxiv.org/pdf/2612.03246v1#page=8)

![定位奖励和语义奖励分别移除的影响](assets/anchor-rewards.png)

图 4-4（原 Table 3，p.9）。Qwen Noisy 基座 35.92、仅定位 40.15、仅正确 43.50、两项合用 48.53。只换成文本判官定位分的对照也在同页。作者另替换 VideoAgent/WorldMM 生成器，Qwen 为 +8.9/+10.1 点。部署首先要记录证据召回率，再按是否命中分组报告生成改善。热图还受时间采样、预测位置选择和跨片段边界影响。专用代码、LoRA 权重和作者博文未核验，复现可先按附录确定帧与拼接时间坐标，再复刻奖励和去分项对照。[原表与代理检索实验](https://arxiv.org/pdf/2612.03246v1#page=9) · [GRPO 文档](https://huggingface.co/docs/trl/en/grpo_trainer)

<a name="paper-sage"></a>

### 5. SAGE｜训练小调度器，用隔离上下文和可复用技能做视觉工具推理

2026-12-07 v1，作者注明 AAAI 2027 接收。长工具轨迹含中间图、代码与无效尝试，全塞回全局模型会消耗上下文。SAGE 让小调度器选择直接答或委派，冻结子代理自己执行局部图像操作。路由同时决定“要验证什么”和“沿哪种流程找”。本文主训练对象是 4B/9B 调度器。其 27B 子代理是额外测试配置，解释主结果时须区分总执行预算和调度器大小。[论文](https://arxiv.org/abs/2612.11154) · [作者项目与代码](https://github.com/VoyageWang/SAGE)

![SAGE 单代理、上下文隔离和技能路由原架构](assets/sage-method.png)

图 5-1（原 Figure 2，p.2）。A1 把所有历史给单代理，A2 仍是单代理但有技能，B1 启用委派但无技能，B2 两者一起用。子代理内部累积图像、操作及观察，主代理收到的是紧凑报告。图右还比较上下文和失败后的恢复，不能只读单个工具调用。[原图](https://arxiv.org/pdf/2612.11154v1#page=2)

#### 一次委派的输入、输出和监督信号

$`H_k^o`$ 为全局第 $`k`$ 轮的简洁状态，含问题、调度轨迹和能重用的图像登记表。$`M`$ 是路由指南，$`r_k^o`$ 是当前规划文本，$`a_k^o`$ 是动作，只能终答 $`A(y)`$ 或委派 $`D(P)`$。$`P=(I,C,T,S)`$ 中 $`I`$ 指局部指令、$`C`$ 是必要上下文、$`T`$ 是图像执行工具、$`S`$ 是选中的技能。子代理第 $`t`$ 步仅使用自己的历史 $`H_t^s`$，输出推理 $`r_t^s`$ 和图像操作 $`a_t^s`$，执行后观察 $`o_t^s`$ 留在该上下文。终止时报告状态、文字与证据，证据图可选且至多一张被主流程留存。

```math
\begin{aligned}
(r_k^o,a_k^o)&\sim\pi_o(\cdot\mid H_k^o,M),&
a_k^o&\in\{A(y), D(P)\},\\
(r_t^s,a_t^s)&\sim\pi_s(\cdot\mid H_t^s,S),&
o_t^s&=\mathrm{Exec}_T(a_t^s).
\end{aligned}
```

例如读船右侧编号。主代理传原图索引、目标范围及放大核查技能；子代理先定位船身，测试多个裁窗。太窄而丢掉笔画时返回 Uncertain 和证据，主代理可以重派带更大范围的子任务。附录有多轮局部裁图找隐藏数字的轨迹。一种简化的记账方式是若两次子任务各产生 1,200 词历史、各回传 80 词报告，则忽略图像、协议和主代理规划时，全局只新增 160 词，局部仍实际花 2,400 词。这些是示意预算，不是论文实测时延。[原文失败恢复](https://arxiv.org/pdf/2612.11154v1#page=40)

技能是文档化流程和可选的已经验证的图像处理组件。先用带工具的 Qwen3.5-397B-A17B 轨迹归纳技能，再由冻结 9B 在 8 题各跑 4 次，397B 根据成功/失败轨迹提修改。在开发集过验证，修改不能降总体，新技能要超过门槛；两次迭代后有 10 个技能、13 个视觉组件。调度器数据另有 28,591 条多代理轨迹，其中 17,424 答对，经规则剩 9,803，Gemini-3.1-Pro 成功打分 9,460。打分覆盖推理、指令、技能、证据综合、效率，平均至少 3.5 且每项大于 1，得到 8,121 条。大模型/判官只参与数据构造，测试用另一固定 27B 校验器。

主参数训练为 LoRA SFT，判官分用于筛选。以下为标准掩码 SFT 写法，用来说明监督落在何处。$`y_t^o`$ 是示范中调度器的目标词元，$`m_t`$ 选择受监督目标，$`\theta`$ 为调度器的可训练参数。子代理权重冻结；遮罩的精确对齐应核对序列化配置。

```math
\mathcal L_{\mathrm{SFT}}
 =-\frac{\sum_t m_t\log\pi_\theta(y_t^o\mid H^o,y_{\lt t}^o)}
         {\sum_t m_t}.
```

如果示范中两个训练位置的正确词概率为 0.8、0.5，等权损失 $`(-\log0.8-\log0.5)/2\approx0.458`$。未作为目标的观察词元遮罩为 0，即便它作为上下文影响后续预测，也没有直接目标项。该方法没有对小调度器执行 GRPO，强化来自数据筛选和离线技能迭代。

```text
skills = induce_skills_from_tool_teacher_trajectories()
for t in range(2):
    proposed = reflect_on_frozen_subagent_rollouts(skills)
    skills = accept_if_development_set_checks_pass(proposed)
sft_data = filter_teacher_orchestration_traces(correct=True, quality_gate=True)
orchestrator = train_lora_on_demonstrations(sft_data, epochs=3)
while within_budget():
    action = orchestrator(global_state, routing_guide)
    if action.is_answer(): return action.answer
    report = run_local_visual_subagent(action.package)
    global_state.append(compact_report(report))
```

Qwen3.5-4B/9B 调度器 rank 64、alpha 128、有效 batch 32、三轮、24K 训练上限、图像一百万像素，BF16、ZeRO-3、FlashAttention 2、学习率 $`10^{-4}`$ 余弦、5% warmup。推理至多五调度轮与五子任务，每子代理 15 局部操作步及 64K 上限。未核验训练 GPU 卡数、总卡时、判官支出。作者数据包含 16,473 张输入与工具图，已公布 4B/9B 权重、8K 训练集、推理及技能构建入口。闭源筛选和完全相同教师轨迹的重采样成本另计。[数据集](https://huggingface.co/datasets/yujl24/SAGE-SFT-8K) · [实现](https://github.com/VoyageWang/SAGE)

#### 两个因素分别切换，避免把更大子代理当成训练增益

![细节感知基准及调度器、子代理尺寸组合](assets/sage-results.png)

图 5-2（原 Table 1，p.4）。4B 调度配 9B 子代理，V* 94.0、HR-4K/8K 86.6/85.1、VisualProbe Hard 50.6；直接 9B 为 87.4/84.8/81.5/36.8。4B+27B 在 Hard 得 56.3，增大子代理有效但前向成本变了。SAGE 取八次运行平均，不是至少一次成功。单模型与多组件的总预算不同。[原表](https://arxiv.org/pdf/2612.11154v1#page=4)

![锁定 O9B-S9B 的委派和技能消融](assets/sage-factorial.png)

图 5-3（原 Table 3，p.6）。固定 9B 配置和共同基准，A1/A2/B1/B2 宏平均 71.5/74.9/75.3/77.7，MVToolBench 36.0/45.3/45.4/48.5。通过 A1 对 A2、B1 对 B2 看技能，通过 A1 对 B1、A2 对 B2 看架构变化。这个对照比把跨模型榜单直接相减更接近方法效果。[原表](https://arxiv.org/pdf/2612.11154v1#page=6)

![技能迭代及固定子代理的 SFT 对照](assets/sage-refine.png)

图 5-4（原 Figure 4 和 Table 4，p.6）。上图 v1 是归纳原版，v2/v3 是两次反思后的技能库，v2 曲线在任务间不同步。固定 9B 子代理后，调度 SFT 将 4B 宏均 65.5→71.0、9B 67.2→71.2。论文表 5 的子代理完成报告率 50.2%→83.6%，代码执行次数每运行 3.5→3.4。复现应固定动作预算并记录组合模型的实际延迟、证据图留存和失败重试，与技能库迭代分开计量。程序性视觉技能也会受工具接口和图像分布变化影响。[原图表](https://arxiv.org/pdf/2612.11154v1#page=6) · [SFT 文档](https://huggingface.co/docs/trl/en/sft_trainer)

## 按问题选精读

| 想深入的一个问题 | 论文 |
| --- | --- |
| 视觉证据是否让学生下一步真的学得更好 | [TROVE](#paper-trove) |
| 如何让视频模型按时回答也学会等待 | [StreamAPD](#paper-stream) |
| 冻结模型的注意图能否代替空间标签 | [注意力自教学](#paper-slot) |
| 真片段已检索到，怎样压住相似干扰 | [ANCHOR](#paper-anchor) |
| 怎样用小模型调度局部裁图和核查 | [SAGE](#paper-sage) |

基础可先读 [VLM 入门](https://huggingface.co/learn/smol-course/unit3/1)、[LoRA 配置](https://huggingface.co/docs/peft/en/developer_guides/lora) 与 [Qwen3.5 作者博客](https://qwen.ai/blog?id=qwen3.5)。进阶可对照 [SFT](https://huggingface.co/docs/trl/en/sft_trainer)、[蒸馏](https://huggingface.co/docs/trl/en/distillation_trainer) 与 [GRPO](https://huggingface.co/docs/trl/en/grpo_trainer) 的实现。本文核对了作者公布结果和可访问的源码，未复跑训练。[论文与代码清单](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-09/manifest.json) · [原图来源](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-09/assets/SOURCES.md)
