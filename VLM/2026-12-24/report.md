# VLM 训练与后训练论文精读 · 2026-12-24

检索窗口为 2026-11-24 至 2026-12-24（北京时间），本期收录 5 篇。首发日期采用 arXiv v1 记录。云端日程仍暂停，本期由本机补位。

## 论文速读

### 1. P2C · 视频助手什么时候该准备，什么时候该取消？

水壶刚举起来时，助手可以准备提醒。水壶放回桌上，准备就该撤掉。只训练「要不要说」会漏掉这些动作。P2C 让 4B 模型在等待、准备、取消和回应之间选择，再用学生自己走过的状态判断下一步该做什么。老师看额外证据，给四种动作的概率。推理时保住开始准备前后的关键帧，真正回应时才交给另一个模型。 [读精读](#paper-p2)

### 2. PriorFlat · 只用文字训练，让模型更愿意相信图片

如果一只画出来的孔雀有三条腿，模型可能仍答「两条」。作者先逐层限制语言模型看图，找出输出容易切换为熟悉答案的层。再只微调这些层，两类文字例子教它有证据就跟证据，没证据就少偏向某一候选。训练没有图片，测试却能看见对异常图片的改善。普通图片仍要另测，以免压掉原本有帮助的知识。 [读精读](#paper-prior)

### 3. 绘图能力 · 学会把线放对位置，再补回语言推理

研究把绘图拆成临摹、按提示放置图形、把符号变成图等任务。先用程序生成大量带目标笔画的例题，微调模型输出可执行的画图指令。训练后模型在部分新图里能把笔画放得更准，但也变得很少写推理。第二阶段让学生自己回答文字问题，由同一模型的初始版本提供逐词分布，帮助恢复这一行为。 [读精读](#paper-draw)

### 4. SEAR-VLM · 一张图只编码一次，然后问任意一块区域

全图向量能说图里有鸟，却未必能告诉你画框里的鸟是什么。SEAR 复用整张图的图块特征，只从指定框或掩码中汇聚向量，再和文字比较。训练数据由较大的图文模型读一遍图，同时给区域、类别、属性和容易混淆的标签。训练主要更新小读出头，适合关心细粒度图文检索的人。 [读精读](#paper-sear)

### 5. Ossa · 用 4B 模型统一骨骼影像的多种研究任务

团队把报告、公开标注、书刊案例和 CT 投影改写成训练问答，覆盖九个部位。训练时只动一部分模型，让它学会按题输出短答案、位置或者报告。实测既看本院留出样本，又看外部数据，还做了删数据源的对照。适合研究专业小模型该怎样组织数据，以及怎样识别评估边界。 [读精读](#paper-ossa)

## 技术精读

<a name="paper-p2"></a>

### 1. Prepare to Commit · 让 4B 视频控制器学会撤销准备

首发 2026-12-22。控制器基于 Qwen3.5-4B，添加语言 LoRA 及四个共享输入和输出的新动作行。回答内容由独立 Worker 生成，论文对部分任务固定 Qwen3.8-VL-27B Worker。 [论文](https://arxiv.org/abs/2612.36752v1) · [原文 PDF](https://arxiv.org/pdf/2612.36752v1)

#### 两种标注粒度与学生历史

![P2C 自己走过的状态决定监督动作](assets/p2-method.png)

图源为 Figure 2，第 3 页。同一帧里事件已撤回，但左侧历史先做了准备，应该取消。未曾做准备的历史则保持等待。图中先采学生动作，再从相同视频和状态构造教师提示，推理时没有提示。 [原图](https://arxiv.org/pdf/2612.36752v1#page=3)

控制器动作是等待、准备、提交回答及取消。设 $`b_t`$ 表示此前有未结束的准备，$`A_t`$ 是合法动作集。$`b_t=0`$ 时屏蔽取消，但提交始终可做。原来多数二值标注只知道沉默还是回应。若标注允许集合为 $`Y_t\subseteq A_t`$、模型给合法动作概率 $`\pi(a\mid s_t)`$，则二值项是 $`-\log\sum_{a\in Y_t}\pi(a\mid s_t)`$。把概率加起来才取对数，所以同一概率质量在不同沉默动作间挪动，损失不变。四态复核标签的集合只包含一个动作。初始 SFT 按 90% 原生和 10% 复核样本混合。

令 $`q`$ 为用户请求、$`e_t`$ 为复核的可见证据和事件阶段、$`H_{\lt t}`$ 为学生已经采样过的动作。教师目标动作 $`a_t^\star=R(q,e_t,H_{\lt t})`$ 由规则重算。只允许一次的请求即使过早回答也会关闭，重复任务按同一事件抑制重复回应。合法性只能过滤不可能取消的动作，不能筛出在有准备时仍然等待的错误。DAS 把这类错误也纳入抽样，每批瞄准 64 个错误、32 个正确提交、32 个其他正确动作。

#### 特权教师、损失和成本

```math
\begin{aligned}
P_t(a)&=\mathrm{sg}[\pi_{\theta_k}(a\mid s_t,\xi_t)],\qquad
Q_t(a)=\pi_\theta(a\mid s_t),\\
\ell_R(t)&=\sum_{a\in A_t} Q_t(a)\log\frac{Q_t(a)}{P_t(a)},\\
\mathcal L_{\mathrm{OPSD}}&=0.2\,\mathrm{mean}_{t\in S_k}\ell_R(t)
+1.8\,\mathrm{mean}_{t\in B_k}\ell_{\mathrm{bin}}(t).
\end{aligned}
```

$`\theta_k`$ 是当前轮采样快照，$`\xi_t`$ 是证据加动作提示，$`\mathrm{sg}`$ 停止梯度，$`S_k,B_k`$ 分别是复核样本和原生回放。两个批次各为 128，0.2:1.8 恢复原生与复核的 9:1 损失比例。反向 KL 在四个合法动作上按学生概率加权。**手算（只保留两个候选的简化例）**。学生等待/取消为 0.8/0.2，老师为 0.2/0.8，反向 KL 为 $`0.6\log4\approx0.832`$ nats。如果标签只要求沉默且两项都合法，那么两项概率和是 1，二值项为 0，缺少区分信号。

OV21 的 85,362 次选择仅 4,634 次要说话。805 次四态复核决策中 728 用于初训，77 留验证。续训针对 162 段视频的难边界重新得到 1,483 决策。初训在 16 张 H100 上跑 1,024 步，报告第 256 步作为公共起点。续训两路分别跑 200 步，rank 32、scale 64、LoRA 峰值学习率 2e-6，动作行 2e-5。论文给卡型和步数，未给完整训练卡时。 [训练设置](https://arxiv.org/pdf/2612.36752v1#page=14)

```text
student_actions = rollout_without_hints(controller, reviewed_frames)
targets = recompute_from_evidence_and_student_history(student_actions)
states = rebalance_errors_and_correct_decisions(student_actions, targets)
teacher = score_same_legal_actions(states, extra_evidence_and_targets)
update(reverse_kl(student_scores(states), stop_gradient(teacher)), binary_replay)
```

推理将最近两帧和准备起点附近作为固定帧，剩余均匀填满预算。直接取词表中四个动作行，与全词表投影后索引在相同隐藏状态上数学等价。可选的预填充缓存有最大 token 预算，取消要释放，提交只在完全相同前缀和多模态输入时复用。

#### 定时基线、消融与复现

![P2C 在三个持续视频评测的定时指标](assets/p2-main.png)

图源为 Table 1，第 6 页。初始模型相同，和继续 SFT 比，LiveProBench 事件敏感性 71.19%→74.11%，Omni-MMI 主动提醒 49%→57%，IPI 连续定时 43.52%→44.34%。最后一项配对区间跨零，不能当作确定的提升。 [原表](https://arxiv.org/pdf/2612.36752v1#page=6) · [区间与延迟](https://arxiv.org/pdf/2612.36752v1#page=8)

![P2C 选择策略、教师提示和散度对照](assets/p2-ablation.png)

图源为 Table 3，第 7 页。两种目标都按学生历史重标。动作提示给噪音拒绝的收益有限，加证据后可达 97%。反向 KL 在八项里赢六项，前向 KL/JSD 各有占优项。状态引导压缩和直接解码相对全窗口把控制器中位时间降 31.7%，排除预处理。复现优先核查撤销转移、一次性请求关闭以及延迟统计范围，再揭盲比较是否减少过早触发。作者仓库可见训练目标、采样、推理及评估目录，本期未重跑。 [原消融](https://arxiv.org/pdf/2612.36752v1#page=7) · [作者代码](https://github.com/Zenithwaltzxystus/Prepare-to-Commit) · [LoRA 教程](https://huggingface.co/learn/llm-course/chapter11/4)

<a name="paper-prior"></a>

### 2. PriorFlat · 只在被定位的语言层压低无证据先验

首发 2026-12-22。底座为 Qwen3-VL-8B、InternVL3.5-8B、Gemma-3-12B-it。仅训练语义中间层中的 LoRA，规模分别 7.3M、6.7M、2.0M。 [论文](https://arxiv.org/abs/2612.36063v1) · [原文 PDF](https://arxiv.org/pdf/2612.36063v1)

#### 找到和先验切换相关的层

![PriorFlat 文本训练与图文测试过程](assets/prior-method.png)

图源为 Figure 1，第 2 页。中间展示文本训练的三类输入。下游仍用原视觉编码器，从图像得到证据。文本微调更改的是使用证据的行为。 [原图](https://arxiv.org/pdf/2612.36063v1#page=2)

扫描截止层 $`\ell`$。允许文本位置在层 $`0,\ldots,\ell`$ 读取视觉 token，之后把对应注意力 logits 设为负无穷。仍允许文字间相互注意，因此前层进入文字向量的视觉信息可以继续被使用。在与常识一致的原始图像上，记 $`g(\ell)`$ 为真值命中率、$`t(\ell)`$ 为无图访问答案的命中率。终点 $`e`$ 取真值曲线从下方追上另一曲线的最后一次。起点找 $`e`$ 之前变化最大的过渡，评分为 $`(|\Delta t(\ell)|+\Delta g(\ell))[t(\ell-1)-g(\ell-1)]_+`$，其中 $`\Delta`$ 为相邻截止层的差，$`[x]_+`$ 把负值截为零。最早四层与最后 20% 层不参与选边界。三模型选成 9–20、9–19、10–12。这个分析依赖掩码干预，不能推出某个神经元存了哪条常识。 [定位曲线](https://arxiv.org/pdf/2612.36063v1#page=4)

#### 文本 SFT 如何平坦化相对概率

160 条材料、形状事实各生成三条样本，即陈述符合常识、陈述冲突、无陈述只有问题。Claude Opus 5.5 生成，类别配平，论文要求对象不与评测集合重合。按事实切成 432/48。前两类用答案 CE。令 $`V_a`$ 为属性 $`a`$ 的候选标签，$`z_\theta(v)`$ 是候选答案对数分数。无证据项为

```math
q_\theta(v)=\frac{\exp z_\theta(v)}{\sum_{u\in V_a}\exp z_\theta(u)},\qquad
\mathcal L_{\mathrm{flat}}=-\frac1{|V_a|}\sum_{v\in V_a}\log q_\theta(v).
```

把均匀分布 $`U`$ 写进交叉熵，其值等于 $`\log|V_a|+D_{\mathrm{KL}}(U\|q_\theta)`$。常数项对参数不变，最小值要求候选内相对均匀。它不强制全词表均匀。训练优化 $`\mathcal L_{\mathrm{CE}}+\mathcal L_{\mathrm{flat}}`$，无 RL 奖励。**手算。** 若两候选为 0.9/0.1，平坦项约 1.204，变为 0.5/0.5 时约 0.693。若有明确上下文，正确答案的 CE 则鼓励把概率转向证据对应项。

```text
begin, end = locate_transition_on_original_images(attention_cut_sweep)
freeze_backbone_and_attach_lora(begin, end)
for text_batch in three_way_fact_variants:
    loss = confirmed_answer_ce(text_batch)
    loss += uniform_ce_on_candidate_labels(question_only(text_batch))
    train_only_the_adapter(loss)
```

适配注意力及 MLP 投影，LoRA rank 8、缩放超参 16、dropout 0.05。AdamW 学习率 1e-4、batch 16，入选分别 8、2、11 epochs。文本验证和 COCO 300 个是非问题共同用于筛查。推理适配强度分别 1、0.75、1，后一个数值调小不等于训练规模更小。未核验训练时长或总卡时。 [训练](https://arxiv.org/pdf/2612.36063v1#page=6)

#### 反事实图像和普通图像分开看

![PriorFlat 反事实提升及未训练属性类别](assets/prior-main.png)

图源为 Figure 4，第 7 页。左图的点代表方法按三个底座平均的准确率、偏误率变化，横纵坐标都要看方向。右侧按未用于文本训练的颜色、大小及计数作组别。在 ViLP-P 上 Qwen3-VL-8B 为 51.67%→72.00%，偏误率 30.83%→13.50%。不同任务的标签集合与冲突构造不尽相同。 [原图](https://arxiv.org/pdf/2612.36063v1#page=7) · [完整数据表](https://arxiv.org/pdf/2612.36063v1#page=8)

![PriorFlat 选层对照](assets/prior-ablation.png)

图源为 Table 5，第 9 页。固定适配强度 1。Qwen 只训选中层，反事实平均 +7.21 点、原图 -3.32 点。全层分别 +6.68、-2.18 点。需要保住常识一致场景时，不能只取反事实最优。复现应固定式样、答案解析和 LoRA 强度，验证无图、正常图、异常图及开放回答是否同时成立。公开仓库含源码、数据、配置及 checkpoint 目录，未重跑。 [原表](https://arxiv.org/pdf/2612.36063v1#page=9) · [作者实现](https://github.com/AikyamLab/priorflat) · [项目说明](https://peanutbutter6488.github.io/priorflat-aikyamlab/)

<a name="paper-draw"></a>

### 3. Measuring and Improving Drawing Abilities · 合成笔画监督与文本 OPD

首发 2026-12-22。论文评测 20 个模型，对 Qwen-VL-3 32B、论文写作 Qwen-VL-3.5 27B 的模型以及 Gemma-4-E4B 做两阶段训练。Gemma 名称里的 E4B 是有效参数口径。 [论文](https://arxiv.org/abs/2612.37223v1) · [原文 PDF](https://arxiv.org/pdf/2612.37223v1)

#### 可执行画图语言和合成任务

![绘图的三类合成训练任务](assets/draw-method.png)

图源为 Figure 4，第 6 页。三组分别练习视觉复现、在已知图中放置笔画、从符号推导图形。绿色标目标，灰色给输入。它们共同训练笔画定位，基准上的缺形补画未在训练任务中直接出现。 [原图](https://arxiv.org/pdf/2612.37223v1#page=6)

模型给指令序列，M 表示移动笔尖，L 表示画到下一点的线段。模型输出解析为 SVG 折线，评测画布 504×504 像素。训练例由程序控制图元、位置、颜色及任务模板，并做视觉和提示增强。约 82.8K 例、62M token，其中 25K 复现、47.8K 空间引导、10K 符号转视觉。训练任务中一部分合成推理约占全部目标 token 的 6%。第一阶段只在输出 token 上做监督 CE，图像和问题是条件。训练后，格式和局部位置有改善，推理行为却出现下降。

#### 原始模型如何当老师

第二阶段用 Alpaca 文字请求和当前带绘图适配器的学生生成回答。老师为同一底座的初始 checkpoint。设 $`T`$ 是教师 Top-16 token 集，加一个「其余词」的桶记成 $`\mathcal U=T\cup\{\mathrm{other}\}`$。$`p_i,q_i`$ 是同一前缀下教师、学生分别对桶的概率，其他桶的概率为一减去 Top-16 的和。每位置的前向 KL 是

```math
\ell_{\mathrm{OPD}}=\sum_{i\in\mathcal U}p_i\log(p_i/q_i).
```

老师分布固定，展开成对学生分桶分布的交叉熵减教师熵，所以压低学生在老师认为重要的桶上漏掉的概率。合并其余词能降低匹配开销，也丢掉这些词之间的比例差异。**手算。** 一个老师 0.7/0.2/0.1、学生 0.5/0.3/0.2 的三桶示意，其前向 KL 为 $`0.7\log(1.4)+0.2\log(2/3)+0.1\log(0.5)\approx0.085`$ nats。不是直接奖励推理长度，教师中该行为的概率提供监督。

**读图指标。** 对抄图，$`A`$、$`B`$ 表示输出笔画和参考笔画上采样的点集。$`d(A,B)=|A|^{-1}\sum_{a\in A}\min_{b\in B}\|a-b\|_2`$ 单向衡量每个输出点的最近参考距离。Chamfer 取 $`[d(A,B)+d(B,A)]/2`$，把多画和漏画都计入。若参考在横轴上有点 0、4、预测只有 0，则两个方向是 2 和 0，对称值 1 像素，尽管输出点本身完全命中。

```text
for image, instruction, target_strokes in synthetic_mixture:
    train_lora_on_completion_tokens(render_as_commands(target_strokes))
for text_prompt in instruction_following_prompts:
    completion = sample_current_student(text_prompt)
    teacher, student = replay_same_completion_prefixes(completion)
    train_lora(forward_kl_with_teacher_top16_and_tail(teacher, student))
```

双阶段对视觉及语言 linear 用 rank 16、alpha 16 的 LoRA。SFT 一遍 324 步，batch 256，学习率峰值 2e-4，4 张 H100。第二阶段约 19,944 题，155 步、128 rollout/步、学习率 4e-5，3 张 H100 分开服务教师、采样、优化。Gemma 该配置用时 3.6/5.5 小时，按设备数乘各段时间约 30.9 GPU·小时，是据报告时长的换算。 [超参及设备](https://arxiv.org/pdf/2612.37223v1#page=14)

#### 结果与迁移限制

![绘图训练前后按任务对照](assets/draw-main.png)

图源为 Table 2，第 7 页。临摹用像素误差越小越好，其余列的准确率越高越好。Gemma 抄图 43.32→23.21 px、图形补全 0→0.26，函数题 0.10→0.02。Qwen 27B 抄图 18.61→3.85 px，函数 0.62→0.44，不能把定位收益推给所有符号任务。提交可解析率、CLIP 识别、几何规则和模型裁判都各有测量对象。 [原表](https://arxiv.org/pdf/2612.37223v1#page=7) · [示例](https://arxiv.org/pdf/2612.37223v1#page=8)

![绘图任务族消融](assets/draw-ablation.png)

图源为 Table A6，第 23 页。32B 的完整版临摹误差 10.58 px，去掉复现类 27.04 px。去掉符号类，函数准确率从 0.74 到 0.28。该消融是 32B 单一路线，不能替代 4B 的同样结论。复现先锁住坐标画布、抽样间隔和解析失败计分，再分开评估 SFT 后与文本蒸馏后。项目展示和交互任务空间可访问，未核验完整训练发布。 [原消融](https://arxiv.org/pdf/2612.37223v1#page=23) · [作者项目](https://potpov.github.io/vlm-drawing/) · [SVG 入门](https://developer.mozilla.org/en-US/docs/Web/SVG)

<a name="paper-sear"></a>

### 4. SEAR-VLM · 给对比式视觉语言模型加区域读出

首发 2026-12-21。主底座 SigLIP2-L/16-384，冻结视觉主干和文本端时仅训 12.6M 的池化头及计分参数。附加视觉 LoRA 时 15.7M 可训。论文也在 CLIP、DINOv3 的特征上验证，属于开放词表区域编码。 [论文](https://arxiv.org/abs/2612.35003v1) · [原文 PDF](https://arxiv.org/pdf/2612.35003v1)

#### 图像编码、掩码池化与标签

![SEAR-VLM 复用图块特征的区域读出架构](assets/sear-method.png)

图源为 Figure 3，第 4 页。整图输入视觉编码器，缓存图块特征。每个框或掩码给池化头一组可见图块，文本嵌入空间固定。原始全图池化头可以保留副本，区域和全图一起用。 [原图](https://arxiv.org/pdf/2612.35003v1#page=4)

用 $`X`$ 表示缓存图块，$`p`$ 表示学习的探针。第 $`h`$ 个头的查询、键、值分别为 $`Q_h=pW_h^q,K_h=XW_h^k,V_h=XW_h^v`$。$`d_h`$ 是头宽。区域 $`r`$ 用掩码 $`M_r`$，图块自身面积至少 25% 在区域内得 0，其他得负无穷。若没有满足者就取框相交的图块。单头为 $`\mathrm{softmax}(Q_hK_h^\top/\sqrt{d_h}+M_r)V_h`$，多头拼接、映射，再经残差 MLP 得读出。softmax 分母只含选中图块，因此同一次整图前向可为许多区域提供各自读出。图块早在编码器里相互影响，遮罩也不是因果上的背景移除。

STRAP 用 Qwen3.6-35B-A3B 单次带固定 JSON 约束的生成得到对象框、层级标签、属性、部件、自然描述和易混类。同一对象 ID 把各字段对上。2M 图像分别来自 CC3M 和 DataComp-1B 各 1M，只用它们图像。每张约 3.99 个接受区域，每周期约 8M 区域配对。正文本从基础标签、细分类或长描述中抽取，额外用易混类作纯负例。

#### 训练目标与手算

对 $`B`$ 个区域、$`B`$ 个对角匹配文本和 $`C`$ 个额外负文本，令归一化的 $`z_i,z_j^t`$ 为区域与文本嵌入。$`s,\beta`$ 是分数缩放、偏置，$`y_{ij}`$ 匹配时为 1，否则 -1。原文使用 SigLIP2 形式

```math
\mathcal L=-\frac1{B(B+C)}
\sum_{i=1}^B\sum_{j=1}^{B+C}\log\sigma\big(y_{ij}(s z_i^\top z_j^t+\beta)\big).
```

$`\sigma`$ 为 logistic。每对独立受监督，额外列都为负，不扩张正对角。若正对与易混负对的经变换分数为 2 和 1，两项为 $`-\log\sigma(2)\approx0.127`$、$`-\log\sigma(-1)\approx1.313`$。把负分降到 -1 后，其损失约 0.313。负对梯度把相似但错误的标签推低，和对词表做分类 softmax 的机制不同。

```text
patches = frozen_image_encoder(image)
regions = match_objects_and_texts_by_id(structured_annotations)
vectors = pool_with_region_masks(patches, regions.boxes_or_masks)
texts = frozen_text_encoder(sample_positive_texts_and_confusables(regions))
train_pooler(pairwise_sigmoid_loss(vectors, texts))
```

头部单 A100 40GB，512 图/批、峰值 20.7 GB、学习率 5e-4，选中 24,875 步。LoRA 单 H200 140GB，192 图/批、102 GB，适配器学习率 1e-4，选中 83,248 步。种子 0 各跑一次。论文报告最大 8 epochs，未核验端到端训练和 2M 图像标注的总卡时。COCO 上每额外区域池化约 0.06 ms，对比逐区域重新编码 7.1 ms，是单 A100 的区域边际成本，需另计首张图编码。 [训练设置](https://arxiv.org/pdf/2612.35003v1#page=35)

#### 区域强项与整图代价

![SEAR 区域命名与主对象控制组](assets/sear-main.png)

图源为 Table 2，第 7 页。在同 SigLIP2 冻结底座比较，LVIS 41.1→49.7，Stuff171 32.3→52.1，整图主对象控制 ImageNet-A 73.7→66.1。Table 1 五个细粒度基准平均提升 15.2 点与区域命名七任务平均 +11.8 点是两组统计。区域 mIoU 列使用分割提案，与已知区域的 Top-1 口径不同。 [原表](https://arxiv.org/pdf/2612.35003v1#page=7)

![SEAR 易混类别负例消融](assets/sear-ablation.png)

图源为 Table 22，第 36 个 PDF 物理页。Base 模型同种子对照，加入难负例后 SACo 误把负例排前比例 37.11→34.73，VG 18.07→16.79，VG 属性准确率 57.38→59.42，但双向图文检索略降。作者检查全图保留与几何变动。复现应先固定背景、框和类别模板，分开计整图和区域指标。项目、代码、数据卡已核验，未重跑标注和训练。 [原消融](https://arxiv.org/pdf/2612.35003v1#page=36) · [作者代码](https://github.com/klarajanouskova/SEAR-VLM) · [STRAP 数据](https://huggingface.co/datasets/vrg-prague/STRAP) · [作者项目](https://klarajanouskova.github.io/SEAR-VLM/) · [SigLIP2](https://arxiv.org/abs/2502.14786)

<a name="paper-ossa"></a>

### 5. Ossa · 一次微调覆盖肌骨影像的多种任务

首发 2026-12-22。研究模型是 Qwen3.5-4B，更新 LoRA、视觉编码器最后八块及图文投影，共约 149M 个训练参数。论文评测为回顾性实验。 [论文](https://arxiv.org/abs/2612.36975v1) · [原文 PDF](https://arxiv.org/pdf/2612.36975v1)

#### 把不同来源改写成可共训的监督

![Ossa 部位、来源与问题类型](assets/ossa-method.png)

图源为 Figure 2a–c，第 32 页，只裁数据统计面板。左边横条是各部位问题与图像，中间按来源分解，右边的题型划分把二值识别与报告、定级、定位等任务分开。训练纳入多来源，比较时必须先确定本院、同机构留出与完全外部的划分。 [原图](https://arxiv.org/pdf/2612.36975v1#page=32)

2,359,357 个问答对应约 118 万图像，八个四肢部位加脊柱。65.2% 问答来自 SNUH 拍片和报告，0.7% 来自另一个髋关节队列的训练部分，12.6% 公共数据、15.8% 文献和病例等、4.0% CT 投影、1.7% 纯文本。815,788 条是二值问答，余下为多选、框、报告、推理和短答。结构化报告提取部位/视角及异常，髋部框由三种 VLM 提议并用另一个阶段复查，CT 由分割后的体数据投影。部分理由是 DeepSeek-V4.1-Flash 生成，然后只留答案与标签匹配且过报告检查的轨迹。原文提供不同数据来源的标签规则。正确的最终标签不保证解释中的每个视觉定位都正确。 [训练混合](https://arxiv.org/pdf/2612.36975v1#page=17) · [图样构造与说明](https://arxiv.org/pdf/2612.36975v1#page=32)

该研究用一个监督阶段适配模型，没有在线 RL。令 $`x`$ 表示检查图像、$`q`$ 为任务提示、$`y_t`$ 为参考输出第 $`t`$ 个 token。通用 SFT 可写为 $`\mathcal L_{\mathrm{SFT}}=-\mathbb E\sum_{t\in M}\log p_\theta(y_t\mid x,q,y_{\lt t})`$，其中 $`M`$ 表示监督输出位。此式是本文用于理解 SFT 的写法，公开论文未独立验证实现的损失掩码。理由筛选是离线数据选择。训练到一步时仍在模仿留存答案。

```text
qa = mix_patient_disjoint_reports_public_labels_ct_projections_and_text()
qa = check_format_body_region_and_source_labels(qa)
train(qwen_4b, qa, trainable=language_lora_plus_last_8_vision_blocks_and_projector)
for test_case in held_out_examinations:
    for query in finding_queries:
        score = next_token_yes_logit(query) - next_token_no_logit(query)
evaluate_rank_discrimination_by_finding_and_dataset()
```

所有测试模型用各自的 logits。设 $`z_Y,z_N`$ 是下一 token 的 yes/no 分数。二值打分和 AUROC 的常用概率写法是

```math
s=z_Y-z_N=\log(p_Y/p_N),\qquad
\mathrm{AUROC}=\Pr(s_+>s_-)+\tfrac12\Pr(s_+=s_-).
```

词表 softmax 中 $`p_Y/p_N`$ 的分母相消。$`s_+,s_-`$ 是独立抽一个有、一个无该标注的样本分数。**手算。** 两正给 2、0，两负给 1、0。四个正负排序中正胜二次、平一次，AUROC = 2.5/4 = 0.625。这个排序得分不能直接看作已经校准的诊断概率。论文按发现取未加权均值，指标和报告质量独立。 [评估定义](https://arxiv.org/pdf/2612.36975v1#page=19)

rank 16、alpha 32、dropout 0.05，最多六张图每题，每图约 1,024 视觉 token。12 张 B300，batch 48、学习率 8.5e-5、49,153 更新约一轮。主结果为种子 0 的末 checkpoint。作者复查种子、规模与训练长度，未核验实际总训练时间和峰值显存。

#### 对照、消融和复现限制

![Ossa 内外部 AUROC 核心实验](assets/ossa-main.png)

图源为 Table 2，第 43 页。SNUH 四肢十项平均 0.883，底座 0.704，最高其他开源比较模型 0.759。脊柱十项平均 0.768，最强对照 0.714。其他基准并非全赢，例如 MURA 有更高的对照。24 个开源比较模型基本用发布权重，领域训练数据不匹配，不能据此估计同样 SFT 的大模型上限。六位读者在 100 份报告上给出 72.5% 可接受评分，评分单位是读者判断，非患者级成功率。 [原表](https://arxiv.org/pdf/2612.36975v1#page=43) · [报告评估](https://arxiv.org/pdf/2612.36975v1#page=10)

![Ossa 不同规模、训练长度和种子对照](assets/ossa-ablation.png)

图源为 Table A6，第 53 页。9B 同配方的内部四肢十项均值也是 0.883，表内其他十项均值 0.847 相比 4B 的 0.852 略低。三轮训练跑到第二轮内部为 0.891，但其他十项从第一轮的 0.854 到第三轮的 0.835。删源四分之一预算消融中，移除本院数据，内部下降约 0.116，报告 F1 下降 0.128。去掉部分文献内容却在三种子改善 FracAtlas，说明混合数据中也有负迁移。 [规模表](https://arxiv.org/pdf/2612.36975v1#page=53) · [数据源对照](https://arxiv.org/pdf/2612.36975v1#page=54)

本院图像与报告受隐私限制。论文承诺发布代码和提示，计划释出的权重去掉受许可限制的部分病例，所以与论文完整混合权重需分开核验。复现可锁定公开数据版本、患者级划分、视角和 yes/no 解析，再重跑各来源条件。论文结果不提供前瞻性临床验证。 [发布声明](https://arxiv.org/pdf/2612.36975v1#page=21) · [Qwen3.5-4B 模型卡](https://huggingface.co/Qwen/Qwen3.5-4B) · [VinDr-SpineXR 数据](https://physionet.org/content/vindr-spinexr/1.0.0/)

## 按问题选精读

- 想训练小视频控制器在事件撤回时取消准备，读 [P2C](#paper-p2)。
- 想知道如何让模型少从常识猜视觉答案，读 [PriorFlat](#paper-prior)。
- 想用合成笔画监督，并保住原模型的文字推理，读 [绘图训练](#paper-draw)。
- 想让任意区域的向量可和文本直接比，读 [SEAR-VLM](#paper-sear)。
- 想看 4B 领域模型的配方与数据源消融，读 [Ossa](#paper-ossa)。

精读中的手算为教学例。裁图与原始 PDF 版本见 [图源表](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-24/assets/SOURCES.md)，全文和渲染见 [交付核验](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-24/assets/QA.md)，旧日报见 [12 月归档](https://github.com/daihuangyu/papers-daily/blob/main/VLM/archive/2026-12.md)。
