# VLM 训练与后训练论文精读 · 2026-12-28

检索窗口为 2026-11-28 至 2026-12-28（北京时间）。本期收录五篇，首发日期以可核验的 arXiv v1 记录为准。云端日程仍暂停，本期由本机补位。

## 论文速读

### 1. CAIT · 视觉 token 剪掉很多后，教模型重新读剩下的线索

模型习惯看完整图片，剪掉输入后容易把「没看到」当成「没有」。CAIT 让同一底模扮演老师和学生。老师看全图，学生看按多种规则保留的部分图块，跟老师学每一步该怎样分配答案概率。一个很小的适配器可以配多种压缩器。 [读精读](#paper-cait)

### 2. DOVAS · 训练到不同阶段，值得看的样本也会变

先用真图、空图、相似错图把样本分组。训练中隔一段时间暂停分配，试算用某组数据更新一步，对答题和区分图像的能力会有什么影响。丢掉试算权重，用结果决定下一段多从哪组抽。 [读精读](#paper-dovas)

### 3. Uspace · 视频来了就估深度、位姿，也知道何时回答

摄像头边走边拍，模型一边跟近期画面对齐，一边记住第一帧和历史相机摘要。同一个模型为每帧估计深度和相机位置，也判断要等待还是回答。训练先练几何，再把几何标注和视频问答混着练。 [读精读](#paper-uspace)

### 4. GeoTENET · 遥感工具跑通后，还要检查是否做对了事

把任务拆给规划员、执行员和审阅员。规划员只说先做什么、后面依赖哪一步，执行员看到工具结果才填实际参数。审阅员可以让执行员重试，也可以要求重做计划。训练用同一任务的两种轨迹格式，分别教前两种角色。 [读精读](#paper-geo)

### 5. MMedVLM-GR · 让报告模型随图像变化而改变判断

在同一张图上比较多个报告，可以教模型哪种报告更好。团队另外从训练报告找明确支持和否定同一发现的两张图，让模型在这两张图上给同一句话不同的概率。问答和报告分别训练，问答用匹配或部分得分，报告还学习整篇参考文字。 [读精读](#paper-mmed)

## 技术精读

<a name="paper-cait"></a>

### 1. CAIT · Reading More from the Kept Tokens

首发 2026-12-23。常见压缩方法优化保留哪一块，CAIT 改的是读这些块的语言模型。问题是完整视觉输入的训练分布，与大部分 token 被删除之后的分布不同。作者提出一种解释，部分线索早在视觉编码器中被传到别的 token，接收器可能没学会从间接线索还原信息。 [论文](https://arxiv.org/abs/2612.38367v1) · [原文 PDF](https://arxiv.org/pdf/2612.38367v1)

#### 用同一个冻结底模给两条路径提供信号

![CAIT 完整视图教师、压缩视图学生与 LoRA 合并](assets/cait-method.png)

图源为 Figure 2，第 5 页。左侧视觉编码器只运行一次。中间同一个语言模型分别关掉、打开 LoRA，读全量或子集，预测同一答案前缀下的下一词。右侧部署时合并适配器，保留原压缩器。 [原图](https://arxiv.org/pdf/2612.38367v1#page=5)

令 $`Z`$ 是全图视觉 token，$`S`$ 是保留的索引，$`Z_S`$ 是其子序列，$`h_t=(q,y_{\lt t})`$ 是问题与已有标准答案前缀。$`p_0`$ 为全图冻结模型，$`p_\theta`$ 为加 LoRA 的学生，$`\mathcal T(y)`$ 只包括答案位置。前向 KL 把教师的概率分布给学生，而非只取最高词。学生仍用原始多模态位置编码，物理删除被剪 token，跳过位置号不补零。

```math
 \mathcal L(\theta)=\mathbb E_{Z,q,y,S}
     \sum_{t\in\mathcal T(y)}
      D_{\mathrm{KL}}\!\left[p_0(\cdot\mid Z,h_t)\|p_\theta(\cdot\mid Z_S,h_t)\right].
```

固定学生看见的 $`Z_S,h_t`$，条件期望里只有交叉熵项依赖学生。若教师分布的条件均值为 $`\bar p`$，优化它等于最小化 $`-\sum_v\bar p(v)\log r(v)`$，并满足 $`\sum_v r(v)=1`$，所以理想 $`r=\bar p`$。教学例同一残缺输入对应两种等可能全图，教师给「有」的概率各 0.9 和 0.3，最优学生给 0.6。这允许不确定性，无法从已删信息中保证恢复答案。完整视图的目标直接等于冻结底模的完整视图分布。

训练以 0.50、0.20、0.15、0.15 选择网格、随机、特征最远点、恒等视图。网格可省掉边缘带，恒等视图保留全部。非恒等预算在 log 空间采样，下界从 50% 线性降到 10%，因此 5% 推断预算是外推。只更新所有 LM 层的 Q、V 投影 LoRA，rank 16，共 5.05M 参数，约 0.07%。训练 144K ChartQA、COCO 指令子集与 OCR-VQA，单图训练上限 64 个视觉 token。RTX 4090 一轮约 11 小时，推断图像视觉 token 可达 256 至 2,048。 [训练细节](https://arxiv.org/pdf/2612.38367v1#page=14) · [LoRA 机制](https://arxiv.org/abs/2106.09685)

```text
features = frozen_vision_encoder(image)
positions = choose_grid_random_farthest_or_full(features)
teacher = frozen_logits(features, text, answer_prefix)
student = adapted_logits(features[positions], text, answer_prefix, positions)
update_qv_adapters(forward_kl(teacher, student), answer_positions_only=True)
```

#### 固定压缩器再对照

![CAIT 同一适配器在多个压缩器和预算上的保留率](assets/cait-main.png)

图源为 Table 1，第 6 页。每对行固定压缩器与预算，比较接收器是否微调。保留率是每基准先除以全图底模分数再平均。随机保留 10% 时由 71.5 到 77.7，增长 6.2 点。DivPrune 5% 时 68.2 到 74.0。已训练的 VisionSelector 5% 也由 78.9 到 81.9。 [原表](https://arxiv.org/pdf/2612.38367v1#page=6)

![CAIT 关于剪枝视图和蒸馏损失的消融](assets/cait-ablation.png)

图源为 Table 4，第 8 页。上半固定删除输入格式。单用 DivPrune 训练或直接对真值做 CE，平均保留率均低于 CAIT。CE 的最差全图基准降幅 5.5%，CAIT 同列为 1.1%。零填充对照对应另一训练配置，应先在块内比较。完整输入平均几乎不变也要核对逐任务指标。公开专用代码未核实，关键是锁定位置编号、真正删除 token 和固定教师。 [原表](https://arxiv.org/pdf/2612.38367v1#page=8)

<a name="paper-dovas"></a>

### 2. DOVAS · 用当前优化器决定下一段看什么数据

arXiv v1 为 2026-12-21。多模态指令微调里，单样本视觉依赖强，并不代表当前阶段用它训练能改善其它题。DOVAS 分离离线分组与在线分配，并把 AdamW 动量等状态用于估计每组的潜在更新。 [论文](https://arxiv.org/abs/2612.34209v1) · [原文 PDF](https://arxiv.org/pdf/2612.34209v1)

#### 离线用反事实建组

![DOVAS 固定数据分组、测量虚拟更新和刷新抽样概率](assets/dovas-method.png)

图源为 Figure 2，第 4 页。左侧做一次语义聚类和反事实打分，固定试算样本与正式训练样本的边界。右侧每次用当前模型算虚拟步，丢掉试算参数，再用新的概率训练。 [原图](https://arxiv.org/pdf/2612.34209v1#page=4)

对同一问题与回复，$`L^{\mathrm{real}},L^{\mathrm{blind}},L^{\mathrm{neg}}`$ 分别是正确图、无图、相近但不匹配图的答词负对数似然。错图从语义同簇、题目近但答案不重合的候选找，要求双向换图均增加答词损失。只有真图比另两种损失都低时，样本才得到三个簇内百分位的乘积，三个分量反映答案相容性、视觉增益和正确图特异性。其余单列。组成员固定，语义簇采样配额保持原比例。代理集从训练池单独保留，避免用测试题决定分配。

#### 试走一步，再问这一步能改善什么

设当前模型 $`\theta`$、优化器状态 $`s`$，数据区域 $`b`$ 的试算梯度是 $`g_b`$，一虚拟步后的权重是 $`\theta_b^+`$。定义 $`u_b=\theta-\theta_b^+`$，含学习率、动量和优化器缩放。答案目标 $`J_a`$ 是真图损失。视觉 $`J_v`$ 和特异性 $`J_s`$ 分别为真图减空图、真图减错图，两者越小越偏好正确图。

```math
 J_x(\theta_b^+)\simeq J_x(\theta)-\langle u_b,\nabla J_x(\theta)\rangle,\qquad
 U_b=\widehat A_b+\widehat V_b+\widehat S_b,\quad
 \pi_b=\mathrm{softmax}_b(U_b/\tau).
```

一阶公式来自对 $`\theta-u_b`$ 展开，点积正意味着预计损失下降。$`\widehat A_b,\widehat V_b,\widehat S_b`$ 是三个点积各自跨区域标准化再跨刷新 EMA 平滑的结果，$`\tau`$ 决定分配集中度。教学例两个区域的试算步 $`(0.02,0.01)`$、$`(0.01,0.04)`$，代理梯度 $`(3,-1)`$，点积是 0.05 和 -0.01。若后续梯度转为 $`(0,1)`$，次序反过来。代理项只负责选数据，实际更新还是回复 token 的交叉熵。

```text
regions, proxies = stratify_using_real_blind_swapped_inputs(training_data)
for training_block in blocks:
    train_model(draw_batches(regions, sampling_weights))
    proxy_gradients = measure_answer_visual_specificity_gradients(proxies)
    for region in regions:
        proposal = simulate_update_on_copy(model, optimizer, probe(region))
        utility[region] = dot_products(model - proposal, proxy_gradients)
    sampling_weights = softmax(ema(cross_region_standardize(utility)))
```

LLaVA-v1.5-7B 主实验用 LLaVA-665K 和 Vision-Flan-186K，也测 Qwen2.5-VL-7B、Qwen3.5-4B。训练时冻结视觉编码器，优化连接器和 LM。全数据一轮，动态实验控制在线 FLOPs 到其 50%，计入试算和正式训练，离线准备另算。每 100 step 刷新，代理小批量每目标 16。附录同成本近似中在线选择占本次在线预算 7.41%，不是实测时间。未核实独立的代码库或总 GPU 小时。 [预算口径](https://arxiv.org/pdf/2612.34209v1#page=19) · [AdamW 文档](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html)

![DOVAS 和全数据、静态挑选在 LLaVA-665K 上的对照](assets/dovas-main.png)

图源为 Table 1，第 7 页。全数据归一为 100%，DOVAS 101.1%，同离线分组、固定抽样的 DOVAS-Static 99.1%。POPE 等有提升，ScienceQA 一列 65.8 低于全数据 66.8，说明平均提升不保证每项领先。 [原表](https://arxiv.org/pdf/2612.34209v1#page=7)

![DOVAS 累积增加空图与错图代理目标](assets/dovas-ablation.png)

图源为 Table 4，第 9 页。在 Vision-Flan-186K 的同组动态分配下，从只用答案，到加空图对照，再加错图对照，联合反馈整体最好。错图是否真与原答案不相容是复现重点。预算极低时代理梯度波动也可能压过收益。 [原表](https://arxiv.org/pdf/2612.34209v1#page=9)

<a name="paper-uspace"></a>

### 3. Uspace · 同一 4B 模型流式估深度、位姿并答题

arXiv v1 为 2026-12-24 UTC，北京时间 12 月 25 日。Qwen3.5-4B 和 9B 共用配方。与把独立三维重建结果交给语言模型的做法相比，几何预测头直接读共同隐状态。 [论文](https://arxiv.org/abs/2612.41456v1) · [原文 PDF](https://arxiv.org/pdf/2612.41456v1) · [作者代码](https://github.com/H-EmbodVis/Uspace)

#### 让一帧看见哪些历史

![Uspace 的 StreamLink、因果语言主干和深度及位姿预测头](assets/uspace-method.png)

图源为 Figure 2，第 4 页。左侧每帧视觉只编码一次，StreamLink 在视觉侧链接第一帧、近期帧和旧相机摘要。右侧 LLM 同时读视觉、相机查询和对话 token。共享输出供几何预测头和问答使用。 [原图](https://arxiv.org/pdf/2612.41456v1#page=4)

$`P_t`$ 是第 $`t`$ 帧 patch，$`q_t`$ 是其相机摘要，$`W=8`$。视觉注意力的 key 由第一帧 $`P_1`$、最近 $`W`$ 帧 patch 和所有截至当前的相机摘要构成。同一帧内可双向，帧间用因果顺序。零初始化线性层把 StreamLink 的输出融回原 patch 及相机查询嵌入，初始保留底座功能。教学例第 12 帧可读取第一帧及第 5 至 12 帧的稠密 patch，第 2 至 4 帧只保留相机摘要；既能跟近邻匹配，也能追溯参考坐标。答题状态有静默、待命、开始回答，只有证据足够才解码正文。

#### 联合几何和语言，防止第二阶段擦掉第一阶段

$`\mathcal L_{\mathrm{depth}}`$ 用尺度归一深度的 log 绝对误差。$`\mathcal L_{\mathrm{cam}}`$ 含单相机回归和两帧之间的相对位姿。$`\mathcal L_{\mathrm{scale}}`$ 在有尺度真值的源监督 log 尺度，$`\mathcal L_{\mathrm{aux}}`$ 给视觉块内部的相机摘要一个较短的梯度路径。$`\mathcal L_{\mathrm{LM}}`$ 含状态焦点损失与答案下一 token 交叉熵。

```math
 \mathcal L=\mathcal L_{\mathrm{depth}}+\mathcal L_{\mathrm{cam}}
   +\mathcal L_{\mathrm{scale}}+0.3\mathcal L_{\mathrm{aux}}+\mathcal L_{\mathrm{LM}} .
```

解释尺度分解的教学例，真实深度 4、8 米，预测比例 1、2，两点相对结构正确，单独的尺度预测负责换算成实际米数。如果尺度预测系数只有 3，log 尺度误差为 $`|\log 3-\log 4|\approx0.288`$。系数分离让部分没有公制真值的数据仍能监督几何关系。训练只对有对应标签的帧算几何项。先几何，再按调度混合几何窗口与指令样例，更新视觉侧、预测头及 LLM 的 rank-16 LoRA。4B 模型在 64 张 H100 上训约 41K 步，见约 86M 几何帧和 1M 语言样例。论文约 33 ms 的单卡增量帧推断，与训练规模是不同数字。训练总 GPU 小时未核实。 [设置与源码](https://github.com/H-EmbodVis/Uspace)

```text
for frame, labels, dialogue in stream_training:
    patches, camera = streamlink(frame, first_frame, local_window, camera_history)
    hidden = shared_causal_model(patches, camera, dialogue)
    geometry = decode_depth_pose_scale(hidden)
    loss = masked_geometry_loss(geometry, labels) + state_and_answer_loss(hidden)
    update_vision_heads_and_language_adapters(loss)
```

![Uspace 流式空间问答与离线视觉空间基准](assets/uspace-main.png)

图源为 Table 2，第 6 页。4B 在 OST-Bench Overall 65.9，底座 46.9；VSI-Bench 74.2 对 54.4。自带几何、用外部几何和纯图文底模代表不同系统配置。9B 在某些项目更好，两模型并非每列同向。 [原表](https://arxiv.org/pdf/2612.41456v1#page=6)

![Uspace 保留或去除联合几何监督的效果](assets/uspace-ablation.png)

图源为 Table 5，第 7 页。100K 语言样例时，几何预热后只训语言的 Co3Dv2 得分 1.6，加联合几何监督变为 46.2。完整配方用更多语言数据，达 75.8，因此不能全归因于同一个部件。大视角跃迁会使相对位姿变差，历史摘要也随流增长。复现需锁定帧率、问题出现时刻及各数据源的尺度有效掩码。 [原表](https://arxiv.org/pdf/2612.41456v1#page=7)

<a name="paper-geo"></a>

### 4. GeoTENET · 规划需要改，还是只需换一次工具调用

arXiv v1 为 2026-12-23 UTC，北京时间 12 月 24 日。用 27B 主干研究多模态工具编排，纳入本期是因为其角色拆分最接近多工具搜索学习。遥感证据来自逐步读取卫星图和返回结果。 [论文](https://arxiv.org/abs/2612.39907v1) · [原文 PDF](https://arxiv.org/pdf/2612.39907v1) · [作者代码](https://github.com/mbzuai-oryx/GeoTENET)

#### 把工具结果出现的顺序写进训练目标

![GeoTENET 三个审阅节点与改计划或重做调用的路径](assets/geo-method.png)

图源为 Figure 2，第 4 页。计划前审阅缺项，执行期间审阅调用及观察，提交前审阅答案。重规划返回上游改依赖，重执行回到执行员更正参数或工具。下半以泳池面积示范如何在执行前纠正计划。 [原图](https://arxiv.org/pdf/2612.39907v1#page=4)

$`q`$ 是问题，$`M`$ 是已知输入元数据，$`p`$ 是计划，$`h_t`$ 是此前行动与工具观察，$`a_t`$ 是这一步动作。训练教师从原 OpenEarthAgent 演示轨迹生成全局计划。计划中可引用「步骤 2 找到的对象」，不写当时才测出的实际数，从而避免老师提前泄露答案。执行员训练对话中保留观察及可用的实际引用，学会把抽象依赖落实成参数。每个目标分词均用教师强制的交叉熵，论文没有用奖励模型对两个角色执行在线 RL。

```math
 \mathcal L_P=-\sum_j\log p_{\phi_P}(p_j\mid q,M,p_{\lt j}),\qquad
 \mathcal L_E=-\sum_{t,j}\log p_{\phi_E}(a_{t,j}\mid q,M,p,h_t,a_{t,\lt j}) .
```

$`\phi_P,\phi_E`$ 是共享冻结主干的不同 LoRA，$`j`$ 是目标 token。教学例计划写「先识别受淹路段，再对各段中心线量长度」。执行器按工具返回的两个候选分别 2.0 和 3.9 公里求和为 5.9。如果第二段轮廓宽度被算作路长，审阅可要求重新选线工具。如果计划把未淹路段也纳入了总和，就要修改筛选条件与后续依赖。两种返工的代价不同。

训练从 OpenEarthAgent 重构 14,538 对。GPT-5.6 生成计划，随后修补输入描述、依赖和工具对齐，剔除不一致项。规划与执行在 Qwen3.8-27B 上各训 rank-32 LoRA，一轮、学习率 $`10^{-4}`$、有效 batch 32、每个适配器单卡。审阅员用冻结模型和不同阶段提示。感知工具替换和检测路由有独立训练，不归入这两组 LoRA。专用工具、训练与基准入口已查验。 [作者工具文档](https://github.com/mbzuai-oryx/GeoTENET/blob/main/TOOLS.md)

```text
for question, trajectory in training_records:
    plan_target = compile_demo_as_step_references(trajectory)
    train_planner_sft(question, metadata, plan_target)
    train_executor_sft(plan_target, observed_history(trajectory))
plan = review_before_execution(planner(question))
while plan_needs_work:
    observation = executor_step(plan, available_evidence)
    plan = reviewer_route_to_retry_or_replan(plan, observation)
```

![GeoTENET 在同一组 OpenEarthAgent 工具下与基线比较](assets/geo-main.png)

图源为 Table 1，第 6 页。GeoTENET 的 Answer Accuracy 82.22%，同 Qwen3.8-27B 单代理为 76.14%，GPT-5.5 为 77.11%。工具轨迹匹配和最终答案是不同列。未进一步训练即迁移到 DORA v1.1 得 70.06%，该表在原文同页。 [原表](https://arxiv.org/pdf/2612.39907v1#page=6)

![GeoTENET 固定规划和执行角色后的工具与审阅对照](assets/geo-ablation.png)

图源为 Table 6，第 8 页。固定两套适配器时，原工具且无审阅为 68.28%，更新工具、加审阅后为 83.05%。已更新工具时，审阅的配对增益是 7.10 点。全系统主表与这一受控子集应按各自口径阅读。单次审阅未必发现错误，视觉工具偏差也可能同时影响多个角色。总 GPU 小时未核实。 [原表](https://arxiv.org/pdf/2612.39907v1#page=8)

<a name="paper-mmed"></a>

### 5. MMedVLM-GR · 比较同一医学发现跨图像的条件概率

首发 2026-12-24。问答基于 LLaVA-Med v1.5，报告分支以 Qwen2-VL 的监督检查点为起点。两者任务、奖励和训练模型独立。研究比较同图候选排序与跨图同一发现的对照。 [论文](https://arxiv.org/abs/2612.40579v1) · [原文 PDF](https://arxiv.org/pdf/2612.40579v1)

#### 排候选报告与跨图配对是两项监督

![MMedVLM-GR 的问答奖励、报告奖励与跨图配对流程](assets/mmed-method.png)

图源为 Figure 1，第 4 页。问答用封闭答案规范化匹配，开放答案用 token F1 提供部分分；报告候选由 GREEN 打分，并附参考全文与正发现监督。图下方展示用两张图对同一文本发现做差的辅助损失。 [原图](https://arxiv.org/pdf/2612.40579v1#page=4)

同输入采多个输出，奖励 $`r_i`$ 按本组均值和标准差归一化成 $`\hat A_i`$，方差为零时优势为零。问答 F1 可用教学例理解，参考两个词，候选三个词但命中两个，则 precision $`2/3`$、recall $`1`$，调和平均 0.8；错一个字的封闭答案可按规范化规则判定。GRPO 用概率比乘优势、剪切超出范围的更新，并保留固定 reference KL。GREEN 解析失败的组合跳过，不用另一种奖励加以替换。

令 $`I^+,I^-`$ 是支持与明确反驳同一陈述 $`f`$ 的图像，$`q`$ 是相同报告指令。$`\ell_\theta(f\mid I,q)`$ 为 teacher forcing 下每个陈述 token 的平均 log 概率。$`m`$ 是目标间隔，$`\lambda_r,\lambda_f,\lambda_p`$ 依次是全文、正事实和配对辅助损失的权重，均为 0.1。

```math
 \begin{aligned}
 \Delta_f&=\ell_\theta(f\mid I^+,q)-\ell_\theta(f\mid I^-,q),\\
 \mathcal L_B&=\mathcal L_{\mathrm{GRPO}}+\lambda_r\mathcal L_{\mathrm{report}}
     +\lambda_f\mathcal L_{\mathrm{fact}}+\lambda_p\log(1+\exp(m-\Delta_f)).
 \end{aligned}
```

$`\mathcal L_{\mathrm{report}},\mathcal L_{\mathrm{fact}}`$ 分别为报告与阳性发现的负对数似然。最后一项对 $`\Delta_f`$ 导数为 $`-\mathrm{sigmoid}(m-\Delta_f)`$，差值小会拉开，差值大后梯度减弱。教学例假定间隔 0.3，正图 score -0.5，负图 -0.6，差值 0.1，惩罚约 0.798。负图降到 -1.0 后惩罚约 0.598，可见只压负图也能提高差值。保留正事实监督就是为了还奖励正图的描述。两图用相同文本前缀，减少提示对分数差的影响。

```text
for image, prompt in training:
    group = sample_responses(policy, image, prompt)
    scores = grade_task_specific_rewards(group, references)
    loss = clipped_group_loss(group, scores, reference_policy)
    if training_report_model:
        loss += positive_fact_and_report_nll()
        if use_pairing and usable_training_fact_pair:
            loss += softplus_margin_on_paired_image_likelihoods()
    update(loss)
```

论文从 IU-Xray 训练报告挖出 40 对，包括 21 个不同阳性检查；没有提及某发现的报告不当反例，模棱两可和含既往时间比较的文本过滤掉。医学问答 LoRA rank 128、scale 256、训练三轮，GRPO 学习率 $`5\times10^{-7}`$。报告 LoRA rank 8 加视觉 merger，学习率 $`10^{-6}`$，128 次尝试实际完成 A 126、B 125 次。公开独立代码、训练总 GPU 小时未核实。原文配对标签来自报告文本，未由医师逐对读片确认。 [训练与数据附录](https://arxiv.org/pdf/2612.40579v1#page=10) · [GRPO 文档](https://huggingface.co/docs/trl/grpo_trainer)

![MMedVLM-GR 在问答、IU-Xray 和 CheXpert Plus 上的主结果](assets/mmed-main.png)

图源为 Table 1，第 7 页。SLAKE 开放问答召回 62.93%，VQA-RAD 为 39.46%。IU-Xray BLEU、ROUGE-L、METEOR 是 25.35、34.55、37.37。跨论文基线混有训练和解码差异。CheXpert Plus 另加 Findings 监督，不能把分数当零样本迁移。 [原表](https://arxiv.org/pdf/2612.40579v1#page=7)

![两种报告目标和可比的问答 SFT 对照](assets/mmed-ablation.png)

图源为 Table 2，第 7 页。右侧报告在同一 Qwen2-VL 起点，A 到 B 加配对项后，BLEU 21.12→25.35，METEOR 31.76→37.37。这部分仅单个种子，评价为对参考报告的文本相似度。左侧问答重复三种种子，GRPO 对本地 SFT 的 VQA-RAD 开放召回 39.46 对 34.16，封闭匹配 75.12 对 75.25。微调收益依答案类型不同。强化视觉依据需要额外核验配对与自由生成病例。 [原表](https://arxiv.org/pdf/2612.40579v1#page=7)

## 按问题选精读

- 关注小型适配器及自蒸馏，从 [CAIT](#paper-cait) 看完整输入教师如何适配被裁去的视觉信息。
- 关注训练数据预算，从 [DOVAS](#paper-dovas) 看同一优化器对不同区域的预估更新。
- 关注流式几何与视频问答，从 [Uspace](#paper-uspace) 看因果对话和联合监督。
- 关注多模态工具策略，从 [GeoTENET](#paper-geo) 看操作依赖、重试和重规划。
- 关注跨图反事实监督，从 [MMedVLM-GR](#paper-mmed) 看配对间隔与组内打分。

实验结果沿用原论文条件，本期未重跑训练。 [检索与去重](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-28/manifest.json) · [原图出处](https://github.com/daihuangyu/papers-daily/blob/main/VLM/2026-12-28/assets/SOURCES.md)
