# OPD 与 OPSD 论文精读 · 2026-12-21

## 先读这五篇

**LookSeg｜模型说对了对象，框却画错了。** 老师同时看原图和目标放大图，在学生自己写出的每一步推理后指出合理续写，并特别重视坐标部分。训练时还让学生用刚写出的推理回头寻找相关图块，把找到的位置与老师看到的目标对应起来。上线后只留学生和分割器。[跳到 LookSeg](#user-content-paper-look)

**Turn or Move?｜老师拿到正确答案，也可能顺着学生犯错。** 作者用只改变相机转向的配对图片，拆开「转头」和「横移」，再比较同权重老师在学生首次说出错误方向时的逐词意见，以及老师自己继续写完的答案。老师往往能在末尾纠正，却在最该纠正的那个词上附和学生。[跳到 Turn or Move?](#user-content-paper-turn)

**SkipDreaming｜让学生练习处理自己造成的偏离，又省下闭环中的渲染成本。** 先学一个从模拟器场景直接预测感知特征的替代模型。然后学生在模拟器里开车，老师在学生实际到达的位置另开一条分支，示范接下来怎么恢复。最终部署恢复使用真实传感器。[跳到 SkipDreaming](#user-content-paper-drive)

**Panova｜全景图既要有纹理，转一整圈还要对得上。** 作者先按球面关系处理左右接缝与两极，再让普通图像老师沿学生的生成轨迹教细节。场景还在成形、或处在边界附近时少听老师，纹理逐渐清晰后再加重指导。另一个版本让学生用一次大步模仿老师走完几次小步的结果。[跳到 Panova](#user-content-paper-pan)

**SkipStop｜什么时候可以直接答，已经开始思考又该何时结束？** 冻结的同款模型比较思考前后的答案，判断直答会损失多少，再找出答案从哪一步起趋于稳定。学生同时练直答、长思考和主动停笔，部署时自己决定要不要思考以及何时结束。[跳到 SkipStop](#user-content-paper-skip)

检索窗口为北京时间 2026 年 11 月 21 日至 12 月 21 日 09:15，共入选 5 篇首次公开的 arXiv 原文。检索原始提交与修订，以去版本 arXiv ID、DOI、规范 URL 和标题对照全仓历史。三篇周末批次论文已能打开 arXiv 首版，本次类别列表快照更新到 12 月 18 日。清单逐项保留投稿时间、首版证据与公告口径。所列数值来自各论文，标为「本文推演」的算例独立构造。

<a name="paper-look"></a>
<a name="user-content-paper-look"></a>

## 1. Look Where You Reason: Reasoning-Guided Spatial Grounding for Distilling Reasoning Segmentation Models

[arXiv 原文 v1](https://arxiv.org/abs/2612.29883v1) · [原 PDF](https://arxiv.org/pdf/2612.29883v1)。代码核对覆盖论文链接与题名检索，未找到作者公开训练实现。

### 问题与框架

原文把推理分割拆成两步。学生读图和隐含指代问题，生成推理、边界框和提示点。冻结的 SAM2 按框和点输出掩码，多个目标取并集。局部细节难以从全图辨认，裁剪图又缺少全图的坐标参照。DV-OPD 因此让冻结教师同时接收全图和一个由标注框构造的目标裁剪，学生只看全图。教师读取学生前缀，并看到放大的目标外观，原文提示词不含目标框坐标。RSG 则检查学生的推理确实对应到图块，并把这部分区域信息送到答案端训练。

![LookSeg 原论文图 2](assets/look-fig2.png)

原文图 2 上半从左向右读。冻结老师和学生在共同前缀上产生分布，学生负责出轨迹。下半紫色到绿色是训练专用的路由、区域记忆和门控，右上推理路径仅执行学生和 SAM2。图中裁剪框和空间标注来自训练集。

### 公式、推导与算例

原文式 1–2。令 $`x_S=(I,q)`$ 为图像和查询，$`x_T=(I,C(I,B),q)`$ 额外有按标注框集合 $`B`$ 裁成的局部视图 $`C`$。$`y`$ 是旧学生抽样的回答，$`t`$ 是监督位置，$`y_{\lt t}`$ 是两边共用的已生成内容。$`p_t`$ 和 $`q_t`$ 分别是新学生和冻结教师的全词表分布。

```math
\begin{aligned}
p_t&=\pi_\theta(\cdot\mid x_S,y_{\lt t}),&
q_t&=\pi_T(\cdot\mid x_T,y_{\lt t}),\\
m_t&=(p_t+q_t)/2,&
J_t&=\tfrac12\mathrm{KL}(p_t\|m_t)+\tfrac12\mathrm{KL}(q_t\|m_t),\\
L_{\mathrm{OPD}}&=\frac{\sum_t w_t J_t}{\sum_t w_t}.
\end{aligned}
```

均匀混合 $`m_t`$ 让两边都与中点比较，代入 $`\mathrm{KL}(a\|b)=\sum_v a(v)\log(a(v)/b(v))`$ 就得到对称的 Jensen–Shannon 散度。$`v`$ 是词表项。$`w_t`$ 对推理取 1，答案取 4，排除位置取 0。答题时用门控后的学生分布代替 $`p_t`$。同一个数字在错误前缀后可能有完全不同的意义，两模型必须在同一前缀上比较。

原文式 3–8。把学生最终层的思考位置平均得到 $`r`$，全图第 $`i`$ 个视觉 token 的向量为 $`v_i`$。分别做层归一化、可学习投影、单位长度归一化，得到 $`z_r`$ 和 $`k_i`$。$`\tau`$ 为温度，$`N`$ 是图块数，$`G_i`$ 是标注框覆盖图块比例归一化后的标签，$`A`$ 是学生的空间概率。

```math
\begin{aligned}
a_i &= \frac{\exp(z_r^\top k_i/\tau)}
                {\sum_{j=1}^N\exp(z_r^\top k_j/\tau)},&
L_{\mathrm{sp}} &= \sum_i G_i\log(G_i/a_i),\\
m &= \mathrm{LN}\!\left(\sum_i a_i W_vv_i+
                     \mathrm{MLP}\!\left(\sum_i a_i s_i\right)\right),\\
L_{\mathrm{proto}}&=1-\cos(P_S m,\mathrm{sg}(P_T z_{\mathrm{crop}})),\\
\widetilde h_t&=h_t+\alpha g_t\odot W_o m,&
L&=L_{\mathrm{OPD}}+\lambda_{\mathrm{sp}}L_{\mathrm{sp}}
                          +\lambda_{\mathrm{proto}}L_{\mathrm{proto}} .
\end{aligned}
```

$`W_v`$ 投影视觉内容，$`s_i`$ 编码网格的位置大小，$`\mathrm{MLP}`$ 编码按相同权重汇总的几何信息，$`\mathrm{LN}`$ 为层归一化。冻结教师用自己的推理表示给裁剪 token 加权，得到原型 $`z_{\mathrm{crop}}`$。$`P_S`$ 可学，$`P_T`$ 固定，$`\mathrm{sg}`$ 阻止教师侧梯度。学生答案隐状态 $`h_t`$ 加上经 $`W_o`$ 投影的记忆。$`g_t`$ 是学习得到的逐维门，$`\alpha`$ 是融合强度，$`\odot`$ 逐元素乘。两个 $`\lambda`$ 控制训练辅助项。本文推演，若路由的归一化前分数为 $`u_i=z_r^\top k_i/\tau`$，把 softmax 代入 $`L_{\mathrm{sp}}`$，得梯度 $`\partial L_{\mathrm{sp}}/\partial u_i=a_i-G_i`$。答案损失的梯度还可沿答案状态、记忆、空间分布传回思考隐状态。

本文推演。两个区域的路由分数分别为 $`\log 3,0`$，则 $`A=(0.75,0.25)`$。目标全在第一区域时，空间损失为 $`-\log(0.75)=0.288`$，第一区的分数梯度为 −0.25。若有 80 个思考 token 和 20 个答案 token，答案乘 4 后两段各占一半权重，直接解释了答题坐标为何不会被长推理淹没。

### 训练、实验与复现

```text
for image, query, boxes in training_data:
    response = sample_old_student(image, query)
    teacher = frozen_full_image_and_crop(image, crop(boxes), query, response)
    student, reasoning, visual = replay_current_student(image, query, response)
    map, memory = build_grounding(reasoning, visual)
    update(weighted_jsd_with_answer_fusion + spatial_kl + prototype_loss)
inference: generate boxes and points; run frozen SAM2; union masks
```

训练用 RefCOCOg、VisionReasoner，ReasonSeg 留作评测。评价用每例 IoU 平均的 gIoU 与汇总像素交并的 cIoU。3B 学生是 Qwen2.5-VL-3B，搭 Dr.Seg-7B 或 Seg-Zero-7B 等老师。4B 学生是 Qwen3.5-4B，搭以 GRPO 训练的 Qwen3.5-35B 教师。原文的学生优化是 AdamW，学习率 $`10^{-6}`$ 线性衰减，梯度范数裁剪至 1。学生优化的信号为蒸馏和空间辅助损失，GRPO 对应教师准备。未披露学生总 GPU 小时及训练墙钟。复现可从冻结教师当批前缀评分与 SAM2 后处理分开着手，正文和附录描述了提示和消融口径。

![LookSeg 原论文图 5](assets/look-fig5.png)

原文图 5 左两幅比较 LookSeg-4B 与作者重跑的 Seg-Zero-7B，同一 ReasonSeg test 的小目标组增益 16.7 gIoU，最大组增益 6.8，失败率相对减少 38%。右两幅固定 Qwen2.5-VL-3B 与 Dr.Seg-7B 且关闭 RSG，双视图较全图单视图高 2.0 gIoU，换成学生自己的前缀在 ReasonSeg 又高 5.4 gIoU。两个对照的基线和问题不同，分别读。

![LookSeg 原论文表 3](assets/look-table3.png)

原文表 3 在 ReasonSeg 上把 4B 基座、加入 DV-OPD、再加入 RSG 分开列，测试 gIoU 依次为 30.3、67.8、70.7，cIoU 为 39.4、60.5、65.9。完整模型在表 1 对 StAR-8B 的测试 gIoU 优势 2.1 点。局限在图像分辨率、标注目标可裁剪性与 SAM2 的外部上限。表 2 的真值框干预结果支持框是主要瓶颈，仍留有分割误差。三种老师的强度和基础模型差异也会影响跨配置比较。

<a name="paper-turn"></a>
<a name="user-content-paper-turn"></a>

## 2. Turn or Move? Vision-Language Models Cannot Tell When the Camera Does Both

[arXiv 原文 v1](https://arxiv.org/abs/2612.29751v1) · [原 PDF](https://arxiv.org/pdf/2612.29751v1)。论文给出样本构造和超参，未找到对应训练或数据构建仓库。

### 问题与方法

原文研究两种能同时移动画面的动作。侧移决定相机在左还是右，转向决定相机朝左还是朝右。同向时把净画面移动当答案也可能答对，反向时这个捷径暴露。作者用 ScanNet 标注位姿生成同向与反向、位移及转角量级匹配的相机对，再做只转动一张图的干预，用相同裁剪但不转动的图控制可见范围。ARKitScenes 作跨数据检验。训练实验先用 SFT 和回放保留思考格式，再让学生自己出思考轨迹。老师用同一冻结基座，读正确答案，沿学生前缀打分。去旋转后的图像是原文另一个特权信息诊断条件。

![CamShortcut 原论文图 1](assets/turn-fig1.png)

原文图 1 是基准和诊断总览，没有新增模型架构。左边保持横移方向、只换转向，观察 35 度反向转动如何反转答案。中间按旋转在净位移中的贡献分组。右边区分教师给第一个方向词打分和教师自己继续作答。VGGT 是有位姿训练的参考，不能同通用模型作公平的零样本能力排名。

### 公式、推导与算例

原文的位姿标签从第一帧坐标系计算。$`c_1,c_2`$ 是相机中心，$`R_1`$ 把第一帧相机坐标映射到世界坐标，$`e_x`$ 选出横向分量。$`\psi`$ 是相对偏航角。实测 $`\omega=|\bar r|/(|\bar r|+|\bar t|)`$ 对共同可见像素等权估计，$`\bar r,\bar t`$ 分别为依据真值深度与位姿分解得到的旋转位移均值和横移位移均值。其意义是把样本按「净位移有多受旋转主导」分组，原文同时用每度转角的横向米数作几何参考。

```math
\begin{aligned}
A &=\psi+p,\quad p=\arctan(t/Z),&\lambda&=\frac{|\psi|}{|\psi|+|\bar p|},\\
 s_{\mathrm{pos}}&=\mathrm{sign}(e_x^\top R_1^\top(c_2-c_1)),&
s_{\mathrm{turn}}&=\mathrm{sign}(\psi),\\
\mathrm{Gap}&=\mathrm{Acc}_{\mathrm{consistent}}
                  -\mathrm{Acc}_{\mathrm{conflict}} .
\end{aligned}
```

$`A`$ 是光轴静态点向左的表观角度，$`p`$ 是横移 $`t`$ 在深度 $`Z`$ 处的视差，$`\bar p`$ 是所关注内容的平均视差。视差随深度变小而放大，转角 $`\psi`$ 与深度无关。若方向相反，$`\lambda>1/2`$ 时旋转决定两项求和后的方向。$`s_{\mathrm{pos}}`$ 表示横移侧，$`s_{\mathrm{turn}}`$ 表示转向侧，符号方向随坐标协议。$`\mathrm{Acc}`$ 是位置题准确率。两类用匹配条件比较，避免把冲突效应误当作角度或移动幅度效应。

设 $`h`$ 是学生前缀，$`u=(x,z)`$ 是常规输入 $`x`$ 加给老师的特权信息 $`z`$。学生 $`p_\theta`$ 与冻结老师 $`m`$ 在相同 $`h`$ 上预测。原文表 C.1 使用全词表正向 KL，并在闭合思考 token 屏蔽该项。下式第一行重述其蒸馏项，$`w_t`$ 表示位置掩码。另加过早停笔惩罚，论文未给出其独立系数，不能从表中重建精确联合目标。

```math
\begin{aligned}
L_{\mathrm{KD}} &= \sum_t w_t\sum_v m(v\mid u,h_t)
    \log\frac{m(v\mid u,h_t)}{p_\theta(v\mid x,h_t)},\\
\ell^+(h)&=\log\frac{P_m(A=R\mid u,h)}{P_m(A=L\mid u,h)}
         =\ell_0^+ + \Lambda^+(h),\\
\ell_0^+&=\log\frac{P_m(A=R\mid u)}{P_m(A=L\mid u)},&
\Lambda^+(h)&=\log\frac{P_m(h\mid A=R,u)}{P_m(h\mid A=L,u)} .
\end{aligned}
```

$`v`$ 是词表项，$`A=R,L`$ 是示例的右、左方向。$`\ell_0^+`$ 的基准偏好来自老师输入，$`\Lambda^+(h)`$ 衡量当前前缀更像哪种后续的内容。这里的后两行来自原文引理 2 的贝叶斯分解。对两个后验分别用 Bayes 展开，公因子 $`P_m(h\mid u)`$ 抵消，取对数便把先验比和似然比分开。原文命题 5 表明，真实答案已经给了老师，学生前缀对真实方向没有额外统计信息，此处的似然比描述老师语言行为。本文推演，正确方向为右，老师单看输入给右对左的赔率 4，错误前缀在右方向下的似然是左方向下的 0.1，乘积 0.4，对应给右的二选一概率约 28.6%。继续写到最终答案时还能纠正，但蒸馏已取到这个词的分布。

### 实现、数据与实验

```text
construct matched pose pairs; add same-crop controls and turn-only edits
freeze the replay-SFT checkpoint as privileged teacher
for each sampled student reasoning trace:
    score identical prefixes with ground-truth direction in the teacher prompt
    apply full-vocabulary forward KL, mask the closing thought token
    add early-close penalty and update the student
report paired position gap and compare teacher next word vs continuation
```

原文 Qwen3.5-9B 是主要训练对象，另外在 GLM-4.6V-Flash 检验教师附和现象。专门设计的训练池含 2,082 组相机对，转角 20–55 度，在位移和转角量级上平衡，净屏幕位移仍能在高位移桶里强烈预测正确方向。SFT 用 5,320 条答题数据，带回放版加 2,660 条。OPSD/GRPO 的训练池为 ScanNet 37.5%、MindCube 37.5%、回放 25%，每次 32 题各抽样 8 轨迹，48 次更新，最多 32,768 token。OPSD 学习率为 $`3\times10^{-7}`$，GRPO 为 $`10^{-6}`$。GRPO 给正确 1.2、错误 0.2，思考未闭合或短于 100 token 时为 0，OPSD 则用分布蒸馏和停笔惩罚。论文披露了训练步和每步轨迹，未找到训练 GPU 小时。

![CamShortcut 原论文图 6](assets/turn-fig6.png)

原文图 6 用原始 Qwen3.5-9B 和 GLM-4.6V-Flash，只选首次方向陈述与最终答案都错的冲突样本。Qwen 上教师看正确答案以后，承诺词方向仍错 77.1%，无特权是 93.6%。由教师自己续写到可解析的最终答案，错误率降为 9.0%，对应无特权的 85.6%。百分比均针对该前缀子集。两个位置的巨大差异具体说明，为最终答案验证过的教师不能据此被认定为每一步都可靠。

![CamShortcut 原论文表 6](assets/turn-table6.png)

原文表 6 中，原始 Qwen3.5-9B 的同向和冲突差 33.0 点，SFT 设计池只学答案降至 6.7 点，带回放起点的 OPSD 仍差 18.1 点。均匀抽样让最难的 24 对答对 18 对，同时同向准确率较设计池下降。与 GRPO 的训练更新次数相同，学习率不同，原文据此回避算法优劣排名。复现时应锁定原始模型、剪切点与答案解析，并明确最难子集的阈值是阅数据后定义的。实验在室内双图、离散左右和偏航加横移条件成立。

<a name="paper-drive"></a>
<a name="user-content-paper-drive"></a>

## 3. SkipDreaming: Renderless Closed-Loop Training for End-to-End Driving

[arXiv 原文 v1](https://arxiv.org/abs/2612.29704v1) · [原 PDF](https://arxiv.org/pdf/2612.29704v1) · [作者项目页](https://torc-ai.github.io/SkipDreaming/) · [PufferDrive 上游代码](https://github.com/Emerge-Lab/PufferDrive)。项目页可访问，GitHub 按钮未启用，未找到整套作者训练实现。

### 问题、原框架与信号

原文关注闭环 OPD 的老师该在哪些状态提供纠偏。用户轨迹外的错误分布来自学生自己的动作。传统闭环训练要在每次决策前把模拟状态渲染成图，再用重编码器获取特征。方法先用真实配对数据训练状态到感知特征的生成器，闭环训练用这个生成器代替渲染及编码。学生控制模拟车。冻结的特权老师在从当前状态克隆出的分支上跑专家轨迹，这条反事实轨迹给学生当标签。教师的动作不会改写学生所在主环境。作者用 DAgger 实现这种动作序列层面的 OPD，监督对象是几何位置。

![SkipDreaming 原论文图 2](assets/drive-fig2.png)

原文图 2 四块按预训练、RL 教师、潜表示模型、闭环蒸馏的顺序读。火焰表示当阶段更新的模块，雪花表示固定。最右的 replay buffer 同时接学生状态和老师分支标签。正式评估时感知特征来自传感器编码，表 2 根据 NAVSIM 的评分另校准提案评分器。

### 公式、推导与算例

原文式 1–7 的关键链路如下。$`s_t`$ 是模拟器状态，$`o_t`$ 是感知观测，$`h_t`$ 是自车状态、指令和奖励条件等输入，$`f_\phi`$ 为感知编码器，$`E_\eta`$ 编码模拟状态，$`G_\theta`$ 为条件特征生成器，$`\epsilon_t`$ 是噪声。真实预训练让各任务头 $`f_i`$ 对目标 $`y_i`$ 最小化监督损失 $`\ell_i`$ 后固定 $`f_\phi`$。$`f_T`$ 产出提案集合 $`U_t`$，$`f_S`$ 给各方案 $`q_{t,m}`$，$`P_{\mathrm{exec}}`$ 把所选轨迹经跟踪器推进到新状态。

```math
\begin{aligned}
L_{\mathrm{E2E}}&=\mathbb E_{(o,h,y)\sim D_{\mathrm{sup}}}
               \sum_i \ell_i(f_i(f_\phi(o),h),y_i),\\
\phi'_t&=G_\theta(E_\eta(s_t),\epsilon_t),&
U_t&=f_T(\phi'_t,h_t),\quad q_t=f_S(\phi'_t,h_t,U_t),\\
m_t&=\arg\max_m q_{t,m},&
s_{t+1}&\sim P_{\mathrm{exec}}(\cdot\mid s_t,u_t^{(m_t)}),\\
J(\pi_{\mathrm{exp}})&=\mathbb E_{\pi_{\mathrm{exp}},P,\rho_0}
       \sum_{k\ge0}\gamma^k
       (r_{\mathrm{ego}}+r_{\mathrm{map}}+r_{\mathrm{agents}})(s_k,a_k).
\end{aligned}
```

其中 $`D_{\mathrm{sup}}`$ 是传感器监督数据，$`P`$ 是基础物理转移，$`\rho_0`$ 是初始状态分布，$`\gamma`$ 是折扣率，$`a_k`$ 是教师根据特权状态所选的动作。奖励分别表示自车前进和舒适、道路遵守、车辆交互。PPO 用这些奖励训练教师；闭环学生使用后面的轨迹损失。

原文式 8–12。状态自动编码器由车道、车辆和连通矩阵 $`x_s`$ 构成输入。$`z_i^\kappa`$ 是类型 $`\kappa`$ 的第 $`i`$ 个状态 token，$`N_\kappa`$ 是其数量，$`q_\eta`$ 是后验，$`D_\xi`$ 是解码器，$`\beta`$ 是高斯正则系数。生成器以固定编码器后验的均值加自车状态 $`e_s`$ 为条件。配对数据提供现实感知特征 $`\phi=f_\phi(o)`$。

```math
\begin{aligned}
L_{\mathrm{AE}}&=\mathbb E\!\left[\ell_{\mathrm{rec}}(D_\xi(z),x_s)
 +\beta\sum_\kappa\frac{1}{N_\kappa}
       \sum_i\mathrm{KL}(q_\eta(z_i^\kappa\mid x_s)\|\mathcal N(0,I))\right],\\
c_s&=(\mu_\eta(x_s),e_s),\qquad \phi_\tau=(1-\tau)\epsilon+\tau\phi,\\
L_{\mathrm{FM}}&=\mathbb E\frac{\|v_\theta(\phi_\tau,\tau,c_s)-(\phi-\epsilon)\|_2^2}{d_\phi},\\
\frac{\mathrm d\varphi_\tau}{\mathrm d\tau}&=v_\theta(\varphi_\tau,\tau,c_s),\qquad \varphi_0=\epsilon .
\end{aligned}
```

$`z`$ 是后验采样的全部状态 token，$`\ell_{\mathrm{rec}}`$ 重建属性、语义与连接关系，$`\mu_\eta`$ 为后验均值。$`\tau`$ 是流匹配时间，$`\epsilon`$ 为标准高斯噪声，$`d_\phi`$ 是特征维数。对从噪声到目标的直线求导得到 $`\phi-\epsilon`$，即速度训练标签。部署在模拟器时用积分终点 $`\varphi_1`$，文中为加速又把多步模型压缩为一步生成器，这与把专家策略蒸馏给学生规划头是两个阶段。

原文式 13–17。$`u_t^\star`$ 是老师从复制的学生状态生成的 $`H`$ 步轨迹，$`u_{t,h}^{(m)}`$ 是学生第 $`m`$ 个候选的第 $`h`$ 个位置，候选总数 $`M`$。$`n`$ 是优化步，$`N`$ 是总训练步，$`D_n`$ 包含已接受的分支，$`q_m^\star`$ 为在上下文 $`b`$ 按 PDMS 计算的单提案目标分值。

```math
\begin{aligned}
u_t^\star&=\mathrm{Rollout}_H(\pi_{\mathrm{exp}},s_t),&
\ell_m&=\tfrac1H\sum_{h=1}^{H}\|u_{t,h}^{(m)}-u_{t,h}^\star\|_1,\\
\alpha_n&=\max(0,1-n/N),&
L_{\mathrm{distill}}&=\mathbb E_{D_n}
      \left[(1-\alpha_n)\min_m\ell_m+\tfrac{\alpha_n}{M}\sum_m\ell_m\right],\\
q_m^\star&=\mathrm{PDMS}(b,u^{(m)}),&
L_{\mathrm{score}}&=\mathbb E_{D_{\mathrm{score}}}
         \tfrac1M\sum_m \ell_{\mathrm{score}}(\widehat q_m,q_m^\star).
\end{aligned}
```

早期平均误差让每个候选都收到梯度，后期最小误差让最接近专家的候选负责。本文推演，两提案平均位置误差为 0.3、1.1 米，若 $`\alpha_n=0.5`$，合成误差 $`0.5(0.3)+0.5(0.7)=0.5`$，训练终点权重降至 0 时为 0.3。评分器的 $`\widehat q_m`$ 另用真实特征与基准评分 $`q_m^\star`$ 拟合，并冻结感知与提案头。

### 实现、训练量与读图

```text
pretrain the driving encoder and freeze it
fit the state encoder and the conditional latent generator on paired states
train and freeze the privileged PPO expert
while the student controls the simulator:
    infer features and execute the best student proposal
    ask the expert for a counterfactual trajectory on a cloned prior state
    retain complete collision-free, on-road branches from nonfailed states
    update the proposal head from the replay buffer with annealed WTA
align the scorer on real NAVSIM latent features and PDMS labels
```

PufferDrive 使用从 nuPlan 训练集抽取的 33.5 万个 20 秒场景，特征生成还用配对的 nuPlan/NAVSIM 感知特征。教师用 150 亿 agent steps，混合训练中 10% 其他车辆复用日志，其余由政策副本驱动。学生用 5,000 万 agent steps、64 个提案、每条 8 个时刻覆盖 4 秒。DrivoR 每相机 16 个 256 通道 token，BEV 变体为 16×16 个 256 通道 token。表 4 的生成器 DiT 为 36.8M–753.0M。8 张 A100 是吞吐对照配置，原文未披露所有阶段的累计 GPU 小时，也未把各网络参数合成一个端到端总量。

![SkipDreaming 原论文表 2](assets/drive-table2.png)

原文表 2 的 NAVSIM v2 navhard 中，S1 是日志位置，S2 是扰动位置。DrivoR 加训练后 EPDMS 从 48.3 到 52.3，S2 从 59.4 到 65.9。BEV 版 EPDMS 从 47.4 到 50.8，S2 从 58.6 到 67.4；两版 S1 均下降。使用 SimScale 数据的 DrivoR 基线为 54.7，数据条件要分开比。HUGSIM official436 上原文报告规划 HD-Score 0.395、实际闭环 0.426。表 3 的 12,146 个 navtest 样本比较固定规划头下的潜特征生成器，DiT-XL 的 FID 为多步 9.6、一步 9.8、回归 34.8，说明均值回归和生成式分布匹配的区别。

![SkipDreaming 原论文图 5](assets/drive-fig5.png)

原文图 5 纵轴是 agent steps/s，对数轴。横轴是比较方法的图像分辨率。8 张 A100 上用不同标记分开比较采集与训练，训练还计入教师标签、反传和更新。向量特征法报告约 500 steps/s，与像素分辨率解耦，需结合图中其他方法的点位读取。主要复现难点是逐场景精确对齐特征、跟踪器与教师动作以及过滤失败分支。基准只覆盖所测试的模拟和数据协议，对极端或真实道路场景的泛化仍未建立。

<a name="paper-pan"></a>
<a name="user-content-paper-pan"></a>

## 4. Panova 1.0: A Foundation Model for Panoramic Image Generation

[arXiv 首版](https://arxiv.org/abs/2612.26631v1) · [原 PDF](https://arxiv.org/pdf/2612.26631v1) · [作者项目页](https://fyting.github.io/Panova-1.0/) · [作者代码](https://github.com/fyting/Panova) · [模型权重](https://huggingface.co/buaadwxl/Panova)。arXiv 还有 12 月 18 日修订的 v2，本期按同一篇首次发布计，图号和实验取 v1。作者已公开推理和评测提示，仓库注明训练及完整评测流程尚未发布。

### 问题、架构与两次蒸馏

经纬度展开图 ERP 把球面摊成矩形。最左和最右是同一经度的相邻侧，越过极点会翻到相差 180 度的经线。直接沿用普通图像模型可能提高局部锐度，却把接缝断开。原文先让学生理解左右环绕与球面投影；并行的 Detail LoRA 随去噪推进逐渐放大对纹理的修正。SR-OPD 从学生自己走出的中间状态取样，让未做 ERP 改造的强老师在同一状态给出速度。学生早期少听老师，靠边界也少听老师。作者另训了一个八步版本，此时老师换成已经完成全景适配的 Panova，以长区间多个小步的终点来教学生一次跳过去。

![Panova 原论文图 4](assets/panova-fig4.png)

原文图 4a 是几何适配与投影监督，4b 是球面局部卷积和低噪声细节，4c 是学生滚动到查询点之后，老师和学生在同一潜变量上评估速度。图 4c 中两个权重从不同维度起效。去噪时刻的权重调总强度，空间权重调区域之间的相对份额。

### 公式、推导与算例

原文式 1–6。$`W`$ 是潜变量图块按经度方向的宽度，$`\omega_j`$ 是位置编码中第 $`j`$ 个旋转频率，修正后 $`\widetilde\omega_j W`$ 是整圈的相位差。从干净潜变量 $`z_0`$ 与标准高斯 $`\epsilon`$ 线性插值得 $`z_\sigma`$，对噪声比例 $`\sigma`$ 求导得到真实速度 $`v^\star`$。$`\widehat v`$ 是预测速度，$`e`$ 为误差。$`T`$ 用原 VAE 标准差恢复通道尺度再拆开 2×2 打包，速度表示变化率，只需恢复尺度。$`R_a`$ 是偏航角 $`a`$ 的经纬图重采样，$`P`$ 是六面立方投影，$`\mathrm{MS}`$ 是对相应元素求均方。

```math
\begin{aligned}
m_j&=\max(1,\mathrm{round}(\omega_j W/(2\pi))),&
\widetilde\omega_j&=2\pi m_j/W,\\
z_\sigma&=(1-\sigma)z_0+\sigma\epsilon,&
v^\star&=\epsilon-z_0,\quad e=\widehat v-v^\star,\\
L_{\mathrm{base}}&=\mathbb E[
 \mathrm{MS}(e)+0.5\,\mathrm{MS}(R_aT(e))+0.5\,\mathrm{MS}(PT(e))].
\end{aligned}
```

相位一整圈闭合使周期两侧位置编码相容。两项投影损失取同一次预测的误差进行变换，无须多次模型前向。原文选取经度的指定旋转分量做改造，纬度原编码保留。

原文式 7–10 的细节适配采用 $`Y=W_0X+\Delta Y_m+g_D(\sigma)\Delta Y_D`$，$`W_0`$ 是冻结变换，$`X`$ 是原输入，$`\Delta Y_m`$ 来自主全景 LoRA，$`\Delta Y_D`$ 是仅写到图像位置的细节增量。先将图像 token 投影到 rank 16 并重排成二维网格，做球面填充的 3×3 深度卷积，和低秩原表示相加后上投影。横向索引取模，极点外第一格用最边纬度行的半宽经度平移。噪声门 $`g_D(\sigma)=1-\exp(-((1-\sigma)/\tau_D)^2)`$，$`\tau_D=0.08`$。因此纯噪声时增量为零，临近出图时接近满幅。

原文式 11–19 的 SR-OPD。$`x^{(k)}`$ 是第 $`k`$ 步学生潜变量，$`c`$ 是提示，$`v_S^{\mathrm{cfg}}`$ 是 CFG=4 的引导速度。均匀抽 $`k`$ 从 1 到 49，学生从高斯噪声无梯度走 $`k`$ 步。查询时冻结教师 $`\widehat v_T`$ 和学生 $`\widehat v_S`$ 都只用正提示。$`i,j`$ 是图块行列，$`H,W`$ 是网格尺寸，$`d_s,d_p`$ 到最近接缝与极区边界的距离。$`b_q^{\min},b_q^{\max}`$ 控制对应保护范围，原文两组为 1 到 5、1.5 到 6。

```math
\begin{aligned}
x^{(k+1)}&=x^{(k)}+(\sigma_{k+1}-\sigma_k)
              v_S^{\mathrm{cfg}}(x^{(k)},\sigma_k,c),\\
d_s(j)&=\min(j,W-1-j),\quad d_p(i)=\min(i,H-1-i),\\
b_q(\sigma)&=b_q^{\min}+(b_q^{\max}-b_q^{\min})\sigma^2,\quad q\in\{s,p\},\\
M_\sigma(i,j)&=\left(1-e^{-d_s(j)^2/(2b_s(\sigma)^2)}\right)
                 \left(1-e^{-d_p(i)^2/(2b_p(\sigma)^2)}\right).
\end{aligned}
```

两因子作为软屏蔽，在离任一边界距离为零时整个权重为零。高噪声保护范围更宽。$`B`$ 是 batch 大小，$`e_b(i,j)`$ 是第 $`b`$ 张图某位置的 $`C=128`$ 个速度通道的均方误差。$`\mathrm{sg}`$ 阻断教师梯度，$`r_k`$ 使用同一个噪声函数，此处只加在损失外。$`s`$ 为训练更新序号，$`S`$ 是计划更新总数，$`p_s`$ 是该次选入 OPD 的概率。

```math
\begin{aligned}
e_b(i,j)&=\frac{\|\widehat v_{S,b}(i,j)-\mathrm{sg}(\widehat v_{T,b}(i,j))\|^2}{C},\\
r_k&=g_D(\sigma_k),&
L_{\mathrm{SR}}&=\frac1B\sum_b r_k
 \frac{\sum_{i,j}M_{\sigma_k}(i,j)e_b(i,j)}
      {\sum_{i,j}M_{\sigma_k}(i,j)},\\
p_s&=0.1\,s/(S-1),&
\mathbb E[L_s\mid s]&=(1-p_s)L_{\mathrm{base}}+p_sL_{\mathrm{SR}}.
\end{aligned}
```

最后一行是本文重写的条件期望，原文每步按 Bernoulli 只执行一支。对单位置的学生速度求导，系数正比于 $`r_kM/\sum M`$。保护屏蔽负责重新分配图块贡献，$`r_k`$ 负责调低该步整体监督。没有单独的标量奖励或策略梯度。本文推演，$`\sigma=0.2`$ 时 $`b_s=1.16`$，距接缝 1 格且远离极点的权重约 0.31，距 3 格约 0.96，接缝处是 0。即使三处预测误差一样大，蒸馏更强调内部。

原文式 20–22 的八步 OPD。$`z_i`$ 此处为八步学生在间隔开头访问的状态，$`\sigma_i,\sigma_{i+1}`$ 是该步噪声上下端。50 步老师从 $`z_i`$ 出发，沿区间内较细的结点积分，末段用最后一次预测插值到相同的终点 $`\widehat z_{T,i+1}`$。$`f_S`$ 是可更新的学生速度模型。把老师累计的位移除以噪声步长，等效成一次 Euler 所需的速度 $`v_i^\star`$。

```math
\begin{aligned}
v_i^\star &= \frac{\widehat z_{T,i+1}-z_i}{\sigma_{i+1}-\sigma_i},\\
L_{\mathrm{few}}&=\mathbb E_{c,\epsilon,i}
   \mathrm{MSE}(f_S(z_i,\sigma_i,c),\mathrm{sg}(v_i^\star)).
\end{aligned}
```

本文推演，若当前的标量潜变量为 4，老师把它推进到 3.4，而噪声从 0.6 走到 0.4，则学生一次更新要预测速度 3。代入 $`4+(0.4-0.6)3`$ 正好得到 3.4。这个尺度使教师步数与学生步数不同也能做速度回归。

### 实现、数据、成本与实验

```text
adapt circular coordinates and the VAE; train both panorama LoRA branches
at each update, sample whether to use the base or the SR-OPD objective
if SR-OPD: sample k, roll out k Euler steps with the current student
           query frozen teacher and student at the same state without CFG
           update the student with the weighted velocity error
for few-step transfer: roll out the 8-step student at CFG 1
    integrate the 50-step teacher at CFG 4 over a sampled interval
    regress the extra Distillation LoRA to the teacher's net displacement
```

从 12,201,444 个来源候选经 ERP 检查、清洗、质量筛选和文字描述构成约百万幅全景训练集，再并入 Matterport3D 训练部分。两模型共享 FLUX.2-klein-base-9B 主干、VAE 与文本编码器，SR-OPD 教师不开 LoRA 且使用原位置编码。主 LoRA rank 64，细节 rank 16，两组可训练量合计约 138.95M。32 张 H200、全局 batch 128，AdamW $`4\times10^{-5}`$，BF16，一轮训练做渐进混分辨率。少步移植只开 rank 32 的额外适配器，以 10 万条纯提示、32 张 H200 跑一轮，AdamW $`8\times10^{-6}`$。作者没给出阶段墙钟或总 GPU 小时。

![Panova 原论文图 11](assets/panova-fig11.png)

原文图 11 用起居室和瀑布两条例子展示 Panova 与 PAR、SMGD、Matrix3D、HunyuanWorld、DiT360 的接缝。小窗将原图最右八分之一放左、最左八分之一放右，红刻度处应当接得上。读家具轮廓和水岸在刻度处是否连续。两图是局部案例，整体排名看量化表。

![Panova 原论文表 12](assets/panova-table12.png)

原文表 12 控制在同一个 5 万图训练子集、1024×512 分辨率、8 张 A100、10 epoch，160 条提示共生成 400 幅，推理用相同种子、50 步、CFG 4。直接用 SR-OPD 把接缝 G1 从 0.7927 降至 0.7670。固定 Detail LoRA 后，把普通 OPD 换成 SR-OPD，Q-ReAlign-Lite 同为 0.7140，而接缝 G1 从 0.7990 降至 0.7845，审美 11.1475 升至 11.1910。Detail LoRA 加 SR-OPD 是审美最强的一行，单独 SR-OPD 的接缝分更好。整体表 11 的基线采用各自公开模型与默认设置，度量前统一视窗与输入尺寸，原始生成分辨率各异。

![Panova 原论文表 13](assets/panova-table13.png)

原文表 13 在原生 4K、单张 H200 和 batch 1 对照 Teacher-50、直接 Teacher-8、蒸馏 Student-8。质量 0.9033、0.8085、0.8992，延迟 409.9、68.5、37.9 秒，含去噪和 VAE 解码。后两者接缝 G1 为 0.7554、0.8103，学生在边界上还有损失。该对比同时改变了 CFG 和蒸馏，10.8 倍总加速不能单归因于步数或某个 loss。公开推理可检查 1K–4K 权重和 prompts，百万训练集、训练脚本和评测全流程尚未公开。Panobench 自动质量、审美及多样性也受视窗与评分器约束。

<a name="paper-skip"></a>
<a name="user-content-paper-skip"></a>

## 5. SkipStop: Self-Distilling Whether and How Long to Think without a Verifier

[arXiv 原文 v1](https://arxiv.org/abs/2612.25461v1) · [原 PDF](https://arxiv.org/pdf/2612.25461v1)。原文给出训练伪代码、数据来源和超参，未找到公开的作者实现与适配器权重。

### 问题、原框架与信号

混合推理模型常由调用方选思考模式。固定限制很可能让简单题浪费一段话、难题又被截断。SkipStop 用冻结的初始模型给两个决策贴标签。是否开启思考，取决于其直接答与长思考后的答案分布相差多少。开始想以后，抽查若干句子的结尾，只有后续检查全部稳定时才把这处定为停止点。然后在学生自己输出的直接答案上，用读过冻结教师长思考的版本逐词教学生。在学生自己的长思考上，监督者使用相同普通上下文以保持思考能力。停止标签则从冻结教师的思考轨迹生成。逐题训练和推理无需验证器，阈值上线前用独立小份有评分数据校准。

![SkipStop 原论文图 2](assets/skip-fig2.png)

原文图 2 的左上读开关标签，左下读稳定检查点，右边读四项训练。左图的直方图与思考句子是示意，不是不同难度数据的实测分布。右下监督的是可能在任何 token 触发的停笔，和右上的模式开关分开。

### 公式、推导与算例

原文式 2–8。$`x`$ 是题目，$`z`$ 是一条冻结老师的思考（$`\varnothing`$ 表示空），$`y`$ 是答案。$`p_\varnothing(x)`$ 是学生在开思考标签后生成完整空思考模板的概率。思考已经开始时，$`h_i`$ 为在第 $`i`$ 处输出结束标签的条件概率，则生存率 $`S(c)`$ 是前 $`c`$ 个位置都没结束的概率，$`F(c)`$ 是其补集。每步「还活着」的条件概率相乘得积式。

```math
\begin{aligned}
S(c)&=\prod_{i\le c}(1-h_i),& F(c)&=1-S(c),\\
D(x)&=\mathbb E_{z\sim\pi_0(\cdot\mid x)}
  \mathrm{KL}(\pi_0(\cdot\mid x,\varnothing)\|\pi_0(\cdot\mid x,z)),\\
| \mathbb E_z a(z)-a(\varnothing) |&\le \sqrt{D(x)/2},&
q(x)&=\sigma\!\left((\tau-\widehat D(x))/s\right).
\end{aligned}
```

$`\pi_0`$ 是冻结教师。$`a(z)`$ 是把有思考前缀 $`z`$ 产生的完整答案送给任意 $`[0,1]`$ 评分函数的期望得分。$`D(x)`$ 比较完整序列的概率分布，其估计 $`\widehat D`$ 对两条冻结思考、两条冻结直接答案取均值，在每条直接答案上把全词表逐 token KL 求和。原文式 4 的链式分解来自 $`\log P(y)=\sum_t\log P(y_t\mid y_{\lt t})`$，在直接答案分布下取期望即可。评分函数有界，所以得分差被总变差界定，Pinsker 给每个 $`z`$ 的平方根 KL 上界，再用平方根凹性把期望移入根号。这个界约束变化的幅度，不能说明变化方向，也不直接证实少量样本所得的近似值。$`\sigma`$ 为 sigmoid，$`\tau`$ 和 $`s`$ 分别为各任务阈值及软化尺度，$`q`$ 是跳过思考的目标概率。将 $`(\widehat D-\tau)q-s H_{\mathrm{Bern}}(q)`$ 视为成本加熵正则，求导等零即得到该 sigmoid（原文附录 A.1）。

原文式 9–14。冻结老师生成完整思考及答案 $`A`$，在思考检查点 $`c_j`$ 提前封口，对同一答案按 token 比较。$`\pi_{0,t}^{z_{\le c}}`$ 表示只给老师第 $`c`$ 点以前的思考，$`\pi_{0,t}^{z}`$ 给完整思考，两者在共同答案前缀上预测第 $`t`$ 个词。

```math
\begin{aligned}
D_c&=\tfrac1{|A|}\sum_{t=1}^{|A|}
    \mathrm{KL}(\pi_{0,t}^{z_{\le c}}\|\pi_{0,t}^{z}),\\
j^\star&=\min\{j:D_{c_k}\lt\tau_e\text{ for all }k\ge j\},&
m&=\frac{\sum_{i\ge c_{j^\star}}h_i}{\sum_i h_i},\\
L_{\mathrm{stop}}&=-\tfrac1J\!\left[\sum_{j\lt j^\star}\log S(c_j)
                      +\log F(c_{j^\star})\right]-\log m .
\end{aligned}
```

$`|A|`$ 是答案长度，$`J`$ 是检查点个数，$`\tau_e`$ 为稳定阈值。前面的 $`\log S`$ 约束不早停，$`\log F`$ 约束最迟应结束，最后一项使结束 hazard 集中在稳定点附近或以后，避免用不合理的早停满足累计分布。无稳定点时只保留所有检查点的 $`\log S`$。本文推演，假设三个阶段的答案距离是 0.20、0.04、0.08，阈值 0.05。第二点单看达标，但第三点不达标，所以没有稳定标签。若第三个值改为 0.03，第二点才是首个稳定点。每处错误提前结束的概率哪怕只有 0.01，连续 50 个位置合起来也约为 $`1-0.99^{50}=39.5\%`$，因此生存积必须覆盖点和点之间。

设 $`Y_\theta`$ 是学生直接答案集合，$`Z`$ 是冻结教师的思考集合，$`w`$ 是学生思考与答案拼起来的轨迹，$`\pi_{\theta,t}^{\varnothing}`$ 是学生直答同前缀分布，$`\pi_{0,t}^{z}`$ 是读过完整思考的冻结教师分布。$`\mathrm{BCE}`$ 是二元交叉熵，$`\beta_{\min}`$ 是维持长思考监督的权重下限。

```math
\begin{aligned}
L_{\mathrm{route}}&=-q\log p_\varnothing-(1-q)\log(1-p_\varnothing),\\
L_{\mathrm{fast}}&=\frac{q}{|Y_\theta||Z|}
   \sum_{y\in Y_\theta,z\in Z}\frac1{|y|}\sum_{t=1}^{|y|}
           \mathrm{KL}(\pi_{\theta,t}^{\varnothing}\|\pi_{0,t}^z),\\
L_{\mathrm{slow}}&=\max(1-q,\beta_{\min})\tfrac1{|w|}\sum_t
           \mathrm{KL}(\pi_\theta(\cdot\mid x,w_{\lt t})\|
                        \pi_0(\cdot\mid x,w_{\lt t})),\\
L&=L_{\mathrm{route}}+\mu L_{\mathrm{fast}}+\lambda L_{\mathrm{stop}}
                         +\beta L_{\mathrm{slow}}+L_{\mathrm{aux}} .
\end{aligned}
```

$`L_{\mathrm{route}}`$ 对概率求导在 $`p_\varnothing=q`$ 取零。实际空思考有多个 token，附录使用同一最优点的逐 token 上界。$`L_{\mathrm{fast}}`$ 和 $`L_{\mathrm{slow}}`$ 均沿学生生成前缀使用反向 KL，前者通过老师的额外思考把知识压进直答，后者老师不加特权。$`\mu,\lambda,\beta`$ 是三项损失权重，$`L_{\mathrm{aux}}`$ 保留聊天输出格式。无以最终正确性为奖励的训练项；校准及评测按各任务独立评分。

### 实现、训练量与读图

```text
warm start a LoRA student and freeze the initial base model
cache 2 teacher thoughts and 2 direct answers per prompt
label the skip probability and the teacher's first stable checkpoint
for each balanced round: sample 1 think and 2 direct student outputs
    fit routing and survival losses, and both rollout KL losses
    update the adapter with the format auxiliary loss
inference: ordinary decoding; the model emits its own thought delimiters
```

基座 Qwen3-8B，LoRA rank 64、缩放 128，挂在注意力及 MLP 线性投影。数学、代码、选择题科学和函数调用共 32,000 题，每领域四档各 2,000 题。另有 800 道验证题和 1,600 道信号题。训练 12 轮，每轮每领域 128 个 prompt、8 优化步，论文用第 6 轮结果，即 48 次更新与约 3,072 个主模型训练 prompt。AdamW 最高学习率 $`5\times10^{-5}`$。停止标签最多 20 个检查点，函数调用训练中 $`\lambda=0`$。多轮版本用独立学生，每轮用在当前策略下采得的工具与代码对话替换一部分 prompt。附录列出训练反传序列窗口的显存目标，A100 单请求测试数据属于推理延迟，未披露总训练 GPU 小时。

![SkipStop 原论文图 1](assets/skip-fig1.png)

原文图 1 左图横向是相对 thinking mode 的准确率变化，越靠近零降幅越小，纵向是 token 节省，高者更省。右图按四类任务列准确率差在一个百分点以内的比较。25 个测试集、10,505 道题上，思考模式平均准确率 81.2%，SkipStop 降 0.52 点并少生成 40% token，同区间内 TERMINATOR 节省 27%，CRISP 节省 14%。多轮测试各少 23–35% 思考 token，成功率降 0–2.9 点。简单题首个答案 token 实测 24.9 秒降至 11.5 秒，单 A100、单请求，不代表批量服务吞吐。

![SkipStop 原论文表 5](assets/skip-table5.png)

原文表 5 同用主评测与思考模式做配对，去掉开关后少 22% token，去掉停笔后只少 9%，去掉直答蒸馏时精度少 0.73 点。完整版本节省来自不同难度上的跳过或早停，而不是统一设置一个长度阈值。局限是冻结模型可能很稳定地给错答，近似 KL 只基于有限样本，阈值跨域需要少量有评分样本。复现要固定聊天模板、空思考序列、测试采样和评分标准。

## 基础资料

- 作者团队工程博客，对照学生先采样、教师沿轨迹打分的流程。[Thinking Machines Lab · On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
- GKD 原论文，用训练分布与散度选项区分离线蒸馏和在策略蒸馏。[On-Policy Distillation of Language Models](https://arxiv.org/abs/2306.13649)
- 官方训练器文档，用于对照全词表分布、在策略采样与训练参数。[Hugging Face TRL · Distillation Trainer](https://huggingface.co/docs/trl/distillation_trainer)
- 基础教程，了解交叉熵、KL 和教师软标签。[PyTorch · Knowledge Distillation Tutorial](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html)
- DAgger 原论文，理解为什么在学习者访问的状态上请专家重新标注。[Ross 等 · A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://proceedings.mlr.press/v15/ross11a.html)
