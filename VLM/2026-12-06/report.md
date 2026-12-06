# 2026-12-06 VLM 后训练论文精读

## 论文速读

### 1. CoMT｜在推理文字中穿插模型自己画的「草图」

要判断车、椅子和窗户的远近，通常看一眼示意图就比读一段描述容易。CoMT 让 4B 模型一边写推理文字，一边生成连续的视觉状态。先用整图状态记录场景语义和深度，再在文字提到某个物体时，保存这个物体的区域。之后再提到它，可以回指先前生成的区域。训练时用三个视觉专家检查这些状态能否解码出对应的语义、深度和轮廓。

强化阶段把答案对错和视觉状态的质量一起反馈。数学与图表题另有文字型老师教模型如何继续推理。相比同基座、同强化数据的文字模型，感知任务平均更高，分析题平均接近。[精读](#paper-comt)

### 2. GenesisPi｜让一个框的几枚坐标同时下笔

逐字写「左、上、右、下」时，先写出的边界看不到同一个框的其他边。GenesisPi 先放置几个空白坐标槽，让它们共享本框上下文；对使用循环状态的注意力层，改写查询，让各槽也能看到本框末尾的状态。真实坐标填好后再读一次，把正确内容接回后续文字。

训练先把定位专家对空白槽的判断教给学生，再让四位任务专家分别纠正学生自己走过的回答。原文的 4B 模型在固定测时条件下生成更快，定位分数也提高。[精读](#paper-genesis)

### 3. ReferClearly｜让分割模型给合成描述打分

只有图片和遮罩时，可以让小模型写一句「请找出某处的这个物体」。描述若精确，一个看图分割的模型就能照文字还原原遮罩。作者用还原的好坏当奖励，并在训练中从不同裁图生成和解读同一个目标的描述，减少只学绝对方位。

调好写描述的模型以后，再用它写出的训练集去调分割器。作者还用 DIT 给训练打分，用另一个分割器 LISA 做最终评测，检查描述能否跨模型使用。由于测试描述也由模型写，结果主要回答合成文字能否帮助分割，人类自然语言的收益还需另测。[精读](#paper-refer)

### 4. KnowinBrain-1.5｜让同一个模型兼顾场景问答和行动推理

模型擅长房间物体问答，不一定知道动作该先做哪项。作者先训练共享底座，再各自训练动作推理、场景问答专家。学生从动作专家起步，回答混合具身题时就匹配原基座的中间状态，回答场景题时就匹配场景专家的中间状态。

探索了增加复习样本、直接合并参数和蒸馏等路线。不同办法常把总分相近的模型推向不同能力，继续训练也会让某些定位题变差。想做多能力小模型，可以直接看作者的逐任务分解。[精读](#paper-knowin)

### 5. MMSearchArt｜一道题要找一个答案，另一道题要做一份研究报告

作者用可验证的图像线索设计搜索题，故意省去关键名字，让学生只能先识图、再搜索、最后把证据连起来。报告题则反过来从附件和网页证据起步，为每个主题建立可查的证据网络，再写任务和评分表。

模型先模仿筛过的工具轨迹，再在不同工具环境里强化。对短答案判正确性，对长报告按标准逐项给分，并辅以工具格式和轮数奖励。它是今天的 27B 对照，主要用来看如何把视觉检索扩展到长报告。[精读](#paper-searchart)

## 技术精读

今日窗口为 2026-11-06 至 2026-12-06（北京时间归档，首发取 arXiv UTC 的 v1 提交日期）。四篇提供 2B–9B 的实验，一篇为与 MMSearch-R1 方向直接相关的 27B 方法。原文数值、本文推导、手算和未公开事项分开标注。页码是原 PDF 物理页。

<a name="paper-comt"></a>

### 1. CoMT：把视觉状态和自由文字交替写进同一条推理链

2026-12-03 v1，基座 Qwen3-VL-4B-Instruct。主要机制见第 3 节和附录 A–E。[论文](https://arxiv.org/abs/2612.04778) · [固定原文](https://arxiv.org/pdf/2612.04778v1)

#### 表示设计和 SFT

纯文字很难精确保存前后遮挡、深度连续值和物体像素边界。CoMT 在自然文字中混入三种连续状态组。全局 DINO 组学语义，全局 depth 组学相对深度，instance 组对齐某个文字中被提及的物体。每组由特殊起止标记包围，预留的占位 token 的隐藏状态携带视觉信息。point 描述对应索引，不重新产出一份视觉特征。各组的解码头用于对齐、打分和可视化，普通部署可以直接让后续 token 读取状态。

![CoMT 两阶段训练架构](assets/comt-method.png)

图 1-1（原 Figure 2，p.4）。上半部是文本交叉熵及三路视觉专家监督，下半部是采样后的 GRPO 类策略更新。紫色标出实例组，局部视觉分数回传给产生整组的起始标记。原文对齐用 DINOv2、Depth Anything V2 和 SAM 3 三个冻结视觉专家。[原图](https://arxiv.org/pdf/2612.04778v1#page=4)

以 $`I`$ 表示图，$`H_m`$ 是第 $`m`$ 类视觉组的隐藏表示，$`g_m`$ 是可训练的解码头，$`T_m(I)`$ 是冻结专家提供的图像目标；$`L_m`$ 为对应监督，$`\lambda_m`$ 为权重。

```math
L_{\mathrm{SFT}}=L_{\mathrm{CE}}+
    \sum_m\lambda_m L_m\big(g_m(H_m),\,T_m(I)\big).
```

主项权重 gdino/gdepth/mask 为 0.3/0.3/0.4，附录另有物体内深度、DINO 特征、空实例和 point 对齐。文本 CE 学何时开始和结束一组、如何解释和回答，不给固定填充的视觉词算预测损失。随机一部分 warm-up 样本限制文本对原图 patch 的直接注意力，视觉组仍可看图，迫使文本通过视觉状态来取信息。其余样本保留完整注意力，部署能继续全注意力。遮挡课程先 50 步不开，随后按日程升降，概率参数为 0.3 和 0.5。

#### 答对、组质量与文字蒸馏

$`R_a`$ 来自正确性 $`a`$、格式 $`f`$ 和长度代价 $`\ell`$。$`R_v`$ 另依赖语义/深度/实例组及无效组惩罚。只有正确的自然图问题能得到深度与实例正奖励，正确答案上另有 DINO 组项，惩罚使模型无法靠多写空组刷正分。$`A_i`$ 是同问题轨迹总奖励的标准化优势，$`\widetilde q_{i,m}`$ 是组视觉质量按同 prompt、同组类型归一化，$`\beta=0.5`$。只在该组的起始标记加分，标准分先截到 −1 至 1，再乘 $`\beta`$。$`\gamma`$ 把数学及图表题的 reverse KL 加进 loss。

```math
\begin{aligned}
R &= R_a+R_v,\qquad R_a=0.8a+0.3f-\ell,\\
R_v&=R_{\mathrm{DINO}}+R_{\mathrm{depth}}+
           R_{\mathrm{inst}}-R_{\mathrm{pen}},\\
A_{i,t}&=A_i+\beta\,\mathbf1[t=\mathrm{start}(m)]\,\mathrm{clip}(\widetilde q_{i,m},-1,1),\\
L_{\mathrm{OPD}}&=\frac1{|\mathcal T|}\!
 \sum_{t\in\mathcal T}
 D_{\mathrm{KL}}\big(\pi_\theta(\cdot\mid h_t)\Vert
                           \pi_{\mathrm{Vero}}(\cdot\mid h_t^{\mathrm{text}})\big).
\end{aligned}
```

$`\mathcal T`$ 为作者指定的分析题文字位置，$`h_t`$ 与 $`h_t^{\mathrm{text}}`$ 同源于学生轨迹，文字老师跳过连续视觉组。学生生成的文本与引用的文本仍保留在老师前缀。Vero 从同样的 4B 基座与 RL 数据训练，专做文本推理。使用 token 形式 GSPO，乘子前向数值等于整序列的长度归一化重要性比，但是每个位置仅对自己的策略概率求导。附录 $`\gamma`$ 从 0.1 在最后 50 步线性降至 0.005。没有另加初始策略 KL，公式里的 KL 是 Vero 的监督。

**本文推导与算例。** 设同题某长度 4 的输出其逐位新旧概率比为 1.6、1.0、0.8、0.8。乘积 1.024，取四次方根约 1.006，序列 GSPO 约束这份轨迹的平均变化而非单个位置的最大值。若该轨迹优势 0.2，某实例起点质量标准分 1.4 先截到 1，起始位优势变成 0.7，其余位置仍为 0.2。若把这份奖励加在占位槽本身，模型无法借此学会「现在要生成实例组」，因为占位是规则填入的。reverse KL 作用不同，通过文字候选的相对概率纠正分析题继续写什么。

```text
sample = build_text_trace_with_object_mentions()
targets = decode_frozen_vision_experts(image, sample)
warmup(text_ce, latent_alignment, scheduled_attention_mask)
for prompts in rl_batches:
    paths = sample_from_student(prompts)
    judge_answer_and_decode_visual_groups(paths)
    assign_sequence_rewards_and_group_start_advantages(paths)
    update_token_gspo_and_add_vero_kl_on_math_or_chart_text()
```

暖启动有 12,800 条、13 类，教师 Qwen3-VL-32B-Thinking 先写推理，再验证对象是否对应 SAM 3 的实例及文字位置。AdamW，400 步、batch 32、学习率 $`5\times10^{-6}`$。RL 用 Vero 数据剔除需 LLM judge 的题，150 步、学习率 $`10^{-6}`$、40 步 warmup。SFT 与 RL 均 4 张 RTX A6000，分别约 5/28 小时，按卡数合计约 132 GPU 小时。文字教师另训 250 步，专家标注与教师轨迹成本不能从 132 小时推断。显存峰值和租价未披露。

#### 结果与局限

![CoMT 16 项结果](assets/comt-results.png)

图 1-2（原 Table 3，p.5）。11 项感知、5 项分析分别取均值。CoMT 为 71.4/69.8、总体 70.9，CoVT-4B 为 67.0/64.1、总体 66.1，基座为 66.9/64.7、总体 66.2。Vero 为 69.4/70.0，CoMT 的收益主要落在感知项。Vero 自同基座同 RL 数据重训，无视觉 SFT 且 250 步，无法把这组差值完全归因于某一个视觉项。[原表](https://arxiv.org/pdf/2612.04778v1#page=5)

![CoMT 同图问三题](assets/comt-example.png)

图 1-3（原 Figure 3，p.6）。同一室内场景中，几条问题共享全局感知，但实例状态回到各问题真正提到的物体。图里着色的文字是已经产生的中间步骤。解码出的深度图、实例遮罩用于诊断，并非部署时必须制作的额外输入。[原图](https://arxiv.org/pdf/2612.04778v1#page=6)

![CoMT 训练信号消融](assets/comt-ablate.png)

图 1-4（原 Figure 5，p.8）。横轴 RL 步，左右是不同任务的固定评估子集。去 OPD 的分析表现后程落后。去 token 质量优势的感知曲线在 100 步约 67.6，150 步回落到 66.6，完整 71.5。训练信号消融和主 16 项评估的样本集不同。附近 Table 4 的无视觉 SFT+RL 消融也显示感知低 2 点而分析近似。[原图及表](https://arxiv.org/pdf/2612.04778v1#page=8)

遮罩与深度监督是否忠于图，取决于对应视觉专家的质量。在模型只是碰巧答对时，视觉奖励的正确门控也无法证明这段推理是因果证据。复现先对齐占位的 loss mask、注意力 mask、组级质量归一化，再比较相同 rollout、相同步数且记录 latency 的文字控制。[DINOv2 官方代码](https://github.com/facebookresearch/dinov2) · [Depth Anything V2 官方代码](https://github.com/DepthAnything/Depth-Anything-V2) · [原始 GSPO 论文](https://arxiv.org/abs/2507.18071)

**公开产物核验。** 作者项目页有视觉组逐步演示。Hugging Face 权重公开，文件目录含四个模型分片和独立视觉解码头。数据卡列出 12,800 条 SFT、56,290 条 RL 训练与 912 条 RL 验证记录。作者标注的代码仓库本次访问返回 404，训练与推理均未复跑。[作者项目页](https://david-bominwei.github.io/CoMT-Project-Page/) · [固定权重卡](https://huggingface.co/Deiweiwei/CoMT-4B/tree/884bc4d02092b820bfb4be74e922a650a2af65ab) · [固定数据卡](https://huggingface.co/datasets/Deiweiwei/CoMT-training-data/tree/1c6107f478cb540b1281ead5af3031da6117e888)

<a name="paper-genesis"></a>

### 2. GenesisPi：并行预测坐标，再把真实坐标回放进缓存

2026-12-03 v1。Qwen3.5 的 4B、9B、27B，本文重点分析 4B，兼顾另两尺度的实验。作者让点、2D/3D 框和轨迹与文字交错生成。[论文](https://arxiv.org/abs/2612.05871) · [固定原文](https://arxiv.org/pdf/2612.05871v1)

#### 混合注意力各自如何看到完整图元

普通全注意力有可编辑的可见性矩阵，所以让同一图元的坐标槽互看即可。Qwen3.5 的三层 gated linear attention 加一层 full attention 用循环状态，不支持直接用 attention mask 向后看。设 $`S_j`$ 是位置 $`j`$ 后的矩阵状态，$`q_j,k_j,v_j`$ 为该位置的查询、键、值；$`\alpha_j`$ 保留旧状态，$`\beta_j`$ 控制写入，$`I`$ 为单位矩阵。把 Gated DeltaNet 写成线性部分 $`A_j`$ 加外积写入。对同图元位置 $`t`$、图元结束 $`e`$，定义 $`T_j`$ 为从 $`j+1`$ 到 $`e`$ 的剩余线性变换，$`T_e=I`$：

```math
\begin{aligned}
A_j &= \alpha_j(I-\beta_jk_jk_j^\top),&
S_j &= A_j S_{j-1}+\beta_jk_jv_j^\top,\\
T_j&=A_e\cdots A_{j+1},&
S_e &= T_t S_t+\sum_{j=t+1}^{e} T_j\beta_j k_jv_j^\top,\\
q_t^\top S_e &=(T_t^\top q_t)^\top S_t+
             \sum_{j=t+1}^{e} \beta_j(q_t^\top T_j k_j)v_j^\top .
\end{aligned}
```

**本文推导。** 第二行就是把一次更新递归代回前一行，末行左乘查询得到。因 $`q_t`$ 只读状态，把 $`T_t^\top q_t`$ 送进原来前向核不改变后续状态。再加上将来位置的低秩校正项，精确读到以遮挡槽作为输入时的图元终态；不向模型泄漏真实坐标。局部卷积特征仍按原因果顺序。以坐标相关性强的两边为例，单维手算 $`S_t=2,q_t=3,A_{t+1}=0.5,\beta k v=0.4`$。终态 1.4，读数 4.2。改写查询 1.5 乘 2 加后写贡献 1.2 得同样 4.2。

![GenesisPi 结构与并行坐标](assets/genesis-method.png)

图 2-1（原 Figure 2，p.3）。顶层把视觉、文本、图元标记和多个坐标位串在一起。中间展示全注意力改遮罩、递推层改读取。并行阶段各占位用独立位置编码，真实预测选出后做一次因果回放，更新 full-attention 缓存、循环状态和因果卷积历史。这个回放不是第二次预测坐标。[原图](https://arxiv.org/pdf/2612.05871v1#page=3)

图元内每个位置 $`i`$ 的输出只允许对应的坐标集合 $`\mathcal V_i`$，其它 logit 加负无穷。共享状态能交换信息，最后各槽仍是条件独立并行预测。合法 token 并不保证框满足 $`x_1\lt x_2`$ 之类的联合几何约束。图元越长，逐 token 的串行解码比一次填槽加一次回放更贵，但低秩校正、临时状态和内核调度也耗时间。

#### 多教师训练和成本

![GenesisPi 两阶段蒸馏](assets/genesis-distill.png)

图 2-2（原 Figure 3，p.5）。共享 SFT 初始化后，作者分别训练定位、空间 QA、第一视角交互、导航四位 GRPO 专家。中间只用定位专家对遮挡坐标作正向 KL；最后按任务路由教师，查看学生以同一并行解码实际走出的序列。[原图](https://arxiv.org/pdf/2612.05871v1#page=5)

令 $`c_t`$ 为同上下文，$`T_{\mathrm{prim}}`$ 为遮挡坐标槽集合，$`T_{\mathrm{out}}`$ 为学生回复输出位置，$`q_g,q_f`$ 是定位老师、题型老师，$`p_\theta`$ 为学生。第 1 阶段固定遮挡槽，不需要 rollout；第 2 阶段按任务比例 $`\rho_f`$ 采样问题及学生轨迹。

```math
\begin{aligned}
L_{\mathrm{prim}} &= E\!\sum_{t\in T_{\mathrm{prim}}}
     D_{\mathrm{KL}}(q_g(\cdot\mid c_t)\Vert p_\theta(\cdot\mid c_t)),\\
L_{\mathrm{MOPD}}&=\sum_f \rho_f\,E_{y\sim p_\theta}
         \sum_{t\in T_{\mathrm{out}}}
         D_{\mathrm{KL}}(p_\theta(\cdot\mid c_t)\Vert q_f(\cdot\mid c_t)).
\end{aligned}
```

实际第二阶段用采样 token 的 log-ratio，老师 logp 下限 −10，带重要性比例裁剪 [0.8,1.28]、参考 KL 权重 0.02。这和理想全词表目标有偏差。仅为第一阶段做小例子，若两个坐标候选 $`q_g=(0.9,0.1)`$、$`p=(0.2,0.8)`$，正向 KL 对两个学生 logits 的梯度是 −0.7、+0.7，定位老师支持的低概率槽快速被抬高。第 2 阶段每条 rollout 仅由一位教师监督。

```text
base = joint_multitask_sft(init)
teachers = train_one_grpo_expert_per_family(base)
student = minimize_forward_kl_on_masked_coordinate_slots(base, teachers.ground)
paths = sample_with_parallel_slots_and_causal_replay(student, prompts)
update_with_task_routed_sampled_reverse_kl(student, teachers, paths)
```

SFT 来自 75 个公开来源、9.31M 样本、13.95B token，含空间定位和推理、交互、导航。4B 的起点已做过 grounding 适配。Megatron SFT 1 epoch、全局 batch 32、$`10^{-5}`$ 衰减至 $`10^{-6}`$、16,384 上下文、单图 1,024 视觉 token。附录 SFT 分别用 16/32/64 卡；SFT 挂钟时间 27.5/27.8/36.0 小时，按卡数约 440/889.6/2,304 GPU 小时。专家 RL 和蒸馏的整体卡时、峰值显存和租价未披露。4B 第一阶段 20K 个定位提示，batch 24；第二阶段约 69K 提示，最多 2,048 回复 token，80×4 prompts/rollouts，采样预算 230K，与标准 MOPD 总 rollout 预算匹配。专家分别用任务奖励。例如定位为 0.1 格式分加 0.9 任务分，2D 框任务分对半用 IoU 与平均坐标准确度。导航任务分对半用动作序列精确匹配与类别加权编辑相似度；QA 依答案类型用精确、数字容忍或 judge。

#### 结果与边界

![GenesisPi 定位能力主表与空间评估](assets/genesis-results.png)

图 2-3（原 Tables 1–2，p.7）。上半表对比点、2D 框和 3D 框定位，下半表对比空间推理任务，留意指标分别为 mAP、准确率或点容忍度等，Avg 是作者做的无权重平均。基座只列作参考，27B 的十项空间平均 79.0 是另一个容量点。4B 的收益更应读同尺度、同数据的消融，而非拿另一个产品模型的独立评分推出训练成本优势。[原表](https://arxiv.org/pdf/2612.05871v1#page=7)

![GenesisPi 同 4B 的消融图](assets/genesis-ablate.png)

图 2-4（原 Table 4，p.8）。三个面板分别控制 PBA 范围、后训练方法和 SFT 数据比例。同 4B 下 Spatial MOPD 在 RefCOCO/CV-Bench/MindCube 为 88.3/84.8/90.6，对普通 MOPD 的 81.4/76.1/87.6。4B 的 PBA 在原文固定 BF16 单 L20X 的条件下将坐标生成从 320 降至 110ms，ScanRefer 与 RefSpatial-Bench 相对 AR 增 4.4、7.0 点；只改全注意力遮罩后再加递推读数分别额外增 1.3、3.5 点。速度适用于所测生成协议，坐标数、提示长度和设备都可能改变。附录另测图元长度及重放代价。[原消融表](https://arxiv.org/pdf/2612.05871v1#page=8) · [时间测量说明](https://arxiv.org/pdf/2612.05871v1#page=20)

复现可在玩具状态上用显式展开和 rank-one 核对齐，然后检查每位能看同图元、不能看下一图元，以及真实坐标回放后缓存同纯因果读真实坐标一致。工程上还需测非标准框、长轨迹、稀疏误检和不同推理设备。当前未核验作者训练实现、权重或项目。 [Gated DeltaNet 原论文](https://arxiv.org/abs/2412.06464) · [Qwen3.5 作者博客](https://qwen.ai/blog?id=qwen3.5) · [蒸馏基础](https://huggingface.co/docs/trl/en/distillation_trainer)

<a name="paper-refer"></a>

### 3. ReferClearly：不靠人工短语，用分割回环奖励描述

2026-12-03 v1。以 Qwen3-VL-2B、Qwen2.5-VL-3B、Gemma 3 4B 为生成器。目标是显微、工业、水下等专业领域缺少人工指代表达，但已具备图像和目标像素遮罩。[论文](https://arxiv.org/abs/2612.05643) · [固定原文](https://arxiv.org/pdf/2612.05643v1)

#### 两个模型和两次裁图

设 $`I,S`$ 为图及要指称的目标真值遮罩。生成端 $`f_\theta`$ 看标明目标的图，产生短语 $`e_i`$，相当于给另一人出题。解析端 $`g_\psi`$ 接收图与短语，不见真值遮罩，输出预测 $`\widehat S_i`$。若短语只说“一个苹果”，旁边还有多个苹果，遮罩回环会惩罚它。作者随机做两次 object-safe crop，目标保留在两个视野，但两边边框和绝对坐标变化，逼出仍能跨视图成立的局部与相对词。遮挡或背景变化仍可能令某些关系失效。

![ReferClearly 训练回环](assets/refer-method.png)

图 3-1（原 Figure 2，p.4）。从标明的区域生成文本，分割端照描述预测，再与真实掩码比。IoU 用来更新生成器。分割端训练期也会适应目标域，之后重新从 RefCOCO 权重起步用生成短语做最终微调。[原图](https://arxiv.org/pdf/2612.05643v1#page=4)

#### 奖励、联合训练与手算

生成端对每题抽 $`G=8`$ 条。$`\mu_q,\sigma_q`$ 为同题 IoU 的均值与标准差。分割端训练用软遮罩计算 Dice loss 和像素 CE，论文给 $`w_D=0.8,w_C=0.2`$。下面把公式写成像素集合及常见软 Dice 形式，加入的小量 $`\epsilon`$ 用来说明零分母的实现处理。

```math
\begin{aligned}
\widehat S_i&=g_\psi(I_{\mathrm{RS}},e_i),\\
r_i&=\frac{|\widehat S_i\cap S_{\mathrm{RS}}|}
           {|\widehat S_i\cup S_{\mathrm{RS}}|},\qquad
A_i=\frac{r_i-\mu_q}{\sigma_q+\epsilon},\\
L_{\mathrm{seg}}&=\frac1G\sum_i
       \left[0.8\,L_{\mathrm{Dice}}(\widehat S_i,S_{\mathrm{RS}})
             +0.2\,L_{\mathrm{CE}}(\widehat S_i,S_{\mathrm{RS}})\right].
\end{aligned}
```

像素 IoU 用预测和真遮罩阈值化后的交并，Dice 通过软值对像素概率求梯度。GRPO 用优势作采样词的策略比目标，按配置裁剪并正则到参考策略。原论文未完整列 clipping 与 KL 系数。生成目标与分割端监督分开优化，不对离散文字或硬 IoU 直接反传。由于 $`g_\psi`$ 和生成器同时适应，奖励含当前解析端偏好，需用独立解析器和人类描述检查可迁移性。

**手算。** 某遮罩共 60 个像素。描述太含糊时，预测 80 个像素，交集 40，IoU=40/(60+80−40)=0.40。改成“右边靠着绿瓶的红杯”后预测 65、交 55，IoU=55/70≈0.79。若一个四条示意组的 IoU 是 0.4、0.8、0.7、0.5，均值 0.6、总体标准差约 0.158，高分条优势约 1.27，低分条约 −1.27。这样即便没人工句子，也有“哪一句更能区分”的信号。

```text
view_gen, view_seg = independent_target_safe_crops(image, mask)
sentences = generate_8_references(vlm, view_gen)
predicted_masks = segment_from_text(segmenter, view_seg.image, sentences)
reward = intersection_over_union(predicted_masks, view_seg.mask)
update_vlm_with_grpo(reward)
update_reward_segmenter_with_dice_and_ce(predicted_masks, view_seg.mask)
train_final_segmenter_from_refcoco_using_enhanced_synthetic_expressions()
```

四域为 MVTec D2S、iSAID、TrashCan 1.0、EMParticles。图最长边 512，按 70/10/20 划分。iSAID 为避免难区分的同类密集对象，剔除同类出现至少十次及面积小于 0.5% 的目标后剩 1,735 实例；EMParticles 选不到 16 个目标的图，465 图及 1,390 实例。因此航空显微结果不能推广到未过滤的极密集图。VLM 的 LoRA rank 4、4,000 步、batch 16、AdamW $`2\times10^{-5}`$，约单 A100 12 小时。分割端测试每设置五个种子，未披露全部分割训练卡时、峰值显存或费用。

#### 训练表达和测试表达都要标明

![ReferClearly 四域对照](assets/refer-results.png)

图 3-2（原 Table 1，p.7）。箭头左为下游分割训练使用无微调、原始生成句或强化生成句，右为哪种测试句。Qwen3-VL-2B + DIT，在两侧都使用增强句时，EMParticles/iSAID/MVTec/TrashCan 为 59.96/41.20/88.96/68.49，原始句训练+测试为 34.55/11.37/56.96/57.26。同时换训练和测试语言会增加效应。固定增强测试句，原始句训练是 51.82/31.32/79.20/62.51，对应训练增强的额外收益更可比。用 DIT 奖励再用 LISA 分割，增强句在多域仍有效，说明并非只适配一个分割器。[原表](https://arxiv.org/pdf/2612.05643v1#page=7)

![ReferClearly 对不同专业图像的描述](assets/refer-example.png)

图 3-3（原 Figure 4，p.9）。由左至右是输入、常规生成句与结果、增强生成句与结果。红边突出目标，可观察强化生成的短语是否用相对位置、外观或可区分细节。四例用于定位错误机制，整体 mIoU 仍看上表。[原图](https://arxiv.org/pdf/2612.05643v1#page=9)

**复现边界。** 人类描述试验只有 MVTec 26 句、TrashCan 44 句。合成句训练总体能让分割器更适应域，但增强训练句与原始训练句在小规模人类评测上的优劣依生成器而异，作者也不把它当显著结论。复现建议保留训练图/测试图及其语言来源，验证独立人类描述、不同解析器和不同裁图，检测生成器是否用只被当前分割器识别的表述。未核验作者公开训练代码或权重。[人类小样本表](https://arxiv.org/pdf/2612.05643v1#page=8) · [SAM 官方项目](https://github.com/facebookresearch/segment-anything) · [GRPO 实现说明](https://huggingface.co/docs/trl/en/grpo_trainer)

<a name="paper-knowin"></a>

### 4. KnowinBrain-1.5：沿学生回答对齐两位教师的内部状态

2026-12-02 v1。主模型从 Qwen3-VL-8B-Instruct 出发，所有阶段用 LoRA 调语言层，视觉塔与连接器冻结。解决的问题是如何兼得具身时序推理、常规场景问答和空间指点。[论文](https://arxiv.org/abs/2612.03702) · [固定原文](https://arxiv.org/pdf/2612.03702v1) · [Embodied-Arena 官方榜](https://www.embodied-arena.com/)

#### 从共享基础、独立专家到同一学生

作者先让基础模型 $`Q`$ 在 1,048,679 条来自通用多模态、空间关系、动作/时间问题的记录上微调，得到 $`F`$。推理专家 $`F_R`$ 用图像、问题、四个难选项、正确字母和 EOS 做监督，约 10,000 题并覆盖八能力组。场景专家 $`F_S`$ 从同一 $`F`$ 学 5,700 多观察场景问答，目标写自然语言。前者起学生，训练时具身题固定走原 Q，场景题固定走 $`F_S`$。场景题教师和学生看相同图与学生已生成内容，作者在有效输出位置匹配每层向量的均方误差。

![KnowinBrain 四阶段训练](assets/knowin-method.png)

图 4-1（原 Figure 2，p.4）。左侧是共享底座和两个 SFT 专家。右侧学生先采样，在相同图文序列上冻结老师做一次完整前向，再比对应层和位置。注意具身流的老师是最初的 $`Q`$，动作专家 $`F_R`$ 是学生初始化。[原图](https://arxiv.org/pdf/2612.03702v1#page=4)

#### 表示损失与梯度

$`i`$ 为回答，$`d_i`$ 为数据域（具身或场景），$`m_{i,t}`$ 表示是否为有效回答位，$`N_d=\sum_{i:d_i=d,t}m_{i,t}`$ 是整优化批内该域 token 数。$`h^\ell_{\theta,i,t},h^\ell_{\phi_d,i,t}`$ 分别是学生/选定冻结老师的 $`\ell`$ 层隐藏向量。$`L=36`$、$`H=4096`$ 是层数和维数。权重 $`w_d=0.5`$，只对该批存在的域重归一化。

```math
\begin{aligned}
L_d &= \frac1{N_d L H}
       \sum_{i:d_i=d}\sum_t m_{i,t}
       \sum_{\ell=1}^{L}
       \left\|h^\ell_{\theta,i,t}
       -\mathrm{sg}(h^\ell_{\phi_d,i,t})\right\|_2^2,\\
L_{\mathrm{MOPRD}}&=\sum_{d\in\mathcal D_B}
                \frac{w_d}{\sum_{c\in\mathcal D_B}w_c} L_d .
\end{aligned}
```

两域的量纲都按元素数摊平，样本更多的一域不会按 token 数吃掉全部权重。没有 GRPO 奖励，这里的 on-policy 只指训练前缀由学生生成。原文 SFT loss 则为所有有效目标词的平均负对数概率。**本文推导。** 单位置某一维的学生梯度与 $`2(h_\theta-h_T)`$ 成正比，并被 $`N_d L H`$ 归一化。不同于匹配输出分布，它直接约束隐藏空间，前提是学生和冻结老师的架构、层、词表、位置对齐。若形状同但基变换不同，不能随意把对应维的距离当作语义差。

**手算。** 单层两维，学生 $`(1,3)`$、教师 $`(2,1)`$，MSE 为 $`(1+4)/2=2.5`$，导数是 $`(-1,2)`$。若本步一个域 100 个有效位置，每位均损 0.3，另一个域 20 个位置、每位 0.7，等域权为 0.5，直接把 120 位一起平均会得到约 0.367，因此两种训练会在线索稀少的域上有不同权重。

```text
F = fit_lora_with_shared_embodied_sft(backbone)
FR, FS = train_reasoning_and_scene_experts_in_parallel_branches(F)
student = initialize_from_reasoning_expert(FR)
for batch in labeled_domains:
    rollouts = student_generate_two_per_prompt(batch)
    teacher = select(backbone, FS, by=batch.domain)
    targets = run_frozen_teacher_on_student_sequences(rollouts)
    update_student_lora(domain_balanced_hidden_mse(rollouts, targets))
export_adapter_merge(checkpoint_at_iteration=80)
```

Foundation/推理/场景分别训 2/3/1 epoch，优化步 8,514/939/179，学习率 $`10^{-4}/10^{-5}/10^{-5}`$，LoRA rank 384/384/128、alpha 768/768/256。最后从 3,915 prompt（1,915 具身 + 2,000 场景）采，每轮 64 prompt×2、温度 1、最多回复 64 token，80 轮每轮 4 minibatch，即 320 优化步。该阶段学习率 $`10^{-5}`$、rank/alpha 384/768。各阶段卡数 8/4/4/4。文中未给具体训练卡型、总卡时、费用或峰值显存。

#### 选择检查点需要看每项能力

![KnowinBrain 官网两种榜单](assets/knowin-bench.png)

图 4-2（原 Table 1，p.6）。两个面板是按七类能力聚合以及按九个数据集聚合。作者在 12 月 2 日查榜，在所列模型中分别为 60.89、66.42。它们的聚合单位不同。离线问答成绩不能当作闭环动作成功率。[原表](https://arxiv.org/pdf/2612.03702v1#page=6)

![KnowinBrain 检查点与任务迁移](assets/knowin-train.png)

图 4-3（原 Table 3，p.12）。同一系统从 Q 的 59.23 到共享 SFT 64.03、推理初始化 65.16、迭代 40 的 65.74、迭代 80 的 66.42。更晚的 120 轮掉到 65.68，ERQA、OpenEQA 却增加 1.61/1.32，Where2Place 下降 2.38。要按真实工作负载选检查点，榜单宏平均会掩盖这种转移。[原表](https://arxiv.org/pdf/2612.03702v1#page=12)

![KnowinBrain 同一训练内的变化](assets/knowin-move.png)

图 4-4（原 Figure 3，p.13）。左看三个蒸馏检查点平均，右看每任务的前段/后段差异。日志显示“任务再训练”不是同方向变化。附录另比 Letter/Content/Joint/Open 四种输出监督，Qwen3.5-4B 在有选项且学字母时为 57.29，抹掉选项的 Open 为 55.02，说明输入候选信息与输出监督各有影响。文本持续学习的 MSE 对 KL 对比并非同一 VLM 主实验，不把它作为纯表示损失的具身因果证据。[轨迹](https://arxiv.org/pdf/2612.03702v1#page=13) · [选项设计](https://arxiv.org/pdf/2612.03702v1#page=20)

**复现边界。** 特别检查按有效元素计平均、prompt/视觉 token 被排除、两域权重和单域 batch 重新归一化。分别报告 Q/F/FR/FS/M80，每个能力以同评估协议对照。原文计划开放权重，未核验本模型的可下载权重和训练代码。 [LoRA 原论文](https://arxiv.org/abs/2106.09685) · [Qwen3-VL 官方实现](https://github.com/QwenLM/Qwen3-VL)

<a name="paper-searchart"></a>

### 5. MMSearchArt：用可追溯的合成题训练统一视觉搜索和深研

2026-12-03 v1，Qwen3.5-27B 全参数后训练。今天保留这一 27B 对照，是因为它扩展了 MMSearch-R1 所关注的可学工具交互，同时系统训练短答和长报告。预算不能当 4B 训练参考。[论文](https://arxiv.org/abs/2612.05121) · [固定原文](https://arxiv.org/pdf/2612.05121v1)

#### 让视觉证据成为必要中间变量

客观问答先从图像内已验证的对象和公开材料起步。作者从有多个实体、遮挡或靠边的小目标的图里找锚点，标认类别、属性、位置，并交叉验证身份。针对同一个锚点交替搜索网页和图像，提取下一跳必要关系。候选图还要过视觉筛选；连接成无环依赖图后检查桥实体有且仅有可追溯来源。写问题时保留「某人手里的器件」这类可观察线索，隐藏能直接查答案的中间名字。给文本图注不够的题更多跨模态搜索机会。

开放报告反过来先准备环境。给主题、附件、检索源、引用证据，抽样带出处的事实与证据子图，构造需要跨源分析的问题。每题写 8–12 个可独立判断的 rubric，包括事实、论证是否有支持、视觉材料与来源等，另一模型审查附件、数值、难度和指标是否配套。

![MMSearchArt 报告任务及评分规则合成](assets/searchart-data.png)

图 5-1（原 Figure 3，p.10）。从附件和网页节点汇合到带证据的事实图，生成报告要求与对应 rubric，结尾检查任务、材料及评分能否闭合。这个结构用于合成任务，学生部署只见问题与允许的附件/工具，不看完整标准图。[原图](https://arxiv.org/pdf/2612.05121v1#page=10)

基座每题先试 8 条，客观任务保留成功率低于 50% 的题，再为每题合成 4 条候选。检查工具调用能不能执行、证据有没有真在当轮读到、失败时是否改策略，去掉同题重复工具链和语义冗余问题。SFT 共 50K+ 条，约 31K 合成、19K+ 开源，覆盖 22 个领域。全参数 SFT 对助手输出做 CE，用户和工具回复只做输入上下文。

#### 混合奖励、轮数曲线和 GSPO

设 $`y`$ 为完整轨迹，$`R_o`$ 为终局，$`R_f`$ 为有效工具调用比例，$`T/T_{\max}=x`$ 为所用轮数占上限比例。QA 先规范化比较标答，再用 judge 处理同义及单位转换。报告逐 criterion 打 0、0.5 或 1 后标准化。$`\lambda_f,\lambda_t`$ 是训练系数，文中未给足以重放的逐任务取值。论文摘要和总结提到 pairwise 偏好，正文可核对的公开目标以这个合成奖励为主，未找到足够具体的 pairwise 采样和损失配方。

```math
\begin{aligned}
R(y)&=R_o(y)+\lambda_f R_f(y)+\lambda_t R_t(x),\\
R_t(x)&=\begin{cases}
-1+(x/\tau_1)^2, & x\lt\tau_1,\\
(x-\tau_1)/(\tau_2-\tau_1), & \tau_1\le x\lt\tau_2,\\
1, & \tau_2\le x\le\tau_3,\\
1-(x-\tau_3)/(\tau_4-\tau_3), & \tau_3\lt x\le\tau_4,\\
-((x-\tau_4)/(1-\tau_4))^2, & x>\tau_4 .
\end{cases}
\end{aligned}
```

从零轮到目标区间，分数由 −1 到 1，左右两个阈外有惩罚。工具格式由 XML、必填参数和适用时的坐标范围检查。**教学算例。** 假设 $`\tau=(0.1,0.25,0.65,0.9)`$，仅为易算，非论文披露配置。上限 50 轮，20 轮完成的 $`x=0.4`$ 落在目标带，$`R_t=1`$。46 轮的 $`x=0.92`$ 得 −0.04。因为这个分数按回合数，不等价于工具次数，批量并行发同轮请求也能使用更多工具。要控制搜索账单仍需测每个插件实际延迟和调用量。

GSPO 按题抽 $`G`$ 条。$`\bar R,s_R`$ 是组内奖励均值与标准差，$`\mathcal P_i`$ 仅包含第 $`i`$ 轨迹实际生成的助手位置。现政策 $`\pi_\theta`$ 与当时策略 $`\pi_{\mathrm{old}}`$ 根据相同工具历史 $`h_{i,t}`$ 评分。

```math
\begin{aligned}
A_i &= (R_i-\bar R)/s_R,\qquad
s_i=\exp\left[\frac1{|\mathcal P_i|}
  \sum_{t\in\mathcal P_i}
  \log\frac{\pi_\theta(y_{i,t}\mid h_{i,t})}
           {\pi_{\mathrm{old}}(y_{i,t}\mid h_{i,t})}\right],\\
J &= E\left[\frac1G\sum_i\min\left\{s_i A_i,\quad
            \mathrm{clip}(s_i,1-\epsilon,1+\epsilon)A_i\right\}\right].
\end{aligned}
```

几何平均令长短轨迹的重要性比有共同刻度；外部观察不参与生成项，否则它们并非策略动作。DAPO 式动态采样保留既有正确又有错误的组，再补齐 batch，文章对开放报告如何定义组过滤的二值标签未详细说明。另保存 policy version，异步时不能拿当前策略的 logp 冒充行为策略。

```text
cold_start = sft(verified_mixed_tool_trajectories)
for batch in sampled_multimodal_tasks:
    paths = launch_task_harnesses_and_collect(cold_start, batch)
    keep_policy_versions_and_assistant_logprobs(paths)
    score_short_answers_or_report_rubrics(paths)
    add_format_and_turn_scores(paths)
    update_with_group_sequence_ratios(mixed_outcome_groups(paths))
```

![MMSearchArt 异步工具训练架构](assets/searchart-method.png)

图 5-2（原 Figure 5，p.15）。AReaL 负责行为策略和优化；分任务的沙盒应用负责工具编排，把助手输出、结果和工具日志对应到 rollout。不同工具环境仍共用一个训练目标。论文对连续三轮完全重复的轨迹提前结束并保留已有记录评分。工具出错也能作为观察，允许重试与切换检索。[原图](https://arxiv.org/pdf/2612.05121v1#page=15)

SFT 128 NPU、3 epoch、$`10^{-6}`$、batch 128、BF16、最多 262,144 token。附录 RL 配置 96 NPU（6 节点、4 采样 + 2 训练）、$`10^{-6}`$、组 6、32 prompts/步、prompt 40K、回复上限 88K、最多 50 轮，且不加参考 KL 或熵奖励。异步残留采样开销约占一步 26.1%。附录配方写 3 epoch，图 7 展示其中记录的 51 步，二者不应相乘估算总卡时。硬件具体型号、总耗时、峰值显存和搜索费用未公开核验。

#### 结果与成本能说明什么

![MMSearchArt 十项问答主表](assets/searchart-qa.png)

图 5-3（原 Table 1，p.18）。同 27B 基座十个 QA 均值 52.6→58.3。MMBrowseComp 31.3→38.4，MMSearchPlus 37.6→46.6，CruxSearch 16.1→25.6。基座较弱的六项均提高约 8.3 点，其他四项约 1.8 点。表内外部 Agent 用不同系统与工具协议，只有内部基座前后更接近受控比较。[原表](https://arxiv.org/pdf/2612.05121v1#page=18)

![MMSearchArt 三套深研评测](assets/searchart-research.png)

图 5-4（原 Table 2，p.19）。TVIR 总分 68.04→71.84，MiroEval 69.75→70.59，MMDeepResearch 54.64→58.46。TRACE 从 55.21 到 65.43，MOSAIC 从 58.24 到 57.08。读这张表时，应分别看跨模态证据综合与视觉表达等细项，总体提升可与个别维度退步并存。[原表](https://arxiv.org/pdf/2612.05121v1#page=19)

![MMSearchArt 训练期间行为变化](assets/searchart-rl.png)

图 5-5（原 Figure 7，p.21）。横轴为 51 个异步优化步，深线为居中滑动均值。左上匹配奖励后程约 0.40，右上不同工具采用对数轴，左下交互轮数减少，右下梯度范数未见爆升。工具次数和轮数的相关变化支持更集中调用的叙述，文中没有把格式奖励、轮数奖励和数据来源逐一独立随机消融，因此曲线不能定量归因给任一部件。[原图](https://arxiv.org/pdf/2612.05121v1#page=21)

**复现边界。** 查询快照会老化，线上工具响应、judge 与引用要求能改变评测。同题对照应固定搜索缓存、素材与核验标答，并记录各类失败、每问 token、工具调用及延迟。当前未核验该论文的独立训练代码、数据包或权重。附录列出工具与搭建方式。 [AReaL 官方库](https://github.com/inclusionAI/AReaL) · [MMSearch-R1 原论文](https://arxiv.org/abs/2506.20670) · [GSPO 原论文](https://arxiv.org/abs/2507.18071)

## 按问题选精读

| 你想解决什么 | 从哪篇读起 | 读哪个对照 |
| --- | --- | --- |
| 减少视觉信息在长文字推理里丢失 | [CoMT](#paper-comt) | 同骨干 Vero、去视觉组、去局部优势 |
| 让点、框和轨迹更快且准确地输出 | [GenesisPi](#paper-genesis) | 仅全注意力 vs 两类层都双向、坐标时延 |
| 在只有图与掩码时合成可辨认的指代表达 | [ReferClearly](#paper-refer) | 固定测试表达并换训练表达，DIT 到 LISA |
| 避免在多种具身任务之间此消彼长 | [KnowinBrain](#paper-knowin) | 共享 SFT、不同老师、40/80/120 轮 |
| 训练统一视觉检索与研究报告 agent | [MMSearchArt](#paper-searchart) | 同 27B 基座前后、短答和报告分别测 |

可以先了解词元与图像输入，再看 KL 和组奖励。[图文模型入门](https://huggingface.co/learn/computer-vision-course/en/unit4/multimodal-models/vlm-intro) · [TRL 蒸馏文档](https://huggingface.co/docs/trl/en/distillation_trainer) · [GRPO 文档](https://huggingface.co/docs/trl/en/grpo_trainer)

本期由 macOS 本机补位。云端定时任务仍待执行环境绑定核验。原图、首发、代码可见性和去重记录见清单。
